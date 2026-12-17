#!/usr/bin/env python3
"""Constrained misalignment: raise the held-out loss while the training loss stays low.

Each direction assigns one half X to training and the other half Y to
held-out evaluation, as in misalignment_measurement_2.py (``a_as_train_b_as_val``:
X = A, Y = B). Starting from a model trained on X only (version 2 with
gradient weights 1/0), projected gradient ascent with backtracking searches for
the point of largest Y loss that still satisfies

    L_X <= --train_loss_max   and, optionally,   acc_X >= --train_accuracy_min.

Baseline
    ``--baseline_run_dir RUN`` reuses a finished version-2 run read-only: its
    command.txt rebuilds the dataset, model and split, which are checked against
    summary.json, split_permutation.pt and final_<direction>.model.pt. Without
    it, version 2 trains the baseline into OUTPUT/baseline with weights 1/0 and
    the same options, and that run is then loaded the same way.

Search (per direction, FP32, ``model.eval()``)
    Every quantity is a full-partition mean over the clean (level-0 transform)
    halves in their fixed order, with fixed batches and fixed random draws
    (the diffusion timestep/noise of version 2's evaluation), so the
    differentiated loss is the evaluated loss. One probe iteration computes
    g_X = grad L_X and g_Y = grad L_Y at the accepted point theta and tries

        v = h g_Y / ||g_Y||,   h = --probe_step_rel * ||theta_start||,
        v -= max(0, <g_X, v> - 0.8 (train_loss_max - L_X)) g_X / ||g_X||^2

    (the projection keeps the linearized X loss below 80% of the remaining
    slack). The candidate theta + v is accepted if it is feasible on both
    complete halves and raises L_Y; otherwise the accepted state is restored
    exactly and h is halved, at most --max_backtracks times.

Output
    constrained_<direction>.csv (step 0, gradients, every trial, the stop),
    best_y_loss_<direction>.model.pt and, when accuracy is defined,
    best_y_accuracy_<direction>.model.pt (the lowest feasible Y accuracy over all
    evaluated points, earliest on ties; both include step 0), each reloaded and
    re-evaluated, plus config.json, command.txt, split_permutation.pt and
    summary.json. Relative flatness is not measured. A direction's ``status`` is
    ``completed`` whenever the search ran; ``stop_reason`` says how it ended
    (``stalled``: no trial of an iteration was accepted).

Checks
    Accuracy is an exact count (correct predictions over examples, or over
    captions for Flickr30k), so ``--train_accuracy_min 0.99`` accepts 99/100 at
    any batch size. The baseline's 1/0 weights are checked at every scheduled
    epoch. Its examples are checked by the ordered source fingerprint that
    version 2 records in summary.json; older runs are reported as unverified.
    Contrastive (Flickr30k) and diffusion losses depend on the batch layout:
    they run on one process with version 2's evaluation batch size. The search
    evaluates in fixed partition order; when version 2 evaluated such a loss in
    another order (older runs reused the shuffled training loaders), step 0 is
    a fresh evaluation and the reference for every change
    (``evaluation.batch_layout.reference``). Version
    2's command_argv.json is preferred to its space-joined command.txt.

Examples::

    # reuse a finished training-only version-2 run (weights 1/0)
    python tool/misalignment_constrained.py --baseline_run_dir RUN_DIR \\
        --train_loss_max 0.05 --train_accuracy_min 0.99 -o results/constrained_resnet18_cifar10

    # train the baseline first (version 2, weights 1/0), then search
    python tool/misalignment_constrained.py --dataset cifar10 --model_type resnet18_bn \\
        --augmentation none --optimizer adam --learning_rate 5e-4 --batch_size 256 --epochs 70 \\
        --scheduler cosine --random_seed 1729 --split_seed 1729 --no-amp \\
        --train_loss_max 0.05 -o results/constrained_resnet18_cifar10_fresh
"""
from __future__ import annotations

import argparse
import ast
import contextlib
import csv
import io
import json
import logging
import math
import shlex
import sys
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from fractions import Fraction
from pathlib import Path
from typing import Any, Callable, Iterable

import torch
from torch import nn
from tqdm.auto import tqdm

import misalignment_measurement_2 as mm2
from misalignment.augmentation import describe_augmentation
from misalignment.dali_loader import close_dali_loaders, resolve_loader_backend
from misalignment.source_fingerprint import UnsupportedDataset, bundle_source_fingerprint
from py_src import distributed
from py_src.model_opti_save_load import load_model_state_file, save_model_state
from py_src.util import set_seed, setup_logging

logger = logging.getLogger("misalignment_constrained")

DIRECTIONS = {"a_as_train_b_as_val": ("a", "b"), "b_as_train_a_as_val": ("b", "a")}
# The projected step uses at most this share of the remaining X-loss slack.
SLACK_SHARE = 0.8
# Floor for ||theta_start|| in the step size.
TINY = 1e-12
# ||g_X|| at or below this (float64) is treated as zero: no projection.
GRADIENT_NORM_FLOOR = 1e-30
# Fixed global RNG state inside every evaluation and gradient pass.
PASS_RNG_SEED = 20261217
# Reloaded winners must reproduce their metrics to this relative tolerance.
RELOAD_TOLERANCE = 1e-6

CONSTRAINED_OPTIONS = {
    "--baseline_run_dir": "baseline_run_dir", "--train_loss_max": "train_loss_max",
    "--train_accuracy_min": "train_accuracy_min", "--probe_steps": "probe_steps",
    "--probe_step_rel": "probe_step_rel", "--max_backtracks": "max_backtracks",
}
OUTPUT_OPTIONS = ("--output_folder_name", "-o")
# Options that may differ from the baseline run: they change how, not what, is measured.
RUNTIME_OPTIONS = {
    "eval_batch_size", "num_workers", "eval_num_workers", "prefetch_factor", "device", "progress",
    "num_threads", "directions", "output_folder_name", "eval_precision", "torch_compile",
    "compile_gradient_combination", "amp", "report_interval", "token_norms", "token_norm_threshold",
    "relative_flatness", "relative_flatness_layers", "relative_flatness_samples", "relative_flatness_batches",
    "relative_flatness_batch_size", "relative_flatness_seed", "eval_last_10_percent",
}
# Taken from this invocation even when not given explicitly.
ALWAYS_FROM_INVOCATION = ("device", "directions", "progress", "output_folder_name")
WEIGHT_OPTIONS = ("train_gradient_weight_function", "val_gradient_weight_function")


class ConfigurationError(ValueError):
    """The requested measurement is inconsistent with itself or with the baseline run."""


# --------------------------------------------------------------------------- options

def _add_constrained_options(parser: argparse.ArgumentParser, *, require_loss_max: bool = True) -> None:
    group = parser.add_argument_group("constrained search")
    group.add_argument("--baseline_run_dir", default=None,
                       help="finished training-only (weights 1/0) misalignment_measurement_2 run to start from; "
                            "read-only. Without it, version 2 trains the baseline into OUTPUT/baseline")
    group.add_argument("--train_loss_max", type=float, required=require_loss_max,
                       help="feasibility: training-half loss at most this value")
    group.add_argument("--train_accuracy_min", type=float, default=None,
                       help="feasibility: training-half accuracy at least this value in [0, 1] (optional; "
                            "not allowed for tasks without accuracy, e.g. DDPM)")
    group.add_argument("--probe_steps", type=int, default=100, help="projected ascent iterations")
    group.add_argument("--probe_step_rel", type=float, default=1e-4,
                       help="trial step length relative to ||theta_start||")
    group.add_argument("--max_backtracks", type=int, default=8, help="step halvings per iteration")


def build_parser(*, require_loss_max: bool = True) -> argparse.ArgumentParser:
    parser = mm2.build_parser(description="Maximize the held-out loss under training-loss constraints.")
    parser.allow_abbrev = False  # option filtering below relies on full option names
    for action in parser._actions:
        if action.dest == "dataset":
            action.required = False  # comes from the baseline run with --baseline_run_dir
    _add_constrained_options(parser, require_loss_max=require_loss_max)
    return parser


def _explicit_options(argv: list[str]) -> dict[str, Any]:
    """Options given on the command line, without defaults."""
    parser = build_parser(require_loss_max=False)
    for action in parser._actions:
        if action.dest != "help":
            action.default = argparse.SUPPRESS
            action.required = False
    return vars(parser.parse_args(argv))


def _accuracy_defined_for(model_type: str | None) -> bool:
    return not (model_type or "").startswith("ddpm_")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv)
    args.argv = argv
    args.explicit_options = _explicit_options(argv)
    if not math.isfinite(args.train_loss_max):
        raise ConfigurationError("--train_loss_max must be finite")
    if args.train_accuracy_min is not None and not 0.0 <= args.train_accuracy_min <= 1.0:
        raise ConfigurationError("--train_accuracy_min must be in [0, 1]")
    if args.probe_steps < 0 or args.max_backtracks < 0:
        raise ConfigurationError("--probe_steps and --max_backtracks must be non-negative")
    if not (args.probe_step_rel > 0 and math.isfinite(args.probe_step_rel)):
        raise ConfigurationError("--probe_step_rel must be positive")
    if args.flatness_from_checkpoint is not None:
        raise ConfigurationError("--flatness_from_checkpoint is a version-2 mode; it does not apply here")
    if args.baseline_run_dir is None:
        _validate_fresh_options(args)
    return args


def _uses_epoch_fraction(expression: str) -> bool:
    try:
        tree = ast.parse(str(expression).strip(), mode="eval")
    except SyntaxError:
        return True
    return any(isinstance(node, ast.Name) and node.id == "f" for node in ast.walk(tree))


def epoch_fractions(epochs: int) -> list[float]:
    """The values of f version 2 evaluates its weight expressions at, one per epoch."""
    return [epoch / max(1, epochs - 1) for epoch in range(epochs)]


def training_only_weights(train: str, val: str, epochs: int | None) -> tuple[bool, str]:
    """Whether version 2's weights are 1 (train) and 0 (val) at every scheduled epoch.

    Without the epoch count only expressions that do not depend on f qualify.
    Returns (ok, reason).
    """
    try:
        train_weight = mm2._compile_gradient_weight_expression(train, name="train gradient weight")
        val_weight = mm2._compile_gradient_weight_expression(val, name="val gradient weight")
    except ValueError as error:
        return False, str(error)
    if epochs is None:
        if _uses_epoch_fraction(train) or _uses_epoch_fraction(val):
            return False, f"weights {train!r}/{val!r} depend on f and the epoch count is unknown"
        fractions = [0.0]
    else:
        fractions = epoch_fractions(int(epochs))
    try:
        wrong = [f for f in fractions if not (train_weight(f) == 1.0 and val_weight(f) == 0.0)]
    except ValueError as error:
        return False, str(error)
    if wrong:
        return False, f"weights {train!r}/{val!r} are not 1/0 at f={wrong[0]:g}"
    return True, ""


def _validate_fresh_options(args: argparse.Namespace) -> None:
    if args.dataset is None:
        raise ConfigurationError("--dataset is required without --baseline_run_dir")
    explicit = args.explicit_options
    if args.objective != "normalized_two_sided":
        raise ConfigurationError("the baseline is version 2's training-only path (--objective normalized_two_sided)")
    if "train_gradient_weight_function" in explicit or "val_gradient_weight_function" in explicit:
        ok, reason = training_only_weights(args.train_gradient_weight_function, args.val_gradient_weight_function,
                                           args.epochs)
        if not ok:
            raise ConfigurationError(f"the baseline trains on X only: gradient weights must be 1/0 ({reason})")
    model_type = args.model_type or mm2._default_model_type(args.dataset)
    if args.train_accuracy_min is not None and not _accuracy_defined_for(model_type):
        raise ConfigurationError(f"{model_type} has no accuracy; --train_accuracy_min cannot be used")


def _version2_arguments(argv: list[str], output: Path, explicit: dict[str, Any]) -> list[str]:
    """This command line without the constrained/output options, as a training-only version-2 run."""
    kept, index = [], 0
    takes_value = set(CONSTRAINED_OPTIONS) | set(OUTPUT_OPTIONS)
    while index < len(argv):
        token = argv[index]
        name = token.split("=", 1)[0]
        if name in takes_value:
            index += 1 if "=" in token else 2
            continue
        kept.append(token)
        index += 1
    kept += ["--objective", "normalized_two_sided", "--train_gradient_weight_function", "1",
             "--val_gradient_weight_function", "0", "--output_folder_name", str(output)]
    if "relative_flatness" not in explicit:
        kept.append("--skip_relative_flatness")
    return kept


# --------------------------------------------------------------------------- baseline

_MISSING = object()


def _lookup(mapping: Any, *keys: str) -> Any:
    for key in keys:
        if not isinstance(mapping, dict) or key not in mapping:
            return _MISSING
        mapping = mapping[key]
    return mapping


def _canonical(value: Any) -> Any:
    if torch.is_tensor(value):
        value = value.tolist()
    return json.loads(json.dumps(value, sort_keys=True, default=str))


@dataclass
class MetadataReport:
    verified: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    mismatches: list[str] = field(default_factory=list)

    def compare(self, name: str, recorded: Any, actual: Any) -> None:
        if recorded is _MISSING:
            self.missing.append(name)
        elif _canonical(recorded) == _canonical(actual):
            self.verified.append(name)
        else:
            self.mismatches.append(f"{name}: run has {recorded!r}, this measurement uses {actual!r}")

    def check(self, name: str, ok: bool | None, detail: str = "") -> None:
        if ok is None:
            self.missing.append(name)
        elif ok:
            self.verified.append(name)
        else:
            self.mismatches.append(f"{name}: {detail}" if detail else name)

    def raise_on_mismatch(self, run_dir: Path) -> None:
        if self.mismatches:
            raise ConfigurationError(f"baseline run {run_dir} does not match:\n  " + "\n  ".join(self.mismatches))

    source_identity: str = "not checked"

    def as_dict(self) -> dict[str, Any]:
        return {"verified": self.verified, "missing": self.missing, "source_identity": self.source_identity}


SCRIPT_NAME = "misalignment_measurement_2.py"


def run_command_arguments(run_dir: Path) -> tuple[list[str], str]:
    """The version-2 arguments of a run, and where they were read from.

    command_argv.json (written since this script exists) keeps every argument
    intact. Older runs only have command.txt, which version 2 joined with
    spaces and without quoting: it is split on whitespace, and a command with
    quote or backslash characters is refused as ambiguous.
    """
    structured = run_dir / "command_argv.json"
    if structured.is_file():
        argv = [str(token) for token in json.loads(structured.read_text(encoding="utf-8"))["argv"]]
        if not argv or not argv[0].endswith(SCRIPT_NAME):
            raise ConfigurationError(f"{structured} does not run {SCRIPT_NAME}")
        return argv[1:], structured.name
    path = run_dir / "command.txt"
    if not path.is_file():
        raise ConfigurationError(f"{path} is missing; the baseline cannot be reproduced")
    text = path.read_text(encoding="utf-8").strip()
    if any(character in text for character in "'\"\\"):
        raise ConfigurationError(f"{path} contains quotes or backslashes; version 2 wrote it space-joined and "
                                 "unquoted, so its arguments cannot be recovered unambiguously")
    tokens = text.split()
    for index, token in enumerate(tokens):
        if token.endswith(SCRIPT_NAME):
            return tokens[index + 1:], path.name
    raise ConfigurationError(f"{path} does not run {SCRIPT_NAME}")


def _parse_run_arguments(run_dir: Path) -> tuple[argparse.Namespace, str]:
    arguments, source = run_command_arguments(run_dir)
    errors = io.StringIO()
    try:
        with contextlib.redirect_stderr(errors):
            return mm2.parse_args(arguments), source
    except SystemExit:
        hint = " (version 2's space-joined command.txt splits paths with spaces)" if source == "command.txt" else ""
        message = errors.getvalue().strip().splitlines()
        raise ConfigurationError(f"cannot parse the command in {run_dir / source}{hint}: "
                                 f"{message[-1] if message else 'invalid arguments'}") from None


def _comparable(key: str, value: Any) -> Any:
    if key == "augmentation" and value is not None:
        return mm2._parse_augmentation(value)
    if key in WEIGHT_OPTIONS and isinstance(value, str):
        if not _uses_epoch_fraction(value):
            return mm2._compile_gradient_weight_expression(value, name=key)(0.0)
        return value.replace(" ", "")
    return value


def effective_run_args(run_dir: Path, args: argparse.Namespace, summary: dict[str, Any]) -> argparse.Namespace:
    """The baseline run's options, with this invocation's runtime and search options."""
    run_args, command_source = _parse_run_arguments(run_dir)
    run_args.command_source = command_source
    # The evaluation batch size version 2 measured with, before any override here.
    run_args.reference_eval_batch_size = run_args.eval_batch_size
    conflicts = []
    for key, value in args.explicit_options.items():
        if key in CONSTRAINED_OPTIONS.values():
            continue
        if key in RUNTIME_OPTIONS:
            setattr(run_args, key, value)
        elif _comparable(key, value) != _comparable(key, getattr(run_args, key, _MISSING)):
            conflicts.append(f"--{key} {value!r} (run: {getattr(run_args, key, None)!r})")
    if conflicts:
        raise ConfigurationError(f"options conflict with the baseline run {run_dir}: " + ", ".join(conflicts))
    for key in (*CONSTRAINED_OPTIONS.values(), *ALWAYS_FROM_INVOCATION):
        setattr(run_args, key, getattr(args, key))
    run_args.explicit_options = args.explicit_options
    if run_args.random_seed is None:
        if "random_seed" not in summary:
            raise ConfigurationError(f"{run_dir}: random_seed is in neither command.txt nor summary.json")
        run_args.random_seed = int(summary["random_seed"])
    if run_args.split_seed is None:
        run_args.split_seed = int(summary.get("split_seed", run_args.random_seed))
    if args.train_accuracy_min is not None and not _accuracy_defined_for(
            run_args.model_type or mm2._default_model_type(run_args.dataset)):
        raise ConfigurationError(f"{run_args.model_type} has no accuracy; --train_accuracy_min cannot be used")
    return run_args


def verify_run(run_dir: Path, run_args: argparse.Namespace, summary: dict[str, Any] | None,
               bundle, report: MetadataReport) -> None:
    """Checks that hold for every direction of the run."""
    if summary is None:
        report.missing.append("summary.json")
        summary = {}
    saved = torch.load(run_dir / "split_permutation.pt", weights_only=True)
    report.check("split_permutation.pt", torch.equal(saved.cpu(), bundle.permutation.cpu()),
                 "the reconstructed split differs from split_permutation.pt")
    epochs = run_args.epochs
    if epochs is None:
        runs = summary.get("runs")
        if not isinstance(runs, dict):
            runs = {}
        recorded = [run.get("epochs") for run in runs.values() if isinstance(run, dict)]
        epochs = next((value for value in recorded if value is not None), None)
    ok, reason = training_only_weights(run_args.train_gradient_weight_function,
                                       run_args.val_gradient_weight_function, epochs)
    if run_args.objective != "normalized_two_sided":
        ok, reason = False, f"objective {run_args.objective!r}"
    report.check("command: training-only weights 1/0 at every epoch", ok, reason)
    verify_source(summary, bundle, report)
    report.compare("summary: dataset", _lookup(summary, "dataset"), bundle.dataset_name)
    report.compare("summary: dataset_type", _lookup(summary, "dataset_type"), bundle.dataset_type_name)
    report.compare("summary: split_seed", _lookup(summary, "split_seed"), run_args.split_seed)
    report.compare("summary: source_examples", _lookup(summary, "source_examples"), bundle.source_examples)
    report.compare("summary: half_examples", _lookup(summary, "half_examples"), len(bundle.partition_a))
    report.compare("summary: permutation_file", _lookup(summary, "permutation_file"), "split_permutation.pt")


def verify_source(summary: dict[str, Any], bundle, report: MetadataReport) -> None:
    """Compare the ordered source fingerprint; record why identity is unverified otherwise."""
    recorded = _lookup(summary, "source_fingerprint")
    unsupported = ""
    try:
        actual = bundle_source_fingerprint(bundle)
    except UnsupportedDataset as error:
        actual, unsupported = None, str(error)
    if recorded is _MISSING:
        report.source_identity = "unverified: the baseline summary has no source_fingerprint (older version 2)"
    elif recorded is None:
        report.source_identity = ("unverified: version 2 recorded a null source_fingerprint (it could not "
                                  "fingerprint this dataset type when the run was made)")
    elif actual is None:
        report.source_identity = f"unverified: no fingerprint for dataset type {unsupported}"
    elif recorded.get("version") != actual["version"]:
        report.source_identity = (f"unverified: fingerprint version {recorded.get('version')} "
                                  f"(this script: {actual['version']})")
    elif recorded.get("sha256") == actual["sha256"]:
        report.source_identity = "verified"
        report.verified.append("source fingerprint")
        return
    else:
        report.mismatches.append(f"source fingerprint: the examples differ from the run's (recorded "
                                 f"{recorded.get('sha256', '')[:12]}..., now {actual['sha256'][:12]}...); "
                                 "same positions, different or reordered data")
        report.source_identity = "mismatch"
        return
    report.missing.append("source identity (" + report.source_identity + ")")


def verify_direction(direction: str, run_args, summary: dict[str, Any] | None, bundle, criterion,
                     checkpoint_model: str | None, checkpoint_dataset: str | None, report: MetadataReport) -> None:
    train_side, val_side = DIRECTIONS[direction]
    summary = summary or {}
    run = _lookup(summary, "runs", direction)
    prefix = f"{direction}: "
    run_order = _lookup(summary, "run_order")
    report.check(prefix + "run_order", None if run_order is _MISSING else direction in run_order,
                 f"{direction} is not in the run's run_order {run_order}")
    report.compare(prefix + "train_partition", _lookup(run, "train_partition"), train_side)
    report.compare(prefix + "val_partition", _lookup(run, "val_partition"), val_side)
    model_type = bundle.ml_setup.model_type.name
    report.compare(prefix + "checkpoint model", checkpoint_model if checkpoint_model else _MISSING, model_type)
    report.compare(prefix + "checkpoint dataset", checkpoint_dataset if checkpoint_dataset else _MISSING,
                   bundle.dataset_type_name)
    report.compare(prefix + "model_type", _lookup(run, "model_type"), model_type)
    report.compare(prefix + "model_preset", _lookup(run, "model_preset"), bundle.model_preset)
    report.compare(prefix + "objective_mode", _lookup(run, "objective_mode"), "normalized_two_sided")
    weights = _lookup(run, "gradient_weight_functions")
    epochs = _lookup(run, "epochs")
    if weights is _MISSING:
        report.check(prefix + "gradient_weight_functions", None)
    else:
        ok, reason = training_only_weights(str(weights["train"]), str(weights["val"]),
                                           None if epochs is _MISSING else epochs)
        report.check(prefix + "gradient_weight_functions", ok, reason)
    augmentation = mm2._parse_augmentation(run_args.augmentation)
    report.compare(prefix + "augmentation", _lookup(run, "augmentation"), augmentation)
    report.compare(prefix + "augmentation_config", _lookup(run, "augmentation_config"),
                   describe_augmentation(run_args.dataset, augmentation))
    # The run's own deterministic (flatness) transform is the evaluation transform here.
    report.compare(prefix + "evaluation preprocessing", _lookup(run, "relative_flatness_augmentation_config"),
                   describe_augmentation(run_args.dataset, 0))
    report.compare(prefix + "excluded_source_indices", _lookup(run, "excluded_source_indices"),
                   bundle.excluded_indices.tolist())
    report.compare(prefix + "split_seed", _lookup(run, "split_seed"), run_args.split_seed)
    report.compare(prefix + "label_smoothing", _lookup(run, "criterion", "label_smoothing"),
                   getattr(criterion, "label_smoothing", None))


# --------------------------------------------------------------------------- passes

@dataclass
class PassResult:
    loss: float
    accuracy: float | None
    examples: int
    gradients: list[torch.Tensor] | None = None
    # Accuracy as an exact count: correct predictions over the task's units
    # (examples, or captions for Flickr30k). None without accuracy.
    correct: int | None = None
    units: int | None = None

    def accuracy_fraction(self) -> Fraction | None:
        return None if self.correct is None or not self.units else Fraction(self.correct, self.units)


def _batch_count(batch: Any, modular: bool) -> int:
    return int(batch["text"].shape[0] if modular else batch[0].shape[0])


def _cuda_devices(device: torch.device) -> list[int]:
    if device.type != "cuda":
        return []
    return [device.index if device.index is not None else torch.cuda.current_device()]


def partition_pass(model: nn.Module, loader: Iterable, criterion: nn.Module, *, size: int, device: torch.device,
                   modular: bool = False, eq_position: int | None = None,
                   parameters: list[torch.Tensor] | None = None, accuracy_defined: bool = True,
                   progress: bool = False, label: str = "") -> PassResult:
    """Full-partition mean loss/accuracy in FP32 eval mode, and its gradient if ``parameters`` is given.

    Each batch's mean is weighted by its share of the partition, so for an
    additive loss the gradient equals the full-batch gradient; for a
    batch-dependent loss (CLIP) it is the gradient of exactly the evaluated
    quantity, over the loader's fixed batches. Random draws are reset
    identically in every pass. Under torchrun each example is visited once
    (exact evaluation shards) and the sums are all-reduced.
    """
    if size <= 0:
        raise ValueError("cannot evaluate an empty partition")
    diffusion = mm2._is_diffusion_model(model)
    if diffusion and distributed.enabled():
        raise NotImplementedError("diffusion losses need a single process (fixed per-example draws)")
    model.eval()
    gradients = [torch.zeros_like(parameter) for parameter in parameters] if parameters is not None else None
    loss_total = torch.zeros(1, dtype=torch.float64, device=device)
    counts = torch.zeros(3, dtype=torch.int64, device=device)  # correct, units, examples
    grad_mode = torch.enable_grad() if parameters is not None else torch.no_grad()
    with torch.random.fork_rng(devices=_cuda_devices(device)), grad_mode, \
            torch.autocast(device_type=device.type, enabled=False):
        torch.manual_seed(PASS_RNG_SEED)
        generator = None
        if diffusion:
            generator = torch.Generator(device=device)
            generator.manual_seed(mm2.DIFFUSION_EVAL_SEED)
        batches = tqdm(loader, total=len(loader), desc=label, unit="batch", dynamic_ncols=True, mininterval=0.5,
                       disable=not (progress and distributed.is_main()))
        for raw_batch in batches:
            batch = mm2._move_batch(raw_batch, device)
            if diffusion:
                loss = mm2._diffusion_example_losses(model, batch[0], generator).mean()
                correct, units = None, 0
            else:
                loss, correct, units = mm2._loss_and_correct(model, batch, criterion, modular=modular,
                                                             eq_position=eq_position)
            count = _batch_count(batch, modular)
            if gradients is not None:
                for total, gradient in zip(gradients, torch.autograd.grad(loss, parameters, allow_unused=True),
                                           strict=True):
                    if gradient is not None:
                        total.add_(gradient.detach(), alpha=count / size)
            loss_total += loss.detach().double() * count
            if correct is not None:
                counts[0] += correct.detach()
            counts[1] += units
            counts[2] += count
    if gradients is not None:
        distributed.reduce_gradients(gradients, average=False)
    distributed.sum_tensor(loss_total)
    distributed.sum_tensor(counts)
    correct_sum, unit_sum, count = (int(value) for value in counts.cpu().tolist())
    if count != size:
        raise RuntimeError(f"a pass must visit every example once: expected {size}, got {count}")
    has_accuracy = accuracy_defined and unit_sum > 0
    return PassResult(loss=float(loss_total.item()) / count,
                      accuracy=correct_sum / unit_sum if has_accuracy else None, examples=count,
                      gradients=gradients, correct=correct_sum if has_accuracy else None,
                      units=unit_sum if has_accuracy else None)


@torch.no_grad()
def _moments(first: list[torch.Tensor], second: list[torch.Tensor]) -> tuple[float, float, float]:
    """||first||^2, ||second||^2 and <first, second> over all tensors, in float64."""
    totals = torch.zeros(3, dtype=torch.float64, device=first[0].device if first else "cpu")
    for a, b in zip(first, second, strict=True):
        a, b = a.double(), b.double()
        totals += torch.stack((a.square().sum(), b.square().sum(), (a * b).sum()))
    return tuple(totals.cpu().tolist())


@torch.no_grad()
def _squared_distance(first: list[torch.Tensor], second: list[torch.Tensor]) -> float:
    return sum(float((a.double() - b.double()).square().sum()) for a, b in zip(first, second, strict=True))


@contextlib.contextmanager
def deterministic_fp32():
    """Deterministic cuDNN kernels and no TF32 while the search runs."""
    saved = (torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark,
             torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32)
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = True, False
    torch.backends.cudnn.allow_tf32 = torch.backends.cuda.matmul.allow_tf32 = False
    try:
        yield
    finally:
        (torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark,
         torch.backends.cudnn.allow_tf32, torch.backends.cuda.matmul.allow_tf32) = saved


# --------------------------------------------------------------------------- search

@dataclass
class SearchSettings:
    train_loss_max: float
    train_accuracy_min: float | None = None
    probe_steps: int = 100
    probe_step_rel: float = 1e-4
    max_backtracks: int = 8
    progress: bool = False


@dataclass
class Partition:
    loader: Iterable
    size: int


@dataclass
class Winner:
    iteration: int
    trial: int | None
    x_loss: float
    y_loss: float
    x_accuracy: float | None
    y_accuracy: float | None
    x_correct: int | None
    y_correct: int | None
    x_units: int | None
    y_units: int | None
    distance_from_start: float
    state: dict[str, torch.Tensor] = field(repr=False)

    @classmethod
    def at(cls, iteration: int, trial: int | None, x: "PassResult", y: "PassResult", distance: float,
           state: dict[str, torch.Tensor]) -> "Winner":
        return cls(iteration, trial, x.loss, y.loss, x.accuracy, y.accuracy, x.correct, y.correct, x.units,
                   y.units, distance, state)

    def y_accuracy_fraction(self) -> Fraction | None:
        return None if self.y_correct is None else Fraction(self.y_correct, self.y_units)

    def metrics(self) -> dict[str, Any]:
        return {key: value for key, value in asdict(self).items() if key != "state"}


@dataclass
class SearchResult:
    status: str
    stop_reason: str | None
    baseline: dict[str, Any]
    iterations: int = 0
    trials: int = 0
    accepted_steps: int = 0
    final: dict[str, Any] | None = None
    best_y_loss: Winner | None = None
    best_y_accuracy: Winner | None = None
    max_gradient_loss_difference: float = 0.0


def accuracy_threshold(value: float) -> Fraction:
    """The decimal the user wrote (0.99 means 99/100 exactly, not the nearest double)."""
    return Fraction(repr(float(value)))


def is_feasible(x: PassResult, y: PassResult, settings: SearchSettings, accuracy_defined: bool) -> bool:
    if not (math.isfinite(x.loss) and math.isfinite(y.loss)):
        return False
    if accuracy_defined and (x.correct is None or y.correct is None):
        return False
    if x.loss > settings.train_loss_max:
        return False
    if settings.train_accuracy_min is None:
        return True
    # Exact: correct / units >= threshold, compared as rationals.
    return x.accuracy_fraction() >= accuracy_threshold(settings.train_accuracy_min)


def _metrics(x: PassResult, y: PassResult) -> dict[str, Any]:
    return {"x_loss": x.loss, "y_loss": y.loss, "x_accuracy": x.accuracy, "y_accuracy": y.accuracy,
            "x_correct": x.correct, "y_correct": y.correct, "x_units": x.units, "y_units": y.units}


def _agree(value):
    """The main rank's decision, so that every rank takes the same branch."""
    return distributed.broadcast_object(value)


def run_search(model: nn.Module, x: Partition, y: Partition, criterion: nn.Module, *, device: torch.device,
               settings: SearchSettings, modular: bool = False, eq_position: int | None = None,
               accuracy_defined: bool = True, record: Callable[[dict[str, Any]], None] = lambda row: None,
               label: str = "") -> SearchResult:
    """Projected gradient ascent on L_Y under the X constraints, in place on ``model``.

    The model ends at the last accepted point. Winner states are CPU copies.
    """
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not parameters:
        raise ValueError("the model has no trainable parameters")
    restorable = parameters + list(model.buffers())
    start = [parameter.detach().clone() for parameter in parameters]
    accepted = [tensor.detach().clone() for tensor in restorable]
    accepted_parameters = accepted[:len(parameters)]
    start_norm = math.sqrt(_moments(start, start)[0])
    base_step = settings.probe_step_rel * max(start_norm, TINY)

    def evaluate(partition: Partition, name: str, with_gradient: bool = False) -> PassResult:
        return partition_pass(model, partition.loader, criterion, size=partition.size, device=device,
                              modular=modular, eq_position=eq_position,
                              parameters=parameters if with_gradient else None, accuracy_defined=accuracy_defined,
                              progress=settings.progress, label=f"{label} {name}".strip())

    def snapshot() -> dict[str, torch.Tensor]:
        return {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}

    @torch.no_grad()
    def restore() -> None:
        torch._foreach_copy_(restorable, accepted)

    started = time.perf_counter()

    def emit(row: dict[str, Any]) -> None:
        row = {"seconds": time.perf_counter() - started, **row}
        record(row)

    current_x, current_y = evaluate(x, "X"), evaluate(y, "Y")
    baseline = _metrics(current_x, current_y)
    feasible = _agree(is_feasible(current_x, current_y, settings, accuracy_defined))
    emit({"iteration": 0, "event": "baseline", "feasible": feasible, "accepted": feasible, **baseline,
          "distance_from_start": 0.0})
    logger.info("%s step 0: feasible=%s x_loss=%.6g y_loss=%.6g x_acc=%s y_acc=%s", label, feasible,
                current_x.loss, current_y.loss, current_x.accuracy, current_y.accuracy)
    if not feasible:
        emit({"iteration": 0, "event": "stop", "stop_reason": "baseline_infeasible"})
        return SearchResult(status="baseline_infeasible", stop_reason="baseline_infeasible", baseline=baseline)

    step0 = Winner.at(0, None, current_x, current_y, 0.0, snapshot())
    result = SearchResult(status="completed", stop_reason="probe_steps_completed", baseline=baseline,
                          best_y_loss=step0, best_y_accuracy=step0 if accuracy_defined else None)
    stop_reason = None
    for iteration in range(1, settings.probe_steps + 1):
        result.iterations = iteration
        gradient_x = evaluate(x, "grad X", with_gradient=True)
        gradient_y = evaluate(y, "grad Y", with_gradient=True)
        result.max_gradient_loss_difference = max(
            result.max_gradient_loss_difference, abs(gradient_x.loss - current_x.loss),
            abs(gradient_y.loss - current_y.loss))
        gx, gy = gradient_x.gradients, gradient_y.gradients
        xx, yy, xy = _moments(gx, gy)
        gx_norm, gy_norm = math.sqrt(xx) if xx >= 0 else float("nan"), math.sqrt(yy) if yy >= 0 else float("nan")
        cosine = xy / (gx_norm * gy_norm) if gx_norm > 0 and gy_norm > 0 and math.isfinite(xy) else None
        slack = settings.train_loss_max - current_x.loss
        emit({"iteration": iteration, "event": "gradient", "gradient_x_norm": gx_norm, "gradient_y_norm": gy_norm,
              "gradient_cosine": cosine, "slack": slack, "gradient_pass_x_loss": gradient_x.loss,
              "gradient_pass_y_loss": gradient_y.loss})
        if not all(math.isfinite(value) for value in (xx, yy, xy)):
            stop_reason = _agree("nonfinite_gradient")
            break
        if yy == 0.0:
            stop_reason = _agree("zero_y_gradient")
            break
        project = gx_norm > GRADIENT_NORM_FLOOR
        step = base_step
        accepted_now = False
        for trial in range(settings.max_backtracks + 1):
            scale = step / gy_norm
            coefficient = max(0.0, scale * xy - SLACK_SHARE * slack) / xx if project else 0.0
            with torch.no_grad():
                update = torch._foreach_mul(gy, scale)
                if coefficient:
                    torch._foreach_add_(update, gx, alpha=-coefficient)
                step_norm = math.sqrt(_moments(update, update)[0])
                if not (step_norm > 0 and math.isfinite(step_norm)):
                    stop_reason = _agree("zero_step" if step_norm == 0 else "nonfinite_step")
                    break
                torch._foreach_add_(parameters, update)
                del update
                changed = any(not torch.equal(p, a) for p, a in zip(parameters, accepted_parameters, strict=True))
            if not _agree(changed):
                restore()
                stop_reason = "no_representable_change"
                break
            result.trials += 1
            candidate_x, candidate_y = evaluate(x, "X"), evaluate(y, "Y")
            feasible = is_feasible(candidate_x, candidate_y, settings, accuracy_defined)
            improved = feasible and candidate_y.loss > current_y.loss
            accept = _agree(feasible and improved)
            distance = math.sqrt(_squared_distance(parameters, start))
            emit({"iteration": iteration, "trial": trial, "event": "trial", "step_size": step,
                  "step_norm": step_norm, "projection_coefficient": coefficient, "slack": slack,
                  "feasible": feasible, "accepted": accept, **_metrics(candidate_x, candidate_y),
                  "y_loss_change": candidate_y.loss - result.baseline["y_loss"],
                  "distance_from_start": distance, "gradient_cosine": cosine})
            logger.info("%s iteration %d trial %d: h=%.3g |v|=%.3g proj=%.3g feasible=%s accepted=%s "
                        "x_loss=%.6g y_loss=%.6g x_acc=%s y_acc=%s distance=%.4g", label, iteration, trial, step,
                        step_norm, coefficient, feasible, accept, candidate_x.loss, candidate_y.loss,
                        candidate_x.accuracy, candidate_y.accuracy, distance)
            # Strict comparisons keep the earliest point on ties; accuracy compares exact counts.
            if feasible and accuracy_defined and \
                    candidate_y.accuracy_fraction() < result.best_y_accuracy.y_accuracy_fraction():
                result.best_y_accuracy = Winner.at(iteration, trial, candidate_x, candidate_y, distance, snapshot())
            if accept:
                if candidate_y.loss > result.best_y_loss.y_loss:
                    result.best_y_loss = Winner.at(iteration, trial, candidate_x, candidate_y, distance, snapshot())
                with torch.no_grad():
                    torch._foreach_copy_(accepted, restorable)
                current_x, current_y = candidate_x, candidate_y
                result.accepted_steps += 1
                accepted_now = True
                break
            restore()
            step *= 0.5
        if stop_reason is not None:
            break
        if not accepted_now:
            stop_reason = "stalled"
            break
    result.stop_reason = stop_reason or result.stop_reason
    result.final = {**_metrics(current_x, current_y),
                    "distance_from_start": math.sqrt(_squared_distance(accepted_parameters, start))}
    emit({"iteration": result.iterations, "event": "stop", "stop_reason": result.stop_reason})
    logger.info("%s stopped (%s) after %d iterations, %d accepted steps: y_loss %.6g -> %.6g", label,
                result.stop_reason, result.iterations, result.accepted_steps, baseline["y_loss"], current_y.loss)
    return result


# --------------------------------------------------------------------------- output

TRAJECTORY_FIELDS = [
    "iteration", "trial", "event", "accepted", "feasible", "x_loss", "y_loss", "x_accuracy", "y_accuracy",
    "x_correct", "y_correct", "x_units", "y_units",
    "y_loss_change", "gradient_x_norm", "gradient_y_norm", "gradient_cosine", "gradient_pass_x_loss",
    "gradient_pass_y_loss", "slack", "step_size", "step_norm", "projection_coefficient", "distance_from_start",
    "stop_reason", "seconds",
]


class _TrajectoryWriter:
    def __init__(self, path: Path | None) -> None:
        self.handle = path.open("w", newline="", encoding="utf-8") if path is not None else None
        if self.handle is not None:
            self.writer = csv.DictWriter(self.handle, fieldnames=TRAJECTORY_FIELDS, extrasaction="raise")
            self.writer.writeheader()

    def __call__(self, row: dict[str, Any]) -> None:
        if self.handle is not None:
            self.writer.writerow({key: ("" if value is None else value) for key, value in row.items()})
            self.handle.flush()

    def close(self) -> None:
        if self.handle is not None:
            self.handle.close()


def _finite_or_none(value: Any) -> Any:
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _finite_or_none(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_finite_or_none(item) for item in value]
    return value


def _changes(winner: Winner, baseline: dict[str, Any]) -> dict[str, Any]:
    changes = {}
    for key in ("x_loss", "y_loss", "x_accuracy", "y_accuracy"):
        value, reference = getattr(winner, key), baseline[key]
        changes[key] = None if value is None or reference is None else value - reference
    return changes


def _verify_winner(path: Path, winner: Winner, model: nn.Module, x: Partition, y: Partition, criterion,
                   *, device, bundle, accuracy_defined: bool) -> dict[str, Any]:
    """Reload a saved winner and re-evaluate it on both halves."""
    state, _, _ = load_model_state_file(str(path), map_location="cpu")
    identical = state.keys() == winner.state.keys() and all(
        torch.equal(state[name], winner.state[name]) for name in state)
    if not identical:
        raise RuntimeError(f"{path} does not hold the selected state")
    model.load_state_dict({name: value.to(device) for name, value in state.items()}, strict=True)
    options = dict(criterion=criterion, device=device, modular=bundle.modular, eq_position=bundle.eq_position,
                   accuracy_defined=accuracy_defined)
    reloaded_x = partition_pass(model, x.loader, size=x.size, **options)
    reloaded_y = partition_pass(model, y.loader, size=y.size, **options)
    reloaded = _metrics(reloaded_x, reloaded_y)
    differences = {key: abs(reloaded[key] - getattr(winner, key)) for key in reloaded
                   if reloaded[key] is not None and getattr(winner, key) is not None}
    matches = all(difference <= RELOAD_TOLERANCE * max(1.0, abs(getattr(winner, key)))
                  for key, difference in differences.items())
    if not matches:
        logger.warning("reloaded %s differs from the recorded metrics: %s", path.name, differences)
    return {"state_identical": True, "metrics": reloaded, "absolute_differences": differences,
            "metrics_match": matches, "tolerance": RELOAD_TOLERANCE}


def _fingerprint_or_none(bundle) -> dict[str, Any] | None:
    try:
        return bundle_source_fingerprint(bundle)
    except UnsupportedDataset:
        return None


def _resolve_output(args) -> Path:
    output = Path(args.output_folder_name) if args.output_folder_name else Path(
        f"misalignment_constrained_{datetime.now(timezone.utc).strftime('%Y-%m-%d_%H-%M-%S_%f')}")
    output = (output if output.is_absolute() else Path.cwd() / output).resolve()
    return Path(distributed.broadcast_object(str(output)))


def _validate_and_create(output: Path, run_dir: Path | None) -> None:
    if run_dir is not None:
        if not run_dir.is_dir():
            raise ConfigurationError(f"baseline run {run_dir} does not exist")
        if output == run_dir or run_dir in output.parents:
            raise ConfigurationError("the output folder must lie outside the read-only baseline run")
        if not (run_dir / "split_permutation.pt").is_file():
            raise ConfigurationError(f"{run_dir / 'split_permutation.pt'} is missing")
        if not any((run_dir / name).is_file() for name in ("command_argv.json", "command.txt")):
            raise ConfigurationError(f"{run_dir} has neither command_argv.json nor command.txt")
    try:
        output.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        raise ConfigurationError(f"output folder {output} already exists") from None
    except OSError as error:
        raise ConfigurationError(f"cannot create the output folder {output}: {error}") from None


def create_output(output: Path, run_dir: Path | None) -> None:
    """The main rank validates and creates the output folder; every rank gets the same outcome.

    Checking on each rank would race with the main rank's mkdir: a slower rank
    would find the new folder and abort alone.
    """
    error = None
    if distributed.is_main():
        try:
            _validate_and_create(output, run_dir)
        except ConfigurationError as failure:
            error = str(failure)
    error = distributed.broadcast_object(error)
    if error is not None:
        raise ConfigurationError(error)


def batch_layout(*, loss_kind: str, eval_batch_size: int, reference_batch_size: int,
                 sizes: dict[str, int], reference_orders: list[Any] | None = None) -> dict[str, Any]:
    """Check and describe how each half is cut into batches.

    An additive loss is the same for any batching. A contrastive loss (in-batch
    negatives) and the diffusion loss (draws taken batch by batch) depend on
    the batch layout, so they must use version 2's evaluation batch size on one
    process; a contrastive batch of a single example has zero loss.

    The search always evaluates in fixed partition order. ``reference_orders``
    are the evaluation orders version 2 recorded for the directions (missing in
    older runs). Unless all of them are the fixed order, version 2's logged
    metrics of a non-additive loss came from other batches: step 0 is then a
    fresh evaluation, and it is the reference for every change reported here.
    """
    world = distributed.world_size()
    if loss_kind != "additive":
        if world > 1:
            raise ConfigurationError(f"the {loss_kind} loss depends on the batch layout; sharding over {world} "
                                     "processes would change it. Run on one process")
        if eval_batch_size != reference_batch_size:
            raise ConfigurationError(f"the {loss_kind} loss depends on the batch size: use the baseline's "
                                     f"evaluation batch size {reference_batch_size}, not {eval_batch_size}")
    halves = {}
    for side, size in sizes.items():
        last = size % eval_batch_size or eval_batch_size
        if loss_kind == "batch_dependent" and min(eval_batch_size, last) < 2:
            raise ConfigurationError(f"half {side}: a contrastive batch of one example has zero loss "
                                     f"({size} examples in batches of {eval_batch_size}); choose another batch size")
        halves[side] = {"examples": size, "batches": math.ceil(size / eval_batch_size), "last_batch": last}
    orders = list(reference_orders or [])
    if loss_kind == "additive":
        matches, reference = True, "additive loss: any batching gives version 2's full-partition mean"
    elif orders and all(order == mm2.FIXED_ORDER for order in orders):
        matches, reference = True, "version 2's fixed-order evaluation batches"
    else:
        recorded = sorted({"not recorded (older version 2)" if order is _MISSING else str(order) for order in orders})
        matches = False
        reference = ("step 0, a fresh fixed-order evaluation; version 2 evaluated in "
                     + (", ".join(recorded) or "an unknown order")
                     + ", so its logged metrics are not comparable")
    return {
        "loss": loss_kind, "batch_size": eval_batch_size, "reference_batch_size": reference_batch_size,
        "world_size": world, "halves": halves,
        "step_zero_matches_version2": matches, "reference": reference,
        "grouping": ("fixed partition order, consecutive batches" if world == 1 else
                     f"each rank takes positions rank, rank+{world}, ... in batches of {eval_batch_size // world}"),
    }


def _run_fresh_baseline(args, output: Path) -> Path:
    baseline_dir = output / "baseline"
    version2_argv = _version2_arguments(args.argv, baseline_dir, args.explicit_options)
    logger.info("training the baseline with version 2 (weights 1/0) into %s", baseline_dir)
    saved_argv = sys.argv
    # Version 2 writes sys.argv to command.txt; record the command it actually ran.
    sys.argv = [str(Path(mm2.__file__).resolve()), *version2_argv]
    try:
        mm2.main(version2_argv)
    finally:
        sys.argv = saved_argv
    distributed.barrier()
    return baseline_dir


def _directions(args, summary: dict[str, Any] | None, run_dir: Path, report: MetadataReport) -> list[str]:
    requested = list(DIRECTIONS) if args.directions == "both" else [args.directions]
    available = [name for name in requested if (run_dir / f"final_{name}.model.pt").is_file()]
    absent = [name for name in requested if name not in available]
    if absent and "directions" in args.explicit_options:
        raise ConfigurationError(f"{run_dir} has no final model for {', '.join(absent)}")
    for name in absent:
        report.missing.append(f"final_{name}.model.pt (direction skipped)")
        logger.warning("%s has no final_%s.model.pt; skipping that direction", run_dir, name)
    if not available:
        raise ConfigurationError(f"{run_dir} has no final_<direction>.model.pt for {requested}")
    return available


def main(argv: list[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    setup_logging(logger, "main")
    setup_logging(mm2.logger, "main")
    if args.num_threads is not None:
        torch.set_num_threads(max(1, args.num_threads))
    distributed_device = distributed.initialize(use_cpu=args.device == "cpu")
    if not distributed.is_main():
        logger.setLevel(logging.WARNING)
    output = _resolve_output(args)
    run_dir = None if args.baseline_run_dir is None else Path(args.baseline_run_dir).expanduser().resolve()
    create_output(output, run_dir)
    if run_dir is None:
        mode = "fresh_baseline"
        run_dir = _run_fresh_baseline(args, output)
    else:
        mode = "saved_baseline"

    summary_path = run_dir / "summary.json"
    run_summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.is_file() else None
    run_args = effective_run_args(run_dir, args, run_summary or {})
    if run_args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is unavailable")
    device = distributed_device or torch.device(
        "cuda" if run_args.device == "auto" and torch.cuda.is_available()
        else run_args.device if run_args.device != "auto" else "cpu")
    set_seed(run_args.random_seed)
    bundle = mm2.load_dataset_bundle(run_args)
    model = bundle.ml_setup.model.to(device).float()
    criterion = mm2._resolve_criterion(bundle.ml_setup.criterion, run_args.label_smoothing)
    accuracy_defined = not mm2._is_diffusion_model(model)
    if args.train_accuracy_min is not None and not accuracy_defined:
        raise ConfigurationError(f"{bundle.ml_setup.model_type.name} has no accuracy; "
                                 "--train_accuracy_min cannot be used")
    report = MetadataReport()
    verify_run(run_dir, run_args, run_summary, bundle, report)
    directions = _directions(run_args, run_summary, run_dir, report)
    checkpoints = {}
    for direction in directions:
        state, checkpoint_model, checkpoint_dataset = load_model_state_file(
            str(run_dir / f"final_{direction}.model.pt"), map_location="cpu")
        verify_direction(direction, run_args, run_summary, bundle, criterion, checkpoint_model,
                         checkpoint_dataset, report)
        checkpoints[direction] = state
    report.raise_on_mismatch(run_dir)
    for item in report.missing:
        logger.warning("baseline metadata missing, not verified: %s", item)

    # Fixed-order clean halves; the batch size is version 2's evaluation batch size.
    if run_args.batch_size is not None:
        batch_size = run_args.batch_size
    elif bundle.modular:
        batch_size = min(len(bundle.partition_a), 65536)
    else:
        batch_size = int(getattr(bundle.ml_setup, "default_batch_size", 64) or 64)
    eval_batch_size = run_args.eval_batch_size or batch_size
    reference_batch_size = run_args.reference_eval_batch_size or batch_size
    loss_kind = mm2._loss_kind(model, criterion)
    layout = batch_layout(loss_kind=loss_kind, eval_batch_size=eval_batch_size,
                          reference_batch_size=reference_batch_size,
                          sizes={"a": len(bundle.partition_a), "b": len(bundle.partition_b)},
                          reference_orders=[_lookup(run_summary, "runs", direction, "data_order", "evaluation_order")
                                            for direction in directions])
    if loss_kind != "additive" and not layout["step_zero_matches_version2"]:
        logger.warning("step 0 is a fresh fixed-order evaluation: %s", layout["reference"])
    eval_workers = run_args.num_workers if run_args.eval_num_workers is None else run_args.eval_num_workers
    loader_backend = resolve_loader_backend(run_args.dataset, run_args.loader_backend)
    clean = describe_augmentation(run_args.dataset, 0)
    halves = {
        "a": bundle.flatness_partition_a if bundle.flatness_partition_a is not None else bundle.partition_a,
        "b": bundle.flatness_partition_b if bundle.flatness_partition_b is not None else bundle.partition_b,
    }
    seeds = {"a": run_args.random_seed + 101, "b": run_args.random_seed + 202}
    loaders = {}
    for side in ("a", "b"):
        loader = mm2._build_loader(
            halves[side], eval_batch_size, device=device, num_workers=eval_workers, seed=seeds[side],
            prefetch_factor=run_args.prefetch_factor, loader_backend=loader_backend,
            collate_fn=bundle.collate_fn, augmentation_config=clean, is_train=False)
        loaders[side] = mm2._DeviceCachedLoader(loader, device) if bundle.modular else loader
    partitions = {side: Partition(loaders[side], len(halves[side])) for side in ("a", "b")}

    if distributed.is_main():
        (output / "command.txt").write_text(shlex.join([sys.executable, *sys.argv]), encoding="utf-8")
        (output / "command_argv.json").write_text(json.dumps({"executable": sys.executable, "argv": sys.argv},
                                                             indent=2), encoding="utf-8")
        torch.save(bundle.permutation, output / "split_permutation.pt")
        config = {"arguments": {key: value for key, value in vars(args).items() if key != "explicit_options"},
                  "explicit_options": sorted(args.explicit_options),
                  "baseline_run_arguments": {key: value for key, value in vars(run_args).items()
                                             if key != "explicit_options"}}
        (output / "config.json").write_text(json.dumps(config, indent=2, default=str), encoding="utf-8")
    settings = SearchSettings(train_loss_max=args.train_loss_max, train_accuracy_min=args.train_accuracy_min,
                              probe_steps=args.probe_steps, probe_step_rel=args.probe_step_rel,
                              max_backtracks=args.max_backtracks,
                              progress=bool(args.progress) if args.progress is not None else sys.stderr.isatty())
    model_type_name = bundle.ml_setup.model_type.name
    runs = {}
    started = time.perf_counter()
    try:
        with deterministic_fp32():
            for direction in directions:
                x_side, y_side = DIRECTIONS[direction]
                model.load_state_dict({name: value.to(device) for name, value in checkpoints[direction].items()},
                                      strict=True)
                trajectory_path = output / f"constrained_{direction}.csv"
                writer = _TrajectoryWriter(trajectory_path if distributed.is_main() else None)
                try:
                    result = run_search(model, partitions[x_side], partitions[y_side], criterion, device=device,
                                        settings=settings, modular=bundle.modular, eq_position=bundle.eq_position,
                                        accuracy_defined=accuracy_defined, record=writer, label=direction)
                finally:
                    writer.close()
                entry = {"direction": direction, "train_partition": x_side, "val_partition": y_side,
                         "baseline_checkpoint": str(run_dir / f"final_{direction}.model.pt"),
                         "status": result.status, "stop_reason": result.stop_reason,
                         "baseline": result.baseline, "files": {"trajectory": trajectory_path.name}}
                if result.status == "baseline_infeasible":
                    entry.update(iterations=None, trials=None, accepted_steps=None, final=None,
                                 best_y_loss=None, best_y_accuracy=None)
                else:
                    entry.update(iterations=result.iterations, trials=result.trials,
                                 accepted_steps=result.accepted_steps, final=result.final,
                                 max_gradient_evaluation_loss_difference=result.max_gradient_loss_difference)
                    for key in ("best_y_loss", "best_y_accuracy"):
                        winner = getattr(result, key)
                        if winner is None:
                            entry[key] = None
                            continue
                        path = output / f"{key}_{direction}.model.pt"
                        if distributed.is_main():
                            save_model_state(str(path), winner.state, model_type_name, bundle.dataset_type_name)
                        distributed.barrier()
                        entry[key] = {**winner.metrics(), "file": path.name,
                                      "change_from_baseline": _changes(winner, result.baseline),
                                      "verification": _verify_winner(
                                          path, winner, model, partitions[x_side], partitions[y_side],
                                          criterion, device=device, bundle=bundle,
                                          accuracy_defined=accuracy_defined)}
                runs[direction] = entry
    finally:
        close_dali_loaders(*loaders.values())
    summary = {
        "schema_version": 1,
        "script": "misalignment_constrained",
        "mode": mode,
        "baseline_run_dir": str(run_dir),
        "git_provenance": mm2._git_provenance(),
        "dataset": bundle.dataset_name,
        "dataset_type": bundle.dataset_type_name,
        "model_type": model_type_name,
        "source_examples": bundle.source_examples,
        "half_examples": len(bundle.partition_a),
        "split_seed": run_args.split_seed,
        "random_seed": run_args.random_seed,
        "permutation_file": "split_permutation.pt",
        "source_fingerprint": _fingerprint_or_none(bundle),
        "baseline_command_source": run_args.command_source,
        "excluded_source_indices": bundle.excluded_indices.tolist(),
        "constraints": {"train_loss_max": args.train_loss_max, "train_accuracy_min": args.train_accuracy_min,
                        "accuracy_defined": accuracy_defined},
        "search": {"probe_steps": args.probe_steps, "probe_step_rel": args.probe_step_rel,
                   "max_backtracks": args.max_backtracks, "slack_share": SLACK_SHARE,
                   "step_size": "probe_step_rel * max(||theta_start||, 1e-12), halved per backtrack"},
        "evaluation": {"precision": "fp32", "model_mode": "eval", "batch_size": eval_batch_size,
                       "batch_layout": layout, "order": "fixed partition order", "augmentation_config": clean,
                       "loader_backend": loader_backend, "world_size": distributed.world_size(),
                       "diffusion_seed": mm2.DIFFUSION_EVAL_SEED if not accuracy_defined else None,
                       "rng_seed_per_pass": PASS_RNG_SEED, "deterministic_cudnn": True, "tf32": False},
        "relative_flatness": None,
        "metadata": report.as_dict(),
        "run_order": list(runs),
        "runs": runs,
        "seconds": time.perf_counter() - started,
    }
    summary = _finite_or_none(summary)
    if distributed.is_main():
        (output / "summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    logger.info("finished; results written to %s", output)
    return summary


if __name__ == "__main__":
    try:
        main()
    except ConfigurationError as error:
        sys.exit(f"configuration error: {error}")
    finally:
        distributed.shutdown()
