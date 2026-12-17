#!/usr/bin/env python3
"""Two-sided misalignment with simultaneous models and linear interpolation.

The data are combined, shuffled once and split into two equally sized halves
A and B, exactly as in ``misalignment_measurement_2.py``.  Two models start
from the same initial weights:

* ``M_a`` descends A and ascends B: its update is built from
  ``p * G_a - (1 - p) * G_b``;
* ``M_b`` descends B and ascends A: ``p * G_b - (1 - p) * G_a``.

Every step draws one batch ``B_a`` from A and one batch ``B_b`` from B.  Each
model computes both gradients at its own current weights on that same pair of
batches, so in the first step both models see the same ``G_a`` and ``G_b``.
The update is the normalized combination of version 2 (per parameter tensor:
both gradients normalized, weighted by ``p`` and ``1 - p``, subtracted, and
rescaled to the norm of the descended gradient), followed by one optimizer
step.  Each model has its own optimizer and learning-rate schedule.

Taken alone, each model follows the same rule as one orientation of version 2
(``M_a`` is ``a_as_train_b_as_val`` with train weight ``p`` and val weight
``1 - p``); the per-epoch batch order of each half also matches version 2,
because it depends only on that half's seed and the epoch.

After training, the weights are interpolated linearly,
``theta(alpha) = (1 - alpha) * theta_a + alpha * theta_b``, and every point is
evaluated on both complete halves.  The report gives the loss and accuracy of
each half and their gaps (A minus B) along the path.

BatchNorm.  In train mode BatchNorm normalizes with the batch's own statistics,
so its running averages never affect gradients or weights; they are used only
by evaluation.  By default (``--freeze_bn_on_ascent``) the running statistics
are restored after the ascended half's forward pass, so each model's stored
statistics come from its descended half only, as in ordinary training.
Version 2 (and ``--no-freeze_bn_on_ascent``) also averages the ascended half
in; after the model has memorized its own half, those activations differ
strongly and the stored statistics can understate its accuracy on that half.

Points between the endpoints have no statistics of their own, so
``--interpolation_bn`` recomputes them at every alpha: ``recompute_a`` from
half A, ``recompute_b`` from half B (the default is both), ``recompute_union``
from both halves, or ``interpolate`` interpolates the stored buffers with the
weights.  Recomputing from one half never uses the statistics of the half it
is not computed from; at the endpoints ``recompute_a`` corresponds to M_a's own
statistics and ``recompute_b`` to M_b's.  ``--evaluate_only RUN_DIR`` re-runs
only the interpolation for a finished run's saved final models.

Evaluation always uses the deterministic level-0 transform, so with
``--augmentation`` the gaps are measured on clean images, not on training
views.  Relative flatness is not measured by this script.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import csv
import json
import logging
import math
import os
import secrets
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
from torch import nn

import misalignment_measurement_2 as mm2
from misalignment_measurement_2 import (
    LossMetrics,
    _build_loader,
    _compile_gradient_weight_expression,
    _compute_batch_gradients,
    _apply_gradient_update,
    _git_provenance,
    _move_batch,
    _normalize_dataset_name,
    _paired_epoch_progress,
    _parse_augmentation,
    _resolve_criterion,
    _set_loader_epoch,
    _DeviceCachedLoader,
    evaluate_partition,
    load_dataset_bundle,
)
from misalignment.augmentation import describe_augmentation
from misalignment.batch_norm import BatchNormFreezer, recompute_batch_norm_statistics
from misalignment.dali_loader import close_dali_loaders, resolve_loader_backend
from misalignment.epoch_order import ORDER_RNG
from misalignment.gradient_combination import NormalizedGradientCombiner
from misalignment.optimizer import build_optimizer_and_scheduler
from py_src.model_opti_save_load import load_model_state_file, save_model_state
from py_src.util import set_seed, setup_logging

logger = logging.getLogger("misalignment_measurement_4")

SIDES = ("a", "b")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train M_a and M_b simultaneously with opposite normalized two-sided updates, "
                    "then measure the loss/accuracy gap along their linear interpolation.")
    parser.add_argument("--dataset", "--dataset_type", dest="dataset", type=_normalize_dataset_name, required=True,
                        choices=["mnist", "cifar10", "cifar100", "noise_cifar10", "imagenet1k", "imagenet21k_p",
                                 "flickr30k", "flowers102", "modular"])
    parser.add_argument("--dataset_path", default=None, help="modular dataset folder containing train.txt/val.txt")
    parser.add_argument("-m", "--model_type", default=None, help="MLSetup model name; defaults depend on the dataset")
    parser.add_argument("--model_preset", type=int, default=None, help="MLSetup/criterion preset (as in version 2)")
    parser.add_argument("--augmentation", "--data_augmentation", default="none",
                        help="training augmentation: none/0 or an integer level; evaluation always uses level 0")
    parser.add_argument("--label_smoothing", type=float, default=None)
    parser.add_argument("--stochastic_depth_prob", type=float, default=None)
    parser.add_argument("--modulus", type=int, default=None)
    parser.add_argument("--clip_pretrained", action="store_true")
    parser.add_argument("--split_seed", type=int, default=None,
                        help="seed for shuffling the combined dataset; defaults to --random_seed")
    parser.add_argument("--random_seed", type=int, default=None,
                        help="seed for initialization and augmentation; omitted draws a fresh seed")
    parser.add_argument("--shuffle", action=argparse.BooleanOptionalAction, default=True,
                        help="reshuffle each half's training order every epoch (default)")
    parser.add_argument("--odd_size_policy", choices=["drop", "error"], default="drop")
    parser.add_argument(
        "--p", "--weight", dest="p", default="0.5",
        help="weight of the descended half (1-p goes to the ascended half); a number or an arithmetic "
             "expression in f, the normalized epoch fraction, as version 2's gradient weight functions")
    parser.add_argument("--batch_size", type=int, default=None, help="mini-batch size per half")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--optimizer_preset", type=int, default=0)
    parser.add_argument("--optimizer", choices=["auto", "sgd", "adam", "adamw"], default="auto")
    parser.add_argument("--scheduler", "--lr_schedule", dest="scheduler",
                        choices=["fixed", "cosine", "auto", "none", "onecycle"], default="fixed")
    parser.add_argument("--warmup_epochs", type=int, default=None)
    parser.add_argument("--learning_rate", type=float, default=None)
    parser.add_argument("--weight_decay", type=float, default=None)
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--prefetch_factor", type=int, default=4)
    parser.add_argument("--loader_backend", "--loader-backend", choices=["auto", "pytorch", "dali"], default="auto")
    parser.add_argument("--eval_batch_size", type=int, default=None,
                        help="batch size for full-half evaluation; defaults to the training batch size")
    parser.add_argument("--eval_num_workers", type=int, default=None)
    parser.add_argument("--eval_precision", choices=["bf16", "fp32"], default="bf16")
    parser.add_argument("--eval_every", type=int, default=1,
                        help="evaluate both models on both halves every N epochs (the last epoch always)")
    parser.add_argument("--eval_last_10_percent", "--eval-last-10-percent", action="store_true",
                        help="evaluate only in the final ceil(epochs/10) epochs, as version 2's option")
    parser.add_argument("--interpolation_points", type=int, default=21,
                        help="evenly spaced alpha values in [0, 1], endpoints included (default: 21)")
    parser.add_argument("--interpolation_bn", default="recompute_a,recompute_b",
                        help="comma-separated BatchNorm modes along the path: recompute_a, recompute_b, "
                             "recompute_union, interpolate (default: recompute_a,recompute_b; models without "
                             "BatchNorm only interpolate)")
    parser.add_argument("--freeze_bn_on_ascent", action=argparse.BooleanOptionalAction, default=True,
                        help="keep BatchNorm running statistics unchanged by the ascended half's forward pass "
                             "(default); --no-freeze_bn_on_ascent averages both halves in, as version 2")
    parser.add_argument("--evaluate_only", default=None, metavar="RUN_DIR",
                        help="skip training: interpolate final_M_a/final_M_b of a finished run; give the run's "
                             "dataset, model and seed arguments (the split is checked against the run's "
                             "split_permutation.pt); output defaults to RUN_DIR/reevaluation")
    parser.add_argument("--bn_recompute_batches", type=int, default=-1,
                        help="batches per half used to recompute BatchNorm statistics; -1 (default) uses all")
    parser.add_argument("--output_folder_name", "-o", default=None)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--torch_compile", "--compile", dest="torch_compile",
                        action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--compile_gradient_combination", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=True,
                        help="CUDA training autocast (default on; --no-amp for FP32 training)")
    parser.add_argument("--progress", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--num_threads", type=int, default=None)
    parser.add_argument("--m_nlayer", type=int, default=None)
    parser.add_argument("--m_n_heads", type=int, default=None)
    parser.add_argument("--m_d_model", type=int, default=None)
    parser.add_argument("--m_context_len", type=int, default=None)
    parser.add_argument("--m_pos_encoding", choices=["default", "trainable"], default=None)
    return parser.parse_args()


def _write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: (f"{value:.6g}" if isinstance(value, float) else value)
                             for key, value in row.items()})


def _batch_count(batch: Any, modular: bool) -> int:
    return int(batch["text"].shape[0] if modular else batch[0].shape[0])


def _parameter_distance(model_a: nn.Module, model_b: nn.Module) -> float:
    with torch.no_grad():
        total = sum(
            float((pa.detach().double() - pb.detach().double()).pow(2).sum())
            for pa, pb in zip(model_a.parameters(), model_b.parameters(), strict=True)
        )
    return math.sqrt(total)


class _Side:
    """One model with its optimizer, schedule, precision and gradient combiner."""

    def __init__(self, name: str, model: nn.Module, args, bundle, batch_size: int, epochs: int,
                 device: torch.device) -> None:
        self.name = name
        self.model = model
        self.optimizer, self.scheduler, _ = build_optimizer_and_scheduler(
            bundle.ml_setup, model, bundle.partition_a, batch_size=batch_size,
            preset=args.optimizer_preset, epochs=epochs, learning_rate=args.learning_rate,
            weight_decay=args.weight_decay, optimizer=args.optimizer, scheduler=args.scheduler,
            gradient_accumulate_every=1, warmup_epochs=args.warmup_epochs,
        )
        self.runtime_model = model
        if args.torch_compile and hasattr(torch, "compile"):
            try:
                self.runtime_model = torch.compile(model)
            except Exception as error:  # pragma: no cover - depends on the build
                logger.warning("torch.compile unavailable for M_%s; using eager: %s", name, error)
        self.parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
        self.amp_enabled = bool(args.amp and device.type == "cuda")
        self.amp_dtype = None
        self.scaler = None
        if self.amp_enabled:
            self.amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
            if self.amp_dtype == torch.float16:
                self.scaler = torch.amp.GradScaler("cuda", enabled=True)
        combine_compile = args.torch_compile if args.compile_gradient_combination is None \
            else args.compile_gradient_combination
        self.combiner = NormalizedGradientCombiner(self.parameters, enabled=combine_compile)
        self.bn_freezer = BatchNormFreezer(model, enabled=args.freeze_bn_on_ascent)

    def combine(self, descend, ascend, p: float):
        return self.combiner(descend, ascend, train_weight=p, val_weight=1.0 - p, collect_geometry=False)


def _train_two_models(sides: dict[str, _Side], loaders: dict[str, Any], eval_loaders: dict[str, Any],
                      criterion: nn.Module, *, bundle, device: torch.device, epochs: int, p_function,
                      args, csv_path: Path) -> list[dict[str, Any]]:
    """Train M_a and M_b on the same paired batches; evaluate both on both halves."""
    rows: list[dict[str, Any]] = []
    fields = ["epoch", "evaluated", "p", "learning_rate"]
    for model_side in SIDES:
        fields += [f"M{model_side}_loss_a", f"M{model_side}_loss_b", f"M{model_side}_acc_a", f"M{model_side}_acc_b",
                   f"M{model_side}_acc_gap", f"M{model_side}_loss_gap",
                   f"M{model_side}_running_loss_a", f"M{model_side}_running_loss_b",
                   f"M{model_side}_gradient_cosine"]
    fields += ["parameter_distance", "train_seconds", "eval_seconds", "epoch_seconds"]
    _write_csv(csv_path, rows, fields)
    first_eval_epoch = mm2._epoch_evaluation_start(epochs, args.eval_last_10_percent)
    for epoch in range(epochs):
        epoch_start = time.perf_counter()
        fraction = epoch / max(1, epochs - 1)
        p = p_function(fraction)
        if not 0.0 <= p <= 1.0:
            raise ValueError(f"--p must stay in [0, 1]; got {p:g} at f={fraction:g}")
        for side in sides.values():
            side.model.train()
        for loader in loaders.values():
            _set_loader_epoch(loader, epoch)
        # [model][partition] running loss totals and example counts; cosine sums.
        loss_totals = {s: torch.zeros(2, dtype=torch.float64, device=device) for s in SIDES}
        counts = [0, 0]
        cosine_sums = {s: torch.zeros((), dtype=torch.float64, device=device) for s in SIDES}
        steps = 0
        for raw_a, raw_b in _paired_epoch_progress(
                loaders["a"], loaders["b"], epoch=epoch, epochs=epochs, label="M_a/M_b", enabled=args.progress):
            batches = {"a": _move_batch(raw_a, device), "b": _move_batch(raw_b, device)}
            counts[0] += _batch_count(batches["a"], bundle.modular)
            counts[1] += _batch_count(batches["b"], bundle.modular)
            for model_side, side in sides.items():
                other = "b" if model_side == "a" else "a"
                gradients = {}
                # Descended half first, as version 2 does: the order of the two
                # train-mode forwards sets the BatchNorm running averages.
                for partition in (model_side, other):
                    context = side.bn_freezer.frozen() if partition == other else contextlib.nullcontext()
                    with context:
                        gradients[partition] = _compute_batch_gradients(
                            side.runtime_model, batches[partition], criterion, device=device,
                            modular=bundle.modular, eq_position=bundle.eq_position, parameters=side.parameters,
                            amp_enabled=side.amp_enabled, amp_dtype=side.amp_dtype, scaler=side.scaler,
                            loss_total=loss_totals[model_side][SIDES.index(partition)],
                        )
                combined, stats = side.combine(gradients[model_side], gradients[other], p)
                _apply_gradient_update(side.optimizer, side.scheduler, side.parameters, combined, scaler=side.scaler)
                cosine_sums[model_side] += torch.nanmean(stats[:, 0])
            steps += 1
        train_seconds = time.perf_counter() - epoch_start
        row: dict[str, Any] = {"epoch": epoch, "p": p,
                               "learning_rate": float(sides["a"].optimizer.param_groups[0]["lr"])}
        for model_side in SIDES:
            totals = loss_totals[model_side].cpu().tolist()
            row[f"M{model_side}_running_loss_a"] = totals[0] / max(1, counts[0])
            row[f"M{model_side}_running_loss_b"] = totals[1] / max(1, counts[1])
            row[f"M{model_side}_gradient_cosine"] = float(cosine_sums[model_side]) / max(1, steps)
        evaluated = epoch >= first_eval_epoch and (
            (epoch + 1) % max(1, args.eval_every) == 0 or epoch == epochs - 1)
        row["evaluated"] = int(evaluated)
        eval_start = time.perf_counter()
        if evaluated:
            for model_side, side in sides.items():
                metrics = {partition: evaluate_partition(
                    side.runtime_model, eval_loaders[partition], criterion, device=device, modular=bundle.modular,
                    eq_position=bundle.eq_position, precision=args.eval_precision,
                ) for partition in SIDES}
                _fill_metrics(row, f"M{model_side}_", metrics)
        row["eval_seconds"] = time.perf_counter() - eval_start
        row["parameter_distance"] = _parameter_distance(sides["a"].model, sides["b"].model)
        row["train_seconds"] = train_seconds
        row["epoch_seconds"] = time.perf_counter() - epoch_start
        rows.append(row)
        _write_csv(csv_path, rows, fields)
        if evaluated:
            logger.info(
                "epoch %d/%d p=%.3g lr=%.3g | M_a: acc_a=%.4f acc_b=%.4f loss_a=%.4g loss_b=%.4g | "
                "M_b: acc_a=%.4f acc_b=%.4f loss_a=%.4g loss_b=%.4g | dist=%.4g %.1fs",
                epoch, epochs, p, row["learning_rate"],
                row["Ma_acc_a"], row["Ma_acc_b"], row["Ma_loss_a"], row["Ma_loss_b"],
                row["Mb_acc_a"], row["Mb_acc_b"], row["Mb_loss_a"], row["Mb_loss_b"],
                row["parameter_distance"], row["epoch_seconds"],
            )
        else:
            logger.info("epoch %d/%d p=%.3g lr=%.3g (eval skipped) running M_a loss a/b=%.4g/%.4g "
                        "M_b loss a/b=%.4g/%.4g %.1fs", epoch, epochs, p, row["learning_rate"],
                        row["Ma_running_loss_a"], row["Ma_running_loss_b"], row["Mb_running_loss_a"],
                        row["Mb_running_loss_b"], row["epoch_seconds"])
    return rows


def _fill_metrics(row: dict[str, Any], prefix: str, metrics: dict[str, LossMetrics]) -> None:
    row[f"{prefix}loss_a"] = metrics["a"].loss
    row[f"{prefix}loss_b"] = metrics["b"].loss
    row[f"{prefix}acc_a"] = metrics["a"].accuracy
    row[f"{prefix}acc_b"] = metrics["b"].accuracy
    row[f"{prefix}acc_gap"] = metrics["a"].accuracy - metrics["b"].accuracy
    row[f"{prefix}loss_gap"] = metrics["a"].loss - metrics["b"].loss


def _has_batch_norm(model: nn.Module) -> bool:
    return any(isinstance(module, nn.modules.batchnorm._BatchNorm) for module in model.modules())


@torch.no_grad()
def _load_interpolation(model: nn.Module, state_a: dict[str, torch.Tensor], state_b: dict[str, torch.Tensor],
                        alpha: float) -> None:
    """Load (1 - alpha) * theta_a + alpha * theta_b; integer buffers come from the nearer endpoint."""
    mixed = {}
    for name, value_a in state_a.items():
        value_b = state_b[name]
        if value_a.is_floating_point():
            mixed[name] = torch.lerp(value_a, value_b, alpha)
        else:
            mixed[name] = value_a if alpha < 0.5 else value_b
    model.load_state_dict(mixed, strict=True)


INTERPOLATION_MODES = ("recompute_a", "recompute_b", "recompute_union", "interpolate")


def _interpolation_modes(value: str) -> list[str]:
    modes = [mode.strip() for mode in value.split(",") if mode.strip()]
    unknown = [mode for mode in modes if mode not in INTERPOLATION_MODES]
    if not modes or unknown:
        raise ValueError(f"--interpolation_bn takes a comma-separated subset of {INTERPOLATION_MODES}; got {value!r}")
    return list(dict.fromkeys(modes))


def _interpolate(model: nn.Module, state_a, state_b, eval_loaders, criterion, *, bundle, device, args,
                 csv_path: Path) -> list[dict[str, Any]]:
    modes = _interpolation_modes(args.interpolation_bn)
    if not _has_batch_norm(model) and modes != ["interpolate"]:
        logger.info("model has no BatchNorm; recompute modes skipped")
        modes = ["interpolate"]
    alphas = [index / (args.interpolation_points - 1) for index in range(args.interpolation_points)]
    fields = ["bn_mode", "alpha", "loss_a", "loss_b", "acc_a", "acc_b", "acc_gap", "loss_gap",
              "abs_acc_gap", "abs_loss_gap", "mean_loss", "mean_acc"]
    rows: list[dict[str, Any]] = []
    for mode in modes:
        for alpha in alphas:
            _load_interpolation(model, state_a, state_b, alpha)
            if mode != "interpolate":
                sources = {"recompute_a": ["a"], "recompute_b": ["b"], "recompute_union": ["a", "b"]}[mode]
                recompute_batch_norm_statistics(model, [eval_loaders[source] for source in sources], device,
                                                _move_batch, args.bn_recompute_batches)
            metrics = {partition: evaluate_partition(
                model, eval_loaders[partition], criterion, device=device, modular=bundle.modular,
                eq_position=bundle.eq_position, precision=args.eval_precision,
            ) for partition in SIDES}
            row: dict[str, Any] = {"bn_mode": mode, "alpha": alpha}
            _fill_metrics(row, "", metrics)
            row["abs_acc_gap"] = abs(row["acc_gap"])
            row["abs_loss_gap"] = abs(row["loss_gap"])
            row["mean_loss"] = 0.5 * (row["loss_a"] + row["loss_b"])
            row["mean_acc"] = 0.5 * (row["acc_a"] + row["acc_b"])
            rows.append(row)
            _write_csv(csv_path, rows, fields)
            logger.info("interpolation bn=%s alpha=%.3f acc_a=%.4f acc_b=%.4f acc_gap=%+.4f "
                        "loss_a=%.4g loss_b=%.4g loss_gap=%+.4g", mode, alpha, row["acc_a"], row["acc_b"],
                        row["acc_gap"], row["loss_a"], row["loss_b"], row["loss_gap"])
    return rows


def _interpolation_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    summary = {}
    for mode in sorted({row["bn_mode"] for row in rows}):
        path = [row for row in rows if row["bn_mode"] == mode]
        middle = min(path, key=lambda row: abs(row["alpha"] - 0.5))
        endpoint_mean_loss = 0.5 * (path[0]["mean_loss"] + path[-1]["mean_loss"])
        endpoint_mean_acc = 0.5 * (path[0]["mean_acc"] + path[-1]["mean_acc"])
        summary[mode] = {
            "endpoint_M_a": {key: path[0][key] for key in ("loss_a", "loss_b", "acc_a", "acc_b", "acc_gap", "loss_gap")},
            "endpoint_M_b": {key: path[-1][key] for key in ("loss_a", "loss_b", "acc_a", "acc_b", "acc_gap", "loss_gap")},
            "midpoint": {key: middle[key] for key in ("alpha", "loss_a", "loss_b", "acc_a", "acc_b",
                                                       "acc_gap", "loss_gap", "mean_loss", "mean_acc")},
            "max_mean_loss": max(row["mean_loss"] for row in path),
            "min_mean_acc": min(row["mean_acc"] for row in path),
            # Barriers relative to the straight line between the endpoint means.
            "mean_loss_barrier": max(row["mean_loss"] - ((1 - row["alpha"]) * path[0]["mean_loss"]
                                                        + row["alpha"] * path[-1]["mean_loss"]) for row in path),
            "mean_acc_barrier": max(((1 - row["alpha"]) * path[0]["mean_acc"] + row["alpha"] * path[-1]["mean_acc"])
                                    - row["mean_acc"] for row in path),
            "endpoint_mean_loss": endpoint_mean_loss,
            "endpoint_mean_acc": endpoint_mean_acc,
        }
    return summary


def _interpolation_settings(args) -> dict[str, Any]:
    return {"points": args.interpolation_points, "bn_modes": _interpolation_modes(args.interpolation_bn),
            "bn_recompute_batches_per_half": args.bn_recompute_batches,
            "bn_recompute": "cumulative average over train-mode forwards of the evaluation (clean) loader"}


def _evaluate_only(args, *, bundle, criterion, model, eval_loaders, device, git_provenance,
                   eval_batch_size) -> None:
    """Interpolate the saved final models of a finished run."""
    run_folder = Path(args.evaluate_only).resolve()
    saved_permutation = torch.load(run_folder / "split_permutation.pt")
    if not torch.equal(saved_permutation, bundle.permutation):
        raise ValueError(f"the dataset split differs from {run_folder}/split_permutation.pt; "
                         "pass the run's --dataset/--split_seed/--odd_size_policy")
    states = {}
    for side in SIDES:
        state, model_type, _ = load_model_state_file(str(run_folder / f"final_M_{side}.model.pt"), map_location=device)
        if model_type != bundle.ml_setup.model_type.name:
            raise ValueError(f"run model {model_type!r} differs from --model_type {bundle.ml_setup.model_type.name!r}")
        states[side] = state
    output_folder = Path(args.output_folder_name) if args.output_folder_name else run_folder / "reevaluation"
    output_folder = output_folder if output_folder.is_absolute() else Path.cwd() / output_folder
    output_folder.mkdir(parents=True, exist_ok=False)
    (output_folder / "command.txt").write_text(" ".join([sys.executable, *sys.argv]), encoding="utf-8")
    logger.info("evaluate only: %s -> %s", run_folder, output_folder)
    start = time.perf_counter()
    try:
        rows = _interpolate(model, states["a"], states["b"], eval_loaders, criterion, bundle=bundle, device=device,
                            args=args, csv_path=output_folder / "interpolation.csv")
    finally:
        close_dali_loaders(*eval_loaders.values())
    summary = {
        "schema_version": 1,
        "script": "misalignment_measurement_4 --evaluate_only",
        "source_run": str(run_folder),
        "git_provenance": git_provenance,
        "dataset": bundle.dataset_name,
        "model_type": bundle.ml_setup.model_type.name,
        "split_seed": args.split_seed,
        "eval_batch_size": eval_batch_size,
        "evaluation_augmentation_config": describe_augmentation(args.dataset, 0),
        "interpolation_settings": _interpolation_settings(args),
        "runtime": {"device": str(device), "eval_precision": args.eval_precision,
                    "interpolation_seconds": time.perf_counter() - start},
        "interpolation": _interpolation_summary(rows),
    }
    with open(output_folder / "summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, default=str)
    logger.info("finished; results written to %s", output_folder)


def main() -> None:
    args = parse_args()
    if int(os.environ.get("WORLD_SIZE", "1")) > 1:
        raise RuntimeError("misalignment_measurement_4 runs on a single device")
    if args.interpolation_points < 2:
        raise ValueError("--interpolation_points must be at least 2")
    if args.eval_every <= 0:
        raise ValueError("--eval_every must be positive")
    if args.dataset == "modular" and not args.dataset_path:
        raise ValueError("--dataset_path is required for --dataset modular")
    _interpolation_modes(args.interpolation_bn)
    if args.num_threads is not None:
        torch.set_num_threads(max(1, args.num_threads))
    setup_logging(logger, "main")
    setup_logging(mm2.logger, "main")
    if args.random_seed is None:
        args.random_seed = secrets.randbelow(2**31)
        logger.info("random seed not given; drew random_seed = %d", args.random_seed)
    if args.split_seed is None:
        args.split_seed = args.random_seed
    logger.info("random_seed = %d split_seed = %d", args.random_seed, args.split_seed)
    p_function = _compile_gradient_weight_expression(args.p, name="p")
    for fraction in (0.0, 1.0):
        if p_function(fraction) > 1.0:
            raise ValueError(f"--p must stay in [0, 1]; got {p_function(fraction):g} at f={fraction:g}")
    set_seed(args.random_seed)
    git_provenance = _git_provenance()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is unavailable")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                          else args.device if args.device != "auto" else "cpu")
    logger.info("device = %s", device)
    loader_backend = resolve_loader_backend(args.dataset, args.loader_backend)
    augmentation_config = describe_augmentation(args.dataset, args.augmentation)
    clean_config = describe_augmentation(args.dataset, 0)

    bundle = load_dataset_bundle(args)
    criterion = _resolve_criterion(bundle.ml_setup.criterion, args.label_smoothing)
    model_a = bundle.ml_setup.model.to(device)
    initial_state = {name: value.detach().cpu().clone() for name, value in model_a.state_dict().items()}
    model_b = copy.deepcopy(model_a)
    interpolation_model = copy.deepcopy(model_a)
    if args.batch_size is not None:
        batch_size = args.batch_size
    elif bundle.modular:
        batch_size = min(len(bundle.partition_a), 65536)
    else:
        batch_size = int(getattr(bundle.ml_setup, "default_batch_size", 64) or 64)
    sampler_shuffle = args.shuffle and not bundle.modular
    # Same per-half seeds as version 2, so each half's batch order matches it.
    seeds = {"a": args.random_seed + 101, "b": args.random_seed + 202}
    partitions = {"a": bundle.partition_a, "b": bundle.partition_b}
    clean_partitions = {
        "a": bundle.flatness_partition_a if bundle.flatness_partition_a is not None else bundle.partition_a,
        "b": bundle.flatness_partition_b if bundle.flatness_partition_b is not None else bundle.partition_b,
    }
    eval_batch_size = args.eval_batch_size or batch_size
    eval_workers = args.num_workers if args.eval_num_workers is None else args.eval_num_workers
    eval_loaders = {s: _build_loader(
        clean_partitions[s], eval_batch_size, device=device, num_workers=eval_workers, seed=seeds[s],
        prefetch_factor=args.prefetch_factor, loader_backend=loader_backend, collate_fn=bundle.collate_fn,
        augmentation_config=clean_config, is_train=False,
    ) for s in SIDES}
    if bundle.modular:
        eval_loaders = {s: _DeviceCachedLoader(eval_loaders[s], device) for s in SIDES}

    if args.evaluate_only is not None:
        _evaluate_only(args, bundle=bundle, criterion=criterion, model=interpolation_model,
                       eval_loaders=eval_loaders, device=device, git_provenance=git_provenance,
                       eval_batch_size=eval_batch_size)
        return

    loaders = {s: _build_loader(
        partitions[s], batch_size, device=device, num_workers=args.num_workers, seed=seeds[s],
        prefetch_factor=args.prefetch_factor, loader_backend=loader_backend, collate_fn=bundle.collate_fn,
        augmentation_config=augmentation_config, shuffle=sampler_shuffle,
    ) for s in SIDES}
    if bundle.modular:
        loaders = {s: _DeviceCachedLoader(loaders[s], device, shuffle=args.shuffle, seed=seeds[s]) for s in SIDES}

    _, _, default_epochs = build_optimizer_and_scheduler(
        bundle.ml_setup, model_a, bundle.partition_a, batch_size=batch_size, preset=args.optimizer_preset,
        epochs=args.epochs, learning_rate=args.learning_rate, weight_decay=args.weight_decay,
        optimizer=args.optimizer, scheduler=args.scheduler, warmup_epochs=args.warmup_epochs,
    )
    epochs = args.epochs if args.epochs is not None else int(default_epochs)
    output_folder = Path(args.output_folder_name) if args.output_folder_name else Path(
        f"misalignment_measurement_4_{datetime.now(timezone.utc).strftime('%Y-%m-%d_%H-%M-%S_%f')}")
    output_folder = output_folder if output_folder.is_absolute() else Path.cwd() / output_folder
    output_folder.mkdir(parents=True, exist_ok=False)
    (output_folder / "command.txt").write_text(" ".join([sys.executable, *sys.argv]), encoding="utf-8")
    torch.save(bundle.permutation, output_folder / "split_permutation.pt")
    model_type_name = bundle.ml_setup.model_type.name
    dataset_type_name = bundle.dataset_type_name
    save_model_state(str(output_folder / "initial.model.pt"), initial_state, model_type_name, dataset_type_name)
    logger.info("dataset=%s source_examples=%d half_size=%d augmentation=%s batch_size=%d eval_batch_size=%d "
                "epochs=%d p=%s", bundle.dataset_name, bundle.source_examples, len(bundle.partition_a),
                args.augmentation, batch_size, eval_batch_size, epochs, args.p)

    sides = {"a": _Side("a", model_a, args, bundle, batch_size, epochs, device),
             "b": _Side("b", model_b, args, bundle, batch_size, epochs, device)}
    optimizer_config = getattr(sides["a"].optimizer, "misalignment_config", None)
    logger.info("optimizer: %s", optimizer_config)
    try:
        rows = _train_two_models(sides, loaders, eval_loaders, criterion, bundle=bundle, device=device,
                                 epochs=epochs, p_function=p_function, args=args,
                                 csv_path=output_folder / "optimization.csv")
    finally:
        close_dali_loaders(*loaders.values())
    state_a = {name: value.detach().clone() for name, value in model_a.state_dict().items()}
    state_b = {name: value.detach().clone() for name, value in model_b.state_dict().items()}
    save_model_state(str(output_folder / "final_M_a.model.pt"), {k: v.cpu() for k, v in state_a.items()},
                     model_type_name, dataset_type_name)
    save_model_state(str(output_folder / "final_M_b.model.pt"), {k: v.cpu() for k, v in state_b.items()},
                     model_type_name, dataset_type_name)
    del sides, model_a, model_b
    if device.type == "cuda":
        torch.cuda.empty_cache()

    interpolation_start = time.perf_counter()
    try:
        interpolation_rows = _interpolate(interpolation_model, state_a, state_b, eval_loaders, criterion,
                                          bundle=bundle, device=device, args=args,
                                          csv_path=output_folder / "interpolation.csv")
    finally:
        close_dali_loaders(*eval_loaders.values())
    interpolation_seconds = time.perf_counter() - interpolation_start
    final_row = rows[-1]
    summary = {
        "schema_version": 1,
        "script": "misalignment_measurement_4",
        "git_provenance": git_provenance,
        "procedure": {
            "M_a_update": "normalized(p * G_a - (1 - p) * G_b), rescaled to |G_a| per parameter tensor",
            "M_b_update": "normalized(p * G_b - (1 - p) * G_a), rescaled to |G_b| per parameter tensor",
            "batches": "one batch from each half per step, shared by both models; gradients at each model's own weights",
            "interpolation": "theta(alpha) = (1 - alpha) * theta_a + alpha * theta_b",
            "gaps": "metric on half A minus metric on half B",
            "evaluation_transform": "deterministic level-0 (clean) transform",
        },
        "dataset": bundle.dataset_name,
        "dataset_type": dataset_type_name,
        "model_type": model_type_name,
        "model_preset": bundle.model_preset,
        "source_examples": bundle.source_examples,
        "half_examples": len(bundle.partition_a),
        "excluded_source_indices": bundle.excluded_indices.tolist(),
        "split_seed": args.split_seed,
        "random_seed": args.random_seed,
        "augmentation": _parse_augmentation(args.augmentation),
        "augmentation_config": augmentation_config,
        "evaluation_augmentation_config": clean_config,
        "training_order": ORDER_RNG if sampler_shuffle else "fixed partition order",
        "p": args.p,
        "batch_size": batch_size,
        "eval_batch_size": eval_batch_size,
        "epochs": epochs,
        "epoch_evaluation": "last_10_percent" if args.eval_last_10_percent else f"every {args.eval_every} epochs",
        "interpolation_settings": _interpolation_settings(args),
        "freeze_bn_on_ascent": args.freeze_bn_on_ascent,
        "criterion": {"type": type(criterion).__name__, "label_smoothing": getattr(criterion, "label_smoothing", None)},
        "optimizer": optimizer_config,
        "runtime": {"device": str(device), "loader_backend": loader_backend, "torch_compile": args.torch_compile,
                    "amp": bool(args.amp and device.type == "cuda"), "eval_precision": args.eval_precision,
                    "interpolation_seconds": interpolation_seconds},
        "final": {
            "M_a": {key[3:]: final_row[key] for key in final_row if key.startswith("Ma_")},
            "M_b": {key[3:]: final_row[key] for key in final_row if key.startswith("Mb_")},
            "parameter_distance": final_row["parameter_distance"],
        },
        "interpolation": _interpolation_summary(interpolation_rows),
        "files": {"optimization": "optimization.csv", "interpolation": "interpolation.csv",
                  "initial_model": "initial.model.pt", "final_M_a": "final_M_a.model.pt",
                  "final_M_b": "final_M_b.model.pt", "split_permutation": "split_permutation.pt"},
    }
    with open(output_folder / "summary.json", "w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2, default=str)
    logger.info("finished; results written to %s", output_folder)


if __name__ == "__main__":
    main()
