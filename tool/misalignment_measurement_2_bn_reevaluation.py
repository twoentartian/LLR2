#!/usr/bin/env python3
"""Re-evaluate the final models of a misalignment_measurement_2 run with recomputed BatchNorm statistics.

Before ``--freeze_bn_on_ascent``, version 2 updated the BatchNorm running
statistics on both halves, while the weights fit only the train half. Its
reported accuracies and gaps used those stored statistics. This script loads
each direction's final model and evaluates it on both clean halves with

* ``stored``: the running statistics saved with the model;
* ``recompute_train``: statistics recomputed from the train (descended) half,
  as ordinary training would have kept them -- the corrected measurement;
* ``recompute_val``: statistics recomputed from the val (ascended) half.

The run's dataset, model and split come from its command.txt; the split is
checked against its split_permutation.pt. Evaluation uses the deterministic
level-0 transform, also for runs trained with augmentation, so ``stored`` can
differ from the training CSV of such runs, whose evaluation reused the
augmented training loader.

Usage::

    python misalignment_measurement_2_bn_reevaluation.py RUN_DIR -o OUTPUT_DIR [--bn_recompute_batches 100]
"""
from __future__ import annotations

import argparse
import csv
import json
import shlex
import sys
import time
from pathlib import Path

import torch

import misalignment_measurement_2 as mm2
from misalignment.augmentation import describe_augmentation
from misalignment.batch_norm import batch_norm_modules, recompute_batch_norm_statistics
from misalignment.dali_loader import close_dali_loaders, resolve_loader_backend
from py_src.model_opti_save_load import load_model_state_file
from py_src.util import set_seed, setup_logging

DIRECTIONS = {"a_as_train_b_as_val": ("a", "b"), "b_as_train_a_as_val": ("b", "a")}
MODES = ("stored", "recompute_train", "recompute_val")
# Options of the original command that only concern training, output or loading speed.
DROPPED_OPTIONS = {"--output_folder_name": 1, "-o": 1, "--num_workers": 1, "--eval_num_workers": 1,
                   "--eval_batch_size": 1, "--device": 1}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("run_dir", help="misalignment_measurement_2 output folder (command.txt, final_*.model.pt)")
    parser.add_argument("--output_folder_name", "-o", required=True)
    parser.add_argument("--bn_recompute_batches", type=int, default=-1,
                        help="batches of the source half for recomputing statistics (-1: all)")
    parser.add_argument("--eval_batch_size", type=int, default=None, help="default: the run's batch size")
    parser.add_argument("--num_workers", type=int, default=8)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--progress", action=argparse.BooleanOptionalAction, default=None)
    return parser.parse_args()


def _original_arguments(run_dir: Path) -> list[str]:
    tokens = shlex.split((run_dir / "command.txt").read_text(encoding="utf-8"))
    script = next(index for index, token in enumerate(tokens) if token.endswith("misalignment_measurement_2.py"))
    kept, index = [], script + 1
    while index < len(tokens):
        token = tokens[index]
        name = token.split("=", 1)[0]
        if name in DROPPED_OPTIONS:
            index += 1 if "=" in token else 1 + DROPPED_OPTIONS[name]
            continue
        kept.append(token)
        index += 1
    return kept


def _last_evaluated_row(path: Path) -> dict[str, float]:
    if not path.exists():
        return {}
    rows = [row for row in csv.DictReader(path.open()) if float(row.get("evaluated", 1) or 0) == 1.0]
    if not rows:
        return {}
    keep = ("epoch", "train_accuracy", "val_accuracy", "loss_a", "loss_b")
    return {key: float(rows[-1][key]) for key in keep if key in rows[-1]}


def main() -> None:
    options = parse_args()
    run_dir = Path(options.run_dir).resolve()
    output = Path(options.output_folder_name).resolve()
    original = _original_arguments(run_dir)
    sys.argv = ["misalignment_measurement_2.py", *original, "--num_workers", str(options.num_workers)]
    args = mm2.parse_args()
    setup_logging(mm2.logger, "main")
    summary = json.loads((run_dir / "summary.json").read_text()) if (run_dir / "summary.json").exists() else {}
    if args.random_seed is None:
        args.random_seed = summary["random_seed"]
    if args.split_seed is None:
        args.split_seed = summary.get("split_seed", args.random_seed)
    set_seed(args.random_seed)
    device = torch.device("cuda" if options.device == "auto" and torch.cuda.is_available()
                          else options.device if options.device != "auto" else "cpu")
    loader_backend = resolve_loader_backend(args.dataset, args.loader_backend)
    bundle = mm2.load_dataset_bundle(args)
    if not torch.equal(torch.load(run_dir / "split_permutation.pt"), bundle.permutation):
        raise ValueError(f"the dataset split differs from {run_dir}/split_permutation.pt")
    model = bundle.ml_setup.model.to(device)
    if not batch_norm_modules(model):
        raise ValueError(f"{bundle.ml_setup.model_type.name} has no BatchNorm layers; nothing to re-evaluate")
    criterion = mm2._resolve_criterion(bundle.ml_setup.criterion, args.label_smoothing)
    batch_size = options.eval_batch_size or args.batch_size or int(
        getattr(bundle.ml_setup, "default_batch_size", 64) or 64)
    clean = describe_augmentation(args.dataset, 0)
    partitions = {
        "a": bundle.flatness_partition_a if bundle.flatness_partition_a is not None else bundle.partition_a,
        "b": bundle.flatness_partition_b if bundle.flatness_partition_b is not None else bundle.partition_b,
    }
    seeds = {"a": args.random_seed + 101, "b": args.random_seed + 202}
    loaders = {side: mm2._build_loader(
        partitions[side], batch_size, device=device, num_workers=options.num_workers, seed=seeds[side],
        prefetch_factor=args.prefetch_factor, loader_backend=loader_backend, collate_fn=bundle.collate_fn,
        augmentation_config=clean, is_train=False,
    ) for side in ("a", "b")}
    output.mkdir(parents=True, exist_ok=False)
    (output / "command.txt").write_text(shlex.join([sys.executable, *map(str, sys.orig_argv[1:])]), encoding="utf-8")
    mm2.logger.info("re-evaluating %s -> %s (batch_size=%d, recompute batches=%d)", run_dir, output,
                    batch_size, options.bn_recompute_batches)
    rows = []
    start = time.perf_counter()
    try:
        for direction, (train_side, val_side) in DIRECTIONS.items():
            path = run_dir / f"final_{direction}.model.pt"
            if not path.exists():
                continue
            state, model_type, _ = load_model_state_file(str(path), map_location=device)
            if model_type != bundle.ml_setup.model_type.name:
                raise ValueError(f"{path} holds {model_type!r}, the command builds {bundle.ml_setup.model_type.name!r}")
            reported = _last_evaluated_row(run_dir / f"optimization_{direction}.csv")
            for mode in MODES:
                model.load_state_dict(state, strict=True)
                if mode != "stored":
                    source = train_side if mode == "recompute_train" else val_side
                    recompute_batch_norm_statistics(model, [loaders[source]], device, mm2._move_batch,
                                                    options.bn_recompute_batches)
                metrics = {side: mm2.evaluate_partition(
                    model, loaders[side], criterion, device=device, modular=bundle.modular,
                    eq_position=bundle.eq_position, precision=args.eval_precision,
                    progress_enabled=options.progress, progress_label=f"{direction} {mode} eval {side}",
                ) for side in (train_side, val_side)}
                train, val = metrics[train_side], metrics[val_side]
                row = {"direction": direction, "bn": mode,
                       "train_accuracy": train.accuracy, "val_accuracy": val.accuracy,
                       "accuracy_gap": train.accuracy - val.accuracy,
                       "train_loss": train.loss, "val_loss": val.loss, "loss_gap": val.loss - train.loss,
                       **{f"reported_{key}": value for key, value in reported.items()}}
                rows.append(row)
                mm2.logger.info("%s bn=%s train_acc=%.4f val_acc=%.4f acc_gap=%.4f train_loss=%.4g val_loss=%.4g",
                                direction, mode, train.accuracy, val.accuracy, row["accuracy_gap"],
                                train.loss, val.loss)
    finally:
        close_dali_loaders(*loaders.values())
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (output / "bn_reevaluation.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    payload = {
        "source_run": str(run_dir), "dataset": bundle.dataset_name, "model_type": bundle.ml_setup.model_type.name,
        "split_seed": args.split_seed, "eval_batch_size": batch_size, "eval_precision": args.eval_precision,
        "evaluation_augmentation_config": clean, "bn_recompute_batches": options.bn_recompute_batches,
        "bn_recompute": "cumulative average over train-mode forwards of the clean evaluation loader",
        "git_provenance": mm2._git_provenance(), "seconds": time.perf_counter() - start, "rows": rows,
    }
    (output / "bn_reevaluation.json").write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    mm2.logger.info("finished; results written to %s", output)


if __name__ == "__main__":
    main()
