from __future__ import annotations

from datetime import timedelta
from fractions import Fraction
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader, Subset, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tool"))
import misalignment_constrained as constrained
import misalignment_measurement_2 as version2
from misalignment.source_fingerprint import UnsupportedDataset, bundle_source_fingerprint

CPU = torch.device("cpu")
FAST_TRAINING = ["--dataset", "mnist", "--device", "cpu", "--num_workers", "0", "--no-compile", "--no-amp",
                 "--no-progress", "--random_seed", "123", "--split_seed", "456", "--epochs", "2",
                 "--batch_size", "4"]


def toy_bundle(reorder: bool = False):
    generator = torch.Generator().manual_seed(17)
    inputs = torch.randn(10, 2, generator=generator)
    a = TensorDataset(inputs, torch.arange(10) % 2)
    b = TensorDataset(inputs * 1.5 + 0.3, 1 - torch.arange(10) % 2)
    if reorder:  # same length and positions, rows reversed
        a = TensorDataset(*(tensor.flip(0) for tensor in a.tensors))
    torch.manual_seed(5)
    model = nn.Sequential(nn.Linear(2, 4), nn.BatchNorm1d(4), nn.Dropout(.2), nn.Linear(4, 2))
    return version2.DatasetBundle(
        partition_a=a, partition_b=b,
        ml_setup=SimpleNamespace(model=model, criterion=nn.CrossEntropyLoss(), model_type=SimpleNamespace(name="toy")),
        dataset_name="mnist", dataset_type_name="mnist", source_examples=20,
        permutation=torch.randperm(20, generator=torch.Generator().manual_seed(456)),
        excluded_indices=torch.empty(0, dtype=torch.long), modular=False,
    )


def optimizer_builder(setup, model, partition, **kwargs):
    optimizer = torch.optim.SGD(model.parameters(), lr=.05, momentum=.9)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=2, gamma=.9)
    return optimizer, scheduler, kwargs.get("epochs") or 2


class Denoiser(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(3, 3)

    def forward(self, x, timesteps, condition):
        return self.linear(x)


class ToyDiffusion(nn.Module):
    """Has version 2's vendored-DDPM interface: no accuracy, random timestep and noise."""

    def __init__(self):
        super().__init__()
        self.model = Denoiser()
        self.num_timesteps = 4
        self.loss_type = "l2"

    def perturb_x(self, x, timesteps, noise):
        return x + noise * (timesteps.float()[:, None] + 1) / 4

    def forward(self, x):  # training forward; the search never calls it
        raise AssertionError("the search must use fixed draws")


def classification_partitions(batch_size=3):
    bundle = toy_bundle()
    return bundle, {side: constrained.Partition(DataLoader(getattr(bundle, f"partition_{side}"), batch_size=batch_size),
                                                10) for side in ("a", "b")}


def state_equal(first: dict, second: dict) -> bool:
    return first.keys() == second.keys() and all(torch.equal(first[key], second[key]) for key in first)


def folder_digest(folder: Path) -> dict[str, str]:
    return {str(path.relative_to(folder)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted(folder.rglob("*")) if path.is_file()}


def uneven_shard_worker(rank, init_method):
    torch.set_num_threads(1)
    torch.distributed.init_process_group("gloo", init_method=init_method, rank=rank, world_size=2,
                                         timeout=timedelta(seconds=45))
    try:
        torch.manual_seed(0)
        model = nn.Linear(2, 3)
        criterion = nn.CrossEntropyLoss()
        for size in (5, 1):
            x = torch.arange(size * 2, dtype=torch.float32).reshape(size, 2) / 10
            y = torch.arange(size) % 3
            dataset = TensorDataset(x, y)
            loader = DataLoader(dataset, batch_size=2, sampler=constrained.distributed.EvaluationSampler(dataset))
            result = constrained.partition_pass(model, loader, criterion, size=size, device=CPU,
                                                parameters=list(model.parameters()))
            expected = torch.autograd.grad(criterion(model(x), y), list(model.parameters()))
            assert result.examples == size
            assert abs(result.loss - float(criterion(model(x), y))) < 1e-6
            for actual, reference in zip(result.gradients, expected, strict=True):
                torch.testing.assert_close(actual, reference)
    finally:
        torch.distributed.destroy_process_group()


class ScriptedPasses:
    """Replaces partition_pass with a fixed sequence of (loss, accuracy) results, counted over 100 units."""

    def __init__(self, parameters, script):
        self.parameters = parameters
        self.script = list(script)

    def __call__(self, model, loader, criterion, *, parameters=None, **kwargs):
        loss, accuracy = self.script.pop(0)
        gradients = None
        if parameters is not None:
            gradients = [torch.ones_like(parameter) for parameter in parameters]
        correct = round(accuracy * 100)
        return constrained.PassResult(loss=loss, accuracy=correct / 100, examples=100, gradients=gradients,
                                      correct=correct, units=100)


class TestPartitionPasses(unittest.TestCase):
    def test_accumulated_gradient_matches_full_batch_with_partial_batch(self):
        bundle, partitions = classification_partitions(batch_size=3)  # 3 + 3 + 3 + 1
        model = bundle.ml_setup.model
        parameters = list(model.parameters())
        for parameter in parameters:
            parameter.grad = torch.full_like(parameter, 7.)
        result = constrained.partition_pass(model, partitions["a"].loader, nn.CrossEntropyLoss(), size=10,
                                            device=CPU, parameters=parameters)
        model.eval()
        x, y = bundle.partition_a.tensors
        expected_loss = nn.CrossEntropyLoss()(model(x), y)
        expected = torch.autograd.grad(expected_loss, parameters)
        self.assertEqual(result.examples, 10)
        self.assertAlmostEqual(result.loss, float(expected_loss), places=6)
        self.assertAlmostEqual(result.accuracy, float((model(x).argmax(1) == y).float().mean()), places=6)
        for actual, reference, parameter in zip(result.gradients, expected, parameters, strict=True):
            torch.testing.assert_close(actual, reference)
            self.assertTrue(torch.equal(parameter.grad, torch.full_like(parameter, 7.)))

    def test_repeated_evaluation_is_deterministic_and_matches_the_gradient_pass(self):
        bundle, partitions = classification_partitions()
        model = bundle.ml_setup.model
        model.train()  # the pass must switch to eval mode: dropout and BN statistics off
        buffers = [buffer.clone() for buffer in model.buffers()]
        first = constrained.partition_pass(model, partitions["a"].loader, nn.CrossEntropyLoss(), size=10, device=CPU)
        second = constrained.partition_pass(model, partitions["a"].loader, nn.CrossEntropyLoss(), size=10, device=CPU,
                                            parameters=list(model.parameters()))
        self.assertEqual((first.loss, first.accuracy), (second.loss, second.accuracy))
        self.assertFalse(model.training)
        for before, after in zip(buffers, model.buffers(), strict=True):
            self.assertTrue(torch.equal(before, after))

    def test_task_without_accuracy_uses_fixed_draws(self):
        torch.manual_seed(1)
        model = ToyDiffusion()
        dataset = TensorDataset(torch.randn(7, 3), torch.zeros(7))
        loader = DataLoader(dataset, batch_size=3)
        passes = [constrained.partition_pass(model, loader, None, size=7, device=CPU, accuracy_defined=False,
                                             parameters=list(model.parameters()) if grad else None)
                  for grad in (False, True, False)]
        self.assertIsNone(passes[0].accuracy)
        self.assertEqual(passes[0].loss, passes[1].loss)
        self.assertEqual(passes[0].loss, passes[2].loss)
        # Same draws as version 2's evaluation, so the measured losses agree.
        reference = version2.evaluate_partition(model, loader, None, device=CPU, modular=False, eq_position=None,
                                                precision="fp32")
        self.assertAlmostEqual(passes[0].loss, reference.loss, places=6)
        # The gradient is that of exactly this loss.
        generator = torch.Generator().manual_seed(version2.DIFFUSION_EVAL_SEED)
        total = 0
        for images, _ in loader:
            total = total + version2._diffusion_example_losses(model, images, generator).sum() / 7
        expected = torch.autograd.grad(total, list(model.parameters()))
        for actual, reference in zip(passes[1].gradients, expected, strict=True):
            torch.testing.assert_close(actual, reference)

    def test_distributed_pass_visits_every_example_once(self):
        with tempfile.TemporaryDirectory() as directory:
            init_method = (Path(directory) / "rendezvous").as_uri()
            torch.multiprocessing.spawn(uneven_shard_worker, args=(init_method,), nprocs=2, join=True)


class TestSearch(unittest.TestCase):
    def search(self, model, partitions, settings, **kwargs):
        rows = []
        result = constrained.run_search(model, partitions["a"], partitions["b"], nn.CrossEntropyLoss(),
                                        device=CPU, settings=settings, record=rows.append, **kwargs)
        return result, rows

    def test_accepted_steps_are_feasible_and_raise_the_y_loss(self):
        bundle, partitions = classification_partitions()
        model = bundle.ml_setup.model
        start = constrained.partition_pass(model, partitions["a"].loader, nn.CrossEntropyLoss(), size=10, device=CPU)
        settings = constrained.SearchSettings(train_loss_max=start.loss + 0.05, probe_steps=6, probe_step_rel=0.05)
        result, rows = self.search(model, partitions, settings)
        accepted = [row for row in rows if row.get("accepted") and row["event"] in ("baseline", "trial")]
        self.assertGreater(result.accepted_steps, 0)
        self.assertEqual(len(accepted), result.accepted_steps + 1)
        losses = [row["y_loss"] for row in accepted]
        self.assertEqual(losses, sorted(losses))
        self.assertEqual(len(set(losses)), len(losses))
        self.assertTrue(all(row["x_loss"] <= settings.train_loss_max for row in accepted))
        self.assertEqual(result.best_y_loss.y_loss, losses[-1])
        self.assertAlmostEqual(result.final["y_loss"], losses[-1])
        self.assertEqual(rows[-1]["event"], "stop")

    def test_infeasible_start_records_metrics_and_no_search(self):
        bundle, partitions = classification_partitions()
        settings = constrained.SearchSettings(train_loss_max=1e-6)
        result, rows = self.search(bundle.ml_setup.model, partitions, settings)
        self.assertEqual(result.status, "baseline_infeasible")
        self.assertIsNone(result.best_y_loss)
        self.assertIsNone(result.best_y_accuracy)
        self.assertGreater(result.baseline["x_loss"], 1e-6)
        self.assertEqual([row["event"] for row in rows], ["baseline", "stop"])

    def test_accuracy_constraint_alone_can_make_the_start_infeasible(self):
        bundle, partitions = classification_partitions()
        settings = constrained.SearchSettings(train_loss_max=100., train_accuracy_min=1.0)
        start = constrained.partition_pass(bundle.ml_setup.model, partitions["a"].loader, nn.CrossEntropyLoss(),
                                           size=10, device=CPU)
        result, _ = self.search(bundle.ml_setup.model, partitions, settings)
        self.assertEqual(result.status, "baseline_infeasible" if start.accuracy < 1.0 else "completed")

    def test_rejected_trials_restore_parameters_and_buffers_exactly(self):
        bundle, partitions = classification_partitions()
        model = bundle.ml_setup.model
        with torch.no_grad():
            model[1].running_mean.copy_(torch.tensor([.1, -.2, .3, .4]))
        before = {name: value.clone() for name, value in model.state_dict().items()}
        calls = {"count": 0}

        def baseline_only(x, y, settings, accuracy_defined):
            calls["count"] += 1
            return calls["count"] == 1

        settings = constrained.SearchSettings(train_loss_max=100., probe_steps=3, max_backtracks=3)
        with patch.object(constrained, "is_feasible", side_effect=baseline_only):
            result, rows = self.search(model, partitions, settings)
        self.assertEqual(result.stop_reason, "stalled")
        self.assertEqual(result.trials, 4)
        trial_rows = [row for row in rows if row["event"] == "trial"]
        self.assertEqual([row["step_size"] for row in trial_rows],
                         [trial_rows[0]["step_size"] / 2 ** k for k in range(4)])
        self.assertTrue(all(not row["accepted"] for row in trial_rows))
        self.assertTrue(state_equal(before, model.state_dict()))
        self.assertTrue(state_equal(result.best_y_loss.state, before))

    def test_parallel_gradients_without_slack_stop_without_moving(self):
        bundle = toy_bundle()
        same = constrained.Partition(DataLoader(bundle.partition_a, batch_size=4), 10)
        model = bundle.ml_setup.model
        start = constrained.partition_pass(model, same.loader, nn.CrossEntropyLoss(), size=10, device=CPU)
        before = {name: value.clone() for name, value in model.state_dict().items()}
        settings = constrained.SearchSettings(train_loss_max=start.loss, probe_steps=3)
        result, rows = self.search(model, {"a": same, "b": same}, settings)
        gradient_row = next(row for row in rows if row["event"] == "gradient")
        self.assertAlmostEqual(gradient_row["gradient_cosine"], 1.0, places=6)
        self.assertIn(result.stop_reason, ("zero_step", "no_representable_change", "stalled"))
        self.assertEqual(result.accepted_steps, 0)
        self.assertTrue(state_equal(before, model.state_dict()))

    def test_zero_x_gradient_does_not_suppress_the_y_step(self):
        torch.manual_seed(3)
        model = nn.Linear(2, 3, bias=False)
        x = constrained.Partition(DataLoader(TensorDataset(torch.zeros(6, 2), torch.arange(6) % 3), batch_size=4), 6)
        y = constrained.Partition(DataLoader(TensorDataset(torch.randn(6, 2), torch.arange(6) % 3), batch_size=4), 6)
        settings = constrained.SearchSettings(train_loss_max=math.log(3) + 1e-4, probe_steps=2, probe_step_rel=0.05)
        rows = []
        result = constrained.run_search(model, x, y, nn.CrossEntropyLoss(), device=CPU, settings=settings,
                                        record=rows.append)
        gradient_row = next(row for row in rows if row["event"] == "gradient")
        self.assertEqual(gradient_row["gradient_x_norm"], 0.0)
        self.assertIsNone(gradient_row["gradient_cosine"])
        self.assertEqual(result.accepted_steps, 2)
        self.assertTrue(all(row["projection_coefficient"] == 0.0 for row in rows if row["event"] == "trial"))

    def test_zero_y_gradient_stops(self):
        torch.manual_seed(3)
        model = nn.Linear(2, 3, bias=False)
        x = constrained.Partition(DataLoader(TensorDataset(torch.randn(6, 2), torch.arange(6) % 3)), 6)
        y = constrained.Partition(DataLoader(TensorDataset(torch.zeros(6, 2), torch.arange(6) % 3)), 6)
        result = constrained.run_search(model, x, y, nn.CrossEntropyLoss(), device=CPU,
                                        settings=constrained.SearchSettings(train_loss_max=100.))
        self.assertEqual(result.stop_reason, "zero_y_gradient")

    def test_step_below_float32_resolution_stops_cleanly(self):
        # No zero weights: a 1e-30 step then rounds away in every entry.
        bundle, partitions = classification_partitions()
        torch.manual_seed(3)
        model = nn.Linear(2, 2, bias=False)
        before = {name: value.clone() for name, value in model.state_dict().items()}
        settings = constrained.SearchSettings(train_loss_max=100., probe_step_rel=1e-30)
        result, _ = self.search(model, partitions, settings)
        self.assertEqual(result.stop_reason, "no_representable_change")
        self.assertEqual(result.trials, 0)
        self.assertTrue(state_equal(before, model.state_dict()))

    def test_rankings_are_separate_include_step_zero_and_keep_the_earliest_tie(self):
        model = nn.Linear(2, 2)
        parameters = list(model.parameters())
        partition = constrained.Partition(None, 10)
        script = [
            (0.10, 0.99), (1.0, 0.50),                 # step 0
            (0.10, 0.99), (1.0, 0.50),                 # iteration 1 gradients
            (0.11, 0.99), (0.9, 0.30),                 # trial 0: feasible, lower Y loss -> rejected, lowest Y acc
            (0.12, 0.99), (1.5, 0.60),                 # trial 1: accepted, highest Y loss
            (0.12, 0.99), (1.5, 0.60),                 # iteration 2 gradients
            (0.13, 0.99), (1.4, 0.30),                 # trial 0: ties the lowest Y acc later -> not taken
            (0.50, 0.99), (9.0, 0.10),                 # trial 1: infeasible X loss -> neither ranking
        ]
        settings = constrained.SearchSettings(train_loss_max=0.2, probe_steps=2, max_backtracks=1)
        with patch.object(constrained, "partition_pass", ScriptedPasses(parameters, script)):
            result = constrained.run_search(model, partition, partition, nn.CrossEntropyLoss(), device=CPU,
                                            settings=settings)
        self.assertEqual(result.stop_reason, "stalled")
        self.assertEqual((result.best_y_loss.iteration, result.best_y_loss.trial, result.best_y_loss.y_loss),
                         (1, 1, 1.5))
        self.assertEqual((result.best_y_accuracy.iteration, result.best_y_accuracy.trial,
                          result.best_y_accuracy.y_accuracy), (1, 0, 0.30))
        self.assertFalse(state_equal(result.best_y_loss.state, result.best_y_accuracy.state))

        with patch.object(constrained, "partition_pass", ScriptedPasses(parameters, [(0.1, 0.9), (1.0, 0.2)])):
            result = constrained.run_search(model, partition, partition, nn.CrossEntropyLoss(), device=CPU,
                                            settings=constrained.SearchSettings(train_loss_max=0.2, probe_steps=0))
        self.assertEqual((result.best_y_loss.iteration, result.best_y_accuracy.iteration), (0, 0))

    def test_task_without_accuracy_has_no_accuracy_ranking(self):
        torch.manual_seed(1)
        model = ToyDiffusion()
        x = constrained.Partition(DataLoader(TensorDataset(torch.randn(6, 3), torch.zeros(6)), batch_size=4), 6)
        y = constrained.Partition(DataLoader(TensorDataset(torch.randn(6, 3) * 2, torch.zeros(6)), batch_size=4), 6)
        start = constrained.partition_pass(model, x.loader, None, size=6, device=CPU, accuracy_defined=False)
        settings = constrained.SearchSettings(train_loss_max=start.loss * 1.5, probe_steps=2, probe_step_rel=0.01)
        result = constrained.run_search(model, x, y, None, device=CPU, settings=settings, accuracy_defined=False)
        self.assertEqual(result.status, "completed")
        self.assertIsNone(result.best_y_accuracy)
        self.assertIsNone(result.baseline["x_accuracy"])
        self.assertGreater(result.accepted_steps, 0)


class TestCommandLine(unittest.TestCase):
    def test_accuracy_constraint_is_rejected_for_tasks_without_accuracy(self):
        with self.assertRaisesRegex(constrained.ConfigurationError, "no accuracy"):
            constrained.parse_args(["--dataset", "cifar10", "--model_type", "ddpm_cifar10",
                                    "--train_loss_max", "0.1", "--train_accuracy_min", "0.5"])

    def test_option_validation(self):
        for extra in (["--train_accuracy_min", "1.5"], ["--probe_step_rel", "0"], ["--max_backtracks", "-1"],
                      ["--val_gradient_weight_function", "0.2"], ["--objective", "difference"]):
            with self.subTest(extra=extra), self.assertRaises(constrained.ConfigurationError):
                constrained.parse_args(["--dataset", "mnist", "--train_loss_max", "0.1", *extra])
        with self.assertRaises(SystemExit), patch("sys.stderr"):
            constrained.parse_args(["--dataset", "mnist"])  # --train_loss_max is required

    def test_version2_command_drops_search_options_and_forces_training_only(self):
        argv = ["--dataset", "mnist", "--train_loss_max", "0.1", "--probe_steps=5", "-o", "out", "--epochs", "3"]
        explicit = constrained.parse_args(argv).explicit_options
        command = constrained._version2_arguments(argv, Path("/tmp/base"), explicit)
        args = version2.parse_args(command)
        self.assertEqual(args.epochs, 3)
        self.assertEqual((args.train_gradient_weight_function, args.val_gradient_weight_function), ("1", "0"))
        self.assertEqual(args.output_folder_name, "/tmp/base")
        self.assertFalse(args.relative_flatness)
        self.assertNotIn("--probe_steps=5", command)


class TestEndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.directory = tempfile.TemporaryDirectory()
        cls.root = Path(cls.directory.name)
        cls.fresh = cls.root / "fresh run"  # a space: command_argv.json keeps the path intact
        cls.bundle = toy_bundle()
        with patch.object(version2, "load_dataset_bundle", return_value=cls.bundle), \
             patch.object(version2, "build_optimizer_and_scheduler", side_effect=optimizer_builder):
            cls.fresh_summary = constrained.main([*FAST_TRAINING, "--train_loss_max", "10", "--probe_steps", "2",
                                                  "--probe_step_rel", "0.01", "-o", str(cls.fresh)])

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()
        torch.set_num_threads(cls.old_threads)

    def saved(self, *extra, run_dir=None, name="saved"):
        with patch.object(version2, "load_dataset_bundle", return_value=self.bundle):
            return constrained.main(["--baseline_run_dir", str(run_dir or self.fresh / "baseline"),
                                     "--train_loss_max", "10", "--probe_steps", "2", "--probe_step_rel", "0.01",
                                     "--device", "cpu", "--num_workers", "0", "--no-progress",
                                     "-o", str(self.root / name), *extra])

    def test_fresh_baseline_is_version2_training_only(self):
        baseline = self.fresh / "baseline"
        summary = json.loads((baseline / "summary.json").read_text())
        for run in summary["runs"].values():
            self.assertEqual(run["gradient_weight_functions"]["train"], "1")
            self.assertEqual(run["gradient_weight_functions"]["val"], "0")
            self.assertEqual(run["relative_flatness_status"], "deferred")
        self.assertEqual(self.fresh_summary["mode"], "fresh_baseline")
        self.assertEqual(self.fresh_summary["run_order"], list(constrained.DIRECTIONS))
        self.assertEqual(self.fresh_summary["metadata"]["missing"], [])
        output = json.loads((self.fresh / "summary.json").read_text())
        for direction, run in output["runs"].items():
            self.assertTrue((self.fresh / f"constrained_{direction}.csv").is_file())
            for key in ("best_y_loss", "best_y_accuracy"):
                self.assertTrue((self.fresh / run[key]["file"]).is_file())
                self.assertTrue(run[key]["verification"]["metrics_match"])
            self.assertGreaterEqual(run["best_y_loss"]["change_from_baseline"]["y_loss"], 0)
            self.assertLessEqual(run["best_y_accuracy"]["change_from_baseline"]["y_accuracy"], 0)
        self.assertTrue(torch.equal(torch.load(self.fresh / "split_permutation.pt"), self.bundle.permutation))

    def test_saved_baseline_reproduces_step_zero_and_leaves_the_run_untouched(self):
        baseline = self.fresh / "baseline"
        before = folder_digest(baseline)
        summary = self.saved()
        self.assertEqual(folder_digest(baseline), before)
        self.assertEqual(summary["mode"], "saved_baseline")
        for direction in constrained.DIRECTIONS:
            self.assertEqual(summary["runs"][direction]["baseline"], self.fresh_summary["runs"][direction]["baseline"])

    def test_direction_assigns_x_and_y(self):
        summary = self.saved("--directions", "b_as_train_a_as_val", "--probe_steps", "0", name="b_only")
        self.assertEqual(summary["run_order"], ["b_as_train_a_as_val"])
        run = summary["runs"]["b_as_train_a_as_val"]
        self.assertEqual((run["train_partition"], run["val_partition"]), ("b", "a"))
        model = self.bundle.ml_setup.model
        state, _, _ = version2.load_model_state_file(str(self.fresh / "baseline/final_b_as_train_a_as_val.model.pt"))
        model.load_state_dict(state)
        on_b = constrained.partition_pass(model, DataLoader(self.bundle.partition_b, batch_size=4),
                                          nn.CrossEntropyLoss(), size=10, device=CPU)
        self.assertEqual(run["baseline"]["x_loss"], on_b.loss)

    def test_mismatches_are_rejected(self):
        with self.assertRaisesRegex(constrained.ConfigurationError, "conflict"):
            self.saved("--split_seed", "999", name="seed_conflict")
        corrupted = self.root / "corrupted_split"
        shutil.copytree(self.fresh / "baseline", corrupted)
        torch.save(torch.arange(20), corrupted / "split_permutation.pt")
        with self.assertRaisesRegex(constrained.ConfigurationError, "split_permutation"):
            self.saved(run_dir=corrupted, name="split_mismatch")
        weighted = self.root / "weighted"
        shutil.copytree(self.fresh / "baseline", weighted)
        command = json.loads((weighted / "command_argv.json").read_text())
        argv = command["argv"]
        argv[len(argv) - 1 - argv[::-1].index("--val_gradient_weight_function") + 1] = "0.2"
        (weighted / "command_argv.json").write_text(json.dumps(command))
        with self.assertRaisesRegex(constrained.ConfigurationError, "1/0"):
            self.saved(run_dir=weighted, name="weights_mismatch")
        with self.assertRaisesRegex(constrained.ConfigurationError, "outside"):
            self.saved(name="fresh run/baseline/inside")

    def test_missing_metadata_is_reported(self):
        stripped = self.root / "stripped"
        shutil.copytree(self.fresh / "baseline", stripped)
        (stripped / "summary.json").unlink()
        summary = self.saved("--probe_steps", "0", run_dir=stripped, name="no_summary")
        self.assertIn("summary.json", summary["metadata"]["missing"])
        self.assertIn("split_permutation.pt", summary["metadata"]["verified"])
        self.assertTrue(summary["metadata"]["source_identity"].startswith("unverified"))

    def test_source_identity_is_verified_and_a_same_length_reorder_is_rejected(self):
        self.assertEqual(self.fresh_summary["metadata"]["source_identity"], "verified")
        with patch.object(version2, "load_dataset_bundle", return_value=toy_bundle(reorder=True)), \
                self.assertRaisesRegex(constrained.ConfigurationError, "source fingerprint"):
            constrained.main(["--baseline_run_dir", str(self.fresh / "baseline"), "--train_loss_max", "10",
                              "--device", "cpu", "--num_workers", "0", "-o", str(self.root / "reordered")])

    def test_legacy_baseline_without_a_fingerprint_is_marked_unverified(self):
        legacy = self.root / "legacy_summary"
        shutil.copytree(self.fresh / "baseline", legacy)
        summary = json.loads((legacy / "summary.json").read_text())
        del summary["source_fingerprint"]
        (legacy / "summary.json").write_text(json.dumps(summary))
        result = self.saved("--probe_steps", "0", run_dir=legacy, name="legacy_summary_out")
        self.assertIn("no source_fingerprint", result["metadata"]["source_identity"])
        self.assertTrue(any(item.startswith("source identity") for item in result["metadata"]["missing"]))

    def test_legacy_space_joined_command(self):
        # Without command_argv.json the space-joined command.txt splits the path with a space.
        legacy = self.root / "legacy_command"
        shutil.copytree(self.fresh / "baseline", legacy)
        (legacy / "command_argv.json").unlink()
        with self.assertRaisesRegex(constrained.ConfigurationError, "paths with spaces"):
            self.saved(run_dir=legacy, name="legacy_command_out")
        text = (legacy / "command.txt").read_text()
        (legacy / "command.txt").write_text(text.replace("fresh run", "'fresh run'"))
        with self.assertRaisesRegex(constrained.ConfigurationError, "quotes"):
            self.saved(run_dir=legacy, name="quoted_command_out")
        # A legacy command without spaces still works.
        plain = self.root / "plain_command"
        shutil.copytree(self.fresh / "baseline", plain)
        (plain / "command_argv.json").unlink()
        (plain / "command.txt").write_text(text.replace(str(self.fresh), "/tmp/plain_output_folder"))
        result = self.saved("--probe_steps", "0", run_dir=plain, name="plain_command_out")
        self.assertEqual(result["baseline_command_source"], "command.txt")
        self.assertEqual(self.fresh_summary["baseline_command_source"], "command_argv.json")


    def test_null_fingerprint_is_told_apart_from_a_missing_one(self):
        nulled = self.root / "null_fingerprint"
        shutil.copytree(self.fresh / "baseline", nulled)
        summary = json.loads((nulled / "summary.json").read_text())
        summary["source_fingerprint"] = None
        (nulled / "summary.json").write_text(json.dumps(summary))
        identity = self.saved("--probe_steps", "0", run_dir=nulled, name="null_fingerprint_out")[
            "metadata"]["source_identity"]
        self.assertTrue(identity.startswith("unverified"))
        self.assertIn("null source_fingerprint", identity)
        self.assertNotIn("older version 2", identity)

    def without_epochs(self, name, *, val_weight=None, summary=True, runs=True):
        """A copy of the baseline whose command has no --epochs (and optionally less metadata)."""
        run_dir = self.root / name
        shutil.copytree(self.fresh / "baseline", run_dir)
        command = json.loads((run_dir / "command_argv.json").read_text())
        argv = command["argv"]
        while "--epochs" in argv:
            index = argv.index("--epochs")
            del argv[index:index + 2]
        if val_weight is not None:
            argv[len(argv) - 1 - argv[::-1].index("--val_gradient_weight_function") + 1] = val_weight
        (run_dir / "command_argv.json").write_text(json.dumps(command))
        if not summary:
            (run_dir / "summary.json").unlink()
        elif not runs:
            recorded = json.loads((run_dir / "summary.json").read_text())
            del recorded["runs"]
            (run_dir / "summary.json").write_text(json.dumps(recorded))
        return run_dir

    def test_unknown_epoch_count_with_missing_metadata(self):
        # Explicit seed, no --epochs, no summary.json: constant 1/0 weights pass, metadata is reported missing.
        result = self.saved("--probe_steps", "0", run_dir=self.without_epochs("no_epochs_no_summary", summary=False),
                            name="no_epochs_no_summary_out")
        self.assertIn("summary.json", result["metadata"]["missing"])
        self.assertIn("command: training-only weights 1/0 at every epoch", result["metadata"]["verified"])
        result = self.saved("--probe_steps", "0", run_dir=self.without_epochs("no_epochs_no_runs", runs=False),
                            name="no_epochs_no_runs_out")
        self.assertIn("command: training-only weights 1/0 at every epoch", result["metadata"]["verified"])
        # A schedule that depends on the unknown epoch count is rejected.
        with self.assertRaisesRegex(constrained.ConfigurationError, "epoch count is unknown"):
            self.saved(run_dir=self.without_epochs("no_epochs_schedule", val_weight="0*f", summary=False),
                       name="no_epochs_schedule_out")


MODULUS = 5


def write_modular_dataset(folder: Path, reverse_train: bool = False) -> Path:
    """All x+y mod 5 equations, split over train.txt and val.txt as the generator writes them."""
    folder.mkdir(parents=True, exist_ok=True)
    lines = [f"<|eos|> {x} + {y} = {(x + y) % MODULUS} <|eos|>" for x in range(MODULUS) for y in range(MODULUS)]
    train, val = lines[:13], lines[13:]
    if reverse_train:  # same path, count and seeds; rows in reverse order
        train = train[::-1]
    (folder / "train.txt").write_text("\n".join(train) + "\n")
    (folder / "val.txt").write_text("\n".join(val) + "\n")
    return folder


class TestModularSourceIdentity(unittest.TestCase):
    """The real modular loader: halves wrapped in GrokkingArithmeticDataset."""

    @classmethod
    def setUpClass(cls):
        cls.old_threads = torch.get_num_threads()
        torch.set_num_threads(1)
        cls.directory = tempfile.TemporaryDirectory()
        cls.root = Path(cls.directory.name)
        cls.data = write_modular_dataset(cls.root / "data")
        cls.common = ["--device", "cpu", "--num_workers", "0", "--no-progress", "--train_loss_max", "100",
                      "--probe_steps", "1", "--probe_step_rel", "0.01"]
        cls.fresh = constrained.main(["--dataset", "modular", "--modulus", str(MODULUS), "--dataset_path",
                                      str(cls.data), "--augmentation", "none", "--no-compile", "--no-amp",
                                      "--random_seed", "3", "--epochs", "2", *cls.common,
                                      "-o", str(cls.root / "fresh")])

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()
        torch.set_num_threads(cls.old_threads)

    def test_wrapper_is_fingerprinted_and_a_reordered_file_is_rejected(self):
        baseline = self.root / "fresh" / "baseline"
        recorded = json.loads((baseline / "summary.json").read_text())["source_fingerprint"]
        self.assertIsNotNone(recorded)
        self.assertEqual(recorded["contents"], ["equations+tokenizer"])
        self.assertEqual(self.fresh["metadata"]["source_identity"], "verified")
        reloaded = constrained.main(["--baseline_run_dir", str(baseline), *self.common, "--probe_steps", "0",
                                     "-o", str(self.root / "reloaded")])
        self.assertEqual(reloaded["metadata"]["source_identity"], "verified")
        self.assertEqual(reloaded["runs"]["a_as_train_b_as_val"]["baseline"],
                         self.fresh["runs"]["a_as_train_b_as_val"]["baseline"])
        write_modular_dataset(self.data, reverse_train=True)
        try:
            with self.assertRaisesRegex(constrained.ConfigurationError, "source fingerprint"):
                constrained.main(["--baseline_run_dir", str(baseline), *self.common,
                                  "-o", str(self.root / "reordered")])
        finally:
            write_modular_dataset(self.data)


class TestVersion2EvaluationOrder(unittest.TestCase):
    """Version 2 evaluates a batch-dependent loss on the same example groups every epoch."""

    def evaluated_batches(self, loss_kind: str, name: str):
        bundle = toy_bundle()
        rows_a = {tuple(row.tolist()) for row in bundle.partition_a.tensors[0]}
        calls = []
        original = version2.evaluate_partition

        def recording(model, loader, *args, **kwargs):
            batches = [tuple(tuple(row.tolist()) for row in batch[0]) for batch in loader]
            if {row for batch in batches for row in batch} == rows_a:
                calls.append(batches)
            return original(model, loader, *args, **kwargs)

        with tempfile.TemporaryDirectory() as directory, \
                patch.object(version2, "load_dataset_bundle", return_value=bundle), \
                patch.object(version2, "build_optimizer_and_scheduler", side_effect=optimizer_builder), \
                patch.object(version2, "_loss_kind", return_value=loss_kind), \
                patch.object(version2, "evaluate_partition", side_effect=recording):
            version2.main([*FAST_TRAINING, "--epochs", "4", "--skip_relative_flatness",
                           "--train_gradient_weight_function", "1", "--val_gradient_weight_function", "0",
                           "--directions", "a_as_train_b_as_val", "-o", str(Path(directory) / name)])
            summary = json.loads((Path(directory) / name / "summary.json").read_text())
        return calls, summary["runs"]["a_as_train_b_as_val"]["data_order"]

    def test_batch_dependent_loss_uses_fixed_groups(self):
        calls, order = self.evaluated_batches("batch_dependent", "fixed")
        self.assertGreater(len(calls), 2)
        self.assertTrue(all(call == calls[0] for call in calls))
        self.assertEqual(order["evaluation_order"], version2.FIXED_ORDER)
        self.assertEqual(order["evaluation_loader"], "separate")

    def test_additive_loss_records_the_shared_shuffled_order(self):
        calls, order = self.evaluated_batches("additive", "shared")
        self.assertTrue(any(call != calls[0] for call in calls))
        self.assertEqual(order["evaluation_loader"], "shared with training")
        self.assertIn("reshuffled", order["evaluation_order"])


def counting_partition(correct: int, total: int = 100, batch_size: int = 64):
    """Inputs +-1 with the sign as label, except that ``total - correct`` labels are flipped."""
    inputs = torch.where(torch.arange(total) % 2 == 0, 1.0, -1.0)[:, None]
    labels = (inputs[:, 0] > 0).long()
    labels[: total - correct] = 1 - labels[: total - correct]
    return DataLoader(TensorDataset(inputs, labels), batch_size=batch_size)


class TestExactAccuracy(unittest.TestCase):
    def setUp(self):
        self.model = nn.Linear(1, 2)
        with torch.no_grad():
            self.model.weight.copy_(torch.tensor([[-1.], [1.]]))
            self.model.bias.zero_()

    def measured(self, correct, batch_size, total=100):
        return constrained.partition_pass(self.model, counting_partition(correct, total, batch_size),
                                          nn.CrossEntropyLoss(), size=total, device=CPU)

    def test_thresholds_are_exact_with_uneven_final_batches(self):
        for threshold, correct in ((0.99, 99), (0.95, 95), (0.5, 50), (0.1, 10)):
            settings = constrained.SearchSettings(train_loss_max=100., train_accuracy_min=threshold)
            for batch_size in (64, 100, 7, 1):
                with self.subTest(threshold=threshold, batch_size=batch_size):
                    at = self.measured(correct, batch_size)
                    below = self.measured(correct - 1, batch_size)
                    self.assertEqual((at.correct, at.units), (correct, 100))
                    self.assertTrue(constrained.is_feasible(at, at, settings, True))
                    self.assertFalse(constrained.is_feasible(below, below, settings, True))

    def test_accuracy_ranking_compares_counts(self):
        first = constrained.Winner.at(0, None, self.measured(99, 64), self.measured(1, 64, total=3), 0.0, {})
        second = self.measured(2, 7, total=6)  # 2/6 == 1/3 exactly: a tie, not an improvement
        self.assertEqual(second.accuracy_fraction(), first.y_accuracy_fraction())
        self.assertFalse(second.accuracy_fraction() < first.y_accuracy_fraction())


class TestWeightSchedules(unittest.TestCase):
    def test_every_scheduled_epoch_is_checked(self):
        spike = "max(0,1-16*abs(f-0.125))"  # 1 at epoch 1 of 9, 0 at the five sample points
        self.assertFalse(constrained.training_only_weights("1", spike, 9)[0])
        self.assertTrue(constrained.training_only_weights("1", spike, 2)[0])  # f = 0, 1 only
        self.assertTrue(constrained.training_only_weights("1", "0", 9)[0])
        self.assertTrue(constrained.training_only_weights("1.0", "0*f", 9)[0])

    def test_unknown_epoch_count_requires_constant_weights(self):
        self.assertTrue(constrained.training_only_weights("1", "0", None)[0])
        ok, reason = constrained.training_only_weights("1", "0*f", None)
        self.assertFalse(ok)
        self.assertIn("epoch count is unknown", reason)

    def test_fresh_mode_rejects_a_time_varying_val_weight(self):
        with self.assertRaisesRegex(constrained.ConfigurationError, "1/0"):
            constrained.parse_args(["--dataset", "mnist", "--train_loss_max", "1", "--epochs", "9",
                                    "--val_gradient_weight_function", "max(0,1-16*abs(f-0.125))"])


class TestBatchLayout(unittest.TestCase):
    def test_additive_losses_allow_any_batching(self):
        layout = constrained.batch_layout(loss_kind="additive", eval_batch_size=7, reference_batch_size=64,
                                          sizes={"a": 15, "b": 15})
        self.assertEqual(layout["halves"]["a"], {"examples": 15, "batches": 3, "last_batch": 1})

    def test_batch_dependent_losses_keep_the_reference_batches(self):
        with self.assertRaisesRegex(constrained.ConfigurationError, "batch size"):
            constrained.batch_layout(loss_kind="batch_dependent", eval_batch_size=32, reference_batch_size=64,
                                     sizes={"a": 128, "b": 128})
        with self.assertRaisesRegex(constrained.ConfigurationError, "zero loss"):
            constrained.batch_layout(loss_kind="batch_dependent", eval_batch_size=64, reference_batch_size=64,
                                     sizes={"a": 129, "b": 128})
        with self.assertRaisesRegex(constrained.ConfigurationError, "batch size"):
            constrained.batch_layout(loss_kind="stochastic", eval_batch_size=32, reference_batch_size=64,
                                     sizes={"a": 128, "b": 128})
        with patch.object(constrained.distributed, "world_size", return_value=2), \
                self.assertRaisesRegex(constrained.ConfigurationError, "one process"):
            constrained.batch_layout(loss_kind="batch_dependent", eval_batch_size=64, reference_batch_size=64,
                                     sizes={"a": 128, "b": 128})


    def test_reference_says_whether_step_zero_reuses_version2_batches(self):
        sizes = {"a": 128, "b": 128}
        additive = constrained.batch_layout(loss_kind="additive", eval_batch_size=7, reference_batch_size=64,
                                            sizes=sizes, reference_orders=["training order, reshuffled every epoch"])
        self.assertTrue(additive["step_zero_matches_version2"])
        fixed = constrained.batch_layout(loss_kind="batch_dependent", eval_batch_size=64, reference_batch_size=64,
                                         sizes=sizes, reference_orders=[version2.FIXED_ORDER] * 2)
        self.assertTrue(fixed["step_zero_matches_version2"])
        for orders in ([version2.FIXED_ORDER, "training order, reshuffled every epoch"], [constrained._MISSING], []):
            layout = constrained.batch_layout(loss_kind="batch_dependent", eval_batch_size=64,
                                              reference_batch_size=64, sizes=sizes, reference_orders=orders)
            self.assertFalse(layout["step_zero_matches_version2"])
            self.assertTrue(layout["reference"].startswith("step 0, a fresh fixed-order evaluation"))


class TestSourceFingerprint(unittest.TestCase):
    def image_bundle(self, rows):
        source = ConcatDataset([TensorDataset(rows[:6], torch.arange(6) % 3),
                                TensorDataset(rows[6:], torch.arange(4) % 3)])
        return SimpleNamespace(partition_a=Subset(source, [0, 2, 4, 6, 8]), partition_b=Subset(source, [1, 3, 5, 7, 9]))

    def test_reordered_relabelled_or_replaced_examples_change_it(self):
        rows = torch.arange(20, dtype=torch.float32).reshape(10, 2)
        reference = bundle_source_fingerprint(self.image_bundle(rows))
        self.assertEqual(reference, bundle_source_fingerprint(self.image_bundle(rows.clone())))
        self.assertEqual(reference["scope"], "source")
        self.assertNotEqual(reference["sha256"], bundle_source_fingerprint(self.image_bundle(rows.flip(0)))["sha256"])
        changed = rows.clone()
        changed[3, 1] += 1
        self.assertNotEqual(reference["sha256"], bundle_source_fingerprint(self.image_bundle(changed))["sha256"])

    def test_unknown_datasets_are_unsupported(self):
        class Opaque(torch.utils.data.Dataset):
            def __len__(self):
                return 2

            def __getitem__(self, index):
                return index

        with self.assertRaises(UnsupportedDataset):
            bundle_source_fingerprint(SimpleNamespace(partition_a=Opaque(), partition_b=Opaque()))


def output_race_worker(rank, init_method, argv, result_dir):
    """Run main on two gloo ranks; rank 1 is delayed right after the output path is chosen."""
    os.environ.update(WORLD_SIZE="2", LOCAL_WORLD_SIZE="2", RANK=str(rank), LOCAL_RANK=str(rank))
    torch.set_num_threads(1)
    torch.distributed.init_process_group("gloo", init_method=init_method, rank=rank, world_size=2,
                                         timeout=timedelta(seconds=60))
    original = constrained._resolve_output

    def delayed(args):
        output = original(args)
        if rank == 1:
            time.sleep(1.5)
        return output

    outcome = "ok"
    try:
        with patch.object(constrained, "_resolve_output", delayed), \
             patch.object(version2, "load_dataset_bundle", return_value=toy_bundle()), \
             patch.object(version2, "build_optimizer_and_scheduler", side_effect=optimizer_builder):
            constrained.main(argv)
    except constrained.ConfigurationError as error:
        outcome = f"ConfigurationError: {error}"
    finally:
        Path(result_dir, f"rank{rank}.txt").write_text(outcome)
        torch.distributed.destroy_process_group()


class TestDistributedOutput(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory()
        cls.root = Path(cls.directory.name)
        with patch.object(version2, "load_dataset_bundle", return_value=toy_bundle()), \
             patch.object(version2, "build_optimizer_and_scheduler", side_effect=optimizer_builder):
            constrained.main([*FAST_TRAINING, "--train_loss_max", "10", "--probe_steps", "0",
                              "-o", str(cls.root / "single")])

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def run_ranks(self, name, argv):
        results = self.root / f"{name}_ranks"
        results.mkdir()
        init_method = (self.root / f"{name}_rendezvous").as_uri()
        torch.multiprocessing.spawn(output_race_worker, args=(init_method, argv, str(results)), nprocs=2, join=True)
        return [(results / f"rank{rank}.txt").read_text() for rank in range(2)]

    def saved_argv(self, output):
        return ["--baseline_run_dir", str(self.root / "single" / "baseline"), "--train_loss_max", "10",
                "--probe_steps", "1", "--probe_step_rel", "0.01", "--device", "cpu", "--num_workers", "0",
                "--no-progress", "-o", str(output)]

    def test_saved_mode_new_path_with_a_delayed_rank(self):
        output = self.root / "saved_new"
        self.assertEqual(self.run_ranks("saved_new", self.saved_argv(output)), ["ok", "ok"])
        summary = json.loads((output / "summary.json").read_text())
        self.assertEqual(summary["evaluation"]["batch_layout"]["world_size"], 2)
        self.assertEqual(summary["runs"]["a_as_train_b_as_val"]["accepted_steps"], 1)

    def test_preexisting_path_fails_on_every_rank(self):
        output = self.root / "existing"
        output.mkdir()
        outcomes = self.run_ranks("existing", self.saved_argv(output))
        self.assertTrue(all(outcome.startswith("ConfigurationError") and "already exists" in outcome
                            for outcome in outcomes), outcomes)

    def test_fresh_mode_new_path_with_a_delayed_rank(self):
        output = self.root / "fresh_new"
        # 5 examples per rank and batch: no single-example BatchNorm batches in distributed training.
        argv = [*FAST_TRAINING, "--batch_size", "10", "--train_loss_max", "10", "--probe_steps", "1",
                "--probe_step_rel", "0.01", "-o", str(output)]
        self.assertEqual(self.run_ranks("fresh_new", argv), ["ok", "ok"])
        self.assertTrue((output / "baseline" / "final_a_as_train_b_as_val.model.pt").is_file())
        self.assertTrue((output / "summary.json").is_file())


if __name__ == "__main__":
    unittest.main()
