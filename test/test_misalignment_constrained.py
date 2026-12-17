from __future__ import annotations

from datetime import timedelta
import hashlib
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tool"))
import misalignment_constrained as constrained
import misalignment_measurement_2 as version2

CPU = torch.device("cpu")
FAST_TRAINING = ["--dataset", "mnist", "--device", "cpu", "--num_workers", "0", "--no-compile", "--no-amp",
                 "--no-progress", "--random_seed", "123", "--split_seed", "456", "--epochs", "2",
                 "--batch_size", "4"]


def toy_bundle():
    generator = torch.Generator().manual_seed(17)
    inputs = torch.randn(10, 2, generator=generator)
    a = TensorDataset(inputs, torch.arange(10) % 2)
    b = TensorDataset(inputs * 1.5 + 0.3, 1 - torch.arange(10) % 2)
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
    """Replaces partition_pass with a fixed sequence of (loss, accuracy) results."""

    def __init__(self, parameters, script):
        self.parameters = parameters
        self.script = list(script)

    def __call__(self, model, loader, criterion, *, parameters=None, **kwargs):
        loss, accuracy = self.script.pop(0)
        gradients = None
        if parameters is not None:
            gradients = [torch.ones_like(parameter) for parameter in parameters]
        return constrained.PassResult(loss=loss, accuracy=accuracy, examples=10, gradients=gradients)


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
        cls.fresh = cls.root / "fresh"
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
        command = (weighted / "command.txt").read_text()
        (weighted / "command.txt").write_text(command.replace("--val_gradient_weight_function 0",
                                                              "--val_gradient_weight_function 0.2"))
        with self.assertRaisesRegex(constrained.ConfigurationError, "1/0"):
            self.saved(run_dir=weighted, name="weights_mismatch")
        with self.assertRaisesRegex(constrained.ConfigurationError, "outside"):
            self.saved(name="fresh/baseline/inside")

    def test_missing_metadata_is_reported(self):
        stripped = self.root / "stripped"
        shutil.copytree(self.fresh / "baseline", stripped)
        (stripped / "summary.json").unlink()
        summary = self.saved("--probe_steps", "0", run_dir=stripped, name="no_summary")
        self.assertIn("summary.json", summary["metadata"]["missing"])
        self.assertIn("split_permutation.pt", summary["metadata"]["verified"])


if __name__ == "__main__":
    unittest.main()
