from __future__ import annotations

import csv
import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tool"))
import misalignment_measurement_2 as measurement
from py_src.model_opti_save_load import save_model_state


def fixture():
    model = nn.Linear(2, 2, bias=False)
    with torch.no_grad():
        model.weight.copy_(torch.tensor([[2., -1.], [-1., 2.]]))
    images = torch.tensor([[1., 0.], [0., 1.], [1., 1.], [2., 0.], [0., 10.]])
    dataset_a = TensorDataset(images, torch.tensor([0, 1, 0, 0, 0]))
    dataset_b = TensorDataset(images, torch.tensor([1, 0, 1, 1, 1]))
    return model, DataLoader(dataset_a, batch_size=2), DataLoader(dataset_b, batch_size=2)


class TestTrainLossController(unittest.TestCase):
    def test_val_weight_moves_linearly_with_the_smoothed_error(self):
        controller = measurement.TrainLossController(1.0, gain=0.5, initial_val_weight=0.5, smoothing=0.5)
        self.assertEqual(controller.weights(), (0.5, 0.5))
        controller.observe(1.2)  # first loss starts the average: s = 1.2
        self.assertAlmostEqual(controller.smoothed_loss, 1.2)
        self.assertAlmostEqual(controller.weights()[1], 0.5 - 0.5 * 0.2)
        controller.observe(0.6)  # s = 0.9: below target, back toward val ascent
        self.assertAlmostEqual(controller.smoothed_loss, 0.9)
        self.assertAlmostEqual(controller.weights()[1], 0.4 + 0.5 * 0.1)
        self.assertAlmostEqual(sum(controller.weights()), 1.0)

    def test_without_smoothing_the_raw_loss_is_used(self):
        controller = measurement.TrainLossController(1.0, gain=1.0, initial_val_weight=0.5, smoothing=0.0)
        controller.observe(1.1)
        controller.observe(0.8)
        self.assertAlmostEqual(controller.smoothed_loss, 0.8)
        self.assertAlmostEqual(controller.weights()[1], 0.5 - 0.1 + 0.2)

    def test_weights_are_clipped_and_non_finite_loss_falls_back_to_train(self):
        controller = measurement.TrainLossController(1.0, gain=100.0, initial_val_weight=0.5,
                                                     min_val_weight=0.01, max_val_weight=0.9)
        controller.observe(0.0)
        self.assertAlmostEqual(controller.weights()[1], 0.9)
        controller.observe(100.0)
        self.assertAlmostEqual(controller.weights()[1], 0.01)
        controller = measurement.TrainLossController(1.0, gain=1.0, initial_val_weight=0.5)
        controller.observe(float("nan"))
        self.assertEqual(controller.weights(), (1.0, 0.0))
        controller.observe(0.0)  # recovers immediately once the loss is finite
        self.assertAlmostEqual(controller.weights()[1], 1.0)

    def test_invalid_settings_raise(self):
        for target, gain, initial, smoothing in ((0.0, 1.0, 0.5, 0.9), (float("nan"), 1.0, 0.5, 0.9),
                                                 (1.0, 0.0, 0.5, 0.9), (1.0, 1.0, 1.5, 0.9), (1.0, 1.0, 0.5, 1.0)):
            with self.subTest(target=target, gain=gain, initial=initial, smoothing=smoothing), \
                 self.assertRaises(ValueError):
                measurement.TrainLossController(target, gain=gain, initial_val_weight=initial, smoothing=smoothing)


class TestControlledTraining(unittest.TestCase):
    def run_loop(self, directory, controller, **extra):
        model, loader_a, loader_b = fixture()
        options = dict(
            device=torch.device("cpu"), modular=False, eq_position=None,
            optimizer=torch.optim.SGD(model.parameters(), lr=0.), scheduler=None,
            epochs=2, report_interval=1, csv_path=str(Path(directory) / "optimization.csv"),
            gradient_geometry_csv_path=str(Path(directory) / "geometry.csv"), progress_enabled=False,
            train_gradient_weight_function="1", val_gradient_weight_function="0",
        )
        options.update(extra)
        observed = []
        original = controller.observe

        def record(loss):
            observed.append(loss)
            original(loss)

        with patch.object(controller, "observe", side_effect=record), \
             patch.object(measurement, "_combine_normalized_train_val_gradients",
                          wraps=measurement._combine_normalized_train_val_gradients) as combine:
            rows = measurement.train_normalized_two_sided(
                model, loader_a, loader_b, nn.CrossEntropyLoss(), loss_controller=controller, **options)
        weights = [(call.kwargs["train_weight"], call.kwargs["val_weight"]) for call in combine.call_args_list]
        with open(Path(directory) / "optimization.csv", newline="") as handle:
            csv_rows = list(csv.DictReader(handle))
        return model, loader_a, rows, observed, weights, csv_rows

    def test_every_update_uses_the_controller_after_seeing_its_batch_loss(self):
        with tempfile.TemporaryDirectory() as directory:
            controller = measurement.TrainLossController(0.5, gain=1.0, initial_val_weight=0.3, smoothing=0.5)
            model, loader_a, rows, observed, weights, csv_rows = self.run_loop(directory, controller)
        criterion = nn.CrossEntropyLoss()
        batch_losses = [float(criterion(model(x), y)) for x, y in loader_a]  # lr 0: parameters fixed
        self.assertEqual(len(observed), 6)
        for value, expected in zip(observed, batch_losses * 2, strict=True):
            self.assertAlmostEqual(value, expected, places=6)
        # The weight functions (1/0) are ignored; each update uses the weights after its observation.
        replay = measurement.TrainLossController(0.5, gain=1.0, initial_val_weight=0.3, smoothing=0.5)
        expected_weights = []
        for loss in observed:
            replay.observe(loss)
            expected_weights.append(replay.weights())
        for got, want in zip(weights, expected_weights, strict=True):
            self.assertAlmostEqual(got[0], want[0])
            self.assertAlmostEqual(got[1], want[1])
        for epoch, row in enumerate(rows):
            epoch_weights = expected_weights[3 * epoch:3 * epoch + 3]
            self.assertAlmostEqual(row["val_gradient_weight"], sum(w[1] for w in epoch_weights) / 3)
            self.assertAlmostEqual(float(csv_rows[epoch]["val_gradient_weight"]), row["val_gradient_weight"], places=4)
            self.assertGreater(row["running_val_loss"], 0.0)  # val gradients are computed

    def test_accumulated_updates_observe_the_sample_weighted_group_loss(self):
        with tempfile.TemporaryDirectory() as directory:
            controller = measurement.TrainLossController(0.5, gain=1.0, initial_val_weight=0.5)
            model, loader_a, _, observed, weights, _ = self.run_loop(
                directory, controller, epochs=1, gradient_accumulate_every=2)
        criterion = nn.CrossEntropyLoss()
        x, y = loader_a.dataset.tensors
        self.assertEqual(len(observed), 2)
        self.assertEqual(len(weights), 2)
        self.assertAlmostEqual(observed[0], float(criterion(model(x[:4]), y[:4])), places=6)
        self.assertAlmostEqual(observed[1], float(criterion(model(x[4:]), y[4:])), places=6)


class TestTrainingModeTarget(unittest.TestCase):
    def test_target_uses_train_mode_and_leaves_rng_and_batch_norm_untouched(self):
        torch.manual_seed(0)
        model = nn.Sequential(nn.Linear(2, 8), nn.BatchNorm1d(8), nn.Dropout(0.5), nn.Linear(8, 2))
        model.eval()
        _, small_batches, _ = fixture()
        loader_a = DataLoader(small_batches.dataset, batch_size=5)  # BatchNorm needs >1 example in train mode
        criterion = nn.CrossEntropyLoss()
        running_mean = model[1].running_mean.clone()
        rng = torch.get_rng_state()
        torch.manual_seed(5)
        state = torch.get_rng_state()
        value = measurement.training_mode_loss(model, loader_a, criterion, device=torch.device("cpu"),
                                               modular=False, eq_position=None)
        self.assertTrue(torch.equal(torch.get_rng_state(), state))
        self.assertTrue(torch.equal(model[1].running_mean, running_mean))
        self.assertFalse(model.training)
        # Same draws as the training forwards from this RNG state.
        torch.manual_seed(5)
        model.train()
        total = sum(float(criterion(model(x), y)) * len(y) for x, y in loader_a)
        model.eval()
        self.assertAlmostEqual(value, total / 5, places=6)
        eval_loss = float(criterion(model(loader_a.dataset.tensors[0]), loader_a.dataset.tensors[1]))
        self.assertNotAlmostEqual(value, eval_loss, places=3)
        torch.set_rng_state(rng)


class TestNoDropout(unittest.TestCase):
    def test_every_dropout_layer_is_disabled(self):
        model = nn.Sequential(nn.Linear(2, 4), nn.Dropout(0.5), nn.Dropout2d(0.2), nn.Linear(4, 2))
        self.assertEqual(measurement.disable_dropout(model), 2)
        self.assertEqual([m.p for m in model.modules() if isinstance(m, nn.modules.dropout._DropoutNd)], [0.0, 0.0])
        model.train()
        x = torch.randn(3, 2)
        self.assertTrue(torch.equal(model(x), model(x)))
        self.assertEqual(measurement.disable_dropout(nn.Linear(2, 2)), 0)


def write_modular_dataset(directory: Path, train_rows, val_rows) -> Path:
    folder = directory / "modulus7_toy"
    folder.mkdir()
    for name, rows in (("train.txt", train_rows), ("val.txt", val_rows)):
        lines = [f"<|eos|> {x} + {y} = {(x + y) % 7} <|eos|>" for x, y in rows]
        (folder / name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return folder


class TestModularFileSplit(unittest.TestCase):
    def args(self, folder, split):
        return measurement.parse_args(["--dataset", "modular", "--dataset_path", str(folder), "--modulus", "7",
                                       "--modular_split", split, "--split_seed", "3"])

    def test_files_split_keeps_train_and_val_in_order(self):
        train_rows = [(0, 1), (2, 3), (4, 5)]
        val_rows = [(1, 1), (6, 2), (3, 3), (5, 0)]
        with tempfile.TemporaryDirectory() as directory:
            folder = write_modular_dataset(Path(directory), train_rows, val_rows)
            bundle = measurement._load_modular_bundle(self.args(folder, "files"), "transformer_for_grokking")
            self.assertEqual(len(bundle.partition_a), 3)
            self.assertEqual(len(bundle.partition_b), 4)
            self.assertTrue(torch.equal(bundle.permutation, torch.arange(7)))
            self.assertEqual(bundle.excluded_indices.numel(), 0)
            random = measurement._load_modular_bundle(self.args(folder, "random"), "transformer_for_grokking")
            self.assertEqual(len(random.partition_a), 3)  # 7 rows: one dropped, then 3/3
            self.assertEqual(len(random.partition_b), 3)

    def test_files_split_needs_train_and_val(self):
        with tempfile.TemporaryDirectory() as directory:
            folder = write_modular_dataset(Path(directory), [(0, 1)], [(1, 2)])
            (folder / "test.txt").write_text("<|eos|> 1 + 1 = 2 <|eos|>\n", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "exactly train.txt and val.txt"):
                measurement._load_modular_bundle(self.args(folder, "files"), "transformer_for_grokking")


class TestInitialModels(unittest.TestCase):
    def test_initial_models_are_checked_against_split_and_architecture(self):
        model = nn.Linear(2, 2, bias=False)
        bundle = SimpleNamespace(permutation=torch.tensor([3, 1, 0, 2]))
        with tempfile.TemporaryDirectory() as directory:
            run = Path(directory)
            torch.save(torch.tensor([3, 1, 0, 2]), run / "split_permutation.pt")
            state = {"weight": torch.full((2, 2), 7.0)}
            save_model_state(str(run / "final_a_as_train_b_as_val.model.pt"), state, "linear", "toy")
            states = measurement._load_initial_models(run, ["a_as_train_b_as_val"], bundle, model, "linear")
            self.assertTrue(torch.equal(states["a_as_train_b_as_val"]["weight"], state["weight"]))
            with self.assertRaisesRegex(ValueError, "no final_b_as_train_a_as_val"):
                measurement._load_initial_models(run, ["b_as_train_a_as_val"], bundle, model, "linear")
            with self.assertRaisesRegex(ValueError, "is a linear model"):
                measurement._load_initial_models(run, ["a_as_train_b_as_val"], bundle, model, "other")
            with self.assertRaisesRegex(ValueError, "architecture"):
                measurement._load_initial_models(run, ["a_as_train_b_as_val"], bundle,
                                                 nn.Linear(2, 3, bias=False), "linear")
            torch.save(torch.tensor([0, 1, 2, 3]), run / "split_permutation.pt")
            with self.assertRaisesRegex(ValueError, "different split"):
                measurement._load_initial_models(run, ["a_as_train_b_as_val"], bundle, model, "linear")

    def test_single_initial_model_file_is_checked_against_the_architecture(self):
        model = nn.Linear(2, 2, bias=False)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "start.model.pt"
            save_model_state(str(path), {"weight": torch.ones(2, 2)}, "linear", "toy")
            self.assertTrue(torch.equal(measurement._load_model_file(path, model, "linear")["weight"],
                                        torch.ones(2, 2)))
            with self.assertRaisesRegex(ValueError, "architecture"):
                measurement._load_model_file(path, nn.Linear(2, 3, bias=False), "linear")
            with self.assertRaisesRegex(ValueError, "does not exist"):
                measurement._load_model_file(Path(directory) / "missing.pt", model, "linear")

    def test_control_requires_an_initial_model_dir(self):
        with self.assertRaisesRegex(ValueError, "not both"):
            measurement.main(["--dataset", "modular", "--dataset_path", "unused", "--initial_model", "a",
                              "--initial_model_dir", "b"])
        with self.assertRaisesRegex(ValueError, "modular only"):
            measurement.main(["--dataset", "cifar10", "--modular_split", "files"])
        with self.assertRaisesRegex(ValueError, "requires --initial_model_dir"):
            measurement.main(["--dataset", "modular", "--dataset_path", "unused", "--train_loss_control"])
        with self.assertRaisesRegex(ValueError, "normalized_two_sided"):
            measurement.main(["--dataset", "modular", "--dataset_path", "unused", "--train_loss_control",
                              "--initial_model_dir", "unused", "--objective", "difference"])


if __name__ == "__main__":
    unittest.main()
