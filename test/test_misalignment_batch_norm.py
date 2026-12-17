from __future__ import annotations

from pathlib import Path
import sys
import tempfile
import unittest

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tool"))
import misalignment_measurement_2 as version2
from misalignment.batch_norm import BatchNormFreezer, batch_norm_running_buffers, recompute_batch_norm_statistics


def train(freeze: bool, directory: str):
    torch.manual_seed(1)
    model = nn.Sequential(nn.Linear(8, 16), nn.BatchNorm1d(16), nn.ReLU(), nn.Linear(16, 3))
    generator = torch.Generator().manual_seed(0)
    train_half = TensorDataset(torch.randn(256, 8, generator=generator), torch.randint(0, 3, (256,), generator=generator))
    val_half = TensorDataset(torch.randn(256, 8, generator=generator) * 3 + 5,
                             torch.randint(0, 3, (256,), generator=generator))
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    version2.train_normalized_two_sided(
        model, DataLoader(train_half, batch_size=64), DataLoader(val_half, batch_size=64), nn.CrossEntropyLoss(),
        device=torch.device("cpu"), modular=False, eq_position=None, optimizer=optimizer, scheduler=None, epochs=1,
        report_interval=1, csv_path=str(Path(directory) / f"o{freeze}.csv"),
        gradient_geometry_csv_path=str(Path(directory) / f"g{freeze}.csv"),
        train_gradient_weight_function="0.8", val_gradient_weight_function="0.2", progress_enabled=False,
        freeze_bn_on_ascent=freeze,
    )
    return model


class TestBatchNormFreeze(unittest.TestCase):
    def test_freezer_restores_statistics_after_a_train_mode_forward(self):
        model = nn.Sequential(nn.Linear(2, 3), nn.BatchNorm1d(3)).train()
        before = [buffer.clone() for buffer in batch_norm_running_buffers(model)]
        with BatchNormFreezer(model).frozen():
            model(torch.randn(5, 2) + 4)
        for saved, buffer in zip(before, batch_norm_running_buffers(model), strict=True):
            self.assertTrue(torch.equal(saved, buffer))
        with BatchNormFreezer(model, enabled=False).frozen():
            model(torch.randn(5, 2) + 4)
        self.assertFalse(torch.equal(before[0], batch_norm_running_buffers(model)[0]))

    def test_version2_statistics_follow_the_train_half_only(self):
        with tempfile.TemporaryDirectory() as directory:
            frozen, unfrozen = train(True, directory), train(False, directory)
        self.assertEqual(int(frozen[1].num_batches_tracked), 4)
        self.assertEqual(int(unfrozen[1].num_batches_tracked), 8)
        self.assertGreater(float(unfrozen[1].running_mean.norm()), float(frozen[1].running_mean.norm()))
        for first, second in zip(frozen.parameters(), unfrozen.parameters(), strict=True):
            self.assertTrue(torch.equal(first, second))

    def test_recompute_uses_a_cumulative_average_and_keeps_momentum(self):
        model = nn.Sequential(nn.BatchNorm1d(2))
        data = torch.tensor([[0., 10.], [2., 30.], [4., 50.], [6., 70.]])
        loader = DataLoader(TensorDataset(data, torch.zeros(4)), batch_size=2)
        recompute_batch_norm_statistics(model, [loader], torch.device("cpu"), version2._move_batch)
        torch.testing.assert_close(model[0].running_mean, data.mean(0))
        self.assertEqual(model[0].momentum, 0.1)
        self.assertFalse(model.training)


if __name__ == "__main__":
    unittest.main()
