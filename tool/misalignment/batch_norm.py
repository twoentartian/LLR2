"""BatchNorm running statistics in the two-sided misalignment updates.

Each update runs a train-mode forward on the descended half and one on the
ascended half. Both update the BatchNorm running statistics, so the stored
statistics end up averaging both halves, while the weights memorize only the
descended half. Evaluating with those statistics understates the accuracy on
the descended half and therefore the gap.

:class:`BatchNormFreezer` restores the running statistics after the ascended
forward: the stored statistics then follow the descended half only, as in
ordinary training. Weights and gradients are unchanged, since a train-mode
forward normalizes with the batch statistics either way.

:func:`recompute_batch_norm_statistics` replaces the stored statistics of a
finished model with a cumulative average over the given loaders.
"""
from __future__ import annotations

import contextlib
from typing import Any, Iterable

import torch
from torch import nn


def batch_norm_modules(model: nn.Module) -> list[nn.modules.batchnorm._BatchNorm]:
    return [module for module in model.modules() if isinstance(module, nn.modules.batchnorm._BatchNorm)]


def batch_norm_running_buffers(model: nn.Module) -> list[torch.Tensor]:
    """running_mean, running_var and num_batches_tracked of every tracking BatchNorm."""
    return [buffer for module in batch_norm_modules(model) if module.track_running_stats
            for buffer in (module.running_mean, module.running_var, module.num_batches_tracked)
            if buffer is not None]


class BatchNormFreezer:
    """Context manager factory that restores BatchNorm running statistics on exit.

    The backup tensors are allocated once; ``torch._foreach_copy_`` keeps the
    save and restore on the device and outside any compiled graph. Without
    BatchNorm layers (or with ``enabled=False``) ``frozen()`` does nothing.
    """

    def __init__(self, model: nn.Module, *, enabled: bool = True) -> None:
        self.buffers = batch_norm_running_buffers(model) if enabled else []
        self.backup = [buffer.clone() for buffer in self.buffers]

    @property
    def active(self) -> bool:
        return bool(self.buffers)

    @contextlib.contextmanager
    def frozen(self):
        if not self.buffers:
            yield
            return
        torch._foreach_copy_(self.backup, self.buffers)
        try:
            yield
        finally:
            torch._foreach_copy_(self.buffers, self.backup)


def _model_input(batch: Any) -> Any:
    return batch["text"] if isinstance(batch, dict) else batch[0]


@torch.no_grad()
def recompute_batch_norm_statistics(model: nn.Module, loaders: Iterable[Iterable], device: torch.device,
                                    move_batch, max_batches: int = -1) -> None:
    """Replace BatchNorm running statistics with cumulative averages over ``loaders``.

    With ``max_batches`` > 0 only the first batches of each loader are used;
    evaluation loaders keep the fixed shuffled partition order, so this is a
    random subset of each half. The model is left in eval mode.
    """
    norms = batch_norm_modules(model)
    momenta = [module.momentum for module in norms]
    for module in norms:
        module.reset_running_stats()
        module.momentum = None  # cumulative moving average over all batches
    model.train()
    try:
        for loader in loaders:
            for index, raw_batch in enumerate(loader):
                if 0 < max_batches <= index:
                    break
                model(_model_input(move_batch(raw_batch, device)))
    finally:
        for module, momentum in zip(norms, momenta, strict=True):
            module.momentum = momentum
        model.eval()
