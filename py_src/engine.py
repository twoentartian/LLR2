"""Execution engine – platform-aware train / val loops.

Supports: single CUDA GPU, Intel XPU, Apple MPS, CPU, and multi-GPU via
``torch.nn.parallel.DistributedDataParallel``.

Usage::

    from py_src_new.engine import Device, train, val

    device = Device.auto()                          # picks best available
    # device = Device("cuda:0")
    # device = Device("xpu:0")
    # device = Device("mps")

    train_loader = setup.train_dataloader()
    result = train(setup.adapter, train_loader, optimizer, lr_scheduler,
                   device=device, scaler=scaler)
    val_result = val(setup.adapter, val_loader, device=device)
"""

from __future__ import annotations

from contextlib import nullcontext
import sys
from dataclasses import dataclass, field
from typing import Iterable, Optional

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data.distributed import DistributedSampler

from py_src.adapters import ModelAdapter
from py_src.precision import inference_autocast
from py_src.util import MovingAverage
from py_src import distributed


# ---------------------------------------------------------------------------
# Device abstraction
# ---------------------------------------------------------------------------

class Device:
    """Thin wrapper around ``torch.device`` with helpers for AMP and DDP."""

    def __init__(self, device: str | torch.device):
        if isinstance(device, str):
            device = torch.device(device)
        self.device = device

    # -- convenience constructors ------------------------------------------

    @classmethod
    def auto(cls) -> "Device":
        """Pick the best single device available."""
        if torch.cuda.is_available():
            return cls.cuda(torch.cuda.current_device() if distributed.enabled() else 0)
        if cls._is_xpu_available():
            return cls("xpu:0")
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return cls("mps")
        return cls("cpu")

    @classmethod
    def cuda(cls, index: int = 0) -> "Device":
        return cls(f"cuda:{index}")

    @classmethod
    def xpu(cls, index: int = 0) -> "Device":
        return cls(f"xpu:{index}")

    @classmethod
    def mps(cls) -> "Device":
        return cls("mps")

    @classmethod
    def cpu(cls) -> "Device":
        return cls("cpu")

    # -- AMP helpers -------------------------------------------------------

    @property
    def supports_amp(self) -> bool:
        return self.device.type in ("cuda", "xpu")

    def make_scaler(self) -> Optional[torch.amp.GradScaler]: # type: ignore
        if self.supports_amp:
            return torch.amp.GradScaler(self.device.type) # type: ignore
        return None

    @staticmethod
    def _is_xpu_available() -> bool:
        xpu = getattr(torch, "xpu", None)
        if xpu is None or not hasattr(xpu, "is_available"):
            return False
        try:
            return bool(xpu.is_available())
        except RuntimeError:
            return False

    # -- DDP helpers -------------------------------------------------------

    @staticmethod
    def init_distributed(backend: str = "nccl"):
        """Initialise the default process group for DDP."""
        if not dist.is_initialized():
            dist.init_process_group(backend=backend)

    def wrap_ddp(self, model: torch.nn.Module) -> DDP:
        """Wrap *model* in ``DistributedDataParallel``."""
        model = model.to(self.device)
        return DDP(model, device_ids=[self.device.index] if self.device.type == "cuda" else None)

    @staticmethod
    def make_distributed_sampler(dataset, shuffle: bool = True) -> DistributedSampler:
        return DistributedSampler(dataset, shuffle=shuffle)

    def __repr__(self) -> str:
        return f"Device({self.device})"


# ---------------------------------------------------------------------------
# Train result
# ---------------------------------------------------------------------------

@dataclass
class TrainResult:
    total_loss: float = 0.0
    total_count: int = 0
    total_correct: Optional[int] = None
    total_accuracy_count: Optional[int] = None
    iterations: int = 0
    moving_average_loss: Optional[float] = None
    stop_reason: Optional[str] = None

    @property
    def avg_loss(self) -> float:
        return self.total_loss / self.total_count if self.total_count else 0.0

    @property
    def accuracy(self) -> Optional[float]:
        if self.total_correct is None:
            return None
        count = self.total_count if self.total_accuracy_count is None else self.total_accuracy_count
        return self.total_correct / count if count else 0.0


@dataclass
class ValResult:
    total_loss: float = 0.0
    total_count: int = 0
    total_correct: Optional[int] = None
    total_accuracy_count: Optional[int] = None
    extra: dict = field(default_factory=dict)

    @property
    def avg_loss(self) -> float:
        return self.total_loss / self.total_count if self.total_count else 0.0

    @property
    def accuracy(self) -> Optional[float]:
        if self.total_correct is None:
            return None
        count = self.total_count if self.total_accuracy_count is None else self.total_accuracy_count
        return self.total_correct / count if count else 0.0


# ---------------------------------------------------------------------------
# Train
# ---------------------------------------------------------------------------

def train(
    adapter: ModelAdapter,
    dataloader: Iterable,
    optimizer: Optional[torch.optim.Optimizer],
    lr_scheduler: Optional[torch.optim.lr_scheduler.LRScheduler] = None,
    *,
    device: Device,
    scaler: Optional[torch.amp.GradScaler] = None, # type: ignore
    backpropagation: bool = True,
    training_mode: bool = True,
    min_rounds: Optional[int] = None,
    max_rounds: Optional[int] = None,
    loss_threshold: Optional[float] = None,
    gradient_accumulate_every: int = 1,
    max_grad_norm: Optional[float] = None,
) -> TrainResult:
    """Run training for one epoch or for an adaptive number of batches.

    Parameters
    ----------
    adapter:
        A :class:`ModelAdapter` that knows how to do a single train step.
    dataloader:
        Any iterable that yields batches.
    optimizer / lr_scheduler:
        Can be ``None`` when ``backpropagation=False`` (forward-only mode).
    device:
        The :class:`Device` to run on.
    scaler:
        An AMP ``GradScaler`` (pass ``None`` to disable mixed precision).
    backpropagation:
        Set to ``False`` to only compute the forward pass (no weight updates).
    training_mode:
        When ``True`` the model is put into ``train()`` mode before the loop.
        When ``False`` it is put into ``eval()`` mode while still using the
        adapter's ``train_step`` interface.
    min_rounds / max_rounds / loss_threshold:
        When ``max_rounds`` is provided, training can span multiple passes over
        *dataloader*. The loop stops when the moving average of the last
        ``min_rounds`` losses drops below ``loss_threshold`` (after at least
        ``min_rounds`` batches) or when ``max_rounds`` batches have been run.
    """
    if gradient_accumulate_every < 1:
        raise ValueError("gradient_accumulate_every must be at least 1")

    model = adapter.get_model()
    model.train(training_mode)
    model.to(device.device)

    result = TrainResult()
    adaptive_mode = any(value is not None for value in (min_rounds, max_rounds, loss_threshold))
    if adaptive_mode and max_rounds is None:
        raise ValueError("Adaptive training requires max_rounds to avoid infinite loops")

    step_limit = max_rounds if max_rounds is not None else sys.maxsize

    min_rounds_value = max(0, min_rounds or 0)
    moving_average = MovingAverage(max(1, min_rounds_value)) if adaptive_mode else None
    stop_after_single_epoch = not adaptive_mode
    step_context = nullcontext if backpropagation else torch.inference_mode
    end_of_epoch = object()

    should_stop = False
    accumulated_batches = 0
    while result.iterations < step_limit and not should_stop:
        epoch_had_batches = False
        batch_iterator = iter(dataloader)
        batch_idx = 0
        next_batch = next(batch_iterator, end_of_epoch)

        while next_batch is not end_of_epoch and result.iterations < step_limit and not should_stop:
            epoch_had_batches = True
            batch = next_batch

            next_batch = next(batch_iterator, end_of_epoch)
            is_last_batch_in_epoch = next_batch is end_of_epoch

            accumulated_batches += 1
            zero_grad = backpropagation and accumulated_batches == 1
            is_accumulation_boundary = accumulated_batches >= gradient_accumulate_every
            is_last_allowed_round = (result.iterations + 1) >= step_limit
            step_optimizer = (
                backpropagation
                and (
                    is_accumulation_boundary
                    or is_last_batch_in_epoch
                    or is_last_allowed_round
                )
            )
            loss_divisor = (
                accumulated_batches
                if step_optimizer and accumulated_batches < gradient_accumulate_every
                else gradient_accumulate_every
            )
            if (step_optimizer and 1 < accumulated_batches < gradient_accumulate_every):
                # Previous microbatches in this short final group used the
                # full divisor. Rescale them before adding the final gradient
                # so every microbatch in the group has the same weight.
                with torch.no_grad():
                    for parameter in model.parameters():
                        if parameter.grad is not None:
                            parameter.grad.mul_(gradient_accumulate_every / accumulated_batches)

            sync_context = (
                model.no_sync()
                if isinstance(model, DDP) and backpropagation and not step_optimizer
                else nullcontext()
            )
            with sync_context, step_context():
                out = adapter.train_step(
                    batch=batch,
                    batch_idx=batch_idx,
                    optimizer=optimizer,
                    lr_scheduler=lr_scheduler,
                    device=device.device,
                    scaler=scaler,
                    backpropagation=backpropagation,
                    zero_grad=zero_grad,
                    step_optimizer=step_optimizer,
                    loss_divisor=loss_divisor,
                    max_grad_norm=max_grad_norm,
                )

            result.total_loss += out.loss * out.sample_count
            result.total_count += out.sample_count
            if out.correct_count is not None:
                result.total_correct = (result.total_correct or 0) + out.correct_count
            if out.accuracy_count is not None:
                result.total_accuracy_count = (result.total_accuracy_count or 0) + out.accuracy_count
            result.iterations += 1

            if step_optimizer:
                accumulated_batches = 0

            if backpropagation and out.optimizer_was_run:
                adapter.post_train_step()

            if moving_average is not None:
                loss = out.loss
                if distributed.enabled():
                    totals = torch.tensor([loss * out.sample_count, out.sample_count],
                                          dtype=torch.float64, device=device.device)
                    distributed.sum_tensor(totals)
                    loss = float((totals[0] / totals[1]).item())
                result.moving_average_loss = moving_average.add(loss)
                if (
                    loss_threshold is not None
                    and result.iterations >= min_rounds_value
                    and (not backpropagation or accumulated_batches == 0)
                    and result.moving_average_loss <= loss_threshold
                ):
                    result.stop_reason = "loss_threshold"
                    should_stop = True
                    break

            batch_idx += 1

        if not epoch_had_batches:
            break
        if stop_after_single_epoch:
            break

    if result.stop_reason is None and result.iterations >= step_limit:
        if max_rounds is not None and result.iterations >= max_rounds:
            result.stop_reason = "max_rounds"

    _reduce_result(result, device)
    return result


# ---------------------------------------------------------------------------
# Val
# ---------------------------------------------------------------------------

def _val_local(
    adapter: ModelAdapter,
    dataloader: Iterable,
    *,
    device: Device,
    precision: str = "bf16",
) -> ValResult:
    """Run one epoch of validation.

    Parameters
    ----------
    adapter:
        A :class:`ModelAdapter` that knows how to do a single val step.
    dataloader:
        Any iterable that yields batches.
    device:
        The :class:`Device` to run on.
    """
    model = adapter.get_model()
    model.eval()
    model.to(device.device)

    adapter.on_validation_epoch_start()

    result = ValResult()

    with torch.inference_mode(), inference_autocast(device.device, precision):
        for batch_idx, batch in enumerate(dataloader):
            out = adapter.val_step(batch, batch_idx, device.device)
            result.total_loss += out.loss * out.sample_count
            result.total_count += out.sample_count
            if out.correct_count is not None:
                result.total_correct = (result.total_correct or 0) + out.correct_count
            if out.accuracy_count is not None:
                result.total_accuracy_count = (result.total_accuracy_count or 0) + out.accuracy_count
            result.extra.update(out.extra)

    # let the adapter aggregate (e.g. Lightning collects metrics internally)
    epoch_metrics = adapter.on_validation_epoch_end()
    if epoch_metrics:
        if "loss" in epoch_metrics:
            result.total_loss = epoch_metrics["loss"] * result.total_count
        if "correct_count" in epoch_metrics:
            result.total_correct = epoch_metrics["correct_count"]
        result.extra.update(epoch_metrics)

    return result


def _reduce_result(result: TrainResult | ValResult, device: Device) -> None:
    if not distributed.enabled():
        return
    totals = torch.tensor(
        [result.total_loss, result.total_count, result.total_correct or 0,
         int(result.total_correct is not None), result.total_accuracy_count or 0,
         int(result.total_accuracy_count is not None)], dtype=torch.float64, device=device.device,
    )
    distributed.sum_tensor(totals)
    loss, count, correct, has_correct, accuracy_count, has_accuracy_count = totals.tolist()
    result.total_loss = loss
    result.total_count = int(count)
    result.total_correct = int(correct) if has_correct else None
    result.total_accuracy_count = int(accuracy_count) if has_accuracy_count else None


def val(adapter: ModelAdapter, dataloader: Iterable, *, device: Device, precision: str = "bf16") -> ValResult:
    """Evaluate exact shards, allowing different numbers of batches per rank.

    DDP forwards can broadcast buffers, so validation uses the underlying
    module after one buffer broadcast rather than entering DDP collectives.
    Native CUDA BF16 is used by default; pass ``precision="fp32"`` for FP32.
    """
    model = adapter.get_model()
    distributed.broadcast_model(model, buffers_only=True)
    if isinstance(model, DDP):
        adapter._model = model.module
    try:
        result = _val_local(adapter, dataloader, device=device, precision=precision)
    finally:
        if isinstance(model, DDP):
            adapter._model = model
    _reduce_result(result, device)
    return result
