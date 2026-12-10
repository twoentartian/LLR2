"""Pythia-14M (random NeoX initialization) on TinyStories.

The model and initialization are those of ``py_src.language_model.pythia``
(same as the Pythia@Pile runs). The recipe follows the Pile run, AdamW with
lr 1e-3, weight decay 0.1 and gradient clipping at 1.0, but with a small batch
of 16 windows of 512 tokens, since TinyStories halves can be tiny.

Accuracy here is next-token top-1 accuracy over all target tokens; a step's
``sample_count`` is its number of target tokens, so loss and accuracy are
token-weighted when the engine averages over batches.
"""

from __future__ import annotations

import contextlib
from typing import Optional

import torch

from py_src.adapters import CustomStepAdapter
from py_src.language_model.pythia import build_pythia, reinitialize_neox
from py_src.ml_setup.ml_setup import ApplicationType, MLSetup
from py_src.ml_setup_dataset import DatasetSetup, dataset_tinystories
from py_src.ml_setup_model import ModelType
from py_src.types import StepOutput

PYTHIA_TINYSTORIES_SEQUENCE_LENGTH = 512
PYTHIA_TINYSTORIES_BATCH_SIZE = 16
PYTHIA_MAX_GRAD_NORM = 1.0


def _step(batch, model, optimizer, lr_scheduler, *, train: bool) -> StepOutput:
    should_update = train and optimizer is not None
    if should_update:
        optimizer.zero_grad(set_to_none=True)
    input_ids, labels = batch["input_ids"], batch["labels"]
    tokens = int((labels != -100).sum().item())

    autocast_context = contextlib.nullcontext()
    if input_ids.device.type == "cuda" and torch.cuda.is_bf16_supported():
        autocast_context = torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    grad_context = contextlib.nullcontext() if should_update else torch.inference_mode()
    with grad_context, autocast_context:
        # Sum of token cross-entropies and number of correct next-token argmaxes.
        loss_sum, correct = model(input_ids, labels)
    loss = loss_sum / max(tokens, 1)

    if should_update:
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), PYTHIA_MAX_GRAD_NORM)
        optimizer.step()
        if lr_scheduler is not None:
            lr_scheduler.step()

    return StepOutput(
        loss=float(loss.item()),
        sample_count=tokens,
        correct_count=int(correct.item()),
        optimizer_was_run=should_update,
    )


def _train_step(batch_index, batch, model, optimizer, lr_scheduler, extra_ctx) -> StepOutput:
    del batch_index, extra_ctx
    return _step(batch, model, optimizer, lr_scheduler, train=True)


def _evaluation_step(batch_index, batch, model, extra_ctx) -> StepOutput:
    del batch_index, extra_ctx
    return _step(batch, model, None, None, train=False)


def pythia14m_tinystories(
    override_dataset: Optional[DatasetSetup] = None,
    sequence_length: int = PYTHIA_TINYSTORIES_SEQUENCE_LENGTH,
) -> MLSetup:
    dataset = override_dataset if override_dataset is not None else dataset_tinystories(sequence_length)
    model = build_pythia()
    adapter = CustomStepAdapter(model, _train_step, _evaluation_step)
    # The steps only call model(...), so a compiled module can stand in.
    adapter.supports_torch_compile = True
    return MLSetup(
        model=model,
        adapter=adapter,
        model_type=ModelType.pythia_14m,
        training_data=dataset.train_data,
        testing_data=dataset.valdation_data,
        dataset_type=dataset.dataset_type,
        default_batch_size=PYTHIA_TINYSTORIES_BATCH_SIZE,
        has_normalization_layer=True,
        max_grad_norm=PYTHIA_MAX_GRAD_NORM,
        application_type=ApplicationType.language_model,
        reinitialize_model_fn=reinitialize_neox,
    )


__all__ = ["pythia14m_tinystories"]
