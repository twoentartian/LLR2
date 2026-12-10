"""Masked diffusion LM (MDLM) with the Pythia-14M backbone on TinyStories.

The model is ``py_src.language_model.mdlm``: Pythia-14M's GPT-NeoX with
bidirectional attention and token 50277 as ``[MASK]`` (same parameter count
and initialization as ``pythia14m_tinystories``). Batch and clipping match
the Pythia preset: 16 windows of 512 tokens, gradient-norm clip 1.0. Optimizer
recipes are in ``py_src/complete_ml_setup.py`` (``LANGUAGE_MODEL_RECIPES``).

``loss`` is the masked-diffusion ELBO per real token (``sample_count`` real
tokens); accuracy is the top-1 accuracy of the masked tokens
(``correct_count`` / ``accuracy_count``).
Evaluation masks batch ``i`` with the fixed draw ``MDLM_EVAL_SEED + i``, so
repeated evaluations of an unshuffled loader score the same masked inputs.
"""

from __future__ import annotations

import contextlib
from typing import Optional

import torch

from py_src.adapters import CustomStepAdapter
from py_src.language_model.mdlm import build_mdlm, evaluation_noise, training_noise
from py_src.language_model.pythia import reinitialize_neox
from py_src.ml_setup.ml_setup import ApplicationType, MLSetup
from py_src.ml_setup_dataset import DatasetSetup, dataset_tinystories
from py_src.ml_setup_model import ModelType
from py_src.types import StepOutput

from .pythia import PYTHIA_MAX_GRAD_NORM, PYTHIA_TINYSTORIES_BATCH_SIZE, PYTHIA_TINYSTORIES_SEQUENCE_LENGTH

MDLM_EVAL_SEED = 20261210


def _step(batch, model, optimizer, lr_scheduler, *, train: bool, noise=None) -> StepOutput:
    should_update = train and optimizer is not None
    if should_update:
        optimizer.zero_grad(set_to_none=True)
    input_ids, labels = batch["input_ids"], batch["labels"]
    tokens = int((labels != -100).sum().item())

    autocast_context = contextlib.nullcontext()
    if input_ids.device.type == "cuda" and torch.cuda.is_bf16_supported():
        autocast_context = torch.autocast(device_type="cuda", dtype=torch.bfloat16)
    if noise is None:
        # Drawn eagerly, outside a compiled model: torch.compile cannot trace
        # torch.rand with the symbolic batch size of a short final batch.
        noise = training_noise(input_ids.shape, generator=None, device=input_ids.device)
    grad_context = contextlib.nullcontext() if should_update else torch.inference_mode()
    with grad_context, autocast_context:
        loss_sum, correct, masked = model(input_ids, labels, noise=noise)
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
        accuracy_count=int(masked.item()),
        optimizer_was_run=should_update,
    )


def _train_step(batch_index, batch, model, optimizer, lr_scheduler, extra_ctx) -> StepOutput:
    del batch_index, extra_ctx
    return _step(batch, model, optimizer, lr_scheduler, train=True)


def _evaluation_step(batch_index, batch, model, extra_ctx) -> StepOutput:
    del extra_ctx
    input_ids = batch["input_ids"]
    probability, draw = evaluation_noise(input_ids.shape[0], input_ids.shape[1], seed=MDLM_EVAL_SEED + batch_index)
    noise = (probability.to(input_ids.device), draw.to(input_ids.device))
    return _step(batch, model, None, None, train=False, noise=noise)


def mdlm14m_tinystories(
    override_dataset: Optional[DatasetSetup] = None,
    sequence_length: int = PYTHIA_TINYSTORIES_SEQUENCE_LENGTH,
) -> MLSetup:
    dataset = override_dataset if override_dataset is not None else dataset_tinystories(sequence_length)
    model = build_mdlm()
    adapter = CustomStepAdapter(model, _train_step, _evaluation_step)
    # The steps only call model(...), so a compiled module can stand in.
    adapter.supports_torch_compile = True
    return MLSetup(
        model=model,
        adapter=adapter,
        model_type=ModelType.mdlm_14m,
        training_data=dataset.train_data,
        testing_data=dataset.valdation_data,
        dataset_type=dataset.dataset_type,
        default_batch_size=PYTHIA_TINYSTORIES_BATCH_SIZE,
        has_normalization_layer=True,
        max_grad_norm=PYTHIA_MAX_GRAD_NORM,
        application_type=ApplicationType.language_model,
        reinitialize_model_fn=reinitialize_neox,
    )


__all__ = ["MDLM_EVAL_SEED", "mdlm14m_tinystories"]
