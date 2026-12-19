#!/usr/bin/env python3
"""Symmetric train/validation misalignment measurement.

The input data are combined, shuffled once, and split into two equally sized
halves A and B.  By default, partition A is treated as ``train`` and
partition B as ``val``.  The default optimizer update normalizes the train and
val gradients independently per parameter tensor, combines train descent with
val ascent, and rescales the result to the norm of the train gradient.

``--initial_model_dir RUN`` starts each direction from ``RUN``'s final model
(same split). With ``--train_loss_control`` the train/val weights are not
fixed functions of the epoch but a feedback controller: before every update
``w_val`` moves by ``-gain * (smoothed batch train loss - target)/target``,
so the train loss is held at the starting model's train-half loss while the
val loss is pushed up.

The raw ``L_A - L_B`` and previous exchange-symmetric objective remain
available with ``--objective difference`` and
``--objective mean_relative_gap``.  The relative-flatness report is computed
separately on the two original losses and then averaged.  Flatness always
uses the deterministic level-0 transform, so with ``--augmentation`` it is
measured on the unaugmented halves rather than on random augmented views.

Training loaders reshuffle each half every epoch by default (``--shuffle``):
with a fixed order, ViT-B/32 on ImageNet fit only the batches next to its
current position in the epoch. Each half's order depends on its own seed and
the epoch, not on its train/val role. Evaluation and flatness keep the fixed
partition order. ``--no-shuffle`` restores the fixed training order.

Each invocation evaluates both orientations from the same initial model:
partition A as train/B as val, then B as train/A as val.

Each orientation retains the five epochs with the largest absolute accuracy
gap and the five with the largest absolute loss gap. Their checkpoint union
is measured for relative flatness after training, in addition to the final
model; an epoch selected by both rankings is measured only once.

Every epoch also records per-weight-tensor sample variance in a direction-
specific CSV, using scientific notation with four significant digits.

For models with a tokenizer module (such as CCT), epoch-end evaluation also
reports its exact nonzero output-element ratio on each complete partition.

Gradient geometry is accumulated on the device and copied to the host once
per epoch. CUDA AMP, when enabled, covers training and evaluation, but not
the second-order relative-flatness measurements.

CUDA gradient combination is also fused with torch.compile by default when
model compilation is enabled. Epoch weights are tensor inputs, so changing
them does not trigger recompilation. --no-compile-gradient-combination keeps
the original eager calculation; compilation failures also fall back to it.

In the normalized two-sided update, BatchNorm running statistics are restored
after every val (ascended) forward (``--freeze_bn_on_ascent``, the default), so
they follow the train half only. Before this, they averaged both halves while
the weights fit only the train half, and evaluating with them understated the
train accuracy and the gap late in training (e.g. ResNet-18 on CIFAR-10 with
Adam at lr 5e-4, wd 0: train accuracy 0.98 -> 0.54).
``--no-freeze_bn_on_ascent`` restores that behaviour.

The normalized two-sided update accepts arithmetic gradient-weight expressions
in the variable ``f`` (the normalized epoch fraction). The defaults are the
constant expressions ``0.5`` and ``0.5`` for train and val respectively.

Supported datasets are MNIST, CIFAR-10, CIFAR-100, ImageNet-1k/21k-p, and a modular
dataset folder containing train.txt/val.txt (and optionally test.txt).
ImageNet defaults to the shared high-accuracy ImageNet DALI pipeline: CPU
decoding and GPU preprocessing for training, evaluation and flatness. Other
datasets keep PyTorch; --loader_backend pytorch selects the PyTorch path.
"""

from __future__ import annotations

import argparse
import ast
import csv
import contextlib
import json
import logging
import math
import os
import operator
import re
import secrets
import subprocess
import sys
import time
from collections.abc import Iterable
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import ConcatDataset, DataLoader, Dataset, Subset
from tqdm.auto import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from misalignment.epoch_order import ORDER_RNG, EpochOrderSampler, epoch_order
from misalignment.augmentation import (
    CLIP_DATASETS,
    IMAGENET_DATASETS,
    build_augmentation,
    describe_augmentation,
    parse_augmentation_level,
)
from misalignment.optimizer import build_optimizer_and_scheduler
from misalignment.checkpoints import GapCheckpointTracker
from misalignment.variance import EpochWeightVarianceRecorder
from misalignment.tokenizer_stats import TOKENIZER_RATIO_FIELDS, TokenizerOutputMonitor
from misalignment.token_norms import TokenNormMonitor, TokenNormRecorder
from misalignment.gradient_geometry import GRADIENT_GEOMETRY_FIELDS, GradientGeometryAccumulator
from misalignment.gradient_combination import NormalizedGradientCombiner, combine_normalized_gradient_tensors
from misalignment.batch_norm import BatchNormFreezer, batch_norm_running_buffers
from misalignment.source_fingerprint import bundle_source_fingerprint
from misalignment.dali_loader import (
    DaliImageNetLoader, close_dali_loaders, loader_runtime_info, resolve_loader_backend,
)

from py_src.ml_setup import get_ml_setup_from_config
from py_src.ml_setup.grokking import arithmetic_addition_grokking, build_grokking_model
from py_src.ml_setup_dataset import ArithmeticDataset, DatasetSetup, DatasetType
from py_src.model_opti_save_load import load_model_state_file, save_model_state
from py_src.util import re_initialize_model, set_seed, setup_logging
from py_src import distributed
from py_src.precision import inference_autocast, inference_dtype
from py_src.ml_setup.vit import VIT_LEGACY_PRESET
from py_src.ml_setup.convnext import CONVNEXT_OFFICIAL_PRESET

logger = logging.getLogger("misalignment_measurement_2")

# The objective is expressed in terms of non-negative losses.  The unit offset
# makes the logarithm and relative-gap denominator well behaved as a loss
# approaches zero; it is fixed rather than exposed as a task-specific
# hyperparameter.
OBJECTIVE_OFFSET = 1.0


@dataclass
class DatasetBundle:
    partition_a: Dataset
    partition_b: Dataset
    ml_setup: Any
    dataset_name: str
    dataset_type_name: str
    source_examples: int
    permutation: torch.Tensor
    excluded_indices: torch.Tensor
    modular: bool
    eq_position: int | None = None
    model_preset: int | None = None
    # Unaugmented views of partition_a/partition_b for relative flatness;
    # None means the training partitions are already deterministic.
    flatness_partition_a: Dataset | None = None
    flatness_partition_b: Dataset | None = None
    # DataLoader collate function (Flickr30k: tokenizes the five captions).
    collate_fn: Any = None


@dataclass
class LossMetrics:
    loss: float
    accuracy: float
    examples: int
    tokenizer_nonzero_ratio: float | None = None
    token_norms: dict[str, dict] | None = None


def _parse_augmentation(value: str) -> int:
    return parse_augmentation_level(value)


def _normalize_dataset_name(value: str) -> str:
    name = value.lower()
    return "imagenet21k_p" if name in {"imagenet21k", "imagenet21k-p", "imagenet21kp"} else name


def _default_model_type(dataset_name: str) -> str:
    return {
        "mnist": "lenet5",
        "cifar10": "resnet18_bn",
        "cifar100": "resnet18_bn",
        "noise_cifar10": "resnet18_bn",
        "imagenet1k": "resnet18_bn",
        "imagenet21k_p": "vit_b_32",
        "flickr30k": "nanoclip_default",
        "flowers102": "ddpm_flowers102",
        "modular": "transformer_for_grokking",
    }[dataset_name]


def _infer_modulus(dataset_path: Path, requested: int | None) -> int:
    if requested is not None:
        return int(requested)
    match = re.search(r"modulus(\d+)", dataset_path.name)
    if match is None:
        raise ValueError("Could not infer modular modulus; pass --modulus")
    return int(match.group(1))


class AugmentedDataset(Dataset):
    """Bind augmentation randomness to source index and epoch, not A/B name.

    Exchanging the halves therefore keeps each image's augmentation identical.
    ``epoch`` lives in a shared-memory tensor: persistent DataLoader workers
    hold a copy of the dataset taken when they start, so a plain attribute
    set by the main process afterwards would never reach them and every
    epoch would reuse the first epoch's views.
    """

    def __init__(self, dataset: Dataset, transform, seed: int, stochastic: bool) -> None:
        self.dataset = dataset
        self.transform = transform
        self.seed = int(seed)
        self.stochastic = stochastic
        self._epoch = torch.zeros((), dtype=torch.int64).share_memory_()

    @property
    def epoch(self) -> int:
        return int(self._epoch.item())

    @epoch.setter
    def epoch(self, value: int) -> None:
        self._epoch.fill_(int(value))

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int):
        image, target = self.dataset[index]
        if self.stochastic:
            # All bundled torchvision transformations use the CPU torch RNG.
            # Seeding its default generator avoids changing the CUDA RNG.
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(self.seed + 1_000_003 * self.epoch + int(index))
                image = self.transform(image)
        else:
            image = self.transform(image)
        return image, target


def _set_augmentation_epoch(dataset: Dataset, epoch: int) -> None:
    if isinstance(dataset, Subset):
        _set_augmentation_epoch(dataset.dataset, epoch)
    elif isinstance(dataset, AugmentedDataset):
        dataset.epoch = epoch


def _set_loader_epoch(loader, epoch: int) -> None:
    """Advance augmentation views and, for shuffled training loaders, the order.

    DALI loaders read the epoch from their dataset and reorder themselves.
    """
    _set_augmentation_epoch(loader.dataset, epoch)
    sampler = getattr(loader, "sampler", None)
    if isinstance(sampler, EpochOrderSampler):
        sampler.set_epoch(epoch)
    if isinstance(loader, _DeviceCachedLoader):
        loader.set_epoch(epoch)


def _split_indices(count: int, *, seed: int, odd_size_policy: str) -> tuple[torch.Tensor, torch.Tensor]:
    if count < 2:
        raise ValueError(f"The combined dataset must contain at least two examples, got {count}")
    if count % 2 and odd_size_policy == "error":
        raise ValueError(f"Cannot divide {count} examples equally; use --odd_size_policy drop")
    generator = torch.Generator(device="cpu").manual_seed(int(seed))
    permutation = torch.randperm(count, generator=generator)
    used = count - count % 2
    return permutation, permutation[used:]


def _split_dataset(dataset: Dataset, *, seed: int, odd_size_policy: str) -> tuple[Dataset, Dataset, torch.Tensor, torch.Tensor]:
    count = len(dataset)
    permutation, excluded = _split_indices(count, seed=seed, odd_size_policy=odd_size_policy)
    midpoint = count // 2
    first = permutation[:midpoint].tolist()
    second = permutation[midpoint:2 * midpoint].tolist()
    return Subset(dataset, first), Subset(dataset, second), permutation, excluded


def _flatness_partitions(
    ml_setup, dataset_name: str, augmentation: int, source: Dataset,
    partition_a: Subset, partition_b: Subset, seed: int,
) -> tuple[Dataset, Dataset]:
    """Same A/B examples as training, but with the deterministic level-0 transform.

    Relative flatness is a property of the loss on the data themselves; with
    stochastic augmentation it would otherwise depend on whichever random
    views the flatness pass happens to draw.
    """
    if augmentation == 0:
        return partition_a, partition_b
    clean = AugmentedDataset(source, build_augmentation(ml_setup, dataset_name, 0), seed=seed, stochastic=False)
    return Subset(clean, partition_a.indices), Subset(clean, partition_b.indices)


def _load_modular_bundle(args, model_type: str) -> DatasetBundle:
    dataset_path = Path(args.dataset_path).expanduser().resolve()
    if not dataset_path.is_dir():
        raise FileNotFoundError(f"modular dataset folder does not exist: {dataset_path}")
    modulus = _infer_modulus(dataset_path, args.modulus)
    preferred_files = [dataset_path / name for name in ("train.txt", "val.txt", "test.txt")]
    files = [path for path in preferred_files if path.is_file()]
    if not files:
        files = sorted(path for path in dataset_path.glob("*.txt") if path.name != "tokenizer.txt")
    if len(files) < 2:
        raise ValueError(f"expected at least two modular .txt files in {dataset_path}")
    tokenizer_path = dataset_path / "tokenizer.txt"
    tokenizer_arg = str(tokenizer_path) if tokenizer_path.is_file() else None
    loaded = [
        ArithmeticDataset.load_from_file(
            str(path),
            modulus,
            name=str(dataset_path),
            train=True,
            tokenizer_path=tokenizer_arg,
        )
        for path in files
    ]
    tokenizer = loaded[0].tokenizer
    data = torch.cat([item.data for item in loaded], dim=0)
    if getattr(args, "modular_split", "random") == "files":
        # Keep the dataset's own split: A = train.txt, B = val.txt, in file order.
        if [path.name for path in files] != ["train.txt", "val.txt"]:
            raise ValueError(f"--modular_split files needs exactly train.txt and val.txt in {dataset_path}, "
                             f"found {[path.name for path in files]}")
        count_a = int(loaded[0].data.shape[0])
        permutation = torch.arange(data.shape[0])
        excluded = torch.empty(0, dtype=torch.long)
        data_a = ArithmeticDataset(str(dataset_path), data[:count_a], modulus, True, tokenizer=tokenizer)
        data_b = ArithmeticDataset(str(dataset_path), data[count_a:], modulus, False, tokenizer=tokenizer)
        logger.info("modular split from files: A = train.txt (%d), B = val.txt (%d)",
                    count_a, data.shape[0] - count_a)
    else:
        permutation, excluded = _split_indices(data.shape[0], seed=args.split_seed,
                                               odd_size_policy=args.odd_size_policy)
        midpoint = data.shape[0] // 2
        data_a = ArithmeticDataset(str(dataset_path), data[permutation[:midpoint]], modulus, True,
                                   tokenizer=tokenizer)
        data_b = ArithmeticDataset(str(dataset_path), data[permutation[midpoint:2 * midpoint]], modulus, False,
                                   tokenizer=tokenizer)
    custom_setup = DatasetSetup(DatasetType.arithmetic_addition, data_a, data_b)
    ml_setup = arithmetic_addition_grokking(override_dataset=custom_setup)
    if any(value is not None for value in (args.m_nlayer, args.m_n_heads, args.m_d_model, args.m_context_len, args.m_pos_encoding)):
        ml_setup.model = build_grokking_model(
            data_a, n_layers=args.m_nlayer, n_heads=args.m_n_heads, d_model=args.m_d_model,
            context_len=args.m_context_len, position_encoding=args.m_pos_encoding,
        )
    if model_type != "transformer_for_grokking":
        raise ValueError("modular datasets require --model_type transformer_for_grokking")
    eq_positions = (data_a.data[0] == tokenizer.stoi["="]).nonzero(as_tuple=False).flatten()
    if eq_positions.numel() != 1:
        raise ValueError("each modular equation must contain exactly one '=' token")
    eq_position = int(eq_positions.item()) - 1
    return DatasetBundle(
        partition_a=ml_setup.training_data,
        partition_b=ml_setup.testing_data,
        ml_setup=ml_setup,
        dataset_name=str(dataset_path),
        dataset_type_name=DatasetType.arithmetic_addition.name,
        source_examples=int(data.shape[0]),
        permutation=permutation,
        excluded_indices=excluded,
        modular=True,
        eq_position=eq_position,
    )


def disable_dropout(model: nn.Module) -> int:
    """Set ``p = 0`` in every torch.nn dropout layer; returns how many there were."""
    layers = [module for module in model.modules() if isinstance(module, nn.modules.dropout._DropoutNd)]
    for module in layers:
        module.p = 0.0
    return len(layers)


def set_convnext_stochastic_depth(model: nn.Module, probability: float) -> None:
    """Reset torchvision ConvNeXt's linearly increasing per-block drop rates.

    Block i of n gets probability * i / (n - 1), the rule torchvision applies
    to stochastic_depth_prob at construction. Stochastic depth has no
    parameters, so changing it does not alter the initialization.
    """
    from torchvision.models.convnext import CNBlock

    blocks = [module for module in model.modules() if isinstance(module, CNBlock)]
    if not blocks:
        raise ValueError("--stochastic_depth_prob is only supported for ConvNeXt models")
    for index, block in enumerate(blocks):
        block.stochastic_depth.p = probability * index / max(1, len(blocks) - 1)


def _stochastic_depth_prob(model: nn.Module | None) -> float | None:
    """Return the final-block drop rate, i.e. stochastic_depth_prob, if any."""
    from torchvision.ops import StochasticDepth

    if model is None:
        return None
    rates = [module.p for module in model.modules() if isinstance(module, StochasticDepth)]
    return max(rates) if rates else None


def _load_image_bundle(args, dataset_name: str, model_type: str, augmentation: int) -> DatasetBundle:
    # Bind augmentation below instead of using the high-accuracy loader's
    # batch transforms. Mixup/CutMix is not used in this experiment.
    factory_preset = getattr(args, "model_preset", None)
    if factory_preset is None:
        if model_type.startswith("convnext") and dataset_name == "imagenet21k_p":
            factory_preset = CONVNEXT_OFFICIAL_PRESET
        elif dataset_name in IMAGENET_DATASETS:
            factory_preset = VIT_LEGACY_PRESET if model_type.startswith("vit_b_32") else 1
        else:
            factory_preset = 0
    ml_setup = get_ml_setup_from_config(model_type, dataset_type=dataset_name, preset=factory_preset)
    if getattr(args, "stochastic_depth_prob", None) is not None:
        set_convnext_stochastic_depth(ml_setup.model, args.stochastic_depth_prob)
    common_transform = build_augmentation(ml_setup, dataset_name, augmentation)
    if not hasattr(ml_setup.training_data, "transform") or not hasattr(ml_setup.testing_data, "transform"):
        raise TypeError(f"{dataset_name} datasets do not expose torchvision transforms")
    ml_setup.training_data.transform = None
    ml_setup.testing_data.transform = None
    source = ConcatDataset([ml_setup.training_data, ml_setup.testing_data])
    combined = AugmentedDataset(source, common_transform, seed=args.random_seed, stochastic=augmentation > 0)
    partition_a, partition_b, permutation, excluded = _split_dataset(
        combined, seed=args.split_seed, odd_size_policy=args.odd_size_policy,
    )
    flatness_partition_a, flatness_partition_b = _flatness_partitions(
        ml_setup, dataset_name, augmentation, source, partition_a, partition_b, args.random_seed,
    )
    return DatasetBundle(
        partition_a=partition_a,
        partition_b=partition_b,
        ml_setup=ml_setup,
        dataset_name=dataset_name,
        dataset_type_name=dataset_name,
        source_examples=len(combined),
        permutation=permutation,
        excluded_indices=excluded,
        modular=False,
        model_preset=factory_preset,
        flatness_partition_a=flatness_partition_a,
        flatness_partition_b=flatness_partition_b,
    )


class _CaptionedImages(Dataset):
    """Flickr30k images with all their captions under one fixed transform."""

    def __init__(self, base: Dataset, transform) -> None:
        self.base = base
        self.transform = transform

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, index: int):
        image, captions = self.base[index]
        return self.transform(image), captions


def _load_clip_bundle(args, dataset_name: str, model_type: str, augmentation: int) -> DatasetBundle:
    """Image-text contrastive data: Flickr30k for NanoCLIP.

    The 80/20 train/val split of the loader is merged and re-split into two
    halves, like the image datasets. Every training and evaluation batch uses
    all five captions of each image (see ``_clip_loss_and_accuracy``).
    """
    if augmentation != 0:
        raise ValueError(f"{dataset_name} supports only --augmentation none/0")
    factory_preset = getattr(args, "model_preset", None) or 0
    if model_type != "nanoclip_default":
        raise ValueError(f"{dataset_name} supports only --model_type nanoclip_default, got {model_type!r}")
    from py_src.ml_setup.nanoclip import nanoclip_flickr30k_default

    # Like every other misalignment run, train from a random initialization
    # unless --clip_pretrained is given. The initialization matches
    # generate_high_accuracy_model.py (reset_parameters() on every module),
    # applied to encoders built without pretrained weights, so the DINOv2
    # cls_token/pos_embed that reset_parameters() does not reach are random too.
    pretrained = bool(getattr(args, "clip_pretrained", False))
    ml_setup = nanoclip_flickr30k_default(pretrained=pretrained)
    if pretrained:
        logger.info("NanoCLIP encoders: pretrained DINOv2-S/14 + MiniLM-L6")
    else:
        initializer = ml_setup.reinitialize_model_fn or re_initialize_model
        initializer(ml_setup.model)
        logger.info("NanoCLIP encoders: random initialization via %s", initializer.__name__)
    # Drop the loader's own (augmented train / resized val) transforms; both
    # halves get the deterministic transform below.
    ml_setup.training_data.img_transform = None
    ml_setup.testing_data.img_transform = None
    source = ConcatDataset([ml_setup.training_data, ml_setup.testing_data])
    combined = _CaptionedImages(source, build_augmentation(ml_setup, dataset_name, 0))
    partition_a, partition_b, permutation, excluded = _split_dataset(
        combined, seed=args.split_seed, odd_size_policy=args.odd_size_policy,
    )
    return DatasetBundle(
        partition_a=partition_a,
        partition_b=partition_b,
        ml_setup=ml_setup,
        dataset_name=dataset_name,
        dataset_type_name=dataset_name,
        source_examples=len(combined),
        permutation=permutation,
        excluded_indices=excluded,
        modular=False,
        model_preset=factory_preset,
        collate_fn=ml_setup.default_collate_fn,
    )


class _RescaleToSymmetric:
    """Map [0, 1] pixels to [-1, 1], the DDPM data range."""

    def __call__(self, sample: torch.Tensor) -> torch.Tensor:
        return 2 * sample - 1


# Every evaluation draws the same (timestep, noise) per example: evaluation
# loaders are unshuffled, so position i of each half always gets draw i.
DIFFUSION_EVAL_SEED = 20261201


def _diffusion_core(model: nn.Module) -> nn.Module | None:
    """Return the trained GaussianDiffusion inside a (compiled) DDPM model.

    CIFAR uses the vendored ``ddpm`` GaussianDiffusion (noise prediction);
    Flowers102 wraps lucidrains' GaussianDiffusion in ``train_diffusion``.
    """
    base = getattr(model, "_orig_mod", model)
    base = getattr(base, "train_diffusion", base)
    if hasattr(base, "perturb_x") or hasattr(base, "q_sample") and hasattr(base, "p_losses"):
        return base
    return None


def _is_diffusion_model(model: nn.Module) -> bool:
    return _diffusion_core(model) is not None


FIXED_ORDER = "fixed partition order"


def _loss_kind(model: nn.Module, criterion: nn.Module | None) -> str:
    """How a full-partition loss depends on the batches it is computed in.

    ``additive``: a mean of per-example terms, the same for any grouping.
    ``batch_dependent``: in-batch negatives (ContrastiveLoss), so the grouping
    of examples into batches defines the loss. ``stochastic``: the diffusion
    loss, whose timestep/noise draws are taken batch by batch.
    """
    if _is_diffusion_model(model):
        return "stochastic"
    # Matched by name: importing NanoCLIP's loss pulls in faiss and lightning.
    if type(criterion).__name__ == "ContrastiveLoss":
        return "batch_dependent"
    return "additive"


def _diffusion_transform_description(model: nn.Module) -> str:
    if hasattr(_diffusion_core(model), "q_sample"):
        return "Resize(128), CenterCrop(128), ToTensor (no flip); the model maps [0, 1] to [-1, 1]"
    return "ToTensor, rescale to [-1, 1] (no flip)"


def _load_diffusion_bundle(args, dataset_name: str, model_type: str, augmentation: int) -> DatasetBundle:
    """DDPM: merge the preset train/test images and split them into halves.

    The loss is the preset's training loss. Labels are ignored
    (unconditional models). The EMA copy is frozen: it is not part of the
    objective and is never updated here.
    """
    if augmentation != 0:
        raise ValueError(f"{model_type} supports only --augmentation none/0")
    from torchvision import transforms

    factory_preset = getattr(args, "model_preset", None) or 0
    ml_setup = get_ml_setup_from_config(model_type, dataset_type=dataset_name, preset=factory_preset)
    if not _is_diffusion_model(ml_setup.model):
        raise TypeError(f"{model_type} is not a GaussianDiffusion model")
    # CIFAR keeps its EMA copy as a registered submodule; the Flowers102
    # wrapper already excludes and freezes its EMA model.
    for name in ("ema_model", "ema_diffusion"):
        ema = getattr(ml_setup.model, name, None)
        if ema is not None:
            ema.requires_grad_(False)
    ml_setup.training_data.transform = None
    ml_setup.testing_data.transform = None
    source = ConcatDataset([ml_setup.training_data, ml_setup.testing_data])
    if dataset_name == "cifar10":
        transform = transforms.Compose([transforms.ToTensor(), _RescaleToSymmetric()])
    elif dataset_name == "flowers102":
        transform = build_augmentation(ml_setup, dataset_name, 0)
    else:
        raise ValueError(f"no DDPM transform for {dataset_name!r}")
    combined = AugmentedDataset(source, transform, seed=args.random_seed, stochastic=False)
    partition_a, partition_b, permutation, excluded = _split_dataset(
        combined, seed=args.split_seed, odd_size_policy=args.odd_size_policy,
    )
    return DatasetBundle(
        partition_a=partition_a,
        partition_b=partition_b,
        ml_setup=ml_setup,
        dataset_name=dataset_name,
        dataset_type_name=dataset_name,
        source_examples=len(combined),
        permutation=permutation,
        excluded_indices=excluded,
        modular=False,
        model_preset=factory_preset,
    )


def _diffusion_example_losses(model: nn.Module, images: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Per-image training loss at a generator-drawn timestep and noise."""
    base = _diffusion_core(model)
    count = images.shape[0]
    timesteps = torch.randint(0, base.num_timesteps, (count,), device=images.device, generator=generator)
    noise = torch.randn(images.shape, device=images.device, generator=generator, dtype=images.dtype)
    if hasattr(base, "q_sample"):
        # lucidrains p_losses without its random parts (offset noise and
        # self-conditioning are off in the preset): weighted MSE per image.
        if base.offset_noise_strength > 0 or base.self_condition:
            raise NotImplementedError("offset noise / self-conditioning are not supported")
        start = base.normalize(images)
        prediction = base.model(base.q_sample(x_start=start, t=timesteps, noise=noise), timesteps, None)
        if base.objective == "pred_noise":
            target = noise
        elif base.objective == "pred_x0":
            target = start
        elif base.objective == "pred_v":
            target = base.predict_v(start, timesteps, noise)
        else:
            raise ValueError(f"unknown diffusion objective {base.objective!r}")
        error = (prediction.float() - target.float()).square().flatten(1).mean(dim=1)
        return error * base.loss_weight[timesteps].float()
    estimated = base.model(base.perturb_x(images, timesteps, noise), timesteps, None)
    error = estimated.float() - noise.float()
    if base.loss_type == "l1":
        return error.abs().flatten(1).mean(dim=1)
    return error.square().flatten(1).mean(dim=1)


def load_dataset_bundle(args) -> DatasetBundle:
    dataset_name = _normalize_dataset_name(args.dataset)
    model_type = args.model_type or _default_model_type(dataset_name)
    augmentation = _parse_augmentation(args.augmentation)
    if dataset_name == "modular":
        if augmentation != 0:
            raise ValueError("modular datasets support only --augmentation none/0")
        return _load_modular_bundle(args, model_type)
    if dataset_name in CLIP_DATASETS:
        return _load_clip_bundle(args, dataset_name, model_type, augmentation)
    if model_type.startswith("ddpm_"):
        return _load_diffusion_bundle(args, dataset_name, model_type, augmentation)
    if dataset_name not in {"mnist", "cifar10", "cifar100", "noise_cifar10", *IMAGENET_DATASETS}:
        raise ValueError(f"unsupported dataset {dataset_name!r}")
    return _load_image_bundle(args, dataset_name, model_type, augmentation)


def _move_batch(batch: Any, device: torch.device) -> Any:
    if isinstance(batch, dict):
        return {key: value.to(device, non_blocking=True) for key, value in batch.items()}
    if isinstance(batch, (tuple, list)):
        return tuple(value.to(device, non_blocking=True) if torch.is_tensor(value) else value for value in batch)
    raise TypeError(f"unsupported batch type: {type(batch).__name__}")


def _clip_loss_and_correct(model: nn.Module, batch: Any, criterion: nn.Module) -> tuple[torch.Tensor, torch.Tensor, int]:
    """NanoCLIP symmetric contrastive loss and in-batch text-to-image accuracy.

    The loss is the preset ``ContrastiveLoss`` averaged over the five
    captions, exactly as ``NanoCLIP.training_step``. Accuracy is the fraction
    of captions whose most similar image within the batch is their own,
    averaged over all captions (the preset loss reports only the last one).
    It depends on the batch size, so compare halves at one evaluation batch
    size; full-partition retrieval recall is measured separately.
    """
    images, captions, masks = batch
    if captions.dim() == 2:
        captions, masks = captions.unsqueeze(1), masks.unsqueeze(1)
    count, caption_count, length = captions.shape
    image_embedding, text_embedding = model(images, captions.reshape(-1, length), masks.reshape(-1, length))
    text_embedding = text_embedding.reshape(count, caption_count, -1)
    loss, _ = criterion(image_embedding, text_embedding if caption_count > 1 else text_embedding[:, 0])
    similarity = torch.einsum("id,tcd->cti", image_embedding, text_embedding)  # (caption, text, image)
    labels = torch.arange(count, device=similarity.device)
    correct = (similarity.argmax(dim=-1) == labels).sum()
    return loss, correct, caption_count * count


def _clip_loss_and_accuracy(model: nn.Module, batch: Any, criterion: nn.Module) -> tuple[torch.Tensor, torch.Tensor]:
    loss, correct, units = _clip_loss_and_correct(model, batch, criterion)
    return loss, correct.float() / units


def _loss_and_correct(
    model: nn.Module,
    batch: Any,
    criterion: nn.Module,
    *,
    modular: bool,
    eq_position: int | None,
) -> tuple[torch.Tensor, torch.Tensor | None, int]:
    """Mean loss, the integer number of correct predictions and the units they are counted over.

    The unit is an example (classification, modular equation) or a caption
    (Flickr30k, five per image). Diffusion models have no accuracy: ``None, 0``.
    """
    if modular:
        text = batch["text"]
        target = batch["target"]
        output = model(x=text)
        logits = output[0] if isinstance(output, (tuple, list)) else output
        logits = logits.transpose(-2, -1)
        if eq_position is None:
            raise ValueError("eq_position is required for modular loss")
        logits = logits[..., eq_position + 1 :]
        target = target[..., eq_position + 1 :]
        loss = F.cross_entropy(logits, target, reduction="mean")
        correct = (logits.argmax(dim=-2) == target).all(dim=-1).sum()
        return loss, correct, int(target.shape[0])
    if _is_diffusion_model(model):
        return model(batch[0]), None, 0
    if type(criterion).__name__ == "ContrastiveLoss":  # by name, as in _loss_kind
        return _clip_loss_and_correct(model, batch, criterion)
    inputs, target = batch[0], batch[1]
    output = model(inputs)
    logits = output[0] if isinstance(output, (tuple, list)) else output
    loss = criterion(logits, target)
    return loss, (logits.argmax(dim=1) == target).sum(), int(target.shape[0])


def _loss_and_accuracy(
    model: nn.Module,
    batch: Any,
    criterion: nn.Module,
    *,
    modular: bool,
    eq_position: int | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean loss and accuracy (NaN for diffusion: the preset forward draws a random timestep and noise)."""
    loss, correct, units = _loss_and_correct(model, batch, criterion, modular=modular, eq_position=eq_position)
    if correct is None:
        return loss, torch.full((), float("nan"), device=loss.device)
    # Equal to the float mean of the 0/1 matches: the sum of 0/1 values is exact.
    return loss, correct.float() / units


@torch.no_grad()
def evaluate_partition(
    model: nn.Module,
    loader: Iterable,
    criterion: nn.Module,
    *,
    device: torch.device,
    modular: bool,
    eq_position: int | None,
    tokenizer_monitor: TokenizerOutputMonitor | None = None,
    token_norm_monitor: TokenNormMonitor | None = None,
    precision: str = "bf16",
    progress_enabled: bool | None = None,
    progress_label: str | None = None,
) -> LossMetrics:
    """Evaluate a complete partition with BF16 independent of training AMP.

    Loss/accuracy totals stay on the device until the partition is complete.
    Relative-flatness measurements use a separate, full-precision path.
    """
    distributed.broadcast_model(model, buffers_only=True)
    model.eval()
    totals = torch.zeros(2, dtype=torch.float64, device=device)
    example_count = 0
    diffusion = _is_diffusion_model(model)
    generator = None
    if diffusion:
        if distributed.enabled() and distributed.world_size() > 1:
            # Each rank would see a different shard order, so the per-example
            # (timestep, noise) draws would no longer be fixed.
            raise NotImplementedError("diffusion evaluation needs a single process")
        generator = torch.Generator(device=device)
        generator.manual_seed(DIFFUSION_EVAL_SEED)
    capture_context = tokenizer_monitor.capture() if tokenizer_monitor is not None else contextlib.nullcontext()
    norm_capture_context = token_norm_monitor.capture() if token_norm_monitor is not None else contextlib.nullcontext()
    autocast_context = inference_autocast(device, precision)
    with capture_context, norm_capture_context, autocast_context:
        batches = loader
        if progress_label is not None:
            batches = tqdm(
                loader, total=len(loader), desc=progress_label, unit="batch", dynamic_ncols=True,
                mininterval=0.5,
                disable=not (distributed.is_main() and (sys.stderr.isatty() if progress_enabled is None else progress_enabled)),
            )
        for raw_batch in batches:
            batch = _move_batch(raw_batch, device)
            if diffusion:
                losses = _diffusion_example_losses(model, batch[0], generator)
                loss, accuracy = losses.mean(), torch.zeros((), device=losses.device)
            else:
                loss, accuracy = _loss_and_accuracy(model, batch, criterion, modular=modular, eq_position=eq_position)
            count = int(batch["text"].shape[0] if modular else batch[0].shape[0])
            totals.add_(torch.stack((loss, accuracy)).to(dtype=torch.float64), alpha=count)
            example_count += count
    totals = torch.cat((totals, totals.new_tensor([example_count])))
    distributed.sum_tensor(totals)
    loss_sum, correct_sum, example_count = totals.cpu().tolist()
    example_count = int(example_count)
    if tokenizer_monitor is not None:
        tokenizer_monitor.synchronize()
    if token_norm_monitor is not None:
        token_norm_monitor.synchronize()
    if example_count == 0:
        raise ValueError("cannot evaluate an empty partition")
    metrics = LossMetrics(
        loss=loss_sum / example_count, accuracy=correct_sum / example_count, examples=example_count,
        tokenizer_nonzero_ratio=tokenizer_monitor.nonzero_ratio if tokenizer_monitor is not None else None,
        token_norms=token_norm_monitor.statistics if token_norm_monitor is not None else None,
    )
    if diffusion:
        metrics.accuracy = float("nan")  # undefined for a generative model
    return metrics


def _append_tokenizer_metrics(row: dict[str, float], train: LossMetrics, val: LossMetrics) -> str:
    """Add captured ratios to the epoch row and return its log suffix."""
    if train.tokenizer_nonzero_ratio is None and val.tokenizer_nonzero_ratio is None:
        return ""
    for name, metrics in zip(TOKENIZER_RATIO_FIELDS, (train, val), strict=True):
        ratio = metrics.tokenizer_nonzero_ratio
        row[name] = ratio if ratio is not None else float("nan")
    return "".join(f" {name}={row[name]:.3E}" for name in TOKENIZER_RATIO_FIELDS)


def _record_token_norms(recorder, epoch: int, train: LossMetrics, val: LossMetrics) -> str:
    if recorder is not None:
        recorder.record(epoch, train.token_norms, val.token_norms)
    parts = []
    for role, metrics in (("train", train), ("val", val)):
        if metrics.token_norms is not None:
            patch = metrics.token_norms["patch"]
            parts.append(
                f" {role}_patch_norm_mean={patch['mean']:.4g}"
                f" {role}_patch_norm_max={patch['max']:.4g}"
                f" {role}_patch_high_norm_ratio={patch['high_norm_ratio']:.3E}"
            )
    return "".join(parts)


def _symmetric_objective(loss_a: torch.Tensor, loss_b: torch.Tensor) -> torch.Tensor:
    """Return the bounded, exchange-symmetric objective used for training.

    The mean-loss term prevents the optimizer from making one partition's
    cross-entropy arbitrarily large merely to increase the mismatch.  The
    relative-gap term still prefers unequal losses at a fixed mean loss.
    """
    total_loss = loss_a + loss_b
    relative_gap = torch.abs(loss_a - loss_b) / (total_loss + OBJECTIVE_OFFSET)
    # log((LA + LB + 1) / 2) is a stable log-mean surrogate.  Using the same
    # denominator as relative_gap keeps the analytic dataset-level gradient
    # exact and bounded near zero loss.
    return torch.log((total_loss + OBJECTIVE_OFFSET) / 2.0) - relative_gap


def _objective_value_and_coefficients(
    loss_a: float,
    loss_b: float,
    *,
    objective_mode: str = "mean_relative_gap",
    offset: float = OBJECTIVE_OFFSET,
) -> tuple[float, float, float, float, float]:
    """Evaluate the scalar objective and its derivatives w.r.t. A/B losses.

    ``train_symmetric_objective`` first evaluates each complete partition and
    then accumulates mini-batch gradients.  These analytic coefficients make
    that accumulation exactly match the gradient of the dataset-level
    objective without retaining the evaluation graph.
    """
    if objective_mode in {"difference", "normalized_two_sided"}:
        # A is the train partition and B is the val partition.  Both modes
        # report the raw difference; normalized_two_sided uses it only as a
        # diagnostic because its actual update is constructed layer by layer.
        total = loss_a + loss_b
        relative_gap = abs(loss_a - loss_b) / (total + offset)
        return loss_a - loss_b, relative_gap, 1.0, -1.0, 0.5 * total
    if objective_mode != "mean_relative_gap":
        raise ValueError(f"unknown objective mode {objective_mode!r}")
    if loss_a < 0.0 or loss_b < 0.0:
        raise ValueError("the symmetric objective requires non-negative losses")
    if offset <= 0.0:
        raise ValueError("objective offset must be positive")
    total = loss_a + loss_b
    denominator = total + offset
    absolute_difference = abs(loss_a - loss_b)
    relative_gap = absolute_difference / denominator
    objective = math.log(denominator / 2.0) - relative_gap
    mean_coefficient = 1.0 / denominator
    if loss_a > loss_b:
        gap_coefficient_a = (2.0 * loss_b + offset) / (denominator * denominator)
        gap_coefficient_b = -(2.0 * loss_a + offset) / (denominator * denominator)
    elif loss_a < loss_b:
        gap_coefficient_a = -(2.0 * loss_b + offset) / (denominator * denominator)
        gap_coefficient_b = (2.0 * loss_a + offset) / (denominator * denominator)
    else:
        # Use the symmetric zero subgradient of abs(x) at x=0.
        gap_coefficient_a = 0.0
        gap_coefficient_b = 0.0
    coefficient_a = mean_coefficient - gap_coefficient_a
    coefficient_b = mean_coefficient - gap_coefficient_b
    return objective, relative_gap, coefficient_a, coefficient_b, 0.5 * total


def _write_csv_rows(
    path: str,
    rows: list[dict[str, Any]],
    fieldnames: list[str],
) -> None:
    """Rewrite a small experiment CSV with compact numeric values."""
    if not distributed.is_main():
        return
    formatted_rows = [
        {
            fieldname: format(value, ".3E" if fieldname in TOKENIZER_RATIO_FIELDS else ".5g")
            if isinstance(value, float) else value
            for fieldname, value in row.items()
        }
        for row in rows
    ]
    with open(path, "w", newline="", encoding="utf-8") as outfile:
        writer = csv.DictWriter(outfile, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(formatted_rows)
        outfile.flush()


def _paired_epoch_progress(loader_a, loader_b, *, epoch: int, epochs: int,
                           label: str = "", enabled: bool | None = None):
    """Show paired optimizer-update speed without reading CUDA tensors.

    Auto mode keeps redirected logs plain; --progress can force rendering.
    One progress unit is one pair of A/B batches, i.e. one optimizer update.
    """
    show_progress = distributed.is_main() and (sys.stderr.isatty() if enabled is None else enabled)
    return tqdm(
        zip(loader_a, loader_b, strict=True), total=len(loader_a),
        desc=f"{label} epoch {epoch + 1}/{epochs} train".strip(),
        unit="batch", dynamic_ncols=True, mininterval=0.5, disable=not show_progress,
    )


EPOCH_TIMING_FIELDS = (
    "train_seconds", "eval_train_seconds", "eval_val_seconds",
    "baseline_eval_seconds", "checkpoint_seconds", "epoch_seconds",
)


TRAINING_LOSS_FIELDS = ("running_train_loss", "running_val_loss")


def _epoch_training_losses(totals: torch.Tensor, counts: list[int]) -> dict[str, float]:
    """Read sample-weighted training-mode losses with one transfer per epoch."""
    if distributed.enabled():
        values = torch.cat((totals, totals.new_tensor(counts)))
        distributed.sum_tensor(values)
        totals = values[:2]
        counts = values[2:].tolist()
    return {
        name: total / count if count else float("nan")
        for name, total, count in zip(TRAINING_LOSS_FIELDS, totals.cpu().tolist(), counts, strict=True)
    }


def _epoch_evaluation_start(epochs: int, last_10_percent: bool) -> int:
    """First zero-based evaluation epoch, rounding the final tenth up."""
    if epochs <= 0:
        raise ValueError("epochs must be positive")
    return epochs - (epochs + 9) // 10 if last_10_percent else 0


def _finish_epoch_timing(row, *, epoch_start, train_seconds, eval_train_seconds,
                         eval_val_seconds, baseline_eval_seconds, epoch_callback):
    row.update(train_seconds=train_seconds, eval_train_seconds=eval_train_seconds,
               eval_val_seconds=eval_val_seconds, baseline_eval_seconds=baseline_eval_seconds)
    checkpoint_start = time.perf_counter()
    if epoch_callback is not None:
        epoch_callback(row)
    row["checkpoint_seconds"] = time.perf_counter() - checkpoint_start
    row["epoch_seconds"] = time.perf_counter() - epoch_start
    return "".join(f" {name}={row[name]:.2f}" for name in EPOCH_TIMING_FIELDS)


def train_symmetric_objective(
    model: nn.Module,
    loader_a: DataLoader,
    loader_b: DataLoader,
    criterion: nn.Module,
    *,
    device: torch.device,
    modular: bool,
    eq_position: int | None,
    optimizer,
    scheduler,
    epochs: int,
    report_interval: int,
    csv_path: str,
    objective_mode: str,
    amp_enabled: bool = False,
    amp_dtype: torch.dtype | None = None,
    scaler=None,
    eval_precision: str = "bf16",
    epoch_callback: Callable[[dict[str, float]], None] | None = None,
    tokenizer_monitor: TokenizerOutputMonitor | None = None,
    token_norm_monitor: TokenNormMonitor | None = None,
    token_norm_recorder: TokenNormRecorder | None = None,
    progress_enabled: bool | None = None,
    progress_label: str = "",
    eval_loader_a: Iterable | None = None,
    eval_loader_b: Iterable | None = None,
    final_metrics_callback: Callable[[LossMetrics, LossMetrics], None] | None = None,
    eval_last_10_percent: bool = False,
    gradient_accumulate_every: int = 1,
) -> list[dict[str, float]]:
    if epochs <= 0:
        raise ValueError("epochs must be positive")
    if gradient_accumulate_every <= 0:
        raise ValueError("gradient_accumulate_every must be positive")
    eval_loader_a = loader_a if eval_loader_a is None else eval_loader_a
    eval_loader_b = loader_b if eval_loader_b is None else eval_loader_b
    first_eval_epoch = _epoch_evaluation_start(epochs, eval_last_10_percent)
    rows: list[dict[str, float]] = []
    optimization_fields = [
        "epoch", "evaluated", "loss_a", "loss_b", "train_accuracy", "val_accuracy", "mean_loss",
        "abs_accuracy_gap", "abs_loss_gap", "relative_gap", "objective", "batches", "optimizer_updates",
        "learning_rate",
    ]
    if tokenizer_monitor is not None and tokenizer_monitor.available:
        optimization_fields.extend(TOKENIZER_RATIO_FIELDS)
    optimization_fields.extend(TRAINING_LOSS_FIELDS)
    optimization_fields.extend(EPOCH_TIMING_FIELDS)
    _write_csv_rows(csv_path, rows, optimization_fields)
    for epoch in range(epochs):
        epoch_start = time.perf_counter()
        epoch_label = f"{progress_label} epoch {epoch + 1}/{epochs}".strip()
        model.train()
        _set_loader_epoch(loader_a, epoch)
        _set_loader_epoch(loader_b, epoch)
        # First evaluate the two complete halves to obtain the objective
        # coefficients.  Each paired mini-batch is then differentiated and
        # applied immediately, matching ordinary mini-batch optimization.
        baseline_start = time.perf_counter()
        baseline_a = evaluate_partition(
            model, eval_loader_a, criterion, device=device, modular=modular, eq_position=eq_position,
            precision=eval_precision,
            progress_enabled=progress_enabled, progress_label=f"{epoch_label} baseline eval train",
        )
        baseline_b = evaluate_partition(
            model, eval_loader_b, criterion, device=device, modular=modular, eq_position=eq_position,
            precision=eval_precision,
            progress_enabled=progress_enabled, progress_label=f"{epoch_label} baseline eval val",
        )
        baseline_eval_seconds = time.perf_counter() - baseline_start
        _, _, coefficient_a, coefficient_b, _ = (
            _objective_value_and_coefficients(
                baseline_a.loss, baseline_b.loss, objective_mode=objective_mode
            )
        )
        model.train()
        batches = 0
        updates = 0
        microbatches_per_epoch = len(loader_a)
        training_loss_totals = torch.zeros(2, dtype=torch.float64, device=device)
        training_example_counts = [0, 0]
        training_start = time.perf_counter()
        for raw_a, raw_b in _paired_epoch_progress(
            loader_a, loader_b, epoch=epoch, epochs=epochs,
            label=progress_label, enabled=progress_enabled,
        ):
            distributed.broadcast_model(model, buffers_only=True)
            batch_a = _move_batch(raw_a, device)
            batch_b = _move_batch(raw_b, device)
            autocast_context = (
                torch.autocast(device_type=device.type, dtype=amp_dtype)
                if amp_enabled and device.type == "cuda" and amp_dtype is not None
                else contextlib.nullcontext()
            )
            with autocast_context:
                loss_a, _ = _loss_and_accuracy(
                    model, batch_a, criterion, modular=modular, eq_position=eq_position
                )
                loss_b, _ = _loss_and_accuracy(
                    model, batch_b, criterion, modular=modular, eq_position=eq_position
                )
            count_a = int(batch_a["text"].shape[0] if modular else batch_a[0].shape[0])
            count_b = int(batch_b["text"].shape[0] if modular else batch_b[0].shape[0])
            if count_a != count_b:
                raise RuntimeError("paired A/B batches must contain equal numbers of examples")
            training_loss_totals.add_(torch.stack((loss_a.detach(), loss_b.detach())).to(torch.float64), alpha=count_a)
            training_example_counts[0] += count_a
            training_example_counts[1] += count_b
            surrogate = (
                coefficient_a * (count_a / len(loader_a.dataset)) * loss_a
                + coefficient_b * (count_b / len(loader_b.dataset)) * loss_b
            )
            if scaler is not None:
                surrogate = scaler.scale(surrogate)
            # The surrogate is already weighted by count/partition size, so
            # summing microbatch gradients gives the group's gradient.
            if batches % gradient_accumulate_every == 0:
                optimizer.zero_grad(set_to_none=True)
            surrogate.backward()
            batches += 1
            if batches % gradient_accumulate_every and batches != microbatches_per_epoch:
                continue
            if distributed.enabled():
                parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
                for parameter in parameters:
                    if parameter.grad is None:
                        parameter.grad = torch.zeros_like(parameter)
                # The surrogate already divides by the full partition size.
                distributed.reduce_gradients([parameter.grad for parameter in parameters], average=False)
            if scaler is not None:
                previous_scale = scaler.get_scale()
                scaler.unscale_(optimizer)
                scaler.step(optimizer)
                scaler.update()
            else:
                optimizer.step()
            if scheduler is not None and (scaler is None or scaler.get_scale() >= previous_scale):
                scheduler.step()
            updates += 1
        running_losses = _epoch_training_losses(training_loss_totals, training_example_counts)
        train_seconds = time.perf_counter() - training_start
        evaluated = epoch >= first_eval_epoch
        eval_train_seconds = eval_val_seconds = 0.0
        if evaluated:
            eval_start = time.perf_counter()
            current_a = evaluate_partition(
                model, eval_loader_a, criterion, device=device, modular=modular, eq_position=eq_position,
                tokenizer_monitor=tokenizer_monitor, token_norm_monitor=token_norm_monitor,
                precision=eval_precision,
                progress_enabled=progress_enabled, progress_label=f"{epoch_label} eval train",
            )
            eval_train_seconds = time.perf_counter() - eval_start
            eval_start = time.perf_counter()
            current_b = evaluate_partition(
                model, eval_loader_b, criterion, device=device, modular=modular, eq_position=eq_position,
                tokenizer_monitor=tokenizer_monitor, token_norm_monitor=token_norm_monitor,
                precision=eval_precision,
                progress_enabled=progress_enabled, progress_label=f"{epoch_label} eval val",
            )
            eval_val_seconds = time.perf_counter() - eval_start
        else:
            current_a = current_b = LossMetrics(loss=float("nan"), accuracy=float("nan"), examples=0)
        if epoch == epochs - 1 and final_metrics_callback is not None:
            final_metrics_callback(current_a, current_b)
        mean_a = current_a.loss
        mean_b = current_b.loss
        (
            mean_objective,
            relative_gap_current,
            _,
            _,
            mean_loss_current,
        ) = _objective_value_and_coefficients(
            mean_a, mean_b, objective_mode=objective_mode
        ) if evaluated else (float("nan"),) * 5
        row = {
            "epoch": float(epoch),
            "evaluated": float(evaluated),
            **running_losses,
            "loss_a": mean_a,
            "loss_b": mean_b,
            "train_accuracy": current_a.accuracy,
            "val_accuracy": current_b.accuracy,
            "mean_loss": mean_loss_current,
            "abs_accuracy_gap": abs(current_a.accuracy - current_b.accuracy),
            "abs_loss_gap": abs(mean_a - mean_b),
            "relative_gap": relative_gap_current,
            "objective": mean_objective,
            "batches": float(batches),
            "optimizer_updates": float(updates),
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
        }
        tokenizer_log = "".join(f" {name}={row[name]:.6g}" for name in TRAINING_LOSS_FIELDS)
        if evaluated:
            tokenizer_log += _append_tokenizer_metrics(row, current_a, current_b)
            tokenizer_log += _record_token_norms(token_norm_recorder, epoch, current_a, current_b)
        rows.append(row)
        tokenizer_log += _finish_epoch_timing(
            row, epoch_start=epoch_start, train_seconds=train_seconds,
            eval_train_seconds=eval_train_seconds, eval_val_seconds=eval_val_seconds,
            baseline_eval_seconds=baseline_eval_seconds, epoch_callback=epoch_callback,
        )
        _write_csv_rows(csv_path, rows, optimization_fields)
        if epoch % max(1, report_interval) == 0 or epoch == epochs - 1:
            if not evaluated:
                logger.info("epoch %d/%d: eval skipped lr=%.6g%s", epoch, epochs,
                            optimizer.param_groups[0]["lr"], tokenizer_log)
                continue
            logger.info(
                "epoch %d/%d: eval_train_loss=%.6g eval_val_loss=%.6g train_acc=%.6g val_acc=%.6g mean_loss=%.6g abs_gap=%.6g relative_gap=%.6g objective=%.6g lr=%.6g%s",
                epoch,
                epochs,
                mean_a,
                mean_b,
                current_a.accuracy,
                current_b.accuracy,
                mean_loss_current,
                abs(mean_a - mean_b),
                relative_gap_current,
                mean_objective,
                optimizer.param_groups[0]["lr"],
                tokenizer_log,
            )
    return rows


def _compute_partition_gradients(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    *,
    device: torch.device,
    modular: bool,
    eq_position: int | None,
    parameters: list[nn.Parameter],
) -> list[torch.Tensor]:
    """Compute the full-partition gradient without changing model parameters."""
    gradients = [torch.zeros_like(parameter) for parameter in parameters]
    example_count = len(loader.dataset)
    if example_count == 0:
        raise ValueError("cannot differentiate an empty partition")
    for raw_batch in loader:
        batch = _move_batch(raw_batch, device)
        loss, _ = _loss_and_accuracy(
            model, batch, criterion, modular=modular, eq_position=eq_position
        )
        count = int(batch["text"].shape[0] if modular else batch[0].shape[0])
        batch_gradients = torch.autograd.grad(
            loss, parameters, allow_unused=True, retain_graph=False
        )
        weight = count / example_count
        for accumulator, gradient in zip(gradients, batch_gradients, strict=True):
            if gradient is not None:
                accumulator.add_(gradient.detach(), alpha=weight)
    return gradients


def _compute_batch_gradients(
    model: nn.Module,
    batch: Any,
    criterion: nn.Module,
    *,
    device: torch.device,
    modular: bool,
    eq_position: int | None,
    parameters: list[nn.Parameter],
    amp_enabled: bool = False,
    amp_dtype: torch.dtype | None = None,
    scaler=None,
    loss_total: torch.Tensor | None = None,
) -> list[torch.Tensor]:
    """Compute a mean-loss gradient for one mini-batch.

    Unlike :func:`_compute_partition_gradients`, this helper deliberately does
    not apply a dataset-size weight.  The caller uses the resulting gradient
    for one optimizer update immediately after the paired train/validation
    mini-batches have been evaluated.
    Optional loss totals capture detached, unscaled losses for epoch logging.
    """
    autocast_context = (
        torch.autocast(device_type=device.type, dtype=amp_dtype)
        if amp_enabled and device.type == "cuda" and amp_dtype is not None
        else contextlib.nullcontext()
    )
    with autocast_context:
        loss, _ = _loss_and_accuracy(
            model, batch, criterion, modular=modular, eq_position=eq_position
        )
        if loss_total is not None:
            count = int(batch["text"].shape[0] if modular else batch[0].shape[0])
            loss_total.add_(loss.detach().to(dtype=loss_total.dtype), alpha=count)
        if scaler is not None:
            loss = scaler.scale(loss)
    gradients = torch.autograd.grad(
        loss, parameters, allow_unused=True, retain_graph=False
    )
    return [
        gradient.detach() if gradient is not None else torch.zeros_like(parameter)
        for parameter, gradient in zip(parameters, gradients, strict=True)
    ]


def _apply_gradient_update(optimizer, scheduler, parameters, gradients, scaler=None) -> None:
    """Assign a manually constructed gradient and perform one optimizer step."""
    optimizer.zero_grad(set_to_none=True)
    for parameter, gradient in zip(parameters, gradients, strict=True):
        parameter.grad = gradient
    if scaler is not None:
        previous_scale = scaler.get_scale()
        # ``gradients`` are still loss-scaled.  Unscaling here lets GradScaler
        # detect overflow before the optimizer update while preserving the
        # normalized train/val combination above.
        scaler.unscale_(optimizer)
        scaler.step(optimizer)
        scaler.update()
    else:
        optimizer.step()
    if scheduler is not None and (scaler is None or scaler.get_scale() >= previous_scale):
        scheduler.step()


@torch.no_grad()
def _combine_normalized_train_val_gradients(
    model: nn.Module,
    train_gradients: list[torch.Tensor],
    val_gradients: list[torch.Tensor],
    *,
    parameters: list[nn.Parameter],
    train_weight: float,
    val_weight: float,
    collect_geometry: bool = True,
) -> tuple[list[torch.Tensor], torch.Tensor]:
    """Build the per-parameter train-descent plus val-ascent gradient.

    For every parameter tensor, both gradients are normalized first.  The
    signed directions are then weighted and added (train minus val because the
    optimizer itself performs descent), and the result is rescaled to the
    original train-gradient norm. Zero norms are handled with device-side
    masks, not scalar host reads. Returned gradients are ready to be assigned
    to ``parameter.grad`` before one Adam/SGD step.

    Diagnostics are a device tensor whose columns follow
    ``GRADIENT_GEOMETRY_FIELDS``. On unsampled geometry epochs only the cosine
    column is returned; the optimization CSV still reports it every epoch.
    """
    if train_weight < 0.0 or val_weight < 0.0:
        raise ValueError("gradient weights must be non-negative")
    return combine_normalized_gradient_tensors(
        parameters, train_gradients, val_gradients, (train_weight, val_weight), collect_geometry,
    )


def _gradient_geometry_sample_epochs(epochs: int) -> set[int]:
    """Select at most 100 evenly spaced epochs, including the first and last."""
    if epochs <= 0:
        raise ValueError("epochs must be positive")
    points = min(100, epochs)
    return {index * (epochs - 1) // max(1, points - 1) for index in range(points)}


_GRADIENT_WEIGHT_BINARY_OPERATORS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}
_GRADIENT_WEIGHT_UNARY_OPERATORS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}
_GRADIENT_WEIGHT_FUNCTIONS: dict[str, Callable[..., float]] = {
    "abs": abs,
    "max": max,
    "min": min,
}


def _compile_gradient_weight_expression(expression: str, *, name: str) -> Callable[[float], float]:
    """Compile a safe arithmetic expression of ``f`` into a weight function."""
    source = str(expression).strip()
    if not source:
        raise ValueError(f"{name} must not be empty")
    try:
        tree = ast.parse(source, mode="eval")
    except SyntaxError as error:
        raise ValueError(f"invalid {name} expression {source!r}: {error.msg}") from error

    def evaluate(node: ast.AST, fraction: float) -> float:
        if isinstance(node, ast.Expression):
            return evaluate(node.body, fraction)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return float(node.value)
        if isinstance(node, ast.Name) and node.id == "f":
            return fraction
        if isinstance(node, ast.UnaryOp) and type(node.op) in _GRADIENT_WEIGHT_UNARY_OPERATORS:
            return _GRADIENT_WEIGHT_UNARY_OPERATORS[type(node.op)](evaluate(node.operand, fraction))
        if isinstance(node, ast.BinOp) and type(node.op) in _GRADIENT_WEIGHT_BINARY_OPERATORS:
            return _GRADIENT_WEIGHT_BINARY_OPERATORS[type(node.op)](
                evaluate(node.left, fraction), evaluate(node.right, fraction)
            )
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _GRADIENT_WEIGHT_FUNCTIONS:
            if node.keywords:
                raise ValueError(f"{name} does not support keyword arguments")
            function = _GRADIENT_WEIGHT_FUNCTIONS[node.func.id]
            return float(function(*(evaluate(argument, fraction) for argument in node.args)))
        raise ValueError(
            f"unsupported syntax in {name} expression {source!r}; use arithmetic with f"
        )

    def weight(fraction: float) -> float:
        try:
            value = float(evaluate(tree, float(fraction)))
        except (ArithmeticError, TypeError, ValueError) as error:
            raise ValueError(f"could not evaluate {name} expression {source!r} at f={fraction:g}: {error}") from error
        if not math.isfinite(value):
            raise ValueError(f"{name} expression {source!r} returned non-finite value at f={fraction:g}")
        if value < 0.0:
            raise ValueError(f"{name} expression {source!r} returned negative value {value:g} at f={fraction:g}")
        return value

    # Validate the endpoints before training starts, while still allowing
    # expressions whose value changes between them.
    weight(0.0)
    weight(1.0)
    return weight


class TrainLossController:
    """Feedback control of the train/val gradient weights toward a target train loss.

    The weights are ``w_train = 1 - w_val``. Before every optimizer update the
    batch train loss ``l`` of that update (measured at the current parameters)
    updates an exponential moving average ``s <- smoothing * s + (1 - smoothing) * l``
    (``s`` starts at the first ``l``), and ``w_val`` moves linearly by
    ``-gain * (s - target) / target``, clipped to [``min_val_weight``,
    ``max_val_weight``]: a smoothed train loss above the target shifts weight to
    train descent, below it to val ascent.
    """

    def __init__(self, target: float, *, gain: float, initial_val_weight: float, smoothing: float = 0.9,
                 min_val_weight: float = 0.0, max_val_weight: float = 1.0) -> None:
        if not (math.isfinite(target) and target > 0.0):
            raise ValueError(f"train-loss control needs a positive finite target, got {target!r}")
        if not (math.isfinite(gain) and gain > 0.0):
            raise ValueError("train-loss control gain must be positive")
        if not 0.0 <= smoothing < 1.0:
            raise ValueError("train-loss control smoothing must be in [0, 1)")
        if not 0.0 <= min_val_weight <= initial_val_weight <= max_val_weight <= 1.0:
            raise ValueError("train-loss control needs 0 <= min <= initial val weight <= max <= 1")
        self.target = float(target)
        self.gain = float(gain)
        self.smoothing = float(smoothing)
        self.min_val_weight = float(min_val_weight)
        self.max_val_weight = float(max_val_weight)
        self.val_weight = float(initial_val_weight)
        self.smoothed_loss = float("nan")
        self.last_loss = float("nan")

    def weights(self) -> tuple[float, float]:
        return 1.0 - self.val_weight, self.val_weight

    def observe(self, loss: float) -> None:
        """Adjust the weights after measuring the batch train loss ``loss``."""
        self.last_loss = float(loss)
        if not math.isfinite(loss):
            # Non-finite loss: fall back to train descent only.
            self.val_weight = self.min_val_weight
            return
        if math.isfinite(self.smoothed_loss):
            self.smoothed_loss = self.smoothing * self.smoothed_loss + (1.0 - self.smoothing) * float(loss)
        else:
            self.smoothed_loss = float(loss)
        step = self.gain * (self.smoothed_loss - self.target) / self.target
        self.val_weight = min(self.max_val_weight, max(self.min_val_weight, self.val_weight - step))

    def describe(self) -> dict[str, float]:
        return {"target_train_loss": self.target, "gain": self.gain, "smoothing": self.smoothing,
                "final_train_weight": 1.0 - self.val_weight, "final_val_weight": self.val_weight,
                "final_smoothed_train_loss": self.smoothed_loss}


@torch.no_grad()
def training_mode_loss(model: nn.Module, loader: Iterable, criterion: nn.Module, *, device: torch.device,
                       modular: bool, eq_position: int | None, amp_enabled: bool = False,
                       amp_dtype: torch.dtype | None = None) -> float:
    """Sample-weighted mean batch loss over ``loader`` as the training forwards compute it.

    Train mode (dropout on) and the training autocast, so it is comparable to the
    batch losses a TrainLossController sees. Random-number state and BatchNorm
    running statistics are restored afterwards.
    """
    autocast_context = (
        torch.autocast(device_type=device.type, dtype=amp_dtype)
        if amp_enabled and device.type == "cuda" and amp_dtype is not None
        else contextlib.nullcontext()
    )
    devices = [device] if device.type == "cuda" else []
    total = torch.zeros((), dtype=torch.float64, device=device)
    count = 0
    was_training = model.training
    model.train()
    try:
        with torch.random.fork_rng(devices=devices), BatchNormFreezer(model).frozen():
            for raw in loader:
                batch = _move_batch(raw, device)
                with autocast_context:
                    loss, _ = _loss_and_accuracy(model, batch, criterion, modular=modular, eq_position=eq_position)
                examples = int(batch["text"].shape[0] if modular else batch[0].shape[0])
                total += loss.detach().to(torch.float64) * examples
                count += examples
    finally:
        model.train(was_training)
    if count == 0:
        raise ValueError("training-mode loss needs a non-empty loader")
    return float(total.item()) / count


def train_normalized_two_sided(
    model: nn.Module,
    loader_a: DataLoader,
    loader_b: DataLoader,
    criterion: nn.Module,
    *,
    device: torch.device,
    modular: bool,
    eq_position: int | None,
    optimizer,
    scheduler,
    epochs: int,
    report_interval: int,
    csv_path: str,
    gradient_geometry_csv_path: str,
    train_gradient_weight_function: str = "0.5",
    val_gradient_weight_function: str = "0.5",
    amp_enabled: bool = False,
    amp_dtype: torch.dtype | None = None,
    scaler=None,
    eval_precision: str = "bf16",
    epoch_callback: Callable[[dict[str, float]], None] | None = None,
    tokenizer_monitor: TokenizerOutputMonitor | None = None,
    token_norm_monitor: TokenNormMonitor | None = None,
    token_norm_recorder: TokenNormRecorder | None = None,
    gradient_combiner: NormalizedGradientCombiner | None = None,
    progress_enabled: bool | None = None,
    progress_label: str = "",
    eval_loader_a: Iterable | None = None,
    eval_loader_b: Iterable | None = None,
    final_metrics_callback: Callable[[LossMetrics, LossMetrics], None] | None = None,
    eval_last_10_percent: bool = False,
    gradient_accumulate_every: int = 1,
    freeze_bn_on_ascent: bool = True,
    stop_train_accuracy: float | None = None,
    loss_controller: TrainLossController | None = None,
) -> list[dict[str, float]]:
    """Run the normalized train-descent/val-ascent update from initialization.

    With ``loss_controller`` the weight functions are ignored: every update takes
    its weights from the controller after it has seen that update's batch train
    loss, and the CSV reports the epoch means of the weights used.

    With ``freeze_bn_on_ascent`` the BatchNorm running statistics are restored
    after each val forward, so they follow the train half only; the weights
    and gradients are the same either way.

    With ``gradient_accumulate_every=k`` the raw train and val gradients of
    ``k`` consecutive paired microbatches are averaged (weighted by examples)
    at one parameter state before the per-tensor normalization, so each
    update sees the gradient of the full effective batch. A shorter final
    group in an epoch is applied as its own update.

    With ``stop_train_accuracy`` training ends after the first evaluated epoch
    whose train-half accuracy is at least that value; that epoch's metrics are
    the final ones. The learning-rate schedule still spans ``epochs``.
    """
    if epochs <= 0:
        raise ValueError("epochs must be positive")
    if gradient_accumulate_every <= 0:
        raise ValueError("gradient_accumulate_every must be positive")
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not parameters:
        raise ValueError("model has no trainable parameters")
    parameter_names = [name for name, parameter in model.named_parameters() if parameter.requires_grad]
    train_weight_function = _compile_gradient_weight_expression(
        train_gradient_weight_function, name="train gradient weight"
    )
    val_weight_function = _compile_gradient_weight_expression(
        val_gradient_weight_function, name="val gradient weight"
    )
    eval_loader_a = loader_a if eval_loader_a is None else eval_loader_a
    eval_loader_b = loader_b if eval_loader_b is None else eval_loader_b
    first_eval_epoch = _epoch_evaluation_start(epochs, eval_last_10_percent)
    rows: list[dict[str, float]] = []
    geometry_rows: list[dict[str, float | str]] = []
    bn_freezer = BatchNormFreezer(model, enabled=freeze_bn_on_ascent)
    geometry_sample_epochs = _gradient_geometry_sample_epochs(epochs)
    optimization_fields = [
        "epoch", "evaluated", "loss_a", "loss_b", "train_accuracy", "val_accuracy", "mean_loss",
        "abs_accuracy_gap", "abs_loss_gap", "relative_gap", "objective", "batches", "optimizer_updates",
        "learning_rate", "train_val_gradient_cosine", "train_gradient_weight", "val_gradient_weight",
    ]
    if tokenizer_monitor is not None and tokenizer_monitor.available:
        optimization_fields.extend(TOKENIZER_RATIO_FIELDS)
    geometry_fields = [
        "epoch", "parameter", "train_gradient_norm", "val_gradient_norm",
        "combined_gradient_norm", "parameter_norm", "train_val_gradient_cosine",
        "train_gradient_weight", "val_gradient_weight", "relative_train_gradient",
        "relative_combined_gradient",
    ]
    optimization_fields.extend(EPOCH_TIMING_FIELDS)
    optimization_fields.extend(TRAINING_LOSS_FIELDS)
    _write_csv_rows(csv_path, rows, optimization_fields)
    _write_csv_rows(gradient_geometry_csv_path, geometry_rows, geometry_fields)
    for epoch in range(epochs):
        epoch_start = time.perf_counter()
        epoch_label = f"{progress_label} epoch {epoch + 1}/{epochs}".strip()
        # Keep dropout and other train-time layers enabled during optimization.
        # evaluate_partition switches back to eval mode for epoch metrics.
        model.train()
        _set_loader_epoch(loader_a, epoch)
        _set_loader_epoch(loader_b, epoch)
        progress = epoch / max(1, epochs - 1)
        if loss_controller is None:
            train_gradient_weight = train_weight_function(progress)
            val_gradient_weight = val_weight_function(progress)
        else:
            train_gradient_weight, val_gradient_weight = loss_controller.weights()
        controlled_weight_sums = [0.0, 0.0]
        # Update immediately after every paired mini-batch.  Both gradients
        # are evaluated before the step, so they refer to the same parameter
        # state; the next pair then sees the updated model and optimizer state.
        # This matches ordinary mini-batch training and is intentionally
        # different from accumulating a full-partition gradient and taking a
        # single optimizer step per epoch. With accumulation, a group of
        # microbatches plays the role of one mini-batch.
        batches = 0
        updates = 0
        microbatches_per_epoch = len(loader_a)
        pending_train = pending_val = None
        pending_counts = [0, 0]
        collect_geometry = epoch in geometry_sample_epochs
        statistic_fields = GRADIENT_GEOMETRY_FIELDS if collect_geometry else ("train_val_gradient_cosine",)
        geometry_accumulator = GradientGeometryAccumulator(parameter_names, statistic_fields, device)
        training_loss_totals = torch.zeros(2, dtype=torch.float64, device=device)
        train_loss_total, val_loss_total = training_loss_totals.unbind()
        training_example_counts = [0, 0]
        group_loss_start = None
        group_train_examples = 0
        training_start = time.perf_counter()
        for raw_a, raw_b in _paired_epoch_progress(
            loader_a, loader_b, epoch=epoch, epochs=epochs,
            label=progress_label, enabled=progress_enabled,
        ):
            distributed.broadcast_model(model, buffers_only=True)
            batch_a = _move_batch(raw_a, device)
            if loss_controller is not None and group_loss_start is None:
                group_loss_start = train_loss_total.clone()
                group_train_examples = 0
            train_gradients = _compute_batch_gradients(
                model, batch_a, criterion, device=device, modular=modular,
                eq_position=eq_position, parameters=parameters,
                amp_enabled=amp_enabled, amp_dtype=amp_dtype, scaler=scaler,
                loss_total=train_loss_total,
            )
            count_a = int(batch_a["text"].shape[0] if modular else batch_a[0].shape[0])
            training_example_counts[0] += count_a
            group_train_examples += count_a
            if val_gradient_weight == 0.0 and loss_controller is None:
                # Avoid an unnecessary validation forward/backward pass.  In
                # particular, this keeps train-only runs from consuming extra
                # dropout RNG values and makes them a faithful train baseline.
                val_gradients = None
                count_b = 0
            else:
                batch_b = _move_batch(raw_b, device)
                with bn_freezer.frozen():
                    val_gradients = _compute_batch_gradients(
                        model, batch_b, criterion, device=device, modular=modular,
                        eq_position=eq_position, parameters=parameters,
                        amp_enabled=amp_enabled, amp_dtype=amp_dtype, scaler=scaler,
                        loss_total=val_loss_total,
                    )
                count_b = int(batch_b["text"].shape[0] if modular else batch_b[0].shape[0])
                training_example_counts[1] += count_b
            batches += 1
            if gradient_accumulate_every > 1:
                # Parameters are unchanged within a group, so the example-
                # weighted mean of the microbatch-mean gradients equals the
                # mean-loss gradient of the whole group. GradScaler's scale is
                # also constant until the update below.
                if pending_train is None:
                    pending_train = [gradient.mul_(count_a) for gradient in train_gradients]
                    pending_val = (None if val_gradients is None
                                   else [gradient.mul_(count_b) for gradient in val_gradients])
                    pending_counts = [count_a, count_b]
                else:
                    torch._foreach_add_(pending_train, train_gradients, alpha=count_a)
                    if val_gradients is not None:
                        torch._foreach_add_(pending_val, val_gradients, alpha=count_b)
                    pending_counts[0] += count_a
                    pending_counts[1] += count_b
                group_end = batches % gradient_accumulate_every == 0 or batches == microbatches_per_epoch
                if not group_end:
                    continue
                torch._foreach_div_(pending_train, float(pending_counts[0]))
                if pending_val is not None:
                    torch._foreach_div_(pending_val, float(pending_counts[1]))
                train_gradients, val_gradients = pending_train, pending_val
                pending_train = pending_val = None
            # Training shards have equal per-step sample counts on every rank.
            distributed.reduce_gradients(train_gradients)
            if val_gradients is None:
                val_gradients = [torch.zeros_like(gradient) for gradient in train_gradients]
            else:
                distributed.reduce_gradients(val_gradients)
            if loss_controller is not None:
                # The batch train loss of this update, at the parameters its
                # gradients were taken at (one host sync per update).
                loss_controller.observe(float((train_loss_total - group_loss_start).item()) / group_train_examples)
                group_loss_start = None
                train_gradient_weight, val_gradient_weight = loss_controller.weights()
                controlled_weight_sums[0] += train_gradient_weight
                controlled_weight_sums[1] += val_gradient_weight
            if gradient_combiner is None:
                combined_gradients, batch_stats = _combine_normalized_train_val_gradients(
                    model, train_gradients, val_gradients, parameters=parameters,
                    train_weight=train_gradient_weight, val_weight=val_gradient_weight,
                    collect_geometry=collect_geometry,
                )
            else:
                combined_gradients, batch_stats = gradient_combiner(
                    train_gradients, val_gradients,
                    train_weight=train_gradient_weight, val_weight=val_gradient_weight,
                    collect_geometry=collect_geometry,
                )
            _apply_gradient_update(
                optimizer, scheduler, parameters, combined_gradients, scaler=scaler
            )
            updates += 1

            # Keep the geometry CSV schema unchanged while reporting the mean
            # geometry observed over the optimizer updates in this epoch.
            geometry_accumulator.update(batch_stats)

        if loss_controller is not None and updates:
            train_gradient_weight = controlled_weight_sums[0] / updates
            val_gradient_weight = controlled_weight_sums[1] / updates
        gradient_stats = geometry_accumulator.averages()
        for stats in gradient_stats:
            stats["train_gradient_weight"] = train_gradient_weight
            stats["val_gradient_weight"] = val_gradient_weight
        running_losses = _epoch_training_losses(training_loss_totals, training_example_counts)
        train_seconds = time.perf_counter() - training_start
        baseline_eval_seconds = 0.0
        evaluated = epoch >= first_eval_epoch
        eval_train_seconds = eval_val_seconds = 0.0
        if evaluated:
            eval_start = time.perf_counter()
            current_a = evaluate_partition(
                model, eval_loader_a, criterion, device=device, modular=modular, eq_position=eq_position,
                tokenizer_monitor=tokenizer_monitor, token_norm_monitor=token_norm_monitor,
                precision=eval_precision,
                progress_enabled=progress_enabled, progress_label=f"{epoch_label} eval train",
            )
            eval_train_seconds = time.perf_counter() - eval_start
            eval_start = time.perf_counter()
            current_b = evaluate_partition(
                model, eval_loader_b, criterion, device=device, modular=modular, eq_position=eq_position,
                tokenizer_monitor=tokenizer_monitor, token_norm_monitor=token_norm_monitor,
                precision=eval_precision,
                progress_enabled=progress_enabled, progress_label=f"{epoch_label} eval val",
            )
            eval_val_seconds = time.perf_counter() - eval_start
        else:
            current_a = current_b = LossMetrics(loss=float("nan"), accuracy=float("nan"), examples=0)
        stop_now = (stop_train_accuracy is not None and evaluated
                    and current_a.accuracy >= stop_train_accuracy)
        if (epoch == epochs - 1 or stop_now) and final_metrics_callback is not None:
            final_metrics_callback(current_a, current_b)
        mean_loss = 0.5 * (current_a.loss + current_b.loss)
        absolute_gap = abs(current_a.loss - current_b.loss)
        relative_gap = absolute_gap / (current_a.loss + current_b.loss + OBJECTIVE_OFFSET)
        objective = current_a.loss - current_b.loss
        finite_cosines = [
            float(stats["train_val_gradient_cosine"])
            for stats in gradient_stats
            if math.isfinite(float(stats["train_val_gradient_cosine"]))
        ]
        mean_gradient_cosine = (
            sum(finite_cosines) / len(finite_cosines) if finite_cosines else float("nan")
        )
        row = {
            "epoch": float(epoch),
            "evaluated": float(evaluated),
            **running_losses,
            "loss_a": current_a.loss,
            "loss_b": current_b.loss,
            "train_accuracy": current_a.accuracy,
            "val_accuracy": current_b.accuracy,
            "mean_loss": mean_loss,
            "abs_accuracy_gap": abs(current_a.accuracy - current_b.accuracy),
            "abs_loss_gap": absolute_gap,
            "relative_gap": relative_gap,
            "objective": objective,
            "batches": float(batches),
            "optimizer_updates": float(updates),
            "learning_rate": float(optimizer.param_groups[0]["lr"]),
            "train_val_gradient_cosine": mean_gradient_cosine,
            "train_gradient_weight": train_gradient_weight,
            "val_gradient_weight": val_gradient_weight,
        }
        tokenizer_log = "".join(f" {name}={row[name]:.6g}" for name in TRAINING_LOSS_FIELDS)
        if evaluated:
            tokenizer_log += _append_tokenizer_metrics(row, current_a, current_b)
            tokenizer_log += _record_token_norms(token_norm_recorder, epoch, current_a, current_b)
        rows.append(row)
        tokenizer_log += _finish_epoch_timing(
            row, epoch_start=epoch_start, train_seconds=train_seconds,
            eval_train_seconds=eval_train_seconds, eval_val_seconds=eval_val_seconds,
            baseline_eval_seconds=baseline_eval_seconds, epoch_callback=epoch_callback,
        )
        _write_csv_rows(csv_path, rows, optimization_fields)
        if epoch in geometry_sample_epochs:
            for stats in gradient_stats:
                geometry_rows.append({"epoch": float(epoch), **stats})
            _write_csv_rows(gradient_geometry_csv_path, geometry_rows, geometry_fields)
        if epoch % max(1, report_interval) == 0 or epoch == epochs - 1 or stop_now:
            if not evaluated:
                logger.info("epoch %d/%d: eval skipped lr=%.6g train_w=%.6g val_w=%.6g%s",
                            epoch, epochs, optimizer.param_groups[0]["lr"], train_gradient_weight,
                            val_gradient_weight, tokenizer_log)
                continue
            logger.info(
                "epoch %d/%d: eval_train_loss=%.6g eval_val_loss=%.6g train_acc=%.6g val_acc=%.6g mean_loss=%.6g abs_gap=%.6g relative_gap=%.6g objective=train-val=%.6g lr=%.6g train_w=%.6g val_w=%.6g%s",
                epoch,
                epochs,
                current_a.loss,
                current_b.loss,
                current_a.accuracy,
                current_b.accuracy,
                mean_loss,
                absolute_gap,
                relative_gap,
                objective,
                optimizer.param_groups[0]["lr"],
                train_gradient_weight,
                val_gradient_weight,
                tokenizer_log,
            )
        if stop_now:
            logger.info("stopping after epoch %d/%d: train_acc=%.6g >= stop_train_accuracy=%.6g",
                        epoch, epochs, current_a.accuracy, stop_train_accuracy)
            break
    return rows


def _rademacher_like(parameter: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    bits = torch.randint(
        0, 2, parameter.shape, device=parameter.device, generator=generator, dtype=torch.int8
    )
    return bits.to(parameter.dtype).mul_(2).sub_(1)


def _resolve_flatness_layers(model: nn.Module, requested: str) -> list[str]:
    parameters = dict(model.named_parameters())
    matrix_names = [name for name, parameter in parameters.items() if parameter.ndim == 2 and name.endswith(".weight")]
    names = [part.strip() for part in requested.split(",") if part.strip()]
    if not names or names == ["last_matrix_weight"]:
        if not matrix_names:
            raise ValueError("model has no rank-2 weight matrix for relative flatness")
        return [matrix_names[-1]]
    if names == ["all_matrix_weights"]:
        return [name for name in matrix_names if name != "embedding.weight"]
    missing = [name for name in names if name not in parameters]
    if missing:
        raise ValueError(f"unknown relative-flatness layer(s): {missing}; available matrices={matrix_names}")
    invalid = [name for name in names if parameters[name].ndim != 2]
    if invalid:
        raise ValueError(f"relative flatness requires rank-2 parameters, got {invalid}")
    return names


def measure_relative_flatness(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    *,
    device: torch.device,
    modular: bool,
    eq_position: int | None,
    layer_names: list[str],
    hutchinson_samples: int,
    max_batches: int,
    seed: int,
) -> list[dict[str, Any]]:
    if hutchinson_samples <= 0:
        raise ValueError("relative-flatness samples must be positive")
    parameters = dict(model.named_parameters())
    selected = [parameters[name] for name in layer_names]
    estimates: dict[str, list[float]] = {name: [] for name in layer_names}
    gradient_norms: dict[str, list[float]] = {name: [] for name in layer_names}
    loss_total = 0.0
    accuracy_total = 0.0
    examples = 0
    model.eval()
    for batch_index, raw_batch in enumerate(loader):
        if max_batches > 0 and batch_index >= max_batches:
            break
        batch = _move_batch(raw_batch, device)
        loss, accuracy = _loss_and_accuracy(model, batch, criterion, modular=modular, eq_position=eq_position)
        count = int(batch["text"].shape[0] if modular else batch[0].shape[0])
        # Keep only the graph needed for the Hessian-vector products.  The
        # last product does not need to retain it, which makes the allocator
        # release the activation graph before the next batch is loaded.
        gradients = torch.autograd.grad(loss, selected, create_graph=True, retain_graph=True, allow_unused=True)
        loss_total += float(loss.detach().item()) * count
        accuracy_total += float(accuracy.detach().item()) * count
        examples += count
        for layer_index, (name, parameter, gradient) in enumerate(zip(layer_names, selected, gradients, strict=True)):
            if gradient is None:
                continue
            gradient_norms[name].append(float(gradient.detach().norm().item()))
            generator = torch.Generator(device=parameter.device)
            generator.manual_seed(int(seed) + 1_000_003 * layer_index + batch_index)
            weight = parameter.detach()
            for sample_index in range(hutchinson_samples):
                probe = _rademacher_like(parameter, generator)
                hessian_probe = torch.autograd.grad(
                    (gradient * probe).sum(),
                    parameter,
                    retain_graph=not (layer_index == len(layer_names) - 1 and sample_index == hutchinson_samples - 1),
                    allow_unused=True,
                )[0]
                if hessian_probe is None:
                    del probe
                    continue
                relative_probe = weight @ (weight.transpose(0, 1) @ probe)
                estimates[name].append(float((relative_probe * hessian_probe).sum().detach().item()))
                del hessian_probe, relative_probe, probe
        del gradient
        # ``autograd.grad`` does not populate parameter.grad, but the local
        # tensors still keep the current batch and its graph alive until the
        # next loop iteration unless they are deleted explicitly.
        del gradients, loss, accuracy, batch
        model.zero_grad(set_to_none=True)
    if examples == 0:
        raise ValueError("relative-flatness loader produced no examples")
    results: list[dict[str, Any]] = []
    for name, parameter in zip(layer_names, selected, strict=True):
        values = torch.tensor(estimates[name], dtype=torch.float64)
        mean = float(values.mean().item()) if values.numel() else float("nan")
        std = float(values.std(unbiased=True).item()) if values.numel() > 1 else 0.0
        results.append({
            "layer": name,
            "weight_shape": list(parameter.shape),
            "examples": examples,
            "batches": max_batches if max_batches > 0 else -1,
            "hutchinson_samples": hutchinson_samples,
            "loss": loss_total / examples,
            "accuracy": accuracy_total / examples,
            "weight_norm": float(parameter.detach().norm().item()),
            "gradient_norm": sum(gradient_norms[name]) / max(1, len(gradient_norms[name])),
            "signed_estimate": mean,
            "sample_std": std,
            "standard_error": std / math.sqrt(values.numel()) if values.numel() else float("nan"),
            "positive_part": max(0.0, mean) if math.isfinite(mean) else float("nan"),
        })
    model.zero_grad(set_to_none=True)
    return results


def _measure_direction_relative_flatness(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    criterion: nn.Module,
    *,
    device: torch.device,
    modular: bool,
    eq_position: int | None,
    layers: list[str],
    train_partition_name: str,
    val_partition_name: str,
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    """Measure one model using the same settings for final and top-gap points."""
    flatness_train = measure_relative_flatness(
        model, train_loader, criterion,
        device=device, modular=modular, eq_position=eq_position,
        layer_names=layers, hutchinson_samples=args.relative_flatness_samples,
        max_batches=args.relative_flatness_batches, seed=args.relative_flatness_seed + 11,
    )
    flatness_val = measure_relative_flatness(
        model, val_loader, criterion,
        device=device, modular=modular, eq_position=eq_position,
        layer_names=layers, hutchinson_samples=args.relative_flatness_samples,
        max_batches=args.relative_flatness_batches, seed=args.relative_flatness_seed + 29,
    )
    rows = [
        {"partition": partition_name, "role": role, **value}
        for role, partition_name, values in (
            ("train", train_partition_name, flatness_train),
            ("val", val_partition_name, flatness_val),
        )
        for value in values
    ]
    by_partition = {train_partition_name: flatness_train, val_partition_name: flatness_val}
    by_layer = {}
    for name in layers:
        train_value = next(item for item in flatness_train if item["layer"] == name)
        val_value = next(item for item in flatness_val if item["layer"] == name)
        by_layer[name] = {
            "mean_signed_estimate": (train_value["signed_estimate"] + val_value["signed_estimate"]) / 2,
            "mean_positive_part": (train_value["positive_part"] + val_value["positive_part"]) / 2,
        }
    report = {
        "layers": layers,
        "samples": args.relative_flatness_samples,
        "batch_size": train_loader.batch_size,
        "batches": args.relative_flatness_batches,
        "symmetric_by_layer": by_layer,
        "partitions": {
            "train": flatness_train,
            "val": flatness_val,
            "a": by_partition["a"],
            "b": by_partition["b"],
        },
    }
    measure = {
        "definition": "mean_positive_relative_flatness_across_the_two_equal_halves",
        "by_layer": {name: values["mean_positive_part"] for name, values in by_layer.items()},
        "overall_mean": sum(values["mean_positive_part"] for values in by_layer.values()) / max(1, len(by_layer)),
    }
    return report, measure, rows


def _measure_gap_checkpoint_union(
    *,
    tracker: GapCheckpointTracker,
    model: nn.Module,
    direction_name: str,
    final_epoch: int,
    final_checkpoint_path: Path,
    final_result: tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]],
    measure_model: Callable[[], tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]],
) -> dict[str, Any]:
    """Load each retained epoch once and restore the final model afterwards."""
    selection = tracker.selection()
    measured_points = []
    csv_rows = []
    csv_path = tracker.output_folder / f"selected_relative_flatness_{direction_name}.csv"
    json_path = tracker.output_folder / f"selected_checkpoints_{direction_name}.json"
    summary = {
        **selection,
        "relative_flatness_data": "same_loaders_and_probe_seeds_as_final_model",
        "relative_flatness_settings": {
            key: final_result[0][key] for key in ("layers", "samples", "batch_size", "batches")
        },
        "union": measured_points,
    }
    try:
        for index, point in enumerate(selection["union"]):
            logger.info(
                "measuring selected checkpoint direction=%s epoch=%d (%d/%d): accuracy_gap=%.6g loss_gap=%.6g",
                direction_name, point["epoch"], index + 1, len(selection["union"]),
                point["abs_accuracy_gap"], point["abs_loss_gap"],
            )
            if point["epoch"] == final_epoch:
                # The final model was already measured with identical settings.
                report, measure, rows = final_result
            else:
                state, _, _ = load_model_state_file(
                    str(tracker.output_folder / point["checkpoint"]), map_location="cpu"
                )
                model.load_state_dict(state, strict=True)
                del state
                report, measure, rows = measure_model()
            measured_points.append({**point, "relative_flatness": report, "misalignment_measure": measure})
            for row in rows:
                layer_summary = report["symmetric_by_layer"][row["layer"]]
                csv_rows.append({
                    **point,
                    "selected_by": "+".join(point["selected_by"]),
                    **row,
                    "symmetric_layer_signed_estimate": layer_summary["mean_signed_estimate"],
                    "symmetric_layer_positive_part": layer_summary["mean_positive_part"],
                    "misalignment_measure": measure["overall_mean"],
                })
            # Persist completed measurements even if a later Hessian pass fails.
            _write_csv_rows(str(csv_path), csv_rows, list(csv_rows[0]) if csv_rows else [])
            _write_json(str(json_path), summary)
    finally:
        state, _, _ = load_model_state_file(str(final_checkpoint_path), map_location="cpu")
        model.load_state_dict(state, strict=True)
        model.eval()
    # An all-non-finite run may have no qualifying checkpoints.
    if not measured_points:
        _write_csv_rows(str(csv_path), [], ["epoch", "checkpoint", "role", "layer", "signed_estimate"])
        _write_json(str(json_path), summary)
    return summary


def _build_loader(
    dataset: Dataset,
    batch_size: int,
    *,
    device: torch.device,
    num_workers: int,
    seed: int,
    prefetch_factor: int = 4,
    loader_backend: str = "pytorch",
    augmentation_config: dict[str, Any] | None = None,
    is_train: bool = True,
    distributed_loader: bool = True,
    shuffle: bool = False,
    collate_fn: Callable | None = None,
) -> DataLoader | DaliImageNetLoader:
    if prefetch_factor <= 0:
        raise ValueError("prefetch_factor must be positive")
    if loader_backend == "dali":
        if augmentation_config is None:
            raise ValueError("DALI loading requires augmentation_config")
        return DaliImageNetLoader(
            dataset, batch_size, device=device, num_workers=num_workers, seed=seed,
            prefetch_factor=prefetch_factor, augmentation_config=augmentation_config,
            is_train=is_train, distributed_loader=distributed_loader, shuffle=shuffle,
        )
    if loader_backend != "pytorch":
        raise ValueError(f"unsupported loader backend {loader_backend!r}")
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    sampler = None
    if distributed_loader and distributed.enabled():
        batch_size = distributed.local_batch_size(batch_size)
        sampler = (EpochOrderSampler(len(dataset), seed=seed, shuffle=shuffle,
                                     world_size=distributed.world_size(), rank=distributed.rank())
                   if is_train else distributed.EvaluationSampler(dataset))
    elif shuffle:
        sampler = EpochOrderSampler(len(dataset), seed=seed, shuffle=True)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        # The order comes from the sampler: the per-epoch order of
        # misalignment/epoch_order.py, or the fixed partition order. Both are
        # independent of the train/val role, keeping the A/B exchange exact;
        # augmentation randomness is seeded by source index and epoch.
        shuffle=False,
        sampler=sampler,
        generator=generator,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=device.type == "cuda",
        persistent_workers=num_workers > 0,
        # This is batches prefetched per worker, not a fraction of the data.
        # Single-process loading does not support multiprocessing prefetch.
        prefetch_factor=prefetch_factor if num_workers > 0 else None,
        **({"multiprocessing_context": "spawn"} if num_workers > 0 and distributed.enabled() else {}),
    )


class _DeviceCachedLoader:
    """Batches materialized once on the training device.

    Modular partitions are small integer tensors, so caching the fixed-order
    batches avoids per-epoch worker start-up and per-example collation. With
    ``shuffle`` the cached examples are regrouped in ``epoch_order`` instead.
    """

    def __init__(self, loader: DataLoader, device: torch.device, *, shuffle: bool = False, seed: int = 0) -> None:
        self.dataset = loader.dataset
        self.batch_size = loader.batch_size
        self.batches = [_move_batch(batch, device) for batch in loader]
        self.shuffle = shuffle
        self.seed = int(seed)
        self.epoch = 0
        self._examples = ({key: torch.cat([batch[key] for batch in self.batches]) for key in self.batches[0]}
                          if shuffle and self.batches else None)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def __iter__(self):
        if self._examples is None:
            return iter(self.batches)
        size = next(iter(self._examples.values())).shape[0]
        order = torch.tensor(epoch_order(size, seed=self.seed, epoch=self.epoch, shuffle=True),
                             device=next(iter(self._examples.values())).device)
        return iter([{key: value[order[start:start + self.batch_size]] for key, value in self._examples.items()}
                     for start in range(0, size, self.batch_size)])

    def __len__(self) -> int:
        return len(self.batches)


def _source_fingerprint_or_none(bundle) -> dict[str, Any] | None:
    try:
        return bundle_source_fingerprint(bundle)
    except Exception as error:  # a diagnostic; never fail a finished run over it
        logger.warning("source fingerprint unavailable: %s: %s", type(error).__name__, error)
        return None


def _write_json(path: str, payload: dict[str, Any]) -> None:
    if not distributed.is_main():
        return
    with open(path, "w", encoding="utf-8") as outfile:
        json.dump(payload, outfile, indent=2, sort_keys=True, default=str)


def _git_provenance() -> dict[str, Any]:
    """Return the Git revision used for this run when the source is in Git.

    Result folders are often copied away from the checkout, so recording the
    revision in the result metadata is more useful than relying on the path to
    the source script.  Missing Git metadata must not prevent an experiment
    from running (for example, when the script is packaged or copied alone).
    """
    repository = Path(__file__).resolve().parents[1]
    provenance: dict[str, Any] = {
        "repository": str(repository),
        "commit": None,
        "describe": None,
        "branch": None,
        "dirty": None,
    }
    try:
        def run_git(*arguments: str) -> str:
            result = subprocess.run(
                ["git", *arguments],
                cwd=repository,
                check=True,
                capture_output=True,
                text=True,
            )
            return result.stdout.strip()

        provenance["commit"] = run_git("rev-parse", "HEAD")
        provenance["describe"] = run_git("describe", "--always", "--dirty", "--long")
        provenance["branch"] = run_git("branch", "--show-current") or None
        # Ignore unrelated untracked data directories; ``dirty`` describes
        # tracked source changes relative to the recorded commit.
        provenance["dirty"] = bool(run_git("status", "--porcelain", "--untracked-files=no"))
    except (OSError, subprocess.SubprocessError) as error:
        provenance["error"] = f"{type(error).__name__}: {error}"
    return provenance


def build_parser(description: str = "Measure symmetric train/validation misalignment.") -> argparse.ArgumentParser:
    """All options of this script; misalignment_constrained.py extends them."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--dataset",
        "--dataset_type",
        dest="dataset",
        type=_normalize_dataset_name,
        choices=["mnist", "cifar10", "cifar100", "noise_cifar10", "imagenet1k", "imagenet21k_p", "flickr30k",
                 "flowers102", "modular"],
        required=True,
    )
    parser.add_argument("--dataset_path", default=None, help="modular dataset folder containing train.txt/val.txt")
    parser.add_argument("-m", "--model_type", default=None, help="MLSetup model name; defaults depend on the dataset")
    parser.add_argument("--model_preset", type=int, default=None,
                        help="MLSetup/criterion preset (default: ViT ImageNet v3, ConvNeXt 21k-p 4, "
                             "other ImageNet v1, otherwise 0); "
                             "image augmentation remains controlled by --augmentation")
    parser.add_argument("--augmentation", "--data_augmentation", default="none", help="none/0 or an integer augmentation level")
    parser.add_argument("--label_smoothing", type=float, default=None,
                        help="override the preset criterion with CrossEntropyLoss(label_smoothing=x) for training, "
                             "evaluation and flatness (default: keep the --model_preset criterion; image datasets only)")
    parser.add_argument("--stochastic_depth_prob", type=float, default=None,
                        help="ConvNeXt only: final-block stochastic depth rate, scaled linearly over blocks as in "
                             "torchvision (default: keep the MLSetup value, 0.1 for ImageNet-1k, 0.0 for 21k-p)")
    parser.add_argument(
        "--objective",
        choices=["normalized_two_sided", "difference", "mean_relative_gap"],
        default="normalized_two_sided",
        help="normalized train-descent/val-ascent update, raw train-val difference, or the previous symmetric objective",
    )
    parser.add_argument("--freeze_bn_on_ascent", action=argparse.BooleanOptionalAction, default=True,
                        help="normalized_two_sided only: restore BatchNorm running statistics after each val "
                             "(ascended) forward, so they follow the train half (default); "
                             "--no-freeze_bn_on_ascent averages both halves in, as before this option")
    parser.add_argument("--modulus", type=int, default=None)
    parser.add_argument(
        "--split_seed", type=int, default=None,
        help="seed for shuffling the combined dataset; defaults to the resolved --random_seed",
    )
    parser.add_argument(
        "--shuffle", action=argparse.BooleanOptionalAction, default=True,
        help="reshuffle each half's training order every epoch (default); --no-shuffle keeps the fixed "
             "partition order. Evaluation and flatness always use the fixed order",
    )
    parser.add_argument(
        "--odd_size_policy",
        choices=["drop", "error"],
        default="drop",
        help="when the combined source count is odd, drop one shuffled example (default) or fail",
    )
    parser.add_argument(
        "--random_seed",
        type=int,
        default=None,
        help="seed for initialization, dropout and augmentation; omitted draws a fresh seed per run (recorded in summary.json)",
    )
    parser.add_argument("--batch_size", type=int, default=None,
                        help="global paired mini-batch size per partition across all GPUs")
    parser.add_argument("--gradient_accumulate_every", type=int, default=1,
                        help="paired microbatches averaged per optimizer update (default: 1); the effective "
                             "batch per partition is --batch_size times this value, and LR schedules count updates")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--optimizer_preset", type=int, default=0)
    parser.add_argument("--optimizer", choices=["auto", "sgd", "adam", "adamw"], default="auto")
    parser.add_argument(
        "--scheduler",
        "--lr_schedule",
        "--learning_rate_schedule",
        dest="scheduler",
        choices=["fixed", "cosine", "auto", "none", "onecycle"],
        default="fixed",
        help="learning-rate schedule: fixed (default), cosine annealing, or legacy auto/none/onecycle modes",
    )
    parser.add_argument(
        "--warmup_epochs",
        type=int,
        default=None,
        help="linear warmup epochs for fixed/cosine schedules (default: dataset preset, 10 for modular)",
    )
    parser.add_argument("--learning_rate", type=float, default=None)
    parser.add_argument("--weight_decay", type=float, default=None)
    parser.add_argument("--num_workers", type=int, default=8,
                        help="loader workers / DALI decoder threads per pipeline (default: 8)")
    parser.add_argument("--eval_batch_size", type=int, default=None,
                        help="batch size for full-partition epoch evaluation; defaults to training batch size")
    parser.add_argument("--eval_precision", choices=["bf16", "fp32"], default="bf16",
                        help="forward-only evaluation precision, independent of --amp; "
                             "bf16 uses native CUDA support and falls back to fp32 elsewhere")
    parser.add_argument("--eval_num_workers", type=int, default=None,
                        help="decoder/loader workers for epoch evaluation; defaults to --num_workers")
    parser.add_argument("--clip_pretrained", action="store_true",
                        help="flickr30k/NanoCLIP only: start from the pretrained DINOv2-S/14 and MiniLM-L6 "
                             "encoders instead of a random initialization (default: random)")
    parser.add_argument("--stop_train_accuracy", "--stop-train-accuracy", type=float, default=None,
                        help="normalized_two_sided only: stop a direction after the first epoch whose "
                             "train-half accuracy reaches this value (e.g. 0.999); the LR schedule still "
                             "spans --epochs. Requires every-epoch evaluation")
    parser.add_argument("--initial_model_dir", default=None,
                        help="start each direction from final_<direction>.model.pt of this finished version-2 "
                             "run instead of a fresh initialization; its split_permutation.pt must equal this "
                             "run's split")
    parser.add_argument("--initial_model", default=None,
                        help="start every direction from this model file (save_model_state format) instead of a "
                             "fresh initialization; unlike --initial_model_dir the split is not checked, so use "
                             "it with the split the model was trained on (e.g. --modular_split files)")
    parser.add_argument("--modular_split", choices=["random", "files"], default="random",
                        help="modular only: random (default) pools the files and splits them with --split_seed; "
                             "files keeps the dataset's own split, A = train.txt and B = val.txt (sizes may "
                             "differ; split_permutation.pt is then the identity over train.txt + val.txt)")
    parser.add_argument("--no_dropout", action="store_true",
                        help="set p=0 in every torch.nn dropout layer for training (e.g. a second phase from a "
                             "model trained with dropout, so training-mode and evaluation losses agree)")
    parser.add_argument("--train_loss_control", action="store_true",
                        help="normalized_two_sided with --initial_model_dir only: replace the weight functions by "
                             "feedback control that holds the smoothed batch train loss at the starting model's "
                             "train-half loss while ascending the val loss")
    parser.add_argument("--loss_control_gain", type=float, default=0.5,
                        help="--train_loss_control: change of the val weight per update per unit relative error "
                             "of the smoothed train loss")
    parser.add_argument("--loss_control_smoothing", type=float, default=0.9,
                        help="--train_loss_control: factor of the exponential moving average of the batch train "
                             "loss (0 = no smoothing)")
    parser.add_argument("--loss_control_initial_val_weight", type=float, default=0.5,
                        help="--train_loss_control: val weight of the first update (train weight is 1 minus it)")
    parser.add_argument("--eval_last_10_percent", "--eval-last-10-percent", action="store_true",
                        help="only run epoch-end train/val evaluation in the final ceil(epochs/10) epochs; "
                             "symmetric-objective baseline evaluations required for updates are retained")
    parser.add_argument(
        "--loader_backend", "--loader-backend", choices=["auto", "pytorch", "dali"], default="auto",
        help="auto (default): DALI for ImageNet, PyTorch otherwise; DALI requires CUDA and NVIDIA DALI",
    )
    parser.add_argument(
        "--prefetch_factor",
        type=int,
        default=4,
        help="PyTorch batches prefetched per worker, or DALI pipeline prefetch depth (default: 4)",
    )
    parser.add_argument("--report_interval", type=int, default=1)
    parser.add_argument(
        "--progress", action=argparse.BooleanOptionalAction, default=None,
        help="show per-epoch tqdm progress, batch/s and ETA (default: automatic for interactive terminals)",
    )
    parser.add_argument(
        "--token_norms", action=argparse.BooleanOptionalAction, default=True,
        help="record pre-LayerNorm token norms during ViT epoch evaluation (default: enabled for ViT)",
    )
    parser.add_argument(
        "--token_norm_threshold", type=float, default=150.0,
        help="fixed L2 threshold for reporting high-norm token ratios; use the same value for both models",
    )
    parser.add_argument(
        "--train_gradient_weight_function",
        "--train_gradient_weight",
        "--train-gradient-weight-function",
        dest="train_gradient_weight_function",
        default="0.5",
        help="arithmetic expression for train gradient weight as a function of f; f is the normalized epoch fraction",
    )
    parser.add_argument(
        "--val_gradient_weight_function",
        "--val_gradient_weight",
        "--val-gradient-weight-function",
        dest="val_gradient_weight_function",
        default="0.5",
        help="arithmetic expression for val gradient weight as a function of f; f is the normalized epoch fraction",
    )
    parser.add_argument("--relative_flatness_layers", default="last_matrix_weight")
    parser.add_argument("--relative_flatness_samples", type=int, default=8)
    parser.add_argument(
        "--relative_flatness_batches",
        type=int,
        default=-1,
        help="number of batches for relative flatness; -1 uses all batches",
    )
    parser.add_argument(
        "--relative_flatness_batch_size",
        type=int,
        default=1024,
        help="microbatch size used only for second-order relative-flatness measurement",
    )
    parser.add_argument("--relative_flatness_seed", type=int, default=2718)
    parser.add_argument("--relative_flatness", action=argparse.BooleanOptionalAction, default=None,
                        help="measure flatness after training (default: on for single device, off for torchrun)")
    parser.add_argument("--skip_relative_flatness", dest="relative_flatness", action="store_false",
                        default=argparse.SUPPRESS, help="save models and defer flatness measurement")
    parser.add_argument(
        "--flatness_from_checkpoint",
        default=None,
        help="skip training and measure flatness for an existing saved model checkpoint",
    )
    parser.add_argument("--output_folder_name", "-o", default=None)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument(
        "--torch_compile",
        "--compile",
        dest="torch_compile",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="compile the training model with torch.compile (default: enabled; use --no-compile to disable)",
    )
    parser.add_argument(
        "--compile_gradient_combination", "--compile-gradient-combination",
        dest="compile_gradient_combination",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="fuse CUDA normalized gradient combination with torch.compile (default: follows --torch_compile); use --no-compile-gradient-combination for eager combination",
    )
    parser.add_argument(
        "--amp",
        dest="amp",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="CUDA training automatic mixed precision (default: enabled; use --no-amp to disable; ignored on CPU); "
             "evaluation uses --eval_precision and relative flatness stays full precision",
    )
    parser.add_argument(
        "--directions",
        choices=["both", "a_as_train_b_as_val", "b_as_train_a_as_val"],
        default="both",
        help="train/val orientations to run (default: both)",
    )
    parser.add_argument("--num_threads", type=int, default=None)
    parser.add_argument("--m_nlayer", type=int, default=None)
    parser.add_argument("--m_n_heads", type=int, default=None)
    parser.add_argument("--m_d_model", type=int, default=None)
    parser.add_argument("--m_context_len", type=int, default=None)
    parser.add_argument("--m_pos_encoding", choices=["default", "trainable"], default=None)
    return parser


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    return build_parser().parse_args(argv)


def _load_initial_models(run_dir: Path, directions: list[str], bundle: DatasetBundle, model: nn.Module,
                         model_type_name: str) -> dict[str, dict[str, torch.Tensor]]:
    """Final models of a finished version-2 run, checked against this run's split and model."""
    permutation_path = run_dir / "split_permutation.pt"
    if not permutation_path.is_file():
        raise ValueError(f"--initial_model_dir {run_dir} has no split_permutation.pt")
    previous = torch.load(permutation_path, map_location="cpu", weights_only=True)
    if not torch.equal(torch.as_tensor(previous), torch.as_tensor(bundle.permutation).cpu()):
        raise ValueError(f"--initial_model_dir {run_dir} used a different split; give the same data and split_seed")
    states = {}
    for direction in directions:
        path = run_dir / f"final_{direction}.model.pt"
        if not path.is_file():
            raise ValueError(f"--initial_model_dir {run_dir} has no {path.name}")
        states[direction] = _load_model_file(path, model, model_type_name)
        logger.info("direction %s starts from %s", direction, path)
    return states


def _load_model_file(path: Path, model: nn.Module, model_type_name: str) -> dict[str, torch.Tensor]:
    """A saved model state, checked against this run's model type and architecture."""
    if not path.is_file():
        raise ValueError(f"initial model {path} does not exist")
    state, saved_model, _ = load_model_state_file(str(path), map_location="cpu")
    if saved_model is not None and saved_model != model_type_name:
        raise ValueError(f"{path} is a {saved_model} model, this run builds {model_type_name}")
    reference = model.state_dict()
    if set(state) != set(reference) or any(state[k].shape != reference[k].shape for k in reference):
        raise ValueError(f"{path} does not match this run's model architecture")
    return {name: value.detach().cpu().clone() for name, value in state.items()}


def _run_direction(
    *,
    direction_name: str,
    train_partition_name: str,
    val_partition_name: str,
    train_loader: DataLoader,
    val_loader: DataLoader,
    flatness_train_loader: DataLoader,
    flatness_val_loader: DataLoader,
    bundle: DatasetBundle,
    model: nn.Module,
    initial_state: dict[str, torch.Tensor],
    criterion: nn.Module,
    device: torch.device,
    batch_size: int,
    epochs: int,
    args: argparse.Namespace,
    output_folder: Path,
    model_type_name: str,
    dataset_type_name: str,
    eval_train_loader: Iterable | None = None,
    eval_val_loader: Iterable | None = None,
) -> dict[str, Any]:
    """Run one train/val orientation from the same initial state."""
    evaluation_shared = eval_train_loader is None or eval_train_loader is train_loader
    set_seed(args.random_seed + distributed.rank())
    model.load_state_dict(initial_state, strict=True)
    optimizer, scheduler, _ = build_optimizer_and_scheduler(
        bundle.ml_setup,
        model,
        bundle.partition_a,
        batch_size=batch_size,
        preset=args.optimizer_preset,
        epochs=epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        optimizer=args.optimizer,
        scheduler=args.scheduler,
        gradient_accumulate_every=getattr(args, "gradient_accumulate_every", 1),
        warmup_epochs=args.warmup_epochs,
    )
    runtime_model = model
    compile_enabled = False
    if args.torch_compile:
        if hasattr(torch, "compile"):
            try:
                runtime_model = torch.compile(model)
                compile_enabled = True
                logger.info("torch.compile enabled for direction=%s", direction_name)
            except Exception as exc:
                logger.warning("torch.compile unavailable; using eager model: %s", exc)
        else:
            logger.warning("torch.compile is not available in this PyTorch build")

    amp_enabled = bool(args.amp and device.type == "cuda")
    amp_dtype = None
    scaler = None
    if amp_enabled:
        amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        if amp_dtype == torch.float16:
            try:
                scaler = torch.amp.GradScaler("cuda", enabled=True)
            except (AttributeError, TypeError):
                scaler = torch.cuda.amp.GradScaler(enabled=True)
        logger.info(
            "CUDA AMP enabled for training, direction=%s: dtype=%s grad_scaler=%s; relative flatness remains full precision",
            direction_name,
            amp_dtype,
            scaler is not None,
        )
    else:
        logger.info("CUDA AMP disabled for direction=%s", direction_name)
    eval_precision = getattr(args, "eval_precision", "bf16")
    eval_dtype = inference_dtype(device, eval_precision)
    logger.info("evaluation precision, direction=%s: requested=%s effective=%s",
                direction_name, eval_precision, eval_dtype or torch.float32)
    logger.info(
        "starting direction=%s: train=partition_%s val=partition_%s",
        direction_name,
        train_partition_name,
        val_partition_name,
    )
    if getattr(args, "eval_last_10_percent", False):
        first_eval_epoch = _epoch_evaluation_start(epochs, True)
        logger.info("epoch-end evaluation restricted to epochs %d-%d (1-based); gap checkpoints use these epochs",
                    first_eval_epoch + 1, epochs)
    optimization_path = output_folder / f"optimization_{direction_name}.csv"
    geometry_path = output_folder / f"gradient_geometry_{direction_name}.csv"
    variance_path = output_folder / f"weight_variance_{direction_name}.csv"
    flatness_path = output_folder / f"relative_flatness_{direction_name}.csv"
    initial_model_path = output_folder / f"initial_{direction_name}.model.pt"
    final_model_path = output_folder / f"final_{direction_name}.model.pt"
    if distributed.is_main():
        save_model_state(
            str(initial_model_path),
            {name: value.detach().cpu().clone() for name, value in initial_state.items()},
            model_type_name,
            dataset_type_name,
        )
    gap_tracker = GapCheckpointTracker(
        model, output_folder, direction_name, model_type_name, dataset_type_name,
    )
    variance_recorder = EpochWeightVarianceRecorder(model, variance_path)

    def record_epoch(row: dict[str, float]) -> None:
        variance_recorder.record(int(row["epoch"]))
        if row["evaluated"]:
            gap_tracker.observe(row)

    # torch.compile is lazy: install the fixed hook before its first forward.
    # Captures are active only in epoch-end/final evaluation, never during the
    # training forwards/backwards or second-order flatness measurements.
    tokenizer_monitor = TokenizerOutputMonitor(model)
    token_norm_monitor = TokenNormMonitor(
        model, threshold=getattr(args, "token_norm_threshold", 150.0),
        enabled=getattr(args, "token_norms", True),
    )
    token_norm_path = output_folder / f"token_norms_{direction_name}.csv"
    token_norm_recorder = TokenNormRecorder(token_norm_path, token_norm_monitor)
    gradient_combiner = None
    final_metrics = None

    def retain_final_metrics(train, val):
        nonlocal final_metrics
        final_metrics = (train, val)

    loss_controller = None
    loss_control_start = None
    if getattr(args, "train_loss_control", False):
        # Target: the starting model's train-half loss, measured as the epoch evaluations are.
        loss_control_start = evaluate_partition(
            runtime_model, eval_train_loader if eval_train_loader is not None else train_loader, criterion,
            device=device, modular=bundle.modular, eq_position=bundle.eq_position, precision=eval_precision,
            progress_enabled=getattr(args, "progress", None), progress_label=f"{direction_name} control target",
        )
        # The controller sees training-mode batch losses (dropout, training autocast), so the target is the
        # starting model's loss measured that way; the evaluation-mode loss above is reported alongside.
        loss_control_target = training_mode_loss(
            runtime_model, train_loader, criterion, device=device, modular=bundle.modular,
            eq_position=bundle.eq_position, amp_enabled=amp_enabled, amp_dtype=amp_dtype,
        )
        loss_controller = TrainLossController(
            loss_control_target, gain=args.loss_control_gain,
            initial_val_weight=args.loss_control_initial_val_weight, smoothing=args.loss_control_smoothing,
        )
        logger.info("train-loss control, direction=%s: target training-mode train loss %.6g (evaluation loss %.6g, "
                    "train acc %.6g), gain %.6g, smoothing %.6g, initial weights train/val %.6g/%.6g", direction_name,
                    loss_control_target, loss_control_start.loss, loss_control_start.accuracy, args.loss_control_gain, args.loss_control_smoothing,
                    *loss_controller.weights())

    try:
        if args.objective == "normalized_two_sided":
            combine_compile = getattr(args, "compile_gradient_combination", None)
            gradient_combiner = NormalizedGradientCombiner(
                [parameter for parameter in runtime_model.parameters() if parameter.requires_grad],
                enabled=args.torch_compile if combine_compile is None else combine_compile,
            )
            rows = train_normalized_two_sided(
                runtime_model,
                train_loader,
                val_loader,
                criterion,
                device=device,
                modular=bundle.modular,
                eq_position=bundle.eq_position,
                optimizer=optimizer,
                scheduler=scheduler,
                epochs=epochs,
                report_interval=args.report_interval,
                csv_path=str(optimization_path),
                gradient_geometry_csv_path=str(geometry_path),
                eval_precision=eval_precision,
                train_gradient_weight_function=args.train_gradient_weight_function,
                val_gradient_weight_function=args.val_gradient_weight_function,
                amp_enabled=amp_enabled,
                amp_dtype=amp_dtype,
                scaler=scaler,
                epoch_callback=record_epoch,
                tokenizer_monitor=tokenizer_monitor, token_norm_monitor=token_norm_monitor,
                token_norm_recorder=token_norm_recorder,
                gradient_combiner=gradient_combiner,
                progress_enabled=getattr(args, "progress", None), progress_label=direction_name,
                eval_loader_a=eval_train_loader, eval_loader_b=eval_val_loader,
                final_metrics_callback=retain_final_metrics,
                eval_last_10_percent=getattr(args, "eval_last_10_percent", False),
                gradient_accumulate_every=getattr(args, "gradient_accumulate_every", 1),
                freeze_bn_on_ascent=getattr(args, "freeze_bn_on_ascent", True),
                stop_train_accuracy=getattr(args, "stop_train_accuracy", None),
                loss_controller=loss_controller,
            )
        else:
            rows = train_symmetric_objective(
                runtime_model,
                train_loader,
                val_loader,
                criterion,
                device=device,
                modular=bundle.modular,
                eq_position=bundle.eq_position,
                optimizer=optimizer,
                scheduler=scheduler,
                epochs=epochs,
                report_interval=args.report_interval,
                csv_path=str(optimization_path),
                objective_mode=args.objective,
                eval_precision=eval_precision,
                amp_enabled=amp_enabled,
                amp_dtype=amp_dtype,
                scaler=scaler,
                epoch_callback=record_epoch,
                tokenizer_monitor=tokenizer_monitor, token_norm_monitor=token_norm_monitor,
                token_norm_recorder=token_norm_recorder,
                progress_enabled=getattr(args, "progress", None), progress_label=direction_name,
                eval_loader_a=eval_train_loader, eval_loader_b=eval_val_loader,
                final_metrics_callback=retain_final_metrics,
                eval_last_10_percent=getattr(args, "eval_last_10_percent", False),
                gradient_accumulate_every=getattr(args, "gradient_accumulate_every", 1),
            )
        if distributed.is_main():
            save_model_state(str(final_model_path), model.state_dict(), model_type_name, dataset_type_name)

        if final_metrics is None:
            raise RuntimeError("training did not provide final epoch evaluation metrics")
        final_train, final_val = final_metrics

    finally:
        tokenizer_monitor.close()
        token_norm_monitor.close()
        # Do not keep the training decoder/preprocessing pools resident while
        # building the separate second-order flatness microbatch pipelines.
        close_dali_loaders(train_loader, val_loader, eval_train_loader, eval_val_loader)
    do_flatness = getattr(args, "relative_flatness", True)
    if do_flatness:
        layers = _resolve_flatness_layers(model, args.relative_flatness_layers)

        def measure_current_model():
            try:
                return _measure_direction_relative_flatness(
                    model, flatness_train_loader, flatness_val_loader, criterion,
                    device=device, modular=bundle.modular, eq_position=bundle.eq_position,
                    layers=layers, train_partition_name=train_partition_name,
                    val_partition_name=val_partition_name, args=args,
                )
            finally:
                close_dali_loaders(flatness_train_loader, flatness_val_loader)

        final_flatness_result = measure_current_model()
        relative_flatness, misalignment_measure, flatness_rows = final_flatness_result
        _write_csv_rows(str(flatness_path), flatness_rows,
                        list(flatness_rows[0].keys()) if flatness_rows else [])
        gap_checkpoints = _measure_gap_checkpoint_union(
            tracker=gap_tracker, model=model, direction_name=direction_name,
            final_epoch=len(rows) - 1, final_checkpoint_path=final_model_path,
            final_result=final_flatness_result, measure_model=measure_current_model,
        )
    else:
        relative_flatness = misalignment_measure = None
        gap_checkpoints = {**gap_tracker.selection(), "relative_flatness_status": "deferred"}
        _write_json(str(output_folder / f"selected_checkpoints_{direction_name}.json"), gap_checkpoints)
    final_objective, final_relative_gap, _, _, final_mean_loss = _objective_value_and_coefficients(
        final_train.loss, final_val.loss, objective_mode=args.objective
    )
    final_by_partition = {
        "a": asdict(final_train if train_partition_name == "a" else final_val),
        "b": asdict(final_train if train_partition_name == "b" else final_val),
    }
    return {
        "direction": direction_name,
        "train_partition": train_partition_name,
        "val_partition": val_partition_name,
        "dataset": bundle.dataset_name,
        "dataset_type": dataset_type_name,
        "source_examples": bundle.source_examples,
        "half_examples": len(bundle.partition_a),
        "split_seed": args.split_seed,
        "random_seed": args.random_seed,
        "augmentation": _parse_augmentation(args.augmentation),
        "augmentation_config": describe_augmentation(args.dataset, args.augmentation),
        "relative_flatness_augmentation_config": describe_augmentation(args.dataset, 0),
        "data_order": {
            # Callers that build their own loaders may pass args without it.
            "training_shuffle": getattr(args, "shuffle", False),
            "training_order": ORDER_RNG if getattr(args, "shuffle", False) else FIXED_ORDER,
            "evaluation_loader": "shared with training" if evaluation_shared else "separate",
            "evaluation_order": (FIXED_ORDER if not (evaluation_shared and getattr(args, "shuffle", False))
                                 else "training order, reshuffled every epoch"),
            "flatness_order": FIXED_ORDER,
        },
        "excluded_source_indices": bundle.excluded_indices.tolist(),
        "model_type": model_type_name,
        "model_preset": bundle.model_preset,
        "stochastic_depth_prob": _stochastic_depth_prob(getattr(bundle.ml_setup, "model", None)),
        "criterion": {"type": type(criterion).__name__,
                      "label_smoothing": getattr(criterion, "label_smoothing", None)},
        "device": str(device),
        "runtime": {
            "world_size": distributed.world_size(),
            "local_batch_size": distributed.local_batch_size(batch_size),
            "batch_size_definition": "global_per_partition_before_accumulation",
            "gradient_accumulate_every": getattr(args, "gradient_accumulate_every", 1),
            "effective_batch_size": batch_size * getattr(args, "gradient_accumulate_every", 1),
            "training_sampler_padding": (math.ceil(len(bundle.partition_a) / distributed.world_size())
                                         * distributed.world_size() - len(bundle.partition_a)),
            "loader": {
                "train": loader_runtime_info(train_loader),
                "val": loader_runtime_info(val_loader),
                "eval_train": loader_runtime_info(eval_train_loader if eval_train_loader is not None else train_loader),
                "eval_val": loader_runtime_info(eval_val_loader if eval_val_loader is not None else val_loader),
                "flatness_train": loader_runtime_info(flatness_train_loader) if do_flatness else None,
                "flatness_val": loader_runtime_info(flatness_val_loader) if do_flatness else None,
            },
            "torch_compile": compile_enabled,
            "gradient_combination": gradient_combiner.runtime_info() if gradient_combiner is not None else None,
            "amp": amp_enabled,
            "evaluation_amp": eval_dtype is not None,
            "eval_precision": eval_precision,
            "evaluation_amp_dtype": str(eval_dtype) if eval_dtype is not None else None,
            "relative_flatness_amp": False,
            "amp_dtype": str(amp_dtype) if amp_dtype is not None else None,
            "grad_scaler": scaler is not None,
        },
        "batch_size": batch_size,
        "epochs": epochs,
        "stop_train_accuracy": getattr(args, "stop_train_accuracy", None),
        "epochs_run": len(rows),
        "stopped_early": len(rows) < epochs,
        "epoch_evaluation": {
            "policy": "last_10_percent" if getattr(args, "eval_last_10_percent", False) else "every_epoch",
            "first_epoch": _epoch_evaluation_start(epochs, getattr(args, "eval_last_10_percent", False)),
            "last_epoch": epochs - 1,
            "epoch_definition": "zero_based_epoch_after_updates",
            "gap_checkpoint_scope": "evaluated_epochs_only",
        },
        "objective_mode": args.objective,
        "initial_model": (str(Path(args.initial_model_dir) / f"final_{direction_name}.model.pt")
                          if getattr(args, "initial_model_dir", None) else getattr(args, "initial_model", None)),
        "train_loss_control": (None if loss_controller is None else {
            **loss_controller.describe(),
            "initial_val_weight": args.loss_control_initial_val_weight,
            "start": asdict(loss_control_start),
            "target_measurement": "starting model's sample-weighted mean batch train loss over the training half "
                                  "in train mode (dropout on) with the training autocast, as the controller sees it",
            "weights": "w_train = 1 - w_val; before every update s = EMA(batch train loss, smoothing) and "
                       "w_val -= gain*(s - target)/target, clipped to [0, 1]; CSV weights are epoch means",
        }),
        "gradient_weight_functions": {
            "train": args.train_gradient_weight_function,
            "val": args.val_gradient_weight_function,
            "variable": "f=epoch/(epochs-1) for epochs>1, otherwise 0",
        },
        "optimizer": getattr(optimizer, "misalignment_config", None),
        "files": {
            "optimization": optimization_path.name,
            "gradient_geometry": geometry_path.name if args.objective == "normalized_two_sided" else None,
            "weight_variance": variance_path.name,
            "relative_flatness": flatness_path.name if do_flatness else None,
            "initial_model": initial_model_path.name,
            "final_model": final_model_path.name,
            "gap_checkpoint_selection": str(gap_tracker.manifest_path.relative_to(output_folder)),
            "selected_relative_flatness": f"selected_relative_flatness_{direction_name}.csv" if do_flatness else None,
            "selected_checkpoint_summary": f"selected_checkpoints_{direction_name}.json",
            "token_norms": token_norm_path.name if token_norm_monitor.available else None,
        },
        "final": {
            "train": asdict(final_train),
            "val": asdict(final_val),
            "partition_a": final_by_partition["a"],
            "partition_b": final_by_partition["b"],
            "mean_loss": final_mean_loss,
            "absolute_accuracy_gap": abs(final_train.accuracy - final_val.accuracy),
            "absolute_loss_gap": abs(final_train.loss - final_val.loss),
            "relative_gap": final_relative_gap,
            "objective": final_objective,
        },
        "relative_flatness": relative_flatness,
        "relative_flatness_status": "measured" if do_flatness else "deferred",
        "misalignment_measure": misalignment_measure,
        "gap_checkpoints": gap_checkpoints,
        "weight_variance": {
            "layers": variance_recorder.layer_names,
            "correction": 1,
            "format": ".3E (4 significant digits)",
            "epoch_definition": "zero_based_epoch_after_updates",
        },
        "tokenizer_diagnostics": {
            "enabled": tokenizer_monitor.available,
            "definition": "nonzero_output_elements/total_output_elements_before_positional_embeddings",
            "measurement": "epoch_end_full_partition_eval_mode",
            "format": ".3E (4 significant digits)",
        },
        "final_metrics_source": "last_epoch_full_partition_evaluation",
        "token_norm_diagnostics": token_norm_monitor.metadata(),
        "optimization_last_row": rows[-1] if rows else None,
    }


def _measure_flatness_from_checkpoint(
    *,
    checkpoint_path: Path,
    output_folder: Path,
    bundle: DatasetBundle,
    model: nn.Module,
    criterion: nn.Module,
    device: torch.device,
    flatness_loader_a: DataLoader,
    flatness_loader_b: DataLoader,
    args: argparse.Namespace,
    model_type_name: str,
    dataset_type_name: str,
) -> None:
    """Measure flatness for an already trained A-as-train/B-as-val model.

    This path deliberately does not construct an optimizer or execute any
    training epochs.  It is used when a long training run already produced
    ``final_a_as_train_b_as_val.model.pt`` and only its flatness is missing.
    """
    state, checkpoint_model_type, checkpoint_dataset_type = load_model_state_file(
        str(checkpoint_path), map_location="cpu"
    )
    model.load_state_dict(state, strict=True)
    model.eval()
    layers = _resolve_flatness_layers(model, args.relative_flatness_layers)
    flatness_a = measure_relative_flatness(
        model,
        flatness_loader_a,
        criterion,
        device=device,
        modular=bundle.modular,
        eq_position=bundle.eq_position,
        layer_names=layers,
        hutchinson_samples=args.relative_flatness_samples,
        max_batches=args.relative_flatness_batches,
        seed=args.relative_flatness_seed + 11,
    )
    flatness_b = measure_relative_flatness(
        model,
        flatness_loader_b,
        criterion,
        device=device,
        modular=bundle.modular,
        eq_position=bundle.eq_position,
        layer_names=layers,
        hutchinson_samples=args.relative_flatness_samples,
        max_batches=args.relative_flatness_batches,
        seed=args.relative_flatness_seed + 29,
    )
    rows = []
    for partition_name, values in (("a", flatness_a), ("b", flatness_b)):
        rows.extend({"partition": partition_name, "role": "checkpoint_flatness", **value} for value in values)
    flatness_path = output_folder / "relative_flatness_a_as_train_b_as_val.csv"
    _write_csv_rows(str(flatness_path), rows, list(rows[0].keys()) if rows else [])
    by_layer = {}
    for name in layers:
        value_a = next(item for item in flatness_a if item["layer"] == name)
        value_b = next(item for item in flatness_b if item["layer"] == name)
        by_layer[name] = {
            "partition_a_signed_estimate": value_a["signed_estimate"],
            "partition_b_signed_estimate": value_b["signed_estimate"],
            "mean_signed_estimate": (value_a["signed_estimate"] + value_b["signed_estimate"]) / 2,
            "mean_positive_part": (value_a["positive_part"] + value_b["positive_part"]) / 2,
        }
    summary = {
        "schema_version": 1,
        "mode": "flatness_from_checkpoint",
        "git_provenance": _git_provenance(),
        "checkpoint": str(checkpoint_path),
        "checkpoint_model_type": checkpoint_model_type,
        "checkpoint_dataset_type": checkpoint_dataset_type,
        "model_type": model_type_name,
        "dataset": bundle.dataset_name,
        "dataset_type": dataset_type_name,
        "source_examples": bundle.source_examples,
        "half_examples": len(bundle.partition_a),
        "split_seed": args.split_seed,
        "random_seed": args.random_seed,
        "loader": {
            "partition_a": loader_runtime_info(flatness_loader_a),
            "partition_b": loader_runtime_info(flatness_loader_b),
        },
        "relative_flatness": {
            "layers": layers,
            "samples": args.relative_flatness_samples,
            "batch_size": flatness_loader_a.batch_size,
            "batches": args.relative_flatness_batches,
            "partitions": {"a": flatness_a, "b": flatness_b},
            "by_layer": by_layer,
        },
        "files": {"checkpoint": checkpoint_path.name, "relative_flatness": flatness_path.name},
    }
    _write_json(str(output_folder / "flatness_from_checkpoint.json"), summary)
    logger.info("flatness computed from checkpoint=%s; results written to %s", checkpoint_path, output_folder)


def _resolve_criterion(preset_criterion: nn.Module | None, label_smoothing: float | None) -> nn.Module:
    """Return the preset criterion, or plain CE with an explicit smoothing."""
    criterion = preset_criterion or nn.CrossEntropyLoss()
    if label_smoothing is None:
        return criterion
    if type(criterion) is not nn.CrossEntropyLoss:
        raise ValueError(f"--label_smoothing requires a CrossEntropyLoss preset criterion, got {type(criterion).__name__}")
    return nn.CrossEntropyLoss(label_smoothing=label_smoothing)


def main(argv: list[str] | None = None) -> None:
    """Run the measurement; ``argv`` defaults to the command line."""
    args = parse_args(argv)
    distributed_device = distributed.initialize(use_cpu=args.device == "cpu")
    if args.relative_flatness is None:
        args.relative_flatness = not distributed.enabled()
    if distributed.enabled() and (args.relative_flatness or args.flatness_from_checkpoint):
        raise ValueError("Multi-GPU execution supports training/evaluation; run flatness separately on one GPU")
    if not distributed.is_main():
        args.progress = False
    if args.dataset == "modular" and not args.dataset_path:
        raise ValueError("--dataset_path is required for --dataset modular")
    if args.batch_size is not None and args.batch_size <= 0:
        raise ValueError("--batch_size must be positive")
    if args.gradient_accumulate_every <= 0:
        raise ValueError("--gradient_accumulate_every must be positive")
    if args.label_smoothing is not None:
        if not 0.0 <= args.label_smoothing < 1.0:
            raise ValueError("--label_smoothing must be in [0, 1)")
        if args.dataset == "modular":
            raise ValueError("--label_smoothing is not supported for modular datasets")
    if args.stochastic_depth_prob is not None and not 0.0 <= args.stochastic_depth_prob < 1.0:
        raise ValueError("--stochastic_depth_prob must be in [0, 1)")
    if args.epochs is not None and args.epochs <= 0:
        raise ValueError("--epochs must be positive")
    if getattr(args, "stop_train_accuracy", None) is not None:
        if not 0.0 < args.stop_train_accuracy <= 1.0:
            raise ValueError("--stop_train_accuracy must be in (0, 1]")
        if args.objective != "normalized_two_sided":
            raise ValueError("--stop_train_accuracy requires --objective normalized_two_sided")
        if getattr(args, "eval_last_10_percent", False):
            raise ValueError("--stop_train_accuracy needs every-epoch evaluation; drop --eval_last_10_percent")
    if getattr(args, "initial_model_dir", None) and getattr(args, "initial_model", None):
        raise ValueError("give --initial_model_dir or --initial_model, not both")
    if getattr(args, "modular_split", "random") != "random" and args.dataset != "modular":
        raise ValueError("--modular_split applies to --dataset modular only")
    if getattr(args, "train_loss_control", False):
        if args.objective != "normalized_two_sided":
            raise ValueError("--train_loss_control requires --objective normalized_two_sided")
        if not (getattr(args, "initial_model_dir", None) or getattr(args, "initial_model", None)):
            raise ValueError("--train_loss_control requires --initial_model_dir or --initial_model "
                             "(the target is its train loss)")
        if distributed.enabled():
            raise ValueError("--train_loss_control runs on one process (the controller reads the local batch loss)")
        if not (math.isfinite(args.loss_control_gain) and args.loss_control_gain > 0.0):
            raise ValueError("--loss_control_gain must be positive")
        if not 0.0 <= args.loss_control_initial_val_weight <= 1.0:
            raise ValueError("--loss_control_initial_val_weight must be in [0, 1]")
        if not 0.0 <= args.loss_control_smoothing < 1.0:
            raise ValueError("--loss_control_smoothing must be in [0, 1)")
    if args.num_workers < 0:
        raise ValueError("--num_workers must be non-negative")
    if args.eval_batch_size is not None and args.eval_batch_size <= 0:
        raise ValueError("--eval_batch_size must be positive")
    if args.eval_num_workers is not None and args.eval_num_workers < 0:
        raise ValueError("--eval_num_workers must be non-negative")
    if args.prefetch_factor <= 0:
        raise ValueError("--prefetch_factor must be positive")
    if args.relative_flatness_batches == 0 or args.relative_flatness_samples <= 0:
        raise ValueError("relative-flatness batches must be non-zero and samples must be positive")
    if args.relative_flatness_batch_size <= 0:
        raise ValueError("--relative_flatness_batch_size must be positive")
    if args.num_threads is not None:
        torch.set_num_threads(max(1, args.num_threads))
    setup_logging(logger, "main")
    if not distributed.is_main():
        logger.setLevel(logging.WARNING)
    if args.random_seed is None:
        # Each invocation gets an independent seed.  It is still applied
        # explicitly so both directions share the same dropout stream and the
        # run can be reproduced from the recorded value.
        args.random_seed = secrets.randbelow(2**31)
        logger.info("random seed not given; drew random_seed = %d", args.random_seed)
    else:
        logger.info("random_seed = %d", args.random_seed)
    args.random_seed = distributed.shared_seed(args.random_seed)
    if args.split_seed is None:
        args.split_seed = args.random_seed
    logger.info("split_seed = %d", args.split_seed)
    set_seed(args.random_seed)
    git_provenance = _git_provenance()
    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested but CUDA is unavailable")
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else args.device if args.device != "auto" else "cpu")
    if distributed_device is not None:
        device = distributed_device
    logger.info("device = %s", device)
    loader_backend = resolve_loader_backend(args.dataset, args.loader_backend)
    if loader_backend == "dali" and device.type != "cuda":
        raise ValueError("DALI ImageNet loading requires CUDA; use --loader_backend pytorch on CPU")
    augmentation_config = describe_augmentation(args.dataset, args.augmentation)
    logger.info("loader backend = %s (requested=%s)", loader_backend, args.loader_backend)

    bundle = load_dataset_bundle(args)
    model = bundle.ml_setup.model.to(device)
    dropout_layers_disabled = disable_dropout(model) if getattr(args, "no_dropout", False) else None
    if dropout_layers_disabled is not None:
        logger.info("--no_dropout: set p=0 in %d dropout layers", dropout_layers_disabled)
        if dropout_layers_disabled == 0:
            logger.warning("--no_dropout: the model has no torch.nn dropout layers")
    distributed.broadcast_model(model)
    criterion = _resolve_criterion(bundle.ml_setup.criterion, args.label_smoothing)
    logger.info("criterion = %s(label_smoothing=%s)", type(criterion).__name__,
                getattr(criterion, "label_smoothing", None))
    if args.batch_size is not None:
        batch_size = args.batch_size
    elif bundle.modular:
        # The shuffled partitions are equal-sized; use a capped full batch
        # for modular data, matching the grokking experiment scripts.
        batch_size = min(len(bundle.partition_a), 65536)
    else:
        batch_size = int(getattr(bundle.ml_setup, "default_batch_size", 64) or 64)
    # Modular batches are cached on the device and reordered there.
    sampler_shuffle = args.shuffle and not bundle.modular
    loader_a = _build_loader(
        bundle.partition_a, batch_size, device=device, num_workers=args.num_workers,
        seed=args.random_seed + 101, prefetch_factor=args.prefetch_factor,
        loader_backend=loader_backend, collate_fn=bundle.collate_fn, augmentation_config=augmentation_config, shuffle=sampler_shuffle,
    )
    loader_b = _build_loader(
        bundle.partition_b, batch_size, device=device, num_workers=args.num_workers,
        seed=args.random_seed + 202, prefetch_factor=args.prefetch_factor,
        loader_backend=loader_backend, collate_fn=bundle.collate_fn, augmentation_config=augmentation_config, shuffle=sampler_shuffle,
    )
    if bundle.modular:
        loader_a = _DeviceCachedLoader(loader_a, device, shuffle=args.shuffle, seed=args.random_seed + 101)
        loader_b = _DeviceCachedLoader(loader_b, device, shuffle=args.shuffle, seed=args.random_seed + 202)
    eval_batch_size = args.eval_batch_size or batch_size
    eval_num_workers = args.num_workers if args.eval_num_workers is None else args.eval_num_workers
    eval_loader_a, eval_loader_b = loader_a, loader_b
    # The training loaders reshuffle every epoch. An additive loss has the same
    # full-partition mean in any order, so evaluation may reuse them; a
    # batch-dependent or stochastic loss needs the same batches every epoch.
    order_sensitive = args.shuffle and _loss_kind(model, criterion) != "additive"
    if (eval_batch_size != batch_size or eval_num_workers != args.num_workers or distributed.enabled()
            or order_sensitive):
        eval_loader_a = _build_loader(
            bundle.partition_a, eval_batch_size, device=device, num_workers=eval_num_workers,
            seed=args.random_seed + 101, prefetch_factor=args.prefetch_factor,
            loader_backend=loader_backend, collate_fn=bundle.collate_fn, augmentation_config=augmentation_config,
            is_train=False,
        )
        eval_loader_b = _build_loader(
            bundle.partition_b, eval_batch_size, device=device, num_workers=eval_num_workers,
            seed=args.random_seed + 202, prefetch_factor=args.prefetch_factor,
            loader_backend=loader_backend, collate_fn=bundle.collate_fn, augmentation_config=augmentation_config,
            is_train=False,
        )
    logger.info("epoch evaluation batch_size=%d num_workers=%d", eval_batch_size, eval_num_workers)
    # Training on the whole modular partition is intentional, but using the
    # same multi-million-example batch for create_graph=True flatness would
    # retain all forward activations and trigger a CUDA OOM.  Flatness is an
    # average over deterministic microbatches instead.
    flatness_batch_size = min(batch_size, args.relative_flatness_batch_size)
    # Flatness always sees the deterministic level-0 transform, never the
    # stochastic training augmentation.
    flatness_augmentation_config = describe_augmentation(args.dataset, 0)
    flatness_loader_a = _build_loader(
        bundle.partition_a if bundle.flatness_partition_a is None else bundle.flatness_partition_a,
        flatness_batch_size,
        device=device,
        num_workers=args.num_workers,
        seed=args.random_seed + 303,
        prefetch_factor=args.prefetch_factor,
        loader_backend=loader_backend, collate_fn=bundle.collate_fn, augmentation_config=flatness_augmentation_config,
        is_train=False, distributed_loader=False,
    ) if args.relative_flatness or args.flatness_from_checkpoint else None
    flatness_loader_b = _build_loader(
        bundle.partition_b if bundle.flatness_partition_b is None else bundle.flatness_partition_b,
        flatness_batch_size,
        device=device,
        num_workers=args.num_workers,
        seed=args.random_seed + 404,
        prefetch_factor=args.prefetch_factor,
        loader_backend=loader_backend, collate_fn=bundle.collate_fn, augmentation_config=flatness_augmentation_config,
        is_train=False, distributed_loader=False,
    ) if args.relative_flatness or args.flatness_from_checkpoint else None
    model_type_name = bundle.ml_setup.model_type.name
    dataset_type_name = bundle.dataset_type_name
    if args.flatness_from_checkpoint is not None:
        checkpoint_path = Path(args.flatness_from_checkpoint)
        if not checkpoint_path.is_absolute():
            checkpoint_path = Path.cwd() / checkpoint_path
        checkpoint_path = checkpoint_path.resolve()
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"flatness checkpoint does not exist: {checkpoint_path}")
        if args.output_folder_name is None:
            output_folder = checkpoint_path.parent
        else:
            output_folder = Path(args.output_folder_name)
            if not output_folder.is_absolute():
                output_folder = Path.cwd() / output_folder
            output_folder = output_folder.resolve()
        output_folder.mkdir(parents=True, exist_ok=True)
        (output_folder / "flatness_command.txt").write_text(" ".join([sys.executable, *sys.argv]), encoding="utf-8")
        try:
            _measure_flatness_from_checkpoint(
                checkpoint_path=checkpoint_path,
                output_folder=output_folder,
                bundle=bundle,
                model=model,
                criterion=criterion,
                device=device,
                flatness_loader_a=flatness_loader_a,
                flatness_loader_b=flatness_loader_b,
                args=args,
                model_type_name=model_type_name,
                dataset_type_name=dataset_type_name,
            )
        finally:
            close_dali_loaders(loader_a, loader_b, flatness_loader_a, flatness_loader_b)
        return
    _, _, default_epochs = build_optimizer_and_scheduler(
        bundle.ml_setup,
        model,
        bundle.partition_a,
        batch_size=batch_size,
        preset=args.optimizer_preset,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
        optimizer=args.optimizer,
        scheduler=args.scheduler,
        gradient_accumulate_every=args.gradient_accumulate_every,
        warmup_epochs=args.warmup_epochs,
    )
    epochs = args.epochs if args.epochs is not None else int(default_epochs)
    output_folder = (
        Path(args.output_folder_name)
        if args.output_folder_name is not None
        else Path(f"misalignment_measurement_2_{datetime.now(timezone.utc).strftime('%Y-%m-%d_%H-%M-%S_%f')}")
    )
    output_folder = output_folder if output_folder.is_absolute() else Path.cwd() / output_folder
    output_folder = Path(distributed.broadcast_object(str(output_folder)))
    if distributed.is_main():
        output_folder.mkdir(parents=True, exist_ok=False)
        (output_folder / "command.txt").write_text(" ".join([sys.executable, *sys.argv]), encoding="utf-8")
        # command.txt is space-joined for reading; this keeps arguments with spaces intact.
        _write_json(str(output_folder / "command_argv.json"), {"executable": sys.executable, "argv": list(sys.argv)})
        torch.save(bundle.permutation, output_folder / "split_permutation.pt")
    distributed.barrier()
    initial_state = {name: value.detach().cpu().clone() for name, value in model.state_dict().items()}
    logger.info(
        "dataset=%s source_examples=%d half_size=%d augmentation=%s batch_size=%d gradient_accumulate_every=%d "
        "effective_batch_size=%d flatness_batch_size=%d epochs=%d",
        bundle.dataset_name,
        bundle.source_examples,
        len(bundle.partition_a),
        args.augmentation,
        batch_size,
        args.gradient_accumulate_every,
        batch_size * args.gradient_accumulate_every,
        flatness_batch_size,
        epochs,
    )
    if (model_type_name == "convnext_tiny" and dataset_type_name == "imagenet21k_p"
            and batch_size * args.gradient_accumulate_every != 4096):
        logger.warning("ConvNeXt 21k-p recipe assumes effective batch 4096 (LR 4e-3); got %d",
                       batch_size * args.gradient_accumulate_every)
    logger.info("objective mode = %s; directions = %s", args.objective, args.directions)
    run_specs = tuple(
        spec
        for spec in (
            ("a_as_train_b_as_val", "a", "b", loader_a, loader_b),
            ("b_as_train_a_as_val", "b", "a", loader_b, loader_a),
        )
        if args.directions in ("both", spec[0])
    )
    initial_states = {name: initial_state for name, *_ in run_specs}
    if getattr(args, "initial_model_dir", None):
        initial_states = _load_initial_models(Path(args.initial_model_dir), [spec[0] for spec in run_specs],
                                              bundle, model, model_type_name)
    elif getattr(args, "initial_model", None):
        state = _load_model_file(Path(args.initial_model), model, model_type_name)
        initial_states = {name: state for name, *_ in run_specs}
        logger.info("every direction starts from %s (split not checked)", args.initial_model)
    runs = {}
    for direction_name, train_partition_name, val_partition_name, train_loader, val_loader in run_specs:
        initial_state = initial_states[direction_name]
        runs[direction_name] = _run_direction(
            direction_name=direction_name,
            train_partition_name=train_partition_name,
            val_partition_name=val_partition_name,
            train_loader=train_loader,
            val_loader=val_loader,
            eval_train_loader=(eval_loader_a if train_partition_name == "a" else eval_loader_b),
            eval_val_loader=(eval_loader_b if val_partition_name == "b" else eval_loader_a),
            flatness_train_loader=(flatness_loader_a if train_partition_name == "a" else flatness_loader_b),
            flatness_val_loader=(flatness_loader_b if val_partition_name == "b" else flatness_loader_a),
            bundle=bundle,
            model=model,
            initial_state=initial_state,
            criterion=criterion,
            device=device,
            batch_size=batch_size,
            epochs=epochs,
            args=args,
            output_folder=output_folder,
            model_type_name=model_type_name,
            dataset_type_name=dataset_type_name,
        )
    measure_values = {
        name: run["misalignment_measure"]["overall_mean"] for name, run in runs.items()
        if run["misalignment_measure"] is not None
    }
    measure_items = list(measure_values.values())
    aggregate = {
        "schema_version": 2,
        "git_provenance": git_provenance,
        "dataset": bundle.dataset_name,
        "dataset_type": dataset_type_name,
        "source_examples": bundle.source_examples,
        "half_examples": len(bundle.partition_a),
        "split_seed": args.split_seed,
        "random_seed": args.random_seed,
        "permutation_file": "split_permutation.pt",
        "modular_split": getattr(args, "modular_split", "random") if bundle.modular else None,
        "no_dropout": bool(getattr(args, "no_dropout", False)),
        "dropout_layers_disabled": dropout_layers_disabled,
        "source_fingerprint": _source_fingerprint_or_none(bundle),
        "loader_backend": loader_backend,
        "freeze_bn_on_ascent": bool(args.freeze_bn_on_ascent and args.objective == "normalized_two_sided"
                                    and batch_norm_running_buffers(model)),
        **({"clip_pretrained_encoders": bool(args.clip_pretrained)} if bundle.collate_fn is not None else {}),
        **({"diffusion": {
            "transform": _diffusion_transform_description(bundle.ml_setup.model),
            "loss": "per-image training loss at one fixed (timestep, noise) draw per image",
            "eval_seed": DIFFUSION_EVAL_SEED,
            "accuracy": "undefined (NaN); the misalignment measure is the loss gap",
        }} if _is_diffusion_model(bundle.ml_setup.model) else {}),
        "run_order": list(runs),
        "runs": runs,
        "aggregate": {
            "misalignment_measure_by_direction": measure_values,
            "mean_misalignment_measure": sum(measure_items) / len(measure_items) if measure_items else None,
            "absolute_direction_difference": (
                abs(measure_items[0] - measure_items[1]) if len(measure_items) == 2 else None
            ),
        },
    }
    _write_json(str(output_folder / "summary.json"), aggregate)
    logger.info("finished; results written to %s", output_folder)


if __name__ == "__main__":
    try:
        main()
    finally:
        distributed.shutdown()
