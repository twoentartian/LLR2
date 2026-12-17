"""Ordered fingerprint of the examples a misalignment run splits into halves.

split_permutation.pt fixes which source positions form each half. This
fingerprint fixes what those positions hold: the sample identities (file paths
relative to the dataset root, pixel arrays, equations, image names), their
targets or captions, and task mappings (class_to_idx, the modular tokenizer),
in source order. Reordering or relabelling examples changes it even when the
length and the paths stay the same, and so does changing an in-memory example
(pixel arrays, equations). File-backed images (ImageFolder, Flowers102,
Flickr30k) are identified by name only: different bytes under the same file
name are not detected. Transforms are not covered; the preprocessing is
recorded separately.

A dataset whose structure is not recognized has no fingerprint
(:class:`UnsupportedDataset`); callers then report source identity as
unverified.
"""
from __future__ import annotations

import hashlib
import json
import os
from typing import Any

import numpy as np
import torch
from torch.utils.data import ConcatDataset, Dataset, Subset, TensorDataset

FINGERPRINT_VERSION = 1


class UnsupportedDataset(TypeError):
    """No identity information is known for this dataset type."""


def _update_array(digest, array: Any) -> None:
    if torch.is_tensor(array):
        array = array.detach().cpu().numpy()
    array = np.ascontiguousarray(np.asarray(array))
    digest.update(f"{array.dtype.str}{array.shape}".encode())
    digest.update(array.tobytes())


def _relative(path: str, root: Any) -> str:
    try:
        return os.path.relpath(str(path), str(root)) if root else os.path.basename(str(path))
    except ValueError:  # different drives on Windows
        return os.path.basename(str(path))


def _leaf(dataset: Dataset, digest) -> str:
    """Hash one dataset that holds examples itself; return what was covered."""
    if isinstance(dataset, TensorDataset):
        for tensor in dataset.tensors:
            _update_array(digest, tensor)
        return "tensors"
    data = getattr(dataset, "data", None)
    tokenizer = getattr(dataset, "tokenizer", None)
    if torch.is_tensor(data) and tokenizer is not None and hasattr(tokenizer, "itos"):  # ArithmeticDataset
        _update_array(digest, data)
        digest.update(json.dumps(list(tokenizer.itos)).encode())
        return "equations+tokenizer"
    samples = getattr(dataset, "samples", None)
    if isinstance(samples, list) and hasattr(dataset, "class_to_idx"):  # torchvision ImageFolder
        root = getattr(dataset, "root", "")
        digest.update(json.dumps(dataset.class_to_idx, sort_keys=True).encode())
        digest.update("".join(f"{_relative(path, root)}\t{target}\n" for path, target in samples).encode())
        return "image_files+targets"
    if hasattr(dataset, "_image_files") and hasattr(dataset, "_labels"):  # torchvision Flowers102
        digest.update("".join(f"{os.path.basename(str(path))}\t{label}\n"
                              for path, label in zip(dataset._image_files, dataset._labels, strict=True)).encode())
        return "image_files+labels"
    captions = getattr(dataset, "captions", None)
    images = getattr(dataset, "imgs", None)
    if isinstance(captions, dict) and isinstance(images, list):  # Flickr30k
        digest.update("".join(name + "\t" + "\x1f".join(captions[name]) + "\n" for name in images).encode())
        return "images+captions"
    if data is not None and hasattr(dataset, "targets"):  # torchvision MNIST/CIFAR, NoiseImageDataset
        _update_array(digest, data)
        _update_array(digest, np.asarray(dataset.targets, dtype=np.int64))
        return "pixels+targets"
    raise UnsupportedDataset(type(dataset).__name__)


def _known_wrapper_child(dataset: Any) -> Any:
    """The inner dataset of a wrapper that keeps it in a private attribute."""
    try:  # the modular halves: ArithmeticDataset inside the grokking setup's map-style wrapper
        from py_src.ml_setup.grokking import GrokkingArithmeticDataset
    except ImportError:
        return None
    return dataset._dataset if isinstance(dataset, GrokkingArithmeticDataset) else None


def _walk(dataset: Dataset, digest, contents: list[str]) -> None:
    digest.update(f"|{type(dataset).__name__}:{len(dataset)}|".encode())
    inner = _known_wrapper_child(dataset)
    if inner is not None:
        _walk(inner, digest, contents)
        return
    if isinstance(dataset, Subset):
        _update_array(digest, np.asarray(dataset.indices, dtype=np.int64))
        _walk(dataset.dataset, digest, contents)
        return
    if isinstance(dataset, ConcatDataset):
        for child in dataset.datasets:
            _walk(child, digest, contents)
        return
    try:
        contents.append(_leaf(dataset, digest))
        return
    except UnsupportedDataset:
        pass
    for attribute in ("dataset", "base"):  # AugmentedDataset, _CaptionedImages: transform wrappers
        inner = getattr(dataset, attribute, None)
        if isinstance(inner, Dataset):
            _walk(inner, digest, contents)
            return
    raise UnsupportedDataset(type(dataset).__name__)


def bundle_source_fingerprint(bundle) -> dict[str, Any]:
    """Fingerprint of a misalignment DatasetBundle's examples.

    Image bundles split one combined source by index (scope ``source``); the
    split itself is checked through split_permutation.pt. Modular bundles hold
    the two halves as separate datasets (scope ``partitions``), hashed in order.
    Raises :class:`UnsupportedDataset` for unknown dataset types.
    """
    first, second = bundle.partition_a, bundle.partition_b
    digest = hashlib.sha256(f"misalignment-source-v{FINGERPRINT_VERSION}".encode())
    contents: list[str] = []
    if isinstance(first, Subset) and isinstance(second, Subset) and first.dataset is second.dataset:
        scope, examples = "source", len(first.dataset)
        _walk(first.dataset, digest, contents)
    else:
        scope, examples = "partitions", len(first) + len(second)
        for partition in (first, second):
            _walk(partition, digest, contents)
    return {"version": FINGERPRINT_VERSION, "sha256": digest.hexdigest(), "scope": scope,
            "examples": examples, "contents": sorted(set(contents))}
