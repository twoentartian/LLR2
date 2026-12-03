"""TinyStories (V2, GPT-4 stories) as packed causal-LM token windows.

The corpus is tokenized once by ``tool/pythia_pile/prepare_tinystories.py``
with the Pythia (GPT-NeoX) tokenizer; every story ends with EOS (id 0). The
prepared directory holds the official ``train`` and ``validation`` splits in
the same uint16 manifest format as the Pile A/B halves, so both are read with
``PileTokenDataset``. Each item is {"input_ids", "labels"} of one window.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

from py_src.language_model.pile import PileTokenDataset

from .dataset_default import tinystories_path
from .dataset_types import DatasetSetup, DatasetType

DEFAULT_SEQUENCE_LENGTH = 512


def dataset_tinystories(
    sequence_length: int = DEFAULT_SEQUENCE_LENGTH,
    override_dataset_path: Optional[str] = None,
) -> DatasetSetup:
    root = Path(tinystories_path if override_dataset_path is None else override_dataset_path)
    if not (root / "manifest.json").is_file():
        raise FileNotFoundError(
            f"TinyStories is not prepared in {root}; run "
            "`python tool/pythia_pile/prepare_tinystories.py tokenize` first"
        )
    train_data = PileTokenDataset(root, partitions="train", sequence_length=sequence_length)
    validation_data = PileTokenDataset(root, partitions="validation", sequence_length=sequence_length)
    return DatasetSetup(DatasetType.tinystories, train_data, validation_data)


__all__ = ["dataset_tinystories"]
