#!/usr/bin/env python3
"""Tokenize TinyStories for Pythia and cut document-isolated A/B halves.

Two stages, both writing the uint16 manifest format of ``prepare_pile.py`` so
``PileTokenDataset``, ``train_pythia.py`` and ``misalignment_pythia.py`` read
the output unchanged:

``tokenize``
    Downloads ``TinyStoriesV2-GPT4-{train,valid}.txt`` from the Hugging Face
    dataset ``roneneldan/TinyStories``, splits stories on ``<|endoftext|>``,
    tokenizes each with the Pythia (GPT-NeoX) tokenizer and appends EOS (id 0),
    as the Pile documents end in EOS. Writes ``train.bin``/``validation.bin``,
    per-split document offsets and ``manifest.json`` (partitions ``train`` and
    ``validation``) to ``--root``. This directory is also what the
    ``pythia_14m``@``tinystories`` ml_setup preset reads.

``split``
    Builds A/B halves of about ``--half-tokens`` tokens each from the
    TinyStories TRAIN split. Stories are shuffled with
    ``PCG64(seed).permutation`` and dealt alternately to A and B; a half stops
    taking stories once it holds ``--half-tokens`` tokens, so each half
    overshoots by less than one story. Whole stories only, so no story is split
    between halves. With the same seed, a larger half contains every story of a
    smaller one (the deal order is fixed). Within a half, stories keep their
    original order. Output: ``<root>/ab_seed<seed>_half<N>/``.

Examples:
    python tool/pythia_pile/prepare_tinystories.py tokenize
    python tool/pythia_pile/prepare_tinystories.py split --half-tokens 100000
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
from pathlib import Path

import sys

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

LOGGER = logging.getLogger("prepare_tinystories")
DATASET_REPO = "roneneldan/TinyStories"
SPLIT_FILES = {"train": "TinyStoriesV2-GPT4-train.txt", "validation": "TinyStoriesV2-GPT4-valid.txt"}
TOKENIZER_REPO = "EleutherAI/pythia-14m"
STORY_SEPARATOR = "<|endoftext|>"
EOS_TOKEN_ID = 0
# Pythia's embedding size (padded); the tokenizer itself has 50277 entries.
VOCABULARY_SIZE = 50304
FORMAT_VERSION = 1


def atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 24), b""):
            digest.update(block)
    return digest.hexdigest()


def stories(text: str) -> list[str]:
    """Split on the separator, strip whitespace and drop empty stories."""
    return [story.strip() for story in text.split(STORY_SEPARATOR) if story.strip()]


def tokenize_split(tokenizer, texts: list[str], output: Path, batch_size: int = 10_000) -> dict:
    """Write uint16 tokens of every story + EOS; return the partition record."""
    offsets = [0]
    temporary = output.with_suffix(".bin.tmp")
    with temporary.open("wb") as stream:
        for start in range(0, len(texts), batch_size):
            encoded = tokenizer(texts[start:start + batch_size], add_special_tokens=False)["input_ids"]
            for ids in encoded:
                tokens = np.asarray([*ids, EOS_TOKEN_ID], dtype="<u2")
                stream.write(tokens.tobytes())
                offsets.append(offsets[-1] + len(tokens))
            LOGGER.info("%s: %d/%d stories, %d tokens", output.name, min(start + batch_size, len(texts)),
                        len(texts), offsets[-1])
    os.replace(temporary, output)
    offsets_path = output.with_suffix(".doc_offsets.npy")
    np.save(offsets_path, np.asarray(offsets, dtype=np.int64))
    return {"data": output.name, "doc_offsets": offsets_path.name, "tokens": int(offsets[-1]),
            "documents": len(texts)}


def tokenize(root: Path) -> dict:
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    root.mkdir(parents=True, exist_ok=True)
    manifest_path = root / "manifest.json"
    if manifest_path.exists():
        LOGGER.info("Already tokenized: %s", manifest_path)
        return json.loads(manifest_path.read_text())

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_REPO)
    if tokenizer.eos_token_id != EOS_TOKEN_ID:
        raise ValueError(f"Unexpected Pythia EOS id {tokenizer.eos_token_id}")
    partitions, sources = {}, {}
    for split, filename in SPLIT_FILES.items():
        path = Path(hf_hub_download(DATASET_REPO, filename, repo_type="dataset"))
        # hf_hub_download returns .../snapshots/<commit>/<filename>
        sources[split] = {"file": filename, "revision": path.parent.name, "sha256": sha256(path)}
        texts = stories(path.read_text(encoding="utf-8"))
        LOGGER.info("%s: %d stories", split, len(texts))
        partitions[split] = tokenize_split(tokenizer, texts, root / f"{split}.bin")
    manifest = {
        "format_version": FORMAT_VERSION,
        "dtype": "uint16",
        "byte_order": "little",
        "vocabulary_size": VOCABULARY_SIZE,
        "eos_token_id": EOS_TOKEN_ID,
        "tokenizer": TOKENIZER_REPO,
        "tokenizer_vocabulary": len(tokenizer),
        "source_repo": DATASET_REPO,
        "sources": sources,
        "document_format": "story.strip() tokens without special tokens, then EOS",
        "partitions": partitions,
    }
    atomic_json(manifest_path, manifest)
    LOGGER.info("Complete: %s", json.dumps(partitions, sort_keys=True))
    return manifest


def split(root: Path, *, half_tokens: int, seed: int, output: Path | None = None) -> Path:
    if half_tokens <= 0:
        raise ValueError("--half-tokens must be positive")
    source = json.loads((root / "manifest.json").read_text())
    train = source["partitions"]["train"]
    offsets = np.load(root / train["doc_offsets"])
    lengths = np.diff(offsets)
    output = output or root / f"ab_seed{seed}_half{half_tokens}"
    if (output / "manifest.json").exists():
        LOGGER.info("Split already exists: %s", output)
        return output
    if 2 * half_tokens > int(offsets[-1]):
        raise ValueError("Requested halves exceed the TinyStories train split")

    order = np.random.Generator(np.random.PCG64(seed)).permutation(len(lengths))
    chosen = {"A": [], "B": []}
    counts = {"A": 0, "B": 0}
    for position, document in enumerate(order):
        name = "A" if position % 2 == 0 else "B"
        if counts[name] < half_tokens:
            chosen[name].append(int(document))
            counts[name] += int(lengths[document])
        if counts["A"] >= half_tokens and counts["B"] >= half_tokens:
            break

    output.mkdir(parents=True, exist_ok=True)
    tokens = np.memmap(root / train["data"], dtype="<u2", mode="r", shape=(int(offsets[-1]),))
    partitions, files = {}, {}
    for name, documents in chosen.items():
        documents = np.sort(np.asarray(documents, dtype=np.int64))
        data = output / f"{name}.bin"
        with data.open("wb") as stream:
            for document in documents:
                stream.write(np.asarray(tokens[offsets[document]:offsets[document + 1]]).tobytes())
        np.save(output / f"{name}.doc_ids.npy", documents)
        partitions[name] = {"data": data.name, "tokens": counts[name], "documents": len(documents)}
        files[data.name] = {"path": data.name, "bytes": data.stat().st_size, "sha256": sha256(data)}
        if data.stat().st_size != 2 * counts[name]:
            raise RuntimeError(f"Token count mismatch in {data}")
    manifest = {
        "format_version": FORMAT_VERSION,
        "dtype": "uint16",
        "byte_order": "little",
        "vocabulary_size": source["vocabulary_size"],
        "eos_token_id": source["eos_token_id"],
        "tokenizer": source["tokenizer"],
        "source_repo": source["source_repo"],
        "source_split": "train",
        "source_manifest_sha256": sha256(root / "manifest.json"),
        "seed": seed,
        "half_tokens_requested": half_tokens,
        "split_method": ("PCG64(seed).permutation(stories) dealt alternately A, B, A, ...; a half stops "
                         "taking stories once it holds half_tokens tokens"),
        "within_partition_order": "original story order",
        "partitions": partitions,
        "files": files,
    }
    atomic_json(output / "manifest.json", manifest)
    LOGGER.info("Wrote %s: %s", output, json.dumps(partitions, sort_keys=True))
    return output


def default_root() -> Path:
    from py_src.ml_setup_dataset.dataset_default import tinystories_path

    return Path(tinystories_path)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("tokenize", "split"))
    parser.add_argument("--root", type=Path, default=default_root(),
                        help="tokenized TinyStories directory (default: ml_setup's tinystories_path)")
    parser.add_argument("--half-tokens", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--output", type=Path, help="split output (default: <root>/ab_seed<seed>_half<N>)")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    root = args.root.expanduser()
    if args.stage == "tokenize":
        tokenize(root)
    else:
        print(split(root, half_tokens=args.half_tokens, seed=args.seed, output=args.output))


if __name__ == "__main__":
    main()
