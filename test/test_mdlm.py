"""Masked diffusion LM (MDLM) on the Pythia-14M backbone."""

import json
import math
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tool" / "pythia_pile"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tool"))

import misalignment_pythia as mp
from py_src.complete_ml_setup import (
    LANGUAGE_MODEL_RECIPES, MDLM_PRESET_RECIPES, FastTrainingSetup,
)
from py_src.language_model.mdlm import (
    MASKING_EPS, PYTHIA_MASK_TOKEN_ID, block_attention_mask, build_block_diffusion, build_mdlm, evaluation_noise,
    next_token_noise, sample_masking_probability, training_noise,
)
from py_src.language_model.pythia import build_pythia, pythia_14m_config
from py_src.ml_setup_dataset import DatasetType
from py_src.ml_setup_model import ModelType
from test.test_misalignment_pythia import checkpoint, read_csv
from test.test_pile_preparation import make_source
from tool.pythia_pile.prepare_pile import prepare

REPO = Path(__file__).resolve().parents[1]
TIMING = {"tokens_per_second", "eval_seconds"}
MASK = 31  # tiny vocabulary of 32; the test corpus uses ids 0..29 only


def tiny_mdlm_config(path=None):
    config = pythia_14m_config()
    config.vocab_size = 32
    config.hidden_size = 32
    config.intermediate_size = 64
    config.num_hidden_layers = 2
    config.num_attention_heads = 4
    config.max_position_embeddings = 16
    if path is not None:
        config.to_json_file(path)
    return config


def corpus(tmp_path):
    docs = [[(i * 7 + j * 3) % 29 + 1 for j in range(5 + i % 6)] for i in range(40)]
    source = make_source(tmp_path / "source", docs)
    output = tmp_path / "data"
    prepare(source, output, block_tokens=16, vocabulary_size=32)
    return output


def run(root, config, output, *, world=1, max_steps=None, resume=False, directions="both", extra=(), check=True):
    command = [sys.executable]
    if world > 1:
        command += ["-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={world}"]
    command += [
        "tool/pythia_pile/misalignment_pythia.py", "--model", "mdlm_14m", "--mask-token-id", str(MASK),
        "--data", str(root), "--output", str(output),
        "--model-config", str(config), "--sequence-length", "5", "--cpu", "--precision", "fp32",
        "--micro-batch-size", str(4 // world), "--gradient-accumulation", "2", "--no-compile",
        "--log-interval", "1", "--eval-interval", "2", "--eval-sequences", "6", "--eval-batch-size", "4",
        "--gap-top-k", "2", "--directions", directions, *extra,
    ]
    if max_steps is not None:
        command += ["--max-steps", str(max_steps)]
    if resume:
        command += ["--resume"]
    environment = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "TOKENIZERS_PARALLELISM": "false"}
    result = subprocess.run(command, cwd=REPO, env=environment, capture_output=True, text=True,
                            timeout=300, check=False)
    if check:
        assert result.returncode == 0, result.stdout + result.stderr
    return result


@pytest.mark.parametrize("attention", ["sdpa", "eager"])
def test_pythia_parameters_initialization_and_causal_equivalence(attention):
    torch.manual_seed(0)
    causal = build_pythia(attention=attention)
    torch.manual_seed(0)
    diffusion = build_mdlm(attention=attention)
    expected, actual = causal.state_dict(), diffusion.state_dict()
    assert list(expected) == list(actual)
    for name, value in expected.items():
        torch.testing.assert_close(value, actual[name], rtol=0, atol=0)
    assert sum(p.numel() for p in diffusion.parameters()) == 14_067_712
    assert diffusion.mask_token_id == PYTHIA_MASK_TOKEN_ID == 50277
    # Under a causal mask the bidirectional path reproduces HF's own forward,
    # so the only architectural change is the attention mask.
    ids = torch.randint(0, 50277, (2, 12))
    mask = torch.ones(12, 12, dtype=torch.bool).tril()[None, None].expand(2, 1, 12, 12)
    with torch.no_grad():
        torch.testing.assert_close(diffusion.backbone_logits(ids, mask), causal.model(input_ids=ids).logits,
                                   rtol=0, atol=0)


def test_attention_is_bidirectional_and_ignores_padding():
    torch.manual_seed(0)
    model = build_mdlm(tiny_mdlm_config(), mask_token_id=MASK).eval()
    ids = torch.randint(0, 30, (3, 10))
    valid = torch.ones_like(ids, dtype=torch.bool)
    with torch.no_grad():
        base = model.logits(ids, valid)
        changed = ids.clone()
        changed[:, -1] = (changed[:, -1] + 1) % 30
        assert (model.logits(changed, valid)[:, 0] - base[:, 0]).abs().max() > 0
        valid[:, 6:] = False
        padded = ids.clone()
        padded[:, 6:] = 0
        torch.testing.assert_close(model.logits(ids, valid)[:, :6], model.logits(padded, valid)[:, :6],
                                   rtol=0, atol=0)
        # A row without real tokens (sampler padding) stays finite.
        valid[0] = False
        assert torch.isfinite(model.logits(ids, valid)).all()


def test_loss_is_masked_cross_entropy_over_p():
    torch.manual_seed(0)
    model = build_mdlm(tiny_mdlm_config(), mask_token_id=MASK).eval()
    ids = torch.randint(0, 30, (2, 8))
    labels = ids.clone()
    labels[1, 5:] = -100
    probability = torch.tensor([0.5, 0.25])
    draw = torch.rand(2, 8) < probability[:, None]
    draw[0, 0] = draw[1, 6] = True  # one masked token at least, one on padding
    with torch.no_grad():
        loss, correct, masked = model(ids, labels, noise=(probability, draw))
        real = labels.ne(-100) & draw
        noisy = torch.where(real, torch.full_like(ids, MASK), ids)
        logits = model.logits(noisy, labels.ne(-100)).float()
        logits[..., MASK] = float("-inf")
        nll = F.cross_entropy(logits.flatten(0, 1), ids.flatten(), reduction="none").view_as(ids)
        expected = (nll * real / probability[:, None]).sum()
    torch.testing.assert_close(loss, expected)
    assert int(masked) == int(real.sum())
    assert int(correct) == int(((logits.argmax(-1) == ids) & real).sum())
    nothing = torch.zeros_like(draw)
    loss, correct, masked = model(ids, labels, noise=(probability, nothing))
    assert float(loss) == 0 and int(correct) == int(masked) == 0
    # Training draws its own masks; the [MASK] id is never predicted.
    loss, _, _ = model(ids, labels)
    loss.backward()
    assert math.isfinite(float(loss))


def test_masking_probability_sampling():
    probability = sample_masking_probability(4096, generator=torch.Generator().manual_seed(1))
    assert probability.min() >= MASKING_EPS and probability.max() <= 1
    # Antithetic: exactly one draw per stratum of [0, 1).
    strata = ((probability - MASKING_EPS) / (1 - MASKING_EPS) * 4096).floor().long()
    assert torch.equal(strata.sort().values, torch.arange(4096))
    first, second = evaluation_noise(64, 7, seed=3), evaluation_noise(64, 7, seed=3)
    assert torch.equal(first[0], second[0]) and torch.equal(first[1], second[1])
    assert first[1].dtype == torch.bool and first[1].shape == (64, 7)


def test_recipes_are_stored_and_build():
    assert MDLM_PRESET_RECIPES == {0: "smdm", 1: "mdlm", 2: "pythia"}
    pythia = LANGUAGE_MODEL_RECIPES["pythia"]
    expected = {key: pythia[key] for key in mp.OPTIMIZER_OPTIONS if key in pythia}
    assert mp.PYTHIA_OPTIMIZER_DEFAULTS == {**expected, "beta2": pythia["betas"][1]}
    model = build_mdlm(tiny_mdlm_config(), mask_token_id=MASK)
    setup = SimpleNamespace(model_type=ModelType.mdlm_14m, dataset_type=DatasetType.tinystories,
                            training_data=range(16 * 999), default_batch_size=16)
    for preset, name in MDLM_PRESET_RECIPES.items():
        recipe = LANGUAGE_MODEL_RECIPES[name]
        optimizer, scheduler, epochs = FastTrainingSetup.get_optimizer_lr_scheduler_epoch(setup, model, preset)
        assert epochs == 1 and optimizer.param_groups[0]["betas"] == recipe["betas"]
        assert optimizer.param_groups[0]["lr"] == 0.0  # warmup starts at zero
        for _ in range(999):
            optimizer.step()
            scheduler.step()
        assert optimizer.param_groups[0]["lr"] == pytest.approx(recipe["min_learning_rate"], rel=1e-3)
        decay = [group["weight_decay"] for group in optimizer.param_groups]
        assert decay[0] == recipe["weight_decay"] and len(decay) == (2 if name == "pythia" else 1)
    with pytest.raises(NotImplementedError):
        FastTrainingSetup.get_optimizer_lr_scheduler_epoch(setup, model, 3)


def test_ml_setup_preset_trains_one_step(tmp_path):
    from py_src.language_model.pile import PileTokenDataset
    from py_src.ml_setup.mdlm import _evaluation_step, _train_step, mdlm14m_tinystories
    from py_src.ml_setup_dataset import DatasetSetup

    root = corpus(tmp_path)
    data = PileTokenDataset(root, partitions="A", sequence_length=8)
    setup = mdlm14m_tinystories(override_dataset=DatasetSetup(DatasetType.tinystories, data, data))
    assert setup.model_type == ModelType.mdlm_14m and setup.default_batch_size == 16
    batch = {key: torch.stack([data[i][key] for i in range(4)]) for key in ("input_ids", "labels")}
    optimizer = torch.optim.AdamW(setup.model.parameters(), lr=1e-3)
    train = _train_step(0, batch, setup.model, optimizer, None, None)
    first, second = (_evaluation_step(5, batch, setup.model, None) for _ in range(2))
    assert train.optimizer_was_run and math.isfinite(train.loss)
    assert first.loss == second.loss and first.correct_count == second.correct_count
    assert 0 <= first.correct_count <= first.accuracy_count == second.accuracy_count
    assert first.sample_count == int(batch["labels"].ne(-100).sum())
    assert getattr(setup.adapter, "supports_torch_compile", False)
    # Re-initialization restores NeoX's init (small_init std), not PyTorch's N(0, 1).
    with torch.no_grad():
        setup.model.model.gpt_neox.embed_in.weight.fill_(3.0)
    setup.reinitialize_model_fn(setup.model)
    std = math.sqrt(2.0 / (5 * setup.model.model.config.hidden_size))
    assert setup.model.model.gpt_neox.embed_in.weight.std().item() == pytest.approx(std, rel=0.01)


def test_engine_accuracy_uses_accuracy_count():
    from py_src.engine import TrainResult, ValResult

    for result in (TrainResult(total_count=100, total_correct=5, total_accuracy_count=20),
                   ValResult(total_count=100, total_correct=5, total_accuracy_count=20)):
        assert result.accuracy == 0.25
    assert TrainResult(total_count=100, total_correct=5).accuracy == 0.05


def test_misalignment_runs_both_directions_with_fixed_evaluation_masks(tmp_path):
    root = corpus(tmp_path)
    config = tmp_path / "tiny.json"
    tiny_mdlm_config(config)
    output = tmp_path / "run"
    run(root, config, output, extra=("--low-mask-rate", "0.5"))
    summary = json.loads((output / "summary.json").read_text())
    info = json.loads((output / "info.json").read_text())
    assert summary["model"] == info["model"] == "mdlm_14m"
    assert info["identity"]["recipe"] == "smdm" and info["identity"]["mask_token_id"] == MASK
    assert info["optimizer"]["learning_rate"] == 2e-4 and info["optimizer"]["weight_decay_scope"] == "all"
    first = read_csv(output / "optimization_a_as_train_b_as_val.csv")
    second = read_csv(output / "optimization_b_as_train_a_as_val.csv")
    assert info["identity"]["low_mask_rate"] == 0.5
    for row in first + second:
        for key in ("train_accuracy", "val_accuracy", "low_rate_train_accuracy", "low_rate_val_accuracy"):
            assert 0 <= float(row[key]) <= 1
        assert float(row["low_mask_rate"]) == 0.5
        assert float(row["low_rate_accuracy_gap"]) == pytest.approx(
            abs(float(row["low_rate_train_accuracy"]) - float(row["low_rate_val_accuracy"])))
    assert first[0]["low_rate_train_accuracy"] == second[0]["low_rate_val_accuracy"]
    assert set(summary["final_low_rate_accuracy_gap"]) == set(mp.DIRECTIONS)
    # Same initial weights and the same masking per evaluation position:
    # step 0 scores A and B identically in both orientations.
    assert first[0]["loss_a"] == second[0]["loss_b"] and first[0]["loss_b"] == second[0]["loss_a"]
    assert first[0]["train_accuracy"] == second[0]["val_accuracy"]
    assert first[0]["loss_a"] != first[0]["loss_b"]
    for name in mp.DIRECTIONS:
        assert summary["runs"][name]["complete"]
        assert (output / f"final_{name}.model.pt").exists()


def test_misalignment_resume_matches_uninterrupted(tmp_path):
    root = corpus(tmp_path)
    config = tmp_path / "tiny.json"
    tiny_mdlm_config(config)
    baseline = tmp_path / "baseline"
    run(root, config, baseline, directions="a_as_train_b_as_val")
    resumed = tmp_path / "resumed"
    run(root, config, resumed, max_steps=3, directions="a_as_train_b_as_val")
    run(root, config, resumed, resume=True, directions="a_as_train_b_as_val")
    name = "a_as_train_b_as_val"
    expected, actual = checkpoint(baseline, name), checkpoint(resumed, name)
    assert expected["progress"] == actual["progress"]
    for key, value in expected["model"].items():
        torch.testing.assert_close(value, actual["model"][key], rtol=0, atol=0)
    for row_a, row_b in zip(read_csv(baseline / f"optimization_{name}.csv"),
                            read_csv(resumed / f"optimization_{name}.csv"), strict=True):
        assert {k: v for k, v in row_a.items() if k not in TIMING} == {
            k: v for k, v in row_b.items() if k not in TIMING}


def test_evaluation_masks_do_not_depend_on_world_size(tmp_path):
    root = corpus(tmp_path)
    config = tmp_path / "tiny.json"
    tiny_mdlm_config(config)
    single, parallel = tmp_path / "single", tmp_path / "parallel"
    low = ("--low-mask-rate", "0.5")
    run(root, config, single, max_steps=1, directions="a_as_train_b_as_val", extra=low)
    run(root, config, parallel, world=2, max_steps=1, directions="a_as_train_b_as_val", extra=low)
    first = read_csv(single / "optimization_a_as_train_b_as_val.csv")[0]
    second = read_csv(parallel / "optimization_a_as_train_b_as_val.csv")[0]
    for key in ("loss_a", "loss_b", "train_accuracy", "val_accuracy",
                "low_rate_train_accuracy", "low_rate_val_accuracy",
                "next_token_train_accuracy", "next_token_val_accuracy"):
        assert float(first[key]) == pytest.approx(float(second[key]), rel=1e-5)


def test_mask_token_present_in_data_is_refused(tmp_path):
    root = corpus(tmp_path)
    config = tmp_path / "tiny.json"
    tiny_mdlm_config(config)
    result = subprocess.run(
        [sys.executable, "tool/pythia_pile/misalignment_pythia.py", "--model", "mdlm_14m", "--mask-token-id", "5",
         "--data", str(root), "--output", str(tmp_path / "run"), "--model-config", str(config),
         "--sequence-length", "5", "--cpu", "--precision", "fp32", "--no-compile"],
        cwd=REPO, capture_output=True, text=True, timeout=300, check=False)
    assert result.returncode != 0 and "occurs in" in result.stderr


def test_low_mask_rate_defaults_and_can_be_disabled(tmp_path):
    root = corpus(tmp_path)
    config = tmp_path / "tiny.json"
    tiny_mdlm_config(config)
    default, disabled = tmp_path / "default", tmp_path / "disabled"
    run(root, config, default, max_steps=1, directions="a_as_train_b_as_val")
    run(root, config, disabled, max_steps=1, directions="a_as_train_b_as_val",
        extra=("--low-mask-rate", "0", "--no-next-token-eval"))
    assert json.loads((default / "info.json").read_text())["identity"]["low_mask_rate"] == mp.DEFAULT_LOW_MASK_RATE
    assert "low_mask_rate" not in json.loads((disabled / "info.json").read_text())["identity"]
    assert "low_rate_accuracy_gap" in read_csv(default / "optimization_a_as_train_b_as_val.csv")[0]
    assert "low_rate_accuracy_gap" not in read_csv(disabled / "optimization_a_as_train_b_as_val.csv")[0]
    assert "next_token_accuracy_gap" in read_csv(default / "optimization_a_as_train_b_as_val.csv")[0]
    assert "next_token_accuracy_gap" not in read_csv(disabled / "optimization_a_as_train_b_as_val.csv")[0]
    assert "next_token_eval" not in json.loads((disabled / "info.json").read_text())["identity"]


def test_low_mask_rate_is_refused_for_pythia(tmp_path):
    with pytest.raises(ValueError, match="only used by --model mdlm_14m"):
        mp.train(mp.parser().parse_args(["--data", str(tmp_path), "--output", str(tmp_path / "run"),
                                         "--low-mask-rate", "0.05", "--cpu"]))


@pytest.mark.parametrize("block_size", [1, 3, 4])
def test_block_attention_mask_structure(block_size):
    length = 8
    mask = block_attention_mask(length, block_size)
    block = [i // block_size for i in range(length)]
    for q in range(length):
        for k in range(length):
            assert mask[q, k] == (block[q] == block[k])  # noisy -> noisy, same block
            assert mask[q, length + k] == (block[k] < block[q])  # noisy -> earlier clean blocks
            assert not mask[length + q, k]  # clean never sees noisy
            assert mask[length + q, length + k] == (block[k] <= block[q])  # block-causal clean


@pytest.mark.parametrize("block_size", [1, 3])
def test_block_diffusion_sees_only_its_block_and_earlier_clean_blocks(block_size):
    torch.manual_seed(0)
    model = build_block_diffusion(tiny_mdlm_config(), block_size=block_size, mask_token_id=MASK).eval()
    length = 8
    clean = torch.randint(0, 30, (2, length))
    noisy = clean.clone()
    noisy[:, ::2] = MASK
    valid = torch.ones_like(clean, dtype=torch.bool)
    with torch.no_grad():
        base = model.denoiser_logits(noisy, clean, valid)
        assert base.shape == (2, length, 32)
        for position in range(length):
            start = position // block_size * block_size
            end = start + block_size
            # Clean tokens from the position's own block on are invisible.
            later_clean = clean.clone()
            later_clean[:, start:] = (later_clean[:, start:] + 1) % 30
            torch.testing.assert_close(model.denoiser_logits(noisy, later_clean, valid)[:, position],
                                       base[:, position], rtol=0, atol=0)
            # Noisy tokens of other blocks are invisible.
            other_noisy = noisy.clone()
            other = torch.ones(length, dtype=torch.bool)
            other[start:end] = False
            other_noisy[:, other] = (other_noisy[:, other] + 1) % 30
            torch.testing.assert_close(model.denoiser_logits(other_noisy, clean, valid)[:, position],
                                       base[:, position], rtol=0, atol=0)
            if start > 0:
                earlier = clean.clone()
                earlier[:, start - 1] = (earlier[:, start - 1] + 1) % 30
                assert (model.denoiser_logits(noisy, earlier, valid)[:, position] - base[:, position]).abs().max() > 0


def test_block_size_covering_the_window_is_the_mdlm():
    torch.manual_seed(0)
    mdlm = build_mdlm(tiny_mdlm_config(), mask_token_id=MASK).eval()
    torch.manual_seed(0)
    block = build_block_diffusion(tiny_mdlm_config(), block_size=8, mask_token_id=MASK).eval()
    ids = torch.randint(0, 30, (4, 8))
    labels = ids.clone()
    expected = training_noise(ids.shape, generator=torch.Generator().manual_seed(3), device="cpu")
    actual = training_noise(ids.shape, generator=torch.Generator().manual_seed(3), device="cpu", block_size=8)
    for left, right in zip(expected, actual):
        torch.testing.assert_close(left, right, rtol=0, atol=0)
    with torch.no_grad():
        for left, right in zip(mdlm(ids, labels, expected), block(ids, labels, actual)):
            torch.testing.assert_close(left, right, rtol=0, atol=0)


def test_block_noise_is_constant_within_blocks():
    probability, draw = training_noise((5, 10), generator=torch.Generator().manual_seed(1), device="cpu",
                                       block_size=4)
    assert probability.shape == draw.shape == (5, 10)
    for start in (0, 4, 8):
        block = probability[:, start:start + 4]
        assert (block == block[:, :1]).all()
    # One antithetic stratum per (sequence, block): 15 blocks cover [eps, 1].
    blocks = torch.cat([probability[:, 0], probability[:, 4], probability[:, 8]]).sort().values
    strata = ((blocks - MASKING_EPS) / (1 - MASKING_EPS) * 15).floor().long()
    assert strata.tolist() == list(range(15))
    probability, draw = evaluation_noise(6, 10, seed=1, block_size=4)
    assert probability.shape == (6, 10) and (probability[:, 4:8] == probability[:, 4:5]).all()


def test_fixed_training_mask_rate():
    for block_size in (None, 1, 4):
        probability, draw = training_noise((3, 10), generator=torch.Generator().manual_seed(1), device="cpu",
                                           block_size=block_size, fixed_probability=1.0)
        assert (probability == 1).all() and draw.all()
    probability, draw = training_noise((200, 50), generator=torch.Generator().manual_seed(1), device="cpu",
                                       block_size=5, fixed_probability=0.25)
    assert (probability == 0.25).all() and abs(draw.float().mean().item() - 0.25) < 0.01


def test_fully_masked_block_size_one_is_the_mean_next_token_loss():
    torch.manual_seed(0)
    model = build_block_diffusion(tiny_mdlm_config(), block_size=1, mask_token_id=MASK).eval()
    ids = torch.randint(0, 30, (4, 8))
    noise = training_noise(ids.shape, generator=None, device="cpu", block_size=1, fixed_probability=1.0)
    with torch.no_grad():
        loss, correct, scored = model(ids, ids, noise)
        logits = model.denoiser_logits(torch.full_like(ids, MASK), ids, torch.ones_like(ids, dtype=torch.bool))
        logits = logits.float().masked_fill(model.mask_column, float("-inf"))
    assert int(scored) == ids.numel()
    torch.testing.assert_close(loss, F.cross_entropy(logits.reshape(-1, logits.shape[-1]).float(), ids.reshape(-1),
                                                     reduction="sum"))


@pytest.mark.parametrize("block_size", [None, 1, 4])
def test_next_token_noise_masks_the_rest_of_the_block(block_size):
    probability, draw, scored = next_token_noise(50, 12, seed=5, block_size=block_size)
    assert (probability == 1).all()
    assert (scored.sum(dim=1) == 1).all() and not scored[:, 0].any()
    position = scored.float().argmax(dim=1)
    block = block_size or 12
    for row in range(50):
        i = int(position[row])
        expected = [j >= i and j // block == i // block for j in range(12)]
        assert draw[row].tolist() == expected


def test_next_token_prediction_uses_only_the_left_context():
    torch.manual_seed(0)
    for model in (build_mdlm(tiny_mdlm_config(), mask_token_id=MASK).eval(),
                  build_block_diffusion(tiny_mdlm_config(), block_size=1, mask_token_id=MASK).eval(),
                  build_block_diffusion(tiny_mdlm_config(), block_size=3, mask_token_id=MASK).eval()):
        ids = torch.randint(0, 30, (6, 8))
        noise = next_token_noise(6, 8, seed=2, block_size=getattr(model, "block_size", None))
        position = noise[2].float().argmax(dim=1)
        changed = ids.clone()
        for row in range(6):
            changed[row, position[row]:] = (changed[row, position[row]:] + 1) % 30
        with torch.no_grad():
            loss, correct, scored = model(ids, ids, noise)
            assert int(scored) == 6
            # Changing the scored token and everything after it changes only the target.
            rows = torch.arange(6)
            valid = torch.ones_like(ids, dtype=torch.bool)
            noisy = torch.where(noise[1], torch.full_like(ids, MASK), ids)
            noisy_changed = torch.where(noise[1], torch.full_like(ids, MASK), changed)
            torch.testing.assert_close(model.denoiser_logits(noisy, ids, valid)[rows, position],
                                       model.denoiser_logits(noisy_changed, changed, valid)[rows, position],
                                       rtol=0, atol=0)


def test_misalignment_with_block_diffusion(tmp_path):
    root = corpus(tmp_path)
    config = tmp_path / "tiny.json"
    tiny_mdlm_config(config)
    output = tmp_path / "run"
    run(root, config, output, extra=("--block-size", "2", "--low-mask-rate", "0.5"))
    info = json.loads((output / "info.json").read_text())
    assert info["identity"]["block_size"] == 2 and info["identity"]["next_token_eval"] is True
    summary = json.loads((output / "summary.json").read_text())
    assert set(summary["final_next_token_accuracy_gap"]) == set(mp.DIRECTIONS)
    first = read_csv(output / "optimization_a_as_train_b_as_val.csv")
    second = read_csv(output / "optimization_b_as_train_a_as_val.csv")
    for row in first + second:
        for key in ("train_accuracy", "val_accuracy", "next_token_train_accuracy", "next_token_val_accuracy"):
            assert 0 <= float(row[key]) <= 1
    assert first[0]["next_token_train_accuracy"] == second[0]["next_token_val_accuracy"]
    assert first[0]["loss_a"] == second[0]["loss_b"]


def test_misalignment_with_autoregressive_block_diffusion(tmp_path):
    root = corpus(tmp_path)
    config = tmp_path / "tiny.json"
    tiny_mdlm_config(config)
    output = tmp_path / "run"
    run(root, config, output, extra=("--block-size", "1", "--training-mask-rate", "1"))
    identity = json.loads((output / "info.json").read_text())["identity"]
    assert identity["training_mask_rate"] == 1 and "fixed p = 1" in identity["objective_loss"]
    with pytest.raises(ValueError, match="training-mask-rate must be"):
        mp.train(mp.parser().parse_args(["--data", str(root), "--output", str(tmp_path / "bad"), "--cpu",
                                         "--model", "mdlm_14m", "--training-mask-rate", "0"]))


def test_block_size_and_next_token_eval_are_refused_for_pythia(tmp_path):
    for flag in (["--block-size", "4"], ["--next-token-eval"], ["--training-mask-rate", "1"]):
        with pytest.raises(ValueError, match="only used by --model mdlm_14m"):
            mp.train(mp.parser().parse_args(["--data", str(tmp_path), "--output", str(tmp_path / "run"),
                                             "--cpu", *flag]))
