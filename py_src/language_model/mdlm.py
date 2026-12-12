"""Masked diffusion language model (MDLM) on the Pythia-14M backbone.

The network is the randomly initialized GPT-NeoX of ``pythia.build_pythia``
(same modules, parameter names and NeoX initialization, so one seed gives the
same initial weights as the autoregressive Pythia run) with two changes, the
ones Nie et al. (SMDM, ICLR 2025) list between their ARM and MDM:

* self-attention is bidirectional; only padding keys of a short final window
  are hidden;
* one vocabulary slot is the absorbing ``[MASK]`` state. The Pythia tokenizer
  has 50277 tokens padded to 50304 rows, so id 50277 is free and no parameter
  is added.

There is no timestep input (MDLM ``time_conditioning: False``; SMDM and
RADD show it is unnecessary for absorbing-state diffusion) and no dropout
(Pythia-14M has none; MDLM's DiT uses 0.1).

Objective (MDLM/SMDM/LLaDA continuous-time ELBO, linear schedule): draw a
masking probability p ~ U[eps, 1] per sequence (eps = 1e-3), mask every real
token independently with probability p, and score

    loss = sum_masked -log p_theta(x_i | x_t) / p   / (number of real tokens).

This is the SMDM/LLaDA estimator ``CE[mask] / p_mask`` normalized by all
positions; its expectation bounds the per-token NLL. The ``[MASK]`` logit is
removed (MDLM's SUBS parameterization), and unmasked tokens are carried over,
so they contribute no loss. Training draws p with MDLM's antithetic
(stratified) sampler over the micro-batch. Accuracy is the top-1 accuracy of
the masked positions only.

Block diffusion (BD3-LM, Arriola et al., ICLR 2025) interpolates between
this model and an autoregressive one: the window is cut into blocks of
``block_size`` tokens, every block gets its own masking probability, and a
block is denoised from its own noisy tokens plus the clean tokens of all
earlier blocks. ``block_size`` 1 predicts each token from its clean prefix
(next-token prediction); ``block_size`` >= the window length is exactly the
MDLM above.

References: Sahoo et al., NeurIPS 2024 (github.com/kuleshov-group/mdlm);
Nie et al., ICLR 2025 (github.com/ML-GSAI/SMDM); Nie et al., LLaDA, 2025;
Arriola et al., ICLR 2025 (github.com/kuleshov-group/bd3lms).
"""

from __future__ import annotations

import torch
from torch import nn

from .pythia import build_pythia

# First padded slot after the 50277 tokens of the Pythia (GPT-NeoX) tokenizer.
PYTHIA_MASK_TOKEN_ID = 50277
# Lower bound of the masking probability (MDLM ``sampling_eps``, SMDM ``eps``).
MASKING_EPS = 1e-3


def sample_masking_probability(count, *, eps=MASKING_EPS, device=None, generator=None):
    """MDLM's antithetic sampler: one uniform per stratum, then onto [eps, 1]."""
    uniform = torch.rand(count, device=device, generator=generator)
    offsets = torch.arange(count, device=device, dtype=uniform.dtype) / count
    stratified = (uniform / count + offsets) % 1
    return (1 - eps) * stratified + eps


def block_count(sequence_length, block_size):
    """Blocks per window; 1 (plain MDLM) when ``block_size`` is None or covers the window."""
    if block_size is None or block_size >= sequence_length:
        return 1
    return -(-sequence_length // block_size)


def _per_token(probability, sequence_length, block_size, blocks):
    """(sequences * blocks,) block probabilities -> (sequences, length) per token."""
    return probability.view(-1, blocks).repeat_interleave(block_size, dim=1)[:, :sequence_length]


def training_noise(shape, *, generator, device, eps=MASKING_EPS, block_size=None, fixed_probability=None):
    """(p, mask draw) for one micro-batch from a dedicated generator.

    p has one entry per sequence for the MDLM and one per token (constant
    within a block) for block diffusion. With a single block the generator is
    consumed exactly as for the MDLM. ``fixed_probability`` replaces p ~ U[eps, 1]
    by a constant; 1 masks every token (block size 1: next-token prediction
    from the clean left context at every position, weight 1, as for an
    autoregressive model).
    """
    blocks = block_count(shape[1], block_size)
    if fixed_probability is None:
        probability = sample_masking_probability(shape[0] * blocks, eps=eps, device=device, generator=generator)
    else:
        probability = torch.full((shape[0] * blocks,), float(fixed_probability), device=device)
    if blocks > 1:
        probability = _per_token(probability, shape[1], block_size, blocks)
    draw = torch.rand(shape, device=device, generator=generator) < (
        probability if blocks > 1 else probability[:, None])
    return probability, draw


def evaluation_noise(count, sequence_length, *, seed, eps=MASKING_EPS, block_size=None):
    """Fixed (p, mask draw) per evaluation position, on the CPU.

    Position i of every evaluation set gets draw i, so the two partitions are
    scored under the same masking. p is stratified over ``count`` positions
    (over ``count * blocks`` blocks for block diffusion) and then permuted, so
    any prefix is still spread over [eps, 1].
    """
    blocks = block_count(sequence_length, block_size)
    generator = torch.Generator().manual_seed(int(seed))
    probability = sample_masking_probability(count * blocks, eps=eps, generator=generator)
    probability = probability[torch.randperm(count * blocks, generator=generator)]
    if blocks > 1:
        probability = _per_token(probability, sequence_length, block_size, blocks)
    draw = torch.rand(count, sequence_length, generator=generator) < (
        probability if blocks > 1 else probability[:, None])
    return probability, draw


def next_token_noise(count, sequence_length, *, seed, block_size=None):
    """Fixed next-token evaluation: (p = 1, mask draw, scored position) per sequence.

    Each sequence gets one position i in [1, length). Token i and every later
    token of its block are masked (for the MDLM: every token from i on), so
    the model predicts token i from its clean left context only, as an
    autoregressive model does. Only position i is scored.
    """
    generator = torch.Generator().manual_seed(int(seed))
    position = torch.randint(1, sequence_length, (count,), generator=generator)
    index = torch.arange(sequence_length)
    block = block_size if block_count(sequence_length, block_size) > 1 else sequence_length
    draw = (index[None] >= position[:, None]) & (index[None] // block == position[:, None] // block)
    return torch.ones(count), draw, index[None] == position[:, None]


class MaskedDiffusionLanguageModel(nn.Module):
    """Bidirectional GPT-NeoX denoiser with the masked-diffusion ELBO loss.

    ``forward(input_ids, labels)`` follows ``CausalLanguageModel``'s call
    shape on the same packed windows: ``input_ids`` is the clean sequence and
    ``labels`` (the next-token targets) only marks real positions
    (``labels != -100``). It returns the weighted NLL sum, the number of
    correctly predicted masked tokens and the number of masked tokens.
    """

    def __init__(self, model, *, mask_token_id=PYTHIA_MASK_TOKEN_ID, eps=MASKING_EPS):
        super().__init__()
        vocabulary = model.config.vocab_size
        if not 0 <= mask_token_id < vocabulary:
            raise ValueError(f"mask token {mask_token_id} is outside the vocabulary of {vocabulary}")
        if not 0 < eps < 1:
            raise ValueError("eps must be in (0, 1)")
        self.model = model
        self.mask_token_id = int(mask_token_id)
        self.eps = float(eps)
        for layer in model.gpt_neox.layers:
            # HF's SDPA path reads this flag; with an explicit mask it is
            # unused, but it keeps any mask-free call bidirectional too.
            layer.attention.is_causal = False
        column = torch.zeros(vocabulary, dtype=torch.bool)
        column[self.mask_token_id] = True
        self.register_buffer("mask_column", column, persistent=False)

    def backbone_logits(self, input_ids, attention_mask, positions=None, outputs=None):
        """Logits for a boolean (batch, 1, query, key) mask; True = attend.

        ``positions`` (1, length) defaults to 0..length-1; only the first
        ``outputs`` positions (default all) go through the output head.
        """
        neox = self.model.gpt_neox
        hidden = neox.emb_dropout(neox.embed_in(input_ids))
        if positions is None:
            positions = torch.arange(input_ids.shape[1], device=input_ids.device)[None]
        position_embeddings = neox.rotary_emb(hidden, position_ids=positions)
        if self.model.config._attn_implementation == "eager":
            # Eager attention adds the mask to the scores.
            attention_mask = torch.zeros(attention_mask.shape, dtype=hidden.dtype, device=hidden.device).masked_fill(
                ~attention_mask, torch.finfo(hidden.dtype).min)
        for layer in neox.layers:
            hidden = layer(hidden, attention_mask=attention_mask, position_ids=positions,
                           position_embeddings=position_embeddings)
            # transformers < 5.x returns a tuple, newer versions the tensor.
            hidden = hidden[0] if isinstance(hidden, tuple) else hidden
        if outputs is not None:
            hidden = hidden[:, :outputs]
        return self.model.get_output_embeddings()(neox.final_layer_norm(hidden))

    def logits(self, input_ids, valid):
        # Hide padding keys. A row with no real token (sampler padding) keeps
        # all keys so the softmax stays finite; it carries no loss.
        keys = valid | ~valid.any(dim=1, keepdim=True)
        return self.backbone_logits(input_ids, keys[:, None, None, :])

    def denoiser_logits(self, noisy, clean, valid):
        """Logits for every position of ``noisy``; the MDLM sees only ``noisy``."""
        return self.logits(noisy, valid)

    def forward(self, input_ids, labels, noise=None):
        valid = labels.ne(-100)
        if noise is None:
            # Global RNG; callers that must resume exactly pass ``noise`` from
            # their own generator (see ``training_noise``).
            probability = sample_masking_probability(input_ids.shape[0], eps=self.eps, device=input_ids.device)
            draw = torch.rand(input_ids.shape, device=input_ids.device) < probability[:, None]
            noise = (probability, draw)
        # Optional third entry: the positions to score (default: all masked).
        probability, draw = noise[0], noise[1]
        masked = draw & valid
        noisy = torch.where(masked, torch.full_like(input_ids, self.mask_token_id), input_ids)
        if len(noise) > 2:
            masked = masked & noise[2]
        logits = self.denoiser_logits(noisy, input_ids, valid).float().masked_fill(self.mask_column, float("-inf"))
        # Per-token cross-entropy. F.cross_entropy(reduction="none") is avoided:
        # torch 2.7's fake-tensor rule returns a scalar for it under
        # inference_mode with dynamic shapes, which breaks torch.compile.
        nll = logits.logsumexp(dim=-1) - logits.gather(-1, input_ids[..., None]).squeeze(-1)
        if probability.dim() == 1:
            probability = probability[:, None]
        weight = masked.to(nll.dtype) / probability.to(nll.dtype)
        loss_sum = (nll * weight).sum()
        correct = ((logits.detach().argmax(dim=-1) == input_ids) & masked).sum()
        return loss_sum, correct, masked.sum()


def block_attention_mask(sequence_length, block_size, device=None):
    """(2L, 2L) mask over [noisy | clean] copies of a window; True = attend.

    A noisy token sees the noisy tokens of its own block and the clean tokens
    of earlier blocks; a clean token sees the clean tokens of its own and
    earlier blocks (BD3-LM's vectorized training mask).
    """
    block = torch.arange(sequence_length, device=device) // block_size
    query, key = block[:, None], block[None, :]
    top = torch.cat((query == key, key < query), dim=1)
    bottom = torch.cat((torch.zeros_like(top[:, :sequence_length]), key <= query), dim=1)
    return torch.cat((top, bottom), dim=0)


class BlockDiffusionLanguageModel(MaskedDiffusionLanguageModel):
    """BD3-LM denoiser: MDLM within blocks, autoregressive across blocks.

    Training and evaluation run the noisy window and the clean window side by
    side (2L tokens, both with positions 0..L-1) under ``block_attention_mask``
    and score the noisy half. ``noise`` must carry per-token probabilities
    (``training_noise(..., block_size=...)``). Windows no longer than one block
    take the MDLM path unchanged.
    """

    def __init__(self, model, *, block_size, mask_token_id=PYTHIA_MASK_TOKEN_ID, eps=MASKING_EPS):
        super().__init__(model, mask_token_id=mask_token_id, eps=eps)
        if block_size < 1:
            raise ValueError("block_size must be positive")
        self.block_size = int(block_size)

    def forward(self, input_ids, labels, noise=None):
        if noise is None:
            noise = training_noise(input_ids.shape, generator=None, device=input_ids.device, eps=self.eps,
                                   block_size=self.block_size)
        return super().forward(input_ids, labels, noise)

    def denoiser_logits(self, noisy, clean, valid):
        length = noisy.shape[1]
        if block_count(length, self.block_size) == 1:
            return self.logits(noisy, valid)
        keys = valid | ~valid.any(dim=1, keepdim=True)
        keys = torch.cat((keys, keys), dim=1)
        structure = block_attention_mask(length, self.block_size, device=noisy.device)
        # Every query keeps itself, so padded queries still have a finite softmax.
        diagonal = torch.eye(2 * length, dtype=torch.bool, device=noisy.device)
        attention = (structure[None] & keys[:, None, :]) | diagonal[None]
        positions = torch.arange(length, device=noisy.device).repeat(2)[None]
        return self.backbone_logits(torch.cat((noisy, clean), dim=1), attention[:, None], positions=positions,
                                    outputs=length)


def build_mdlm(config=None, *, attention="sdpa", mask_token_id=PYTHIA_MASK_TOKEN_ID, eps=MASKING_EPS):
    """Pythia-14M architecture and initialization as a masked diffusion LM."""
    return MaskedDiffusionLanguageModel(build_pythia(config, attention=attention).model,
                                        mask_token_id=mask_token_id, eps=eps)


def build_block_diffusion(config=None, *, block_size, attention="sdpa", mask_token_id=PYTHIA_MASK_TOKEN_ID,
                          eps=MASKING_EPS):
    """Pythia-14M architecture and initialization as a block diffusion LM."""
    return BlockDiffusionLanguageModel(build_pythia(config, attention=attention).model, block_size=block_size,
                                       mask_token_id=mask_token_id, eps=eps)


__all__ = [
    "MASKING_EPS", "PYTHIA_MASK_TOKEN_ID", "BlockDiffusionLanguageModel", "MaskedDiffusionLanguageModel",
    "block_attention_mask", "block_count", "build_block_diffusion", "build_mdlm", "evaluation_noise",
    "next_token_noise", "sample_masking_probability", "training_noise",
]
