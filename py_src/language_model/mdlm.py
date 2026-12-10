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

References: Sahoo et al., NeurIPS 2024 (github.com/kuleshov-group/mdlm);
Nie et al., ICLR 2025 (github.com/ML-GSAI/SMDM); Nie et al., LLaDA, 2025.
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


def training_noise(shape, *, generator, device, eps=MASKING_EPS):
    """(p, mask draw) for one micro-batch from a dedicated generator."""
    probability = sample_masking_probability(shape[0], eps=eps, device=device, generator=generator)
    draw = torch.rand(shape, device=device, generator=generator) < probability[:, None]
    return probability, draw


def evaluation_noise(count, sequence_length, *, seed, eps=MASKING_EPS):
    """Fixed (p, mask draw) per evaluation position, on the CPU.

    Position i of every evaluation set gets draw i, so the two partitions are
    scored under the same masking. p is stratified over ``count`` positions
    and then permuted, so any prefix is still spread over [eps, 1].
    """
    generator = torch.Generator().manual_seed(int(seed))
    probability = sample_masking_probability(count, eps=eps, generator=generator)
    probability = probability[torch.randperm(count, generator=generator)]
    draw = torch.rand(count, sequence_length, generator=generator) < probability[:, None]
    return probability, draw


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

    def backbone_logits(self, input_ids, attention_mask):
        """Logits for a boolean (batch, 1, query, key) mask; True = attend."""
        neox = self.model.gpt_neox
        hidden = neox.emb_dropout(neox.embed_in(input_ids))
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
        return self.model.get_output_embeddings()(neox.final_layer_norm(hidden))

    def logits(self, input_ids, valid):
        # Hide padding keys. A row with no real token (sampler padding) keeps
        # all keys so the softmax stays finite; it carries no loss.
        keys = valid | ~valid.any(dim=1, keepdim=True)
        return self.backbone_logits(input_ids, keys[:, None, None, :])

    def forward(self, input_ids, labels, noise=None):
        valid = labels.ne(-100)
        if noise is None:
            # Global RNG; callers that must resume exactly pass ``noise`` from
            # their own generator (see ``training_noise``).
            probability = sample_masking_probability(input_ids.shape[0], eps=self.eps, device=input_ids.device)
            draw = torch.rand(input_ids.shape, device=input_ids.device) < probability[:, None]
        else:
            probability, draw = noise
        masked = draw & valid
        noisy = torch.where(masked, torch.full_like(input_ids, self.mask_token_id), input_ids)
        logits = self.logits(noisy, valid).float().masked_fill(self.mask_column, float("-inf"))
        # Per-token cross-entropy. F.cross_entropy(reduction="none") is avoided:
        # torch 2.7's fake-tensor rule returns a scalar for it under
        # inference_mode with dynamic shapes, which breaks torch.compile.
        nll = logits.logsumexp(dim=-1) - logits.gather(-1, input_ids[..., None]).squeeze(-1)
        weight = masked.to(nll.dtype) / probability[:, None].to(nll.dtype)
        loss_sum = (nll * weight).sum()
        correct = ((logits.detach().argmax(dim=-1) == input_ids) & masked).sum()
        return loss_sum, correct, masked.sum()


def build_mdlm(config=None, *, attention="sdpa", mask_token_id=PYTHIA_MASK_TOKEN_ID, eps=MASKING_EPS):
    """Pythia-14M architecture and initialization as a masked diffusion LM."""
    return MaskedDiffusionLanguageModel(build_pythia(config, attention=attention).model,
                                        mask_token_id=mask_token_id, eps=eps)


__all__ = [
    "MASKING_EPS", "PYTHIA_MASK_TOKEN_ID", "MaskedDiffusionLanguageModel", "build_mdlm",
    "evaluation_noise", "sample_masking_probability", "training_noise",
]
