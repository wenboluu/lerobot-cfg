#!/usr/bin/env python

# Copyright 2025 Physical Intelligence and The HuggingFace Inc. team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import builtins
import logging
import math
import os
from collections import deque
from pathlib import Path
from typing import TYPE_CHECKING, Literal, TypedDict

import torch
import torch.nn.functional as F  # noqa: N812
from torch import Tensor, nn
from typing_extensions import Unpack

from lerobot.utils.import_utils import _transformers_available

# Conditional import for type checking and lazy loading
if TYPE_CHECKING or _transformers_available:
    from transformers.models.auto import CONFIG_MAPPING
    from transformers.models.gemma import modeling_gemma
    from transformers.models.gemma.modeling_gemma import GemmaForCausalLM
    from transformers.models.paligemma.modeling_paligemma import PaliGemmaForConditionalGeneration
else:
    CONFIG_MAPPING = None
    modeling_gemma = None
    GemmaForCausalLM = None
    PaliGemmaForConditionalGeneration = None

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.pi05.configuration_pi05 import DEFAULT_IMAGE_SIZE, PI05Config
from lerobot.policies.pretrained import PreTrainedPolicy, T
from lerobot.policies.rtc.modeling_rtc import RTCProcessor
from lerobot.utils.constants import (
    ACTION,
    OBS_LANGUAGE_ATTENTION_MASK,
    OBS_LANGUAGE_TOKENS,
    OPENPI_ATTENTION_MASK_VALUE,
)

# PaliGemma token ids for ", State" + ":" (i.e. the 3-token marker ", ▁State" + ":")
# used to split prompt (task) vs state in the language sequence.
PI05_STATE_MARKER_TOKEN_IDS = (235269, 3040, 235292)

# Meta-prompts handling (see docstring below):
# - "Task: ..." = prompt (task description only).
# - "State: " + state digits + "; \nAction: " = state block. So the literals "State: "
#   and "; \nAction: " are currently part of the state segment and are masked/unmasked
#   together with the state values. Best practice: keep this two-way split (prompt vs state
#   block) so structure is consistent; optionally a future extension could treat
#   "State: " and "Action: " as a never-masked structure segment for finer CFG control.


def _find_prompt_state_lengths_from_tokens(
    tokens: Tensor, masks: Tensor
) -> tuple[Tensor, Tensor]:
    """Find per-sample prompt/state lengths from token ids.

    Searches for the 3-token subsequence PI05_STATE_MARKER_TOKEN_IDS (", ▁State" + ":")
    independently for each row. The *state* segment includes the literal "State: ", the
    state value tokens, and "; \\nAction: " (everything from the marker to end of valid).

    Args:
        tokens: [B, L] token ids
        masks: [B, L] bool, True where valid

    Returns:
        prompt_lens: [B], number of language tokens before "State: " (exclusive)
        state_lens: [B], number of language tokens from "State: " to end of valid sequence
            (includes "State: ", state values, and "; \\nAction: ")
    """
    t0, t1, t2 = PI05_STATE_MARKER_TOKEN_IDS
    bsize, seqlen = tokens.shape
    valid_lens = masks.to(dtype=torch.long).sum(dim=1)

    if seqlen < 3:
        # No marker possible; treat all valid tokens as state.
        return torch.zeros(bsize, dtype=torch.long, device=tokens.device), valid_lens

    valid_triplets = masks[:, :-2] & masks[:, 1:-1] & masks[:, 2:]
    marker_matches = (
        (tokens[:, :-2] == t0)
        & (tokens[:, 1:-1] == t1)
        & (tokens[:, 2:] == t2)
        & valid_triplets
    )

    has_marker = marker_matches.any(dim=1)
    first_marker_idx = marker_matches.to(dtype=torch.long).argmax(dim=1)

    # If marker not found: treat full valid sequence as prompt and zero state length.
    prompt_lens = torch.where(has_marker, first_marker_idx, valid_lens)
    state_lens = torch.where(has_marker, valid_lens - first_marker_idx, torch.zeros_like(valid_lens))
    return prompt_lens, state_lens


# 8-way CFG over the power set of {state, vision, prompt}. Branches are ordered
# from most-conditioned to least-conditioned; indices here are referenced by the
# Shapley weight matrix below.
CFG_BRANCH_SPECS: tuple[tuple[str, tuple[bool, bool, bool], str], ...] = (
    ("v_svp", (True, True, True), "state+vision+prompt"),   # 0
    ("v_sv",  (True, True, False), "state+vision"),         # 1
    ("v_sp",  (True, False, True), "state+prompt"),         # 2
    ("v_vp",  (False, True, True), "vision+prompt"),        # 3
    ("v_s",   (True, False, False), "state"),               # 4
    ("v_v",   (False, True, False), "vision"),              # 5
    ("v_p",   (False, False, True), "prompt"),              # 6
    ("v_o",   (False, False, False), "unconditional"),      # 7
)
CFG_NUM_BRANCHES = len(CFG_BRANCH_SPECS)


# Shapley weights for attributing velocity-prediction contribution to each modality.
# For n=3 modalities, weight of a marginal (v_{S∪M} − v_S) is |S|!(n−|S|−1)!/n! —
# i.e. 1/3 when |S|∈{0,2} and 1/6 when |S|=1. Summing across all 6 orderings gives
# the Shapley value for modality M as a fixed linear combination of the 8 branches.
#
# Rows correspond to (state, vision, prompt); columns match CFG_BRANCH_SPECS order:
#   [v_svp, v_sv, v_sp, v_vp, v_s, v_v, v_p, v_o]
#
# Efficiency: v_o + φ_state + φ_vision + φ_prompt == v_svp (verified by summing cols).
_SHAPLEY_PHI_WEIGHTS: tuple[tuple[float, ...], ...] = (
    (1 / 3, 1 / 6, 1 / 6, -1 / 3, 1 / 3, -1 / 6, -1 / 6, -1 / 3),  # φ_state
    (1 / 3, 1 / 6, -1 / 3, 1 / 6, -1 / 6, 1 / 3, -1 / 6, -1 / 3),  # φ_vision
    (1 / 3, -1 / 3, 1 / 6, 1 / 6, -1 / 6, -1 / 6, 1 / 3, -1 / 3),  # φ_prompt
)


def _build_cfg_branch_drop_prefix_masks(
    prefix_len: int, prefix_lang_start: int, prompt_lens: Tensor
) -> Tensor:
    """Return per-branch prefix key drop masks for 8-way CFG.

    Args:
        prefix_len: total prefix length (vision + language slots).
        prefix_lang_start: index where language tokens begin in the prefix.
        prompt_lens: [B] number of prompt tokens before the "State: " marker.

    Returns:
        Tensor[B, CFG_NUM_BRANCHES, prefix_len] where True means the branch must not
        attend to that prefix key.
    """
    batch_size = prompt_lens.shape[0]
    device = prompt_lens.device
    key_pos = torch.arange(prefix_len, device=device)[None, :]
    prompt_end = prefix_lang_start + prompt_lens

    prompt_key_mask = (key_pos >= prefix_lang_start) & (key_pos < prompt_end[:, None])
    vision_key_mask = (key_pos < prefix_lang_start).expand(batch_size, -1)
    state_key_mask = key_pos >= prompt_end[:, None]
    modality_masks = (state_key_mask, vision_key_mask, prompt_key_mask)

    drop_masks = []
    for _, keep_modalities, _ in CFG_BRANCH_SPECS:
        drop = torch.zeros((batch_size, prefix_len), dtype=torch.bool, device=device)
        for keep, mask in zip(keep_modalities, modality_masks, strict=True):
            if not keep:
                drop |= mask
        drop_masks.append(drop)
    return torch.stack(drop_masks, dim=1)


def _shapley_phi(v_all: Tensor) -> Tensor:
    """Compute per-modality Shapley velocity contributions.

    Args:
        v_all: [B, CFG_NUM_BRANCHES, chunk_size, action_dim] branch velocities.

    Returns:
        phi: [B, 3, chunk_size, action_dim] Shapley contributions for
             (state, vision, prompt) in that order.
    """
    # Build weight matrix on v_all's device/dtype once per call (tiny).
    w = torch.tensor(_SHAPLEY_PHI_WEIGHTS, dtype=v_all.dtype, device=v_all.device)
    # einsum: [modality, branch] x [B, branch, T, D] -> [B, modality, T, D]
    return torch.einsum("mi,bitd->bmtd", w, v_all)


class ActionSelectKwargs(TypedDict, total=False):
    inference_delay: int | None
    prev_chunk_left_over: Tensor | None
    execution_horizon: int | None
    guidance_scale_vision: float | None
    guidance_scale_prompt: float | None
    guidance_scale_state: float | None


def get_safe_dtype(target_dtype, device_type):
    """Get a safe dtype for the given device type."""
    if device_type == "mps" and target_dtype == torch.float64:
        return torch.float32
    if device_type == "cpu":
        # CPU doesn't support bfloat16, use float32 instead
        if target_dtype == torch.bfloat16:
            return torch.float32
        if target_dtype == torch.float64:
            return torch.float64
    return target_dtype


def create_sinusoidal_pos_embedding(  # see openpi `create_sinusoidal_pos_embedding` (exact copy)
    time: torch.Tensor, dimension: int, min_period: float, max_period: float, device="cpu"
) -> Tensor:
    """Computes sine-cosine positional embedding vectors for scalar positions."""
    if dimension % 2 != 0:
        raise ValueError(f"dimension ({dimension}) must be divisible by 2")

    if time.ndim != 1:
        raise ValueError("The time tensor is expected to be of shape `(batch_size, )`.")

    dtype = get_safe_dtype(torch.float64, device.type)
    fraction = torch.linspace(0.0, 1.0, dimension // 2, dtype=dtype, device=device)
    period = min_period * (max_period / min_period) ** fraction

    # Compute the outer product
    scaling_factor = 1.0 / period * 2 * math.pi
    sin_input = scaling_factor[None, :] * time[:, None]
    return torch.cat([torch.sin(sin_input), torch.cos(sin_input)], dim=1)


def sample_beta(alpha, beta, bsize, device):  # see openpi `sample_beta` (exact copy)
    alpha_t = torch.as_tensor(alpha, dtype=torch.float32, device=device)
    beta_t = torch.as_tensor(beta, dtype=torch.float32, device=device)
    dist = torch.distributions.Beta(alpha_t, beta_t)
    return dist.sample((bsize,))


def make_att_2d_masks(pad_masks, att_masks):  # see openpi `make_att_2d_masks` (exact copy)
    """Copied from big_vision.

    Tokens can attend to valid inputs tokens which have a cumulative mask_ar
    smaller or equal to theirs. This way `mask_ar` int[B, N] can be used to
    setup several types of attention, for example:

      [[1 1 1 1 1 1]]: pure causal attention.

      [[0 0 0 1 1 1]]: prefix-lm attention. The first 3 tokens can attend between
          themselves and the last 3 tokens have a causal attention. The first
          entry could also be a 1 without changing behaviour.

      [[1 0 1 0 1 0 0 1 0 0]]: causal attention between 4 blocks. Tokens of a
          block can attend all previous blocks and all tokens on the same block.

    Args:
      input_mask: bool[B, N] true if its part of the input, false if padding.
      mask_ar: int32[B, N] mask that's 1 where previous tokens cannot depend on
        it and 0 where it shares the same attention mask as the previous token.
    """
    if att_masks.ndim != 2:
        raise ValueError(att_masks.ndim)
    if pad_masks.ndim != 2:
        raise ValueError(pad_masks.ndim)

    cumsum = torch.cumsum(att_masks, dim=1)
    att_2d_masks = cumsum[:, None, :] <= cumsum[:, :, None]
    pad_2d_masks = pad_masks[:, None, :] * pad_masks[:, :, None]
    return att_2d_masks & pad_2d_masks


def pad_vector(vector, new_dim):
    """Pad the last dimension of a vector to new_dim with zeros.

    Can be (batch_size x sequence_length x features_dimension)
    or (batch_size x features_dimension)
    """
    if vector.shape[-1] >= new_dim:
        return vector
    return F.pad(vector, (0, new_dim - vector.shape[-1]))


def resize_with_pad_torch(  # see openpi `resize_with_pad_torch` (exact copy)
    images: torch.Tensor,
    height: int,
    width: int,
    mode: str = "bilinear",
) -> torch.Tensor:
    """PyTorch version of resize_with_pad. Resizes an image to a target height and width without distortion
    by padding with black. If the image is float32, it must be in the range [-1, 1].

    Args:
        images: Tensor of shape [*b, h, w, c] or [*b, c, h, w]
        height: Target height
        width: Target width
        mode: Interpolation mode ('bilinear', 'nearest', etc.)

    Returns:
        Resized and padded tensor with same shape format as input
    """
    # Check if input is in channels-last format [*b, h, w, c] or channels-first [*b, c, h, w]
    if images.shape[-1] <= 4:  # Assume channels-last format
        channels_last = True
        if images.dim() == 3:
            images = images.unsqueeze(0)  # Add batch dimension
        images = images.permute(0, 3, 1, 2)  # [b, h, w, c] -> [b, c, h, w]
    else:
        channels_last = False
        if images.dim() == 3:
            images = images.unsqueeze(0)  # Add batch dimension

    batch_size, channels, cur_height, cur_width = images.shape

    # Calculate resize ratio
    ratio = max(cur_width / width, cur_height / height)
    resized_height = int(cur_height / ratio)
    resized_width = int(cur_width / ratio)

    # Resize
    resized_images = F.interpolate(
        images,
        size=(resized_height, resized_width),
        mode=mode,
        align_corners=False if mode == "bilinear" else None,
    )

    # Handle dtype-specific clipping
    if images.dtype == torch.uint8:
        resized_images = torch.round(resized_images).clamp(0, 255).to(torch.uint8)
    elif images.dtype == torch.float32:
        resized_images = resized_images.clamp(-1.0, 1.0)
    else:
        raise ValueError(f"Unsupported image dtype: {images.dtype}")

    # Calculate padding
    pad_h0, remainder_h = divmod(height - resized_height, 2)
    pad_h1 = pad_h0 + remainder_h
    pad_w0, remainder_w = divmod(width - resized_width, 2)
    pad_w1 = pad_w0 + remainder_w

    # Pad
    constant_value = 0 if images.dtype == torch.uint8 else -1.0
    padded_images = F.pad(
        resized_images,
        (pad_w0, pad_w1, pad_h0, pad_h1),  # left, right, top, bottom
        mode="constant",
        value=constant_value,
    )

    # Convert back to original format if needed
    if channels_last:
        padded_images = padded_images.permute(0, 2, 3, 1)  # [b, c, h, w] -> [b, h, w, c]

    return padded_images


# Define the complete layer computation function for gradient checkpointing
def compute_layer_complete(
    layer_idx, inputs_embeds, attention_mask, position_ids, adarms_cond, paligemma, gemma_expert
):
    models = [paligemma.language_model, gemma_expert.model]
    query_states = []
    key_states = []
    value_states = []
    gates = []
    for i, hidden_states in enumerate(inputs_embeds):
        if hidden_states.dim() != 3:
            logging.warning(
                "compute_layer_complete: inputs_embeds[%d] ndim=%d shape=%s (expected 3D [B,seq,hidden])",
                i,
                hidden_states.dim(),
                tuple(hidden_states.shape),
            )
        layer = models[i].layers[layer_idx]
        hidden_states, gate = layer.input_layernorm(hidden_states, cond=adarms_cond[i])  # noqa: PLW2901
        gates.append(gate)
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, layer.self_attn.head_dim)
        query_state = layer.self_attn.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        key_state = layer.self_attn.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        value_state = layer.self_attn.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        query_states.append(query_state)
        key_states.append(key_state)
        value_states.append(value_state)
    # Normalize to 4D (B, num_heads, seq, head_dim): some layer/configs may produce 5D
    for i in range(len(query_states)):
        q, k, v = query_states[i], key_states[i], value_states[i]
        if q.dim() == 5 and q.size(1) == 1:
            query_states[i] = q.squeeze(1)
            key_states[i] = k.squeeze(1)
            value_states[i] = v.squeeze(1)
        elif q.dim() != 4:
            logging.warning(
                "compute_layer_complete: query_states[%d] ndim=%d shape=%s (expected 4D)",
                i,
                q.dim(),
                tuple(q.shape),
            )
    if len(query_states) == 2 and query_states[0].dim() != query_states[1].dim():
        raise RuntimeError(
            f"query_states rank mismatch: prefix ndim={query_states[0].dim()} shape={query_states[0].shape}, "
            f"suffix ndim={query_states[1].dim()} shape={query_states[1].shape}"
        )
    query_states = torch.cat(query_states, dim=2)
    key_states = torch.cat(key_states, dim=2)
    value_states = torch.cat(value_states, dim=2)
    dummy_tensor = torch.zeros(
        query_states.shape[0],
        query_states.shape[2],
        query_states.shape[-1],
        device=query_states.device,
        dtype=query_states.dtype,
    )
    cos, sin = paligemma.model.language_model.rotary_emb(dummy_tensor, position_ids)
    query_states, key_states = modeling_gemma.apply_rotary_pos_emb(
        query_states, key_states, cos, sin, unsqueeze_dim=1
    )
    batch_size = query_states.shape[0]
    scaling = paligemma.language_model.layers[layer_idx].self_attn.scaling
    # Attention computation
    att_output, _ = modeling_gemma.eager_attention_forward(
        paligemma.language_model.layers[layer_idx].self_attn,
        query_states,
        key_states,
        value_states,
        attention_mask,
        scaling,
    )
    # Get head_dim from the current layer, not from the model
    head_dim = paligemma.language_model.layers[layer_idx].self_attn.head_dim
    att_output = att_output.reshape(batch_size, -1, 1 * 8 * head_dim)
    # Process layer outputs
    outputs_embeds = []
    start_pos = 0
    for i, hidden_states in enumerate(inputs_embeds):
        layer = models[i].layers[layer_idx]
        end_pos = start_pos + hidden_states.shape[1]
        if att_output.dtype != layer.self_attn.o_proj.weight.dtype:
            att_output = att_output.to(layer.self_attn.o_proj.weight.dtype)
        out_emb = layer.self_attn.o_proj(att_output[:, start_pos:end_pos])
        # first residual
        out_emb = modeling_gemma._gated_residual(hidden_states, out_emb, gates[i])  # noqa: SLF001
        after_first_residual = out_emb.clone()
        out_emb, gate = layer.post_attention_layernorm(out_emb, cond=adarms_cond[i])
        # Convert to bfloat16 if the next layer (mlp) uses bfloat16
        if layer.mlp.up_proj.weight.dtype == torch.bfloat16:
            out_emb = out_emb.to(dtype=torch.bfloat16)
        out_emb = layer.mlp(out_emb)
        # second residual
        out_emb = modeling_gemma._gated_residual(after_first_residual, out_emb, gate)  # noqa: SLF001
        outputs_embeds.append(out_emb)
        start_pos = end_pos
    return outputs_embeds


class GemmaConfig:  # see openpi `gemma.py: Config`
    """Configuration for Gemma model variants."""

    def __init__(self, width, depth, mlp_dim, num_heads, num_kv_heads, head_dim):
        self.width = width
        self.depth = depth
        self.mlp_dim = mlp_dim
        self.num_heads = num_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim


def get_gemma_config(variant: str) -> GemmaConfig:  # see openpi `gemma.py: get_config`
    """Returns config for specified gemma variant."""
    if variant == "gemma_300m":
        return GemmaConfig(
            width=1024,
            depth=18,
            mlp_dim=4096,
            num_heads=8,
            num_kv_heads=1,
            head_dim=256,
        )
    elif variant == "gemma_2b":
        return GemmaConfig(
            width=2048,
            depth=18,
            mlp_dim=16_384,
            num_heads=8,
            num_kv_heads=1,
            head_dim=256,
        )
    else:
        raise ValueError(f"Unknown variant: {variant}")


class PaliGemmaWithExpertModel(
    nn.Module
):  # see openpi `gemma_pytorch.py: PaliGemmaWithExpertModel` this class is almost a exact copy of PaliGemmaWithExpertModel in openpi
    """PaliGemma model with action expert for PI05."""

    def __init__(
        self,
        vlm_config,
        action_expert_config,
        use_adarms=None,
        precision: Literal["bfloat16", "float32"] = "bfloat16",
        image_size: int = DEFAULT_IMAGE_SIZE,
        freeze_vision_encoder: bool = False,
        train_expert_only: bool = False,
    ):
        if use_adarms is None:
            use_adarms = [False, False]
        super().__init__()
        self.freeze_vision_encoder = freeze_vision_encoder
        self.train_expert_only = train_expert_only

        vlm_config_hf = CONFIG_MAPPING["paligemma"]()
        vlm_config_hf._vocab_size = 257152  # noqa: SLF001
        vlm_config_hf.image_token_index = 257152
        vlm_config_hf.text_config.hidden_size = vlm_config.width
        vlm_config_hf.text_config.intermediate_size = vlm_config.mlp_dim
        vlm_config_hf.text_config.num_attention_heads = vlm_config.num_heads
        vlm_config_hf.text_config.head_dim = vlm_config.head_dim
        vlm_config_hf.text_config.num_hidden_layers = vlm_config.depth
        vlm_config_hf.text_config.num_key_value_heads = vlm_config.num_kv_heads
        vlm_config_hf.text_config.hidden_activation = "gelu_pytorch_tanh"
        vlm_config_hf.text_config.torch_dtype = "float32"
        vlm_config_hf.text_config.vocab_size = 257152
        vlm_config_hf.text_config.use_adarms = use_adarms[0]
        vlm_config_hf.text_config.adarms_cond_dim = vlm_config.width if use_adarms[0] else None
        vlm_config_hf.vision_config.image_size = image_size
        vlm_config_hf.vision_config.intermediate_size = 4304
        vlm_config_hf.vision_config.projection_dim = 2048
        vlm_config_hf.vision_config.projector_hidden_act = "gelu_fast"
        vlm_config_hf.vision_config.torch_dtype = "float32"

        action_expert_config_hf = CONFIG_MAPPING["gemma"](
            head_dim=action_expert_config.head_dim,
            hidden_size=action_expert_config.width,
            intermediate_size=action_expert_config.mlp_dim,
            num_attention_heads=action_expert_config.num_heads,
            num_hidden_layers=action_expert_config.depth,
            num_key_value_heads=action_expert_config.num_kv_heads,
            vocab_size=257152,
            hidden_activation="gelu_pytorch_tanh",
            torch_dtype="float32",
            use_adarms=use_adarms[1],
            adarms_cond_dim=action_expert_config.width if use_adarms[1] else None,
        )

        self.paligemma = PaliGemmaForConditionalGeneration(config=vlm_config_hf)
        self.gemma_expert = GemmaForCausalLM(config=action_expert_config_hf)
        self.gemma_expert.model.embed_tokens = None

        self.to_bfloat16_for_selected_params(precision)
        self._set_requires_grad()

    def to_bfloat16_for_selected_params(self, precision: Literal["bfloat16", "float32"] = "bfloat16"):
        if precision == "bfloat16":
            self.to(dtype=torch.bfloat16)
        elif precision == "float32":
            self.to(dtype=torch.float32)
            return
        else:
            raise ValueError(f"Invalid precision: {precision}")

        params_to_keep_float32 = [
            "vision_tower.vision_model.embeddings.patch_embedding.weight",
            "vision_tower.vision_model.embeddings.patch_embedding.bias",
            "vision_tower.vision_model.embeddings.position_embedding.weight",
            "input_layernorm",
            "post_attention_layernorm",
            "model.norm",
        ]

        for name, param in self.named_parameters():
            if any(selector in name for selector in params_to_keep_float32):
                param.data = param.data.to(dtype=torch.float32)

    def _set_requires_grad(self):
        if self.freeze_vision_encoder:
            self.paligemma.vision_tower.eval()
            for param in self.paligemma.vision_tower.parameters():
                param.requires_grad = False
        if self.train_expert_only:
            self.paligemma.eval()
            for param in self.paligemma.parameters():
                param.requires_grad = False

    def train(self, mode: bool = True):
        super().train(mode)
        if self.freeze_vision_encoder:
            self.paligemma.vision_tower.eval()
        if self.train_expert_only:
            self.paligemma.eval()

    def embed_image(self, image: torch.Tensor):
        return self.paligemma.model.get_image_features(image)

    def embed_language_tokens(self, tokens: torch.Tensor):
        return self.paligemma.language_model.embed_tokens(tokens)

    def forward(
        self,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: list[torch.FloatTensor] | None = None,
        inputs_embeds: list[torch.FloatTensor] | None = None,
        use_cache: bool | None = None,
        adarms_cond: list[torch.Tensor] | None = None,
    ):
        if adarms_cond is None:
            adarms_cond = [None, None]
        if inputs_embeds[1] is None:
            prefix_output = self.paligemma.language_model.forward(
                inputs_embeds=inputs_embeds[0],
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                adarms_cond=adarms_cond[0] if adarms_cond is not None else None,
            )
            prefix_past_key_values = prefix_output.past_key_values
            prefix_output = prefix_output.last_hidden_state
            suffix_output = None
        elif inputs_embeds[0] is None:
            suffix_output = self.gemma_expert.model.forward(
                inputs_embeds=inputs_embeds[1],
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                adarms_cond=adarms_cond[1] if adarms_cond is not None else None,
            )
            suffix_output = suffix_output.last_hidden_state
            prefix_output = None
            prefix_past_key_values = None
        else:
            models = [self.paligemma.language_model, self.gemma_expert.model]
            num_layers = self.paligemma.config.text_config.num_hidden_layers

            # Check if gradient checkpointing is enabled for any of the models
            use_gradient_checkpointing = (
                hasattr(self.gemma_expert.model, "gradient_checkpointing")
                and self.gemma_expert.model.gradient_checkpointing
                and self.training
            ) or (hasattr(self, "gradient_checkpointing") and self.gradient_checkpointing and self.training)

            # Process all layers with gradient checkpointing if enabled
            for layer_idx in range(num_layers):
                if use_gradient_checkpointing:
                    inputs_embeds = torch.utils.checkpoint.checkpoint(
                        compute_layer_complete,
                        layer_idx,
                        inputs_embeds,
                        attention_mask,
                        position_ids,
                        adarms_cond,
                        use_reentrant=False,
                        preserve_rng_state=False,
                        paligemma=self.paligemma,
                        gemma_expert=self.gemma_expert,
                    )
                else:
                    inputs_embeds = compute_layer_complete(
                        layer_idx,
                        inputs_embeds,
                        attention_mask,
                        position_ids,
                        adarms_cond,
                        paligemma=self.paligemma,
                        gemma_expert=self.gemma_expert,
                    )

            # final norm
            def compute_final_norms(inputs_embeds, adarms_cond):
                outputs_embeds = []
                for i, hidden_states in enumerate(inputs_embeds):
                    out_emb, _ = models[i].norm(hidden_states, cond=adarms_cond[i])
                    outputs_embeds.append(out_emb)
                return outputs_embeds

            # Apply gradient checkpointing to final norm if enabled
            if use_gradient_checkpointing:
                outputs_embeds = torch.utils.checkpoint.checkpoint(
                    compute_final_norms,
                    inputs_embeds,
                    adarms_cond,
                    use_reentrant=False,
                    preserve_rng_state=False,
                )
            else:
                outputs_embeds = compute_final_norms(inputs_embeds, adarms_cond)

            prefix_output = outputs_embeds[0]
            suffix_output = outputs_embeds[1]
            prefix_past_key_values = None

        return [prefix_output, suffix_output], prefix_past_key_values


def _reinit_non_persistent_buffers(model: nn.Module) -> None:
    """Re-populate non-persistent buffers that `to_empty(device=...)` left as garbage.

    `torch.device("meta")` + `nn.Module.to_empty` allocates fresh uninitialized memory
    for every tensor. Parameters are later filled by `load_state_dict`, but
    non-persistent buffers are not in the state dict — their values come from the
    module's `__init__` logic, which only ran under the meta context and produced
    meta (value-less) tensors. After `to_empty`, those buffers contain zeros.

    This helper re-runs the standard init formulas for known non-persistent buffers
    used in PaliGemma + Gemma:
      - `inv_freq` (RoPE frequencies): `1 / base ** (arange(0, dim, 2) / dim)`
      - `position_ids` (SigLIP vision patch positions): `arange(num_patches)`
    """
    for mod in model.modules():
        inv_freq_buf = getattr(mod, "_buffers", {}).get("inv_freq")
        if inv_freq_buf is not None and inv_freq_buf.numel() > 0:
            _reinit_rope_inv_freq(mod, inv_freq_buf)

        pos_ids_buf = getattr(mod, "_buffers", {}).get("position_ids")
        if pos_ids_buf is not None and pos_ids_buf.numel() > 0:
            _reinit_position_ids(pos_ids_buf)


def _reinit_rope_inv_freq(mod: nn.Module, buf: Tensor) -> None:
    """Recompute RoPE `inv_freq` using the standard formula."""
    dim = buf.numel() * 2
    base = None
    for attr in ("base", "rope_theta"):
        if hasattr(mod, attr):
            base = getattr(mod, attr)
            break
    if base is None and hasattr(mod, "config"):
        cfg = mod.config
        base = getattr(cfg, "rope_theta", None) or getattr(cfg, "rope_base", None)
    if base is None:
        base = 10000.0
    device = buf.device
    new = 1.0 / (float(base) ** (torch.arange(0, dim, 2, dtype=torch.float32, device=device) / dim))
    buf.data.copy_(new.to(buf.dtype))


def _reinit_position_ids(buf: Tensor) -> None:
    """position_ids = arange(N) expanded to the buffer's shape."""
    n = buf.shape[-1]
    new = torch.arange(n, dtype=buf.dtype, device=buf.device).expand_as(buf)
    buf.data.copy_(new)


class CFGScaleHead(nn.Module):
    """Predicts per-sample, per-timestep guidance scales from branch-velocity signals.

    Input: pooled per-modality branch-velocity differences + timestep embedding.
      - d_s = (v_s  − v_o).mean(chunk) — "state-alone shifts velocity by ..."
      - d_v = (v_v  − v_o).mean(chunk) — "vision-alone shifts velocity by ..."
      - d_p = (v_p  − v_o).mean(chunk) — "prompt-alone shifts velocity by ..."
      - v_o_pool = v_o.mean(chunk)     — "unconditional baseline velocity summary"
    These are **architecturally modality-separated** via CFG attention masks —
    unlike last-layer prefix features (which are fully entangled after the VLM's
    self-attention stack), each v_M is the model's learned prediction under
    exactly one modality being attended to, and is therefore a clean
    per-modality signal.

    Output: 3 positive scales (state, vision, prompt) via softplus.
    Initialized so output ≈ 1.0 (identity behavior).
    """

    def __init__(self, action_dim: int, time_dim: int, head_hidden_dim: int = 256):
        super().__init__()
        # 4 vectors (d_s, d_v, d_p, v_o_pool), each [action_dim]
        branch_feat_dim = 4 * action_dim
        self.branch_proj = nn.Linear(branch_feat_dim, head_hidden_dim)
        self.time_proj = nn.Linear(time_dim, head_hidden_dim)
        self.mlp = nn.Sequential(
            nn.Linear(head_hidden_dim * 2, head_hidden_dim),
            nn.SiLU(),
            nn.Linear(head_hidden_dim, head_hidden_dim),
            nn.SiLU(),
            nn.Linear(head_hidden_dim, 3),
        )
        # Init final layer with small weights so initial output ≈ softplus(bias) ≈ 1.0,
        # log(e - 1) ≈ 0.5414 makes softplus(bias) = 1.0.
        nn.init.normal_(self.mlp[-1].weight, std=1e-4)
        nn.init.constant_(self.mlp[-1].bias, math.log(math.e - 1))

    def forward(self, branch_feats: Tensor, timestep_emb: Tensor) -> Tensor:
        """
        Args:
            branch_feats: [B, 4*action_dim] concat of (d_s, d_v, d_p, v_o_pool).
            timestep_emb: [B, time_dim] from time MLP (adarms_cond).
        Returns:
            scales: [B, 3] positive values (state, vision, prompt).
        """
        b = self.branch_proj(branch_feats)
        t = self.time_proj(timestep_emb)
        x = torch.cat([b, t], dim=-1)
        return F.softplus(self.mlp(x))


def _build_branch_feats(v_all: Tensor) -> Tensor:
    """Construct scale-head input from 8-way CFG branch velocities.

    v_all: [B, 8, chunk, action_dim]. Branch order per CFG_BRANCH_SPECS:
      0=v_svp, 1=v_sv, 2=v_sp, 3=v_vp, 4=v_s, 5=v_v, 6=v_p, 7=v_o.

    Returns: [B, 4*action_dim] concat of (d_s, d_v, d_p, v_o_pool), each pooled
    over chunk_size.
    """
    v_s = v_all[:, 4]
    v_v = v_all[:, 5]
    v_p = v_all[:, 6]
    v_o = v_all[:, 7]
    d_s = (v_s - v_o).mean(dim=1)      # [B, action_dim]
    d_v = (v_v - v_o).mean(dim=1)
    d_p = (v_p - v_o).mean(dim=1)
    v_o_pool = v_o.mean(dim=1)
    return torch.cat([d_s, d_v, d_p, v_o_pool], dim=-1)  # [B, 4*action_dim]


class CFGScaleInChunkHead(nn.Module):
    """Predict (s_state, s_vision, s_prompt) as extra suffix tokens in the 8-way CFG chunk.

    Architecture:
      - 3 learnable query embeddings of shape [expert_width], one per modality.
      - Appended once (not per branch) to the end of the 8-way CFG suffix.
      - Attention rules (enforced in model forward / denoise step):
          * scale → prefix:      allowed (full, no branch drop)
          * scale → scale:       allowed (mutual, 3×3 full) — so the 3 scales
                                 can coordinate
          * scale → action:      blocked
          * action → scale:      blocked (velocity computation unaffected)
      - The expert's output hidden states at the 3 scale positions are projected
        by a per-modality Linear → scalar → softplus, so each scale is
        architecturally a function only of (prefix, other scale queries).

    Init: final Linear weight=0, bias=log(e − 1) → softplus(bias)=1.0 so every
    scale starts at identity (composition reduces to v_svp).
    """

    def __init__(self, width: int):
        super().__init__()
        # 3 independent learnable query embeddings. Small init so they're
        # meaningful queries (not zero) but don't dominate attention at init.
        self.queries = nn.Parameter(torch.zeros(3, width))
        nn.init.normal_(self.queries, std=0.02)

        # Per-modality scalar projection from the expert output at the scale token.
        # One Linear each so no cross-modality leakage at the read-out.
        self.proj_state = nn.Linear(width, 1)
        self.proj_vision = nn.Linear(width, 1)
        self.proj_prompt = nn.Linear(width, 1)
        for layer in (self.proj_state, self.proj_vision, self.proj_prompt):
            nn.init.zeros_(layer.weight)
            nn.init.constant_(layer.bias, math.log(math.e - 1))  # softplus(bias) = 1.0

    def queries_for_batch(self, bsize: int, dtype: torch.dtype, device: torch.device) -> Tensor:
        """Return [B, 3, width] query embeddings ready to append to suffix."""
        return self.queries.to(dtype=dtype, device=device).unsqueeze(0).expand(bsize, -1, -1)

    def scales_from_hidden(self, hidden: Tensor) -> Tensor:
        """Given [B, 3, width] expert output at the 3 scale positions, return [B, 3] positive scales.

        Order: (state, vision, prompt).
        """
        h = hidden.to(dtype=torch.float32)
        s_state = F.softplus(self.proj_state(h[:, 0]).squeeze(-1))
        s_vision = F.softplus(self.proj_vision(h[:, 1]).squeeze(-1))
        s_prompt = F.softplus(self.proj_prompt(h[:, 2]).squeeze(-1))
        return torch.stack([s_state, s_vision, s_prompt], dim=-1)


def _extend_att_mask_for_scale_tokens(
    base_att_2d: Tensor,
    prefix_len: int,
    total_action_suffix: int,
    n_scale: int = 3,
) -> Tensor:
    """Extend an attention mask by `n_scale` scale-token rows and columns.

    Two shapes accepted (training vs inference):
      - Square [B, prefix_len + total_action_suffix, same]: full-sequence self
        attention used during training forward. Returns [B, L+n, L+n] where L =
        prefix_len + total_action_suffix.
      - Rectangular [B, total_action_suffix, prefix_len + total_action_suffix]:
        suffix-queries-only mask used during inference (prefix lives in the KV
        cache). Returns [B, total_action_suffix + n, prefix_len + total_action_suffix + n].

    Scale-in-chunk rules (applied in both cases):
      - scale rows → prefix: True
      - scale rows → action suffix: False
      - scale rows ↔ scale rows: True (mutual)
      - action rows → scale cols: False
      - (square only) prefix rows → scale cols: False
    """
    device = base_att_2d.device
    L_full = prefix_len + total_action_suffix
    B, Q, K = base_att_2d.shape
    assert K == L_full, f"key-dim {K} != prefix_len {prefix_len} + action {total_action_suffix}"

    new_K = K + n_scale
    new_Q = Q + n_scale

    out = torch.zeros((B, new_Q, new_K), dtype=torch.bool, device=device)
    out[:, :Q, :K] = base_att_2d  # existing block preserved

    # Scale query rows occupy [Q:new_Q, :].
    #   attend to prefix (True), action (False — already zero), scales (True).
    out[:, Q:new_Q, :prefix_len] = True
    out[:, Q:new_Q, K:new_K] = True

    # Pre-existing rows (prefix + action, or just action) → scale cols: False.
    # Already zero-initialised.
    return out


class PI05Pytorch(nn.Module):  # see openpi `PI0Pytorch`
    """Core PI05 PyTorch model."""

    def __init__(self, config: PI05Config, rtc_processor: RTCProcessor | None = None):
        super().__init__()
        self.config = config
        self.rtc_processor = rtc_processor
        self.save_flag = True
        paligemma_config = get_gemma_config(config.paligemma_variant)
        action_expert_config = get_gemma_config(config.action_expert_variant)

        if config.image_resolution[0] != config.image_resolution[1]:
            raise ValueError(
                f"PaliGemma expects square image resolution, invalid resolution: {config.image_resolution}"
            )

        self.paligemma_with_expert = PaliGemmaWithExpertModel(
            paligemma_config,
            action_expert_config,
            use_adarms=[False, True],
            precision=config.dtype,
            image_size=config.image_resolution[0],
            freeze_vision_encoder=config.freeze_vision_encoder,
            train_expert_only=config.train_expert_only,
        )

        self.action_in_proj = nn.Linear(config.max_action_dim, action_expert_config.width)
        self.action_out_proj = nn.Linear(action_expert_config.width, config.max_action_dim)

        self.time_mlp_in = nn.Linear(action_expert_config.width, action_expert_config.width)
        self.time_mlp_out = nn.Linear(action_expert_config.width, action_expert_config.width)

        # Learned CFG scale head (optional)
        self.scale_head = None
        if getattr(config, "cfg_scale_head_enabled", False):
            self.scale_head = CFGScaleHead(
                action_dim=config.max_action_dim,
                time_dim=action_expert_config.width,
                head_hidden_dim=getattr(config, "cfg_scale_head_hidden_dim", 256),
            )

        # Scale-in-chunk head (optional, mutually exclusive with scale_head)
        self.scale_in_chunk = None
        if getattr(config, "scale_in_chunk_enabled", False):
            assert not getattr(config, "cfg_scale_head_enabled", False), (
                "scale_in_chunk_enabled and cfg_scale_head_enabled are mutually exclusive"
            )
            assert getattr(config, "cfg_enabled", False), (
                "scale_in_chunk_enabled requires cfg_enabled=True"
            )
            self.scale_in_chunk = CFGScaleInChunkHead(width=action_expert_config.width)

        # Initialize gradient checkpointing flag
        self.gradient_checkpointing_enabled = False

        # Compile model if requested
        if config.compile_model:
            torch.set_float32_matmul_precision("high")
            self.sample_actions = torch.compile(self.sample_actions, mode=config.compile_mode)
            # Also compile the main forward pass used during training
            self.forward = torch.compile(self.forward, mode=config.compile_mode)

        msg = """An incorrect transformer version is used, please create an issue on https://github.com/huggingface/lerobot/issues"""

        try:
            from transformers.models.siglip import check

            if not check.check_whether_transformers_replace_is_installed_correctly():
                raise ValueError(msg)
        except ImportError:
            raise ValueError(msg) from None

    def gradient_checkpointing_enable(self):
        """Enable gradient checkpointing for memory optimization."""
        self.gradient_checkpointing_enabled = True
        self.paligemma_with_expert.paligemma.language_model.gradient_checkpointing = True
        self.paligemma_with_expert.paligemma.vision_tower.gradient_checkpointing = True
        self.paligemma_with_expert.gemma_expert.model.gradient_checkpointing = True
        logging.info("Enabled gradient checkpointing for PI05Pytorch model")

    def gradient_checkpointing_disable(self):
        """Disable gradient checkpointing."""
        self.gradient_checkpointing_enabled = False
        self.paligemma_with_expert.paligemma.language_model.gradient_checkpointing = False
        self.paligemma_with_expert.paligemma.vision_tower.gradient_checkpointing = False
        self.paligemma_with_expert.gemma_expert.model.gradient_checkpointing = False
        logging.info("Disabled gradient checkpointing for PI05Pytorch model")

    def _freeze_for_scale_head_training(self):
        """Freeze all parameters except the scale head(s)."""
        for param in self.parameters():
            param.requires_grad = False
        trainable_params = 0
        if self.scale_head is not None:
            for param in self.scale_head.parameters():
                param.requires_grad = True
            trainable_params += sum(p.numel() for p in self.scale_head.parameters())
        if self.scale_in_chunk is not None:
            for param in self.scale_in_chunk.parameters():
                param.requires_grad = True
            trainable_params += sum(p.numel() for p in self.scale_in_chunk.parameters())
        logging.info(f"Frozen backbone, training scale head(s) only ({trainable_params:,} params)")

    def train(self, mode: bool = True):
        super().train(mode)
        if getattr(self.config, "train_scale_head_only", False):
            # Keep backbone in eval, only scale head(s) in train
            self.paligemma_with_expert.eval()
            self.action_in_proj.eval()
            self.action_out_proj.eval()
            self.time_mlp_in.eval()
            self.time_mlp_out.eval()
            if self.scale_head is not None:
                self.scale_head.train(mode)
            if self.scale_in_chunk is not None:
                self.scale_in_chunk.train(mode)
        return self

    def _rtc_enabled(self):
        return self.config.rtc_config is not None and self.config.rtc_config.enabled

    def _apply_checkpoint(self, func, *args, **kwargs):
        """Helper method to apply gradient checkpointing if enabled."""
        if self.gradient_checkpointing_enabled and self.training:
            return torch.utils.checkpoint.checkpoint(
                func, *args, use_reentrant=False, preserve_rng_state=False, **kwargs
            )
        return func(*args, **kwargs)

    def _prepare_attention_masks_4d(self, att_2d_masks):
        """Helper method to prepare 4D attention masks for transformer."""
        att_2d_masks_4d = att_2d_masks[:, None, :, :]
        return torch.where(att_2d_masks_4d, 0.0, OPENPI_ATTENTION_MASK_VALUE)

    def sample_noise(self, shape, device):
        return torch.normal(
            mean=0.0,
            std=1.0,
            size=shape,
            dtype=torch.float32,
            device=device,
        )

    def sample_time(self, bsize, device):
        time_beta = sample_beta(
            self.config.time_sampling_beta_alpha, self.config.time_sampling_beta_beta, bsize, device
        )
        time = time_beta * self.config.time_sampling_scale + self.config.time_sampling_offset
        return time.to(dtype=torch.float32, device=device)

    def embed_prefix(
        self, images, img_masks, tokens, masks
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Embed images with SigLIP and language tokens with embedding layer."""
        embs = []
        pad_masks = []
        att_masks = []

        # Process images
        for img, img_mask in zip(images, img_masks, strict=True):

            def image_embed_func(img):
                return self.paligemma_with_expert.embed_image(img)

            img_emb = self._apply_checkpoint(image_embed_func, img)
            bsize, num_img_embs = img_emb.shape[:2]

            embs.append(img_emb)
            pad_masks.append(img_mask[:, None].expand(bsize, num_img_embs))
            att_masks += [0] * num_img_embs

        # Process language tokens
        def lang_embed_func(tokens):
            lang_emb = self.paligemma_with_expert.embed_language_tokens(tokens)
            lang_emb_dim = lang_emb.shape[-1]
            return lang_emb * math.sqrt(lang_emb_dim)

        lang_emb = self._apply_checkpoint(lang_embed_func, tokens)
        embs.append(lang_emb)
        pad_masks.append(masks)

        num_lang_embs = lang_emb.shape[1]
        att_masks += [0] * num_lang_embs

        embs = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pad_masks, dim=1)
        att_masks = torch.tensor(att_masks, dtype=torch.bool, device=pad_masks.device)

        bsize = pad_masks.shape[0]
        att_masks = att_masks[None, :].expand(bsize, len(att_masks))

        return embs, pad_masks, att_masks

    def embed_suffix(self, noisy_actions, timestep):
        """Embed noisy_actions, timestep to prepare for Expert Gemma processing."""
        embs = []
        pad_masks = []
        att_masks = []

        # Embed timestep using sine-cosine positional encoding
        time_emb = create_sinusoidal_pos_embedding(
            timestep,
            self.action_in_proj.out_features,
            min_period=self.config.min_period,
            max_period=self.config.max_period,
            device=timestep.device,
        )
        time_emb = time_emb.type(dtype=timestep.dtype)

        # Fuse timestep + action information using an MLP
        def action_proj_func(noisy_actions):
            return self.action_in_proj(noisy_actions)

        action_emb = self._apply_checkpoint(action_proj_func, noisy_actions)

        def time_mlp_func(time_emb):
            x = self.time_mlp_in(time_emb)
            x = F.silu(x)
            x = self.time_mlp_out(x)
            return F.silu(x)

        time_emb = self._apply_checkpoint(time_mlp_func, time_emb)
        action_time_emb = action_emb
        adarms_cond = time_emb

        embs.append(action_time_emb)
        bsize, action_time_dim = action_time_emb.shape[:2]
        action_time_mask = torch.ones(bsize, action_time_dim, dtype=torch.bool, device=timestep.device)
        pad_masks.append(action_time_mask)

        # Set attention masks so that image, language and state inputs do not attend to action tokens
        # NOTE: Use the actual suffix length, not config.chunk_size, so this works for
        # variable-length action horizons during benchmarking/inference.
        att_masks += [1] + ([0] * (action_time_dim - 1))

        embs = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pad_masks, dim=1)
        att_masks = torch.tensor(att_masks, dtype=embs.dtype, device=embs.device)
        att_masks = att_masks[None, :].expand(bsize, len(att_masks))

        return embs, pad_masks, att_masks, adarms_cond

    def forward(self, images, img_masks, tokens, masks, actions, noise=None, time=None) -> Tensor:
        """Do a full training forward pass and compute the loss.

        When cfg_enabled, uses 4-way CFG with one shared prefix and four suffix blocks:
        full, state+vision, state only, and unconditional. Conditioning differences are
        enforced by fine-grained attention masking over the prefix keys.
        """
        if noise is None:
            noise = self.sample_noise(actions.shape, actions.device)

        if time is None:
            time = self.sample_time(actions.shape[0], actions.device)

        time_expanded = time[:, None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * actions
        u_t = noise - actions

        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(images, img_masks, tokens, masks)
        suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = self.embed_suffix(x_t, time)

        if (
            self.paligemma_with_expert.paligemma.language_model.layers[0].self_attn.q_proj.weight.dtype
            == torch.bfloat16
        ):
            suffix_embs = suffix_embs.to(dtype=torch.bfloat16)
            prefix_embs = prefix_embs.to(dtype=torch.bfloat16)

        use_cfg = getattr(self.config, "cfg_enabled", False)
        # Use the actual action horizon for this forward pass.
        chunk_size = x_t.shape[1]
        prefix_len = prefix_pad_masks.shape[1]
        num_lang_tokens = tokens.shape[1]
        prefix_lang_start = prefix_len - num_lang_tokens

        if use_cfg:
            # 8-way CFG: duplicate suffix across all subsets of {state, vision, prompt}.
            n_blocks = CFG_NUM_BRANCHES
            suffix_embs = torch.cat([suffix_embs] * n_blocks, dim=1)
            suffix_pad_masks = torch.cat([suffix_pad_masks] * n_blocks, dim=1)
            suffix_att_masks = torch.cat([suffix_att_masks] * n_blocks, dim=1)

        pad_masks = torch.cat([prefix_pad_masks, suffix_pad_masks], dim=1)
        att_masks = torch.cat([prefix_att_masks, suffix_att_masks], dim=1)
        att_2d_masks = make_att_2d_masks(pad_masks, att_masks)

        if use_cfg:
            prompt_lens, _ = _find_prompt_state_lengths_from_tokens(tokens, masks)
            bsize = tokens.shape[0]
            K = att_2d_masks.shape[-1]
            key_positions_1d = torch.arange(K, device=att_2d_masks.device, dtype=torch.long)

            # Isolate suffix queries and restrict each branch to its own suffix + prefix only.
            # Clone so that in-place updates below don't alias att_2d_masks (otherwise the final
            # slice assignment hits PyTorch's memory-overlap check).
            total_suffix = n_blocks * chunk_size
            suffix_slice = slice(prefix_len, prefix_len + total_suffix)
            suffix_queries = att_2d_masks[:, suffix_slice, :].reshape(bsize, n_blocks, chunk_size, K).clone()
            is_any_suffix = (key_positions_1d >= prefix_len) & (key_positions_1d < prefix_len + total_suffix)
            branch_ids = torch.arange(n_blocks, device=att_2d_masks.device)
            own_start = prefix_len + branch_ids * chunk_size
            own_end = own_start + chunk_size
            own_suffix = (key_positions_1d[None, :] >= own_start[:, None]) & (
                key_positions_1d[None, :] < own_end[:, None]
            )  # [n_blocks, K]
            suffix_queries &= (~is_any_suffix | own_suffix)[None, :, None, :]

            # 8-way branch-specific prefix drops (see CFG_BRANCH_SPECS ordering).
            # Helper returns [B, n_blocks, prefix_len]; pad to [B, n_blocks, K] with False
            # so suffix columns aren't affected by the prefix-drop mask.
            prefix_drop = _build_cfg_branch_drop_prefix_masks(
                prefix_len=prefix_len, prefix_lang_start=prefix_lang_start, prompt_lens=prompt_lens
            )  # [B, n_blocks, prefix_len]
            branch_drop = F.pad(prefix_drop, (0, K - prefix_len))  # [B, n_blocks, K]
            suffix_queries &= ~branch_drop[:, :, None, :]

            att_2d_masks[:, suffix_slice, :] = suffix_queries.reshape(bsize, total_suffix, K)

        # Scale-in-chunk: append 3 scale query tokens after the 8-way CFG suffix.
        # Rules (enforced by _extend_att_mask_for_scale_tokens):
        #   - scales see prefix (full, no branch drop) and other scales (mutual);
        #   - scales cannot see action suffix tokens;
        #   - action suffix cannot see scale tokens → velocities unaffected.
        scale_token_count = 0
        if use_cfg and self.scale_in_chunk is not None:
            scale_token_count = 3
            scale_queries = self.scale_in_chunk.queries_for_batch(
                bsize, dtype=suffix_embs.dtype, device=suffix_embs.device
            )  # [B, 3, width]
            suffix_embs = torch.cat([suffix_embs, scale_queries], dim=1)
            att_2d_masks = _extend_att_mask_for_scale_tokens(
                att_2d_masks, prefix_len=prefix_len, total_action_suffix=total_suffix,
                n_scale=scale_token_count,
            )
            # Extend pad_masks so position_ids continue for scale positions.
            extra_pad = torch.ones(
                bsize, scale_token_count,
                dtype=pad_masks.dtype, device=pad_masks.device,
            )
            pad_masks = torch.cat([pad_masks, extra_pad], dim=1)
            # Extend att_masks (1-D) just to keep shapes aligned — not used post
            # make_att_2d_masks call since att_2d_masks already final.
            # (No-op: make_att_2d_masks has already run above.)

        if getattr(self.config, "debug_save_attn_mask", False):
            self._debug_attn_2d_masks = att_2d_masks.detach().cpu()
            self._debug_prefix_len = prefix_len
            self._debug_chunk_size = chunk_size
            self._debug_prefix_lang_start = prefix_lang_start
            if use_cfg:
                self._debug_prompt_lens = prompt_lens.detach().cpu()
            else:
                self._debug_prompt_lens = None

        position_ids = torch.cumsum(pad_masks, dim=1) - 1
        att_2d_masks_4d = self._prepare_attention_masks_4d(att_2d_masks)

        def forward_func(prefix_embs, suffix_embs, att_2d_masks_4d, position_ids, adarms_cond):
            (_, suffix_out), _ = self.paligemma_with_expert.forward(
                attention_mask=att_2d_masks_4d,
                position_ids=position_ids,
                past_key_values=None,
                inputs_embeds=[prefix_embs, suffix_embs],
                use_cache=False,
                adarms_cond=[None, adarms_cond],
            )
            return suffix_out

        suffix_out = self._apply_checkpoint(
            forward_func, prefix_embs, suffix_embs, att_2d_masks_4d, position_ids, adarms_cond
        )

        suffix_out = suffix_out.to(dtype=torch.float32)

        def action_out_proj_func(suffix_out):
            return self.action_out_proj(suffix_out)

        if use_cfg:
            B = suffix_out.shape[0]
            total_suffix_tokens = suffix_out.shape[1]
            # If scale-in-chunk appended 3 extra suffix tokens, split them off
            # BEFORE reshaping action portion into [B, n_blocks, chunk_size, ...].
            scale_hidden = None
            if scale_token_count > 0:
                scale_hidden = suffix_out[:, -scale_token_count:]  # [B, 3, width]
                action_suffix_out = suffix_out[:, : total_suffix_tokens - scale_token_count]
            else:
                action_suffix_out = suffix_out
            suffix_out_4 = action_suffix_out.reshape(B, n_blocks, chunk_size, -1)
            v_all = self._apply_checkpoint(action_out_proj_func, suffix_out_4)

            # Scale-in-chunk composition branch.
            if self.scale_in_chunk is not None:
                scales = self.scale_in_chunk.scales_from_hidden(scale_hidden)  # [B, 3]
                phi = _shapley_phi(v_all)
                v_o = v_all[:, 7]
                s = scales[:, :, None, None]
                v_combined = v_o + (s * phi).sum(dim=1)

                # Monitoring / stats (detached, truncated to real action dim).
                with torch.no_grad():
                    act_dim = self.config.output_features[ACTION].shape[0]
                    u_trunc = u_t[..., :act_dim]
                    v_trunc = v_all[..., :act_dim]
                    u_exp = u_trunc.unsqueeze(1).expand(-1, n_blocks, -1, -1)
                    self._last_baseline_loss = F.mse_loss(u_exp, v_trunc)
                    phi_trunc = phi[..., :act_dim]
                    self._last_branch_diffs = torch.stack([
                        phi_trunc[:, 0].pow(2).mean().sqrt(),
                        phi_trunc[:, 1].pow(2).mean().sqrt(),
                        phi_trunc[:, 2].pow(2).mean().sqrt(),
                    ])
                self._last_scales = scales.detach()
                self._last_time = time.detach()

                composition_loss = F.mse_loss(u_t, v_combined, reduction="none")

                # Variant B1: add per-branch denoising loss term.
                per_branch_w = float(getattr(
                    self.config, "scale_in_chunk_per_branch_loss_weight", 0.0
                ))
                if per_branch_w > 0:
                    u_t_expanded = u_t.unsqueeze(1).expand(-1, n_blocks, -1, -1)
                    per_branch_mse = F.mse_loss(
                        u_t_expanded, v_all, reduction="none"
                    ).mean(dim=1)  # avg over 8 branches → [B, chunk, action_dim]
                    return composition_loss + per_branch_w * per_branch_mse
                return composition_loss

            if self.scale_head is not None:
                # Learned scale head + Shapley composition.
                # Head input = branch-velocity differences, which are architecturally
                # modality-separated (each v_M came from a forward where ONLY M was
                # attended). Pool over chunk → [B, 4*action_dim] concat of (d_s, d_v, d_p, v_o).
                branch_feats = _build_branch_feats(v_all).detach()  # detach: backbone frozen
                adarms_cond_f32 = adarms_cond.to(dtype=torch.float32)
                scales = self.scale_head(branch_feats, adarms_cond_f32)  # [B, 3]

                # Shapley composition: v = v_o + Σ_M s_M · φ_M.
                # v_o is branch index 7 in CFG_BRANCH_SPECS.
                phi = _shapley_phi(v_all)  # [B, 3, chunk, action_dim] — (state, vision, prompt)
                v_o = v_all[:, 7]
                s = scales[:, :, None, None]  # [B, 3, 1, 1] for broadcast
                v_combined = v_o + (s * phi).sum(dim=1)

                # Monitoring stats (detached). Truncate to real action dim so these are
                # comparable to the `loss` reported by PI05Policy (which truncates there).
                with torch.no_grad():
                    act_dim = self.config.output_features[ACTION].shape[0]
                    u_trunc = u_t[..., :act_dim]
                    v_trunc = v_all[..., :act_dim]
                    u_exp = u_trunc.unsqueeze(1).expand(-1, n_blocks, -1, -1)
                    self._last_baseline_loss = F.mse_loss(u_exp, v_trunc)  # 8-branch avg MSE
                    # Per-modality Shapley RMS magnitude (truncated to real action dims)
                    phi_trunc = phi[..., :act_dim]
                    self._last_branch_diffs = torch.stack([
                        phi_trunc[:, 0].pow(2).mean().sqrt(),
                        phi_trunc[:, 1].pow(2).mean().sqrt(),
                        phi_trunc[:, 2].pow(2).mean().sqrt(),
                    ])
                self._last_scales = scales.detach()
                self._last_time = time.detach()

                return F.mse_loss(u_t, v_combined, reduction="none")
            else:
                # No scale head: average MSE over all 8 branches (same objective as the
                # 8-way CFG checkpoint was trained with).
                u_t_expanded = u_t.unsqueeze(1).expand(-1, n_blocks, -1, -1)
                loss_per_branch = F.mse_loss(u_t_expanded, v_all, reduction="none")
                return loss_per_branch.mean(dim=1)
        else:
            suffix_out = suffix_out[:, -chunk_size:]
            v_t = self._apply_checkpoint(action_out_proj_func, suffix_out)
            return F.mse_loss(u_t, v_t, reduction="none")

    @torch.no_grad()  # see openpi `sample_actions` (slightly adapted)
    def sample_actions(
        self,
        images,
        img_masks,
        tokens,
        masks,
        noise=None,
        num_steps=None,
        **kwargs: Unpack[ActionSelectKwargs],
    ) -> Tensor:
        """Do a full inference forward and compute the action."""
        if num_steps is None:
            num_steps = self.config.num_inference_steps

        bsize = tokens.shape[0]
        device = tokens.device

        if noise is None:
            # Sample noise with padded dimension as expected by action_in_proj
            actions_shape = (
                bsize,
                self.config.chunk_size,
                self.config.max_action_dim,
            )  # Use config max_action_dim for internal processing
            noise = self.sample_noise(actions_shape, device)

        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(images, img_masks, tokens, masks)
        prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1

        prefix_att_2d_masks_4d = self._prepare_attention_masks_4d(prefix_att_2d_masks)
        self.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"  # noqa: SLF001

        _, past_key_values = self.paligemma_with_expert.forward(
            attention_mask=prefix_att_2d_masks_4d,
            position_ids=prefix_position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=True,
        )

        # Build per-step τ schedule. Length N+1 so τ[k] is the time at step k
        # and τ[k+1] is the time after the Euler update; dt_k = τ[k+1] - τ[k].
        # "uniform" reproduces the original `dt = -1/N` behaviour exactly.
        schedule_name = getattr(self.config, "inference_schedule", "uniform")
        if schedule_name == "uniform":
            tau_grid = 1.0 - torch.arange(num_steps + 1, dtype=torch.float32, device=device) / num_steps
        elif schedule_name == "power2_front_loaded":
            k = torch.arange(num_steps + 1, dtype=torch.float32, device=device)
            tau_grid = 1.0 - (k / num_steps) ** 2
        else:
            raise ValueError(f"Unknown inference_schedule='{schedule_name}'")

        use_cfg = getattr(self.config, "cfg_enabled_inference", False)
        cfg_info = None
        if use_cfg:
            prefix_len = prefix_pad_masks.shape[1]
            num_lang_tokens = tokens.shape[1]
            prefix_lang_start = prefix_len - num_lang_tokens
            prompt_lens, _ = _find_prompt_state_lengths_from_tokens(tokens, masks)
            cfg_info = {
                "prefix_lang_start": prefix_lang_start,
                "prompt_lens": prompt_lens,
                "scale_vision": kwargs.get(
                    "guidance_scale_vision",
                    getattr(self.config, "cfg_guidance_scale_vision", 1.0),
                ),
                "scale_prompt": kwargs.get(
                    "guidance_scale_prompt",
                    getattr(self.config, "cfg_guidance_scale_prompt", 1.0),
                ),
                "scale_state": kwargs.get(
                    "guidance_scale_state",
                    getattr(self.config, "cfg_guidance_scale_state", 1.0),
                ),
            }

        x_t = noise
        for step in range(num_steps):
            time = float(tau_grid[step].item())
            dt = float(tau_grid[step + 1].item() - tau_grid[step].item())
            time_tensor = torch.tensor(time, dtype=torch.float32, device=device).expand(bsize)

            def denoise_step_partial_call(input_x_t, current_timestep=time_tensor):
                return self.denoise_step(
                    prefix_pad_masks=prefix_pad_masks,
                    past_key_values=past_key_values,
                    x_t=input_x_t,
                    timestep=current_timestep,
                    cfg_info=cfg_info,
                )

            if self._rtc_enabled():
                inference_delay = kwargs.get("inference_delay")
                prev_chunk_left_over = kwargs.get("prev_chunk_left_over")
                execution_horizon = kwargs.get("execution_horizon")

                v_t = self.rtc_processor.denoise_step(
                    x_t=x_t,
                    prev_chunk_left_over=prev_chunk_left_over,
                    inference_delay=inference_delay,
                    time=time,
                    original_denoise_step_partial=denoise_step_partial_call,
                    execution_horizon=execution_horizon,
                )
            else:
                v_t = denoise_step_partial_call(x_t)

            x_t = x_t + dt * v_t

            if self.rtc_processor is not None and self.rtc_processor.is_debug_enabled():
                self.rtc_processor.track(time=time, x_t=x_t, v_t=v_t)

        return x_t

    def denoise_step(
        self,
        prefix_pad_masks,
        past_key_values,
        x_t,
        timestep,
        cfg_info: dict | None = None,
    ):
        """Apply one denoising step of the noise `x_t` at a given timestep.

        When cfg_info is provided, uses 4-way CFG with additive composition:
            v = v_o + scale_s * (v_s - v_o) + scale_v * (v_sv - v_s) + scale_p * (v_svp - v_sv)
        where v_o = unconditional, v_s = state-only, v_sv = state+vision, v_svp = full.
        When all scales are 1.0, v = v_svp (the fully conditioned prediction).
        """
        if cfg_info is None:
            return self._denoise_step_single(
                prefix_pad_masks=prefix_pad_masks,
                past_key_values=past_key_values,
                x_t=x_t,
                timestep=timestep,
            )

        suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = self.embed_suffix(
            x_t, timestep
        )
        # Use the actual action horizon for this denoise step.
        chunk_size = x_t.shape[1]
        batch_size = prefix_pad_masks.shape[0]
        prefix_len = prefix_pad_masks.shape[1]
        device = x_t.device
        n_blocks = CFG_NUM_BRANCHES

        prefix_lang_start = cfg_info["prefix_lang_start"]
        prompt_lens = cfg_info["prompt_lens"]

        suffix_embs_cfg = torch.cat([suffix_embs] * n_blocks, dim=1)
        suffix_pad_masks_cfg = torch.cat([suffix_pad_masks] * n_blocks, dim=1)
        suffix_att_masks_cfg = torch.cat([suffix_att_masks] * n_blocks, dim=1)
        total_suffix = n_blocks * chunk_size

        # Build prefix attention: [B, total_suffix, prefix_len].
        # Start with full prefix visibility, then apply per-branch drops.
        prefix_pad_2d = prefix_pad_masks[:, None, :].expand(batch_size, total_suffix, prefix_len).clone()
        # [B, n_blocks, prefix_len] — True where branch b cannot attend to prefix key p.
        branch_drop = _build_cfg_branch_drop_prefix_masks(
            prefix_len=prefix_len, prefix_lang_start=prefix_lang_start, prompt_lens=prompt_lens
        )
        # Broadcast branch mask across the chunk_size suffix queries in each block.
        block_drop = branch_drop.unsqueeze(2).expand(-1, -1, chunk_size, -1).reshape(
            batch_size, total_suffix, prefix_len
        )
        prefix_pad_2d &= ~block_drop

        # Build suffix-to-suffix attention, then restrict cross-branch attention
        suffix_att_2d = make_att_2d_masks(suffix_pad_masks_cfg, suffix_att_masks_cfg)
        suffix_att_2d = suffix_att_2d.clone()
        for i in range(n_blocks):
            for j in range(n_blocks):
                if i != j:
                    suffix_att_2d[:, i * chunk_size:(i + 1) * chunk_size,
                                  j * chunk_size:(j + 1) * chunk_size] = False

        full_att_2d = torch.cat([prefix_pad_2d, suffix_att_2d], dim=2)

        # Scale-in-chunk: append 3 scale query tokens + extend masks/positions.
        scale_token_count = 0
        if self.scale_in_chunk is not None:
            scale_token_count = 3
            scale_queries = self.scale_in_chunk.queries_for_batch(
                batch_size, dtype=suffix_embs_cfg.dtype, device=suffix_embs_cfg.device
            )
            suffix_embs_cfg = torch.cat([suffix_embs_cfg, scale_queries], dim=1)
            # Extend suffix_pad_masks_cfg for position_ids calculation.
            extra_pad = torch.ones(
                batch_size, scale_token_count,
                dtype=suffix_pad_masks_cfg.dtype, device=suffix_pad_masks_cfg.device,
            )
            suffix_pad_masks_cfg = torch.cat([suffix_pad_masks_cfg, extra_pad], dim=1)
            full_att_2d = _extend_att_mask_for_scale_tokens(
                full_att_2d, prefix_len=prefix_len,
                total_action_suffix=total_suffix, n_scale=scale_token_count,
            )

        prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
        position_ids = prefix_offsets + torch.cumsum(suffix_pad_masks_cfg, dim=1) - 1

        full_att_2d_4d = self._prepare_attention_masks_4d(full_att_2d)
        self.paligemma_with_expert.gemma_expert.model.config._attn_implementation = "eager"  # noqa: SLF001

        if (
            self.paligemma_with_expert.gemma_expert.model.layers[0]
            .self_attn.q_proj.weight.dtype
            == torch.bfloat16
        ):
            suffix_embs_cfg = suffix_embs_cfg.to(dtype=torch.bfloat16)

        outputs_embeds, _ = self.paligemma_with_expert.forward(
            attention_mask=full_att_2d_4d,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=[None, suffix_embs_cfg],
            use_cache=False,
            adarms_cond=[None, adarms_cond],
        )

        suffix_out = outputs_embeds[1].to(dtype=torch.float32)
        # Split off scale tokens before reshaping action portion.
        scale_hidden = None
        if scale_token_count > 0:
            scale_hidden = suffix_out[:, -scale_token_count:]
            action_suffix_out = suffix_out[:, : suffix_out.shape[1] - scale_token_count]
        else:
            action_suffix_out = suffix_out
        suffix_out_blocks = action_suffix_out.reshape(batch_size, n_blocks, chunk_size, -1)
        v_all = self.action_out_proj(suffix_out_blocks)  # [B, n_blocks, chunk_size, action_dim]

        # Shapley composition: v = v_o + s_state·φ_state + s_vision·φ_vision + s_prompt·φ_prompt.
        # v_o is branch index 7 in CFG_BRANCH_SPECS.
        phi = _shapley_phi(v_all)  # [B, 3, chunk, action_dim]
        v_o = v_all[:, 7]

        if self.scale_in_chunk is not None:
            scales = self.scale_in_chunk.scales_from_hidden(scale_hidden)  # [B, 3]
        elif self.scale_head is not None:
            # Head input from branch velocities (modality-separated by attention mask).
            branch_feats = _build_branch_feats(v_all)
            scales = self.scale_head(branch_feats, adarms_cond.to(dtype=torch.float32))  # [B, 3]
        else:
            # Fallback: fixed scalar scales for (state, vision, prompt) from cfg_info.
            scales = torch.tensor(
                [cfg_info["scale_state"], cfg_info["scale_vision"], cfg_info["scale_prompt"]],
                dtype=torch.float32, device=v_all.device,
            ).unsqueeze(0).expand(batch_size, -1)

        s = scales[:, :, None, None]  # [B, 3, 1, 1] for broadcast
        return v_o + (s * phi).sum(dim=1)

    def _denoise_step_single(
        self,
        prefix_pad_masks,
        past_key_values,
        x_t,
        timestep,
    ):
        """Single (non-CFG) denoise step."""
        suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = self.embed_suffix(
            x_t, timestep
        )

        suffix_len = suffix_pad_masks.shape[1]
        batch_size = prefix_pad_masks.shape[0]
        prefix_len = prefix_pad_masks.shape[1]

        prefix_pad_2d_masks = prefix_pad_masks[:, None, :].expand(
            batch_size, suffix_len, prefix_len
        )
        suffix_att_2d_masks = make_att_2d_masks(suffix_pad_masks, suffix_att_masks)
        full_att_2d_masks = torch.cat([prefix_pad_2d_masks, suffix_att_2d_masks], dim=2)

        prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
        position_ids = prefix_offsets + torch.cumsum(suffix_pad_masks, dim=1) - 1

        full_att_2d_masks_4d = self._prepare_attention_masks_4d(full_att_2d_masks)
        self.paligemma_with_expert.gemma_expert.model.config._attn_implementation = "eager"  # noqa: SLF001

        outputs_embeds, _ = self.paligemma_with_expert.forward(
            attention_mask=full_att_2d_masks_4d,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=[None, suffix_embs],
            use_cache=False,
            adarms_cond=[None, adarms_cond],
        )

        suffix_out = outputs_embeds[1]
        # Use the actual suffix length for this forward pass.
        suffix_out = suffix_out[:, -x_t.shape[1] :]
        suffix_out = suffix_out.to(dtype=torch.float32)
        return self.action_out_proj(suffix_out)


class PI05Policy(PreTrainedPolicy):
    """PI05 Policy for LeRobot."""

    config_class = PI05Config
    name = "pi05"

    def __init__(
        self,
        config: PI05Config,
        **kwargs,
    ):
        """
        Args:
            config: Policy configuration class instance.
        """
        super().__init__(config)
        config.validate_features()
        self.config = config

        # Initialize the core PI05 model
        self.init_rtc_processor()
        self.model = PI05Pytorch(config, rtc_processor=self.rtc_processor)

        # Enable gradient checkpointing if requested
        if config.gradient_checkpointing:
            self.model.gradient_checkpointing_enable()

        # Skip device move if on meta device (from_pretrained handles it after loading weights)
        if not any(p.is_meta for p in self.model.parameters()):
            self.model.to(config.device)

        # Freeze backbone when training only the scale head(s)
        if getattr(config, "train_scale_head_only", False):
            if self.model.scale_head is None and self.model.scale_in_chunk is None:
                raise ValueError(
                    "train_scale_head_only=True requires cfg_scale_head_enabled=True "
                    "or scale_in_chunk_enabled=True"
                )
            self.model._freeze_for_scale_head_training()

        self.reset()

    @classmethod
    def from_pretrained(
        cls: builtins.type[T],
        pretrained_name_or_path: str | Path,
        *,
        config: PreTrainedConfig | None = None,
        force_download: bool = False,
        resume_download: bool | None = None,
        proxies: dict | None = None,
        token: str | bool | None = None,
        cache_dir: str | Path | None = None,
        local_files_only: bool = False,
        revision: str | None = None,
        strict: bool = True,
        **kwargs,
    ) -> T:
        """Override the from_pretrained method to handle key remapping and display important disclaimer."""
        print(
            "The PI05 model is a direct port of the OpenPI implementation. \n"
            "This implementation follows the original OpenPI structure for compatibility. \n"
            "Original implementation: https://github.com/Physical-Intelligence/openpi"
        )
        if pretrained_name_or_path is None:
            raise ValueError("pretrained_name_or_path is required")

        # Use provided config if available, otherwise create default config
        if config is None:
            config = PreTrainedConfig.from_pretrained(
                pretrained_name_or_path=pretrained_name_or_path,
                force_download=force_download,
                resume_download=resume_download,
                proxies=proxies,
                token=token,
                cache_dir=cache_dir,
                local_files_only=local_files_only,
                revision=revision,
                **kwargs,
            )

        # Resolve the weights file first, before model init
        print(f"Loading model from: {pretrained_name_or_path}")
        resolved_file = None
        try:
            from transformers.utils import cached_file

            resolved_file = cached_file(
                pretrained_name_or_path,
                "model.safetensors",
                cache_dir=kwargs.get("cache_dir"),
                force_download=kwargs.get("force_download", False),
                resume_download=kwargs.get("resume_download"),
                proxies=kwargs.get("proxies"),
                token=kwargs.get("token"),
                revision=kwargs.get("revision"),
                local_files_only=kwargs.get("local_files_only", False),
            )
        except Exception as e:
            print(f"Could not resolve pretrained weights: {e}")

        # Initialize model on meta device to skip random weight init, then load directly
        if resolved_file is not None:
            import time as _time

            t0 = _time.perf_counter()
            with torch.device("meta"):
                model = cls(config, **kwargs)
            print(f"✓ Model structure created on meta device in {_time.perf_counter() - t0:.1f}s")
        else:
            model = cls(config, **kwargs)
            print("Returning model without loading pretrained weights")
            return model

        # Load state dict (expects keys with "model." prefix)
        try:
            try:
                from safetensors.torch import load_file

                original_state_dict = load_file(resolved_file)
                print("✓ Loaded state dict from model.safetensors")
            except Exception as e:
                print(f"Could not load state dict from remote files: {e}")
                print("Returning model without loading pretrained weights")
                # Re-init on real device since meta model has no real weights
                model = cls(config, **kwargs)
                return model

            # First, fix any key differences (see openpi model.py, _fix_pytorch_state_dict_keys)
            fixed_state_dict = model._fix_pytorch_state_dict_keys(original_state_dict, model.config)

            # Then add "model." prefix for all keys that don't already have it
            remapped_state_dict = {}
            remap_count = 0

            for key, value in fixed_state_dict.items():
                if not key.startswith("model."):
                    new_key = f"model.{key}"
                    remapped_state_dict[new_key] = value
                    remap_count += 1
                else:
                    remapped_state_dict[key] = value

            if remap_count > 0:
                print(f"Remapped {remap_count} state dict keys")

            # Materialize meta tensors on the target device.
            # NOTE: `to_empty` breaks TWO things set up by the original __init__:
            #   (1) Weight tying (each parameter gets its own fresh allocation).
            #   (2) Non-persistent buffers (e.g. RoPE inv_freq, vision position_ids —
            #       these were computed on meta and now hold uninitialized garbage).
            # We fix (1) before `load_state_dict` so the checkpoint value flows into
            # both sides of the tie, and (2) after load.
            device = config.device if config.device else "cpu"
            model.to_empty(device=device)

            # (1) Re-tie lm_head ↔ embed_tokens BEFORE load. HF's tie_weights does
            # `lm_head.weight = embed_tokens.weight`, so afterwards both are the same
            # Parameter. `load_state_dict` will copy the checkpoint's `lm_head.weight`
            # value into that shared Parameter's memory, giving embed_tokens the real
            # value "for free". (Doing this AFTER load would be wrong — it would
            # rebind lm_head to embed_tokens' uninitialized memory.)
            try:
                model.model.paligemma_with_expert.paligemma.tie_weights()
            except Exception as e:
                print(f"Warning: tie_weights() failed: {e}")

            # Always use strict=False because PaliGemma saves tied weights only once
            # (embed_tokens and scale_head keys are legitimately missing from checkpoint).
            missing_keys, unexpected_keys = model.load_state_dict(remapped_state_dict, strict=False)

            # embed_tokens.weight is legitimately "missing" but value is correct via tying.
            missing_keys = [k for k in missing_keys if "embed_tokens" not in k]

            # (2) Re-compute non-persistent buffers that to_empty() zeroed out.
            _reinit_non_persistent_buffers(model)

            # Re-initialize scale head if its keys were missing (meta->to_empty gives garbage)
            if getattr(config, "cfg_scale_head_enabled", False) and missing_keys:
                head_missing = [k for k in missing_keys if "scale_head" in k]
                non_head_missing = [k for k in missing_keys if "scale_head" not in k]
                if head_missing:
                    time_width = get_gemma_config(config.action_expert_variant).width
                    model.model.scale_head = CFGScaleHead(
                        action_dim=config.max_action_dim,
                        time_dim=time_width,
                        head_hidden_dim=getattr(config, "cfg_scale_head_hidden_dim", 256),
                    ).to(device)
                    print(f"Initialized scale head from scratch ({len(head_missing)} keys)")
                    # Remove head keys from missing_keys for the report below
                    missing_keys = non_head_missing

            # Same treatment for scale_in_chunk: if enabled but checkpoint predates it,
            # re-init with proper weights so identity-output (scales ≈ 1.0) is preserved.
            if getattr(config, "scale_in_chunk_enabled", False) and missing_keys:
                sic_missing = [k for k in missing_keys if "scale_in_chunk" in k]
                non_sic_missing = [k for k in missing_keys if "scale_in_chunk" not in k]
                if sic_missing:
                    expert_width = get_gemma_config(config.action_expert_variant).width
                    model.model.scale_in_chunk = CFGScaleInChunkHead(width=expert_width).to(device)
                    print(f"Initialized scale_in_chunk from scratch ({len(sic_missing)} keys)")
                    missing_keys = non_sic_missing

            if missing_keys:
                print(f"Missing keys when loading state dict: {len(missing_keys)} keys")
                if len(missing_keys) <= 5:
                    for key in missing_keys:
                        print(f"  - {key}")
                else:
                    for key in missing_keys[:5]:
                        print(f"  - {key}")
                    print(f"  ... and {len(missing_keys) - 5} more")

            if unexpected_keys:
                print(f"Unexpected keys when loading state dict: {len(unexpected_keys)} keys")
                if len(unexpected_keys) <= 5:
                    for key in unexpected_keys:
                        print(f"  - {key}")
                else:
                    for key in unexpected_keys[:5]:
                        print(f"  - {key}")
                    print(f"  ... and {len(unexpected_keys) - 5} more")

            if not missing_keys and not unexpected_keys:
                print("All keys loaded successfully!")

        except Exception as e:
            print(f"Warning: Could not load state dict: {e}")

        return model

    def _fix_pytorch_state_dict_keys(
        self, state_dict, model_config
    ):  # see openpi `BaseModelConfig, _fix_pytorch_state_dict_keys`
        """Fix state dict keys to match current model architecture."""
        import re

        fixed_state_dict = {}

        for key, value in state_dict.items():
            new_key = key

            # Handle layer norm structure changes: .weight -> .dense.weight + .dense.bias
            # For gemma expert layers
            if re.match(
                r"paligemma_with_expert\.gemma_expert\.model\.layers\.\d+\.(input_layernorm|post_attention_layernorm)\.weight",
                key,
            ):
                # Check if the model actually has adaRMS enabled for the expert
                expert_uses_adarms = getattr(
                    self.model.paligemma_with_expert.gemma_expert.config, "use_adarms", False
                )
                if expert_uses_adarms:
                    logging.warning(f"Skipping layer norm key (adaRMS mismatch): {key}")
                    continue

            if re.match(r"paligemma_with_expert\.gemma_expert\.model\.norm\.weight", key):
                # Check if the model actually has adaRMS enabled for the expert
                expert_uses_adarms = getattr(
                    self.model.paligemma_with_expert.gemma_expert.config, "use_adarms", False
                )
                if expert_uses_adarms:
                    logging.warning(f"Skipping norm key (adaRMS mismatch): {key}")
                    continue

            # Handle MLP naming changes for pi05
            # pi05 model expects time_mlp_*, but checkpoint might have action_time_mlp_*
            if key.startswith("action_time_mlp_in."):
                new_key = key.replace("action_time_mlp_in.", "time_mlp_in.")
            elif key.startswith("action_time_mlp_out."):
                new_key = key.replace("action_time_mlp_out.", "time_mlp_out.")
            # Also handle state_proj which shouldn't exist in pi05
            if key.startswith("state_proj."):
                logging.warning(f"Skipping state_proj key in pi05 mode: {key}")
                continue

            # Handle vision tower embedding layer potential differences
            if "patch_embedding" in key:
                # Some checkpoints might have this, but current model expects different structure
                logging.warning(f"Vision embedding key might need handling: {key}")

            fixed_state_dict[new_key] = value

        return fixed_state_dict

    def get_optim_params(self):
        if getattr(self.config, "train_scale_head_only", False):
            if self.model.scale_head is not None:
                return self.model.scale_head.parameters()
            if self.model.scale_in_chunk is not None:
                return self.model.scale_in_chunk.parameters()
        return self.parameters()

    def reset(self):
        """Reset internal state - called when environment resets."""
        self._action_queue = deque(maxlen=self.config.n_action_steps)
        self._queues = {
            ACTION: deque(maxlen=self.config.n_action_steps),
        }

    def init_rtc_processor(self):
        """Initialize RTC processor if RTC is enabled in config."""
        self.rtc_processor = None

        # Create processor if config provided
        # If RTC is not enabled - we can still track the denoising data
        if self.config.rtc_config is not None:
            self.rtc_processor = RTCProcessor(self.config.rtc_config)

            model_value = getattr(self, "model", None)
            if model_value is not None:
                model_value.rtc_processor = self.rtc_processor

    def _rtc_enabled(self) -> bool:
        return self.config.rtc_config is not None and self.config.rtc_config.enabled

    def _preprocess_images(self, batch: dict[str, Tensor]) -> tuple[list[Tensor], list[Tensor]]:
        """Preprocess images for the model.

        Images from LeRobot are typically in [B, C, H, W] format and normalized to [0, 1].
        PaliGemma expects images in [B, C, H, W] format and normalized to [-1, 1].
        """
        images = []
        img_masks = []

        # Get device from model parameters
        device = next(self.parameters()).device

        present_img_keys = [key for key in self.config.image_features if key in batch]
        missing_img_keys = [key for key in self.config.image_features if key not in batch]

        if len(present_img_keys) == 0:
            raise ValueError(
                f"All image features are missing from the batch. At least one expected. "
                f"(batch: {batch.keys()}) (image_features: {self.config.image_features})"
            )

        # Preprocess image features present in the batch
        for key in present_img_keys:
            img = batch[key]

            # Ensure tensor is on the same device as the model
            if img.device != device:
                img = img.to(device)

            # Ensure float32 dtype for consistency
            if img.dtype != torch.float32:
                img = img.to(torch.float32)

            # from openpi preprocess_observation_pytorch: Handle both [B, C, H, W] and [B, H, W, C] formats
            is_channels_first = img.shape[1] == 3  # Check if channels are in dimension 1

            if is_channels_first:
                # Convert [B, C, H, W] to [B, H, W, C] for processing
                img = img.permute(0, 2, 3, 1)

            # from openpi preprocess_observation_pytorch: Resize with padding if needed
            if img.shape[1:3] != self.config.image_resolution:
                img = resize_with_pad_torch(img, *self.config.image_resolution)

            # Normalize from [0,1] to [-1,1] as expected by siglip
            img = img * 2.0 - 1.0

            # from openpi preprocess_observation_pytorch: Convert back to [B, C, H, W] format if it was originally channels-first
            if is_channels_first:
                img = img.permute(0, 3, 1, 2)  # [B, H, W, C] -> [B, C, H, W]

            images.append(img)
            # Create mask (all ones for real images)
            bsize = img.shape[0]
            mask = torch.ones(bsize, dtype=torch.bool, device=device)
            img_masks.append(mask)

        # Create image features not present in the batch as fully 0 padded images
        for _num_empty_cameras in range(len(missing_img_keys)):
            img = torch.ones_like(img) * -1  # Padded with -1 for SigLIP
            mask = torch.zeros_like(mask)  # Mask is zero for empty cameras
            images.append(img)
            img_masks.append(mask)

        return images, img_masks

    def prepare_action(self, batch):
        """Pad action"""
        actions = pad_vector(batch[ACTION], self.config.max_action_dim)
        return actions

    @torch.no_grad()
    def select_action(self, batch: dict[str, Tensor]) -> Tensor:
        """Select a single action given environment observations."""
        assert not self._rtc_enabled(), (
            "RTC is not supported for select_action, use it with predict_action_chunk"
        )

        self.eval()

        # Action queue logic for n_action_steps > 1
        if len(self._action_queue) == 0:
            actions = self.predict_action_chunk(batch)[:, : self.config.n_action_steps]
            # Transpose to get shape (n_action_steps, batch_size, action_dim)
            self._action_queue.extend(actions.transpose(0, 1))

        return self._action_queue.popleft()

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict[str, Tensor], **kwargs: Unpack[ActionSelectKwargs]) -> Tensor:
        """Predict a chunk of actions given environment observations."""
        self.eval()

        # Prepare inputs
        images, img_masks = self._preprocess_images(batch)
        tokens, masks = batch[f"{OBS_LANGUAGE_TOKENS}"], batch[f"{OBS_LANGUAGE_ATTENTION_MASK}"]

        # Sample actions using the model (pass through RTC kwargs, no separate state needed for PI05)
        actions = self.model.sample_actions(images, img_masks, tokens, masks, **kwargs)

        # Unpad actions to actual action dimension
        original_action_dim = self.config.output_features[ACTION].shape[0]
        actions = actions[:, :, :original_action_dim]

        return actions

    def forward(self, batch: dict[str, Tensor], reduction: str = "mean") -> tuple[Tensor, dict]:
        """Run the batch through the model and compute the loss for training.

        Args:
            batch: Training batch containing observations and actions.
            reduction: How to reduce the loss. Options:
                - "mean": Return scalar mean loss (default, backward compatible)
                - "none": Return per-sample losses of shape (batch_size,) for RA-BC weighting
        """
        # Prepare inputs
        images, img_masks = self._preprocess_images(batch)
        tokens, masks = batch[f"{OBS_LANGUAGE_TOKENS}"], batch[f"{OBS_LANGUAGE_ATTENTION_MASK}"]

        actions = self.prepare_action(batch)

        # Compute loss (no separate state needed for PI05)
        losses = self.model.forward(images, img_masks, tokens, masks, actions)

        # Truncate losses to actual action dimensions
        original_action_dim = self.config.output_features[ACTION].shape[0]
        losses = losses[:, :, :original_action_dim]

        loss_dict = {
            "loss_per_dim": losses.mean(dim=[0, 1]).detach().cpu().numpy().tolist(),
        }

        # Scale head monitoring (compact): 3 mean scales + 3 t-slopes + 1 baseline + 3 branch diffs.
        # Both scale_head and scale_in_chunk populate _last_scales / _last_time / _last_branch_diffs
        # / _last_baseline_loss the same way, so one block handles both.
        _has_scale_logger = (
            self.model.scale_head is not None or self.model.scale_in_chunk is not None
        )
        if _has_scale_logger and hasattr(self.model, "_last_scales"):
            scales = self.model._last_scales  # [B, 3]
            t = self.model._last_time  # [B]
            loss_dict["scales/state_mean"] = scales[:, 0].mean().item()
            loss_dict["scales/vision_mean"] = scales[:, 1].mean().item()
            loss_dict["scales/prompt_mean"] = scales[:, 2].mean().item()

            # Slope of scale w.r.t. timestep t: cov(scale, t) / var(t)
            if t.numel() > 1:
                t_c = t - t.mean()
                var_t = t_c.pow(2).sum().clamp(min=1e-8)
                s_c = scales - scales.mean(dim=0, keepdim=True)
                slopes = (s_c * t_c.unsqueeze(-1)).sum(dim=0) / var_t
                loss_dict["scales/state_slope_t"] = slopes[0].item()
                loss_dict["scales/vision_slope_t"] = slopes[1].item()
                loss_dict["scales/prompt_slope_t"] = slopes[2].item()

            loss_dict["cfg/loss_baseline_fixed_1.0"] = self.model._last_baseline_loss.item()
            diffs = self.model._last_branch_diffs
            loss_dict["cfg/branch_diff_state"] = diffs[0].item()
            loss_dict["cfg/branch_diff_vision"] = diffs[1].item()
            loss_dict["cfg/branch_diff_prompt"] = diffs[2].item()

        if reduction == "none":
            # Return per-sample losses (B,) by averaging over time and action dims
            per_sample_loss = losses.mean(dim=(1, 2))
            loss_dict["loss"] = per_sample_loss.mean().item()
            return per_sample_loss, loss_dict
        else:
            # Default: return scalar mean loss
            loss = losses.mean()
            loss_dict["loss"] = loss.item()
            return loss, loss_dict

    def _get_default_peft_targets(self) -> dict[str, any]:
        """Return default PEFT target modules for PI0.5 fine-tuning."""
        common_projections = (
            "state_proj|action_in_proj|action_out_proj|action_time_mlp_in|action_time_mlp_out"
        )
        target_modules = rf"(.*\.gemma_expert\..*\.self_attn\.(q|v)_proj|model\.({common_projections}))"
        return {
            "target_modules": target_modules,
            "modules_to_save": [],
        }
