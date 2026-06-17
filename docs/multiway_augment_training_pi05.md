# PI0.5 Multiway CFG / Shapley Training Handoff

Date: 2026-06-17

This handoff is written for an agent porting the idea into
<https://github.com/starVLA/starVLA>. It is intentionally code-heavy. The
future agent should not need to know this LeRobot repo layout to understand the
core algorithm.

The most important part is the attention masking. The method is not just
"condition dropout"; it is deterministic 8-way branch training where every
branch sees the same noisy action chunk and target velocity, and branch
identity is defined by which conditioning modalities are visible to the action
queries.

## Core idea

We train/predict 8 velocity branches over the power set of:

```text
{state, vision, prompt}
```

The branch outputs are:

```text
v_svp, v_sv, v_sp, v_vp, v_s, v_v, v_p, v_o
```

where `o` means unconditional. We then compute Shapley modality contributions:

```text
phi_state, phi_vision, phi_prompt
```

and compose:

```text
v = v_o + s_state * phi_state + s_vision * phi_vision + s_prompt * phi_prompt
```

With all scales set to `1.0`, this exactly recovers the fully conditioned
branch:

```text
v_o + phi_state + phi_vision + phi_prompt == v_svp
```

That identity is the first test to port.

## Copyable core helpers

These are the minimum helpers the StarVLA agent should copy or reimplement.

```python
import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn


# Branch order is part of the API. Do not reorder unless every Shapley weight
# and every scale-head input is also changed.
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


# Rows are (state, vision, prompt).
# Columns are [v_svp, v_sv, v_sp, v_vp, v_s, v_v, v_p, v_o].
_SHAPLEY_PHI_WEIGHTS: tuple[tuple[float, ...], ...] = (
    (1 / 3, 1 / 6, 1 / 6, -1 / 3, 1 / 3, -1 / 6, -1 / 6, -1 / 3),
    (1 / 3, 1 / 6, -1 / 3, 1 / 6, -1 / 6, 1 / 3, -1 / 6, -1 / 3),
    (1 / 3, -1 / 3, 1 / 6, 1 / 6, -1 / 6, -1 / 6, 1 / 3, -1 / 3),
)


def shapley_phi(v_all: Tensor) -> Tensor:
    """Compute per-modality Shapley velocity contributions.

    Args:
        v_all: [B, 8, T, D] branch velocities in CFG_BRANCH_SPECS order.

    Returns:
        phi: [B, 3, T, D] for (state, vision, prompt).
    """
    w = torch.tensor(_SHAPLEY_PHI_WEIGHTS, dtype=v_all.dtype, device=v_all.device)
    return torch.einsum("mi,bitd->bmtd", w, v_all)


def assert_shapley_identity(v_all: Tensor, atol: float = 1e-5, rtol: float = 1e-5) -> None:
    """Fixed scales of 1.0 must recover the full branch."""
    phi = shapley_phi(v_all)
    composed = v_all[:, 7] + phi.sum(dim=1)
    torch.testing.assert_close(composed, v_all[:, 0], atol=atol, rtol=rtol)
```

## LeRobot-specific prompt/state split

LeRobot PI0.5 encodes state as text:

```text
Task: <task>, State: <discretized state values>;
Action:
```

The code below finds the `State:` marker in tokenized PaliGemma text and treats
everything before it as `prompt`, everything from marker to end as `state`.

StarVLA should probably not copy this exact marker approach because StarVLA
already has explicit `example["state"]`. Still, this snippet shows the exact
logic our branch masks used.

```python
# PaliGemma token ids for ", State" + ":".
PI05_STATE_MARKER_TOKEN_IDS = (235269, 3040, 235292)


def find_prompt_state_lengths_from_tokens(tokens: Tensor, masks: Tensor) -> tuple[Tensor, Tensor]:
    """Find prompt/state lengths in tokenized PI0.5 text.

    Args:
        tokens: [B, L] token ids.
        masks: [B, L] bool, True where valid.

    Returns:
        prompt_lens: [B], valid tokens before "State:".
        state_lens: [B], valid tokens from "State:" to end.
    """
    t0, t1, t2 = PI05_STATE_MARKER_TOKEN_IDS
    bsize, seqlen = tokens.shape
    valid_lens = masks.to(dtype=torch.long).sum(dim=1)

    if seqlen < 3:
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

    prompt_lens = torch.where(has_marker, first_marker_idx, valid_lens)
    state_lens = torch.where(has_marker, valid_lens - first_marker_idx, torch.zeros_like(valid_lens))
    return prompt_lens, state_lens
```

For StarVLA, replace this with explicit masks:

```python
encoder_modality_masks = {
    "vision": vision_token_mask,  # [B, L_encoder]
    "prompt": prompt_token_mask,  # [B, L_encoder]
}
state_token_mask = ...            # [B, L_action_sequence], if state is a token
```

## Branch prefix-drop mask

This is the exact LeRobot helper that turns modality boundaries into
branch-specific prefix drops.

In LeRobot:

- prefix positions `< prefix_lang_start` are vision
- language positions from `prefix_lang_start` to `prefix_lang_start+prompt_len`
  are prompt
- language positions from `prefix_lang_start+prompt_len` onward are state

Output shape:

```text
[B, 8, prefix_len]
```

where `True` means "this branch must not attend to this prefix key".

```python
def build_cfg_branch_drop_prefix_masks(
    prefix_len: int,
    prefix_lang_start: int,
    prompt_lens: Tensor,
) -> Tensor:
    """Return per-branch prefix key drop masks for 8-way CFG.

    Returns:
        Tensor[B, 8, prefix_len], True where branch cannot attend to prefix key.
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
```

StarVLA equivalent for VLM encoder tokens:

```python
def build_starvla_encoder_branch_masks(
    encoder_attention_mask: Tensor,
    encoder_modality_masks: dict[str, Tensor],
) -> Tensor:
    """Build per-branch encoder masks for StarVLA batch-repeat implementation.

    Args:
        encoder_attention_mask: [B, L], True for valid encoder tokens.
        encoder_modality_masks:
            "vision": [B, L], True for image-derived tokens.
            "prompt": [B, L], True for instruction/text tokens.

    Returns:
        branch_encoder_masks: [B, 8, L], True means token is visible.

    Notes:
        State is not part of this encoder mask if StarVLA keeps state inside the
        action head. Drop state separately in the action-head sequence.
    """
    B, L = encoder_attention_mask.shape
    visible = []
    vision_mask = encoder_modality_masks["vision"]
    prompt_mask = encoder_modality_masks["prompt"]

    for _, keep, _ in CFG_BRANCH_SPECS:
        keep_state, keep_vision, keep_prompt = keep
        mask = encoder_attention_mask.clone()
        if not keep_vision:
            mask &= ~vision_mask
        if not keep_prompt:
            mask &= ~prompt_mask
        visible.append(mask)

    return torch.stack(visible, dim=1)  # [B, 8, L]
```

## Minimal `make_att_2d_masks`

LeRobot's mask builder takes a 1D block id mask and padding mask. This is a
minimal version sufficient to understand the later snippets.

```python
def make_att_2d_masks(pad_masks: Tensor, att_masks: Tensor) -> Tensor:
    """Build a block-style attention mask.

    Args:
        pad_masks: [B, L], True for valid tokens.
        att_masks: [B, L], cumulative block markers.

    Returns:
        att_2d: [B, L, L], True means query can attend to key.

    Semantics used by PI0.5:
        att_masks is a sequence of 0/1 markers. Its cumulative sum defines
        attention blocks. A query can attend keys whose cumulative block id is
        <= the query's cumulative block id. Padding is always blocked.
    """
    block_ids = torch.cumsum(att_masks.to(torch.long), dim=1)
    causal_block = block_ids[:, :, None] >= block_ids[:, None, :]
    valid = pad_masks[:, :, None] & pad_masks[:, None, :]
    return causal_block & valid
```

## Training attention mask construction

This is the most important LeRobot training snippet. It duplicates the action
suffix 8 times, prevents cross-branch suffix attention, and applies
branch-specific prefix drops.

The surrounding model-specific variables are:

```text
prefix_embs:       [B, prefix_len, width]
prefix_pad_masks:  [B, prefix_len]
prefix_att_masks:  [B, prefix_len]
suffix_embs:       [B, chunk_size, width]
suffix_pad_masks:  [B, chunk_size]
suffix_att_masks:  [B, chunk_size]
tokens, masks:     language ids/masks, LeRobot-specific
```

Copy this logic even if the implementation details differ.

```python
use_cfg = True
chunk_size = x_t.shape[1]
prefix_len = prefix_pad_masks.shape[1]
num_lang_tokens = tokens.shape[1]
prefix_lang_start = prefix_len - num_lang_tokens

if use_cfg:
    n_blocks = CFG_NUM_BRANCHES
    suffix_embs = torch.cat([suffix_embs] * n_blocks, dim=1)
    suffix_pad_masks = torch.cat([suffix_pad_masks] * n_blocks, dim=1)
    suffix_att_masks = torch.cat([suffix_att_masks] * n_blocks, dim=1)

pad_masks = torch.cat([prefix_pad_masks, suffix_pad_masks], dim=1)
att_masks = torch.cat([prefix_att_masks, suffix_att_masks], dim=1)
att_2d_masks = make_att_2d_masks(pad_masks, att_masks)

if use_cfg:
    prompt_lens, _ = find_prompt_state_lengths_from_tokens(tokens, masks)
    bsize = tokens.shape[0]
    K = att_2d_masks.shape[-1]
    key_positions_1d = torch.arange(K, device=att_2d_masks.device, dtype=torch.long)

    # Isolate suffix queries and restrict each branch to its own suffix + prefix only.
    total_suffix = n_blocks * chunk_size
    suffix_slice = slice(prefix_len, prefix_len + total_suffix)
    suffix_queries = att_2d_masks[:, suffix_slice, :].reshape(
        bsize, n_blocks, chunk_size, K
    ).clone()

    is_any_suffix = (key_positions_1d >= prefix_len) & (
        key_positions_1d < prefix_len + total_suffix
    )
    branch_ids = torch.arange(n_blocks, device=att_2d_masks.device)
    own_start = prefix_len + branch_ids * chunk_size
    own_end = own_start + chunk_size
    own_suffix = (key_positions_1d[None, :] >= own_start[:, None]) & (
        key_positions_1d[None, :] < own_end[:, None]
    )  # [8, K]

    # Keep prefix keys and own suffix keys. Drop all other suffix blocks.
    suffix_queries &= (~is_any_suffix | own_suffix)[None, :, None, :]

    # Apply branch-specific modality drops over prefix keys.
    prefix_drop = build_cfg_branch_drop_prefix_masks(
        prefix_len=prefix_len,
        prefix_lang_start=prefix_lang_start,
        prompt_lens=prompt_lens,
    )  # [B, 8, prefix_len]
    branch_drop = F.pad(prefix_drop, (0, K - prefix_len))  # [B, 8, K]
    suffix_queries &= ~branch_drop[:, :, None, :]

    att_2d_masks[:, suffix_slice, :] = suffix_queries.reshape(bsize, total_suffix, K)
```

Critical rules enforced above:

```text
prefix -> prefix: allowed by base mask
suffix branch i -> prefix: allowed except dropped modalities
suffix branch i -> suffix branch i: allowed
suffix branch i -> suffix branch j: blocked for i != j
```

## Scale-in-chunk head and mask extension

This is the tiny learned scale-token head. It is useful mostly as a diagnostic
or a later-stage learned modulation experiment. The branch machinery should be
implemented first.

```python
class CFGScaleInChunkHead(nn.Module):
    """Predict (s_state, s_vision, s_prompt) as extra suffix tokens."""

    def __init__(self, width: int):
        super().__init__()
        self.queries = nn.Parameter(torch.zeros(3, width))
        nn.init.normal_(self.queries, std=0.02)

        self.proj_state = nn.Linear(width, 1)
        self.proj_vision = nn.Linear(width, 1)
        self.proj_prompt = nn.Linear(width, 1)
        for layer in (self.proj_state, self.proj_vision, self.proj_prompt):
            nn.init.zeros_(layer.weight)
            nn.init.constant_(layer.bias, math.log(math.e - 1))

    def queries_for_batch(self, bsize: int, dtype: torch.dtype, device: torch.device) -> Tensor:
        return self.queries.to(dtype=dtype, device=device).unsqueeze(0).expand(bsize, -1, -1)

    def scales_from_hidden(self, hidden: Tensor) -> Tensor:
        h = hidden.to(dtype=torch.float32)
        s_state = F.softplus(self.proj_state(h[:, 0]).squeeze(-1))
        s_vision = F.softplus(self.proj_vision(h[:, 1]).squeeze(-1))
        s_prompt = F.softplus(self.proj_prompt(h[:, 2]).squeeze(-1))
        return torch.stack([s_state, s_vision, s_prompt], dim=-1)
```

This function appends 3 scale-token rows/columns to an already-built attention
mask. It supports both training and inference shapes.

```python
def extend_att_mask_for_scale_tokens(
    base_att_2d: Tensor,
    prefix_len: int,
    total_action_suffix: int,
    n_scale: int = 3,
) -> Tensor:
    """Extend an attention mask by scale-token rows and columns.

    Accepted shapes:
        training:  [B, prefix_len + total_action_suffix,
                       prefix_len + total_action_suffix]
        inference: [B, total_action_suffix,
                       prefix_len + total_action_suffix]

    Rules:
        scale rows -> prefix: allowed
        scale rows -> action suffix: blocked
        scale rows -> scale rows: allowed
        action rows -> scale cols: blocked
        prefix rows -> scale cols: blocked when square/training
    """
    device = base_att_2d.device
    L_full = prefix_len + total_action_suffix
    B, Q, K = base_att_2d.shape
    assert K == L_full, f"key-dim {K} != prefix_len {prefix_len} + action {total_action_suffix}"

    new_K = K + n_scale
    new_Q = Q + n_scale

    out = torch.zeros((B, new_Q, new_K), dtype=torch.bool, device=device)
    out[:, :Q, :K] = base_att_2d

    # Scale query rows occupy [Q:new_Q, :].
    out[:, Q:new_Q, :prefix_len] = True
    out[:, Q:new_Q, K:new_K] = True

    # Everything else into scale columns remains blocked.
    return out
```

Training append logic:

```python
scale_token_count = 0
if use_cfg and self.scale_in_chunk is not None:
    scale_token_count = 3
    scale_queries = self.scale_in_chunk.queries_for_batch(
        bsize, dtype=suffix_embs.dtype, device=suffix_embs.device
    )  # [B, 3, width]
    suffix_embs = torch.cat([suffix_embs, scale_queries], dim=1)
    att_2d_masks = extend_att_mask_for_scale_tokens(
        att_2d_masks,
        prefix_len=prefix_len,
        total_action_suffix=total_suffix,
        n_scale=scale_token_count,
    )
    extra_pad = torch.ones(
        bsize,
        scale_token_count,
        dtype=pad_masks.dtype,
        device=pad_masks.device,
    )
    pad_masks = torch.cat([pad_masks, extra_pad], dim=1)
```

After forward, split scale tokens before reshaping branch action outputs:

```python
total_suffix_tokens = suffix_out.shape[1]
scale_hidden = None
if scale_token_count > 0:
    scale_hidden = suffix_out[:, -scale_token_count:]  # [B, 3, width]
    action_suffix_out = suffix_out[:, : total_suffix_tokens - scale_token_count]
else:
    action_suffix_out = suffix_out

suffix_out_4 = action_suffix_out.reshape(B, n_blocks, chunk_size, -1)
v_all = action_out_proj(suffix_out_4)  # [B, 8, chunk_size, action_dim]
```

## Loss code

Base 8-way branch training:

```python
u_t_expanded = u_t.unsqueeze(1).expand(-1, CFG_NUM_BRANCHES, -1, -1)
loss_per_branch = F.mse_loss(u_t_expanded, v_all, reduction="none")
loss = loss_per_branch.mean(dim=1)  # LeRobot wrapper reduces later
```

Scale-in-chunk composition loss:

```python
scales = self.scale_in_chunk.scales_from_hidden(scale_hidden)  # [B, 3]
phi = shapley_phi(v_all)                                      # [B, 3, T, D]
v_o = v_all[:, 7]                                             # [B, T, D]
s = scales[:, :, None, None]                                  # [B, 3, 1, 1]
v_combined = v_o + (s * phi).sum(dim=1)                       # [B, T, D]

composition_loss = F.mse_loss(u_t, v_combined, reduction="none")

per_branch_w = float(getattr(self.config, "scale_in_chunk_per_branch_loss_weight", 0.0))
if per_branch_w > 0:
    u_t_expanded = u_t.unsqueeze(1).expand(-1, CFG_NUM_BRANCHES, -1, -1)
    per_branch_mse = F.mse_loss(
        u_t_expanded, v_all, reduction="none"
    ).mean(dim=1)
    loss = composition_loss + per_branch_w * per_branch_mse
else:
    loss = composition_loss
```

MLP scale-head input, if scale-in-chunk is too much to port first:

```python
def build_branch_feats(v_all: Tensor) -> Tensor:
    """Input to the older MLP scale head.

    v_all shape: [B, 8, T, D]
    """
    v_s = v_all[:, 4]
    v_v = v_all[:, 5]
    v_p = v_all[:, 6]
    v_o = v_all[:, 7]
    d_s = (v_s - v_o).mean(dim=1)
    d_v = (v_v - v_o).mean(dim=1)
    d_p = (v_p - v_o).mean(dim=1)
    v_o_pool = v_o.mean(dim=1)
    return torch.cat([d_s, d_v, d_p, v_o_pool], dim=-1)


class CFGScaleHead(nn.Module):
    def __init__(self, action_dim: int, time_dim: int, head_hidden_dim: int = 256):
        super().__init__()
        self.branch_proj = nn.Linear(4 * action_dim, head_hidden_dim)
        self.time_proj = nn.Linear(time_dim, head_hidden_dim)
        self.mlp = nn.Sequential(
            nn.Linear(head_hidden_dim * 2, head_hidden_dim),
            nn.SiLU(),
            nn.Linear(head_hidden_dim, head_hidden_dim),
            nn.SiLU(),
            nn.Linear(head_hidden_dim, 3),
        )
        nn.init.normal_(self.mlp[-1].weight, std=1e-4)
        nn.init.constant_(self.mlp[-1].bias, math.log(math.e - 1))

    def forward(self, branch_feats: Tensor, timestep_emb: Tensor) -> Tensor:
        b = self.branch_proj(branch_feats)
        t = self.time_proj(timestep_emb)
        return F.softplus(self.mlp(torch.cat([b, t], dim=-1)))
```

## Inference branch mask code

LeRobot inference caches the prefix, then only sends suffix queries into the
expert. That creates a rectangular mask:

```text
[B, total_suffix_queries, prefix_len + total_suffix_keys]
```

This snippet is the important part of `denoise_step`.

```python
suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = self.embed_suffix(
    x_t, timestep
)
chunk_size = x_t.shape[1]
batch_size = prefix_pad_masks.shape[0]
prefix_len = prefix_pad_masks.shape[1]
n_blocks = CFG_NUM_BRANCHES

prefix_lang_start = cfg_info["prefix_lang_start"]
prompt_lens = cfg_info["prompt_lens"]

suffix_embs_cfg = torch.cat([suffix_embs] * n_blocks, dim=1)
suffix_pad_masks_cfg = torch.cat([suffix_pad_masks] * n_blocks, dim=1)
suffix_att_masks_cfg = torch.cat([suffix_att_masks] * n_blocks, dim=1)
total_suffix = n_blocks * chunk_size

# Build prefix attention: [B, total_suffix, prefix_len].
prefix_pad_2d = prefix_pad_masks[:, None, :].expand(
    batch_size, total_suffix, prefix_len
).clone()

branch_drop = build_cfg_branch_drop_prefix_masks(
    prefix_len=prefix_len,
    prefix_lang_start=prefix_lang_start,
    prompt_lens=prompt_lens,
)  # [B, 8, prefix_len]

block_drop = branch_drop.unsqueeze(2).expand(
    -1, -1, chunk_size, -1
).reshape(batch_size, total_suffix, prefix_len)
prefix_pad_2d &= ~block_drop

# Build suffix-to-suffix attention, then restrict cross-branch attention.
suffix_att_2d = make_att_2d_masks(suffix_pad_masks_cfg, suffix_att_masks_cfg)
suffix_att_2d = suffix_att_2d.clone()
for i in range(n_blocks):
    for j in range(n_blocks):
        if i != j:
            suffix_att_2d[
                :,
                i * chunk_size:(i + 1) * chunk_size,
                j * chunk_size:(j + 1) * chunk_size,
            ] = False

full_att_2d = torch.cat([prefix_pad_2d, suffix_att_2d], dim=2)

scale_token_count = 0
if self.scale_in_chunk is not None:
    scale_token_count = 3
    scale_queries = self.scale_in_chunk.queries_for_batch(
        batch_size, dtype=suffix_embs_cfg.dtype, device=suffix_embs_cfg.device
    )
    suffix_embs_cfg = torch.cat([suffix_embs_cfg, scale_queries], dim=1)
    extra_pad = torch.ones(
        batch_size,
        scale_token_count,
        dtype=suffix_pad_masks_cfg.dtype,
        device=suffix_pad_masks_cfg.device,
    )
    suffix_pad_masks_cfg = torch.cat([suffix_pad_masks_cfg, extra_pad], dim=1)
    full_att_2d = extend_att_mask_for_scale_tokens(
        full_att_2d,
        prefix_len=prefix_len,
        total_action_suffix=total_suffix,
        n_scale=scale_token_count,
    )

prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
position_ids = prefix_offsets + torch.cumsum(suffix_pad_masks_cfg, dim=1) - 1
```

After forward:

```python
suffix_out = outputs_embeds[1].to(dtype=torch.float32)

scale_hidden = None
if scale_token_count > 0:
    scale_hidden = suffix_out[:, -scale_token_count:]
    action_suffix_out = suffix_out[:, : suffix_out.shape[1] - scale_token_count]
else:
    action_suffix_out = suffix_out

suffix_out_blocks = action_suffix_out.reshape(batch_size, n_blocks, chunk_size, -1)
v_all = self.action_out_proj(suffix_out_blocks)

phi = shapley_phi(v_all)
v_o = v_all[:, 7]

if self.scale_in_chunk is not None:
    scales = self.scale_in_chunk.scales_from_hidden(scale_hidden)
elif self.scale_head is not None:
    branch_feats = build_branch_feats(v_all)
    scales = self.scale_head(branch_feats, adarms_cond.to(dtype=torch.float32))
else:
    scales = torch.tensor(
        [cfg_info["scale_state"], cfg_info["scale_vision"], cfg_info["scale_prompt"]],
        dtype=torch.float32,
        device=v_all.device,
    ).unsqueeze(0).expand(batch_size, -1)

s = scales[:, :, None, None]
v_t = v_o + (s * phi).sum(dim=1)
```

## Attention mask sanity checks and visualization

This is the part most worth porting directly. The following functions are
standalone and do not depend on LeRobot.

### Rule checks

```python
def check_multiway_sic_mask(
    att_2d_masks: Tensor,
    prefix_len: int,
    chunk_size: int,
    n_blocks: int = 8,
    n_scale: int = 3,
    sample: int = 0,
) -> dict[str, bool]:
    """Check the scale-in-chunk attention rules.

    Args:
        att_2d_masks: [B, L, L] training mask, True means allowed.

    Returns:
        Dict of rule name -> bool. All should be True.
    """
    mm = att_2d_masks[sample]
    total_suffix = n_blocks * chunk_size
    L_expected = prefix_len + total_suffix + n_scale
    assert mm.shape == (L_expected, L_expected), (mm.shape, L_expected)

    scale_rows = slice(prefix_len + total_suffix, L_expected)
    action_rows = slice(prefix_len, prefix_len + total_suffix)

    checks = {
        "scale rows -> prefix allowed": bool(mm[scale_rows, :prefix_len].all().item()),
        "scale rows -> action blocked": bool((~mm[scale_rows, action_rows]).all().item()),
        "scale rows -> scale rows mutual": bool(mm[scale_rows, scale_rows].all().item()),
        "action rows -> scale cols blocked": bool((~mm[action_rows, scale_rows]).all().item()),
    }

    for b in range(n_blocks):
        own = slice(prefix_len + b * chunk_size, prefix_len + (b + 1) * chunk_size)
        own_ok = mm[own, own].all().item()
        checks[f"branch {b} own suffix allowed"] = bool(own_ok)
        for j in range(n_blocks):
            if j == b:
                continue
            other = slice(prefix_len + j * chunk_size, prefix_len + (j + 1) * chunk_size)
            cross_ok = (~mm[own, other]).all().item()
            checks[f"branch {b} -> branch {j} blocked"] = bool(cross_ok)

    return checks


def print_mask_checks(checks: dict[str, bool]) -> None:
    for name, ok in checks.items():
        tag = "OK" if ok else "FAIL"
        print(f"[{tag}] {name}: {ok}")
```

### Plotting code

```python
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle


def plot_multiway_sic_mask(
    att_2d_masks: Tensor,
    prefix_len: int,
    chunk_size: int,
    outdir: str | Path,
    n_blocks: int = 8,
    n_scale: int = 3,
    sample: int = 0,
) -> None:
    """Save full and zoomed attention-mask visualizations.

    Black means allowed. White means blocked.
    """
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    mm = att_2d_masks[sample].detach().cpu()
    total_suffix = n_blocks * chunk_size
    L = mm.shape[0]
    scale_start = prefix_len + total_suffix
    assert L == scale_start + n_scale, (L, scale_start + n_scale)

    def add_box(ax, x0, y0, w, h, color, label=None):
        ax.add_patch(Rectangle((x0, y0), w, h, fill=False, edgecolor=color, linewidth=1.2))
        if label:
            ax.text(
                x0 + w / 2,
                max(y0 - 2, 0),
                label,
                color=color,
                fontsize=8,
                ha="center",
                va="bottom",
            )

    fig, ax = plt.subplots(figsize=(14, 14))
    ax.imshow(mm.numpy(), cmap="gray_r", interpolation="nearest", aspect="equal")

    add_box(ax, 0, 0, prefix_len, prefix_len, "blue", f"prefix ({prefix_len})")
    for b in range(n_blocks):
        s0 = prefix_len + b * chunk_size
        add_box(ax, s0, s0, chunk_size, chunk_size, "green", f"b{b}")

    add_box(ax, scale_start, scale_start, n_scale, n_scale, "red", f"scales ({n_scale})")
    add_box(ax, scale_start, prefix_len, n_scale, total_suffix, "red", None)
    add_box(ax, prefix_len, scale_start, total_suffix, n_scale, "red", None)

    ax.set_title(
        f"Attention mask sample={sample}, L={L}\\n"
        f"prefix={prefix_len}, branches={n_blocks}, chunk={chunk_size}, scale={n_scale}\\n"
        "black = allowed, white = blocked"
    )
    ax.set_xlabel("key position")
    ax.set_ylabel("query position")
    fig.tight_layout()
    fig.savefig(outdir / "sic_attn_full.png", dpi=120)
    plt.close(fig)

    zoom_size = min(80, total_suffix) + n_scale
    z0 = L - zoom_size
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.imshow(mm[z0:L, z0:L].numpy(), cmap="gray_r", interpolation="nearest", aspect="equal")
    scale_local = zoom_size - n_scale
    add_box(ax, scale_local, scale_local, n_scale, n_scale, "red", "scales")
    ax.set_title(
        f"Zoom: last {zoom_size} rows/cols. "
        "Scale block should be mutual; action-scale should be blocked."
    )
    fig.tight_layout()
    fig.savefig(outdir / "sic_attn_zoom.png", dpi=120)
    plt.close(fig)
```

### Synthetic unit-test mask

This creates a fake training mask with the same layout, then verifies and plots
it. Use this before involving a real model.

```python
def build_synthetic_multiway_sic_mask(
    prefix_len: int = 20,
    chunk_size: int = 5,
    n_blocks: int = 8,
    n_scale: int = 3,
    batch_size: int = 1,
) -> Tensor:
    """Build a fake mask with correct block structure for unit tests."""
    total_suffix = n_blocks * chunk_size
    L0 = prefix_len + total_suffix
    L = L0 + n_scale
    m = torch.zeros(batch_size, L, L, dtype=torch.bool)

    # Prefix self attention.
    m[:, :prefix_len, :prefix_len] = True

    # Branch suffix attention: each branch sees prefix and its own suffix only.
    for b in range(n_blocks):
        q = slice(prefix_len + b * chunk_size, prefix_len + (b + 1) * chunk_size)
        m[:, q, :prefix_len] = True
        m[:, q, q] = True

    # Scale rows see prefix and scale rows, but no action suffix.
    scale = slice(L0, L)
    m[:, scale, :prefix_len] = True
    m[:, scale, scale] = True

    return m


if __name__ == "__main__":
    m = build_synthetic_multiway_sic_mask()
    checks = check_multiway_sic_mask(m, prefix_len=20, chunk_size=5)
    print_mask_checks(checks)
    assert all(checks.values())
    plot_multiway_sic_mask(m, prefix_len=20, chunk_size=5, outdir="/tmp/sic_attn_debug")
```

## How this maps to StarVLA

StarVLA's public `QwenPI` path is structurally different from LeRobot PI0.5:

```text
examples -> Qwen-VL hidden states -> LayerwiseFlowmatchingActionHead
```

Current StarVLA `LayerwiseFlowmatchingActionHead` already has:

```text
state_encoder(state)
action_encoder(noisy_actions, timestep)
future_tokens
cross-attention DiT over vl_embs_list
action_decoder(...)
```

So the port should be inside the action head, not as a LeRobot-style policy
wrapper.

Recommended StarVLA branch implementation:

1. Add branch helpers and `shapley_phi`.
2. Add a branch velocity function returning `[B, 8, T, D]`.
3. Start with batch-repeat over branches because it avoids cross-branch
   self-attention by construction.
4. Pass branch-specific encoder masks into every DiT cross-attention layer.
5. Drop state either by masking state tokens in the action sequence or by using
   a same-shape null state embedding. Do not remove the state token and change
   sequence length.
6. Only after fixed-scale 8-way works, add MLP scale head or scale-in-chunk.

Batch-repeat sketch for StarVLA:

```python
def predict_velocity_branches_starvla(
    self,
    vl_embs_list: list[Tensor],
    noisy_actions: Tensor,
    timesteps: Tensor,
    state: Tensor | None,
    encoder_attention_mask: Tensor,
    encoder_modality_masks: dict[str, Tensor],
) -> Tensor:
    """Return v_all [B, 8, T, D] for StarVLA action head."""
    B, T, D = noisy_actions.shape
    K = CFG_NUM_BRANCHES

    action_rep = noisy_actions[:, None].expand(B, K, T, D).reshape(B * K, T, D)
    t_rep = timesteps[:, None].expand(B, K).reshape(B * K)

    vl_rep = [
        h[:, None].expand(B, K, h.shape[1], h.shape[2]).reshape(B * K, h.shape[1], h.shape[2])
        for h in vl_embs_list
    ]

    enc_branch = build_starvla_encoder_branch_masks(
        encoder_attention_mask=encoder_attention_mask,
        encoder_modality_masks=encoder_modality_masks,
    )  # [B, 8, L]
    enc_rep = enc_branch.reshape(B * K, enc_branch.shape[-1])

    state_rep = None
    if state is not None:
        # Same shape for every branch. Use null state for branches without state
        # unless/until the action-head DiT supports a self-attention mask over
        # state/action tokens.
        state_exp = state[:, None].expand(B, K, *state.shape[1:]).clone()
        for branch_id, (_, keep, _) in enumerate(CFG_BRANCH_SPECS):
            keep_state, _, _ = keep
            if not keep_state:
                state_exp[:, branch_id] = 0
        state_rep = state_exp.reshape(B * K, *state.shape[1:])

    pred_rep = self.predict_velocity_single_internal(
        vl_embs_list=vl_rep,
        noisy_actions=action_rep,
        timesteps=t_rep,
        state=state_rep,
        encoder_attention_mask=enc_rep,
    )  # [B*8, T, D]

    return pred_rep.reshape(B, K, T, D)
```

The key missing StarVLA plumbing is likely mask use inside the DiT
cross-attention. If `encoder_attention_mask` is accepted by a wrapper but never
used in the attention block, the whole method silently fails. Verify this with
unit tests and by plotting masks.

## StarVLA sanity tests

The future agent should implement these before training:

```python
def test_shapley_identity():
    v_all = torch.randn(2, 8, 4, 7)
    assert_shapley_identity(v_all)


def test_fixed_scale_one_equals_full_branch():
    v_all = torch.randn(2, 8, 4, 7)
    phi = shapley_phi(v_all)
    v = v_all[:, 7] + phi.sum(dim=1)
    torch.testing.assert_close(v, v_all[:, 0])


def test_fixed_scale_zero_equals_uncond():
    v_all = torch.randn(2, 8, 4, 7)
    phi = shapley_phi(v_all)
    scales = torch.zeros(2, 3)
    v = v_all[:, 7] + (scales[:, :, None, None] * phi).sum(dim=1)
    torch.testing.assert_close(v, v_all[:, 7])


def test_sic_mask_rules():
    m = build_synthetic_multiway_sic_mask(prefix_len=16, chunk_size=4)
    checks = check_multiway_sic_mask(m, prefix_len=16, chunk_size=4)
    assert all(checks.values()), checks
```

Also add a model-level debug mode that saves:

```python
self._debug_attn_2d_masks = att_2d_masks.detach().cpu()
self._debug_prefix_len = prefix_len
self._debug_chunk_size = chunk_size
self._debug_prompt_lens = prompt_lens.detach().cpu()
```

or the StarVLA equivalent:

```python
self._debug_encoder_branch_masks = enc_branch.detach().cpu()
self._debug_action_self_masks = action_self_mask.detach().cpu()
self._debug_branch_names = [name for name, _, _ in CFG_BRANCH_SPECS]
```

Then plot those masks before launching any long run.

## Experimental caveats to preserve

The code worked as a faithful decomposition, but the learned scale head was not
a reliable OOD adaptation knob.

Observed results in our runs:

```text
prompt ablation: phi_prompt dropped to about 49% of baseline
mismatched prompt/scene: phi_prompt rotated away from phi_vision
scale-in-chunk cotrain: strong in-distribution LIBERO result
LIBERO-Pro: learned scale head ~= fixed scale 1.0
libero-plus retrofit scale head: much worse than fixed/base runs
```

The robust claim:

```text
8-way modality-conditional branch training plus Shapley composition is useful.
```

The claim not supported by our OOD eval:

```text
learned per-modality scales are a reliable OOD adaptation mechanism.
```

Therefore, the StarVLA agent should port and validate fixed-scale 8-way branch
training first. Learned scale heads should be treated as optional diagnostics
until they beat fixed `scale=1.0` on the same checkpoint.

## What not to do

- Do not implement only random condition dropout and call it Shapley multiway.
- Do not remove state tokens in no-state branches if that changes token
  positions or sequence length.
- Do not let scale tokens affect branch velocity predictions.
- Do not skip mask visualization.
- Do not claim learned scales help unless compared to fixed scale `1.0` on the
  same checkpoint.
- Do not guess image/text token boundaries in Qwen-VL. Expose and test them.

## Minimal implementation order for StarVLA

1. Copy `CFG_BRANCH_SPECS`, `shapley_phi`, and Shapley identity tests.
2. Add branch-repeat velocity prediction in `LayerwiseFlowmatchingActionHead`.
3. Expose Qwen-VL encoder modality masks for vision/prompt.
4. Verify DiT cross-attention actually consumes the branch encoder masks.
5. Implement state drop with same-shape null state or true self-attention mask.
6. Add fixed-scale inference and verify `scale=1.0 == v_svp`.
7. Add mask save + `plot_multiway_sic_mask` or equivalent visualizer.
8. Run a tiny smoke train.
9. Add MLP scale head if needed.
10. Add scale-in-chunk only after action self-attention masks are correct.
