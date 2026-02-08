# PI0.5 Classifier-Free Guidance (CFG) – Implementation Plan

## 1. Current Model Summary

### 1.1 Architecture
- **PI05Pytorch** (`modeling_pi05.py`): vision–language–action model; diffusion over **action chunks** conditioned on **prefix** (vision + language).
- **Sequence layout**: `[prefix | suffix]` = `[image_1_embs | image_2_embs | ... | language_embs | action_embs]`.
- **Prefix** is built in `embed_prefix()`: one or more image embeddings (SigLIP), then language embeddings (Gemma `embed_tokens`). All prefix positions use `att_masks = 0` (one block: full mutual attention).
- **Suffix** is built in `embed_suffix()`: noisy action + time; `att_masks = [1, 0, 0, ..., 0]` so action tokens form a block that can attend to the full prefix and causally within themselves.
- **Attention**: `make_att_2d_masks(pad_masks, att_masks)` builds a `[B, N, N]` mask where `att_2d[q, k] = True` means query position `q` can attend to key position `k`. Converted to 4D and passed as `attention_mask` (0.0 = attend, `OPENPI_ATTENTION_MASK_VALUE` = block).

### 1.2 Condition Types in the Code
- **Vision**: one or more image segments in `embed_prefix` (each `img_emb` is one segment).
- **Text**: language segment (text tokens). In the current pipeline, **proprioceptive state is folded into the language prompt** (“Task: …, State: …; \nAction: ”), so there is no separate state segment yet.
- **State (proprio)**: For **three-way CFG (vision, text, state)** we need **three distinct prefix segments**. So **state must be a separate segment** in the prefix: add a state embedding (e.g. linear/MLP from state vector to a fixed number of tokens) and append it in `embed_prefix` as its own segment. Processor must provide state separately. Prefix order is then e.g. `[vision | text | state]` (or `[vision | state | text]` — fix one convention).

---

## 2. Training: CFG by Dropping Conditions via Attention Mask

### 2.1 Idea
- For each batch element and each condition type, sample **drop** with probability `p_drop` (e.g. 0.1).
- When a condition is “dropped”, the **action tokens must not attend to that condition’s tokens**. Condition–condition attention is unchanged (we only mask **condition → action** interaction by masking **action (query) → condition (key)**).
- Implement by building the usual causal+prefix 2D mask, then for each batch index `b` and each dropped condition segment `(start, end)`, set `att_2d[b, action_start:action_end, start:end] = False`.

### 2.2 Required Changes

#### 2.2.1 Config (`configuration_pi05.py`)
- Add:
  - `cfg_drop_prob_vision: float = 0.1`
  - `cfg_drop_prob_text: float = 0.1` (language segment).
  - `cfg_drop_prob_state: float = 0.1` (proprio segment; requires state as separate prefix segment).
  - `cfg_drop_prob_all: float = 0.0` (optional; when > 0, with this probability force **drop-all** for a batch element, i.e. drop vision, text, and state so the action sees no prefix).
  - `cfg_enabled: bool = False` (off by default for backward compatibility).

#### 2.2.2 Segment boundaries from `embed_prefix`
- **Current**: `embed_prefix` returns `(prefix_embs, prefix_pad_masks, prefix_att_masks)` with no segment info.
- **Change**: Also return **prefix segment boundaries** so the forward pass knows which key positions belong to which condition.
  - Option A: Return a list of `(start_idx, end_idx)` per segment, e.g. `[(0, n1), (n1, n1+n2), (n1+n2, prefix_len)]` for [img1, img2, lang].
  - Option B: Return `prefix_segment_lengths: list[int]` (lengths of each segment in order); boundaries are then `cumsum([0] + lengths)`.
- **Implementation**: In `PI05Pytorch.embed_prefix`, maintain a list of segment lengths (e.g. `num_img_embs` per image, then `lang_emb.shape[1]`), then `segment_ends = torch.cumsum(torch.tensor([0] + segment_lengths), 0)` or return `segment_lengths` and compute boundaries in the caller.
- **Signature**: e.g. `embed_prefix(...) -> tuple[Tensor, Tensor, Tensor, list[tuple[int, int]]]` or `..., list[int]`.

#### 2.2.3 Training forward pass (`PI05Pytorch.forward`)
1. Call `embed_prefix` and get prefix segment boundaries (e.g. `(start, end)` for each of vision segments and language).
2. Map boundaries to **condition types**: vision, text, state (one type per segment; multiple image segments can be grouped as “vision” for drop purposes).
3. **Sample drop per batch and per condition type**:
   - `drop_vision = torch.rand(B, ...) < cfg_drop_prob_vision`
   - `drop_text  = torch.rand(B, ...) < cfg_drop_prob_text`
   - `drop_state = torch.rand(B, ...) < cfg_drop_prob_state`
   - **Drop-all**: With probability `cfg_drop_prob_all`, force all three to True: e.g. `drop_all = torch.rand(B, ...) < cfg_drop_prob_all`; then `drop_vision = drop_vision | drop_all`, same for text and state. This ensures we get explicit “fully unconditional” samples. When `cfg_enabled` is False, all drops are False.
4. Build the **base** 2D mask as now: `att_2d_masks = make_att_2d_masks(pad_masks, att_masks)`.
5. **Apply CFG masking**: for each batch index `b`, for each segment with type `c` and range `(seg_start, seg_end)`: if that condition is dropped for `b`, set `att_2d_masks[b, prefix_len:, seg_start:seg_end] = False`.
6. Convert to 4D and run the rest of the forward as now (same `forward_func` and loss).

**Indexing note**: `prefix_len` is the same for all batch elements if all have valid prefix (no variable length within prefix beyond padding). Use `prefix_embs.shape[1]` or `prefix_pad_masks.shape[1]`; action positions are `prefix_len` to `prefix_len + suffix_len - 1`.

### 2.3 Drop-all (training)
- **Drop-all** is the case where the action sees **no prefix** (all three conditions dropped). It arises naturally when all three per-modality drop flags are True for a batch element. To ensure enough drop-all samples during training, use `cfg_drop_prob_all`: with that probability set all three drop flags to True for that batch element. The same attention mask then blocks action from attending to the entire prefix.

### 2.4 Edge Cases
- If **all** conditions are dropped for a batch element, the action sees no prefix (fully unconditional). That is valid for CFG.
- Padding: segment boundaries should be in “valid token” indices; `pad_masks` already exclude padding from the mask via `make_att_2d_masks`. We only zero out (action, condition) for the condition’s segment range; no change to padding logic.

---

## 3. Inference: CFG with Mask Only — Three Modality-Specific Uncond Suffixes

### 3.1 Goal
- We have **three condition types**: vision, text, state (proprio). We need **one conditional** suffix (attends to all), **three modality-specific “uncond” suffixes** (each drops one modality via mask), and **one drop-all uncond** suffix (attends to no prefix), all via attention mask only (no null prefix):
  - **suffix_cond**: attends to vision + text + state (full conditioning).
  - **suffix_uncond_vision**: attends to text + state only (mask out vision).
  - **suffix_uncond_text**: attends to vision + state only (mask out text).
  - **suffix_uncond_state**: attends to vision + text only (mask out state).
  - **suffix_uncond_all**: attends to **no** prefix (mask out vision, text, and state); only causal within this block (fully unconditional).
- All five suffix blocks use the **same content** (same noisy `x_t`); the only difference is the **attention mask** defining which prefix segments each block can attend to.

### 3.2 Prefix Segment Convention
- Prefix has **three segment types** with known boundaries (from `embed_prefix`): **vision** (one or more image segments), **text**, **state**. Example: `[(0, Lv), (Lv, Lv+Lt), (Lv+Lt, Lp)]` so that vision = `0..Lv-1`, text = `Lv..Lv+Lt-1`, state = `Lv+Lt..Lp-1`. Total prefix length `Lp = Lv + Lt + Lst` (Lst = state segment length). Suffix length is `Ls` below.

### 3.3 Sequence Layout (One Prefix + Four or Five Suffix Blocks)
- **One prefix**: `prefix_embs`, length `Lp`, with three logical segments (vision, text, state).
- **Minimum (v_base = average)**: **Four** suffix blocks (same content): `suffix_cond`, `suffix_uncond_vision`, `suffix_uncond_text`, `suffix_uncond_state`. Layout: `[prefix | cond | uncond_V | uncond_T | uncond_S]`, length `Lp + 4*Ls`.
- **With drop-all baseline (v_base = v_∅)**: **Five** suffix blocks: add **suffix_uncond_all** (attends to no prefix). Layout: `[prefix | cond | uncond_V | uncond_T | uncond_S | uncond_all]`, length `Lp + 5*Ls`. No duplicate prefix, no null/empty prefix.

### 3.4 Mask Rules (2D, [query, key])
- **Block (1,1)**: Prefix attends within itself (full or causal within prefix).
- **Block (2,*)**: suffix_cond: can attend to all prefix + causal within block; cannot attend to other suffix blocks.
- **Block (3,*)**: suffix_uncond_vision: can attend to **text + state** only; mask out vision and other suffix blocks.
- **Block (4,*)**: suffix_uncond_text: can attend to **vision + state** only; mask out text and other suffix blocks.
- **Block (5,*)**: suffix_uncond_state: can attend to **vision + text** only; mask out state and other suffix blocks.
- **Block (6,*)** (only when v_base = drop_all): **suffix_uncond_all**: can attend to **no** prefix; only causal within this block.

The attention mask is built from **prefix segment boundaries**. When using v_base = average, only blocks 1–5 (prefix + 4 suffix blocks) are used; when using v_base = drop_all, all six blocks are used.

### 3.5 Inference Flow Changes

#### 3.5.1 Inputs for one denoise step
- **Prefix**: one copy, `prefix_embs`, plus segment boundaries (vision, text, state ranges).
- **Suffix**: one content `suffix_embs` from current `x_t`, **replicated 4× or 5×** depending on v_base: 4× for v_base = average, 5× for v_base = drop_all. Total suffix length = `4*Ls` or `5*Ls`; combined seq length = `Lp + 4*Ls` or `Lp + 5*Ls`.

#### 3.5.2 Building the attention mask (5-block or 6-block)
- Helper: `_make_cfg_inference_att_mask(prefix_segment_bounds, suffix_len, use_drop_all: bool)`.
- **When use_drop_all is False** (v_base = average): build `[B, Lp+4*Ls, Lp+4*Ls]` — prefix + 4 suffix blocks (cond, uncond_vision, uncond_text, uncond_state).
- **When use_drop_all is True** (v_base = v_∅): build `[B, Lp+5*Ls, Lp+5*Ls]` — prefix + 5 suffix blocks, with the 5th (uncond_all) attending to no prefix, only causal within its block.
- In both cases: prefix self-attends; each suffix block attends only to its allowed prefix segments (from segment bounds) and causal within its block; no cross-attention between suffix blocks.

#### 3.5.3 Denoise step and guidance
- When CFG is enabled: build `suffix_combined` (five copies of `suffix_embs`), build the 6-block mask, run one forward, then split the suffix part of the output into:
  - **v_full** = conditioned on (V, T, S) — block 1
  - **v_-V** = conditioned on (T, S) only (vision dropped) — block 2
  - **v_-T** = conditioned on (V, S) only (text dropped) — block 3
  - **v_-S** = conditioned on (V, T) only (state dropped) — block 4
  - **v_∅** = fully unconditional (no prefix) — block 5 (only if using 5th suffix block)

- **Per-modality deltas** (each modality’s “contribution”):
  - ΔV = v_full − v_-V  
  - ΔT = v_full − v_-T  
  - ΔS = v_full − v_-S  

- **CFG formula** (separate scales per modality):
  - \( v = v_{\text{base}} + s_V \Delta V + s_T \Delta T + s_S \Delta S \)

- **Choice of v_base**:
  - **Easiest**: \( v_{\text{base}} = \text{average}(v_{\text{-V}}, v_{\text{-T}}, v_{\text{-S}}) \). No 5th block needed; only the four outputs (full + three single-drop) are required.
  - **More principled**: \( v_{\text{base}} = v_\emptyset \) (fully unconditional). Requires the **5th suffix block** (suffix_uncond_all) and training coverage for drop-all (e.g. `cfg_drop_prob_all` > 0).

- **Config**: `cfg_guidance_scale_V`, `cfg_guidance_scale_T`, `cfg_guidance_scale_S` (or a single `cfg_guidance_scale` that scales all three deltas); `cfg_v_base: "average" | "drop_all"` to choose the baseline; `cfg_enabled_inference`. When `cfg_v_base == "drop_all"`, the 5th block is required.

---

## 4. File and Code Touch Points

| File | Changes |
|------|--------|
| `src/lerobot/policies/pi05/configuration_pi05.py` | Add `cfg_*` (drop probs for vision, text, state, all); `cfg_guidance_scale_V/T/S` or single scale; `cfg_v_base: "average" | "drop_all"`; `cfg_enabled`, `cfg_enabled_inference`. |
| `src/lerobot/policies/pi05/modeling_pi05.py` | (1) `embed_prefix`: return segment boundaries for **vision, text, state**. (2) `forward`: sample drop per condition type + optional drop-all, apply CFG mask. (3) Helper to build **6-block** inference mask (prefix + five suffix blocks when using drop-all baseline). (4) `denoise_step`: when CFG, replicate suffix 4× or 5× (5× if v_base=drop_all), one forward, split into v_full, v_-V, v_-T, v_-S and optionally v_∅; compute ΔV, ΔT, ΔS; apply \( v = v_{\text{base}} + s_V \Delta V + s_T \Delta T + s_S \Delta S \). |
| `src/lerobot/policies/pi05/processor_pi05.py` | State must be provided as a separate input (not only in the text prompt) so the model can embed it as its own segment. May need a state-embed step and to keep “State: …” in the prompt for compatibility. |

---

## 5. Implementation Order

1. **Config**: Add `cfg_enabled`, `cfg_drop_prob_vision`, `cfg_drop_prob_text`, `cfg_drop_prob_state`, `cfg_drop_prob_all`, `cfg_guidance_scale_V/T/S` (or single `cfg_guidance_scale`), `cfg_v_base: "average" | "drop_all"`, `cfg_enabled_inference`.
2. **State as a prefix segment**: Add state embedding and segment boundaries (vision, text, state).
3. **Training mask**: Sample drop per condition type; optionally apply drop-all (force all three True with prob `cfg_drop_prob_all`). For each dropped condition, set `att_2d_masks[b, prefix_len:, seg_start:seg_end] = False`. Drop-all = all prefix segments masked for that batch element.
4. **Inference 6-block mask**: Implement `_make_cfg_inference_att_mask(prefix_segment_bounds, suffix_len)` that returns [B, Lp+5*Ls, Lp+5*Ls]: prefix self-attend; suffix_cond attends all prefix + causal; uncond_vision / uncond_text / uncond_state attend to two segments each; **uncond_all** attends to no prefix (causal only within its block); no cross-attention between suffix blocks.
5. **Inference denoise_step**: When CFG enabled: replicate suffix 4× (or 5× if v_base=drop_all), build mask, one forward, split into v_full, v_-V, v_-T, v_-S (and v_∅ if drop_all). Compute ΔV = v_full − v_-V, ΔT = v_full − v_-T, ΔS = v_full − v_-S. Apply \( v = v_{\text{base}} + s_V \Delta V + s_T \Delta T + s_S \Delta S \) with v_base = average(v_-V, v_-T, v_-S) or v_base = v_∅.
6. **Tests**: Segment boundaries; training CFG mask including drop-all; inference mask layout and output shapes.

---

## 6. State as a Separate Prefix Segment (Required for Three-Way CFG)

- Add a **state embedding** in the model: state vector → linear (or MLP) → state tokens (e.g. fixed length) and append in `embed_prefix` as its own segment. Prefix order: e.g. `[vision | text | state]`. Processor must provide state separately (not only inside the text prompt); can keep “State: …” in the prompt for compatibility and still add a separate state segment for CFG.
- Segment boundaries returned by `embed_prefix` then have three types: vision (one or more image segments), text, state.

---

## 7. Summary

- **Training**: CFG by dropping **vision**, **text**, or **state** with per-type probabilities; **drop-all** is supported via optional `cfg_drop_prob_all` (force all three dropped so the action sees no prefix). **Attention mask** blocks **action → dropped segment** only. Segment boundaries from `embed_prefix`.
- **Inference**: **No null/empty prefix.** One real prefix and **four or five suffix blocks**: v_full, v_-V, v_-T, v_-S (and optionally v_∅ for drop-all baseline). Per-modality deltas ΔV, ΔT, ΔS; **CFG formula** \( v = v_{\text{base}} + s_V \Delta V + s_T \Delta T + s_S \Delta S \). **v_base** = average(v_-V, v_-T, v_-S) (easiest, 4 blocks) or v_∅ (principled, requires 5th block and drop-all training).
- **Condition types**: **Vision, text, state** — three distinct prefix segments; state must be a dedicated segment (state embedding + processor change).
