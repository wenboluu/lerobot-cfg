"""Deep load check for pi0 v044:
1. Load via PI0Policy.from_pretrained, capture missing/unexpected.
2. Compare model.state_dict() keys (what's expected) vs safetensors keys (what's saved).
3. Inspect first few layer norm tensors to see whether they got loaded with real values
   or remained at default init.
"""
import glob, json, io, logging
import torch
from safetensors import safe_open

CKPT = glob.glob(
    "/scratch/wl2707/.cache/huggingface/hub/"
    "models--lerobot--pi0_libero_finetuned_v044/snapshots/*"
)[0]

# Capture log output
log_capture = io.StringIO()
handler = logging.StreamHandler(log_capture)
logging.getLogger().addHandler(handler)
logging.getLogger().setLevel(logging.DEBUG)

from lerobot.policies.pi0.modeling_pi0 import PI0Policy

print(f"[1] load PI0Policy.from_pretrained({CKPT})")
policy = PI0Policy.from_pretrained(CKPT)
print(f"    loaded, device={next(policy.parameters()).device}")

# --- 2. Dump safetensors keys vs state_dict keys ---
sd_keys = set(policy.state_dict().keys())
print(f"\n[2] model.state_dict has {len(sd_keys)} keys")
with safe_open(f"{CKPT}/model.safetensors", framework="pt") as f:
    safe_keys = set(f.keys())
print(f"    safetensors has {len(safe_keys)} keys")

# Keys expected but not in safetensors (missing)
missing = sd_keys - safe_keys
# Keys in safetensors but not in model (unexpected)
unexpected = safe_keys - sd_keys

print(f"\n[3] MISSING in safetensors (expected by model but not saved): {len(missing)}")
for k in sorted(missing)[:30]:
    print(f"    - {k}")
if len(missing) > 30:
    print(f"    ... and {len(missing)-30} more")

print(f"\n[4] UNEXPECTED in safetensors (saved but not expected by model): {len(unexpected)}")
for k in sorted(unexpected)[:30]:
    print(f"    - {k}")
if len(unexpected) > 30:
    print(f"    ... and {len(unexpected)-30} more")

# --- 5. Inspect a few "key" weights — are they real (loaded) or random? ---
print(f"\n[5] sample tensor norms (random init has norm proportional to sqrt(numel)):")
def norm_of(name):
    t = dict(policy.named_parameters()).get(name)
    if t is None: return None
    return float(t.detach().abs().mean()), tuple(t.shape)

for k in [
    "model.paligemma_with_expert.paligemma.model.language_model.embed_tokens.weight",
    "model.paligemma_with_expert.paligemma.model.language_model.layers.0.self_attn.q_proj.weight",
    "model.paligemma_with_expert.paligemma.model.language_model.layers.0.input_layernorm.weight",
    "model.paligemma_with_expert.gemma_expert.model.layers.0.input_layernorm.weight",
    "model.paligemma_with_expert.gemma_expert.model.layers.0.self_attn.q_proj.weight",
    "model.state_proj.weight",
    "model.action_in_proj.weight",
]:
    nm = norm_of(k)
    in_safe = k in safe_keys
    print(f"    {k:<90}  abs_mean={nm[0] if nm else 'N/A':<8}  in_safetensors={in_safe}")

# --- 6. Check tied weight: embed_tokens vs lm_head ---
print(f"\n[6] check weight tying — language_model.embed_tokens vs lm_head:")
sd = policy.state_dict()
lm_embed = None
lm_head = None
for k, v in sd.items():
    if "language_model.embed_tokens.weight" in k:
        lm_embed = (k, v)
    if k.endswith("paligemma.lm_head.weight") or k.endswith("paligemma.model.lm_head.weight"):
        lm_head = (k, v)
if lm_embed:
    print(f"    embed_tokens: {lm_embed[0]} shape={tuple(lm_embed[1].shape)}, abs_mean={lm_embed[1].abs().mean():.6f}")
else:
    print(f"    embed_tokens: NOT FOUND in state_dict")
if lm_head:
    print(f"    lm_head:      {lm_head[0]} shape={tuple(lm_head[1].shape)}, abs_mean={lm_head[1].abs().mean():.6f}")
else:
    print(f"    lm_head:      NOT FOUND in state_dict (might be tied differently)")
# Are they the same tensor (tied)?
if lm_embed and lm_head:
    tied = lm_embed[1].data_ptr() == lm_head[1].data_ptr()
    print(f"    tied (same storage): {tied}")
PY
