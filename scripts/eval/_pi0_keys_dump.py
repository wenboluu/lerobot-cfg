"""Dump key names of pi0 v044 and pi05 saved ckpts. No model instantiation."""
import glob
from safetensors import safe_open

for label, pattern in [
    ("pi0 v044 (raw HF)",
     '/scratch/wl2707/.cache/huggingface/hub/models--lerobot--pi0_libero_finetuned_v044/snapshots/*/model.safetensors'),
    ("pi05 with-state (local trained)",
     '/scratch/wl2707/research/robotics/lerobot/outputs/train/2026-02-23_0232_pi05_libero/checkpoints/020000/pretrained_model/model.safetensors'),
]:
    print(f"\n========= {label} =========")
    hits = glob.glob(pattern)
    if not hits:
        print(f"  (not found: {pattern})"); continue
    with safe_open(hits[0], framework="pt") as f:
        keys = list(f.keys())
    print(f"  total keys: {len(keys)}")
    embed = [k for k in keys if "embed_tokens" in k]
    print(f"  embed_tokens keys: {embed}")
    pal = [k for k in keys if "paligemma" in k.lower()][:8]
    print(f"  paligemma-related (first 8):")
    for k in pal: print(f"    {k}")
    with_prefix = sum(1 for k in keys if k.startswith("model."))
    print(f"  keys starting with 'model.': {with_prefix} / {len(keys)}")
    lm = [k for k in keys if "language_model" in k][:3]
    print(f"  language_model keys (first 3):")
    for k in lm: print(f"    {k}")
