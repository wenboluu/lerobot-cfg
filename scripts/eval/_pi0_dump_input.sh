#!/usr/bin/env bash
# Inject a print into pi0's select_action to dump state going in.
set -eo pipefail
cd /scratch/wl2707/research/robotics/lerobot
source ~/.bashrc
mamba activate lerobot

# Pure-python dump: load policy, fake-call select_action with what the
# server would compute. Compare with normalizer stats.
python << 'PY'
import torch, json, glob
from lerobot.policies.pi0.modeling_pi0 import PI0Policy

ckpt = "/scratch/wl2707/research/robotics/lerobot/outputs/train/pi0_libero_with_state_from_v044_2026-05-23_0140/checkpoints/020000/pretrained_model"
print(f"[1] loading pi0 from {ckpt}")
policy = PI0Policy.from_pretrained(ckpt).eval().cuda()

# Inspect normalizer stats embedded in policy preprocessor
print("\n[2] normalizer stats already loaded into policy / preprocessor:")
# state-related buffers if any
for name, buf in policy.named_buffers():
    if "state" in name.lower() and buf.numel() <= 16:
        print(f"  {name} = {buf.tolist()}")

# Hook policy.select_action to print state
import functools
orig = policy.select_action
def wrapped(batch, **kw):
    s = batch.get("observation.state")
    if s is not None:
        print(f"\n[hook] observation.state shape={tuple(s.shape)} dtype={s.dtype}")
        print(f"        values: {s.flatten().tolist()[:12]}")
    return orig(batch, **kw)
policy.select_action = wrapped

# Build a synthetic batch like LIBERO would produce (rough)
batch = {
    "observation.images.image":         torch.rand(1, 3, 256, 256).cuda(),
    "observation.images.image2":        torch.rand(1, 3, 256, 256).cuda(),
    "observation.images.empty_camera_0": torch.zeros(1, 3, 224, 224).cuda(),
    "observation.state": torch.tensor(
        [[-0.05, 0.03, 0.76,  3.0, -0.2, -0.1,  0.025, -0.025]], dtype=torch.float32  # near-mean state
    ).cuda(),
    "task": ["pick up the black bowl and place it on the plate"],
}
print("\n[3] calling select_action with near-mean state (rotating across 3 calls)")
import traceback
for i in range(3):
    try:
        a = policy.select_action({k: v.clone() if hasattr(v, 'clone') else v for k, v in batch.items()})
        print(f"  call[{i}] action shape={tuple(a.shape)}, value={a.flatten().tolist()}")
    except Exception:
        traceback.print_exc(); break

# Now try with ZERO state
batch["observation.state"] = torch.zeros(1, 8).cuda()
policy._queues = {k: [] for k in policy._queues}  # reset chunk queue
print("\n[4] now with ZERO state:")
for i in range(3):
    try:
        a = policy.select_action({k: v.clone() if hasattr(v, 'clone') else v for k, v in batch.items()})
        print(f"  call[{i}] action: {a.flatten().tolist()}")
    except Exception:
        traceback.print_exc(); break
PY
