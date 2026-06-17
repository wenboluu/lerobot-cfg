"""Direct postprocessor probe: feed a fake (1, 20) action through the saved
postprocessor pipeline, see exactly where cross product fails.
"""
import json
import traceback
import numpy as np
import torch
from pathlib import Path

CKPT = Path(
    "/scratch/wl2707/research/robotics/lerobot/outputs/train/"
    "xvla_libero_with_state_from_libero_2026-05-23_2302/checkpoints/020000/pretrained_model"
)
print(f"[1] ckpt: {CKPT}, exists={CKPT.exists()}")

pp_json = json.loads((CKPT / "policy_postprocessor.json").read_text())
print(f"[2] saved postprocessor steps: {[s['registry_name'] for s in pp_json['steps']]}")

# A fake action shaped (1, 20) — what select_action's popleft would yield.
fake_action = torch.tensor(
    [[
        0.1, 0.2, 0.3,                    # xyz_1
        0.5, 0.0, 0.0,  0.0, 0.5, 0.0,    # rot6d_1
        0.7,                              # gripper_1
        0.0, 0.0, 0.0,
        0.5, 0.0, 0.0,  0.0, 0.5, 0.0,
        0.3,
    ]],
    dtype=torch.float32,
)
print(f"[3] fake_action shape={tuple(fake_action.shape)}")

print("\n[4] Path A — invoke converter step DIRECTLY")
from lerobot.policies.xvla.processor_xvla import XVLARotation6DToAxisAngleProcessorStep
from lerobot.processor.core import EnvTransition, TransitionKey

step = XVLARotation6DToAxisAngleProcessorStep(expected_action_dim=10)
print(f"    expected_action_dim = {step.expected_action_dim}")
trans = EnvTransition()
trans[TransitionKey.ACTION] = fake_action.clone()
try:
    out = step(trans)
    a = out.get(TransitionKey.ACTION)
    print(f"    OK — output shape {tuple(a.shape)}, value={a.flatten().tolist()}")
except Exception:
    print("    *** converter FAILED ***")
    traceback.print_exc()

print("\n[5] Path B — load saved PolicyProcessorPipeline + invoke on action tensor")
from lerobot.processor.pipeline import PolicyProcessorPipeline
try:
    post = PolicyProcessorPipeline.from_pretrained(str(CKPT), config_filename="policy_postprocessor.json")
    print(f"    loaded steps: {[type(s).__name__ for s in post.steps]}")
    out = post(fake_action.clone())
    print(f"    pipeline OK — output type={type(out).__name__}, value={out}")
except Exception:
    print("    *** pipeline FAILED ***")
    traceback.print_exc()

print("\n[6] Path C — 1D action (20,) through converter step (no batch)")
fake_1d = fake_action.squeeze(0)
print(f"    fake_1d shape={tuple(fake_1d.shape)}")
trans = EnvTransition()
trans[TransitionKey.ACTION] = fake_1d
try:
    out = step(trans)
    a = out.get(TransitionKey.ACTION)
    print(f"    OK — output shape {tuple(a.shape) if a is not None else None}")
except Exception:
    print("    *** 1D converter FAILED ***")
    traceback.print_exc()

print("\n[7] Path D — 3D action (1, 30, 20) (chunked) through converter step")
fake_chunked = fake_action.unsqueeze(0).repeat(1, 30, 1)
print(f"    fake_chunked shape={tuple(fake_chunked.shape)}")
trans = EnvTransition()
trans[TransitionKey.ACTION] = fake_chunked
try:
    out = step(trans)
    a = out.get(TransitionKey.ACTION)
    print(f"    OK — output shape {tuple(a.shape) if a is not None else None}")
except Exception:
    print("    *** 3D converter FAILED ***")
    traceback.print_exc()
