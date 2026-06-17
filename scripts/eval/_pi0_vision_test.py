"""Test whether pi0 conditions on visual input.

Send pi0 a fixed prompt + state, but vary ONLY the images (4 different image
seeds + 1 all-zeros + 1 all-ones). If outputs are very similar regardless of
input image, vision conditioning is dead/weak.

Compare pi0 vs pi05.
"""
import sys
import torch
from pathlib import Path
from lerobot.policies.factory import get_policy_class
from lerobot.processor.pipeline import PolicyProcessorPipeline

WHICH = sys.argv[1] if len(sys.argv) > 1 else "pi0_v044"
import glob as _g
CKPT_TABLE = {
    "pi0_v044":     ("pi0",  _g.glob("/scratch/wl2707/.cache/huggingface/hub/models--lerobot--pi0_libero_finetuned_v044/snapshots/*")[0]),
    "pi0_base":     ("pi0",  _g.glob("/scratch/wl2707/.cache/huggingface/hub/models--lerobot--pi0_base/snapshots/*")[0]),
    "pi0_contft":   ("pi0",  _g.glob("/scratch/wl2707/research/robotics/lerobot/outputs/train/pi0_libero_with_state_from_v044_*/checkpoints/020000/pretrained_model")[0]),
    "pi05":         ("pi05", "/scratch/wl2707/research/robotics/lerobot/outputs/train/2026-02-23_0232_pi05_libero/checkpoints/020000/pretrained_model"),
}
POLICY_TYPE, CKPT = CKPT_TABLE[WHICH]
print(f"=== vision sensitivity test for {POLICY_TYPE} ===")

PolicyCls = get_policy_class(POLICY_TYPE)
policy = PolicyCls.from_pretrained(CKPT).eval().cuda()
if hasattr(policy.config, "compile_model"):
    policy.config.compile_model = False

pre = PolicyProcessorPipeline.from_pretrained(CKPT, config_filename="policy_preprocessor.json")

state = torch.tensor([[-0.05, 0.0, 0.76, 3.0, 0.0, 0.0, 0.04, -0.04]], dtype=torch.float32)
task = ["pick up the black bowl and place it on the plate"]

# Build 6 different image configurations
torch.manual_seed(42)
configs = [
    ("random seed=1",  torch.rand(1, 3, 256, 256, generator=torch.Generator().manual_seed(1)),
                       torch.rand(1, 3, 256, 256, generator=torch.Generator().manual_seed(11))),
    ("random seed=2",  torch.rand(1, 3, 256, 256, generator=torch.Generator().manual_seed(2)),
                       torch.rand(1, 3, 256, 256, generator=torch.Generator().manual_seed(12))),
    ("random seed=3",  torch.rand(1, 3, 256, 256, generator=torch.Generator().manual_seed(3)),
                       torch.rand(1, 3, 256, 256, generator=torch.Generator().manual_seed(13))),
    ("all zeros",      torch.zeros(1, 3, 256, 256),       torch.zeros(1, 3, 256, 256)),
    ("all ones",       torch.ones(1, 3, 256, 256),        torch.ones(1, 3, 256, 256)),
    ("checkerboard",   (torch.arange(256*256).reshape(256, 256) % 2 == 0).float().unsqueeze(0).unsqueeze(0).repeat(1, 3, 1, 1),
                       (torch.arange(256*256).reshape(256, 256) % 2 == 1).float().unsqueeze(0).unsqueeze(0).repeat(1, 3, 1, 1)),
]

chunks = []
for label, img1, img2 in configs:
    obs = {
        "observation.images.image":  img1,
        "observation.images.image2": img2,
        "observation.state":          state.clone(),
        "task":                       list(task),
    }
    if "observation.images.empty_camera_0" in policy.config.input_features:
        obs["observation.images.empty_camera_0"] = torch.zeros(1, 3, 224, 224)
    batch = pre(obs)
    batch = {k: (v.cuda() if torch.is_tensor(v) else v) for k, v in batch.items()}
    if hasattr(policy, "_queues"):
        policy._queues = {k: [] for k in policy._queues}
    with torch.no_grad():
        chunk = policy.predict_action_chunk(batch).detach().clone().cpu()
    chunks.append((label, chunk))
    # Print t=0 action and chunk stats
    t0 = chunk[0, 0].numpy()
    print(f"\n  [{label}]")
    print(f"    t=0: " + "  ".join(f"{x:+.4f}" for x in t0))
    print(f"    chunk stats: abs_mean={chunk.abs().mean():.4f}, abs_max={chunk.abs().max():.4f}")

# Per-dim variability across the 6 image inputs (KEY DIAGNOSTIC)
import numpy as np
print(f"\n=== per-dim variability across 6 image inputs (t=0 actions) ===")
labels = ["x","y","z","rx","ry","rz","grip"]
arr = np.stack([c[0,0,:].numpy() for _, c in chunks])  # (6, 7)
print(f"  {'dim':<6} {'min':>10} {'max':>10} {'mean':>10} {'std':>10}  {'range':>10}")
for i, lab in enumerate(labels):
    col = arr[:, i]
    print(f"  {lab:<6} {col.min():>+10.4f} {col.max():>+10.4f} {col.mean():>+10.4f} {col.std():>10.4f}  {(col.max()-col.min()):>10.4f}")
print(f"\n  Low values (< 0.05) → vision input doesn't matter much (model ignores image)")
print(f"  High values (> 0.2)  → vision input strongly shapes action")
