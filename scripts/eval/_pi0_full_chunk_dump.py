"""Dump pi0's FULL 50-step action chunk, both pre- and post-unnormalize, then
compare with what a reasonable libero policy should look like for a 'pick' task."""
import torch
import numpy as np
from pathlib import Path

from lerobot.policies.factory import get_policy_class
from lerobot.processor.pipeline import PolicyProcessorPipeline
from lerobot.processor.core import EnvTransition, TransitionKey

import sys
WHICH = sys.argv[1] if len(sys.argv) > 1 else "pi0"
if WHICH == "pi05":
    CKPT = "/scratch/wl2707/research/robotics/lerobot/outputs/train/2026-02-23_0232_pi05_libero/checkpoints/020000/pretrained_model"
    POLICY_TYPE = "pi05"
else:
    CKPT = "/scratch/wl2707/.cache/huggingface/hub/models--lerobot--pi0_libero_finetuned_v044/snapshots/45dcc8fc0e02601c8ccf0554fbd1d26a55070c1f"
    POLICY_TYPE = "pi0"
print(f"=== running for {POLICY_TYPE} ckpt={CKPT}")

# 1. Load policy + pre/post pipelines
PolicyCls = get_policy_class(POLICY_TYPE)
policy = PolicyCls.from_pretrained(CKPT).eval().cuda()
if hasattr(policy.config, "compile_model"):
    policy.config.compile_model = False

pre = PolicyProcessorPipeline.from_pretrained(CKPT, config_filename="policy_preprocessor.json")
post = PolicyProcessorPipeline.from_pretrained(CKPT, config_filename="policy_postprocessor.json")

# 2. Build dummy obs
obs = {
    "observation.images.image":  torch.rand(1, 3, 256, 256),
    "observation.images.image2": torch.rand(1, 3, 256, 256),
    "observation.state":         torch.tensor([[-0.05, 0.0, 0.76, 3.0, 0.0, 0.0, 0.04, -0.04]], dtype=torch.float32),
    "task":                       ["pick up the black bowl and place it on the plate"],
    "observation.images.empty_camera_0": torch.zeros(1, 3, 224, 224),
}
batch = pre(obs)
batch = {k: (v.cuda() if torch.is_tensor(v) else v) for k, v in batch.items()}

# 3. Predict chunk
with torch.no_grad():
    chunk = policy.predict_action_chunk(batch).detach().clone()
print(f"raw chunk shape={tuple(chunk.shape)}")

# 4. Apply postprocessor properly: wrap in EnvTransition then extract
from lerobot.processor.converters import policy_action_to_transition, transition_to_policy_action
# Try wrapping each timestep
unnorm_chunk = chunk.clone()
# Try passing through post pipeline manually
print(f"\n=== try running chunk through saved post pipeline ===")
try:
    # Pass as a Tensor — pipeline's to_transition might handle
    out = post(chunk)
    print(f"  post output type={type(out).__name__}, value shape={tuple(out.shape) if hasattr(out,'shape') else 'N/A'}")
    unnorm_chunk = out
except Exception as e:
    print(f"  post failed: {type(e).__name__}: {str(e)[:200]}")
    # Manually apply normalizer step
    print(f"  applying UnnormalizerProcessorStep manually:")
    for step in post.steps:
        cls_name = type(step).__name__
        if "Unnormalizer" in cls_name:
            # Wrap action in transition
            t = EnvTransition()
            t[TransitionKey.ACTION] = chunk
            t_out = step(t)
            unnorm_chunk = t_out.get(TransitionKey.ACTION)
            print(f"  after {cls_name}: shape={tuple(unnorm_chunk.shape)}")
            break

# 5. Dump all 50 timesteps for raw + unnorm
print(f"\n=== RAW chunk (pre-unnorm), 50 timesteps × 7 dims ===")
labels = ["x", "y", "z", "rx", "ry", "rz", "grip"]
print(f"  t   " + " ".join(f"{l:>8}" for l in labels))
for t in range(50):
    a = chunk[0, t].cpu().numpy()
    print(f"  {t:2d}  " + " ".join(f"{x:+8.4f}" for x in a))

print(f"\n=== UNNORMALIZED chunk, 50 timesteps × 7 dims ===")
print(f"  t   " + " ".join(f"{l:>8}" for l in labels))
for t in range(50):
    a = unnorm_chunk[0, t].cpu().numpy()
    print(f"  {t:2d}  " + " ".join(f"{x:+8.4f}" for x in a))

# 6. Per-dim stats
print(f"\n=== per-dim stats over 50 timesteps ===")
print(f"  {'dim':<5} {'min':>10} {'max':>10} {'mean':>10} {'std':>10}    interpretation")
for i, l in enumerate(labels):
    col = chunk[0, :, i].cpu().numpy()
    print(f"  raw  {l:<3}  {col.min():>10.4f} {col.max():>10.4f} {col.mean():>10.4f} {col.std():>10.4f}")
    col_u = unnorm_chunk[0, :, i].cpu().numpy()
    print(f"  unnorm {l:<3}  {col_u.min():>10.4f} {col_u.max():>10.4f} {col_u.mean():>10.4f} {col_u.std():>10.4f}")
