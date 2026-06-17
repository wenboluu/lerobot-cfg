"""Compare what pi0 and pi05 produce as action chunks for the SAME observation.

If pi0 produces consistent "down+right+gripper-toggle" trajectory regardless of
state input, while pi05 produces task-dependent trajectories, the bug is on
pi0 side. If both produce reasonable but different things, the eval pipeline
is interpreting actions differently.
"""
import torch
import numpy as np
from pathlib import Path

import logging
logging.basicConfig(level=logging.WARNING)  # suppress info noise

from lerobot.policies.factory import get_policy_class
from lerobot.processor.pipeline import PolicyProcessorPipeline


def load_and_run(label, ckpt_path, policy_type):
    print(f"\n========= {label} =========")
    PolicyCls = get_policy_class(policy_type)
    policy = PolicyCls.from_pretrained(ckpt_path).eval().cuda()

    # Load preprocessor pipeline
    pre = PolicyProcessorPipeline.from_pretrained(
        ckpt_path, config_filename="policy_preprocessor.json"
    )
    post = PolicyProcessorPipeline.from_pretrained(
        ckpt_path, config_filename="policy_postprocessor.json"
    )

    # Build fake LIBERO obs — typical first-frame state values
    # eef_pos near origin, axis_angle pointing down (Rx~pi), gripper ~0.04
    state_vec = torch.tensor(
        [[-0.05, 0.0, 0.76, 3.0, 0.0, 0.0, 0.04, -0.04]], dtype=torch.float32
    )
    # Two slightly different images
    img1 = torch.rand(1, 3, 256, 256, dtype=torch.float32)
    img2 = torch.rand(1, 3, 256, 256, dtype=torch.float32)

    obs = {
        "observation.images.image":  img1,
        "observation.images.image2": img2,
        "observation.state":          state_vec,
        "task":                       ["pick up the black bowl and place it on the plate"],
    }
    # Some pi0 configs expect an empty camera
    if "observation.images.empty_camera_0" in policy.config.input_features:
        obs["observation.images.empty_camera_0"] = torch.zeros(1, 3, 224, 224)

    # Run preprocessor
    try:
        batch = pre(obs)
    except Exception as e:
        print(f"  preprocessor FAILED: {e}")
        return
    # Move to cuda
    batch = {k: (v.cuda() if torch.is_tensor(v) else v) for k, v in batch.items()}

    # Call select_action
    print(f"  batch keys: {sorted(batch.keys())}")
    for k, v in batch.items():
        if torch.is_tensor(v):
            print(f"    {k:<55}  shape={tuple(v.shape)}  mean={v.float().mean().item():.4f}  std={v.float().std().item():.4f}")

    # Force compile off if available, to avoid CUDA-graph reuse-error on subsequent calls
    if hasattr(policy.config, "compile_model"):
        try: policy.config.compile_model = False
        except Exception: pass
    # Predict chunk (whole 50-step output)
    with torch.no_grad():
        chunk = policy.predict_action_chunk(batch).detach().clone()
    print(f"\n  predict_action_chunk → shape={tuple(chunk.shape)}")
    print(f"  raw action chunk (first 5 timesteps):")
    for t in range(min(5, chunk.shape[1])):
        a = chunk[0, t].cpu().numpy()
        print(f"    t={t}: " + " ".join(f"{x:+.4f}" for x in a))

    # Skip postprocessor (it expects EnvTransition not Tensor in this calling pattern).
    # Raw chunk values are sufficient to compare behavior.

    # Run a 2nd time with DIFFERENT prompt + state to see if it changes
    obs2 = dict(obs)
    obs2["task"] = ["put the cup on the table"]
    obs2["observation.state"] = state_vec + 0.1  # perturbed state
    obs2["observation.images.image"]  = torch.rand(1, 3, 256, 256)
    obs2["observation.images.image2"] = torch.rand(1, 3, 256, 256)
    if "observation.images.empty_camera_0" in policy.config.input_features:
        obs2["observation.images.empty_camera_0"] = torch.zeros(1, 3, 224, 224)
    batch2 = pre(obs2)
    batch2 = {k: (v.cuda() if torch.is_tensor(v) else v) for k, v in batch2.items()}
    if hasattr(policy, "_queues"):
        policy._queues = {k: [] for k in policy._queues}
    with torch.no_grad():
        chunk2 = policy.predict_action_chunk(batch2).detach().clone()
    print(f"\n  2nd call (DIFFERENT prompt + state) raw chunk (first 5):")
    for t in range(min(5, chunk2.shape[1])):
        a = chunk2[0, t].cpu().numpy()
        print(f"    t={t}: " + " ".join(f"{x:+.4f}" for x in a))

    diff = (chunk - chunk2).abs().mean().item()
    print(f"\n  mean |Δchunk| between call#1 and call#2 (>0 ⇒ prompt/state matters): {diff:.4f}")
    print(f"  chunk magnitude stats: abs_mean={chunk.abs().mean():.4f}, abs_max={chunk.abs().max():.4f}")


load_and_run(
    "pi0 v044 (raw HF)",
    str(Path("/scratch/wl2707/.cache/huggingface/hub/models--lerobot--pi0_libero_finetuned_v044/snapshots/45dcc8fc0e02601c8ccf0554fbd1d26a55070c1f")),
    "pi0",
)

load_and_run(
    "pi05 with-state (local trained)",
    "/scratch/wl2707/research/robotics/lerobot/outputs/train/2026-02-23_0232_pi05_libero/checkpoints/020000/pretrained_model",
    "pi05",
)
