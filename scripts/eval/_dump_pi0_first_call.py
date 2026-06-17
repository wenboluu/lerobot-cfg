"""Monkey-patch PI0Policy.select_action to dump the input batch on first call.

All output goes to stderr (not stdout) because the server is launched by a
bash sub-shell that re-sources .bashrc, and bracketed prints on stdout get
mis-parsed as shell commands.
"""
import os
import sys
import pickle

DUMP_PATH = os.environ.get("DUMP_PI0_PATH", "/tmp/pi0_batch_dump.pt")


def _log(msg):
    sys.stderr.write(msg + "\n")
    sys.stderr.flush()


from lerobot.policies.pi0.modeling_pi0 import PI0Policy

_orig_select_action = PI0Policy.select_action
_already_dumped = {"flag": False}


def _wrapped_select_action(self, batch, **kwargs):
    if not _already_dumped["flag"]:
        import numpy as np
        import torch
        snapshot = {}
        for k, v in batch.items():
            if isinstance(v, torch.Tensor):
                arr = v.detach().cpu().numpy()
                snapshot[k] = {
                    "shape": tuple(arr.shape),
                    "dtype": str(arr.dtype),
                    "min":  float(arr.min())  if arr.size else None,
                    "max":  float(arr.max())  if arr.size else None,
                    "mean": float(arr.mean()) if arr.size else None,
                    "std":  float(arr.std())  if arr.size else None,
                    "first_8": arr.flatten()[:8].tolist(),
                    "last_8":  arr.flatten()[-8:].tolist(),
                    "full": arr.tolist() if arr.size <= 256 else None,
                }
            else:
                snapshot[k] = {"type": type(v).__name__, "repr": repr(v)[:300]}
        os.makedirs(os.path.dirname(DUMP_PATH), exist_ok=True)
        with open(DUMP_PATH, "wb") as f:
            pickle.dump(snapshot, f)
        _log(f"\n[DUMP_PI0] saved batch snapshot to {DUMP_PATH}")
        _already_dumped["flag"] = True
        for k in sorted(snapshot.keys()):
            v = snapshot[k]
            if "shape" in v:
                _log(
                    f"  {k:<55}  shape={v['shape']}  dtype={v['dtype']}  "
                    f"mean={v['mean']:.4f}  std={v['std']:.4f}  "
                    f"min={v['min']:.4f}  max={v['max']:.4f}"
                )
            else:
                _log(f"  {k:<55}  {v.get('type')}  {v.get('repr')}")
        _log("[DUMP_PI0] exiting (set DUMP_PI0_NO_EXIT=1 to disable)")
        if not os.environ.get("DUMP_PI0_NO_EXIT"):
            sys.exit(0)
    return _orig_select_action(self, batch, **kwargs)


PI0Policy.select_action = _wrapped_select_action
_log(f"[DUMP_PI0] patched PI0Policy.select_action -> {DUMP_PATH}")
