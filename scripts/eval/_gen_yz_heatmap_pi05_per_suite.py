#!/usr/bin/env python3
"""Generate per-suite yz heatmap yaml for pi05 with/no-state dual-server eval.

Usage:
    python _gen_yz_heatmap_pi05_per_suite.py <suite>

where suite is one of: libero_spatial, libero_object, libero_goal, libero_10.

Writes:
    vla-evaluation-harness/configs/yz_heatmap_pi05_<suite>.yaml

The yaml contains 100 benchmark entries: (10 dy × 10 dz) cells × 1 suite
× 3 ep per cell. The dual-server sbatch points two clients (with-state +
no-state) at this single yaml, each writing to its own RESULTS_DIR.
"""
from __future__ import annotations
import sys
from pathlib import Path

OUT_DIR = Path("/scratch/wl2707/research/robotics/vla-evaluation-harness/configs")
ALLOWED_SUITES = ("libero_spatial", "libero_object", "libero_goal", "libero_10")


def linspace(lo: float, hi: float, n: int) -> list[float]:
    step = (hi - lo) / (n - 1)
    return [round(lo + step * i, 4) for i in range(n)]


def slug(v: float) -> str:
    s = f"{round(v, 4):.4f}"
    if "." in s:
        s = s.rstrip("0").rstrip(".")
        if "." not in s:
            s = s + "p0"
        else:
            s = s.replace(".", "p")
    return s.replace("-", "m")


def main() -> None:
    if len(sys.argv) != 2 or sys.argv[1] not in ALLOWED_SUITES:
        print(f"usage: {sys.argv[0]} <{'|'.join(ALLOWED_SUITES)}>", file=sys.stderr)
        sys.exit(2)
    suite = sys.argv[1]

    dy_vals = [round(v, 4) for v in linspace(-0.2, 0.2, 10)]
    dz_vals = [round(v, 4) for v in linspace(0.0, 0.225, 10)]

    bench_module = (
        "vla_eval.benchmarks.libero.base_perturb_benchmark:"
        "LIBEROBasePerturbBenchmark"
    )

    header = (
        f"# yz heatmap (pi05, per-suite={suite}) — 10x10 cells x task0 x 3 ep.\n"
        f"# 100 benchmark entries.  Shared yaml for the dual-server eval:\n"
        f"# both with-state and no-state clients hit this same config.\n"
        'server:\n'
        '  url: "ws://localhost:8000"\n'
        'output_dir: "./results"\n'
        "benchmarks:\n"
    )
    out_lines = [header]
    n_entries = 0
    for dy in dy_vals:
        for dz in dz_vals:
            dy_s, dz_s = slug(dy), slug(dz)
            name = f"yz_dy{dy_s}_dz{dz_s}_{suite}"
            block = (
                f'  - benchmark: "{bench_module}"\n'
                f"    name: {name}\n"
                f"    mode: sync\n"
                f"    episodes_per_task: 3\n"
                f"    max_tasks: 1\n"
                f"    params:\n"
                f"      suite: {suite}\n"
                f"      seed: 7\n"
                f"      num_steps_wait: 10\n"
                f"      base_dx: 0.0\n"
                f"      base_dy: {dy}\n"
                f"      base_dz: {dz}\n"
                f"      shift_body: robot0_link0\n"
                f"      quat_no_antipodal: true\n"
            )
            out_lines.append(block)
            n_entries += 1

    out_path = OUT_DIR / f"yz_heatmap_pi05_{suite}.yaml"
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path.write_text("".join(out_lines))
    print(f"[gen] wrote {out_path}  suite={suite}  entries={n_entries}")


if __name__ == "__main__":
    main()
