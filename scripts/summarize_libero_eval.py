#!/usr/bin/env python
"""
Summarize LeRobot eval results after `lerobot-eval` has run.

Reads one or more eval_info.json files and writes a text summary (and optionally
copies failed-episode videos into a folder next to the summary):

- Overall success rate; per-suite and per-task tables; failing-episodes table.
- If there are failing episodes, their videos are copied to failed_episodes/ next to the summary .txt file.

Prompts from LIBERO when available. Schema: "overall", "per_group", "per_task".

Usage:
  python scripts/summarize_libero_eval.py --eval_dir outputs/eval/<run_id>
  python scripts/summarize_libero_eval.py --eval_dir .../spatial --eval_dir .../10_goal --output combined.txt
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import shutil
from collections import defaultdict
from pathlib import Path
from typing import Any

# (suite, task_id) -> language prompt (filled when LIBERO is available)
_PROMPTS: dict[tuple[str, int], str] = {}

# Table column widths
_W_SUITE = 18
_W_TID = 8
_W_PCT = 10
_W_EP = 10
_W_VIDEO = 70

FAILED_EPISODES_DIR = "failed_episodes"


def _load_libero_prompts(per_task: list[dict[str, Any]]) -> None:
    """Populate _PROMPTS from LIBERO benchmark (suite, task_id) -> language."""
    global _PROMPTS
    _PROMPTS = {}
    try:
        from libero.libero import benchmark as libero_bench
    except ImportError:
        return

    # Some LIBERO benchmarks print info logs when instantiated; silence them here.
    bench = libero_bench.get_benchmark_dict()
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        for entry in per_task:
            suite = entry.get("task_group")
            task_id = entry.get("task_id", 0)
            if suite not in bench or task_id < 0:
                continue
            try:
                s = bench[suite]()
                if task_id >= len(s.tasks):
                    continue
                _PROMPTS[(suite, task_id)] = getattr(s.tasks[task_id], "language", "")
            except Exception:
                continue


def _pct(x: float | None) -> str:
    return f"{x:.1f}%" if isinstance(x, (int, float)) else "nan"


def _success_rate(successes: list[bool]) -> float:
    if not successes:
        return float("nan")
    return 100.0 * sum(bool(s) for s in successes) / len(successes)


def _collect_fail_rows(per_task: list[dict[str, Any]]) -> list[tuple[str, int, int, str, str]]:
    """(suite, task_id, episode_idx, video_path, prompt) for each failed episode."""
    rows = []
    for entry in per_task:
        suite = entry.get("task_group", "unknown")
        task_id = entry.get("task_id", 0)
        metrics = entry.get("metrics", {}) or {}
        successes = metrics.get("successes", []) or []
        videos = metrics.get("video_paths", []) or []
        prompt = _PROMPTS.get((suite, task_id), "")
        n = max(len(successes), len(videos))
        succ = list(successes) + [None] * (n - len(successes))
        vid = list(videos) + [None] * (n - len(videos))
        for i, (ok, v) in enumerate(zip(succ, vid)):
            if ok is False:
                rows.append((suite, task_id, i, v if v else "-", prompt))
    return rows


def _resolve_video_path(video: str, eval_dirs: list[Path]) -> Path | None:
    """Resolve video path from JSON to a real file path."""
    if not video or video == "-":
        return None
    src = Path(video)
    if src.is_file():
        return src
    # Relative paths in per_task are often relative to each eval_dir.
    for base in eval_dirs:
        candidate = base / src
        if candidate.is_file():
            return candidate
    return None


def _copy_failed_videos(
    fail_rows: list[tuple[str, int, int, str, str]],
    dest_dir: Path,
    eval_dirs: list[Path],
) -> int:
    """Copy failed-episode videos into dest_dir (only copies when source path exists as a file)."""
    to_copy: list[tuple[Path, Path]] = []
    for suite, task_id, ep, video, _ in fail_rows:
        src = _resolve_video_path(video, eval_dirs)
        if src is None:
            continue
        suffix = src.suffix or ".mp4"
        to_copy.append((src, dest_dir / f"{suite}_{task_id}_ep{ep}{suffix}"))
    if to_copy:
        dest_dir.mkdir(parents=True, exist_ok=True)
        for src, dest in to_copy:
            shutil.copy2(src, dest)
    return len(to_copy)


def _merge_eval_infos(infos: list[dict[str, Any]]) -> dict[str, Any]:
    """Merge multiple eval_info dicts into one as if they were a single run."""
    # Merge per_task by (task_group, task_id): concatenate successes and video_paths
    merged_tasks: dict[tuple[str, int], dict[str, Any]] = {}
    for info in infos:
        for e in info.get("per_task") or []:
            key = (e.get("task_group", "unknown"), e.get("task_id", 0))
            m = e.get("metrics") or {}
            if key not in merged_tasks:
                merged_tasks[key] = {"successes": [], "video_paths": []}
            merged_tasks[key]["successes"].extend(m.get("successes") or [])
            merged_tasks[key]["video_paths"].extend(m.get("video_paths") or [])

    per_task = [
        {
            "task_group": tg,
            "task_id": tid,
            "metrics": {"successes": v["successes"], "video_paths": v["video_paths"]},
        }
        for (tg, tid), v in sorted(merged_tasks.items())
    ]

    # Recompute per_group from merged per_task
    group_successes: dict[str, list[bool]] = defaultdict(list)
    for e in per_task:
        tg = e.get("task_group", "unknown")
        group_successes[tg].extend((e.get("metrics") or {}).get("successes") or [])

    per_group = {
        suite: {"pc_success": _success_rate(successes), "n_episodes": len(successes)}
        for suite, successes in group_successes.items()
    }

    all_successes: list[bool] = []
    for e in per_task:
        all_successes.extend((e.get("metrics") or {}).get("successes") or [])
    overall = {
        "pc_success": _success_rate(all_successes),
        "n_episodes": len(all_successes),
    }

    return {"overall": overall, "per_group": per_group, "per_task": per_task}


def summarize_eval_info(info: dict[str, Any]) -> str:
    """Build summary text from eval_info dict."""
    overall = info.get("overall") or {}
    per_group = info.get("per_group") or {}
    per_task = info.get("per_task") or []
    lines: list[str] = []

    # Overall
    lines.append("==== Overall ====")
    lines.append(
        f"overall success: {_pct(overall.get('pc_success'))} over {overall.get('n_episodes')} episodes"
    )
    lines.append("")

    # By suite
    if per_group:
        lines.append("==== By suite ====")
        lines.append(f"{'suite':<{_W_SUITE}} | {'success':>{_W_PCT}} | {'n_episodes':>{_W_EP}}")
        lines.append("-" * (_W_SUITE + _W_PCT + _W_EP + 8))
        for suite, g in per_group.items():
            lines.append(
                f"{suite:<{_W_SUITE}} | {_pct(g.get('pc_success')):>{_W_PCT}} | {g.get('n_episodes') or 0:>{_W_EP}}"
            )
        lines.append("")

    # By task
    if per_task:
        _load_libero_prompts(per_task)
        by_suite: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for e in per_task:
            by_suite[e.get("task_group", "unknown")].append(e)

        lines.append("==== By task (per suite) ====")
        lines.append(
            f"{'suite':<{_W_SUITE}} | {'task_id':>{_W_TID}} | {'success':>{_W_PCT}} | {'episodes':>{_W_EP}} | prompt"
        )
        lines.append("-" * 60)
        for suite in sorted(by_suite):
            for entry in sorted(by_suite[suite], key=lambda e: e.get("task_id", 0)):
                tid = entry.get("task_id", 0)
                m = entry.get("metrics") or {}
                succ = m.get("successes") or []
                rate = _success_rate(succ)
                lines.append(
                    f"{suite:<{_W_SUITE}} | {tid:>{_W_TID}} | {_pct(rate):>{_W_PCT}} | {len(succ):>{_W_EP}} | {_PROMPTS.get((suite, tid), '')}"
                )
        lines.append("")

        # Failing episodes
        lines.append("==== Failing episodes (with videos, if any) ====")
        fail_rows = _collect_fail_rows(per_task)
        if not fail_rows:
            lines.append("  (no failing episodes found)")
        else:
            lines.append(
                f"{'suite':<{_W_SUITE}} | {'task_id':>{_W_TID}} | {'episode':>7} | {'video':<{_W_VIDEO}} | prompt"
            )
            lines.append("-" * 80)
            for suite, tid, ep, video, prompt in fail_rows:
                lines.append(
                    f"{suite:<{_W_SUITE}} | {tid:>{_W_TID}} | {ep:>7} | {video:<{_W_VIDEO}} | {prompt}"
                )

    return "\n".join(lines).rstrip() + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Summarize LeRobot eval results into eval_summary.txt."
    )
    parser.add_argument(
        "--eval_dir",
        type=str,
        action="append",
        required=True,
        help="Directory containing eval_info.json (can be passed multiple times).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help=(
            "Path to summary file. "
            "Defaults to <eval_dir>/eval_summary.txt when a single eval_dir is given, "
            "or ./eval_summary.txt when multiple eval_dir values are provided."
        ),
    )
    parser.add_argument(
        "--title",
        type=str,
        default=None,
        help="Title line to print at the top of the summary (e.g. job name or run id).",
    )
    args = parser.parse_args()

    eval_dirs = [Path(d) for d in args.eval_dir]
    infos: list[dict[str, Any]] = []
    for d in eval_dirs:
        info_path = d / "eval_info.json"
        if not info_path.is_file():
            raise FileNotFoundError(f"Could not find eval_info.json at {info_path}")
        with info_path.open() as f:
            infos.append(json.load(f))

    if len(infos) == 1:
        merged = infos[0]
    else:
        merged = _merge_eval_infos(infos)

    summary = summarize_eval_info(merged)
    if args.title:
        summary = f"{args.title}\n\n{summary}"

    if args.output is not None:
        out_path = Path(args.output)
    elif len(eval_dirs) == 1:
        out_path = eval_dirs[0] / "eval_summary.txt"
    else:
        out_path = Path("eval_summary.txt")

    fail_rows = _collect_fail_rows(merged["per_task"])
    failed_dir = out_path.parent / FAILED_EPISODES_DIR  # next to summary .txt file
    n_copied = _copy_failed_videos(fail_rows, failed_dir, eval_dirs)
    if n_copied:
        summary = summary.rstrip() + f"\n\nFailed videos copied to: {failed_dir}\n"

    out_path.write_text(summary, encoding="utf-8")


if __name__ == "__main__":
    main()
