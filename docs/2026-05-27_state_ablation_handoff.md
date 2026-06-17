# State-Ablation Experiment — Handoff / Audit Brief

**Date:** 2026-05-27
**Author:** prior agent session (continued from `cond-gap-probe` branch work)
**Purpose:** Hand off to a fresh session for a *full independent inspection* of the
stack, our code changes, and the experiments. Treat every claim here as a
hypothesis to verify, not ground truth — in particular the **pi0 no-state result
looks suspicious** (see §6 Open Questions) and is the main reason this audit was
requested.

---

## 1. TL;DR of what we were testing

Question: **how much does each VLA policy depend on the proprioceptive `state`
input** (8-D: `eef_pos(3) + axis_angle(3) + gripper_qpos(2)`) on LIBERO /
LIBERO-Pro?

Method: for each policy, train a **"no-state" variant** (state removed) and
compare against the **"with-state"** baseline, on:
- **LIBERO-Pro** (16 sub-benchmarks = {spatial,object,goal,10} × {lan,object,swap,task}), 50 ep each
- **YZ heatmap** (10×10 grid of base-link xy/z perturbations × 4 suites × 3 ep)

Headline results (AFTER the quat fix in §3) — **verify these**:

| Policy | with-state | no-state | gap |
|---|---|---|---|
| pi0 (MEAN_STD norm, linear `state_proj` in suffix) | 34.5% | **0.4%** | +34.1 |
| pi05 (QUANTILES norm, state as **text tokens** in prompt) | 53.4% | 53.2% | +0.1 |
| smolvla | 39.2% | 35.8% | +3.4 |
| pi0fast | **broken** (token-head emits non-action vocab) | — | — |

Interpretation we landed on: pi0 is structurally state-dependent; pi05/smolvla
are not. **A later "vision-unfrozen" retrain of no-state pi0 (30k steps, full VLA
unfrozen) still scored 0.4%** — which is the result that "doesn't look right" and
triggered this audit.

---

## 2. Git worktrees & branches (THE most important orientation)

We use **separate git worktrees** of LeRobot, one per ablation, so the
no-state model code is isolated per policy. Each is selected at eval/train time
purely via `PYTHONPATH` (no conda reinstall).

| Worktree path | Branch | Contains |
|---|---|---|
| `/scratch/wl2707/research/robotics/lerobot` | `cond-gap-probe` | **main/with-state** code; all sbatches, configs, docs |
| `/scratch/wl2707/research/robotics/lerobot-no-state` | `pi0-no-state` | pi0 state removed in `modeling_pi0.py` |
| `/scratch/wl2707/research/robotics/lerobot-no-state-pi05` | `pi05-no-state` | pi05 state removed in `processor_pi05.py` |
| `/scratch/wl2707/research/robotics/lerobot-no-state-smolvla` | `smolvla-no-state` | smolvla state removed in `modeling_smolvla.py` |
| `/scratch/wl2707/research/robotics/lerobot-no-state-pi0fast` | `pi0fast-no-state` | pi0fast state removed |

The conda env (`/scratch/wl2707/miniforge3/envs/lerobot`) has lerobot installed
editable from the **main** worktree, so a server/train picks up a no-state
variant ONLY if `PYTHONPATH=<worktree>/src` is exported first. **Every no-state
sbatch does this — confirm it actually wins over the installed package.**

### 2a. Exact no-state code changes (audit these closely)

- **pi0** — `lerobot-no-state/src/lerobot/policies/pi0/modeling_pi0.py`,
  `PI0Pytorch.embed_suffix()` (~line 680). The `state_proj(state)` block that
  appended the state token to the **suffix** (alongside noisy actions) is
  commented out. `state_proj` Linear stays constructed (so the ckpt loads), just
  never called. ⚠️ **This changes the suffix sequence the flow-matching denoiser
  sees — the prime suspect for why no-state pi0 totally collapses.**
- **smolvla** — `lerobot-no-state-smolvla/.../smolvla/modeling_smolvla.py`,
  `VLAFlowMatching.embed_prefix()` (~line 680). State token was the **last token
  of the PREFIX** (after vision+language); removed. (Different position than pi0!)
- **pi05** — `lerobot-no-state-pi05/.../pi05/processor_pi05.py`. NOT a modeling
  change — the ablation drops `State: {state_str}` text from the prompt
  (`"Task: {task};\nAction: "` instead of `"Task: {task}, State: {state}; ..."`).
  So "no-state" means **3 different things** across the 3 policies — keep that in
  mind when comparing.

---

## 3. The quaternion / axis-angle antipodal bug (CRITICAL — affected ALL earlier numbers)

**This is documented in the vla-eval harness paper itself** (arXiv:2603.13966):
OpenVLA-OFT uses quat→axis-angle **without** antipodal normalization
(angle∈[0,2π], robosuite convention); the harness's default flips `w<0`
quaternions (angle∈[0,π]). The mismatch dropped LIBERO-Goal 97→83, Long 95→56 in
their paper. **Same bug bit pi0** (MEAN_STD propagates the OOD state; pi05's
QUANTILES + text-state masked it).

- Buggy default: `vla-evaluation-harness/src/vla_eval/rotation.py:~140` `quat_to_axisangle()` (does the antipodal flip)
- Correct alt: `.../benchmarks/libero/benchmark.py:~31` `_quat_to_axisangle_robosuite()` (no flip)
- Selector: `benchmark.py` ctor — `self._quat_to_aa = _quat_to_axisangle_robosuite if quat_no_antipodal else quat_to_axisangle`. **Default `quat_no_antipodal=False` = the buggy one.**
- We patched `libero_pro/benchmark.py` to accept & forward `quat_no_antipodal`.
- We set `quat_no_antipodal: true` in **every** `params:` block of the eval configs:
  - `vla-evaluation-harness/configs/libero_pro_all_50ep.yaml` (16 entries)
  - `vla-evaluation-harness/configs/yz_heatmap_10x10.yaml` (400) and `yz_heatmap_pi05_*.yaml` (100 each)
  - Generators that bake it in: `lerobot/scripts/eval/_gen_yz_heatmap_config.py`, `_gen_yz_heatmap_pi05_per_suite.py`

⚠️ Lines/offsets are approximate — `grep` for the symbol names, don't trust line numbers.

**Audit note:** the LeRobot training-side state composition is in
`lerobot/src/lerobot/processor/env_processor.py` `_quat2axisangle()` (keeps quat
as-is, no antipodal flip → matches openpi training). The *fix* makes eval match
training. Verify both sides actually agree.

---

## 4. Other infra fixes baked into the eval sbatches (all needed for a clean run)

1. **`BIND_HARNESS_SRC=1`** — without it, the Apptainer container uses its *baked*
   `vla_eval` source (no `quat_no_antipodal` arg) → `TypeError`. The flag overlays
   the host `vla-evaluation-harness/src` onto `/workspace/src` in the container.
2. **`rm -f /tmp/robosuite.log`** at sbatch start — shared nodes leave a
   root-owned `/tmp/robosuite.log`; robosuite import then dies with
   `PermissionError`. Symptom: every episode `fail=exception`, job "COMPLETED" in ~3 min.
3. **Per-policy `RESULTS_DIR`** (`.../results/<slug>/libero-pro`) — two jobs writing
   to the shared parent `results/` raced: the launcher's `rm *_shard*.json.lock`
   wildcard wiped a concurrent job's locks → partial/garbled results. Fixed in
   `eval_pi0_{with,no}state_libero_pro_*.sbatch`.
4. **Sharded launcher**: `lerobot/scripts/eval/run_libero_apptainer_sharded.sh`
   (NUM_SHARDS=16 typical). Server = `run_lerobot_server.sh` (WebSocket, in conda
   env); benchmark = Apptainer (libero / libero-pro). See CLAUDE.md "Server/client
   evaluation via vla-evaluation-harness".

---

## 5. Where everything lives

### Checkpoints (all local, `checkpoints/<step>/pretrained_model`)
| Model / variant | Path | Last step |
|---|---|---|
| pi0 with-state | `lerobot/outputs/train/pi0_libero_with_state_from_v044_2026-05-23_0140` | 020000 |
| pi0 no-state (frozen vision) | `lerobot-no-state/outputs/train/pi0_libero_no_state_from_v044_2026-05-19_2120` | 020000 |
| **pi0 no-state VISION-UNFROZEN** | `lerobot-no-state/outputs/train/pi0_libero_no_state_vision_unfrozen_from_v044_2026-05-26_1549` | 030000 |
| pi05 with-state | `lerobot/outputs/train/2026-02-23_0232_pi05_libero` | 020000 |
| pi05 no-state (frozen vision) | `lerobot-no-state-pi05/outputs/train/pi05_libero_no_state_from_libero_2026-05-23_0156` | 020000 |
| **pi05 no-state VISION-UNFROZEN** | `lerobot-no-state-pi05/outputs/train/pi05_libero_no_state_vision_unfrozen_from_libero_2026-05-26_2218` | 030000 |
| smolvla no-state | `lerobot-no-state-smolvla/outputs/train/smolvla_libero_no_state_from_libero_2026-05-23_2110` | 020000 |

Starting checkpoints (HF): pi0 ← `lerobot/pi0_libero_finetuned_v044`; pi05 ←
`lerobot/pi05_libero_finetuned`.

### Eval results — `vla-evaluation-harness/results/<slug>/`
- `pi0_with_state_from_v044_step020000/libero-pro`
- `pi0_libero_no_state_from_v044_step020000/libero-pro`
- `pi0_no_state_vision_unfrozen_step030000/libero-pro` ← the suspicious 0.4% run
- `pi05_with_state_2026-02-23_step020000/libero-pro`, `pi05_nostate_libero_finetuned_step020000/libero-pro`
- `smolvla_{with,no}_state_libero_finetuned_step020000/libero-pro`
- `pi0fast_{with,no}_state_from_v044_step020000/libero-pro` (broken — token bug)
- YZ heatmaps: `pi0_{with_state,nostate}_yz_heatmap_step020000/yz_heatmap`, `pi05_{with_state,nostate}_yz_heatmap_step020000/yz_heatmap/<suite>`
- `*_BUGGY_<ts>` dirs = pre-quat-fix results, archived for reference.
- Each result is per-shard JSON `<bench>_shard<i>of<N>.json`; aggregate by
  summing `tasks[].episodes[].metrics.success`.
- Rollout videos: `pi0_nostate_vu_videos/*.mp4` (server `--save_videos --video_dir`).

### Heatmap figure
`lerobot/outputs/analysis/yz_heatmap_postfix/yz_heatmap_postfix_pi0_pi05.png`
(4 variants × 4 suites; hatched cells = pi0 yz dual hit walltime, ~60% coverage).

### Key sbatches (`lerobot/scripts/`)
- Train (vision-unfrozen): `train/run_libero_train_pi0_no_state_vision_unfrozen_from_v044.sbatch`, `train/run_libero_train_pi05_no_state_vision_unfrozen_from_libero.sbatch`
- Train (frozen-vision baselines): `train/run_libero_train_pi0_no_state_from_v044.sbatch`, `..._pi05_no_state_from_libero.sbatch`
- Eval: `eval/eval_pi0_nostate_vision_unfrozen_libero_pro_50ep.sbatch`, `eval/eval_{pi0,pi05,smolvla,pi0fast}_{with,no}state_libero_pro_50ep.sbatch`, yz: `eval/eval_pi0_yz_heatmap_dual.sbatch`, `eval/eval_pi05_yz_heatmap_dual_per_suite.sbatch`
- Smoke (video): `eval/_pi0_nostate_vu_videos.sbatch`

---

## 6. Open questions / things to inspect (why this handoff exists)

1. **Is no-state pi0's 0.4% real or an artifact?** It's 0.4% both frozen-vision and
   vision-unfrozen (30k steps), training loss decreased normally (0.63→0.40),
   rollouts run the full 220 steps (not crashing) but never complete tasks. We
   argued the quat fix is *moot* for no-state pi0 (state never enters the net), so
   0.4% should be genuine — **but verify that claim**: confirm the no-state
   `embed_suffix` edit doesn't accidentally break the suffix length / position
   ids / attention mask in a way that corrupts the action tokens too.
2. **Suffix vs prefix asymmetry**: removing the state token shortens pi0's
   *suffix* (action stream) but smolvla's *prefix* (conditioning). Does pi0's
   removal shift positional encodings / break the AdaRMS/time-embedding indexing?
   This is the most likely "our change is wrong" culprit.
3. **pi0fast token bug** is unrelated to all the above: serving emits non-action
   vocab (`['Action', '苤', ...]` assertion). Likely a broken/undertrained 020000
   ckpt (OOM'd + resumed during training). Needs separate triage.
4. Confirm the **harness state composition** the server advertises
   (`eef_pos3_axisangle3_gripper2`) matches what each ckpt was trained on; the
   logs show a `Spec mismatch: observation [state]: ... vs raw` warning on every
   run — benign or not?
5. pi05 vision-unfrozen (030000) is trained but **not yet evaluated** — matched
   comparison still pending.

---

## 7. SLURM setup & gotchas (NYU Greene/HPC)

- **Login node has no GPU.** Use a sleep-infinity job or sbatch; never run CUDA on login.
- **Accounts** (`sacctmgr list assoc user=$USER`): `torch_pr_1002_tandon_priority`,
  `torch_pr_1002_tandon_advanced`, `torch_pr_63_tandon_advanced`,
  `torch_pr_1002_general`, `torch_pr_63_general`. The skill's default
  `torch_pr_981_*` is **invalid** for this user.
- **Per-user GPU cap**: priority account hits `QOSMaxGRESPerUser` quickly. Spread
  concurrent jobs across `1002_advanced` + `63_advanced` to run in parallel.
- **Partition routing gotcha** (cost us 2 failed submits): a generic `--gres=gpu:1`
  + `--constraint="h100|a100|l40s|h200"` can land in `(ReqNodeNotAvail, may be
  reserved)` with an estimated start *tomorrow*, even with idle nodes. **Match a
  spec known to run**: `--gres=gpu:h100:1 --partition=h100_tandon` (training ran on
  `h100_tandon`; an l40s eval ran on `l40s_public`). Reason flips from
  `ReqNodeNotAvail` → `(Priority)` = normal queue wait once routing is right.
- **GPU types available**: a100 / h100 / h200 / l40s only.
- **Walltime/OOM observations** (H100 80GB, full-VLA-unfrozen pi0 ≈ 3.5B trainable):
  - `--mem=64G` cgroup **OOMs** during dataset prefetch with `num_workers=8` **if a
    sim env is also constructed**. Fix used: drop `--env.type` (training needs no
    env; saves ~5GB) — then `num_workers=8` is fine at 64G.
  - `gradient_checkpointing=false` + `batch_size=8` fits in **44/80 GB** and runs
    **0.275 s/step @ 96% GPU util** (vs 0.43 s/step with grad-ckpt on). 30k steps ≈
    2.3 h compute. Bigger batch won't help (GPU already saturated).
  - In-process LIBERO eval **SIGABRTs** in this conda env → all training sbatches
    set `eval_freq > steps` + `eval_before_train=false`; evaluate ckpts afterward
    via the Apptainer harness.
- **SSH to compute node**: always `cd /scratch/wl2707/research/robotics/lerobot && ...`
  first (relative paths fail from `$HOME`). Prefer host-side helper scripts invoked
  by **absolute** path.
- **Cosmetic "FAILED"**: video/smoke sbatches that `trap 'kill $server'` exit
  non-zero under `set -e` → SLURM marks FAILED even though work completed. Check
  the log tail, not just the state.

---

## 8. How to reproduce a single eval (smallest loop)

```bash
cd /scratch/wl2707/research/robotics/lerobot
# Edit CKPT / POLICY_SLUG inside the sbatch, then:
sbatch --account=torch_pr_1002_tandon_advanced \
       scripts/eval/eval_pi0_nostate_vision_unfrozen_libero_pro_50ep.sbatch
# Tally:
python3 - <<'PY'
import json, glob
from collections import defaultdict
root="vla-evaluation-harness/results/pi0_no_state_vision_unfrozen_step030000/libero-pro"
# (use absolute path; this is illustrative)
by=defaultdict(lambda:[0,0])
for f in glob.glob(f"{root}/*.json"):
    d=json.load(open(f))
    for tk in d.get('tasks',[]):
        for e in tk.get('episodes',[]):
            by[d['benchmark']][1]+=1
            if e.get('metrics',{}).get('success'): by[d['benchmark']][0]+=1
S=sum(v[0] for v in by.values()); T=sum(v[1] for v in by.values())
print(f"TOTAL {S}/{T} = {S/T*100:.1f}%")
PY
```

CLAUDE.md (repo root) has the canonical 4-way-CFG notes and the harness quick
start; this doc layers the state-ablation specifics on top.
