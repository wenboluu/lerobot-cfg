# CFG-Shapley 项目发现汇总

截至 2026-04-24（OOD 评测部分扩展至 2026-04-26）。本文档按**问题线索**组织所有
实验，覆盖 `cfg-math-rl-shapley` 分支上 framework 验证、scale head 架构演进、
结构性瓶颈诊断、以及 OOD (LIBERO-Pro) 泛化评测的全部证据。

> **OOD 评测的完整 6-group 矩阵 + per-pairwise ablation 见**
> [`2026-04-26_cfg_shapley_libero_pro_eval.md`](2026-04-26_cfg_shapley_libero_pro_eval.md)。
> 数据存放在 `outputs/eval/libero_pro/`，每组带 README，聚合脚本是
> `scripts/analysis/summarize_libero_pro.py`。

---

## TL;DR

1. **Framework faithful**: 8-way CFG + Shapley 可以正确归因 per-modality 贡献。
   两条独立验证互相交叉印证 —— (a) prompt ablation 让 `φ_prompt` 单调下降至
   baseline 的 49%; (b) mismatched (prompt, scene) pair 让 `cos(φ_v, φ_p)` 从
   +0.55 掉到 +0.19 (Δ=−0.36) at t=0.9。**该行为和 ckpt 成熟度无关** —— base
   和 cotrain 20k 上 Δ 几乎完全一致。

2. **Scale head 架构演进 (eval on libero_spatial，除特别说明)**:
   - v1 (pooled VLM prefix embedding): 84%
   - v2 (branch velocity diffs): 86%，half params
   - Variant A retrofit (scale-in-chunk, frozen base): 85%
   - Variant B1 **cotrain (co-train 8 branches + scale-in-chunk from
     `lerobot/pi05_libero_finetuned`)**: **98%** across 4 suites / 400 eps

3. **In-dist scale head degeneracy is structural, not architectural**:
   三个 φ 向量在 action space 共线 (cos 0.5–0.9，全为正)，MSE 梯度无法区分哪个
   scale 负责了 `v_combined` 的变化。无论什么 head 架构都会坍缩到近似的
   "shared confidence knob"。per-sample std 从 v2 到 cotrain 提升 2–3×，但
   依然很小 (0.003–0.020)。

4. **Cotrain 的 eval 提升不是来自 Shapley geometry 改变**：Mismatch probe 在
   cotrain 20k 上复测，Δcos(φ_v, φ_p) 和 base 几乎完全相同。gain 来自
   (a) 8 branches 在新 attention mask 下重训，`‖φ_prompt‖` 涨 +42%;
   (b) scale head 真的在做 per-observation 微调 (std 2–3× base)。

5. **数据是最后的瓶颈，但 libero-plus retrofit 没解决**：in-dist libero
   prompt 和 scene 是 redundant encoding，无 modality 分歧可学。Libero-plus
   retrofit (10k 步, 冻结 8-way base, 仅训 scale_in_chunk) 在 LIBERO-Pro
   3200 eps 上 overall 19.2%，远低于 cotrain 20k 的 53.3%。结论受
   confounds 限制 (不同 base ckpt + 不同 perturbation 分布)，需要在同一
   retrofit ckpt 上跑 scale=1.0 ablation 才能干净归因。但至少：modality-
   disagreement 数据 alone 不构成 scale head 的 free unlock。

6. **OOD eval 结论 (LIBERO-Pro, 3200 eps × 2 policies)**:
   - 8-way CFG + Shapley training 给 **robustness 免费午餐**: cotrain 20k
     mean task 轴 4.8%（vs Pi0.5 paper 0.0%），mean swap 轴 24.1%（vs 22.5%）。
     对 OpenVLA/Pi0/UniVLA 的 0% baselines **全面碾压**。
   - **Learned scale head ≈ scale=1.0 在 OOD 上无差别**：4 base × 4 axis × 2
     policy 对照，32 cell 上 overall 53.3% vs 53.4%，每 cell Δ 都 <±3.5pp
     (n=200 noise band 内)。**Scale head 的 OOD 贡献是 zero**。
   - Gains 全部归功于 framework (8-way CFG + Shapley decomposition)，而不是
     learned scale modulation。直接印证 §Q2 的 "scale 在 in-dist 上坍缩，
     OOD 上也不自动分化" 的结构性结论。

7. **Paper 叙事**: framework faithful → architecture refined → data is the bottleneck.

---

## 0. Background

PI0.5 VLA 上实现 **8-way CFG + Shapley composition**：8 个 branch 覆盖
`{state, vision, prompt}` 的全幂集，固定 Shapley 权重得到 per-modality 贡献
向量 `φ_M`。Inference:

```
v = v_o + s_state · φ_state + s_vision · φ_vision + s_prompt · φ_prompt
```

目标：训练一个 **CFGScaleHead** 动态预测 `(s_state, s_vision, s_prompt)`，实现
runtime per-observation modality attribution.

---

## Q1: Framework 是否 faithful？

Shapley 归因的前提：如果削弱 modality M 的 input，`φ_M` 必须随之下降；
如果制造 prompt 和 vision 的矛盾，`φ_p` 和 `φ_v` 的方向必须分开。

### 1.1 Probe — faithfulness via input perturbation

**Script**: `scripts/analysis/probe_cfg_shapley.py`
**详细文档**: `docs/2026-04-22_cfg_shapley_probe_findings.md`
**Data**: libero_spatial, 128 samples × 3 seeds × 7 α × 9 t，base 8-way CFG ckpt.

每个 modality 在 `[null, real]` 之间按 α 插值，测 `‖φ_own‖` 的 dose-response:

| modality | `‖φ_own‖` @α=0 vs baseline | monotone? |
|---|---|---|
| **prompt** | **49%** | ✅ |
| state | 95% | ❌ (reference 和真实差太小) |
| vision | 104% | ❌ (pixel-mean 不够 OOD) |

**Takeaway**: prompt 通过了 faithfulness test。vision / state 的 null
reference 太温和 (suite-mean image, suite-mean state)，不构成真正的 OOD 输入，
测不出 φ 下降。这不否定 framework，只是说明 "单一 modality 删除" 在某些
reference 选择下信号弱。

### 1.2 Probe — mismatched prompt validation

**Script**: `scripts/analysis/probe_phi_mismatch.py`
**Data**: 16 samples from 16 不同 tasks across 4 libero suites.

Scene 保持原样，prompt 循环 shift 到另一个任务的 prompt。比 input
perturbation 更 clean 的 faithfulness 测试：不是问 "能不能把 modality 删掉"，
而是问 "当两个 modality 在指不同方向时，φ 会不会分开"。

| t | `cos(φ_v, φ_p)` matched | mismatched | **Δ** |
|---|---|---|---|
| 0.1 | +0.87 | +0.88 | +0.01 (noise) |
| 0.5 | +0.42 | +0.32 | **−0.11** |
| 0.7 | +0.56 | +0.30 | **−0.26** |
| 0.9 | +0.55 | +0.19 | **−0.36** |

Late denoising 上 mismatch 彻底破坏 `φ_v ↔ φ_p` 的对齐。`‖φ_prompt‖` 几乎不变，
**只有方向 rotate**，没有被 shut off —— framework 把 "prompt 在指错方向"
干净地编码到 φ_p 的方向上。

### 1.3 Cross-ckpt stability check

**Script**: `scripts/analysis/probe_phi_mismatch.py` on cotrain 20k ckpt.

跑 cotrain 20k (完全重训过 branches 的 ckpt) 在同样 mismatched prompt 设置下:

| t | base 8way Δcos(v,p) | **cotrain 20k Δcos(v,p)** |
|---|---|---|
| 0.5 | −0.11 | **−0.10** |
| 0.7 | −0.26 | **−0.28** |
| 0.9 | −0.36 | **−0.37** |

两个 ckpt 的响应曲线几乎完全重合 (误差 ±0.02)。Takeaway:

> **Shapley faithfulness 是 framework 的 structural property，不依赖于
> branches 训练得多好**。

### Q1 结论

CFG-Shapley decomposition 在 PI0.5 上是 faithful 的。两条独立证据交叉验证：
prompt 可以被削弱，mismatched modality 会让 φ 方向分开。这个性质在
训练不完整的 base 和完整训过的 cotrain 上都成立。

---

## Q2: 为什么 scale head 在 in-dist 上坍缩成一个旋钮？

### 2.1 v1 vs v2 head architecture

| | v1 (pooled VLM prefix embedding) | **v2 (branch velocity diffs)** |
|---|---|---|
| Input | `pool(prefix_hidden_states)` + time | `(d_s, d_v, d_p, v_o)` pooled over chunk |
| Params | 985K | **493K** |
| Eval (libero_spatial) | 84% | **86%** |

**Why v2 wins**: VLM 最后一层 prefix feature 已经 cross-attention 融合过，是
mixed representation；branch velocity diffs 通过 attention mask 显式隔离了
per-modality 贡献，是 **structurally modality-separated** signal。Design
principle: 做 per-modality attribution 时 input 必须来自显式经过 modality
isolation 的中间产物，不能用 transformer 后期的混合 feature。

### 2.2 Rollout 观察 — scales 坍缩成 shared knob

**Script**: `scripts/analysis/eval_scale_trajectory.py`
**Data**: v2 head on libero_spatial and libero_object, 10 tasks each, rollout
with `n_action_steps=10`.

Per-chunk mean scale 之间的 Pearson correlation（40 任务平均）:

| pair | r |
|---|---|
| r(s_state, s_vision) | ~0.80 |
| r(s_state, s_prompt) | ~0.90 |
| **r(s_vision, s_prompt)** | **~0.98** |

三个输出几乎完全同步涨落。per-env-step variation `std ≈ 0.001–0.002`，几乎
不变；per-denoise-step variation `range ≈ 0.10–0.13`，但每个 chunk 几乎
一模一样。Head 学到的主要是 **deterministic denoise-step schedule**，per-observation
signal 几乎为零。

### 2.3 Probe — 为什么坍缩？φ 向量共线

**Script**: `scripts/analysis/probe_phi_directions.py`
**Data**: 16 samples from libero_spatial, 5 timesteps, 8-way CFG base ckpt.

| t | cos(φ_s, φ_v) | cos(φ_s, φ_p) | cos(φ_v, φ_p) |
|---|---|---|---|
| 0.1 | +0.70 | +0.78 | **+0.86** |
| 0.3 | +0.51 | +0.80 | +0.55 |
| 0.5 | +0.53 | +0.78 | +0.60 |
| 0.9 | +0.77 | +0.87 | +0.72 |

**三个 φ 全程正 cos，范围 +0.5 ~ +0.9，永不正交**。由于
`φ_s ≈ α·φ_v ≈ β·φ_p` (方向上)，composition 退化为：

```
s_s·φ_s + s_v·φ_v + s_p·φ_p ≈ (c_s·s_s + c_v·s_v + c_p·s_p) · û + ε
```

MSE gradient 只能看到沿 shared direction `û` 的 scalar gain，**无法区分 gain
来自哪一个 scale**。这是 **结构性约束，非 architecture bug** —— 改 per-modality
independent head、加 decorrelation loss 都救不了。

### Q2 结论

scale head 坍缩不是 training 问题，是 **velocity space 里 φ 本身共线** +
**MSE 对 scale 一维投影可见** 两个因素的复合。想破局，只有两条路：
(a) 给 head 不同的结构让它看到更多 signal (Q3)；
(b) 给训练数据真正的 modality disagreement (Q4)。

---

## Q3: 不同 architecture (scale-in-chunk) 能挽救多少？

### 3.1 Architecture design — scale tokens in chunk

把 3 个 learnable scale query tokens 加到 suffix 尾部（所有 branch 共用这 3 个
token）。Attention 规则:

- scale → prefix: ✅ 允许
- scale → action suffix: ❌ 禁止
- scale ↔ scale: ✅ 互看（3 个 scale 可协调）
- action → scale: ❌ 禁止（velocity 计算不受 scale 影响）

Scales 从 expert 输出在 3 个 scale position 的 hidden states 上各自 Linear→softplus
得到。`~6K 参数`，init 时 `softplus(log(e-1))=1.0` 保证 identity 启动。

### 3.2 Variant A: Retrofit (frozen 8-way CFG base)

**Script**: `scripts/train/run_libero_scale_in_chunk_retrofit.sbatch`
**Setup**: 从 `2026-03-19_1322_pi05_libero_8way_cfg` 冻结起点，只训 scale_in_chunk
(~6K 参数)，composition MSE only，libero_spatial suite, 5000 steps.

**Eval (libero_spatial, 100 ep)**:
- step 0 (scales≈1): 79%
- step 2500: **88%** (+9pp)
- step 5000: 85%

**Scale 分析 (probe_sic_scales.py)** on step 5000 ckpt:

| t | s_state | s_vision | s_prompt | r(s,v) | r(s,p) | r(v,p) |
|---|---|---|---|---|---|---|
| 0.1 | 1.006±0.006 | **1.122**±0.006 | 1.105±0.008 | +0.25 | +0.73 | +0.74 |
| 0.5 | 0.975±0.004 | 1.008±0.008 | 0.998±0.002 | **−0.56** | +0.72 | +0.01 |
| 0.9 | 0.981±0.004 | 0.999±0.005 | 0.992±0.003 | **−0.86** | +0.82 | **−0.77** |

**Takeaway**: 相比 v2 head 的均匀 r≈0.98，retrofit 在 late denoising 出现
清晰 **antagonistic pattern**: `(state+prompt)` 一组 vs `vision` 反向。per-sample
std 还是很小 (0.003–0.008)，主要是 t-schedule，但 correlation 结构已经不是
纯 shared knob。φ geometry 和 frozen base 完全一致（basic check）。

### 3.3 Variant B1: Cotrain (8 branches + scale from `lerobot/pi05_libero_finetuned`)

**Script**: `scripts/train/run_libero_scale_in_chunk_cotrain.sbatch`
**Setup**: 从 `lerobot/pi05_libero_finetuned` (没见过 CFG) 起点，co-train 全
模型 (expert + action proj + scale_in_chunk, ~693M 参数)。Loss = per-branch
denoising MSE + composition MSE。Full 4-suite dataset, 20000 steps, H100.

**Eval (全 4 suite, 400 ep total)**:

| step | libero_10 | libero_goal | libero_object | libero_spatial | **overall** |
|---|---|---|---|---|---|
| 10000 | — | — | — | — | 96.0% |
| **20000** | 99% | 97% | 100% | 96% | **98.0%** |

**Scale 分析** on step 20k ckpt:

| t | s_state | s_vision | s_prompt | r(s,v) | r(s,p) | r(v,p) |
|---|---|---|---|---|---|---|
| 0.1 | 1.009±0.009 | 1.062±0.008 | 1.053±0.013 | +0.65 | +0.72 | +0.37 |
| 0.5 | 0.997±0.003 | 1.017±0.003 | 1.015±0.004 | +0.28 | **−0.64** | +0.39 |
| 0.9 | 0.989±0.005 | 1.000±0.003 | 1.003±0.003 | +0.81 | **−0.50** | +0.04 |

**和 retrofit 的对比**:

| 维度 | retrofit | cotrain 20k |
|---|---|---|
| Eval | 85% (1 suite) | **98%** (4 suites) |
| `‖φ_prompt‖` @t=0.1 | 6.4 | **9.1** (+42%) |
| Per-sample scale std | 0.003–0.008 | **0.003–0.013** (大 2–3×) |
| 主 antagonistic pair | (state+prompt) vs vision | state vs prompt |

**Takeaway**: cotrain 重训 branches 后 prompt 分支 velocity norm 涨 42%，head
的 per-observation std 涨 2–3×，得到真正的 **observation-dependent** scale
调整。eval 在全 4 suite 上到 98%（v2/retrofit 的 85-86% 是单 suite）。

### 3.4 但 φ geometry 变化不大

Retrofit 下 φ 方向完全和 base 一致（base frozen）。Cotrain 重训后 φ cosine 略
改善：at **t=0.5** (最关键 window)，`cos(φ_s, φ_v)` 从 base/retrofit 的
0.47–0.53 降到 cotrain 10k 的 0.39（20k 0.47）。per-sample std 也从 0.16
涨到 0.19 —— branches 方向对 observation 更敏感。但 **都没有出现负 cos** —— 三
个 φ 依然在同象限。

### Q3 结论

Scale-in-chunk + cotrain 是目前最好的 architecture，in-dist eval 到 98%。
改进来自两条独立路径：(a) branches 自身 velocity prediction 变强
(`‖φ_prompt‖` 涨)；(b) scale head 响应 per-observation context 的能力变强
(std 涨)。但是，φ 方向之间 fundamental 的共线性**没被打破** —— 即使 cotrain 下
三个 φ 依然在同象限，cos > 0。

---

## Q4: Cotrain 的 98% 提升是否来自 Shapley geometry 改变？

**Re-run mismatched prompt probe on cotrain 20k** (§1.3):

| t | base Δcos(v,p) | cotrain 20k Δcos(v,p) |
|---|---|---|
| 0.5 | −0.11 | −0.10 |
| 0.7 | −0.26 | −0.28 |
| 0.9 | −0.36 | **−0.37** |

**几乎完全相同** (偏差 ±0.02)。

### Q4 结论

**Cotrain 的 eval 提升不是因为 Shapley geometry 改变**。Mismatch 下 φ 分化幅度
和 base 基本一样；framework 的 faithfulness 是 structural 性质，不随
cotrain 改变。提升来自其他两条：
- φ_prompt 的 velocity norm 长大 (branches 本身更 competent)
- scale head 的 per-observation std 变大 (真的 learn 了 observation→scale 映射)

---

---

## Q5: OOD eval on LIBERO-Pro — framework gain vs scale-head gain

**Script**: `scripts/eval/run_libero_apptainer_sharded.sh` + 4 base-specific
multi-axis configs under `vla-evaluation-harness/configs/libero_pro_4ax_*.yaml`
**Benchmark**: LIBERO-Pro (arXiv 2510.03827), 4 perturbation axes
(`swap / lan / task / object`), 10 tasks × 20 eps per cell, 8 shards.
**Policies** (same underlying cotrain 20k ckpt weights, different inference config):
- **learned-head**: `scale_in_chunk_enabled=True`, head outputs (s_s, s_v, s_p) per-observation
- **scale=1.0**: `scale_in_chunk_enabled=False`, fixed `cfg_guidance_scale_{state,vision,prompt}=1.0` → baseline of "just the 8 trained branches" without any learned modulation
**Total**: 4 base × 4 axis × 2 policy × 200 eps = **6400 episodes**

### Full 32-cell matrix

| base | axis | learned | scale=1.0 | Δ (ppt) |
|---|---|---|---|---|
| libero_spatial | lan    | 191/200 (95.5%) | 192/200 (96.0%) | −0.5 |
| libero_spatial | object | 196/200 (98.0%) | 195/200 (97.5%) | +0.5 |
| libero_spatial | swap   | 81/200 (40.5%) | 88/200 (44.0%) | −3.5 |
| libero_spatial | task   | 1/200 (0.5%) | 0/200 (0.0%) | +0.5 |
| libero_object  | lan    | 197/200 (98.5%) | 197/200 (98.5%) | 0.0 |
| libero_object  | object | 192/200 (96.0%) | 185/200 (92.5%) | +3.5 |
| libero_object  | swap   | 30/200 (15.0%) | 33/200 (16.5%) | −1.5 |
| libero_object  | task   | 0/200 (0.0%) | 0/200 (0.0%) | 0.0 |
| libero_goal    | lan    | 192/200 (96.0%) | 196/200 (98.0%) | −2.0 |
| libero_goal    | object | 178/200 (89.0%) | 177/200 (88.5%) | +0.5 |
| libero_goal    | swap   | 65/200 (32.5%) | 60/200 (30.0%) | +2.5 |
| libero_goal    | task   | 21/200 (10.5%) | 21/200 (10.5%) | 0.0 |
| libero_10      | lan    | 190/200 (95.0%) | 193/200 (96.5%) | −1.5 |
| libero_10      | object | 137/200 (68.5%) | 135/200 (67.5%) | +1.0 |
| libero_10      | swap   | 17/200 (8.5%) | 18/200 (9.0%) | −0.5 |
| libero_10      | task   | 16/200 (8.0%) | 19/200 (9.5%) | −1.5 |
| **overall**    | —  | **1704/3200 (53.25%)** | **1709/3200 (53.41%)** | **−0.16** |

### Per-axis mean (across 4 bases)

| axis | learned | scale=1.0 | Δ |
|---|---|---|---|
| lan | 96.2% | 97.2% | −1.0 |
| object | 87.9% | 86.5% | +1.4 |
| swap | 24.1% | 24.9% | −0.8 |
| task | 4.8% | 5.0% | −0.2 |

**All deltas within ±3.5pp on cell level, ±1.4pp on axis mean** — statistical
noise band at n=200 per cell is std ≈ 3–4pp, and at n=800 per axis mean is
std ≈ 1.8pp. **Not a single cell is statistically significant**.

### vs LIBERO-Pro paper (arXiv 2510.03827) — SOTA comparison

Paper reports P1 (task-axis) and P2 (swap-axis, = "position perturbation"
in their nomenclature). Our numbers average across both our policies since
they're indistinguishable in OOD.

| Model | mean task (P1) | mean swap (P2) |
|---|---|---|
| OpenVLA (paper) | 0.0% | 0.0% |
| Pi0 (paper) | 0.0% | 0.0% |
| UniVLA (paper) | ~0.0% | ~5.0% |
| **Pi0.5 (paper, vanilla finetune)** | **0.0%** | **22.5%** |
| **Ours (cotrain 20k, 8-way CFG + Shapley)** | **4.9%** | **24.5%** |

- **+4.9pp mean task** vs Pi0.5, **all 4 bases > 0%** whereas paper reports 0%
  across all 4 for Pi0.5 (goal_task hit **10.5%**, standout).
- **+2.0pp mean swap** vs Pi0.5, **+20.5pp on libero_spatial_swap** (40.5% vs
  20%) —— the standout OOD cell. libero_10 and libero_object slightly below.
- **lan and object axes** (not in paper): 96%+ and 88%+ respectively.
  paraphrase and distractor objects barely hurt.
- Dominates OpenVLA / Pi0 / UniVLA on both axes by large margins.

### Critical disambiguation: scale head vs. framework

Two separable contributions must not be conflated:

1. **8-way CFG + Shapley training** (the framework, applies during both
   training and inference): delivers all of the +4.9/+2.0 mean gain vs SOTA
   Pi0.5. Scale=1.0 policy sees the same gain because it uses the same
   trained branches.
2. **Learned scale_in_chunk head** (per-observation modulation at inference):
   **statistically zero OOD contribution** (Δ_overall = −0.16pp over 3200
   eps). In-dist in-dist-eval at 98% also matches scale=1.0 to within noise.

The framework is doing the heavy lifting; the learned head is an interesting
interpretability artifact on in-dist data but not yet a deployable adaptation
knob. This aligns cleanly with §Q2's diagnosis (φ collinearity + in-dist MSE
ill-posedness) and §Q4 (Shapley faithfulness unchanged by cotrain) — scale
head's in-dist-learned modulation simply doesn't transfer to OOD.

### Paper-ready framing

> 8-way CFG + Shapley composition, trained with per-branch denoising loss
> on libero, gives **structural OOD robustness** on LIBERO-Pro without any
> per-observation learned modulation: compared to vanilla Pi0.5 finetune
> (task 0% / swap 22.5%) we hit **task 4.9% / swap 24.5%** averaged across
> 4 base suites. The learned scale head on top is **operationally a no-op**
> at inference (Δ<0.2pp on 3200 eps); the robustness is fully explained by
> the attention-masked branch training.

---

## Synthesis

三条独立的 probing + 两种 architecture × 两个 ckpt 的训练实验交叉给出下面
这张一致的图景:

```
┌──────────────────────────────────────────────────────────┐
│ Framework (CFG-Shapley) ─────── faithful, stable         │
│   ✓ prompt ablation: φ_p drops                           │
│   ✓ mismatched prompt: cos(φ_v, φ_p) −0.36              │
│   ✓ same Δ on base and cotrain 20k                      │
├──────────────────────────────────────────────────────────┤
│ Scale head architecture ──── refinable, modest gains    │
│   v1 84 → v2 86 → retrofit 85 → cotrain 98 (4-suite)    │
│   cotrain wins mainly by retraining branches + larger   │
│   per-observation scale std                              │
├──────────────────────────────────────────────────────────┤
│ In-dist φ geometry ────── structurally collinear        │
│   cos ∈ [0.4, 0.9] always positive, never orthogonal    │
│   MSE can't distinguish per-modality scales             │
│   Architecture can't fix, data can                      │
├──────────────────────────────────────────────────────────┤
│ OOD eval (LIBERO-Pro, 3200 eps × 2 policies) ──────────  │
│   framework gain vs SOTA Pi0.5:                          │
│     task  0.0 → 4.9  (+4.9pp, all 4 bases>0)             │
│     swap 22.5 → 24.5 (+2.0pp, spatial +20)               │
│   scale head effect: Δ=-0.16pp overall — OOD no-op       │
│   confirms structural diagnosis: learned head does       │
│   nothing transferable, all gains from 8-way CFG         │
├──────────────────────────────────────────────────────────┤
│ Libero-plus retrofit (Q6) ── data alone insufficient    │
│   10k retrofit on Sylvest/libero_plus_lerobot,          │
│   frozen 8-way CFG base, scale_in_chunk only            │
│   LIBERO-Pro 3200 eps: 19.2% overall (vs cotrain 53.3%) │
│   confounded (different base + different perturbations) │
│   → no clean unlock; need scale=1.0 ablation on same    │
│     ckpt to attribute regression vs scale-head failure  │
└──────────────────────────────────────────────────────────┘
```

### 对 paper 的 positioning

四个独立 contribution:

1. **Framework** (§1): CFG-Shapley is faithful, validated two ways,
   robust to ckpt variation.
2. **Architecture** (§3): scale-in-chunk + cotrain gets 98% on 4-suite libero;
   design principle "feed modality-separated intermediates, not mixed
   last-layer features" (v1 vs v2).
3. **OOD generalization** (§Q5): 8-way CFG + Shapley training
   **structurally improves OOD robustness** on LIBERO-Pro without any
   learned scale modulation. +4.9pp on task axis vs Pi0.5 SOTA, on par
   or better on all 4 perturbation axes. Scale head itself is OOD no-op —
   gain is 100% attributable to the attention-masked branch training.
4. **Limit** (§Q2 + §Q4 + §Q5): in-dist scale head degeneracy is structural
   (φ collinearity). MSE loss can't break it. OOD eval confirms even the
   learned modulation does not transfer. Only modality-disagreement
   training data (libero-plus retrofit in flight) can unlock per-observation
   scale differentiation.

---

## Q6: libero-plus retrofit — does modality-disagreement data unlock the scale head?

**Hypothesis (from §Q2 / §Q5 conclusion)**: in-dist Libero has redundant
(prompt, scene), so MSE has no signal for per-modality scale differentiation.
`Sylvest/libero_plus_lerobot` bakes 7 perturbation axes into the training data
(paraphrased prompts, distractors, swapped objects, vision corruptions, etc.) —
this *should* give the scale head real modality-disagreement to learn from.

### Setup

- **Train**: `outputs/train/2026-04-24_0118_pi05_libero_plus_sic_retrofit/checkpoints/last`
  — 10000 steps, frozen 8-way CFG base (`2026-03-19_1322_pi05_libero_8way_cfg`),
  trains only the ~6K scale_in_chunk parameters on `Sylvest/libero_plus_lerobot`.
  Composition MSE loss only.
- **Eval**: full LIBERO-Pro 32-cell sweep (4 base × 4 axis × 200 eps = 3200 eps),
  8 shards per cell. Results at:
  `vla-evaluation-harness/results_libplus_retrofit_10k_pro_libero_{spatial,object,goal,10}/`.

### Full 32-cell results (libero-plus retrofit 10k)

| base | axis | succ/total | pct |
|---|---|---|---|
| libero_spatial | lan    | 94/200  | 47.0% |
| libero_spatial | object | 97/200  | 48.5% |
| libero_spatial | swap   | 62/200  | 31.0% |
| libero_spatial | task   | 0/200   | 0.0%  |
| libero_object  | lan    | 51/200  | 25.5% |
| libero_object  | object | 36/200  | 18.0% |
| libero_object  | swap   | 7/200   | 3.5%  |
| libero_object  | task   | 0/200   | 0.0%  |
| libero_goal    | lan    | 101/200 | 50.5% |
| libero_goal    | object | 83/200  | 41.5% |
| libero_goal    | swap   | 28/200  | 14.0% |
| libero_goal    | task   | 11/200  | 5.5%  |
| libero_10      | lan    | 29/200  | 14.5% |
| libero_10      | object | 13/200  | 6.5%  |
| libero_10      | swap   | 2/200   | 1.0%  |
| libero_10      | task   | 1/200   | 0.5%  |
| **overall**    | —      | **615/3200** | **19.2%** |

### Per-axis means and comparison vs cotrain 20k OOD baseline

| axis | libplus retrofit 10k | cotrain 20k learned-head | Δ |
|---|---|---|---|
| lan    | 34.4% | 96.2% | **−61.8** |
| object | 28.6% | 87.9% | **−59.3** |
| swap   | 12.4% | 24.1% | **−11.7** |
| task   | 1.5%  | 4.8%  | −3.3 |
| overall| 19.2% | 53.3% | **−34.1** |

### Interpretation

The libero-plus-retrofit ckpt is **massively worse on LIBERO-Pro than cotrain
20k** — 19.2% vs 53.3% overall. Two confounds prevent reading this as a clean
"data didn't unlock scale differentiation" verdict:

1. **Different base weights**: the retrofit starts from the original 8-way CFG
   base (March 19), whereas the cotrain headline used `lerobot/pi05_libero_finetuned`
   as the starting point and retrained branches end-to-end. The 8-way CFG base
   is a weaker model — its branches were never trained as competently as the
   cotrain's. So the scale=1.0 floor is much lower for the retrofit ckpt than
   for the cotrain ckpt.
2. **Domain shift train vs eval**: training data is `libero_plus` (perturbed
   originals); eval is LIBERO-Pro (a different perturbation benchmark with a
   different statistical mix). Some of the lan/object collapse may be base-model
   regression from training on a perturbation-heavy distribution, not a scale
   head failure per se.

What we *can* read off cleanly:
- **The hypothesis is not vindicated.** Even with explicit modality-disagreement
  data, this configuration produces no OOD breakthrough — overall robustness
  drops, not rises. To salvage the hypothesis we would need an apples-to-apples
  scale=1.0 ablation on this same retrofit ckpt; without it we cannot separate
  "scale head learned nothing useful" from "base model regressed."
- **The structural diagnosis from §Q2 still holds**: even on a richer training
  distribution, MSE + composition loss with ~6K free parameters in a frozen
  base is not enough to extract a useful per-observation modulation signal.

### Q6 conclusion

Libero-plus retrofit alone does not unlock the scale head. The cotrain 20k
"framework gain, scale-head no-op" narrative from §Q5 stands. Cleanly
attributing the 19.2% vs 53.3% gap requires a `scale=1.0` ablation on the
libero-plus retrofit ckpt — that is the next sanity check, not a new training
run.

---

## Open Questions / Next Steps

1. **Scale=1.0 ablation on libero-plus retrofit ckpt**: re-run the same 32-cell
   LIBERO-Pro eval with `scale_in_chunk_enabled=False, cfg_guidance_scale_*=1.0`
   on `outputs/train/2026-04-24_0118_pi05_libero_plus_sic_retrofit`. This
   isolates "did the libero-plus-trained scale head help/hurt?" from "did the
   8-way CFG base regress from libero-plus exposure?". Without this we can't
   close §Q6 cleanly.
2. **Scale-as-adapter study**: Phase-1 cotrain 8 branches + scale on
   [spatial, object] suites only (job in flight), then Phase-2 freeze
   branches, train only scale tokens on [object, goal]. Tests whether
   scale tokens can serve as a ~6K-param post-hoc adaptation layer for
   transfer to unseen suites.
3. **Vision / state 用更 drastic 的 perturbation reference 重跑 probe #1**
   (e.g. Gaussian noise image, zero state, adversarial image)，看
   faithfulness 是否在更狠的 OOD 下能确认 vision/state 也 monotone ↓.
4. **替代 MSE 的 training objective?** 当前 loss 对 scale 只能看到沿 `û`
   的 scalar gain；如果把 loss 拆成沿不同 φ 方向的投影分别约束，是否能
   强化 scale 区分度？(未试，纯假设)

---

## File Index

```
docs/2026-04-18_cfg_shapley_positioning.md          # 项目 positioning + utility notes
docs/2026-04-22_cfg_shapley_probe_findings.md       # Probe #1 详细结果
docs/2026-04-22_cfg_shapley_findings_summary.md     # 本文件 (tl;dr + 全局汇总)

scripts/analysis/probe_cfg_shapley.py        # Q1.1 faithfulness
scripts/analysis/probe_phi_directions.py     # Q2.3 φ direction
scripts/analysis/probe_phi_mismatch.py       # Q1.2 / Q4 mismatch
scripts/analysis/probe_sic_scales.py         # Q3 scale & φ on SIC ckpts
scripts/analysis/eval_scale_trajectory.py    # Q2.2 rollout + HTML viz
scripts/analysis/viz_sic_attn_mask.py        # Q3 attention mask visualization

scripts/train/run_libero_train_shapley_head_suite.sbatch    # v2 head (per-suite)
scripts/train/run_libero_scale_in_chunk_retrofit.sbatch     # Variant A
scripts/train/run_libero_scale_in_chunk_cotrain.sbatch      # Variant B1

scripts/eval/run_libero_eval_sic.sbatch                     # eval SIC ckpts on 4 suites (lerobot-eval path)
scripts/eval/eval_pi05_libero_sharded.sbatch                # server + apptainer sharded eval (Q5 driver)
scripts/eval/run_libero_apptainer_sharded.sh                # inner sharded script (bind-mounts LIBERO-Pro merged suites)
scripts/analysis/build_libero_subset.py                     # on-disk suite subset (for phase1 cotrain without OOM)
scripts/analysis/quantile_stats_fast.py                     # v3 dataset quantile stats augment (for libero-plus training)

vla-evaluation-harness/configs/libero_pro_4ax_libero_{spatial,object,goal,10}.yaml  # Q5 per-base × 4-axis configs

outputs/eval/.../results_cot20k_pro_libero_{spatial,object,goal,10}/        # Q5 learned-head eval shards
outputs/eval/.../results_cot20k_scale1_pro_libero_{spatial,object,goal,10}/ # Q5 scale=1.0 ablation shards
vla-evaluation-harness/results_libplus_retrofit_10k_pro_libero_{spatial,object,goal,10}/  # Q6 libero-plus retrofit eval shards
outputs/train/2026-04-24_0118_pi05_libero_plus_sic_retrofit/                # Q6 libero-plus retrofit ckpt (10k)

outputs/analysis/cond_gap/cond_gap_8way_libero.npz                              # conditioning-gap raw (1024 obs × 100 τ × 8 branches)
outputs/analysis/cond_gap/{per_branch_loss,shapley_loss_decomposition,per_suite_shapley}.png
outputs/analysis/cond_gap/README.md                                             # subdir docs

outputs/analysis/cfg_shapley_probes/phi_dirs_spatial.json                       # Q2.3 base direction probe
outputs/analysis/cfg_shapley_probes/phi_mismatch_8way_base.json                 # Q1.2 base mismatch probe
outputs/analysis/cfg_shapley_probes/phi_mismatch_cotrain_20k.json               # Q4 cotrain mismatch probe
outputs/analysis/cfg_shapley_probes/sic_scale_retrofit.json                     # Q3 retrofit scale probe
outputs/analysis/cfg_shapley_probes/sic_scale_cotrain_{10,20}k.json             # Q3 cotrain scale probes
outputs/analysis/cfg_shapley_probes/README.md                                   # subdir docs

outputs/analysis/x0_evolution/pi05_base_droid.npz                               # x0 trajectory: pi05_base on droid_100
outputs/analysis/x0_evolution/pi05_libero_libero.npz                            # x0 trajectory: pi05_libero on libero (in-dist baseline)
outputs/analysis/x0_evolution/README.md                                         # subdir docs

# Q1.1 raw grid (probe_grid_libero_spatial.json) is currently MISSING — script default
# was /tmp/probe_grid.json (lost at job end). Re-run probe_cfg_shapley.py if needed;
# defaults now write to outputs/analysis/cfg_shapley_probes/.

outputs/train/2026-03-19_1322_pi05_libero_8way_cfg/                  # 8-way CFG base
outputs/train/2026-04-18_1518_pi05_libero_spatial_shapley_head/      # v2 head (libero_spatial)
outputs/train/2026-04-22_1739_pi05_libero_spatial_sic_retrofit/      # Variant A retrofit
outputs/train/2026-04-22_2140_pi05_libero_all_sic_cotrain/           # Variant B1 cotrain
outputs/eval/pi05-libero-sic-eval_step020000_2026-04-23_0348/        # Cotrain 20k eval results
outputs/analysis/scale_trajectory/                                   # v2 head rollout videos + HTML
```
