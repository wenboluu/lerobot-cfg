# CFG-Shapley 项目阶段性发现汇总

截至 2026-04-21。本文档汇总 `cfg-math-rl-shapley` 分支上所有分析实验的设计、
结果和 takeaway，方便后续工作 reference。

---

## TL;DR

1. **CFG-Shapley decomposition 在 PI0.5 上是 faithful 的**：prompt ablation
   test 通过（φ_prompt 单调下降），mismatched (prompt, scene) pair 使
   `cos(φ_v, φ_p)` 从 +0.55 掉到 +0.19 —— 三个 modality 的贡献方向在发生分歧时
   确实会分开。
2. **Modality 在 VLM 最后一层 feature 上 entangled，但在 branch velocity 上
   可以被 attention mask 干净地 separate**。用 velocity differences 作 scale
   head 输入，参数量减半 (985K→493K) 且 eval +2pp (84→86%)。
3. **In-distribution Libero 上 scale head 会 degenerate**：三个 output
   (s_state, s_vision, s_prompt) Pearson correlation `r(v,p) ≈ 0.98`，所有
   scale 同步涨落，退化成 shared confidence knob。
4. **Degeneracy 的根因是结构性的，不是 bug**：三个 φ 向量在 action space 里
   方向高度一致 (cos 0.5-0.9，全程正值)。MSE 只能看到沿 shared direction 的
   总 gain，gradient 无法区分 gain 来自哪个 modality。改 head 架构救不了。
5. **唯一的出路是 modality disagreement 的数据**：已验证只有 prompt 和
   scene 不匹配时 φ 才真正分开。Libero-plus 的 7 个 perturbation axes
   (camera/lighting/texture/noise/paraphrase/init-state/layout) 提供这种
   signal，dataset 转换中。
6. **Paper 结构可以走 "framework works + data is the bottleneck"**：三个
   独立 probe 互相印证，每一个都可以独立成一小节。

---

## 0. 项目背景

在 PI0.5 VLA 上实现了 **8-way CFG + Shapley composition**：8 个 branch 覆盖
{state, vision, prompt} 三个 modality 的所有组合，通过固定的 Shapley 权重得到
per-modality 贡献向量 φ_M。Inference 公式：

```
v = v_o + s_state · φ_state + s_vision · φ_vision + s_prompt · φ_prompt
```

再在上面训一个 **CFGScaleHead**，输入某种 observation-dependent feature +
timestep embedding，输出 `(s_state, s_vision, s_prompt)`，backbone 冻结只调
head。目标是实现 runtime modality attribution。

---

## 1. Probe #1 — Shapley 归因的 faithfulness 测试

**Script**: `scripts/analysis/probe_cfg_shapley.py`
**详细文档**: `docs/cfg_shapley_probe_findings.md`
**Data**: libero_spatial, 128 samples × 3 seeds × 7 α × 9 t
**Output**: `/scratch/wl2707/probe_grid_libero_spatial.json`

### 为什么

Shapley 归因的基本 sanity check：如果削弱 modality M 的信息，`φ_M` 应该随之
下降。不通过这个测试，说 "φ_M 代表 M 的贡献" 就站不住。

### 设计

对每个 modality，用 `α ∈ {0, 1/6, …, 1}` 在原始输入和 null reference 之间
插值：
- vision null: suite pixel-mean image
- state null: suite mean state vector
- prompt null: 随机 token dropout

然后测 `‖φ_M‖` 随 α 的 dose-response。

### 结果

**Baseline 下三个 modality 贡献量级极不均衡**：

| t | ‖φ_state‖ | ‖φ_vision‖ | ‖φ_prompt‖ |
|---|---|---|---|
| 0.3 | 0.32 | **1.68** | 0.34 |
| 0.5 | 0.30 | 1.15 | 0.31 |
| 0.9 | 0.24 | 0.33 | 0.25 |

Vision 在 early denoising 峰值是 state/prompt 的 5×。

**Faithfulness 测试通过率** (φ_own @ α=0 相对 baseline):

| modality | % of baseline | monotone ↓? |
|---|---|---|
| **prompt** | **49%** | ✅ |
| state | 95% | ❌ |
| vision | 104% | ❌ |

Vision 的 "pixel-mean" 不够 OOD；state 的 "mean-state" 和真实 state 太近。

### Takeaway

**Framework 在 prompt 上是 faithful 的，但 vision/state 需要更狠的
perturbation 才能被真正削弱**。In-distribution Libero 上 baseline `s=1` 已经
接近最优 —— scale head 在这种数据上没有 gradient signal 可学。

---

## 2. Scale head architecture v1 vs v2

**Model code**: `src/lerobot/policies/pi05/modeling_pi05.py::CFGScaleHead`

### 为什么

一开始 v1 用 **pooled VLM prefix embeddings + timestep embedding** 作 head
input。直觉是 "post-transformer hidden state 已经融合了 vision+language+state
cross-attention 的结果，应该是 rich observation encoding"。但这个设计忽略了
一个问题：

> **在 VLM 最后一层，三个 modality 在 feature space 已经 cross-attention
> 混合过了**。pooled embedding 是 mixed representation，不再保留 per-modality
> 信号。用它作 input，head 看不到 "vision 提供了什么 vs prompt 提供了什么"。

v2 换成 **branch velocity differences**：
```
d_state  = v_s  - v_o
d_vision = v_sv - v_s
d_prompt = v_svp - v_sv
```
这些 difference 通过 attention masking 显式隔离了每个 modality 的 causal
contribution，本身就是 per-modality disentangled signal。

### 结果

| | v1 (pooled embedding) | v2 (branch velocities) |
|---|---|---|
| params | 985K | **493K** |
| libero_spatial eval | 84% | **86%** |

v2 用一半参数 eval 高 2pp。同时 v2 的 inference 开销更小（不用多跑一个
pooling+projection）。

### Takeaway

**设计 head 的输入时要明确避开 "modality-mixed representations"。** 在
transformer 后期所有 feature 都是 entangled 的；想做 per-modality
attribution，input signal 必须来自 **显式做过 modality isolation 的中间
产物**（比如 CFG branch velocities 经 attention mask 隔离后的差值）。这是
一个值得写进 architecture section 的 design principle。

---

## 3. Scale head rollout 结果

**Scripts**: `scripts/analysis/eval_scale_trajectory.py`
**Training sbatch**: `scripts/train/run_libero_train_shapley_head_suite.sbatch`
**Output**: `outputs/analysis/scale_trajectory/{libero_spatial,libero_object}.json`

### 为什么

验证 v2 head 训出来后在 rollout 上能不能拿到合理 scale trajectory，同时把每个
env step 的 per-denoise-step scale 录下来做可视化。用 `n_action_steps=10`（每 10
个 env step 重新 plan 一次），保证足够密的 scale samples。

### 结果

- libero_spatial: 10/10 success, env_steps 75-128
- libero_object:  10/10 success, env_steps 115-150

但在 HTML 可视化里发现一个问题：**三个 scale 同步上升/下降，几乎不独立**。

Per-chunk mean Pearson correlation:

| pair | r (mean across tasks) |
|---|---|
| r(s_state, s_vision) | ~0.80 |
| r(s_state, s_prompt) | ~0.90 |
| **r(s_vision, s_prompt)** | **~0.98** |

Across-env-step variation: std ≈ 0.001-0.002（几乎 constant）
Within-env-step denoise-axis range: ≈ 0.10-0.13（每个 chunk 几乎一模一样）

Head 学到的主要是 **denoise-step schedule** + 一个小 per-observation offset，
三个 output 等价于 shared confidence knob + tiny noise。

### Takeaway

**Eval success 不代表 head 学到了 per-modality attribution**。Rollout 上 task
都成功了，但三个 output 高度 correlated —— 说明 scale 只是一个 global 的
"strength" 旋钮，没有真正按 modality 分工。需要诊断为什么。

---

## 4. Probe #2 — φ 向量方向分析

**Script**: `scripts/analysis/probe_phi_directions.py`
**Data**: libero_spatial, 16 samples, 5 timesteps
**Output**: `/scratch/wl2707/phi_dirs_spatial.json`

### 为什么

对 scale correlation 的一个结构性 hypothesis：如果 `φ_state, φ_vision,
φ_prompt` 在 action space 本身就 collinear，那任何 scale 线性组合都指向同一
方向，**MSE 从根本上无法通过 scale 区分三个 modality**。要验证这个
hypothesis 就直接量 cos similarity。

### 结果

| t | cos(φ_s, φ_v) | cos(φ_s, φ_p) | cos(φ_v, φ_p) |
|---|---|---|---|
| 0.1 | +0.70 | +0.78 | **+0.86** |
| 0.3 | +0.51 | +0.80 | +0.55 |
| 0.5 | +0.53 | +0.78 | +0.60 |
| 0.7 | +0.74 | **+0.90** | +0.74 |
| 0.9 | +0.77 | +0.87 | +0.72 |

- 三个 φ 全程 **正 cos，范围 +0.5 到 +0.9**
- `φ_state ≈ φ_prompt` 最紧密 (cos 0.78-0.90)
- Late t (0.9) 三者接近 collinear + magnitude 相近 → 近乎 degenerate
- Early t (0.3) 是 vision 最独立的 window (cos 0.51)

### 机理

由于 `φ_s ≈ α·φ_v ≈ β·φ_p`（方向上），有：

```
s_s·φ_s + s_v·φ_v + s_p·φ_p ≈ (c_s·s_s + c_v·s_v + c_p·s_p) · û + ε
```

MSE gradient 只能看到沿 shared direction `û` 的 scalar gain，**无法区分 gain
来自哪一个 scale**。所以 `(s_s, s_v, s_p)` 被允许任意 co-vary，training
自然 collapse 到 shared confidence knob。

### Takeaway

**Scale correlation 不是 architecture bug 是结构性约束**。改成 per-modality
independent heads、加 decorrelation loss 都救不了 —— 问题在 velocity space
本身 φ 向量就 aligned。想破这个局，必须让 φ 方向真正分开，这就需要
modality disagreement。

---

## 5. Probe #3 — Mismatched prompt 验证

**Script**: `scripts/analysis/probe_phi_mismatch.py`
**Data**: 16 samples from 16 different tasks across all 4 libero suites
**Output**: `/scratch/wl2707/phi_mismatch.json`

### 为什么

Probe #2 证明 "φ 在 in-dist 上 collinear"，但这可能只是 **task alignment
artifact**：Libero 里 prompt 和 scene 本来就是 redundant encoding（都指向
同一个目标），所以 φ_v 和 φ_p 指同方向很正常。如果强行让 prompt 和 scene
不匹配，φ 方向会不会分开？如果分开，framework 就是 faithful 的，collinearity
只是数据问题。

### 设计

- Condition A (matched): 每个 sample 原始 (scene, prompt) 配对
- Condition B (mismatched): scene 不变，prompt 换成另一个任务的（cyclic shift）
- Cross-suite 采样保证 prompt 多样性：scene 是 "black bowl on plate"，prompt
  可能被换成 "put both the alphabet soup and the tomato sauce in the basket"

### 结果

`cos(φ_vision, φ_prompt)` matched vs mismatched:

| t | matched | mismatched | **Δ** |
|---|---|---|---|
| 0.1 | +0.87 | +0.88 | +0.01 (noise) |
| 0.3 | +0.63 | +0.60 | −0.03 |
| 0.5 | +0.42 | +0.32 | **−0.11** |
| 0.7 | +0.56 | +0.30 | **−0.26** |
| 0.9 | +0.55 | +0.19 | **−0.36** |

- **Late denoising (t ≥ 0.5) 上 mismatch 彻底 break 了 φ_v 和 φ_p 的 alignment**
- `cos(φ_s, φ_v)` 掉更多 (−0.37)；`cos(φ_s, φ_p)` 掉最少 (−0.19) —— state 在
  frame 初始时刻和 prompt 无关，仍部分 aligned
- **‖φ_prompt‖ 几乎不变** —— 只有方向 rotate，magnitude 没被 shut off 或
  amplify

### Takeaway

**这是干净的 validation result**：Shapley decomposition 确实能区分 prompt
和 vision 各自的贡献方向 —— 在它们不同意时。In-distribution 上的
collinearity 纯粹是 **task alignment artifact**，framework 本身没问题。

---

## 6. 综合诊断

三条证据互相交叉印证 scale head 在 in-dist 上坍缩的根本原因：

| 证据来源 | 说明 |
|---|---|
| Probe #1 | Baseline `s=1` 下 `v_svp ≈ u_t`，MSE ≈ 0，gradient signal 接近零 |
| Probe #2 | Velocity space 里三个 φ 方向 collinear，loss 对 scale 的依赖退化为 1-D |
| Probe #3 | In-dist 的 collinearity 是 task alignment 引起的，非 framework 固有 |

**→ Scale head 不是 under-trained，不是 architecture 错了，是训练数据里没有
可学的 per-modality signal**。

### 下一步需要的数据

想让 head 学出有意义的 per-modality modulation，数据必须提供：

1. **Modality conflict** — prompt 和 scene 不匹配的场景（Probe #3 已证明此时
   φ 方向会分开）
2. **Modality degradation** — vision 模糊 / 噪声 / 遮挡
3. **Modality ambiguity** — prompt 含糊、state 不可靠

**`Sylvest/libero_plus_lerobot`** 正好提供这些条件：14,347 episodes × 40 tasks，
7 个 perturbation axes (camera viewpoints / lighting / textures / sensor noise /
LLM-paraphrased instructions / robot initial state / object layout)。

Dataset 是 v2.1 格式，需要先转到 v3.0。HF snapshot download 在 43k files 上
撞到 xet-token rate limit (1000 req / 5 min)，目前待用 `git lfs clone` 或手动
分批下载完成。Sbatch `scripts/train/run_libero_plus_shapley_head.sbatch` 已
准备好，等 dataset 就位就可以跑。

### 对 paper 的 positioning

三个独立 finding 可以组合成 "framework works + data is the bottleneck" 叙事：

1. **Framework validity** (Probe #1 + Probe #3)
   - Prompt ablation 单调下降 → Shapley 是 faithful 的
   - Mismatched prompt 使 `cos(φ_v, φ_p)` 下降 0.36 → 能区分 modality
2. **Scale head architecture lesson** (§2)
   - Modality 在 VLM 最后一层 feature 上 entangled，branch velocity
     differences 是更清洁的 per-modality signal
   - v2 同时减半 params 且 +2pp eval
3. **Why learnable scaling fails on in-dist** (Probe #2 + §3)
   - φ 向量共线 + task alignment → MSE 上是 ill-posed problem
   - Scale correlation 是 gradient 维度不足的 symptom，不是 head 的毛病

---

## 文件索引

```
docs/cfg_shapley_positioning.md       # 项目 positioning + utility discussion
docs/cfg_shapley_probe_findings.md    # Probe #1 详细结论
docs/cfg_shapley_findings_summary.md  # 本文件 (tl;dr + 全局汇总)

scripts/analysis/probe_cfg_shapley.py        # Probe #1 (faithfulness)
scripts/analysis/probe_phi_directions.py     # Probe #2 (direction)
scripts/analysis/probe_phi_mismatch.py       # Probe #3 (mismatch validation)
scripts/analysis/eval_scale_trajectory.py    # Rollout + HTML viz
scripts/analysis/libero_plus_episodes.py     # Per-task episode sampler
scripts/train/run_libero_plus_shapley_head.sbatch  # Pending (libero-plus)

/scratch/wl2707/probe_grid_libero_spatial.json   # Probe #1 raw grid
/scratch/wl2707/phi_dirs_spatial.json            # Probe #2 results
/scratch/wl2707/phi_mismatch.json                # Probe #3 results
outputs/analysis/scale_trajectory/               # Rollout videos + HTML
outputs/train/pi05_libero_8way_cfg_2026-03-19_1322/                # 8-way CFG base
outputs/train/pi05_libero_spatial_shapley_head_2026-04-18_1518/    # v2 head
outputs/train/pi05_libero_spatial_shapley_head_2026-04-18_0247/    # v1 head (reference)
```
