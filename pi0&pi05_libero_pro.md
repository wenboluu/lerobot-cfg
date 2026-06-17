## 2. Results — pi0 family

Both pi0 continue-FT variants are functionally **dead** on LIBERO-Pro.

| sub-bench      | pi0 **with-state** (50 ep) | pi0 **no-state** (50 ep) |
| -------------- | -------------------------: | -----------------------: |
| goal_lan       |                  0.0% 0/50 |                2.0% 1/50 |
| goal_object    |                  0.0% 0/50 |                4.0% 2/50 |
| goal_swap      |                  0.0% 0/50 |                0.0% 0/50 |
| goal_task      |                 10.0% 5/50 |                2.0% 1/50 |
| l10_lan        |                  0.0% 0/50 |                0.0% 0/50 |
| l10_object     |                  0.0% 0/50 |                0.0% 0/50 |
| l10_swap       |                  0.0% 0/50 |                0.0% 0/50 |
| l10_task       |                  0.0% 0/50 |                0.0% 0/50 |
| object_lan     |                  0.0% 0/50 |                0.0% 0/50 |
| object_object  |                  0.0% 0/50 |                0.0% 0/50 |
| object_swap    |                  0.0% 0/50 |                0.0% 0/50 |
| object_task    |                  0.0% 0/50 |                0.0% 0/50 |
| spatial_lan    |                  0.0% 0/50 |                0.0% 0/50 |
| spatial_object |                  0.0% 0/50 |                0.0% 0/50 |
| spatial_swap   |                  0.0% 0/50 |                0.0% 0/50 |
| spatial_task   |                  0.0% 0/50 |                0.0% 0/50 |
| **OVERALL**    |         **0.6%** **5/800** |       **0.5%** **4/800** |

---

## 3. Results — pi05 family

Both pi05 variants retain approximately 53–54% overall. The ablation is essentially a no-op.

| sub-bench      | pi05 **with-state** (50 ep) | pi05 **no-state** (50 ep) | Δ no − with |
| -------------- | --------------------------: | ------------------------: | ----------: |
| spatial_lan    |                       96.0% |                     98.0% |        +2.0 |
| spatial_object |                      100.0% |                     96.0% |        −4.0 |
| spatial_swap   |                       38.0% |                     46.0% |    **+8.0** |
| spatial_task   |                        0.0% |                      0.0% |           0 |
| object_lan     |                      100.0% |                     98.0% |        −2.0 |
| object_object  |                       94.0% |                     96.0% |        +2.0 |
| object_swap    |                       18.0% |                     16.0% |        −2.0 |
| object_task    |                        0.0% |                      0.0% |           0 |
| goal_lan       |                       98.0% |                     98.0% |           0 |
| goal_object    |                       92.0% |                     92.0% |           0 |
| goal_swap      |                       28.0% |                     32.0% |        +4.0 |
| goal_task      |                       10.0% |                     10.0% |           0 |
| l10_lan        |                       94.0% |                     98.0% |        +4.0 |
| l10_object     |                       66.0% |                     68.0% |        +2.0 |
| l10_swap       |                        6.0% |                     12.0% |    **+6.0** |
| l10_task       |                       10.0% |                      8.0% |        −2.0 |
| **OVERALL**    |           **53.1%** 425/800 |         **54.2%** 434/800 |    **+1.1** |

### 3.1 Per-axis aggregate

Collapsing across the four suites:

| axis     | with-state | no-state |    Δ |
| -------- | ---------: | -------: | ---: |
| `lan`    |      97.0% |    98.0% | +1.0 |
| `object` |      88.0% |    88.0% |    0 |
| `swap`   |      22.5% |    26.5% | +4.0 |
| `task`   |       5.0% |     4.5% | −0.5 |

A weak but consistent pattern appears: **the `swap` axis is the only place where no-state nudges ahead in 3 of 4 suites**: spatial +8, l10 +6, and goal +4.

One plausible explanation is that under spatial swaps, the state vector still reports the robot’s current pose relative to the original pre-swap scene layout, while the prompt and visual input describe the swapped layout. Removing state may eliminate this conditioning mismatch and reduce bias toward the wrong target location. This should be treated as a hypothesis only, because 50 ep per cell still leaves roughly ±7 pp noise.

### 3.2 Where pi05 fails uniformly

Both variants flatline on **`*_task`** at 0–10%. These perturbations rewrite the task description into a different goal. The model’s LIBERO-finetune appears to have made it largely ignore prompt content beyond identifying the suite-typical task. This is a known LIBERO-finetune failure mode and appears independent of state.
