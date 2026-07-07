# P0-2：V2 冷启动两处异常的排查结论

执行文档 v2 §P0-2 要求在真实数据之前查清合成 V2 实验的两个反常。结论：**异常 A 是合成世界方差结构的算术结果（非 bug）；异常 B 是 EmbeddingMatch 基线的无池化缺陷（已修复）**。两者均有回归测试（`tests/test_v2_anomalies.py`）。

## 异常 A：CDM 的 AUC 从 n=0 到 n=20 几乎不变，但 θ 恢复 r 从 0.626 升到 0.705

**怀疑**：后验更新未真正影响 likelihood，或新轨迹未进入推断。

**排查**：`run_v2` 对每个 n_keep 从头重拟合，新 agent 的前 n 条轨迹确实在 `train_idx` 里进入 SVI。直接实验（8 agents、~2000 步，n_keep 0 vs 10，同一批公共留出行）：

- 预测分布**确实变化**：mean |Δp| = 0.021，max |Δp| = 0.066；
- 新 agent 的逐 agent 校准偏差下降（0.047 → 0.046）；
- 但公共行 AUC 只动 +0.003。

→ "死路径" 假设被否定。回归测试：`test_posterior_update_changes_prediction`。

**为什么 AUC 平而 θr 升——方差分解**（`WorldConfig` 真值）：

| eta 的成分 | 量级（sd） |
|---|---|
| 题目侧：嵌入难度 w·emb（含 emb_noise） | ≈ 0.94 |
| 题目侧：环境协变量（context 0.9、flaky 1.4） | ≈ 0.3–0.5 |
| testlet γ | 0.50 |
| 级联 λ·prev_fail | 0.90（条件性） |
| **θ 的协变量部分**（backbone tier + 组件效应） | 跨 agent 主要来源，**n=0 时已知** |
| **θ 的个体偏差**（`theta_indiv_sd`） | **0.30** |

n=0→20 唯一能学的是个体偏差（sd 0.30，qn 归一后对 eta 贡献 sd≈0.30），占 eta 总方差 ~5%。即使学到完美，混合步骤级 AUC 的提升上限 <0.01。独立佐证：`no_covariates` 消融在 V2_n0 只掉 **-0.006 AUC** 却掉 **-0.104 θr** ——跨 agent 区分本来就只值 ~0.006 AUC。θr 是相关系数，对贡献幅度不敏感，所以它在涨而 AUC 不动。

**含义（重要，进论文措辞）**：
1. 这不是模型缺陷，而是"步骤级成败的混合 AUC 对 agent 画像不敏感"的度量选择问题。V2 的成功判据应同时看**逐 agent 校准**与**θ 外部效度**，不能只看混合 AUC。
2. 对真实数据的警示：若真实轨迹中 agent 个体差异同样只占小方差份额，§3 生死线的 V2 判据（n=20 AUC 提升显著 >0）可能天然难以达标——届时应引用本分析改用逐 agent 指标，而不是误判为后验更新失效。
3. 合成世界若要让 V2 更有区分度，应调大 `theta_indiv_sd`（但合成部分已冻结，仅在 P1-1 misspecification 变体中顺带考虑）。

## 异常 B：最强基线 AUC 从 n=0 的 0.711 掉到 n=5 的 0.597

**定位**（full 档逐基线数据，`results/synthetic_full/metrics.json`）：

| baseline | n=0 | n=5 | n=10 | n=20 |
|---|---|---|---|---|
| embedding_match | **0.711** | 0.546 | 0.594 | 0.601 |
| contextual_logistic | 0.648 | **0.597** | 0.609 | 0.624 |
| linucb_ridge | 0.648 | 0.575 | 0.590 | 0.613 |
| process_cdm | 0.755 | 0.755 | 0.754 | 0.755 |

不是 train/test 泄漏或装配错误（所有方法共享同一 `train_idx`/`test_idx`，split 语义复核无误）。是**无池化基线的经典退化**：

- `embedding_match`：n=0 时新 agent 回退到**种群级** success−failure 嵌入方向（估计充分，纯题目侧信号 → 0.711）；n=5 时被替换为**每 agent 仅 ~30 步在 16 维空间估的方向**，噪声淹没信号 → 崩到 0.546。**已修复**：按样本量向种群方向收缩（w = m/(m+200)）。验证：m0→∞ 时曲线完全平（残余凹陷全部来自个体方向噪声）；m0=200 时 V2 凹陷从 -0.17 缩到 ~-0.02，且 **V1 AUC 也从 0.666 升到 0.688**——收缩严格增强了基线，不构成"削弱对手"的质疑点。
- `contextual_logistic` / `linucb_ridge`：同机制（新 agent 的 one-hot 及交互系数从 0 变为小样本噪声拟合）。**不修**：这正是这两个基线存在的意义——展示 flat memory 参数化在少样本下的退化，与 CDM 的分层池化形成对照。论文中作为"结构性优势"的证据呈现。

回归测试：`test_v2_baseline_monotonic_or_documented`（收缩后 n>0 的 AUC 不得比 n=0 低超过 0.05）、`test_embedding_match_shrinkage_mechanics`（零数据 agent 精确等于种群方向；少样本 agent 与种群方向余弦 >0.5）。

**注意**：基线修复后，已提交的 results/ 表格中 embedding_match 的数字已过时；将在 P0-3 新基线并入后统一重跑覆盖。
