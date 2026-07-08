# Process-CDM

> ## ⚰️ 项目状态：已归档（2026-07-08，tag `v0.1-archive`）
>
> **裁决：DEAD-measurement**（限时死亡判定,见 [`results/death_certificate/death_certificate.md`](results/death_certificate/death_certificate.md)）。
>
> 核心结论:在真实 τ-bench 轨迹上,即便把步骤标签从饱和的"无 error"（正例率 0.962）换成信息更密、类别平衡的 oracle-推进标签 L1（正例率 0.441）,强序列基线 GRU 仍达 V1 AUC 0.9535——步骤成败由**浅层轨迹特征**（位置、工具类型、prev_fail）决定,不构成"需要潜在过程技能画像才能解释的结构性信号"（H1 前提证伪）。Process-CDM 在真实数据上**直接输给 GRU**（V1 gap −0.045,CI 全负;V3 −0.009,CI 跨 0）,合成上的"~5× 样本效率优势"在真实数据完全反转（CDM 满数据仍不及 GRU 10% 数据）。
>
> 预注册判定门 A/B/C **全部 FAIL**。合成数据（模型完全正确设定的理想上界）上 +0.077 的优势,纳入强神经基线后缩至 +0.0092,证明其本质是小样本正则化效应（`gap~−0.0125·log(n)`,外推 28k 步归零,见 [`results/death_certificate/attribution_101.md`](results/death_certificate/attribution_101.md)）而非结构建模的独立预测价值。
>
> 方法论教训:合成自证（在自己生成的数据上取胜）应视为近零证据;唯有真实数据 + 强神经基线 + 预注册判定门能证伪。下方原始设计文档保留作研究记录。

---

**面向 LLM Agent 的过程级认知诊断与画像驱动任务分配**
Process-CDM: Learning Composable Process-Skill Profiles of LLM Agents from Execution Trajectories for Profile-Driven Task Allocation

把 agent 当被试、轨迹步骤当题目、过程技能当知识点:用心理测量模型从执行轨迹中学习**可组合的技能掌握画像** θ ∈ R^K,实现成功率法与 contextual bandit 做不到的冷启动(V2)、组合迁移(V3)与画像驱动路由(阶段二)。完整研究设计见 **[docs/research_plan.md](docs/research_plan.md)**。

## 仓库结构(模块 ↔ 研究计划)

```
process_cdm/
  schemas.py          数据契约:AgentSpec / Step / Trajectory + JSONL IO(docs/data_schema.md)
  population/         M1 组合式种群构造:5 backbone × planner × reflection × toolset × memory
                      = 80 变体;组件特征向量(M4 先验协变量);10-agent 试点最大覆盖子集
  scenarios/          M2 场景接口 + 步骤切分契约 + 可验证信号注册表
                      (τ-bench / BFCL / SWE-bench Lite 适配器 = 阶段一接入点,尚未实现)
  skills/             M3 过程技能体系(K=10,docs/skill_codebook.md)+ Q 矩阵 + V5 扰动算子
  diagnosis/          M4 分层贝叶斯诊断模型(numpyro SVI)+ 基线族 + V1/V2/V3 实验管线
  routing/            M5 画像驱动路由骨架:E[P(成功|θ)]−μ·cost、反事实解释表、
                      Fisher 信息入职探针选择(阶段二)
  simulation/         合成生成世界(已知真值):级联、testlet、非静态难度、提前终止全开
scripts/
  build_population.py 生成种群清单(configs/population.yaml)
  run_pilot.py        端到端合成试点:生成→拟合→V1/V2/V3 对基线→θ恢复→报告
docs/                 research_plan.md / skill_codebook.md / data_schema.md
results/              已提交的试点报告(见下)
tests/                20 项测试(含标签翻转防回归)
```

## M4 模型一览

对轨迹 τ 中 agent a 的第 j 步(二值结果 y_j):

```
P(y_j=1) = guess + (1 − slip − guess) · σ(η_j)          观测层(slip/guess 硬约束 < 0.5,
η_j = q̃_j·θ_a − b_j + γ_τ − λ·prev_fail_j                消除标签翻转对称性)
b_j = b0 + w·emb_j + v·z_j                               题目层:难度被参数化,不逐题硬估
θ_a = μ + B·x_a + σ_θ ⊙ ε_a                              能力层:partial pooling + 组件协变量
γ_τ ~ N(0, σ_γ)                                          依赖层:testlet 随机效应 + 级联协变量
```

四个设计分别应对研究计划 §4 的四条挑战(被试少 / 局部独立性违背 / 题目非静态 / 标签成本)。每层带消融开关(V5)。推断:SVI + AutoNormal(非中心化参数化),输出 θ 后验均值与区间。

## 快速开始

```bash
pip install -e ".[dev]"        # numpy/scipy/sklearn/pandas/yaml/numpyro
pytest                          # 20 tests
python scripts/build_population.py            # 种群清单 → data/population/
python scripts/run_pilot.py --preset pilot    # 10 agents,~1 分钟(CPU)
python scripts/run_pilot.py --preset full     # 80 agents 全网格
python scripts/run_pilot.py --preset pilot --ablation no_testlet   # V5 消融
```

## 合成试点结果(月 1 工程闸门,已通过)

在**已知真值**的合成世界上验证推断机器与实验管线(非真实 agent 证据;级联/testlet/非静态难度/提前终止全开)。两档规模:

**full 档:80 agents × 5120 轨迹 × 29050 步,CPU 98 秒**([results/synthetic_full/report.md](results/synthetic_full/report.md)):

| 实验 | process_cdm AUC | 最强基线 AUC | 差距 |
|---|---|---|---|
| V1 留出步骤 | 0.762 | 0.651(contextual logistic) | +0.111 |
| V2 冷启动 n=0 | 0.755 | 0.711(embedding match) | +0.044 |
| V2 冷启动 n=5 | 0.755 | 0.597 | **+0.157** |
| V2 冷启动 n=10 | 0.754 | 0.609 | **+0.145** |
| V2 冷启动 n=20 | 0.755 | 0.624 | +0.131 |
| V3 未见任务类型 | 0.758 | 0.655 | +0.103 |

**pilot 档:10 agents × 640 轨迹 × 4023 步,~50 秒**([results/synthetic_pilot/report.md](results/synthetic_pilot/report.md)):V1 +0.049 → V2 n=10 +0.100 → V3 +0.059,同一形态。

- 差距在 V2/V3 上**扩大**——正是预注册成功标准要求的结构化泛化形态(bandit 式扁平记忆在冷启动/未见类型上结构性失效);
- 画像恢复(full 档):θ 后验均值与真值逐技能 Pearson r 均值 **0.699**(最弱技能 0.568);新 agent **0 条轨迹**(纯组件协变量先验)r=0.626,20 条轨迹升至 0.705——入职诊断包(M5)的可行性信号;
- 已修复并加防回归测试的推断陷阱:slip/guess 观测层存在 (slip,guess,η)→(1−guess,1−slip,−η) 的**标签翻转对称性**,SVI 会收敛到"预测无损、画像全反号"的镜像模式——将 slip/guess 硬约束于 [0,0.5) 消除(`tests/test_diagnosis_smoke.py::test_theta_recovery_not_mirrored`)。这正是"只看预测指标验证不了画像"的实证注脚:θ 恢复检查必须常驻管线。

## 路线图与阶段闸门

| 阶段 | 内容 | 闸门 |
|---|---|---|
| ✅ 月 1(本次) | 骨架、数据契约、M1 种群、M3 体系+手册 v0.1、M4 模型+基线+V1–V3 管线、合成参数恢复 | 合成世界上 V1–V3 形态正确 + θ 可恢复 |
| ⬜ 月 1–2.5 | τ-bench/BFCL 适配器 → SWE-bench Lite;嵌入管线;LLM 初标 + 300 步双人校验(κ≥0.7);10-agent 真实试点估算单位成本 | κ ≥ 0.7;单位成本可承受 |
| ⬜ 月 3–4 | 全量轨迹采集(60–100 agents × 200–400 任务);真实数据 V1–V5 | **V1–V3 通过才立项阶段二**(预注册标准) |
| ⬜ 月 5–6 | M5 路由 + 在线更新 + R1–R4 | 等成本成功率显著更优,或等成功率成本降 ≥20% |
| ⬜ 月 6.5–7 | 写作(目标 NeurIPS 2027;红线清单见研究计划 §7) | — |

## 写作红线(始终生效)

不 claim"首个技能化编排 / 首个失败归因";不以 in-distribution 路由准确率声称胜过 bandit(V2/V3 是唯一合法证据);范围收窄在"诊断 + 分配"。
