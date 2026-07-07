# τ-bench 步骤标签操作化定义（P1-2）

> 执行文档 v2 §P1-2：真实轨迹里"这一步算不算成功"必须操作化定义，写进代码与文档，并人工审计一个子集（§3 生死线 κ ≥ 0.6）。
> 代码实现：`process_cdm/scenarios/taubench.py`；审计抽样：`scripts/audit_taubench_labels.py`。

## 步骤切分

**一次 assistant tool call = 一步**（M2 粒度规则）。assistant 的自由文本回合不算步骤：其质量没有程序化检查手段，纳入会把观测层建在 judge 噪声上（那是 SWE-bench 的问题，P2 再处理）。

## 每步信号与 y 的定义

y = 该步适用信号的**合取**（`derive_step_outcome` 默认策略），全部程序可判：

| 信号 | 适用 | 判定 |
|---|---|---|
| `args_schema_valid` | 所有 tool call | 参数 JSON 可解析 ∧ 必填参数齐 ∧ 无未声明参数 ∧ JSON 原始类型与工具 schema 匹配（schema 离线取自 tau_bench 包） |
| `response_field_hit` | 除 `think` 外 | 工具返回不以 `"Error:"` 开头（τ-bench 所有工具对非法操作返回该前缀的错误串） |
| `args_semantics_correct` | 仅写操作 | (工具名, 归一化 kwargs) 精确匹配任务标注的 ground-truth 写操作之一。τ-bench 每个任务都标注了正确解法的全部写操作——这天然是写操作的步骤级 oracle |

写操作 = 名字前缀在 {cancel, modify, exchange, return, update, book, send, transfer}；读操作 = {get, find, list, search}；`think`→planning、`calculate` 单独归类。

## 技能映射（Q 矩阵）

- 所有 tool call：`tool_selection` + `param_construction`
- 读操作追加 `env_observation`；写操作追加 `state_tracking`
- `think` → `planning`；`calculate` → `param_construction`
- 紧接失败步且同名工具重调 → 追加 `error_recovery`（retry-with-fix 模式）

**已知可辨识性问题**：`tool_selection` 与 `param_construction` 在本场景每步共现（列相关 = 1），只有其和可辨识。P1-4 报告会标记；跨场景（SWE-bench 的 file_edit 步不含 tool_selection）后可分离。

## 已知盲区（审计重点）

1. **无用但成功的读操作**记 1：模型反复 get 同一订单不推进任务时标签偏乐观。审计时估计此类步占比。
2. **用户中途改主意**：GT 标注对应最终正确解法；被用户撤销的中间写操作会被记 0 ——标签偏悲观。τ-bench 标注本身按最终对话状态给出，此偏差与其任务奖励同源。
3. **写操作参数部分正确**记 0（精确匹配）：无部分分。观测层升级到 graded response 时再放宽。
4. `transfer_to_human_agents` 归为写操作，但 GT 中很少出现——该工具的"该转不该转"判断实际由 `args_semantics_correct` 承担。

## 人工审计协议（κ）

1. `python scripts/audit_taubench_labels.py --n 50 --seed 1` 生成分层抽样（按 y 值 × 读/写分层）的审计表 `results/taubench_audit_sample.md`，每行含轨迹上下文、该步调用、环境返回、程序标签。
2. 标注者独立填写"人工 y"列（不看程序标签列——表中该列默认折叠在末尾）。
3. `--score` 模式计算 Cohen's κ。目标：pilot 子集 κ ≥ 0.6（生死线），300 步双人校验 κ ≥ 0.7（P1-5 后续）。
