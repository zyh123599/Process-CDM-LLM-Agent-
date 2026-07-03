# 轨迹数据契约(Data Schema)v0.1

一次采集、全程复用(风险预案 R1):所有场景适配器统一产出本格式,下游(M4 建模、V1–V5 实验、M5 路由)只读本格式。机器可读定义:`process_cdm/schemas.py`。

## 文件布局

```
data/
  population/
    agents.jsonl          # AgentSpec,每行一个 agent 变体
    pilot_agents.jsonl    # 10-agent 试点子集
  trajectories/
    <scenario>/<run_id>.jsonl   # Trajectory,每行一条轨迹
```

## Trajectory(每行一个 JSON 对象)

| 字段 | 类型 | 说明 |
|---|---|---|
| `traj_id` | str | 全局唯一,约定 `{agent_id}__{task_id}` |
| `agent_id` | str | 关联 AgentSpec |
| `task_id` | str | 约定 `{task_type}#{序号}` |
| `task_type` | str | 任务类型(V3 按此切分) |
| `steps` | list[Step] | 见下 |
| `success` | bool | 端到端任务成败(阶段二 R1 用) |
| `terminated_early` | bool | 连续失败提前终止(级联证据,不可当普通截断) |
| `tokens_used` / `tool_calls_used` | int | 对照预算配额(R3 公平性审计) |
| `meta` | dict | 采集环境版本、codebook_version 等 |

## Step

| 字段 | 类型 | 说明 |
|---|---|---|
| `index` | int | 轨迹内 0 起位置 |
| `action_type` | str | `tool_call` / `file_edit` / `run_tests` / `plan` / `observe`(切分规则:一次工具调用/一次文件编辑/一次测试运行 = 一步) |
| `text` | str | 步骤文本(用于嵌入 → M4 题目层) |
| `q_skills` | list[str] | 技能键(taxonomy.py),1–3 个 |
| `y` | float | 验证结果,阶段一为 {0,1};分级得分留作 graded response |
| `signals` | dict[str,bool] | 原始可验证信号(见 `scenarios/base.py` 的 SIGNAL_CHECKS 清单);`y` 由信号推导,两者都存以便审计 |
| `judge_source` | str | `program` / `llm_judge`(后者单独报告 + 人工抽检) |
| `z` | dict[str,float] | 环境协变量:`context_len_frac`(上下文占用比)、`tool_flaky`(工具异常标志)等,可扩展 |
| `prev_failed` | bool | 上一步是否失败(级联协变量,M4 依赖层) |
| `tool_name` | str? | 工具调用步的工具名 |
| `embedding` | list[float]? | 步骤文本嵌入;采集时可空,建模前由嵌入管线补齐 |

## 不变式(建模前校验)

1. 每步 `q_skills` 非空且 ≤ 3;
2. 首步 `prev_failed == false`;`prev_failed[j] == (y[j-1] == 0)`;
3. `terminated_early == true` 时,最后一步之前必有连续失败段;
4. 同一 `traj_id` 不得跨文件重复;
5. `y` 与 `signals` 一致(`derive_step_outcome` 可复算)。

## 与 M4 数组的对应

`process_cdm/diagnosis/dataset.py::build_arrays` 把轨迹语料展平成:
`y (N,)`、`agent_idx (N,)`、`traj_idx (N,)`(testlet 分组)、`q/qn (N,K)`、
`emb (N,E)`、`z (N,D)`、`prev_fail (N,)`、`task_type_idx (N,)`(V3 切分),
以及 agent 组件特征矩阵 `agent_features (A,P)`(能力层先验协变量)。
