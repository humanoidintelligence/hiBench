# reach

[English](./reach.md) | 简体中文

基准：`reach`。一个无依赖的玩具套件，用来检查接口约定、runner 和 policy。它上面的分数没有意义。

| | |
|---|---|
| Embodiment | 3 关节机械臂（`reach-arm`），10 Hz，`POSITION` 目标；每一步每个关节朝目标最多移动 0.2 rad |
| 任务 | `reach_zero`、`reach_up`、`reach_left`：把关节移到一个固定的目标向量，目标在 `Observation.extra["goal"]` 和指令中给出 |
| 协议 | 每个任务 5 次试验，30 步；种子是试验序号，用来抽取起始姿态；所有关节都在目标的 0.05 rad 以内即为成功，此时 episode 结束 |
| 选项 | `trials`（5）、`max_steps`（30）、`tolerance`（0.05） |
| 环境 | 核心之外无需任何依赖 |

```bash
hibench run reach --policy idle            # 0%: idle holds the start pose
```

API 参考中的[快速示例](../api.zh-CN.md#快速示例)能解出所有任务。
