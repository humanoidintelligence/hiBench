# VLN-CE

[English](./vln_ce.md) | 简体中文

基准：`vln_ce`。连续环境中的视觉语言导航（R2R-CE、RxR-CE）。智能体根据自然语言路线指令，凭第一人称 RGB-D
穿过一栋 Matterport3D 房屋，并在它认为路线结束的地方调用 STOP。

它评的是位于人形机器人行走控制器之上的导航决策，不评运动能力：智能体是 habitat 的圆柱体，移动是瞬时完成的。

## 协议

评测协议沿用官方 VLN-CE 代码（[jacobkrantz/VLN-CE](https://github.com/jacobkrantz/VLN-CE) 的 `729d141`，
habitat-sim / habitat-lab 0.1.7），已发表的 R2R-CE / RxR-CE 数值即来自它。它只依赖 habitat-sim 运行，不导入
habitat-lab。

- **任务：** 划分中的每个 episode 一个任务（默认 `val_unseen`，即论文的主表），按 `(scene_id, episode_id)`
  排序，使同一场景的 episode 连在一起运行。每个任务一个 episode 时，hiBench 的微平均就是 VLN-CE 按 episode
  的均值。
- **试验：** 1 次。episode 是固定的，仿真器是确定性的，所以 episode 种子（始终为 0）不改变任何东西。
- **预算：** 500 个仿真器步，包括 STOP（`MAX_EPISODE_STEPS`）。由驱动强制执行，因为一次技能调用可能占用多步。
- **成功：** 在距目标测地距离 3 m 以内 STOP，只在 STOP 时判定一次。在预算处被截断的 episode 没有停止，判为失败。
- **指标：** `spl`、`ne`、`osr`、`tl`、`ndtw`、`sdtw` 和 `steps_taken`，移植自 habitat-lab 和 VLN-CE。
- **RxR：** guide 标注，语言 `en-US` 和 `en-IN`，以及 RxR 任务配置（640x480，30 度转向和俯仰，更小的智能体）。
  测试划分为 `test_challenge`。

## 接口

| | |
|---|---|
| 技能 | `run_robot_skill`：`move_forward`（0.25 m）/ `turn_left` / `turn_right`（R2R 中 15 度，RxR 中 30 度），带 `steps`，每次一个仿真器步；`look_up` / `look_down`（仅 RxR 的官方配置）；`stop` |
| 动作 | `BASE_VELOCITY`，每个动作一个仿真器步：`base_velocity` 必须恰好是 `[0.25, 0, 0]`（前进）、`[0, 0, +turn]`（左转）、`[0, 0, -turn]`（右转），`turn` 以弧度计，或 `[0, 0, 0]`，即 **STOP**（VLN-CE 没有等待动作）。其他值抛出 `ValueError`；把连续命令量化是模型的事。其他模式的动作不起作用 |
| `hold()` / `idle_step()` | 什么也不做：hold 不能变成 STOP，而且在离散世界中时间不会自己流逝 |
| 图像 | `images["rgb"]`（uint8）和 `depth["rgb"]`（float32，单位米，裁剪到传感器量程）。R2R 中深度为 256x256、RGB 为 224x224，来自同一视点 |
| 状态 | 无：没有 GPS、指南针或位姿，与官方任务一致。`pose_obs` 会加上 `base_position` 和 `base_orientation`，这会使结果无法与排行榜比较 |
| Embodiment | 没有关节，浮动基座：hiRobot 没有移动底盘类的 embodiment 类别 |

## 选项

`hibench run vln_ce -o key=value`：

| 选项 | 默认值 | 含义 |
|---|---|---|
| `dataset` | `r2r` | `r2r` 或 `rxr` |
| `split` | `val_unseen` | `val_unseen`、`val_seen`、`train` 或 `test`。`test` 没有目标：成功始终为 false，也不报告指标；设置 `predictions` 并把文件提交到排行榜 |
| `profile` | `official` | `official`，或 `navila`：NaVILA 和 StarVLA 的评测配置（RGB 512x512，15 度转向，无俯仰，两个数据集） |
| `languages` | `en-US,en-IN` | RxR 语言，列表或逗号分隔 |
| `data_dir` | `data` | VLN-CE 的 `data/` 目录，包含 `datasets/R2R_VLNCE_v1-3_preprocessed`、`datasets/RxR_VLNCE_v0` 和 `scene_datasets/mp3d` |
| `predictions` | 无 | 追加写入每个 episode 轨迹的 JSONL 文件，采用官方推理格式 |
| `resolution` | 该配置的值 | RGB 尺寸，`N` 或 `[W, H]` |
| `pose_obs` | false | 同时提供智能体的位姿（不是官方任务） |
| `max_steps` | 500 | 每个 episode 的仿真器步数 |
| `gpu` | 0 | 用于渲染的 GPU 设备 id |

## 环境

`hibench setup` 不会建这个环境。按下面的步骤手动搭建，之后
`hibench setup vln_ce --check --name <env>` 会报告缺什么（见[安装套件](README.zh-CN.md#安装套件)）。

habitat-sim 0.1.7 不在 PyPI 上，也没有 Python 3.9 及以上的 conda 构建。在单独的环境中（用 Python 3.10 测试过）：

1. 从源码构建 `v0.1.7` 的 habitat-sim（`python setup.py install --headless`），numpy 低于 2。
2. 安装 hiRobot，然后 `pip install -e '.[vln_ce]'`（fastdtw 0.3.4）。
3. 把数据下载到 `data_dir`：VLN-CE README 中链接的 R2R（`R2R_VLNCE_v1-3_preprocessed.zip`）和 RxR
   （`RxR_VLNCE_v0.zip`）episode 放到 `datasets/`，Matterport3D 场景（需要签署 MP3D 许可协议）放到
   `scene_datasets/mp3d/`。`tasks()` 会指出缺少什么。

## 冒烟测试

```bash
hibench run vln_ce --policy idle -o data_dir=/path/to/VLN-CE/data -o max_steps=20 --tasks 0-5
```

`idle` policy 从不调用 STOP，所以每个 episode 都会跑满预算。

## 状态

- 针对假世界的测试（`tests/test_vln_ce.py`）；缺少测试场景时，一个 habitat-sim 冒烟测试会跳过。
- 真实仿真的冒烟测试已在 habitat 免费的测试场景上用 6 个合成 episode 通过：`idle` 让每个 episode 都跑满预算，
  一个沿真值路径作弊的 oracle 得分 SR 1.0、SPL 1.0、nDTW 0.98。尚未在真实的 R2R / RxR 数据上运行（MP3D
  场景没有下载）。
- 尚无模型基线。
