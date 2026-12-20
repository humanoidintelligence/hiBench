# LIBERO

[English](./libero.md) | 简体中文

基准：`libero`。五个 [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) 操作套件：robosuite 1.4
中的 Franka Panda，使用 OSC_POSE 控制器，20 Hz。

## LIBERO 系列

README 照片墙用一张图代表基于 LIBERO 场景和任务的这些套件：

| 套件 | 基准 | 指南 |
|---|---|---|
| LIBERO | `libero`（原生），或 `vla_eval -o suite=libero` | 本页，[vla_eval.zh-CN.md](vla_eval.zh-CN.md) |
| LIBERO-Plus | `libero_plus`（原生），或 `vla_eval -o suite=libero_plus` | [libero_plus.zh-CN.md](libero_plus.zh-CN.md)，[vla_eval.zh-CN.md](vla_eval.zh-CN.md) |
| LIBERO-PRO | `libero_pro`（原生），或 `vla_eval -o suite=libero_pro` | [libero_pro.zh-CN.md](libero_pro.zh-CN.md)，[vla_eval.zh-CN.md](vla_eval.zh-CN.md) |
| LIBERO-Mem | `libero_mem`（原生），或 `vla_eval -o suite=libero_mem` | [libero_mem.zh-CN.md](libero_mem.zh-CN.md)，[vla_eval.zh-CN.md](vla_eval.zh-CN.md) |
| VLA-Arena | `vla_arena`（原生） | [vla_arena.zh-CN.md](vla_arena.zh-CN.md) |

## 协议

评测协议遵循 openpi 的 LIBERO 评测客户端（`examples/libero/main.py`），已发表的 pi0 / pi0.5 LIBERO
数值就出自它。

- **任务：** 套件的任务按 LIBERO 的顺序排列（task order 0）：每个套件 10 个，`libero_90` 有 90 个。
- **试验：** 每个任务 50 次。试验 `k` 从 `init_states[k % 50]` 开始，episode 种子是试验序号。
- **重置：** 每次重置都用种子 7 重新播种环境（即使初始状态固定，它也会移动物体），恢复初始状态，然后运行
  10 个空操作 tick（`[0]*6 + [-1]`，夹爪张开）让物体稳定下来。这些 tick 不算 episode 步数。
- **步数预算：** 按套件设定：spatial 220，object 280，goal 300，10 520，90 400。稳定用的 tick 不计入。
- **结束：** LIBERO 一报告成功（BDDL 目标成立），episode 就结束。

## 接口

| | |
|---|---|
| 动作 | `CARTESIAN_DELTA`：`ee_targets["eef"]` = `[dx, dy, dz, dax, day, daz]` 和 `gripper["eef"]`，拼接成 LIBERO 的 7 维 OSC_POSE 动作 |
| 动作单位 | 这 6 个增量是控制器的归一化输入，不是米或弧度。每个值都会被裁剪到 `[-1, 1]`，所以 `dz=5` 和 `dz=1` 走得一样远。在 `libero_spatial` 任务 0 上实测，1.0 在运动稳定后每 tick（每秒 20 tick）让夹爪移动约 0.0126 m，前 2-3 个 tick 稍少；旋转每 tick 约 0.06 rad。坐标轴是机器人 base：+z 朝上；在 `agentview` 图像里，+x 朝向相机，+y 朝左。每个动作都必须带 `gripper["eef"]`，不带的动作会被驱动拒绝。驱动把这些都写进 embodiment 的 `action_mode_info`，hiRobot 的 `describe_robot` 会把它展示给 agent |
| 夹爪 | `openness`（默认）：hiRobot 的开度，取值 `[0, 1]`（0 闭合，1 张开），以 `1 - 2g` 发给 LIBERO。`raw`：LIBERO 自己的 `[-1, 1]`（-1 张开，+1 闭合），原样透传，在 LIBERO 数据上训练的 policy 输出的就是它 |
| `joint_pos` | 模型状态，而非机械臂关节：`eef_pos (3) \| eef axis-angle (3) \| gripper qpos (2)`（8 维），在 world 坐标系里，和 LIBERO 的示范数据一致。7 个机械臂关节在 `extra["arm_joint_pos"]` 中 |
| 其他状态 | `ee_poses["eef"]`，格式为 `[x, y, z, qx, qy, qz, qw]`，在机器人基座坐标系里（`robot0_base` 这个 body），和 hiRobot 的约定一致；`gripper["eef"]` 为手指开度。基座固定、没有旋转，但在 world 里的位置随场景不同：桌面场景是 `(-0.66, 0, 0.912)`，`libero_object` 是 `(-0.6, 0, 0)`，`libero_90` 的部分场景是 `(-0.51, 0, 0.42)` 或 `(-0.75, 0, 0.912)`。所以 `ee_poses` 和 `joint_pos[:3]` 差这个偏移 |
| 图像 | `agentview` 和 `wrist`，256x256，旋转 180 度（`[::-1, ::-1]`），与 openpi 训练时一致 |
| `hold()` / `idle_step()` | `hold()` 不发送任何东西（控制器只接受增量）。`idle_step()` 以零增量和上一次的夹爪指令推进一个 tick |
| `now()` | 自上次重置以来的仿真时间 |
| 实时 monitor | 用 `hibench run --monitor` 时，整个场景（MJCF，约 100 KB，`libero_spatial` 任务 0 的 `nq` 是 48）和它的 `qpos` 以 `scene` / `scene_state` 事件发给查看器。policy 读不到；见[实时 monitor](../api.zh-CN.md#实时-monitor) |

## 选项

`hibench run libero -o key=value`：

| 选项 | 默认值 | 含义 |
|---|---|---|
| `suite` | `libero_spatial` | `libero_spatial`、`libero_object`、`libero_goal`、`libero_10` 或 `libero_90` |
| `trials` | 50 | 每个任务的 episode 数 |
| `max_steps` | 套件自己的值 | 步数预算 |
| `gripper` | `openness` | `openness` 或 `raw`，见上文。openpi 的 LIBERO 模型（pi0、pi0.5）输出的就是 LIBERO 自己的夹爪值，要用 `raw` |

## 环境

LIBERO 需要 robosuite 1.4，它与其他套件冲突，所以 LIBERO 使用单独的环境。用 Python 3.11 加上 `libero`
extra 中锁定的版本，可以复现参考的 Python 3.8 环境下的观测和动作。

`hibench install libero` 会完成下面所有步骤（见[安装套件](README.zh-CN.md#安装套件)）：把 LIBERO 克隆到
`$HIBENCH_HOME/src/LIBERO`，把配置写到 `$HIBENCH_HOME/config/libero/config.yaml`。环境里的 `LIBERO_CONFIG_PATH`
指向这个配置。这个变量没设时，driver 也会用这个配置，所以只有在没有装好的配置时才会用 `~/.libero`。

手动安装：

1. 创建一个 Python 3.11 环境并安装 hiRobot。
2. 安装 CPU 版 torch：`pip install torch==2.1.0 --index-url https://download.pytorch.org/whl/cpu`。
3. 在 hiBench 检出目录中执行 `pip install -e '.[libero]'`。
4. LIBERO 不在 PyPI 上，它的 `setup.py` 也不打包任何东西。克隆
   [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) 的 commit
   `8f1084e3132a39270c3a13ebe37270a43ece2a01`，用
   `pip install --no-deps --config-settings editable_mode=compat -e <checkout>` 安装。
5. LIBERO 从 `$LIBERO_CONFIG_PATH/config.yaml`（默认 `~/.libero`）读取路径，文件不存在时会交互式询问。
   写一个配置文件，让 `benchmark_root`、`bddl_files`、`init_states`、`datasets` 和 `assets` 指向检出目录。

在无显示器的 GPU 机器上用 `MUJOCO_GL=egl` 运行。

## 冒烟测试

```bash
LIBERO_CONFIG_PATH=/path/to/config MUJOCO_GL=egl \
  hibench run libero --policy idle --trials 1 --tasks 0 -o max_steps=20
```

## 状态

- 有针对假环境的测试（`tests/test_libero.py`）；一个真实仿真的冒烟测试在未安装 LIBERO 时跳过。
- `idle` 冒烟测试已在真实仿真器中通过。
- 还没有模型基线。

LIBERO 采用 MIT 许可证，Copyright (c) 2023 Lifelong Robot Learning。
