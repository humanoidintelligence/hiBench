# vla-evaluation-harness 套件

[English](./vla_eval.md) | 简体中文

基准：`vla_eval`。一个桥接层，把 [vla-evaluation-harness](https://github.com/allenai/vla-evaluation-harness)
（AllenAI，Apache-2.0，固定在 `b04a26b`）的仿真器作为 hiRobot 驱动运行。它覆盖 hiBench 没有原生驱动的机械臂
套件（SimplerEnv、LIBERO-Mem、原版机械臂 RoboCasa、CALVIN），外加 vla-eval 自己的 LIBERO、LIBERO-plus 和 LIBERO-Pro，
用于与原生的 [`libero`](libero.zh-CN.md)、[`libero_plus`](libero_plus.zh-CN.md) 和 [`libero_pro`](libero_pro.zh-CN.md)
基准逐 episode 对比。

vla-eval 把每个仿真器包装成一个 `StepBenchmark`（`reset(task)`、`step(action)`、`make_obs`、`check_done`、
`get_step_result`），它的调度器为每个动作向模型服务器请求一次。桥接层则改为在 policy 的线程上调用这些同步方法。
因此 vla-eval 对环境的处理（稳定步、图像翻转、夹爪转换、成功判定）保持不变，判定结果仍由 hiBench 的 Evaluator
给出。vla-eval 是被导入的，而不是被复制的。

## 协议

每个套件是一个 profile，默认值取自它的 vla-eval 参考配置（`configs/benchmarks/<x>/*.yaml`）：

| `suite` | 仿真器 | 试验 | 控制 | 步数预算 | 参考配置 |
|---|---|---|---|---|---|
| `simpler_widowx`（默认） | SimplerEnv，WidowX visual matching | 24 | 5 Hz | 环境自己的 | `simpler/widowx_vm.yaml` |
| `simpler_google_robot` | SimplerEnv，Google Robot visual matching | 24 | 3 Hz | 环境自己的 | `simpler/google_robot_vm.yaml` |
| `libero` | LIBERO | 50 | 20 Hz | 按划分，同 [`libero`](libero.zh-CN.md) | `libero/all.yaml` |
| `libero_plus` | LIBERO-plus | 1 | 20 Hz | 按划分 | `libero_plus/all.yaml` |
| `libero_pro` | LIBERO-Pro | 50 | 20 Hz | 按划分 | `libero_pro/eval.yaml` |
| `libero_mem` | LIBERO-Mem | 50 | 20 Hz | 1000 | `libero_mem/eval.yaml` |
| `robocasa` | RoboCasa v0.2，PandaOmron，24 个原子任务 | 50 | 20 Hz | 任务在注册表中的 horizon，300-1000 | `robocasa/eval.yaml` |
| `calvin` | CALVIN ABC→D（PyBullet，Franka） | 每条链 1 次，共 1000 条链 | 30 Hz | 每个子任务 360，每条链 1800 | `calvin/eval.yaml` |

- **试验：** 试验 `k` 即 vla-eval 的 `episode_idx = k`（LIBERO 的初始状态，SimplerEnv 的
  `obj_init_options.episode_id`，RoboCasa 的场景种子）。
- **种子：** 对 LIBERO 系列，每次复位前都用种子 7 重新设置环境种子，所以一个 episode 不依赖于它之前运行的
  episode。vla-eval 每个任务只设一次种子。对 `robocasa`，`eval.yaml` 中为 `null`（不设种子），桥接层改设
  `seed: 0`：vla-eval 由此用 `seed + k` 抽取 episode `k` 的厨房、物体和摆放位置。
- **成功：** 在 `check_done` 首次成立的那一步上 vla-eval 的 `get_step_result()["success"]`。在该步之前被预算
  截断判为失败。只在该步报告成功，可以让 SimplerEnv 的 `truncation` 模式（成功即环境在最后一步的 `terminated`）
  在评测器下保持不变，因为评测器会锁存它看到的任何成功。

汇总按 `suite` 分组。

### RoboCasa

`robocasa` 是 RoboCasa 的原版发布（v0.2，基于 robosuite v1.5.0）：PandaOmron 移动机械臂，五个评测厨房，使用
留出的物体实例（`obj_instance_split: B`）。24 个原子任务是 robocasa 的单阶段任务去掉 `NavigateKitchen`，每个
对应一个 hiBench 任务。vla-eval 把 7 维机械臂动作用零补齐躯干和底盘的维度，所以机器人从不移动底盘。RoboCasa 从不
报告终止：一个 episode 运行到注册表 horizon，或到 `env._check_success()` 首次成立的那一步。指令是该 episode
的 `ep_meta["lang"]`（例如 "pick the apple from the counter and place it in the cabinet"）。它不同于
[`robocasa`](robocasa.zh-CN.md)（RoboCasa 的 GR00T 分支中的 GR-1 人形任务），也不同于 [`robocasa365`](robocasa365.zh-CN.md)（v1 后继版本，
365 个任务，12 维移动操作动作）。

### CALVIN

CALVIN（Mees 等，RA-L 2022，[mees/calvin](https://github.com/mees/calvin) 的 `fa03f01`）评测长时序任务链：
1000 条评测链中的每一条，都是从同一个初始场景出发、连续完成 34 个子任务中的 5 个。模型在场景 A、B、C 上训练，在场景
D 上测试（`split=abc_d`，唯一的划分；run spec 会记录它）。

- **任务：** 每条链一个任务，`seq_0000` 到 `seq_0999`，各 1 次试验。链来自 CALVIN 的 `get_sequences(1000)`
  （numpy 种子 0），顺序与 CALVIN 的 `evaluate_policy.py` 和 vla-eval 相同。
- **Episode：** 一条链。policy 先拿到第一个子任务的指令（CALVIN 的验证集标注）。一个子任务完成后，下一帧观测带上下一条
  指令和 `extra["episode_restart"] = True`，对应 CALVIN 评测里调用 `model.reset()` 的地方。某个子任务失败即结束整条链。
- **预算：** 每个子任务 360 步（CALVIN `evaluate_policy.py:38`），由 vla-eval 执行；评测器的 `max_steps` 是整条链的
  5 × 360。
- **成功：** 5 个子任务全部完成。
- **指标：** `completed_subtasks`（0 到 5，均值即 CALVIN 的平均长度）、`avg_len`（同一个值，用 CALVIN 的名字），以及
  `success_at_1` 到 `success_at_5`（至少完成 `k` 个子任务时为 1，均值即 CALVIN 在链上第 1 到 5 位的成功率）。被预算
  截断时，截断前完成的子任务照样计入。

与 CALVIN 自己评测的差别，都来自 vla-eval：

- CALVIN 的模型（HULC 等）发送归一化的相对动作，由环境按 2 cm 和 0.05 rad 缩放。vla-eval 则维护一个绝对目标
  `[x, y, z, roll, pitch, yaw]`（米，欧拉角 XYZ，弧度），把每个动作加到它上面，并在每个新子任务开始时重置为实测位姿。
- 84x84 的腕部相机图像由 vla-eval 的变换缩放到 200x200。

## 接口

| | |
|---|---|
| 动作 | `CARTESIAN_DELTA`：`ee_targets["eef"]` 为 6 维增量 `[dx, dy, dz, rx, ry, rz]`，`gripper["eef"]` 为 hiRobot 的开合度，范围 `[0, 1]`（0 闭合，1 张开）。驱动由它们构建 vla-eval 的 7 维动作 |
| 夹爪 | SimplerEnv 原样接收开合度；LIBERO 系列和 RoboCasa 接收 `1 - 2g`（`-1` 张开），与原生 `libero` 驱动一致；CALVIN 接收 `2g - 1`（`+1` 张开），以 0 为界二值化。`-o gripper=raw` 原样传递该值，供输出基准自身约定的 policy 使用 |
| 观测 | vla-eval 的 `images` 变为 `Observation.images`（相机名相同），`task_description` 变为 `instruction`，其他所有键（`states`、`controller_states`、`base_pose`、`tcp_pose`）以 vla-eval 中的名字放入 `extra` |
| 图像 | SimplerEnv：`primary`，640x480（WidowX）或 640x512（Google Robot）。LIBERO 系列：`agentview` 和 `wrist`，256x256。RoboCasa：`robot0_agentview_left` 和 `robot0_eye_in_hand`，128x128（`params` 中的 `camera_names`、`camera_size`）。CALVIN：`rgb_static` 和 `rgb_gripper`，200x200，外加 8 维 `states`（位置、欧拉角、夹爪宽度和命令） |
| 旋转 | vla-eval 为各套件声明的约定：LIBERO 系列为轴角，SimplerEnv、RoboCasa 和 CALVIN 为欧拉角 XYZ。CALVIN 中增量加在上一次命令的目标上 |
| `hold()` / `idle_step()` | `hold()` 不发送任何东西（控制器接收的是增量）。`idle_step()` 以零增量和上一次的夹爪命令步进（SimplerEnv 的粘滞夹爪收到 0.5，即它的"不变"） |
| `now()` | 自复位以来的步数 x vla-eval 的 `step_dt` |

## 选项

`hibench run vla_eval -o key=value`：

| 选项 | 默认值 | 含义 |
|---|---|---|
| `suite` | `simpler_widowx` | 上表中的一个 profile |
| `split` | 该 profile 的值 | 对 LIBERO 系列，即 vla-eval 的 `suite` 参数（`libero_10`、`libero_spatial_swap`……）。CALVIN 只有 `abc_d` |
| `trials`、`max_steps` | 该 profile 的值 | 覆盖参考评测的值 |
| `gripper` | `openness` | `openness` 或 `raw` |
| `render` | `gpu` | vla-eval 的渲染后端，`gpu` 或 `cpu` |
| `params` | 无 | 一个 JSON 对象，合并进 vla-eval 基准的构造参数，例如 `-o 'params={"success_mode": "early_stop"}'` |

模型服务器会作为 `observation_params` 发给 vla-eval 的键（SimplerEnv 的 `success_mode`、`max_episode_steps`、
`gripper_mode`、`send_state`；RoboCasa 的 `camera_names`、`camera_size`）放在 `params` 中：在 hiBench 中，评测协议由运行配置而不是 policy 固定。
对 CALVIN，`dataset_path`（验证配置，见下）取自 `params`，否则取自 `$CALVIN_DATASET_PATH`，这样机器路径不会进入 run spec。

## 环境

需要单独的环境，并安装该套件的仿真器。对于 SimplerEnv，按 vla-eval 的 `docker/Dockerfile.simpler`（Python 3.11）：

1. 克隆 `ef7a4d4f` 的 [ManiSkill2_real2sim](https://github.com/simpler-env/ManiSkill2_real2sim) 和 `4ab7178e`
   的 [SimplerEnv](https://github.com/simpler-env/SimplerEnv)；对两者执行 `pip install -e`（配合
   `setuptools<70` 和 `scikit-build-core<0.10`）。
2. 安装 `b04a26b` 的 vla-eval
   （`pip install 'vla-eval @ git+https://github.com/allenai/vla-evaluation-harness.git@b04a26b064cfb18d0fb751be5a9b5be5ed361184'`），
   再安装 hiRobot，然后 `pip install -e '.[vla_eval]'`（numpy 1.24.4）。extra 不装 vla-eval。vla-eval 从 git
   tag 推导版本号；浅克隆时请设置 `SETUPTOOLS_SCM_PRETEND_VERSION`。
3. 把 `MS2_REAL2SIM_ASSET_DIR` 指向 `ManiSkill2_real2sim/data`，SimplerEnv 的场景在那里。

对于 LIBERO 系列，使用按 [`libero`](libero.zh-CN.md) 配置的环境，再加上 vla-eval。

对于 `robocasa`，按 `docker/Dockerfile.robocasa`（Python 3.11）：`v1.5.0` 的
[robosuite](https://github.com/ARISE-Initiative/robosuite) 和 `v0.2` 的 [robocasa](https://github.com/robocasa/robocasa)
（两者都 `pip install -e`，全程固定 mujoco 3.2.6 和 numba 0.57.1），再装 vla-eval、hiRobot 和 hiBench，最后装
numpy 1.23.3（robocasa 断言该版本；vla-eval 要求 `>=1.24`）。一个任务需要 robocasa 资产注册表中的纹理、fixture
和 objaverse 物体（压缩包 3.1 GB，解压后 7.5 GB）；robocasa 的 `download_kitchen_assets.py` 还会下载这里用不到的
生成纹理，只取注册表为这个任务列出的文件可以省掉其余部分。

对于 CALVIN，按 vla-eval 的 `docker/Dockerfile.calvin`（Python 3.11）：

1. 连同子模块克隆 `fa03f01` 的 [CALVIN](https://github.com/mees/calvin)。和 Dockerfile 一样，在
   `calvin_models/calvin_agent/evaluation/utils.py` 和 `calvin_agent/datasets/base_dataset.py` 中把 `pyhash` 换成
   `fnvhash`（pyhash 在 3.11 上编译不了），并在 `calvin_env/envs/play_table_env.py` 断开连接时捕获任意异常，而不只是
   `TypeError`。
2. 安装 CPU 版 torch 2.1.0 和 torchvision 0.16.0、numpy 1.24.4，`pip install -e calvin_env`、
   `pip install --no-deps -e calvin_models`，以及 Dockerfile 列出的评测路径依赖（hydra-core 1.3.2、
   pytorch-lightning 1.8.6、fnvhash 等）。
3. 安装 vla-eval、hiRobot，然后 `pip install -e '.[vla_eval]'`。
4. 把 vla-eval 的 `docker/calvin_validation_data/`（36 KB：场景 D 的环境配置和归一化统计量）复制到一个目录，并把
   `CALVIN_DATASET_PATH` 指向它。评测不需要下载 CALVIN 数据集：场景 URDF 就在 `calvin_env/data` 里。

渲染：PyBullet 的 EGL 插件在 NVIDIA GPU 上渲染（用 `CUDA_VISIBLE_DEVICES` 选卡，CALVIN 会把它映射到 EGL 设备）。
`-o render=cpu` 改用 PyBullet 的 TinyRenderer，供没有 GPU 的机器使用。它的画面与 EGL 接近但不相同，速度约慢 8 倍。

## 冒烟测试

```bash
hibench run vla_eval -o suite=simpler_widowx --policy idle --trials 1 --tasks 0
hibench run vla_eval -o suite=calvin --policy idle --tasks 0 --max-steps 20
```

## 状态

- 针对假 `StepBenchmark` 的测试（`tests/test_vla_eval.py`）；未安装对应仿真器时，真实 SimplerEnv 和 CALVIN 的
  冒烟测试会跳过。
- `libero`（libero_spatial，任务 0）已在真实仿真器中通过 `idle` 冒烟测试，`calvin`（链 0，20 步，EGL）也通过了。
  SimplerEnv 尚未运行过。
- `robocasa`（PnPCounterToCab，episode 0）已在真实仿真器中通过 `idle` 冒烟测试：`hibench run vla_eval -o
  suite=robocasa --policy idle --trials 1 --tasks 0 -o max_steps=20`，20 步，未成功。
- 尚无模型基线。
