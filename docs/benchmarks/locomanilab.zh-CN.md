# LocoManiLab

[English](./locomanilab.md) | 简体中文

Benchmark：`locomanilab`。[LocoManiLab](https://github.com/Gamma-Robot/LocoManiLab)
（[论文](https://arxiv.org/abs/2610.30876)、[主页](https://locomanilab.github.io/)）
的 234 个 benchmark 任务：Unitree G1 在 robosuite 场景里做移动操作。机器人自己保持平衡：
一个冻结的全身控制器（WBC）在环境内部运行，每个控制步把一条指令转成关节目标，手指则直接驱动。
协议按 LocoManiLab 自己的评测（`lab eval --task`，commit `306d62d` 的任务表
`src/locomanilab/benchmark/tasks.yaml` 和客户端 `src/locomanilab/runtime/sim_client.py`）。

- [协议](#协议)
- [接口](#接口)
- [选项](#选项)
- [环境](#环境)
- [状态](#状态)

## 协议

- **任务：** 234 个，即 benchmark 表里的条目：102 个原子、132 个组合，各自标 `seen`（100）、
  `unseen_task`（123）或 `unseen_scene`（11）。每个任务是一个 `(env, scene)` 组合，覆盖 13 个场景；
  汇总按 `type` 和 `split` 分组。
- **试次：** 每个任务用自己的 `episodes`，seen 任务 20 次，两个留出划分 10 次。第 `k` 次是 episode `k`，
  它的重置扰动从 `np.random.default_rng(jitter_seed + k)` 抽（`jitter_seed = 0`），
  所以场景固定、并按数据采集时的方式扰动。
- **重置：** `env.reset()` 把场景固定（`scene_ids=<scene>`、`fixed_scene_seed=0`），
  再由客户端的扰动把机器人移动 0.05 m 内、物体移动 0.02 m 内。先对任务类应用
  `sim_task_overrides.yaml` 里每个 `(env, scene)` 的覆盖，使带种子的初始状态与公开的一致。
- **步数预算：** 任务自己的 `max_steps`（300 到 5922 个控制步），按 WBC 的稳定窗口加轨迹长度来定。
- **成功：** 每个 50 Hz 控制步后判环境的 `_check_success()`，锁存；首次成功就结束 episode，与上游一致。
- **指标 `genuine`：** 成功且用了至少任务的 `genuine_min_steps` 步（38 到 873）就是 1，
  这是上游用来把真正的成功和一出生就在目标状态（极短成功）区分开的方式（越高越好）。

仿真器抛错会把该 episode 判为失败结束，下一次重置重建环境，与客户端把出错 episode 记为失败一致。

## 接口

每一步是一条 WBC 指令，具体是哪种由 `wbc` 选项决定，因为训练数据就是在那个控制器的指令空间里录的。
每条都是一个 `Action`；driver 把它映射成上游 `G1BridgeComposite.set_vla_action` 接收的 dict。
缺少、多余或形状不对的字段会抛 `ValueError`。

| | |
|---|---|
| `sonic`（默认） | `MOTION_LATENT`：`latent` = SONIC 的 64 维 motion token，由 SONIC 解码器解码（跳过编码器）。超过 `|1.25|` 的 token 在训练范围之外 |
| `heft` | `MOTION_CLIP`，一个单帧关节空间 `MotionClip`：`joint_names` = 29 个身体关节，`joint_pos` `(1, 29)` rad，`root_pos` `(1, 3)` m，`root_quat` `(1, 4)` `[x, y, z, w]`，即 episode 自身坐标系里的参考根（第一帧为原点，yaw 0） |
| `amo` | `parts["base"]` `BASE_VELOCITY` = `[vx, vy, wz]`（躯干坐标系，m/s 和 rad/s）；`parts["upper"]` `POSITION` = 14 个手臂目标（rad）；可选 `extra` 里 `target_yaw`（rad，相对起始朝向）、`rpy`（3，躯干指令）和 `height`（m），缺哪个就回退到控制器默认 |
| `amo`，普通动作 | 给不认识 parts 的客户端（两种模式都在 `action_modes` 里，`action_mode_info` 有说明）。普通 `BASE_VELOCITY` 动作：手臂保持上一次指令的目标（还没有指令时保持 reset 时的位置），手也保持自己的。普通 `POSITION` 动作，覆盖 `joint_pos` 的 43 个关节：发出 14 个手臂和 14 个手指的值，底盘速度为 0；15 个腿和腰的值被忽略（这些关节归 WBC）。录制的指令在 `|vx| <= 0.6`、`|vy| <= 0.5`、`|wz| <= 0.5` 之内，更大的值不截断照样发出 |
| 手指 | 14 个位置目标（rad），左 7 后右 7，Dex3 顺序，名字放在 `Action.joint_names`（`direct_joints`）；`amo` 下放在 `parts["hands"]`。不带手指的动作让手保持张开，与上游一致 |
| 辅助函数 | `to_wbc_action` 把 Action 变成指令 dict，`from_wbc_action` 变回来；`compose_amo` 把普通 amo 动作拼成 parts 形式 |
| 保持 | `hold()` 清空指令（`set_vla_action(None)`），把机器人交回 WBC 自己的站立行为；`idle_step` 在保持的指令下步进一次 |
| `joint_pos` | 43 维标准状态（`observation.state`）：腿、腰、左臂、左手指、右臂、右手指。不给 `joint_vel` |
| `base_position`、`base_orientation` | `robot0_base_pos`；`robot0_base_quat`（robosuite xyzw == hiRobot 顺序） |
| `extra`（观测） | `state`（当 WBC 的 `observation.state` 布局不是 43 个关节时的完整向量，即 `amo`）；`torso_rpy`、`torso_height` |
| 图像 | `ego_view`，头部相机翻正，320x240 RGB（没有第三人称相机） |
| 指令 | LocoManiLab 任务表里的任务句子 |
| 控制 | 50 Hz；WBC 每步读取保持的指令，所以 policy 从第 0 步就开始驱动（bridge 在 policy 下没有稳定窗口） |

## 选项

`hibench run locomanilab -o key=value`：

| 选项 | 默认值 | 含义 |
|---|---|---|
| `wbc` | `sonic` | 全身控制器：`sonic`（`motion_token`）、`heft`（`ref_qpos`）或 `amo`（`velocity_cmd`）；决定 `interface` 和数据集的指令空间 |
| `trials` | 各任务自己的 | 每个任务的 episode 数（覆盖所有任务的 `episodes`） |
| `max_steps` | 各任务自己的 | 覆盖所有任务的步数预算 |
| `root` | `$LOCOMANILAB_ROOT` | LocoManiLab 检出目录 |
| `inference_backend` | 有 CUDA 时用 GPU | WBC 的 onnxruntime 后端（`onnx-gpu` / `onnx-cpu`） |

## 环境

LocoManiLab 不在 PyPI 上，所以没有 extra。给它单独建一个 Python 3.11 的环境：

```bash
git clone https://github.com/Gamma-Robot/LocoManiLab.git
git -C LocoManiLab checkout 306d62d
GIT_LFS_SKIP_SMUDGE=1 git -C LocoManiLab submodule update --init \
  external/humanoid_benchmark external/g1_backend
cd LocoManiLab
pip install mujoco==3.3.1 numpy==2.2.5   # 要在 robosuite 之前，否则它会装上 MuJoCo 4.x
pip install -e external/humanoid_benchmark/robosuite_src -e external/humanoid_benchmark
pip install -e external/g1_backend --no-deps --no-build-isolation --ignore-requires-python
pip install pyzmq==27.1.0 msgpack==1.2.1 msgpack-numpy==0.4.8 onnx==1.17.0 \
  tyro==1.0.15 sshkeyboard==2.3.1 tensordict==0.9.1 'pyarrow>=10' 'zstandard>=0.21'
pip install --no-deps \
  'any4hdmi @ git+https://github.com/EGalahad/any4hdmi.git@5d0ae19' \
  'mjhub @ git+https://github.com/EGalahad/mjhub.git@f118fae'
python -m robocasa.scripts.setup_macros
pip install <hiRobot>                    # 见 README 的快速开始
pip install --no-deps -e <hiBench 仓库目录>
```

`external/humanoid_benchmark` 是一个基于 MuJoCo 3.3.1 的 RoboCasa365 / robosuite fork，
`external/g1_backend` 是 G1 的全身控制器。先固定 `mujoco==3.3.1` 很重要：否则 robosuite 会装上
MuJoCo 4.x，残留的插件库会让 `import mujoco` 失败。

然后下载控制器权重和你要跑的任务的场景资产，每个文件都从它的原始托管处取（MolmoSpaces、RoboCasa、
NVIDIA PhysicalAI Kitchen MJCF）：

```bash
python external/humanoid_benchmark/robocasa/scripts/download_g1_checkpoints.py \
  --family sonic_v1_1 --dest external/g1_backend/checkpoints -y
python scripts/hf/download.py assets \
  --assets-dir external/humanoid_benchmark/robocasa/models/assets \
  --task HolodeckApproachDesk_scene117        # 或 --preset all，约 3.4 GB
```

无显示器渲染用 `MUJOCO_GL=egl`。

`hibench setup locomanilab --check --name <env>` 检查这个环境：能不能导入，以及 `$LOCOMANILAB_ROOT`
是否指向带 SONIC `v1_1` 权重和 AMO 权重的源码（`amo-weights`，给 `-o wbc=amo` 用；用
`download_g1_checkpoints.py --family amo` 下载，18.6 MiB）。它不装任何东西。

## 冒烟测试

```bash
LOCOMANILAB_ROOT=/path/to/LocoManiLab MUJOCO_GL=egl \
  hibench run locomanilab --policy idle --tasks 0 -o trials=1 -o max_steps=20
```

任务 0（`HolodeckApproachDesk_scene117`，"walk to the desk"）需要 SONIC `v1_1` 权重和那个场景的资产，
上面两条命令都会下好。

## 状态

- 有针对假客户端的测试（`tests/test_locomanilab.py`）：三种 WBC 的动作往返、任务表，以及完整的
  driver 生命周期；装了 LocoManiLab 时会跑真实仿真测试。
- 图集图块 `assets/benchmarks/locomanilab.jpg` 是任务 0 ego view 的真实 SONIC `v1_1` 渲染，
  说明环境能构建、控制器能加载、driver 能端到端重置和观测（RTX 4090）。
- 还没有模型基线。LocoManiLab 的 README 指出上游仓库里并非每个模型集成都重新验证过，
  所以这里不复现任何已发表的数字。
