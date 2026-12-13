# HumanoidDojo

[English](./humanoiddojo.md) | 简体中文

Benchmark：`humanoiddojo`。[HumanoidDojo](https://github.com/HumanoidDojo/HumanoidDojo-Benchmark)
（[论文](https://arxiv.org/abs/2612.11989)、[主页](https://humanoiddojo.github.io/)）的 40 个 Main 任务：
Unitree G1 带两只 Dex3 手，在四个场景（Apartment、Office、Retail、Industry）里做全身移动操作。
MuJoCo 算物理，NVIDIA 官方的 GEAR-SONIC 控制器每个 50 Hz 控制步把一个 64 维 motion token 转成身体关节目标，
Isaac Sim 5.1 渲染策略相机。协议按 HumanoidDojo 在 commit `93aa863` 的 Main 评测器（`evaluate.py`、
`portable/evaluation/`），它调用 XR1-741 运行时的 `collect_trial.collect`（发布版 `outcome_compact_v2_20261202`）。
driver 直接 import 这个运行时的物理、控制器、结局规则和阶段评分，不重写，并启动上游的 Isaac 渲染服务。
HumanoidDojo 的代码是 MIT，场景是 Apache-2.0；两者都从你自己的安装里使用，hiBench 不再分发。
Office 场景有一个例外：Wilkhahn AT 办公椅（`O07` 要推的那把椅子）是厂商的 CAD 模型，上游把它的再分发许可标为待定
（`resources/office-chair-external-dependency.json`）。上游发布的场景包 `full40-render-control` 已带着这把椅子的几何，
hiBench 照发布的包使用。

- [协议](#协议)
- [接口](#接口)
- [选项](#选项)
- [环境](#环境)
- [冒烟](#冒烟)
- [状态](#状态)

## 协议

- **任务**：40 个 Main 任务，每个场景 10 个，各带自己的提示词。任务用 HumanoidDojo 的公开编号（`H01`-`H10` Apartment、
  `O01`-`O10` Office、`R01`-`R10` Retail、`I01`-`I10` Industry）；运行时有些编号不同（公开的 `H04` 是运行时的 `H07`），
  记在任务标签 `runtime_id` 里。汇总按 `scene` 分组。
- **试次**：每个任务 20 次，第 `k` 次用任务固定初始状态库里的第 `k` 个状态（论文的协议），reset 种子就是 `k`。
  上游的 `evaluate.py run` 是每个回合重新做一次空间随机化；`-o init=fresh` 照这样做，种子取试次号。
- **开始**：恢复初始状态后，SONIC 让机器人站 2 s（100 个控制步），然后才给第一个观测。结局监视器和步数预算在站立之后开始。
- **步数预算**：50 Hz 下 9000 个控制步（180 s）。
- **成功**：上游的终局规则（`humanoiddojo-outcome-only-40-v1`）给出 `SUCCESS`。监视器每个 2 ms 物理步都检查，
  遇到 `SUCCESS` 或 `FAILURE`（含摔倒）就结束回合；到时限还没成功判 `FAILURE`。`INVALID`（初始状态不对、场景绑定出错、
  仿真出错）和 `REVIEW`（回合在时限前停了，或某条规则判不出来）也算不成功，指标 `invalid` 和 `review` 分别计数。
- **指标 `ps`**：阶段分，0 到 100。每个任务有 1 到 6 个有序阶段，各有固定分值，合计 100；`ps` 是上游阶段观察器看到
  完成的阶段的分值之和。和上游一样跟成功率并列报告，不影响判定。

## 接口

| | |
|---|---|
| 动作 | `MOTION_LATENT`：`latent` 是 64 维 SONIC token；可选的 `joint_target` 是 14 个手部关节目标，按 `HAND_JOINTS` 顺序。不给 `joint_target` 时手保持上一次的目标 |
| 辅助函数 | `to_command` 把 Action 转成上游的 `(token, hands)` |
| 保持 | `hold()` 保持当前指令；reset 之后就是站立阶段的站立 token 和手部姿态，所以 `idle` 策略站着不动 |
| `joint_pos`、`joint_vel` | 43 个：29 个身体关节，然后左手、右手（thumb 0-2、index 0-1、middle 0-1），`JOINTS` 顺序 |
| `extra` | `gravity_direction`：上游 46 维状态末尾的 3 个值（骨盆四元数的 `native_gravity_direction`）；`sample_seed`：上游每个试次的种子，给策略自己采样用 |
| `base_orientation` | 骨盆四元数 `[x, y, z, w]` |
| `base_position`、`base_angular_velocity` | 自由关节，世界坐标系 |
| 图像 | `ego`，Isaac 渲染的 640x480 RGB，渲染的是观测所描述的那个状态。相机用场景自带的；24 个任务和上游一样换成训练时的相机（装在躯干上，俯仰 35° 或 50°，视场 70°） |
| 指令 | 任务的提示词 |
| 控制 | 50 Hz；每步跑 10 个 2 ms 物理步；`now()` 是仿真时间，含站立阶段 |

上游的模型每次返回一段动作序列，每次查询执行其中 10 个控制步；hiBench 的策略自己决定查询节奏。

## 选项

`hibench run humanoiddojo -o key=value`：

| 选项 | 默认 | 含义 |
|---|---|---|
| `trials` | 20 | 每个任务用几个初始状态，从第 0 个开始 |
| `max_steps` | 9000 | 所有任务共用的步数预算 |
| `init` | `bank` | `bank`（固定状态）或 `fresh`（每个回合重新做空间随机化） |
| `renderer` | `isaac` | `none` 不启动 Isaac（没有图像，只检查物理） |
| `root` | `$HUMANOIDDOJO_ROOT` | HumanoidDojo 检出 |
| `config` | `$HUMANOIDDOJO_EVAL_CONFIG`，否则 `<root>/runs/evaluation-config.json` | 上游的评测配置，由 `evaluate.py configure` 写出 |
| `output` | 临时目录 | 每个回合的证据：结局流、判定、阶段事件 |

## 环境

driver 在 HumanoidDojo 自己的仿真环境里运行（Python 3.11.18、MuJoCo 3.3.1、onnxruntime 1.32.0），把 hiRobot 和 hiBench
装进这个环境。没有 pip extra：上游用自己的 wheelhouse 固定这个环境。Isaac Sim 5.1 渲染器跑在上游的第二个环境里，
driver 以子进程启动它。照上游 README 第 6 节装：

```bash
git clone https://github.com/HumanoidDojo/HumanoidDojo-Benchmark.git
git -C HumanoidDojo-Benchmark checkout 93aa863
cd HumanoidDojo-Benchmark
python3 tools/setup_evaluation.py sim --sim-runtime "$SIM_RUNTIME_ZIP"
python3 tools/setup_evaluation.py isaac
# 获取并安装 XR1-741 运行时，下载并组装 full40 场景包
python3 -I -B evaluate.py configure --backend conda --reference-runtime ... \
  --scene-bundle ... --workspace ... --sim-python ... --isaac-python ... --gpu 0
python3 -I -B evaluate.py prepare --tasks H01      # 或者你要跑的所有任务
<eval-sim>/bin/pip install <hiRobot> -e <hiBench checkout>
```

`prepare` 把每个任务的模型和初始状态库编译进工作目录；没 prepare 的任务 driver 会拒绝。渲染器启动约一分钟，
同一进程里的所有任务共用。

## 冒烟

```bash
HUMANOIDDOJO_ROOT=/path/to/HumanoidDojo-Benchmark \
HUMANOIDDOJO_EVAL_CONFIG=/path/to/evaluation-config.json \
  <eval-sim>/bin/hibench run humanoiddojo --policy idle --tasks 0 -o trials=1 -o max_steps=100
```

任务 0 是 `H01`（"Pick up the cardboard box from the table."）。`idle` 用站立 token 站着，不会成功：
到 100 步时限，结局规则判 `FAILURE`（箱子既没抬起也没拿住）。

## 状态

- 假上游测试（`tests/test_humanoiddojo.py`）：任务表和阶段分值、上游的采样种子公式、动作转换、reset / step / close
  流程（站立、每个控制步 10 个物理步、每个物理步都跑监视器、`deadline` 和 `manual` 两种关闭、出错按 `INVALID` 关闭），
  以及经评测器的一次完整运行。
- 本机实跑（RTX 4090），任务 `H01`：不开渲染器时 reset 1.8 s，站立 150 步 2.9 s，机器人站稳（骨盆 0.76 m），
  结局 `REVIEW`（在 9000 步时限前停了），`ps` 0。上面的冒烟（`renderer=none`）在 100 步时限结束，`FAILURE`，用时 1.9 s。
  开 Isaac：渲染器启动 46 s；初始状态 0 和 1 的 reset 各约 2.5 s；640x480 图像；每步带一张图跑 20 步用 3.4 s（约 6 Hz）。
- 和上游对齐，`H01` 初始状态 0，300 个控制步，不含渲染：上游的 `collect_trial.collect` 不改代码，
  用一个返回站立 token 和手部姿态的策略驱动（transport、recorder 和渲染模块和上游自己的入口一样经 `sys.modules` 替换），
  对比 hiBench 的 `idle`。开始时和 400 个控制步（站立 100、计分 300）每步之后的 MuJoCo 积分状态逐位相同，两边都判 `FAILURE`。
- `idle` 跑完 `H01` 的 20 个试次（`--tasks 0 -o renderer=none`）：成功 0/20（95% CI 0-16.1%）。每个试次都跑到
  9000 步时限，按 `location` 和 `control` 两条规则判 `FAILURE`（箱子既没抬起也没拿住）；`ps` 0，没有 `INVALID`
  或 `REVIEW`。每个试次 160-173 s。
- 还没查：`init=fresh` 这条路。还没有模型基线；HumanoidDojo 排行榜要先把那些模型接成 hiBench 的策略服务。
