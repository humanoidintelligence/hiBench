# LIBERO-PRO

[English](./libero_pro.md) | 简体中文

基准：`libero_pro`。[LIBERO-PRO](https://github.com/Zxy-MLlab/LIBERO-PRO)
（[论文](https://arxiv.org/abs/2510.03827)）在扰动下重新运行四个 LIBERO 套件，使用 LIBERO 自己的仿真器：
robosuite 1.4 中的 Franka Panda，OSC_POSE 控制器，20 Hz。这个原生驱动不经过 vla-evaluation-harness
桥接（`vla_eval -o suite=libero_pro`，见 [vla_eval.zh-CN.md](vla_eval.zh-CN.md)）。

## 套件

每个套件名为 `<基础套件>_<扰动>`，基础套件是 `libero_spatial`、`libero_object`、`libero_goal` 或
`libero_10`，各 10 个任务：

| 扰动 | 论文 | 改变了什么 |
|---|---|---|
| `object` | Obj | 物体的颜色、纹理或尺寸 |
| `swap` | Pos | 物体的初始位置 |
| `lan` | Sem | 指令被改写（见[指令](#指令)） |
| `task` | Task | 同一场景中的新任务和新目标 |
| `with_<object>` | | 场景中多一个物体：`mug`、`yellow_book` 或 `milk`，例如 `libero_goal_with_mug` |

共 16 个扰动套件和 9 个 `with_<object>` 套件：四个基础套件都有 `with_mug`，spatial、object、goal
有 `with_yellow_book`，spatial 和 goal 有 `with_milk`。`hibench tasks libero_pro -o suite=<suite>`
列出一个套件的任务。

以下套件未收录，因为仅靠固定的 commit 和 Hugging Face 文件无法运行：

- 论文中的环境扰动（`_env`）：没有文件；
- 使用红色或蓝色贴纸、红盒子或绿杯子的 `with_<object>` 套件（`with_red_stick`、`with_blue_stick`、
  `with_diffpos_stick`、`with_rotated_stick`、`with_red_box`、`with_green_mug`）：LIBERO-PRO 从
  `notebooks/custom_assets/` 读取这些物体，而那里只有黄杯子，构建场景时报 `FileNotFoundError`；
- `libero_10_with_milk`（有一个任务没有初始状态）和 `*_with_alphabet_soup`（缺文件）；
- trigger 和 episode-pair 套件，它们不是 LIBERO-PRO 的扰动。

## 协议

即 LIBERO 的协议（见 [libero.zh-CN.md](libero.zh-CN.md)），按 LIBERO-PRO 的评测方式运行：
openvla-oft 的 `run_libero_eval.py`，只换了套件名。vla-evaluation-harness 的 `libero_pro` 也一样。

- **任务：** 套件的 10 个任务，按 LIBERO-PRO 的顺序。
- **试验：** 每个初始状态一次：每个任务 50 次，与论文一致；两个 `with_milk` 套件只有 10 个。
  试验 `k` 从 `init_states[k]` 开始，episode 种子是试验序号。
- **重置：** 环境种子 7，恢复初始状态，再执行 10 个不计入 episode 步数的 no-op 稳定步。
- **步数预算：** 基础套件的预算：spatial 220，object 280，goal 300，10 520。
- **结束：** LIBERO 报告成功（套件 BDDL 的目标成立；`_task` 即新目标）时立即结束。

结果按 `base_suite` 和 `perturbation` 分组（`report_groups` 使用的标签）。

## 指令

LIBERO-PRO 把改写后的指令（`_lan`）和新任务的指令（`_task`）写进每个 BDDL 文件的
`(:language ...)`，但保留了原来的文件名。LIBERO 的任务对象从文件名得到 `language`，LIBERO-PRO
的评测发送的正是它。所以在参考设置中，`_lan` 和 `_task` 的 episode 收到的是原始 LIBERO 指令。
`instruction` 选项决定发送哪个：

| `instruction` | 策略看到的指令 | `libero_goal_lan`，任务 0 |
|---|---|---|
| `filename`（默认） | `task.language`，来自文件名，即 LIBERO-PRO 评测发送的 | open the middle drawer of the cabinet |
| `bddl` | BDDL 的 `(:language ...)`，按 LIBERO 的 BDDL 解析器转为小写 | open the cabinet’s middle drawer |

要与已发表的 LIBERO-PRO 数值对比，用 `filename`。要测试 `_lan` 和 `_task` 扰动本身描述的内容，用
`bddl`。注意在 `_task` 下，`filename` 给的是旧任务的指令，而成功按新目标判定。

## 接口

与 LIBERO 相同（见 [libero.zh-CN.md](libero.zh-CN.md#接口)）：`CARTESIAN_DELTA` 动作作用于
`ee_targets["eef"]` 和 `gripper["eef"]`，`joint_pos` 是 8 维模型状态，`agentview` 和 `wrist`
图像为 256x256 并旋转 180 度。驱动（`LiberoProRobot`，hiRobot body `libero_pro`）就是 LIBERO
的驱动跑在 LIBERO-PRO 套件上。

## 选项

`hibench run libero_pro -o key=value`：

| 选项 | 默认值 | 含义 |
|---|---|---|
| `suite` | `libero_spatial_object` | [套件](#套件)中的一个 |
| `trials` | 任务的初始状态数（50 或 10） | 每个任务的 episode 数 |
| `max_steps` | 基础套件的预算 | 步数预算 |
| `gripper` | `openness` | `openness` 或 `raw`，与 `libero` 相同 |
| `instruction` | `filename` | `filename` 或 `bddl`，见[指令](#指令) |

## 环境

`hibench setup libero_pro` 会建好这个环境、下载资源，最后跑一个很短的 `idle` 回合，
见[安装套件](README.zh-CN.md#安装套件)。本节下面是手动搭建的步骤。

LIBERO-PRO 是 LIBERO 的 fork，安装的是同名的 `libero` 包，所以需要独立于 `libero` 的环境：

1. 创建 Python 3.11 环境，安装 hiRobot 和 CPU 版 torch
   （`pip install torch==2.1.0 --index-url https://download.pytorch.org/whl/cpu`）。
2. 在 hiBench 仓库中执行 `pip install -e '.[libero_pro]'`。
3. 克隆 [LIBERO-PRO](https://github.com/Zxy-MLlab/LIBERO-PRO) 的 commit
   `eafdb809426b13153aa1e4c42d6601844217dfec`（含资源约 900 MB），用
   `pip install --no-deps --config-settings editable_mode=compat -e <checkout>` 安装。
4. `lan`、`object`、`swap`、`task` 的文件不在 git 仓库里。从 Hugging Face 数据集
   [zhouxueyang/LIBERO-Pro](https://huggingface.co/datasets/zhouxueyang/LIBERO-Pro)（几 MB，无需申请）
   下载 `bddl_files/libero_*_{lan,object,swap,task}` 和对应的 `init_files/` 目录，按 LIBERO-PRO
   README 的说明复制到仓库的 `libero/libero/bddl_files/` 和 `libero/libero/init_files/`。
5. 写 `$LIBERO_CONFIG_PATH/config.yaml`，让 `benchmark_root`、`bddl_files`、`init_states`、
   `datasets`、`assets` 指向 `<checkout>/libero/libero`，与 LIBERO 相同。

运行：`LIBERO_CONFIG_PATH=<config 目录> MUJOCO_GL=egl hibench run libero_pro ...`。如果装的
`libero` 是原版 LIBERO，或缺少扰动文件，`connect` 会报错说明原因。

任务表（`src/hibench/benchmarks/libero_pro/tasks.py`）是从这样准备好的仓库生成的，所以不装 LIBERO-PRO 也能用
`hibench tasks libero_pro`。

## 冒烟运行

```bash
LIBERO_CONFIG_PATH=/path/to/config MUJOCO_GL=egl \
  hibench run libero_pro --policy idle -o suite=libero_goal_lan --tasks 0 --trials 1 -o max_steps=20
```

## 状态

- 针对假环境的测试（`tests/test_libero_pro.py`）。真实仿真冒烟测试运行 `libero_goal_lan` 和 `libero_spatial_swap`，
  LIBERO-PRO 未安装或未配置时跳过。
- 25 个套件都在真实仿真器里建过最后一个任务，BDDL 指令和初始状态数与自带任务表一致。
- `idle` 冒烟运行在真实仿真器中通过。
- 尚无模型基线。
- 同样的套件也可以经 [`vla_eval`](vla_eval.zh-CN.md) 桥接运行（`-o suite=libero_pro`）。
