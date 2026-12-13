# LIBERO-Plus

[English](./libero_plus.md) | 简体中文

基准：`libero_plus`。[LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus)
（"In-depth Robustness Analysis for Vision-Language-Action Models"，
[arXiv 2510.13626](https://arxiv.org/abs/2510.13626)），固定在 `4976dc3`。它把 `libero_spatial`、
`libero_object`、`libero_goal` 和 `libero_10` 的 40 个任务沿七个维度扰动成 10,030 个变体，每个变体有 1 到 5 的难度等级：

| 维度 | 改变的内容 |
|---|---|
| Objects Layout | 加入干扰物体，移动目标物体 |
| Camera Viewpoints | 相机位置、朝向和视场角 |
| Robot Initial States | 机械臂的初始姿态 |
| Language Instructions | 由 LLM 改写的指令 |
| Light Conditions | 光照强度、方向、颜色和阴影 |
| Background Textures | 场景和表面外观 |
| Sensor Noise | 第三人称图像上的运动、高斯、缩放、雾或玻璃模糊 |

驱动就是原生 [`libero`](libero.zh-CN.md) 的驱动（同样的机器人、控制器、观测、动作和重置），只有任务查找不同。
扰动由 fork 编码在变体里，并由它的环境施加。

Robot Initial States 维度的扰动大部分在重置时被覆盖。fork 的环境在 `env.reset()` 里摆出扰动后的机械臂姿态，
但协议随后用基础任务的初始状态文件调用 `set_init_state`，把机械臂恢复到基础姿态。hiBench 也这样做，LIBERO 的评测、
vla-evaluation-harness 和 fork 自己的 `libero/lifelong/evaluate.py` 都一样。在 `libero_spatial` 的变体 258 上，
settle tick 之后每个关节和基础任务只差约 0.05 rad。已发表的这个维度的分数也有同样的问题。

## 协议

LIBERO-Plus 没有自带评测脚本。它的 README 要求不改动地运行 LIBERO 的评测，只把 `num_trials_per_task` 设为 1。
vla-evaluation-harness 也是这样做的（`b04a26b` 的 `configs/benchmarks/libero_plus/all.yaml`）。因此：

- **任务：** 四个套件的全部变体，按 fork 的 task order 0 排列。id 跨套件连续编号：spatial 0-2401、
  object 2402-4919、goal 4920-7510、10 7511-10029。套件内 fork 按维度分组列出变体。
- **试验：** 每个变体 1 次。第 `k` 次试验从该变体的 `init_states[k % n]` 开始，episode 种子即试验序号。
- **重置、步数预算、结束：** 与 [`libero`](libero.zh-CN.md#协议) 相同：环境种子 7，10 个稳定步，按套件设预算
  （spatial 220、object 280、goal 300、10 520），成功即结束。
- **指令：** fork 的 `task.language`。除语言维度外，fork 用变体的文件名生成指令，所以扰动后缀会保留在指令里
  （`"... place it on the plate table 1"`）。LIBERO 风格的评测客户端（包括 vla-evaluation-harness）发给模型的就是它。
  语言变体从自己的 BDDL 文件读取改写后的指令，BDDL 解析器会把它转成小写。

论文按维度和总体报告成功率。`report_groups` 给出 `category`（维度）、`suite` 和 `level`（`L1` 到 `L5`）。
上游有 121 个 `libero_goal` 光照变体没有难度等级，标为 `unknown`。

## 接口

与 [`libero`](libero.zh-CN.md#接口) 相同：`CARTESIAN_DELTA` 动作，`openness` / `raw` 两种夹爪模式，`joint_pos` 是 8 维模型状态，
`agentview` / `wrist` 图像为 256x256 并旋转 180 度。传感器噪声变体只模糊 `agentview`。

## 选项

`hibench run libero_plus -o key=value`：

| 选项 | 默认值 | 含义 |
|---|---|---|
| `suite` | `all` | `all`、`libero_spatial`、`libero_object`、`libero_goal` 或 `libero_10` |
| `category` | 全部 | 只保留一个维度，名称同上表（`"Camera Viewpoints"`） |
| `level` | 全部 | 只保留一个难度等级，1 到 5 |
| `trials` | 1 | 每个变体的 episode 数 |
| `max_steps` | 按套件 | 步数预算 |
| `gripper` | `openness` | `openness` 或 `raw`，见 [`libero`](libero.zh-CN.md#接口) |

过滤保留完整列表中的 id，所以同一个变体在任何过滤下 id 都相同。`hibench tasks libero_plus -o category="Sensor Noise"` 可列出它们。

## 环境

`hibench setup libero_plus` 会建好这个环境、下载资源，最后跑一个很短的 `idle` 回合，
见[安装套件](README.zh-CN.md#安装套件)。本节下面是手动搭建的步骤。

这个 fork 安装为与 LIBERO 相同的 `libero` 包，并注册相同的套件名，所以它需要独立于 `libero` 的环境。
`libero_plus` extra 的版本固定参照 vla-evaluation-harness 的 `docker/Dockerfile.libero_plus`
（Python 3.11、CPU 版 torch 2.1.0、robosuite 1.4.0、mujoco 3.2.3）。下面的路径自己选；仓库和资产放在 hiBench
源码树之外，或放在被忽略的目录里。

1. 创建 Python 3.11 环境，安装 hiRobot，并安装 ImageMagick（`wand` 做传感器噪声模糊时需要；
   `conda install -c conda-forge imagemagick`，或系统的 `libmagickwand-dev`）。
2. 安装 CPU 版 torch：`pip install torch==2.1.0 --index-url https://download.pytorch.org/whl/cpu`。
3. 在 hiBench 仓库中执行 `pip install -e '.[libero_plus]'`。
4. 克隆 [LIBERO-Plus](https://github.com/sylvestf/LIBERO-plus) 的 commit
   `4976dc30028e805ff8094b55501d532c48fec182`，并用
   `pip install --no-deps --config-settings editable_mode=compat -e <checkout>` 安装。
5. 从 [Sylvest/LIBERO-plus](https://huggingface.co/datasets/Sylvest/LIBERO-plus) 数据集下载 `assets.zip`（6.4 GB），
   把其中的 `assets/` 目录移到 `<checkout>/libero/libero/assets`。
6. 写 `$LIBERO_CONFIG_PATH/config.yaml`，让 `benchmark_root`、`bddl_files`、`init_states`、`datasets` 和 `assets`
   指向这个仓库。不要复用 LIBERO 的 `~/.libero`。

使用 conda-forge 的 ImageMagick 时，驱动会把 `MAGICK_HOME` 设为环境前缀，并在 torch 之前导入 `wand`：
torch 加载之后 wand 就无法加载这个库。在无显示器的 GPU 机器上用 `MUJOCO_GL=egl` 运行。

## 冒烟运行

```bash
LIBERO_CONFIG_PATH=/path/to/config MUJOCO_GL=egl \
  hibench run libero_plus --policy idle --tasks 0 -o max_steps=20
```

## 状态

- 针对假环境的测试（`tests/test_libero_plus.py`）。真实仿真冒烟测试运行每个维度的第一个 `libero_spatial` 变体，
  LIBERO-Plus 未安装或未配置时跳过。
- 自带任务表中全部 10,030 个名称和指令与已安装 fork 的 `get_task(i)` 一致。
- `idle` 冒烟运行在真实仿真器中通过。
- 尚无模型基线。
- 同样的变体也可以经 [`vla_eval`](vla_eval.zh-CN.md) 桥接运行（`-o suite=libero_plus`）。

LIBERO-Plus 基于 LIBERO（MIT，Copyright (c) 2023 Lifelong Robot Learning）。
