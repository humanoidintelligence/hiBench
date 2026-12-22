# 更新日志

[English](./CHANGELOG.md) | 简体中文

每个 hiBench 版本用户看得到的变化，新的在上面。格式参照
[Keep a Changelog](https://keepachangelog.com/zh-CN/1.1.0/)。0.1.0 之前任何版本都可能有不兼容的接口或结果格式
改动，这类改动列在"移除"或"变更"下，并标 **不兼容**。让一个套件的旧成绩不可比的改动，会抬高这个 benchmark 的
`version`。

## [未发布]

## [0.0.7] - 2026-12-22

### 新增

- robodojo `-o cartesian=true`：两只 X5 手臂还接受 `ee_poses` 坐标系下的 `CARTESIAN` 和 `CARTESIAN_DELTA` 末端目标，
  由 RoboDojo 的 cuRobo IK 求解，hiRobot 的 `move_to_pose` 工具因此会列出。默认关闭（关节位置，RoboDojo 公布的动作
  空间）；这个选项属于运行的 spec。IK 无解时抛出错误，不移动手臂。
- `hibench run --monitor-max-side N` 设置 `--monitor` 发出的相机画面最长边的像素数（hiRobot 的 `LiveMonitor`
  默认缩到 320），读 monitor 的查看器或 agent 可以拿到原尺寸的画面。
- locomanilab 在 `wbc=amo` 下也接受普通的 `base_velocity` 动作（手臂和手保持上一次的目标）和覆盖 43 个关节的普通
  `position` 动作（只发手臂和手，腿和腰仍归全身控制器），也就是 `action_modes` 里列出的两种模式。两者都在
  `action_mode_info` 里有说明。
- locomanilab 在 `wbc=amo` 下：`action_mode_info["position"].ignored_joints` 列出 12 个腿关节和 3 个腰关节，hiUI 这样的
  客户端可以不给它们显示单关节控制（hiRobot 0.0.19 有这个字段；旧版 hiRobot 会丢掉它）。
- `hibench describe`：`tasks[].assets` 说任务的资源在不在本机（`true` / `false`，套件不查时为 `null`），来自新的
  `Benchmark.task_assets(task)` 钩子。RoboDojo 查每个任务的评测布局，以及布局用到的物体、房间、材质和背景。
  `hibench setup <suite> --check` 在 `task-assets` 一项里给出数目。
- `hibench setup`：可选的 `mcp` 一项说套件环境里能不能 import `mcp`（agent 赛道的 MCP policy 要它）。不替你装，
  也不影响 `ready`。
- `hibench setup locomanilab`：新的 `amo-weights` 一步检查 AMO 控制器的权重。
- `hibench run --monitor` 也给 locomanilab 发 `scene` / `scene_state` 事件。

### 变更

- 需要 hiRobot 0.0.19 或更高版本（`ActionModeInfo.ignored_joints`），不给 `--hirobot` 时 `hibench setup` 往套件环境里
  装 hiRobot v0.0.19。
- **不兼容** policy 不再看得到计分数据。评测器把 `reward` 报成 `None`（hiRobot 的 MCP 观测工具因此不再返回它），
  也不再转发 `hibench.evaluator.SCORING_ATTRS` 里列出的驱动属性（例如 RoboDojo 的 `episode_score`、LocoMan 的
  `progress`、EgoBench 的 `subtasks`）。`success` 和 `done` 不变。`Benchmark.judge` 和 `episode_metrics` 现在拿到
  `scoring_view(evaluator)`，仍然读得到这些属性；episode 记录里仍有 `reward`。
- **不兼容** robodojo：观测里不再有 `extra["detailed_instruction"]`。RoboDojo 的详细指令末尾是任务的评分细则。
  成绩不变。

## [0.0.6] - 2026-12-20

### 变更

- 不给 `--hirobot` 时，`hibench setup` 往套件环境里装 hiRobot v0.0.18。hiBench 仍然只需要 hiRobot 0.0.17
  或更高版本，CI 两个版本都测。

### 新增

- `hibench run --monitor` 把整个仿真世界发给 3D 查看器：每次 reset 后发一个 `scene` 事件（MJCF XML，资源是
  绝对路径，带 `nq`），之后按状态频率发 `scene_state`（`qpos`）。支持 libero、libero_plus、libero_pro、libero_mem、
  vla_arena、robocasa 和 robocasa365。policy 读不到它：driver 的钩子是私有的，evaluator 不转发。
  见[实时 monitor](docs/api.zh-CN.md#实时-monitor)。

- `hibench describe SUITE --json`（或 `--all`）：输出套件的机器人、仿真器、任务和 trial 数，任务列表取决于哪个选项，
  本机环境是否就绪，以及跑一个 episode 时 `hibench run` 的参数。JSON 带 `"schema": 1`，给 hiUI 这类启动器读。
  `variants.robots` 给出每个变体的机器人，一次调用就覆盖 LocoManiLab 的每个 `-o wbc=...`。
  见 [describe](docs/api.zh-CN.md#describe)。
- `hibench run --first-trial K` 从每个任务的第 `K` 个 trial 开始跑，种子和完整评测时一样，例如
  `--tasks 2 --trials 1 --first-trial 3` 只跑一个 episode。
- `hibench run --track agent`（以及 `run_benchmark(..., track="agent")`）：给通过技能动作的 agent 的评测赛道。
  任务、种子、场景和成功判定都是标准协议的，每个 episode 的步数预算是套件的 3 倍（`ceil(3 * max_steps)`，比如
  libero_goal 是 900 步）。运行 spec 记下 `track` 和 `step_factor`，所以 agent 运行不会和 standard 运行合并或续跑，
  报告里也会标出来。standard 运行的 spec 不变。`hibench describe` 列出赛道（`tracks`），`describe --track agent`
  给出 agent 预算。见[赛道](docs/api.zh-CN.md#赛道)。
- 汇总 JSON 的每个 `per_task` 条目加了 `steps_mean`、`steps_max`、`wall_s_mean`：episode 实际用掉的步数和墙钟时间。
- 每条 episode 记录（`per_episode`、`episodes.jsonl`）和每个 `per_task` 条目都有 `max_steps`：这次实际用的步数预算，
  结果自己就说明了预算，不用再查套件的表。旧结果读进来是 `None`。
- `hibench setup locomanilab --check` 检查 LocoManiLab 环境（能否导入、`$LOCOMANILAB_ROOT`），不负责建环境。

## [0.0.5] - 2026-12-18

### 变更

- 需要 hiRobot 0.0.17 或更高版本（原来是 0.0.16）：`--monitor` 用的是其中的 `hirobot.record.live`。
  不给 `--hirobot` 时，`hibench setup` 往套件环境里装 hiRobot v0.0.17。

### 新增

- `hibench run --monitor PATH.sock` 把运行实时推到本地 socket，供 hiUI 这类查看器使用：状态、相机画面和命令走 hiRobot 的
  `hirobot.record.live`（`pip install 'hirobot[live]'`），另有 `run_start`、`episode_start`、`episode_end`、`run_end`
  四种事件。不改变运行的身份。
- `run_benchmark` 新增回调 `on_evaluator(evaluator, task)` 和 `on_episode_start(task, episode)`。
- `hibench setup --json` 报告的每个 target 多了 `python`：环境里的 Python，环境建好前是 `null`。
- 不给 `--prefix` / `--name` 时，`hibench setup` 和 `hibench status` 也会找你自己建的环境：`$HIBENCH_ENV_<SUITE>`
  （conda 环境名或前缀路径），或者在 `$HIBENCH_HOME/conda/<suite>` 没有环境时，名叫 `hibench-<suite>` 的 conda
  环境（`_` 写成 `-`）。找到的环境只检查、不改动。`hibench install` 不找。

### 修复

- `hibench run` 被 SIGTERM 停下时，现在和 Ctrl-C 一样关闭 evaluator、policy 和 episode 日志。两者都以退出码 130 结束，
  打印 `interrupted`，不打 traceback。

## [0.0.4] - 2026-12-15

### 新增

- hiBench 已发布到 PyPI：`pip install hibench`；套件的 extra 用 `pip install 'hibench[<suite>]'`。hiRobot 也从 PyPI
  一起装上。发布 GitHub Release 时，`.github/workflows/publish.yml` 会把包上传到 PyPI（Trusted Publishing）。

### 变更

- **不兼容：** `robocasa`、`robocasa365` 和 `vla_eval` 三个 extra 不再安装只能从 git 装的依赖，因为 PyPI 不收元数据里
  有 git URL 的包。请先从这些库的仓库装好固定的提交：`robocasa` 和 `robocasa365` 要 robocasa 和 robosuite
  （`hibench setup <suite>` 本来就会装），`vla_eval` 要 vla-eval。提交号和命令见各套件页面。
- README、文档站和 `docs/benchmarks/` 里的安装命令改成 `pip install hibench` 和 `pip install hirobot`，不再从 git
  装 hiRobot。

## [0.0.3] - 2026-12-14

### 新增

- LIBERO、LIBERO-Plus、LIBERO-PRO 和 LIBERO-Mem 接受 `CARTESIAN` 动作：末端的绝对位姿
  `[x, y, z, qx, qy, qz, qw]`，在机器人基座坐标系里（和 `ee_poses["eef"]` 相同），一个动作是一个 20 Hz tick。它不是这些套件
  原生的接口（原生的是 `CARTESIAN_DELTA`），用它得到的分数不能和增量动作的分数对比，见
  [docs/benchmarks/libero.md](docs/benchmarks/libero.md#interface)。driver 列出了 `CARTESIAN`，所以 hiRobot 的
  MCP 会在这些机器人上提供 `move_to_pose`。
- 每个 episode 记录它发过的 `action_modes`，结果文件顶层有它们的并集；`hibench run` 会打印出来。旧的结果
  文件读进来时它是 `[]`。

### 修复

- LIBERO、LIBERO-Plus 和 LIBERO-PRO 在 `max_steps` 超过 1000 时，跑到大约 1000 步不再抛出 robosuite 的
  `ValueError: executing action in terminated episode`。env 现在带 robosuite 的 `ignore_done` 建（LIBERO-Mem
  本来就是这样），步数预算是唯一的上限。这些套件的标准预算（220 到 520）碰不到这个上限，所以分数不变。

### 变更

- **不兼容：** LIBERO、LIBERO-Plus、LIBERO-PRO 和 LIBERO-Mem 的 `ee_poses["eef"]` 改在机器人基座坐标系
  （`robot0_base` 这个 body）里给出，和 hiRobot 的约定一致，不再是 world。基座在 world 里的位置随场景不同
  （桌面场景是 `(-0.66, 0, 0.912)`），没有旋转。`joint_pos`（模型状态）仍在 world 里，LIBERO 的 policy 就是
  用它训练的；`CARTESIAN_DELTA` 动作没变，所以增量动作的分数不受影响。
- 文档站的配置、插件、includes、样式和 Gemfile 从 `docs/` 挪到 `.github/docs-site/`，
  `docs/` 里只留页面。构建用 `.github/docs-site/build.sh`；线上站点不变。

## [0.0.2] - 2026-12-13

### 新增

- `examples/`：`my_policy.py`（最小的 policy）、`hibench_policy.py`（方法仓库 `examples/benchmark/hibench_policy.py` 的模板，
  向 `-p endpoint=` 上的模型服务要动作）和 `split_and_merge.sh`（按 `--tasks` 分 worker，再 `hibench merge`）。入门指南链接它们，
  测试把每个都跑一遍。sdist 包含 `examples/`，wheel 不包含。
- 由 `docs/` 构建的文档网站（Just the Docs），由 `.github/workflows/docs.yml` 发布到
  https://humanoidintelligence.github.io/hiBench/。
- CI（`.github/workflows/ci.yml`）：ruff，以及在 Python 3.9 到 3.12 上、用 hiRobot 公开仓库的 v0.0.16 跑 pytest。
- `behavior` 基准：BEHAVIOR Challenge 2026 的 100 个家务活动（B100），Galaxea R1Pro，OmniGibson（Isaac Sim 5.1），
  固定在 BEHAVIOR-1K `fe66cc745`（v3.9.4）。driver 在进程内驱动挑战赛自己的 `BatchedEvaluator`：默认跑 public-test
  实例 0-9，各一次 rollout，用上游人类示范长度 1.5 倍的步数预算和 RGB-D 赛道观测，除成功率外另给出上游的 `q_score`、
  `normalized_time` 和 `normalized_distance`。没有复现挑战赛的墙钟预算。没有 pip extra（Isaac Sim）；见
  `docs/benchmarks/behavior.md`。
- `locoman` 基准：LocoMan 已发布的 36 个 G1 移动操作任务，MuJoCo 3.2、SONIC v1.1，按它在 `1ccfdde`
  的同步评测器（每个任务 20 个固定场景，任务自己的时限，按顺序的子任务 `progress` 指标，结果按类别分组）。
  driver 从 LocoMan 检出 import 评测器的物理、控制器和判定。新增 `locoman` extra；见 `docs/benchmarks/locoman.md`。
- `humanoiddojo` 基准：HumanoidDojo 的 40 个 Main G1 移动操作任务（Apartment、Office、Retail、Industry），MuJoCo 3.3 物理、
  GEAR-SONIC 控制、Isaac Sim 5.1 渲染，按它在 `93aa863` 的 Main 评测器（每个任务 20 个固定初始状态，50 Hz 下 9000 步，
  上游的终局规则，成功率旁另报阶段分 `ps`）。driver import XR1-741 运行时的物理、控制器、结局监视器和阶段评分，
  以子进程启动上游的 Isaac 渲染服务；可用 `-o init=fresh` 和 `-o renderer=none`。没有 pip extra（用上游自己的环境）；
  见 `docs/benchmarks/humanoiddojo.md`。
- `hibench setup <suite>`：一条命令检查机器（GPU 和驱动、EGL / OSMesa / Vulkan、磁盘空间；只读，不执行 sudo，
  打印修复命令），建套件的环境并装好 hiRobot 和 hiBench，下载数据，最后跑一个很短的 `idle` 回合。
  安装前列出命令并询问（`--yes` / `-y` 不问；stdin 不是终端时只检查）。`--check` 只报告缺什么。退出码 0 可以跑，
  1 有必需的东西缺失或失败，2 参数错。`--json` 输出和 `hirobot setup`、`hiwbc.setup` 同一格式的报告
  （`"schema": 1`：`tool`、`mode`、`ready`、`targets`，每个 item 有 `kind`、`name`、`required`、`status`）。
  指向自己建的环境（`--name`、`--prefix`）时只检查。新增 manifest：
  `adroit`、`vla_arena`、`libero_pro`、`libero_plus`、`libero_mem`、`robocasa`、`bigym` 能从头装完；
  `handson`、`robodojo`、`behavior`、`robotwin`、`vln_ce` 只做检查。需要同意条款的数据集（BEHAVIOR-1K、
  Matterport3D）仍是手动步骤。见 `docs/benchmarks/README.zh-CN.md#安装套件`。
- `hibench install <suite>`、`hibench fetch <suite>` 和 `hibench status`：按 manifest
  （`src/hibench/benchmarks/<suite>/install.toml`）建套件的 conda 环境。manifest 把上游仓库固定在一个提交上，
  并列出 pip 步骤、配置文件、资源下载和环境变量。已经完成的步骤会跳过。所有东西都放在 `$HIBENCH_HOME` 下
  （默认 `~/.cache/hibench`）。目前有 manifest 的套件：`metaworld`、`libero`、`robocasa365`。`LIBERO_CONFIG_PATH`
  没设时，`libero` 的 driver 会用 `hibench install` 写的配置。见 `docs/benchmarks/README.zh-CN.md#安装套件`。
- `libero_mem` 基准：原生运行 LIBERO-Mem 的 10 个依赖记忆的任务，按 LIBERO-Mem 自己的评测协议
  （在 seen 或 unseen 初始状态上 20 次试验，按任务设步数预算，看最后是否成功，`tiered_success` 指标，结果按记忆维度分组）。
  新增 `libero_mem` extra；见 `docs/benchmarks/libero_mem.md`。`vla_eval -o suite=libero_mem` 不变。
- `libero_plus`：原生的 LIBERO-Plus 基准（fork 固定在 `4976dc3`），包含 LIBERO 四个套件沿七个维度的 10,030 个扰动变体。
  它复用 `libero` 驱动，每个变体跑 1 次试验，按 `category`、`suite`、`level` 分组报告。选项有 `suite`、`category`、
  `level`、`trials`、`max_steps` 和 `gripper`，依赖由 `libero_plus` extra 安装（见 `docs/benchmarks/libero_plus.md`）。
  经桥接仍可用 `vla_eval -o suite=libero_plus` 运行。
- `libero_pro`：原生的 LIBERO-PRO 基准，复用 LIBERO 的驱动（新 extra `libero_pro`，hiRobot body `libero_pro`）。
  共 25 个套件，每个 10 个任务：四个 LIBERO 套件的 `object`、`swap`、`lan`、`task` 扰动，以及 `with_mug`、
  `with_yellow_book`、`with_milk` 场景。协议即 LIBERO-PRO 自己的评测：每个初始状态一次试验，环境种子 7，
  基础套件的步数预算。新选项 `instruction=filename|bddl` 决定发给 policy 的指令：`filename`（默认）是
  LIBERO-PRO 评测发送的，对 `_lan` 和 `_task` 仍是原始指令；`bddl` 发送 BDDL 文件里改写后的指令或新任务。
  桥接方式 `vla_eval -o suite=libero_pro` 仍可用。
- `Policy.location_options`（默认 `("endpoint",)`）：说明 policy 的系统在哪里运行的选项。它们记在
  `meta["policy_location"]`（合并后是 `policy_locations`），不放进 `meta["spec"]`，所以经不同服务连同一个模型的
  worker 能合并，服务换了端口也能续跑。之前 `-p endpoint=` 算在 spec 里。
- `SelfReport.metrics`，记成每个 episode 的 `self_metrics`：policy 对自己的计量（例如 agent 的 LLM 调用次数、
  token、延迟或成本），格式是 JSON。和 `self_success`、`self_summary` 一样从不计分。之前写的结果读进来时
  `self_metrics = {}`。
- 文档：入门里加了"方法在自己的环境里运行"。
- `--policy`（以及 `get_policy` / `make_policy`）也接受 `path/to/file.py:ClassName` 和 `pkg.module:ClassName`，policy
  不用注册。运行身份用类的 `name`（或类名），不含路径；路径记在 `meta["policy_source"]`，所以同一个文件放在两个检出里
  能续跑、能合并。policy 名字找不到时，报错会提示路径写法；policy 文件 import 的 `hivla` / `hiagent` 没装时，报错会
  说明要装哪个客户端。hiVLA、hiAgent 的 policy 移到各自仓库的 `examples/benchmark/hibench_policy.py`。

### 变更

- 需要 hiRobot 0.0.16 或更高版本（原来是 0.0.9）。这一版和 hiRobot 0.0.16 一起发布，并在 0.0.16 上测试。`libero` 驱动
  import 了 hiRobot 0.0.15 才加的 `hirobot.ActionModeInfo`，所以在 0.0.9 到 0.0.14 上 `import hibench.benchmarks.libero` 会失败。
- **不兼容**（只改模块路径）：`IdlePolicy` 移进 `hibench.policy`，删掉 `hibench.policies` 包，所以
  `--policy hibench.policies.idle:IdlePolicy` 改成 `--policy hibench.policy:IdlePolicy`。`hibench.install` 和
  `hibench.setup` 合成包 `hibench.setup`（`manifest`、`shell`、`steps`、`install`、`report`、`system`、`suite`）。
  `hibench.IdlePolicy`、`--policy idle`、entry point 组 `hibench.policies`，以及所有 CLI 命令、输出和退出码都不变。
- **不兼容**（对照 main 上 setup 开发期间写的脚本）：只剩手动步骤时 `hibench install` 的退出码从 3 改成 1；
  `install`、`fetch`、`setup` 参数错（套件名不对、`--prefix` 和 `--name` 一起给）时退出码为 2。和 `hirobot setup`
  一致：0 就绪，1 有缺，2 参数错。`hibench setup --json` 不再有 `exit_code`、`suites`、`steps`，改读 `ready` 和
  `targets[].items`。
- **不兼容**：hiVLA、hiAgent 删掉 `hibench.policies` entry point 以后，`--policy hivla` / `--policy hiagent` 不能再用，
  改用路径写法：`--policy <hiVLA checkout>/examples/benchmark/hibench_policy.py:HiVlaPolicy` 或
  `--policy <hiAgent checkout>/examples/benchmark/hibench_policy.py:HiAgentPolicy`。运行身份不变（`hivla` / `hiagent`），
  旧结果仍能续跑、能合并。
- `name` 为空的 policy 类（如 `Policy(act=fn)`）在 `meta["spec"]["policy"]` 里现在记为类名，不再是 `""`。

- `libero` 和 `libero_mem`：机器人的 embodiment 现在带 `action_mode_info["cartesian_delta"]`，
  写明这些增量是归一化输入，会被裁剪到 `[-1, 1]`；还写了实测的每 tick 位移（1.0 约 0.0126 m、
  0.06 rad）、坐标轴、本次运行 `gripper=` 模式对应的夹爪约定，以及每个动作都必须带
  `gripper['eef']`（不带的动作会被驱动拒绝）。hiRobot 的 `describe_robot`
  会展示它，所以 **agent policy 现在看到的内容比以前多**。VLA policy、实际发出的动作和 run
  identity 都不变。需要 hiRobot 0.0.16（见上文）。
- 文档：支持的基准表里把 `libero_plus`、`libero_pro`、`libero_mem`（LIBERO-Plus / -PRO / -Mem）
  单独列了出来。它们从 0.0.1 起就能经 `vla_eval` 运行（`vla_eval -o suite=libero_plus` 等），
  只是之前 README 没列。
- 文档：README 精简了。套件表只留在 `docs/benchmarks/README.md`（加了类型列）；长时间运行和编写 policy 移到新的
  `docs/getting_started.md`，核心概念和仓库目录树移到新的 `docs/architecture.md`，添加套件移到基准页面。没有删内容。
- 文档：README 照片墙最后加了"查看全部 →"一格，链到 `docs/benchmarks/README.md` 里的完整套件表。
- 文档：README 照片墙不再显示 VLN-CE（它只是导航，照片墙展示的是操作和移动操作套件），"查看全部 →"落在第二行末尾。
- 文档：每个有清单的套件页面都写明 `hibench setup` 是建好它的环境，还是只做检查；`libero_pro` 补上冒烟运行和状态；
  架构图列出全部 22 个套件，并画出 hiVLA 和 hiAgent 的胶水脚本。
- `libero`：某个套件的初始状态缺失时，报错会写出这些路径来自哪个 `config.yaml`，并建议设置 `LIBERO_CONFIG_PATH`
  或运行 `hibench install libero`。

## [0.0.1] - 2026-11-30

首个公开版本：一个评测层，按各个基准已发表的协议运行它们，并通过一个普通的 hiRobot `Robot` 给 policy 打分。
需要 hiRobot 0.0.9 或更高版本。

### 新增

- **接口约定**：`Benchmark`（任务、场景、种子、预算、`judge`、指标、`version`）、`Policy`（`act` 或 `rollout`，
  真机套件用 `robot()`）和 `Evaluator`——交给 policy 的那个 `hirobot.Layer`，它强制种子、计步、锁存成功，
  并在 episode 结束后拒绝一切指令。
- **运行器和结果**：`run_benchmark`、带微平均和宏平均成功率的 `SuiteResult`、分组汇总和 95% 置信区间
  （`hibench.stats`）、可续跑的逐 episode JSONL 日志，以及给拆分运行的多个 worker 用的 `merge`。
- **命令行**：`hibench list`、`policies`、`tasks`、`run` 和 `merge`。
- **基准**：`reach`（无依赖的玩具套件）、`metaworld`、`libero`、`vla_arena`、`robotwin`、`domino`、`robodojo`、
  `adroit`、`handson`、`robocasa`、`simple`、`egobench`、`bigym`、`locomanilab`、`robocasa365`、`vln_ce`
  和 `vla_eval`，每个都把自己的仿真器做成一个 extra，并有对着假仿真器的测试。目前都还没有模型基线。
- **Policy**：内置的 `idle`，用来不接模型就检查一个套件。

[0.0.7]: https://github.com/humanoidintelligence/hiBench/releases/tag/v0.0.7
[0.0.6]: https://github.com/humanoidintelligence/hiBench/releases/tag/v0.0.6
[0.0.5]: https://github.com/humanoidintelligence/hiBench/releases/tag/v0.0.5
[0.0.4]: https://github.com/humanoidintelligence/hiBench/releases/tag/v0.0.4
[0.0.3]: https://github.com/humanoidintelligence/hiBench/releases/tag/v0.0.3
[0.0.2]: https://github.com/humanoidintelligence/hiBench/releases/tag/v0.0.2
[0.0.1]: https://github.com/humanoidintelligence/hiBench/releases/tag/v0.0.1
