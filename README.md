> **GitHub 代码版**　此分支只提供程序、场景配置和说明。请在项目根目录自建 `data/`，训练前放入本地的 `original.csv`，备用路线需要 `alt.csv`，仅回放旧实验时需要 `reference.zip`。这些文件和训练结果均未随代码上传。

# 五目标连续时间通感算联合优化 · V35_GPT_continuous_5

## 自适应调整垂直速度增量权重

在连续版 2 原有的 SQP 切向度量之外，对第 1 至 180 秒的垂直速度增量和相邻增量之差增加二次项。令 `v[m] = δvz[m]` 为恢复物理单位后的增量（m/s）。新增项为 `0.5 λv Σ v[m]² + 0.5 λa Σ (v[m+1]−v[m])²`。它作用于每次 QP 求解的搜索方向，原能耗和完成时间目标、链路约束、回溯及校正程序保持不变。该方法不保证最终高度单调。

权重在 `config/P2_effective.json` 的 `p2.vertical_step_adaptive` 中设置。第 0 轮初始化 P1，第 1 轮 P2 从零权重开始。第 r 轮（r ≥ 2）只使用已完成的联合历史，按以下顺序计算。

1. 上轮相对改善量 η = (J[r−2] − J[r−1]) / J[r−2]。
2. 将 η 限制到 [0.0001, 0.02] 得到 e，目标比例 q = ln(0.02 / e) / ln(200)。上轮改善在 2% 及以上时 q 为 0，在原停止判据的 0.01% 及以下时 q 为 1。
3. 平滑比例 s[r] = 0.5 s[r−1] + 0.5 q，取 λv = 400 s[r]、λa = 1600 s[r]。改善重新变大时权重允许回落。权重在本轮所有 SQP 子问题中固定。

本次试验选取 2% 上阈值和 0.5 平滑系数，权重上限沿用第 4 版，停止条件保持不变。每轮的 `joint_P1_P2/joint_history.csv` 和 P2 的 `sqp.csv` 记录 eta_prev、weight_target、weight_scale、lambda_v 和 lambda_a。前两行尚无上轮改善量，eta_prev 留空。即使未接受本轮轨迹，仍保存本轮用过的权重。续跑通过配置快照和联合历史恢复平滑比例。

## 沿用的连续版 2 设置

1. 链路违约代价、辅助变量偏导中的链路部分和连续协态源项统一按任务时长取时间平均。前向梯形权重为 `dt/T`，每时隙两端各乘 0.5。反向 RK4 的链路权重为 `1/(zeta*T)`。硬约束与 SINR 门限保持原尺度。
2. `grid_sqp.py` 恢复旧版稀疏 SQP 的轨迹切向调整。缩放后的水平位置、水平速度和滚转俯仰步长权重分别乘以 0.55、0.65、0.75。内部时间偏移仅用于构造二次度量，两端偏移为零，时隙和控制时长保持不变。
3. 每轮将比输入更省电的候选按能耗排序，优先尝试第 1、2、4、7 个、中间和最后一个，去重后各最多校正 6 次。用 50、25、12.5 ms 网格的终点位置和速度灵敏度修正同一组开环控制，同时保护低高度节点，以及主网格上每时隙每条临界链路的最小裕度点。若仍未通过，继续检查其他未经校正的候选和原输入。所有返回方案均须通过这三组网格以及 6.25、3.125 ms 网格的全部活跃链路、飞行和能量检查。
4. 沿用 continuous 的 P1、原始路线、信赖域、终速 QP 系数 0.98 和初始链路缓冲 0.004。校正时的终速目标至多为限值的 95%。不增加高度或航程目标。

本目录可以单独复制到其他位置运行。当前场景为 5 个目标，每目标 70 Mbit，任务时长 180 s，调度时隙与控制段均为 1 s，阵列为 3×3，电池预算为 70 kJ。采样维度、阵列和门限等常量也用于算法和验收代码，改变场景时需同步调整，单改配置文件可能导致结果不一致。

## 新建实验

在本目录打开 PowerShell。本机的 Python 3.9 环境可直接运行以下命令。首次运行需等待 Numba 编译。新环境可用 `python -m pip install -r requirements.txt` 安装依赖。绘图默认使用微软雅黑，核验需要启用 Python 断言。

```powershell
$py = 'D:/Anaconda/envs/my_pytorch/python.exe'
& $py -B -u run.py train
```

每次执行 `train` 或 `replay` 都会创建时间戳目录，终端会显示完整路径。同一秒多次启动会自动追加 `_01`、`_02` 等后缀。训练完成后自动核验并出图。

| 命令 | 用途 | 时间戳目录的上级文件夹 |
| --- | --- | --- |
| `& $py -B -u run.py train` | 使用 `data/original.csv` 从头训练 | `result_continuous_k5_70Mbit/` |
| `& $py -B -u run.py train --route alt` | 使用 `data/alt.csv` 从头训练 | `result_continuous_alt_k5_70Mbit/` |
| `& $py -B -u run.py replay` | 回放 `data/reference.zip` 中第 0 至 20 轮的记录并出图 | `result_continuous_replay_k5_70Mbit/` |

以原始路线为例，目录结构如下。

```text
result_continuous_k5_70Mbit/
└── 20261217_160127/
    ├── config/               P1、P2 配置和本次初始控制
    ├── P1/
    │   ├── iter_00/          初始波束表、PPO 模型、训练记录和服务计划
    │   └── iter_01/          第 1 轮重训练结果，含 checked/ 下的复核计划
    ├── P2/
    │   ├── iter_00/          初始控制、轨迹和网格核验
    │   └── iter_01/          第 1 轮 SQP 记录、控制、轨迹和网格核验
    ├── joint_P1_P2/
    │   ├── run_manifest.json
    │   ├── joint_history.csv
    │   └── incumbent/        核验后导出的联合方案
    └── analysis/             核验表、联合优化图和飞行曲线
```

在新训练的 `P2/iter_XX/` 中，`trial.npy`、`p2_final_controls.csv` 和 `p2_final_trajectory.csv` 对应 P2 提出的候选方案，第 0 轮的两个 CSV 记录初始控制和轨迹。联合优化可能保留上一轮方案，实际采用的控制和核验结果见 `U.npy`、`grids.csv`。配套的 P1 计划见 `joint_history.csv` 中的 `plan` 列，路径相对于时间戳目录，可能指向较早轮次。回放包只保存复核所需的输入，没有训练权重和未采用的候选方案。

## 续跑与重新出图

指定 `--resume` 才会继续训练。将下面的示例路径替换为已有实验目录。续跑和出图均读取该目录的配置快照。

```powershell
$run = './result_continuous_k5_70Mbit/20261217_160127'
& $py -B -u run.py train --resume $run
& $py -B -u run.py report --run-dir $run
```

- 单独执行 `run.py report` 会刷新原始路线最近写入联合历史的实验报告，可追加 `--route alt` 选择备用路线。报告不启动训练。
- 续跑从最后完成的交替轮次恢复，未完成的 PPO 训练可能从该轮开头重做。不要同时向同一个时间戳目录写入。回放目录仅支持出图。
- 仅从本版自适应实验续跑。旧版本的联合历史缺少权重状态，保留在原目录进行对照。

## 代码与算法

- `beams.py` 和 `P1/` 负责时隙内固定波束设计、信道特征、队列与混合 PPO。SOCP 从左右端点和中点开始，再按 21 点网格补充约束。设计裕度初始为 2.5 dB，必要时回退，通信和感知基础门限保持在 −2 dB 和 −3 dB。
- `continuous.py`、`solver.py` 和 `P2/p2/` 负责 13 维飞行动力学、连续链路罚项及协态积分、控制梯度和稀疏 SQP。链路梯度在时隙内随路径梯度进入反向积分。主网格步长为 50 ms，每个时隙采用 21 个点并包含两端，右端点沿用本时隙波束。
- `joint.py` 对临界波束进行复核，比较保留方案、沿用计划的轨迹更新和重新训练方案。首次训练 200 次更新，后续每轮 100 次，每次 32 个回合，种子为 2026 加轮次。连续 5 轮相对改善不足 0.0001 或达到第 25 轮时停止。
- `verify.py` 复算双侧队列、任务完成量、功率、容量、能耗及飞行约束。`refine.py` 对第 3 轮及末轮进行额外加密与插值搜索。数值检查覆盖多组网格，无法严格证明采样点之间的每一时刻都满足门限。
- `config/` 保存本场景的 P1、P2 参数。`plots.py` 和 `profiles.py` 从实际迭代历史读取结果。

## 查看结果

在时间戳目录中查看 `joint_P1_P2/joint_history.csv`、`analysis/audit.csv` 和 `analysis/refined.csv`。其中 E 为推进能耗，RF 和 CPU 为两项服务能耗，单位均为 J，T 为平均完成时间，单位为 s。`replay` 使用上一版的历史记录，仅供复核。运行本版求解器请使用 `train`。

| 每轮目录 | 内容 |
| --- | --- |
| `P1/iter_XX/` | PPO 更新回报、按回合的移动平均回报和可行率三张图 |
| `P2/iter_XX/` | `height_compare.png`、`trajectory2d_compare.png`、`speed_compare.png`、`power_compare.png`、`position_deviation.png`。比较初始轨迹、本轮输入和 P2 候选，重合的初始输入省略。功率按每秒能耗差计算 |
| `P2/iter_XX/corrections.csv` | 自第 1 轮起，每次校正的各步长复核记录。rank 从 0 开始，correction 为校正次数，comm 和 sense 为相对门限的线性裕度。最后五行为所选候选 |
| `joint_P1_P2/iter_XX/` | 截至本轮的候选及保留目标、保留目标、推进与总能耗、射频能耗四张图。上级目录也保存最新版本 |

新实验完成后可在本目录执行以下命令。第二条命令默认与同级目录中连续版 4 原始路线实验 20261217_151747 对比。可用 `--v4` 指定其他同场景的第 4 版对照实验。

```powershell
& $py -B check_v5.py $run
& $py -B compare_runs.py $run
```

`check_v5.py` 在内存中临时提升链路门限以检验非零梯度，检查自适应权重计算和续跑一致性、二次项、度量正定性、各轮网格和图表。`compare_runs.py` 生成 `analysis/rounds.csv`、`analysis/rounds_v4.csv`、`analysis/comparison.csv`、`analysis/heights.csv` 和 `analysis/convergence.png`、`analysis/height_comparison.png`。回落按 3.125 ms 步长回放，取指定区间内任一高点到后续低点的最大下降量。列 `drop_80_90_m` 对应 80–90 s，`drop_m` 对应 70–100 s。水平航程按同一回放的 1 s 边界点计算。能耗与联合目标按主网格记录。

| 文件 | 内容 |
| --- | --- |
| `analysis/convergence.png`、`analysis/height_comparison.png` | 第 4 和第 5 版的联合目标、能耗、实际权重、局部高度曲线、最大回落和全程最大峰突出度 |
| `analysis/results.png`、`analysis/results.pdf` | 联合目标、推进能耗、完成时间、水平轨迹与链路裕度 |
| `analysis/profiles/flight.png`、`analysis/profiles/rf.png` | 推进功率、速度、高度及射频功率 |
| `analysis/profiles/profiles.csv`、`analysis/profiles/profiles.pdf` | 曲线数据与合并图 |
| `joint_P1_P2/incumbent/controls.csv`、`joint_P1_P2/incumbent/plan.csv`、`joint_P1_P2/incumbent/plan.npz` | 配套使用的控制、调度计划及复数波束 |
| `joint_P1_P2/incumbent/trajectory.csv`、`joint_P1_P2/incumbent/targets.csv` | 边界状态、各目标采集与完成情况 |
| `joint_P1_P2/incumbent/slots.csv`、`joint_P1_P2/incumbent/margins.csv`、`joint_P1_P2/incumbent/grids.csv` | 逐时隙 SINR、相对门限的裕度及多步长复核 |
