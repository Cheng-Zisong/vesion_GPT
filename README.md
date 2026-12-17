> **GitHub 代码版**　此分支只提供程序、场景配置和说明。请在项目根目录自建 `data/`，训练前放入本地的 `original.csv`，备用路线需要 `alt.csv`，仅回放旧实验时需要 `reference.zip`。这些文件和训练结果均未随代码上传。

# 五目标连续时间通感算联合优化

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
└── 20261216_103552/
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
$run = './result_continuous_k5_70Mbit/20261216_103552'
& $py -B -u run.py train --resume $run
& $py -B -u run.py report --run-dir $run
```

- 单独执行 `run.py report` 会刷新原始路线最近写入联合历史的实验报告，可追加 `--route alt` 选择备用路线。报告不启动训练。
- 续跑从最后完成的交替轮次恢复，未完成的 PPO 训练可能从该轮开头重做。不要同时向同一个时间戳目录写入。回放目录仅支持出图。
- 暂停的旧版实验可用 `& $py -B -u run.py train --resume ./results/original` 接续。程序将已完成的轮次复制到新时间戳目录，保留原目录，并使用导入时的本地配置。此后请指定新的时间戳目录续跑。`results/alt` 同理。

## 代码与算法

- `beams.py` 和 `P1/` 负责时隙内固定波束设计、信道特征、队列与混合 PPO。SOCP 从左右端点和中点开始，再按 21 点网格补充约束。设计裕度初始为 2.5 dB，必要时回退，通信和感知基础门限保持在 −2 dB 和 −3 dB。
- `continuous.py`、`solver.py` 和 `P2/p2/` 负责 13 维飞行动力学、连续链路罚项及协态积分、控制梯度和稀疏 SQP。链路梯度在时隙内随路径梯度进入反向积分。主网格步长为 50 ms，每个时隙采用 21 个点并包含两端，右端点沿用本时隙波束。
- `joint.py` 对临界波束进行复核，比较保留方案、沿用计划的轨迹更新和重新训练方案。首次训练 200 次更新，后续每轮 100 次，每次 32 个回合，种子为 2026 加轮次。连续 5 轮相对改善不足 0.0001 或达到第 25 轮时停止。
- `verify.py` 复算双侧队列、任务完成量、功率、容量、能耗及飞行约束。`refine.py` 对第 3 轮及末轮进行额外加密与插值搜索。数值检查覆盖多组网格，无法严格证明采样点之间的每一时刻都满足门限。
- `config/` 保存本场景的 P1、P2 参数。`plots.py` 和 `profiles.py` 从实际迭代历史读取结果。

## 查看结果

在时间戳目录中查看 `joint_P1_P2/joint_history.csv`、`analysis/audit.csv` 和 `analysis/refined.csv`。其中 `joint_history.csv` 的 E 为推进能耗，RF 和 CPU 为两项服务能耗，单位均为 J，T 为平均完成时间，单位为 s。参考实验在第 15 轮首次达到保留的最优目标，第 20 轮停止，联合目标约为 0.656260，推进能耗约为 46.560 kJ，平均完成时间为 102.2 s。

| 文件 | 内容 |
| --- | --- |
| `analysis/results.png`、`analysis/results.pdf` | 联合目标、推进能耗、完成时间、水平轨迹与链路裕度 |
| `analysis/profiles/flight.png`、`analysis/profiles/rf.png` | 推进功率、速度、高度及射频功率 |
| `analysis/profiles/profiles.csv`、`analysis/profiles/profiles.pdf` | 曲线数据与合并图 |
| `joint_P1_P2/incumbent/controls.csv`、`joint_P1_P2/incumbent/plan.csv`、`joint_P1_P2/incumbent/plan.npz` | 配套使用的控制、调度计划及复数波束 |
| `joint_P1_P2/incumbent/trajectory.csv`、`joint_P1_P2/incumbent/targets.csv` | 边界状态、各目标采集与完成情况 |
| `joint_P1_P2/incumbent/slots.csv`、`joint_P1_P2/incumbent/margins.csv`、`joint_P1_P2/incumbent/grids.csv` | 逐时隙 SINR、相对门限的裕度及多步长复核 |
