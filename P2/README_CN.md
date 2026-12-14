# P2 QoS一致自动运行版（QOS_CONSISTENT_AUTORUN）

本目录是在 FINAL_CONSISTENT 基础上加入基础QoS保持、P1最新计划自动发现和时间戳结果归档的版本。正式 P2 目标为

\[
J_{\mathrm{P2}}
=
E_{\mathrm{prop}}
+
E_{\mathrm{RF}}^{\mathrm{recourse}}
=
E_{\mathrm{prop}}
+
\Delta\sum_{n=1}^{N}
p_n^{\min}\!\left(\mathbf q[n],\boldsymbol\Phi[n]\right).
\]

其中 `p_n^min` 是候选轨迹和姿态下，为继续执行当前 P1 固定服务计划而重新求解的最小可行 ISAC 发射功率。它复用 P2 本来就必须执行的 recourse SOCP，不额外增加一层 SOCP。

P2 中 P1 已固定的 UAV 本地计算计划对应的 `E_U,cmp` 是常数，因此不进入 P2 求解目标；最终总电池能耗审计仍同时报告

\[
E_{\mathrm{total}}
=
E_{\mathrm{prop}}
+
E_{\mathrm{RF}}^{\mathrm{recourse}}
+
E_{\mathrm{U,cmp}}.
\]

## 零路径运行

项目已内置：

- `data/initial_control_seed_highres.csv`
- `data/p1_plan_best.csv`（仅作为自动搜索不到外部 P1 结果时的回退文件）
- `config/p2_180.json`

在项目根目录运行：

```powershell
python -u run_p2.py
```

默认每次运行创建独立目录：`result/<YYYYMMDD_HHMMSS>/`。不会覆盖历史结果。

Windows 也可直接运行：

```powershell
.\RUN_P2_FINAL.ps1
```

或双击/运行：

```bat
RUN_P2_FINAL.bat
```


## P1 自动读取与结果目录

默认不再固定读取 `data/p1_plan_best.csv`。运行 `python -u run_p2.py` 时，P2 会自动递归搜索最新的 `p1_plan_best.csv`：

1. 若设置环境变量 `P1_RESULTS_ROOT`，优先搜索该目录；
2. 可通过一个或多个 `--plan-search-root <目录>` 增加搜索根目录；
3. 默认同时搜索当前工作目录和 P2 工程的上级目录；
4. 优先选择位于 `YYYYMMDD_HHMMSS` 时间戳目录中的最新 P1 结果；
5. 若没有找到外部结果，才回退到项目内置的 `data/p1_plan_best.csv`。

如需强制指定某一份 P1 计划，可使用：

```powershell
python -u run_p2.py --plan D:\path\to\p1_plan_best.csv
```

每次 P2 运行会自动保存到：

```text
result/<YYYYMMDD_HHMMSS>/
```

其中 `run_manifest.json` 记录实际使用的 P1 文件路径，`p1_plan_used.csv` 保存本次输入计划快照。

## P2 通感门限一致性

P2 固定 P1 的实际卸载量和有效感知服务量。对活动业务，recourse 不再仅按实际 bit 数反推 SINR，而是保持 P0/P1 的基础 QoS 下界：

```text
gamma_c_req = max(gamma_c_service, gamma_c_base)  (有实际卸载时)
gamma_s_req = max(gamma_s_service, gamma_s_base)  (有实际感知时)
```

当前基础门限与最终 P1 一致：通信 `-2 dB`，感知 `-3 dB`。无实际业务时门限仍为 0，因此不会为了保留冗余激活而额外耗能。每次运行的逐时隙门限审计保存为 `p2_qos_thresholds.csv`。

## 常用命令

只做 TRUE-BEMT 基线回放：

```powershell
python -u run_p2.py --flight-only
```

做 TRUE-BEMT + P1 recourse 可行性验证，不进入 SCP：

```powershell
python -u run_p2.py --validate-only
```

临时覆盖最大 SCP 迭代数：

```powershell
python -u run_p2.py --max-iterations 100 --output result_100
```

补画已有结果目录：

```powershell
python -u plot_results.py --results result/20261118_043245
```

## 正式数值结构

最终版保留已经通过历史回归验证的机制：

- 360 个 1.0 s 控制段，四通道共 1440 个控制变量，不重采样；
- 0.05 s TRUE-BEMT RK4 物理回放；
- Checked Adjoint + Physical FD 独立校验；
- P2 每时隙 ISAC recourse SOCP；
- Adaptive control trust + 3D state trust；
- TRUE endpoint repair 与必要时 Tail-FD 后备；
- projected/composite trust accounting；
- active-ISAC curvature globalization；
- 真实候选必须重新通过飞行硬约束、SOCP recourse、`Pmax` 与总能量预算审计；
- 正式目标、预测下降、TRUE 下降、trust ratio 与收敛判据统一使用 `E_prop + E_RF^recourse`。

默认配置文件中使用正式键：

```json
"objective_mode": "PROPULSION_PLUS_RF"
```

旧的 `diagnostic_objective_mode` 只在底层读取逻辑中作为历史配置兼容入口，不再出现在最终默认配置和运行流程中。

## 多轮 P2 轨迹图：永久显示最初始轨迹

多轮外层优化时，驱动程序应将第一轮 P2 的初始轨迹路径通过 `--reference-trajectory` 传给后续每一轮。当前联合驱动、V25 对照实验和 V26 高度敏感性实验均已传递该路径。

每轮自动生成的轨迹对比图使用：

- 灰色实线：本轮 P2 输入轨迹（上一轮 incumbent）；
- 黑色虚线：实验开始时的原始初始轨迹；
- 彩色实线：本轮 P2 输出轨迹。

手动补画时也可以指定原始轨迹：

```powershell
python -u plot_results.py --results result/20261118_043245 --config config/p2_180.json --reference-trajectory D:\path\to\initial_trajectory.csv
```

每个 P2 轮次目录都会保存 `initial_reference_trajectory.csv`，避免后续整理时丢失对照基线。

## 输出中重点文件

运行结束后重点查看：

- `run_manifest.json`
- `p1_plan_used.csv`
- `p2_qos_thresholds.csv`
- `p2_summary.json`
- `p2_model_mode.json`
- `p2_scp_history.csv`
- `p2_progress.jsonl`
- `baseline_trajectory.csv`
- `p2_final_trajectory.csv`
- `baseline_recourse.csv`
- `trajectory_comparison_metrics.json`
- `height_compare.png`
- `trajectory2d_compare.png`
- `speed_compare.png`
- `power_compare.png`
- `position_deviation.png`

`p2_summary.json` 额外记录：

- `model_revision = P2_QOS_CONSISTENT_AUTORUN`
- `objective_mode = PROPULSION_PLUS_RF`
- `objective_J = E_prop + E_RF_recourse`

## 回归测试

```powershell
python -m pytest -q
```

最终包保留的是核心数值机制回归测试。旧版专用实验 runner、结果目录、resume overlay、RF-aware paired runner、root-cause suite 和分散 changelog 已从发行包中删除。

完整演化历史、失败尝试、真实运行数字和最终保留/淘汰理由统一记录在：

```text
P2_DEVELOPMENT_HISTORY.md
```

## 当前建模边界

这个最终版解决的是 P2 条件目标与原始 P0 电池能耗目标的一致性。它**不**人为要求 P2 轨迹保持在 P1 轨迹附近。若未来研究意图明确要求“P1 决定主路径、P2 只做小幅精修”，应在数学模型中显式增加 trajectory corridor 或 reference regularization，而不能用数值 trust region 代替永久模型约束。

下一阶段建议在此冻结版上实现真正的外层：

\[
P1 \rightarrow P2 \rightarrow P1 \rightarrow P2 \rightarrow \cdots
\]

而不是继续对同一份固定 P1 plan 长时间单独压榨 P2。
