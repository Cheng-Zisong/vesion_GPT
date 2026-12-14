# V35 — 控制参数化 + 精确罚函数 + 连续时间协态（SINR节点跳跃）+ SQP 无人机 ISAC-MEC 联合优化

## P2 修订版

仓库包含复现用的两份初始控制、摘要图表与测试。完整训练输出、模型权重和历史回放目录未上传。建议先运行 python -m pip install -r requirements_joint.txt numba。

本次五网格校正版通过 `--p2-solver sparse_sqp_v2` 启用。保留原有 `sparse_sqp` 和默认求解器，两个版本可单独复现。参见 [新版方法与运行命令](P2稀疏SQP五网格校正.md) 和 [两组完整实验](result_sparse_v2_k5_70Mbit/20261213_232653/analysis/实验小结.md)。

联合入口默认仍是原来的 `trust_region_sqp`。与论文 `UAV_ISAC_MEC_HPPO_SQP_checked.tex` 配套的新增路径是 `sparse_sqp`，使用时隙初采样、连续协态、辅助变量联合更新、线性约束稀疏 QP、反馈回放及双网格复核。P1 仍使用 SOCP。下文 V35 原说明涉及其他分支，尤其“末时隙并入终端”仅适用于时隙末采样。详见 [核查报告与复现实验](P2核查与复现实验.md)。

```powershell
python run_joint_v35.py --p2-solver sparse_sqp --global-config config/global_k5_h80_70Mbit.yaml --output-root result_sparse_k5
```

本目录对应修订后论文（`论文/V2/UAV_ISAC_MEC_HPPO_SQP.tex`），在 V34 的基础上保留 P0 联合优化目标、P1 的 SOCP 查表与 Hybrid PPO、13 维 BEMT 动力学、混合约束转录及外层 AO，将 P2 的梯度引擎升级为**连续时间协态微分方程 + 逐时隙 SINR 节点跳跃（Continuous-Time Adjoint with SINR Node Jumps）**（同时保留段级离散协态 `adjoint` 与前向状态灵敏度 `forward` 作为离线对照基线）。

## 核心改动（对比 `V34`）

1. **连续时间协态积分核与节点跳跃（`P2/p2/_numba_flight.py` & `P2/p2/flight.py`）**
   - 新增 `integrate_forward_cont_nb` 与 `integrate_backward_cont_adjoint_nb`（Numba 加速），以及 `Integrator.run_forward_cont` 与 `Integrator.run_backward_cont_adjoint`（含纯 Python 对等回退）。
   - 前向积分以细步长 RK4 推进 13 维刚体--BEMT 状态并保存所有细步节点状态 `fine`（无需传播 $13\times 4M$ 灵敏度矩阵 $S(t)$）；反向积分利用段内三次 Hermite 中点重构 $x(t)$，沿 $-\dot\lambda = A_{\mathrm f}^{\mathrm T}(t)\lambda + \nabla_x L(x,\varsigma)$ 反向 RK4 积分 13 维协态（可同步携带显式终端约束 4 列协态 $\Lambda(t)$），在每个调度节点叠加固定波束 SINR 节点代价跳跃 $\lambda(t_m^-) = \lambda(t_m^+) + \mathbf b_m$（其中终端条件 $\lambda(T^-) = \nabla_x \Phi_T + \mathbf b_M$ 包含末时隙 SINR 与总能量/终端罚项），并沿物理正向一致积分控制段梯度 $\mathbf g_m = \int_{t_{m-1}}^{t_m} \mathbf B_{\mathrm f}^{\mathrm T}(t)\lambda(t)\,\mathrm dt$。
   - 保留 `run_with_safety_penalty_adjoint`（离散协态）与 `run_with_safety_penalty`（前向灵敏度）用于梯度收敛校验与对照。

2. **精确罚函数 + 连续协态 + SQP 求解器（`P2/p2/exact_penalty_sqp.py`）**
   - `PenaltyParams` 与 `ExactPenaltyEvaluator` / `P2ExactPenaltySQP` 默认启用 `grad_mode="continuous_adjoint"`，同时支持 `grad_mode="adjoint"` 与 `grad_mode="forward"`。
   - 保持辅助变量解析导数 $\partial_\varsigma Q_{\mu_p}$、归一化旋翼转速平方映射 $r_{j,m}\in[10^{-6},1]$、渐进衰减垂直速度/控制变化率正则、同点评估缓存、独立原始约束复核与最优可行解回退机制不变。

3. **全面验证套件（`tests_v35/test_v35_discrete_adjoint_sqp.py`）**
   - 覆盖 Numba 与纯 Python 回退一致性、单节点 SINR 跳跃因果性、光滑/带安全约束折点场景的步长收敛（$\Delta t_{\mathrm{int}}\in\{0.05,0.025,0.0125\}\text{ s}$）、连续/离散协态与中心差分交叉校验、端到端 SQP（显式/惩罚终端约束模式）与 `run_joint_v35.py --dry-run` 集成测试。

## 快速运行

```powershell
# 1. 运行 V35 全套验证测试（含连续协态与离散协态/前向灵敏度对照）
python -m pytest tests_v35\test_v35_discrete_adjoint_sqp.py -v

# 2. 启动 V35 三目标高负载场景（K=3, H=80m, D=80Mbit）两块交替联合优化
python run_joint_v35.py --global-config config\global_k3_h80_80Mbit.yaml

# 3. 单独运行 P2 Exact Penalty + Continuous Adjoint + SQP
python P2\run_p2.py --solver exact_penalty_sqp
```

