# 稀疏 SQP 的转弯时间调整与终点校正

`sparse_sqp_v2` 在 [原稀疏 SQP](P2/p2/sparse_sqp.py) 上增加 [步长度量与候选验收](P2/p2/sparse_sqp_v2.py)。原默认求解器和 `sparse_sqp` 仍可分别选择。P1 继续使用 SOCP 波束表和 PPO 调度。未改动论文、动力学参数、原始可行性阈值或任务完成口径。

## 数值方法

1. P2 在 P1 的固定计划和波束下优化推进能耗。内层保留旋翼控制参数化、连续协态梯度、逐节点 SINR 跳跃、罚参数和辅助变量。硬约束验收与罚函数下降判据仍同时生效。离散 RK4 局部雅可比用于稀疏 QP 动力学等式与后处理校正。
2. 在已缩放的状态增量上，将原水平位置、速度和滚转俯仰的对角权重分别乘以 0.55、0.65、0.75。设原增量为 $d$，局部状态切向矩阵为 $T$，内部节点引入时间偏移 $s$，首尾取零。QP 的二次项为
   $$
   \tfrac12\|d-Ts\|_H^2+
   \tfrac12 s^\top(0.16T^\top HT+0.018I+0.55D^\top D)s .
   $$
   $D$ 为按控制间隔缩放的一阶差分。消去 $s$ 后，沿当前轨迹切向成段调整的代价降低。偏移只影响 QP 搜索方向。飞行总时长、180 个控制段、原始调度采样点全部不变。功率、高度及航向平滑度均未加入原始优化目标。该修改也没有引入可自由分配时长的物理控制段。
3. QP 终速多面体的半径取上限的 95%，初始相对链路缓冲上界取 0.006。每轮在已接受的内层候选中按能耗排序，尝试前两位、第 4、7 位、中位附近和末位可用候选，最后尝试输入控制量。每个候选至多校正 6 次，取第一个五种步长全部通过且主网格能耗不高于本轮输入的结果。这是有限候选搜索，不能据此宣称全局最优。
4. 前三个步长分别为 0.05、0.025、0.0125 秒。对同一组旋翼控制，计算三套终点位置和速度的雅可比，叠加接近阈值的主网格链路与高度行，用带阻尼的最小二乘求控制修正。反馈只用于生成新的开环控制量。将同一组控制量在各网格重新积分，先验收这三种步长，再独立检查 0.00625 和 0.003125 秒。五次都检查原始约束。P1 重新选波束后，对最终联合解再用配套波束独立回放。
5. 主网格推进能耗、射频能耗与无人机计算能耗共同进入联合目标。显著改善阈值为相对 0.0001。达到连续 5 轮无显著改善时停止，期间仍可接受更小幅的真实下降。

## 复现命令

从 V35_GPT 目录运行。以下两条命令分别使用相同历史种子和从悬停生成的独立新路线。新路线只作为输入，优化时不约束经过预设航点。两组使用同一训练预算，初始训练均从头开始。

```powershell
$env:PYTHONUTF8='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
python -u run_joint_v35.py --global-config config/global_k5_h80_70Mbit.yaml --p2-solver sparse_sqp_v2 --initial-p2-seed result_v32_newSolution_k5_70Mbit/20261213_164705/P2/iter_00/p2_final_controls.csv --output-root result_sparse_v2_k5_70Mbit --p1-first-updates 200 --p1-warm-updates 100 --episodes-per-update 32 --outer-iterations 25 --device cpu --quiet-p1-table
python -u run_joint_v35.py --global-config config/global_k5_h80_70Mbit.yaml --p2-solver sparse_sqp_v2 --initial-p2-seed result_sparse_v2_k5_70Mbit/20261213_232653/analysis/alt_seed/route_controls.csv --output-root result_sparse_v2_alt_k5_70Mbit --p1-first-updates 200 --p1-warm-updates 100 --episodes-per-update 32 --outer-iterations 25 --device cpu --quiet-p1-table
```

如需重新生成新路线，以下命令将按给定配置和宽度重建参考路径，保存到指定实验的 analysis/alt_seed 子目录。为保留原始数据，请在新的实验目录运行并将第二条命令的初始控制路径更新到对应位置。

```powershell
python build_k5_alt_seed.py <包含config子目录的实验目录> 5
```

## 局部验证

第 7 轮局部回放需要上一版完整实验目录，仓库未附带该目录。两组完整实验的初始控制文件已包含，可直接运行上面的联合实验命令。

冻结上一版第 7 轮调度、波束与输入，分别运行以下两条命令。第二条关闭时间切向项，保留其他权重与终点校正。自动测试覆盖新度量的正定性、五种积分步长、终点校正、能耗不增加和既有协态测试。

```powershell
python check_grid_sqp.py 7 grid07_v2
python check_grid_sqp.py 7 grid07_no_timing --no-timing
python -m pytest tests_v35 -q -p no:cacheprovider
```

[完整实验小结](result_sparse_v2_k5_70Mbit/20261213_232653/analysis/实验小结.md) · [五网格审计表](result_sparse_v2_k5_70Mbit/20261213_232653/analysis/pair_audit.csv) · [逐轮结果](result_sparse_v2_k5_70Mbit/20261213_232653/analysis/rounds.csv)

