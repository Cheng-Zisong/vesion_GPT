# P2 开发历史与最终技术决策

## 1. 文档目的

本文件是 P2 最终冻结版的唯一历史说明。旧版分散的 `CHANGELOG_V*.md`、诊断 runner、临时 overlay 和历史结果目录已从最终发行包中移除，但其关键问题、修改原因、真实运行结果、被否定的假设和最终保留机制在此集中记录。

这里记录的数字来自历次真实运行日志、用户上传结果和最终源码包中曾保存的结果。若某个阶段只有机制修改、没有独立最终实验，则明确标注为“机制版本”而不虚构结果。

最终正式 P2 为：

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
p_n^{\min}(\mathbf q[n],\boldsymbol\Phi[n]).
\]

最终仍保留：TRUE-BEMT、Checked Adjoint、Physical FD、Adaptive SCP、TRUE endpoint repair、state trust、projected/composite trust accounting 和 active-ISAC curvature。

---

## 2. 固定问题规模与基线

整个最终演化过程保持以下核心离散化不变：

- 任务时域：180 s；
- P2 控制段：360 段；
- 每段：0.5 s；
- 四个控制通道，共 1440 个优化变量；
- TRUE-BEMT RK4 积分步长：0.05 s；
- P1 调度时隙：90；
- P2 recourse：每个实际业务时隙重新求最小功率 ISAC SOCP；
- 原始 `Pmax = 1 W`；
- P1 名义预留功率：`Pres = 0.8 Pmax`；
- 终端位置容差约 0.05 m；
- 终端速度上限 1 m/s。

原始高分辨率 seed 的 TRUE-BEMT 基线约为：

- `E_prop = 53535.599756 J`；
- `E_RF = 22.941992 J`；
- `E_U,cmp = 3.239214 J`；
- `E_total = 53561.780962 J`；
- `max p_min = 0.799614 W`；
- 终端位置误差 `0.152232 m`，因此原始 seed 本身终端位置未满足 0.05 m 容差；
- 终端速度 `0.007775 m/s`；
- 最低高度 `98.509982 m`；
- rotor 约 `387.392` 到 `450.976 rad/s`；
- 最大滚转角约 `0.28079 rad`；
- 最大俯仰角约 `0.59088 rad`。

初始 endpoint restoration 可把终端位置误差修复到约 `7e-5 m` 量级。

---

## 3. V3 到 V5：先让真实候选能被可靠观测和接受

### V3：真实回放、回溯和求解器可观察性

早期问题不是模型目标，而是完整 1440 维 QP 步在 TRUE-BEMT 下高度非线性。V3 增加了：

- 真实物理后验验收；
- QP 线搜索；
- 路径约束快速中断；
- 求解器质量检查；
- 初始回放/SOCP结果复用。

真实运行中 QP 线性终端残差可以做到 `1e-8 m` 量级，但 TRUE-BEMT 全步候选仍可能出现 `140–357 m` 的终端偏差，说明“QP线性可行”绝不等于“真实动力学可行”。

### V4：自适应更小 alpha + 状态管

V4 根据真实终端 defect 插入更小 alpha，并加入位置/姿态 state tube。Clarabel 在当时环境中比 OSQP 更稳定，因此成为优先求解器。

### V5：证明微小物理步可以真正下降

一轮实测中：

- 初始恢复后 `E_prop ≈ 53535.602162 J`；
- full QP 步 TRUE 终端误差约 `320.791 m`；
- 自适应 `alpha ≈ 0.005738` 后 TRUE 回放可行；
- 终端误差约 `0.022066 m`；
- `E_prop ≈ 53535.247567 J`；
- 单轮真实下降约 `0.354595 J`。

这证明局部方向并非完全错误，但旧做法过度依赖极小 line search。

---

## 4. V6 到 V8：TRUE endpoint repair 与 repair-aware trust

### V6：移植 R113 风格 TRUE endpoint repair

从 MATLAB R113 思路移植的不是旧动力学，而是候选点局部重线性化和真实修复策略。新增：

- candidate-local endpoint sensitivity；
- 修复 QP；
- TRUE-BEMT 重放；
- 必要时 Tail-FD 后备。

V6 八轮实测：

- 恢复后基线 `E_prop ≈ 53535.602162 J`；
- 最终约 `53524.298227 J`；
- 节省约 `11.303935 J`。

### V7：内部终端裕量和扩展修复

V7 修复了“虽然满足 0.05 m 法定终端容差，但余量过小”的问题，并允许略大于旧 3 m 入口的终端 defect 进入受控修复。

V7 八轮实测：

- 最终 `E_prop ≈ 53522.603828 J`；
- 相对恢复后基线累计节省约 `12.998334 J`。

### V8：修复难度进入 trust 更新

发现“一个候选需要多轮/困难 endpoint repair，但因能耗 ratio 很好，下一轮 trust 仍被扩大”的逻辑不合理。V8 将 repair 难度、repair defect 和 backtracking 情况纳入 trust 更新。

同时，V8 的自由高度实验开始暴露真正的几何问题：

- 约 8 个接受步可节省约 `15.9 J` 推进能耗；
- 高度出现约 `+7.6 m` 级上漂；
- 最大 3D 轨迹偏移约 `18.6 m`；
- `p_min` 可升至约 `0.967 W`。

从这里开始，问题从“能不能优化”转向“为什么优化会把几何带走”。

---

## 5. V9 到 V13：几何漂移诊断，最终证明不能靠数值 trust 伪装模型约束

### V9：只增加可视化

V9 不改数学和优化逻辑，只增加高度、二维轨迹、速度、功率和位置偏差图。该版本的意义是把“轨迹漂移”从主观观察变成定量指标。

### V10/V11：高度锁与垂向扰动诊断

V10/V11 通过 altitude lock 和目标区域垂向扰动回答一个关键问题：

> 推进节能是否必须依赖持续爬升？

结论是否定的。

局部向下的 target-area bump 在 TRUE-BEMT + SOCP recourse 后仍可行，并可同时改善推进能耗和目标距离。±2 m 高度锁实验仍能保留相当一部分推进节能。因此“为了省推进能耗必须上升”被否定。

### V12：Adaptive 3D state trust + lexicographic geometry

V12 把固定 state tube 升级为围绕当前 SCP iterate 的 adaptive 3D state trust，并增加二级几何 tie-break。约 8 轮可以节省约 `9.57 J`，但累计轨迹仍漂移。

关键教训：

> 围绕“当前 iterate”的 trust region 只是 globalization 工具，不是围绕 P1 轨迹的永久物理 corridor。

### V13：冻结 P1 reference geometry

V13 将 lexicographic 参考从“上一轮 iterate”改成“进入 P2 时冻结的 P1 输入轨迹”，试图阻止每轮 0.1–0.2 m 小漂移累积。

结果说明这种二级 tie-break 仍不足以从根本上解决问题，因为主目标仍允许利用其他资源换推进节能。

最终版中 `lexicographic_tiebreak_enabled = false`，没有把这种几何偏好偷偷留成正式模型。

---

## 6. V14：根因 A/B，第一次直接发现 propulsion-only 会把 RF 当免费 slack

V14 不作为正式模型，只做受控 A/B。三组代表性结果：

### Propulsion-only，`Pmax = 1 W`

8 轮后约：

- `E_prop = 53525.934051 J`；
- 推进节省 `9.665705 J`；
- `E_RF ≈ 24.020133 J`；
- `max p_min ≈ 0.821861 W`；
- 最大高度变化约 `3.234 m`。

### RF-aware，`Pmax = 1 W`

8 轮后约：

- `E_prop = 53523.033449 J`；
- 推进节省 `12.566307 J`；
- `E_RF ≈ 22.211889 J`；
- `max p_min ≈ 0.763528 W`；
- 最大高度变化约 `3.566 m`。

### Propulsion-only，`Pmax = 0.8 W`

8 轮后约：

- `E_prop = 53521.931489 J`；
- 推进节省 `13.668267 J`；
- `E_RF ≈ 23.716438 J`；
- `max p_min ≈ 0.799961 W`；
- 最大高度变化约 `2.759 m`。

一个更严格的 `Pmax=0.8 W` 可行子集反而比 `Pmax=1 W` 的路径得到更低推进能耗，这证明当时的差异主要是 SCP/globalization/path dependence，而不是 CLARABEL 之类凸求解器的全局问题。

---

## 7. V15 到 V17：修复 trust deadlock 和 endpoint repair 不一致

### V15：Robust endpoint + gross-defect rebuild

V15 将 endpoint repair 从硬 3.5 m cliff 改成 STANDARD / EXTENDED / ROBUST_DAMPED，并对巨大真实 defect 触发 trust 缩小后重新解 QP。

真实运行中不同 warm start 可产生约 `61–66 J` 的推进下降，但轨迹可分叉到约 `32 m`，目标距离明显恶化，说明还存在 globalization 逻辑缺陷。

根因之一是：第一次 full-alpha 同时失败 `terminal_position + terminal_speed`，但旧 gross-defect rebuild 只识别单独 `terminal_position`，于是仍掉回 micro-alpha。

### V16：Trust closure

V16 修复：

- gross defect rebuild 覆盖位置+速度联合失败；
- scheduler state tube stride 设为 1；
- 增加 TRUE physical state-trust gate；
- 大 repair 后禁止盲目扩 trust。

结果：

- `TRUST_REJECTED_ALL`；
- 接受 7 步；
- `E_prop ≈ 53521.7364 J`；
- 节省约 `13.8634 J`；
- `E_RF ≈ 24.1649 J`；
- `max p_min ≈ 0.82887 W`；
- 终端位置约 `0.0124 m`；
- 终端速度约 `0.6895 m/s`；
- 轨迹漂移约 `6.04 m`。

新的 deadlock 被精确定位为：state trust 已到 `0.25 m`，repair 后 TRUE 步约 `0.295 m > 1.1×0.25 m`，但 endpoint repair QP 本身没有继承父 state trust，导致相同 QP 重复构造。

### V17：Trust-consistent endpoint repair

V17 让 endpoint repair QP 继承父轨迹中心的 scheduler-grid 3D state trust，并在 control trust 已到 floor 时改为物理 backtracking，而不是重解同一个 QP。

结果：

- 40 个接受步；
- `MAX_ITERATIONS`；
- `E_prop ≈ 53517.5578 J`；
- 累计节省约 `18.042 J`；
- 后期 alpha 多在 `0.075–0.165`；
- 小步下能耗一阶模型与 TRUE 非常一致。

这说明局部模型本身是可信的，下一步应该降低 trust floor，而不是继续堆 repair。

---

## 8. V18/V19：一次“看似巨大节能”的伪进展，以及 trust accounting 的最终修正

### V18：Convergence-scale

V18 将：

- control `trust_min: 5e-5 -> 5e-6`；
- state `trust_min: 0.25 -> 0.05 m`；
- `max_iter: 40 -> 60`。

结果一度非常惊人：

- `E_prop ≈ 53333.0986 J`；
- 相对原始基线约节省 `202.5 J`；
- `E_RF ≈ 24.7526 J`；
- `max p_min ≈ 0.90356 W`；
- 终端位置约 `0.00961 m`；
- 终端速度约 `0.07196 m/s`；
- 最大 3D 漂移约 `11.14 m`。

但这不是可以直接接受的“突破”。深入核对发现 control trust 扩张时，把“Stage-1 + candidate-local repair 总控制变化”错误地用父点 Jacobian 统一评价。能耗模型很准不代表这种 constraint-model accounting 也是准的。

### V19：Projected/composite SCP accounting

V19 将模型一致性拆成：

- raw Stage-1 parent-Jacobian diagnostics；
- candidate-local repair 的 piecewise/composite diagnostics；
- control trust 扩张必须同时满足 objective agreement 和 constraint model agreement；
- state trust 由 raw Stage-1 defect 驱动，composite defect 独立 guard。

结果：

- `TRUST_MIN`；
- 58 个接受步；
- `E_prop = 53516.233745 J`；
- 推进节省约 `19.366 J`；
- `E_RF = 27.257830 J`；
- `E_total = 53546.730789 J`；
- `max p_min = 0.999999990 W`；
- 终端位置 `0.002952 m`；
- 终端速度 `0.784523 m/s`；
- 最大 3D 漂移约 `16.46 m`；
- 最大高度变化约 `9.51 m`。

后期 raw constraint defect 已到 `1e-3–1e-4 m`，能耗预测也非常准确，但迭代 59 的 `alpha = 1, 0.5, 0.25, 0.125` 全部只因 `recourse_Pmax` 失败。

后续 no-active 控制甚至证明 `alpha = 0.0625` 仍失败。因此简单延长 line search 不是答案。

---

## 9. V20：active-ISAC curvature 修复真正的非线性 Pmax 活跃边界

V20 在不改变当时 propulsion-only 目标的前提下，对接近 `Pmax` 的 slot 学习 TRUE SOCP 相对一阶模型的正二阶误差：

\[
p_n + \nabla p_n^\top d + c_n t^2 \le P_{\max},
\qquad
t\ge\|z\|_\infty.
\]

### no-active 对照

- `TRUST_MIN`；
- 接受 58 步；
- `E_prop = 53516.233745 J`；
- `E_RF = 27.257830 J`；
- `max p_min ≈ 1.0 W`；
- Pmax reject 共约 21 次。

### V20 active-ISAC

60 轮结果：

- `MAX_ITERATIONS`；
- 接受 60 步；
- `E_prop = 53515.199911 J`；
- `E_RF = 27.435619 J`；
- `E_total = 53545.874744 J`；
- `max p_min = 0.999941466 W`；
- 终端位置 `0.008462 m`；
- 终端速度 `0.854719 m/s`；
- 学到 2 个活跃 slot；
- Pmax reject 从约 21 次降到 2 次；
- 后期大量 full step 被接受。

因此 active-ISAC 解决的是**活跃非线性 recourse 边界的数值 globalization**，不是轨迹目标本身。

该机制保留到最终版。

---

## 10. Propulsion-only 继续到全局第100轮：进一步证明“未入目标的资源会被吃到边界”

通过 V20 checkpoint 续跑到全局第100轮：

- `E_prop = 53508.294843 J`；
- `E_RF = 28.447969 J`；
- `E_total = 53539.982026 J`；
- `max p_min = 0.999947625 W`；
- terminal speed `0.999379429 m/s`；
- 最低高度约 `95.40 m`。

相对最初：

- 推进能耗下降约 `27.305 J`；
- RF 能耗增加约 `5.506 J`；
- 总能耗仍下降约 `21.799 J`。

此时 `p_min -> 1 W`，同时 `v_T -> 1 m/s`。这给出非常清晰的模型行为：

> propulsion-only 会不断利用不在目标中的 RF slack、terminal-speed slack 和几何 slack，只要硬约束仍满足。

这不是优化器 bug，而是目标结构的直接结果。

---

## 11. RF-aware paired experiment：方向翻转，最终触发 P0→P2 数学一致性审计

为了验证漂移是否由 propulsion-only 目标驱动，使用与 V20 完全相同的数值框架，仅将目标改为：

\[
E_{\mathrm{prop}} + E_{\mathrm{RF}}^{\mathrm{recourse}}.
\]

100 轮结果：

- `E_prop = 53512.894160 J`；
- `E_RF = 14.786968 J`；
- `E_total = 53530.920341 J`；
- `max p_min = 0.704276 W`；
- terminal speed `0.549623 m/s`；
- 最低高度 `69.021771 m`；
- 最大 3D 轨迹偏移约 `45.71 m`；
- 最大高度变化约 `30.73 m`。

与 propulsion-only 第100轮相比：

- propulsion 多花约 `4.60 J`；
- RF 少花约 `13.66 J`；
- 总能耗进一步降低约 `9.06 J`；
- `p_min` 和 terminal speed 不再逼近上限；
- 但轨迹大幅向下并靠近目标。

这组方向翻转实验说明两个不同问题必须分开：

1. **“为什么 propulsion-only 往上并把 RF 顶满”**  
   因为 P2 目标遗漏了仍随轨迹变化的 RF recourse 能耗。

2. **“为什么即使 RF-aware 轨迹仍能漂几十米”**  
   因为原始 P0 本身没有要求 P2 保持在 P1 轨迹附近。

因此轨迹大幅变化的幅度问题不是数值 trust 能解决的。如果未来要限制它，必须明确增加 trajectory corridor 或 reference regularization，属于模型修改。

---

## 12. P0→P1→P2 数学一致性审计与 V21

原始总能耗定义为：

\[
E(T)=E^{\mathrm{RF}}+E^{\mathrm U,cmp}+E_{\mathrm{prop}}.
\]

固定轨迹求 P1 时，`E_prop` 是常数，因此 P1 删除推进项在目标上是合理的。

固定 P1 服务计划求 P2 时：

- `E_U,cmp` 已固定，是常数；
- completion time 已固定，是常数；
- 但 `E_RF` **不是常数**，因为轨迹和姿态变化后必须重新求预编码，`p_n^min(q,\Phi)` 会变化。

因此 P0 的真实条件轨迹块应为：

\[
\min_{\rho}
\left[
E_{\mathrm{prop}}(\rho)
+
\Delta\sum_n p_n^{\min}(\rho)
\right].
\]

原 TeX 中的 propulsion-only P2 不是 P0 的严格条件子问题，而是一个模块化启发式 surrogate。

### V21 正式修改

V21 将 RF-aware 路径从“诊断 A/B”正式提升为 P2 模型：

\[
\boxed{
J_{\mathrm{P2}}
=
E_{\mathrm{prop}}
+
E_{\mathrm{RF}}^{\mathrm{recourse}}
}
\]

并同步让：

- QP 一阶目标；
- objective gradient；
- predicted objective drop；
- TRUE physical objective drop；
- trust ratio；
- 候选接受；
- convergence check

全部围绕同一个 `J_P2`。

V21 60 轮正式运行：

- `E_prop = 53522.588874 J`；
- `E_RF = 16.355317 J`；
- `J_P2 = 53538.944191 J`；
- `E_total = 53542.183405 J`；
- `max p_min = 0.730356 W`；
- 终端位置 `0.014877 m`；
- terminal speed `0.600646 m/s`；
- 最低高度 `76.962526 m`；
- 最大 3D 轨迹偏移约 `33.789 m`；
- 最大高度变化约 `22.281 m`；
- 60 步全部接受；
- 状态 `MAX_ITERATIONS`。

V21 与之前 V20 RF-aware 前60轮逐项一致。第60轮的代表性数值包括：

- `predicted_drop_J ≈ 0.303146 J`；
- `TRUE objective drop ≈ 0.301107 J`；
- trust ratio `≈ 0.993272`；
- `alpha = 1`；
- state trust `≈ 0.814625 m`。

这证明 V21 的改变是**数学语义正式化**，没有引入新的数值路径。

---

## 13. P1 SOCP 与 P2 recourse SOCP 的最终解释

P1 和 P2 都会求预编码，但不是无意义重复。

### P1

固定轨迹，对每个时隙的所有候选通信/感知联合动作求 SOCP，建立 lookup table。PPO 再决定：

- 是否通信；
- 感知哪个目标；
- 本地处理/卸载/BS处理计划。

P1 名义功率使用 `Pres = 0.8 Pmax` 留余量。

### P2

固定 P1 最终实际服务计划。轨迹变化后信道和阵列方向变化，因此 P1 原 beamformer 不能假设仍然最优或可行。P2 对实际业务时隙重新求最小功率预编码：

\[
p_n^{\min}(\mathbf q[n],\Phi[n]).
\]

P2 使用完整 `Pmax = 1 W`。

最终目标中的 `E_RF^recourse` 就是：

\[
\Delta\sum_n p_n^{\min}.
\]

这并没有增加一套额外 SOCP。P2 原本为了 `p_n^min <= Pmax` 和总能量预算就必须计算这些值，现在只是同时把已经求出的值放入正式目标。

---

## 14. 最终保留的机制

最终发行版保留：

- 原始 360×4 控制，不压缩、不重采样；
- 0.05 s TRUE-BEMT；
- Checked Adjoint；
- 几何 Physical FD；
- recourse SOCP；
- adaptive control trust；
- adaptive 3D state trust；
- TRUE endpoint repair；
- robust/gross-defect rebuild；
- repair state-trust inheritance；
- physical state-trust gate；
- projected/composite model accounting；
- active-ISAC curvature；
- 真实飞行 + SOCP + 总能量完整 audit；
- 自动轨迹对比可视化；
- `E_prop + E_RF^recourse` 正式目标。

最终默认关闭：

- lexicographic geometry tie-break。

最终发行包删除：

- altitude-lock suite；
- vertical bump suite；
- root-cause A/B suite；
- propulsion-only / Pmax override runner；
- V15–V21 专用 suite runner；
- resume overlay 和 checkpoint 工具；
- RF-aware paired experiment runner；
- 历史结果目录；
- 旧 reference result 目录；
- 分散的 changelog/guide；
- IDE/cache 文件。

这些探索并未“丢失”，核心结论已完整合并到本文件。

---

## 15. 最终没有做的事情

### 没有给 P1 轨迹加永久 corridor

因为这会改变 P0/P2 可行域。如果未来明确需要：

> P1 决定主路径，P2 只能做物理精修，

应正式写成例如：

\[
\|\mathbf q[n]-\mathbf q_{\mathrm{P1}}[n]\|\le d_{\max}
\]

或 reference penalty，而不是偷偷依赖 SCP trust region。

### 没有把 BS 计算能耗加入 P2

原模型中 BS 能耗由地面基础设施承担，不计入 UAV 电池。

### 没有把固定的 UAV CPU 能耗写进 P2 求解目标

P2 固定当前 P1 本地处理计划，因此 `E_U,cmp` 是加性常数。最终 audit 仍报告它。

### 没有继续用单个固定 P1 plan 把 P2 无限跑到收敛

到 V21 后，研究问题已经转向真正的外层交替。轨迹变化几十米后应重新运行 P1，让 PPO 和 P1 SOCP lookup table 适配新几何，而不是继续长期冻结旧 plan。

---

## 16. 下一阶段建议

以本最终冻结版为 P2 唯一基线，构建：

\[
P1^{(0)}
\rightarrow
P2^{(0)}
\rightarrow
P1^{(1)}
\rightarrow
P2^{(1)}
\rightarrow\cdots
\]

外层交替。

P2 不再回退到 propulsion-only。若外层最终轨迹仍出现大尺度几何变化，应首先判断这是否为 P0 总目标的真实最优偏好，而不是重新引入高度锁、初始轨迹 tie-break 或其他没有写进数学模型的永久限制。


---

## 17. 最终发行包 QA

最终清理完成后执行了以下验证：

- `compileall`：全部 Python 文件通过语法编译；
- 回归测试：`85 passed, 1 skipped`；
- 使用最终 `config/p2_360.json` 实际构造 `P2`，确认 `objective_mode = PROPULSION_PLUS_RF`；
- `run_p2.py --flight-only` 完整执行 360×0.5 s、0.05 s TRUE-BEMT，得到：
  - `E_prop = 53535.59975607841 J`；
  - `alt_min = 98.5099815598424 m`；
  - terminal position error `0.15223175204883815 m`；
  - terminal speed `0.007775071359297901 m/s`；
  与历史基线一致。
- 尝试 `--validate-only` 时，当前打包执行环境未安装 `cvxpy`，因此 TRUE-BEMT 基线完成后在 joint-ISAC SOCP 入口按代码设计停止并提示安装 `cvxpy+clarabel`。这属于 QA 环境依赖缺失，不是项目代码回归；`requirements.txt` 已明确包含 `cvxpy>=1.4`、`clarabel>=0.6`。
- 用户提供的本次源目录本身已经在完整依赖环境中成功运行 V21 60 轮，最终 `E_prop = 53522.588874 J`、`E_RF = 16.355317 J`、物理可行。最终发行版没有改变该联合目标数值链，只将其固化为默认正式模型并清理历史包装层。


## QoS-consistent auto-run revision

- P2 active communication/sensing recourse thresholds now use `max(service-required SINR, base-QoS SINR)` with base QoS fixed to `-2 dB` (communication) and `-3 dB` (sensing), matching the final P1 configuration. Inactive services retain zero threshold.
- `run_p2.py` automatically locates the newest timestamped `p1_plan_best.csv` unless `--plan` explicitly overrides it. `P1_RESULTS_ROOT` and repeatable `--plan-search-root` are supported. The packaged `data/p1_plan_best.csv` is fallback only.
- Every run is archived under `result/YYYYMMDD_HHMMSS/`; `run_manifest.json` records input provenance and `p1_plan_used.csv` snapshots the selected plan.
- Added `p2_qos_thresholds.csv` for per-slot audit of service-derived, base, and final recourse SINR thresholds.
- Regression suite: 89 passed, 1 skipped in the development environment. Full SOCP validate-only execution additionally requires the declared runtime dependencies `cvxpy` and `clarabel`.
