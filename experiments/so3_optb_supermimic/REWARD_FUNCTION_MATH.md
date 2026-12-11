# Revo3 Left Option B $\mathrm{SO}(3)$ SuperMimic 奖励函数与训练目标完整数学文档

本文档完整给出 Revo3 Left 灵巧手（21 自由度）在 Option B $\mathrm{SO}(3)$ 全姿态三维手内旋转任务（基于 SuperMimic 可微世界模型与硬件安全势垒）中的**全部数学定义、数值可微化细节、BPTT / $\mathrm{TD}(\lambda)$ 优化闭环**，以及默认参数、`s9_gold`（稳妥硬件安全最优）与 `s6_ceil`（高机动展示）实训配置的对照。

所有公式与常量均严格对应以下源码：
- 任务与核心奖励：[so3_task.py](file:///home/shuyang/revo3_yaw_fresh/experiments/so3_optb_supermimic/so3_task.py)
- 基础几何与伺服模型：[gear_yaw.py](file:///home/shuyang/revo3_yaw_fresh/experiments/yaw_upstream_v10/upstream_src/in_hand_rotation_mjlab/world_model/gear_yaw.py)、[model.py](file:///home/shuyang/revo3_yaw_fresh/experiments/yaw_upstream_v10/upstream_src/in_hand_rotation_mjlab/world_model/model.py)
- 硬件安全势垒：[finetune_safety.py](file:///home/shuyang/revo3_yaw_fresh/experiments/yaw_active_v9/finetune_safety.py)
- 想象展开 BPTT 与 Critic $\mathrm{TD}(\lambda)$：[train_so3_supermimic.py](file:///home/shuyang/revo3_yaw_fresh/experiments/so3_optb_supermimic/train_so3_supermimic.py)

---

## 1. 系统总览与符号定义

### 1.1 时间尺度与维度

| 符号 | 含义 | 默认/实训值 | 来源 |
| :--- | :--- | :--- | :--- |
| $\Delta t$ | 策略控制周期（20 Hz） | $0.05\,\text{s}$ | 环境步长 |
| $n_j$ | 左手主动驱动关节数 | $21$ | `JOINTS` |
| $H$ | 世界模型想象展开步数（Horizon） | $16$（对应 $0.80\,\text{s}$） | `--horizon` |
| $\gamma$ | 折扣因子 | $0.99$ | `--gamma` |
| $\lambda$ | $\mathrm{TD}(\lambda)$ 衰减系数 | $0.95$ | `--lam` |
| $\mathrm{FALL\_Z}$ | 世界系 Z 轴硬跌落高度阈值 | $0.2\,\text{m}$ | `gear_yaw.py` L31 |

### 1.2 状态空间与世界系坐标转换

在手掌基座坐标系（palm frame）下，世界模型转移的完整状态向量为：

$$
s_t = \big(q_t,\; \dot{q}_t,\; u_t,\; p_t,\; \mathbf{q}_t,\; v_t,\; \omega_t\big) \in \mathbb{R}^{3 n_j + 13}
$$

其中 $q_t, \dot{q}_t \in \mathbb{R}^{n_j}$ 为关节真实角度与角速度，$u_t \in \mathbb{R}^{n_j}$ 为当前生效的关节指令目标（`cmd`），$p_t \in \mathbb{R}^3$、$\mathbf{q}_t \in \mathbb{S}^3$、$v_t \in \mathbb{R}^3$、$\omega_t \in \mathbb{R}^3$ 分别为方块在掌心坐标系下的位置、单位四元数（$wxyz$）、线速度与角速度。

通过固定的手掌基座世界位姿 $(p_{\text{base}}, \mathbf{q}_{\text{base}})$（对应旋转矩阵 $R(\mathbf{q}_{\text{base}}) \in \mathrm{SO}(3)$），将第 $t+1$ 步预测状态 $s_{t+1}$ 映射回世界坐标系（`gear_yaw.py` L47–L52，`so3_task.py` L258）：

$$
p_{t+1}^w = p_{\text{base}} + R(\mathbf{q}_{\text{base}})\, p_{t+1}, \qquad v_{t+1}^w = R(\mathbf{q}_{\text{base}})\, v_{t+1}
$$

### 1.3 空间锚点门控与硬跌落判定

设回合起始时记录的方块世界坐标锚点为 $p_{\text{anchor}}^w$（`so3_task.py` L194–L195）。定义位置漂移距离 $d_{\text{pos}}$（m）：

$$
d_{\text{pos}} = \big\| p_{t+1}^w - p_{\text{anchor}}^w \big\|_2
$$

**1）空间位置门控因子 $g_{\text{pos}}$**（`so3_task.py` L230）：

$$
g_{\text{pos}} = 0.25 + 0.75\,\sigma\!\left(\frac{0.025 - d_{\text{pos}}}{0.005}\right) \in (0.25,\, 1.0)
$$

其中 $\sigma(x) = \frac{1}{1 + e^{-x}}$ 为 Sigmoid 函数。当方块停留在锚点半径 $2.5\,\text{cm}$ 内时，$g_{\text{pos}} \approx 1$；当漂移超出 $2.5\,\text{cm}$（过渡带宽 $0.5\,\text{cm}$），所有正向任务奖励自动平滑衰减至 $25\%$，防止策略“把方块推到手指边缘甩着蹭分”。

**2）硬跌落指示函数 $\mathbb{I}_{\text{fall}}$**（`so3_task.py` L231）：

$$
\mathbb{I}_{\text{fall}} = \mathbb{I}\!\left(p_{t+1,z}^w < 0.2 \;\lor\; d_{\text{pos}} > 0.08\right) \in \{0, 1\}
$$

即方块世界高度低于 $0.2\,\text{m}$ 或离开手心锚点超过 $8\,\text{cm}$ 时判定为硬跌落。

### 1.4 速率（Rate）与单步总奖励

代码中所有奖励与惩罚项均先在“**每秒奖励率（reward rate，单位 $\text{s}^{-1}$）**”层面计算，最终在整合步奖励时统一乘以 $\Delta t = 0.05\,\text{s}$（`train_so3_supermimic.py` L1241）：

$$
r_t = \Delta t \cdot \Big( \underbrace{R_{\text{task},t}}_{\text{4 项正向任务}} + \underbrace{P_{\text{task},t}}_{\text{7 项任务正则}} + \underbrace{P_{\text{safe},t}}_{\text{6 项硬件安全势垒}} + \underbrace{P_{\text{term},t}}_{\text{世界模型软掉落}} \Big)
$$

> [!NOTE]
> 在任务内部定义中，参数 $p_s$（`penalty_scale`）在训练时固定为 $1.0$（`train_so3_supermimic.py` L725, L1168）。注意：像 `w_ortho`、 `w_linvel`、`w_pose`、`w_fall`、`w_act_rate` 在参数定义中**本身带负号**；而 `w_pos_drift`、`effort_weight`、`effort_peak_weight`、`torque_ceil_weight`、`thumb_clearance_weight`、`joint_margin_weight`、`self_contact_weight`、`term_drop_penalty` 在参数定义中为正数，在公式中显式乘以负号。

---

## 2. $\mathrm{SO}(3)$ 几何基础与数值可微性

由于整个策略通过**世界模型想象展开的反向传播（BPTT）**直接对状态轨迹求导，旋转误差及其导数的数值稳定性至关重要。

### 2.1 单位四元数规范化与相对旋转

任意四元数 $\mathbf{q} = (w, \mathbf{v}) \in \mathbb{R}^4$（$\mathbf{v} = (x, y, z)^\top$）通过规范化映射至规范半球 $\mathbb{S}_+^3$（`so3_task.py` L15–L19）：

$$
\hat{\mathbf{q}} = \frac{\mathbf{q}}{\max(\|\mathbf{q}\|_2, 10^{-8})}, \qquad \mathrm{norm\_quat}(\mathbf{q}) = \operatorname{sign}_+(\hat{w})\,\hat{\mathbf{q}}, \quad \text{其中 } \operatorname{sign}_+(\hat{w}) = \begin{cases} 1, & \hat{w} \ge 0 \\ -1, & \hat{w} < 0 \end{cases}
$$

将标量部约束在 $w \ge 0$ 消除了四元数对 $\mathrm{SO}(3)$ 的双倍覆盖二义性（$\mathbf{q}$ 与 $-\mathbf{q}$ 表示同一三维旋转）。给定当前姿态 $\mathbf{q}_{\text{cur}}$ 与目标姿态 $\mathbf{q}_g$，从当前姿态转向目标姿态的最短相对旋转四元数为（`so3_task.py` L29–L31）：

$$
\Delta \mathbf{q} = (\Delta w, \Delta\mathbf{v}) = \mathrm{norm\_quat}\!\left(\mathbf{q}_g \otimes \mathbf{q}_{\text{cur}}^*\right), \qquad \mathbf{q}^* = (w, -\mathbf{v})
$$

### 2.2 测地线角度误差与 $\operatorname{atan2}$ 的梯度优越性

设两姿态之间的最短旋转测地线角度为 $\theta \in [0, \pi]$。代码中 `geodesic_error` 定义为（`so3_task.py` L34–L39）：

$$
e(\mathbf{q}_{\text{cur}}, \mathbf{q}_g) = 2\operatorname{atan2}\!\left(\sqrt{\|\Delta\mathbf{v}\|_2^2 + \varepsilon},\; |\Delta w|\right) \in [0, \pi], \qquad \varepsilon = 10^{-12}
$$

**核心问题解析：为什么不写成 $2\arcsin(\|\Delta\mathbf{v}\|_2)$ 或 $2\arccos(|\Delta w|)$？**

在精确数学上，对于单位四元数 $\Delta\mathbf{q} = \big(\cos(\theta/2),\, \hat{\mathbf{u}}\sin(\theta/2)\big)$，当 $\theta \in [0, \pi]$ 时有 $\theta/2 \in [0, \pi/2]$，因此：

$$
|\Delta w| = \cos\!\left(\frac{\theta}{2}\right) \ge 0, \qquad \|\Delta\mathbf{v}\|_2 = \sin\!\left(\frac{\theta}{2}\right) \ge 0
$$

故在精确算术下，以下三式严格相等：

$$
2\arccos(|\Delta w|) = 2\arcsin(\|\Delta\mathbf{v}\|_2) = 2\operatorname{atan2}\!\left(\|\Delta\mathbf{v}\|_2,\, |\Delta w|\right)
$$

但在**自动微分（BPTT）与 float32 浮点计算**中，三者的稳定性截然不同：

1. **$\arccos$ 在对齐处（$\theta \to 0$）的梯度爆炸与精度损失**：
   $$
   \frac{d}{dx}\arccos(x) = -\frac{1}{\sqrt{1 - x^2}} \xrightarrow{x = |\Delta w| \to 1^-} -\infty
   $$
   策略最需要精细控制的恰好是目标附近（$\theta \approx 0$）。同时 $\cos(\theta/2) \approx 1 - \theta^2/8$，小角度下信息淹没在 float32 尾数截断中，必须人工 `clamp` 且一夹断梯度就变 $0$。
2. **$\arcsin$ 在反相处（$\theta \to \pi$）的梯度爆炸**：
   $$
   \frac{d}{dx}\arcsin(x) = \frac{1}{\sqrt{1 - x^2}} \xrightarrow{x = \|\Delta\mathbf{v}\|_2 \to 1^-} +\infty
   $$
   本任务是全 $\mathrm{SO}(3)$ 采样，初始或切换目标时 $\theta$ 经常接近 $180^\circ$（$\|\Delta\mathbf{v}\|_2 \to 1$），$\arcsin$ 会在大幅旋转起点触发梯度爆炸或 `NaN`。此外在 $\theta = 0$ 处，$\|\Delta\mathbf{v}\|_2 = \sqrt{x^2+y^2+z^2}$ 本身在零点不可微，若无内部平滑 $\varepsilon$ 同样会触发 `NaN`。
3. **$\operatorname{atan2}$ 的全局有界梯度**：
   对于函数 $f(x, y) = 2\operatorname{atan2}(y, x)$，其梯度为：
   $$
   \nabla_{(x,y)} \big(2\operatorname{atan2}(y, x)\big) = \frac{2}{x^2 + y^2}(-y,\; x)
   $$
   在单位四元数上 $x^2 + y^2 = |\Delta w|^2 + \|\Delta\mathbf{v}\|_2^2 + \varepsilon = 1 + \varepsilon \approx 1$，因此无论在 $\theta \to 0$ 还是 $\theta \to \pi$，导数分母始终约为 $1$，**全局光滑有界、无奇点、小角度与大角度均保持满浮点精度**。

### 2.3 李代数对数映射 $\mathrm{Log}(\mathbf{q})$

`model.py`（L51–L58）实现了单位四元数到 $\mathfrak{so}(3)$ 轴角向量 $\mathbf{r} = \theta\hat{\mathbf{u}} \in \mathbb{R}^3$ 的平滑映射（先对齐符号使 $w \ge 0$）：

$$
\mathrm{Log}(\mathbf{q}) = \begin{cases}
\dfrac{2\operatorname{atan2}(s, w)}{s}\,\mathbf{v}, & s \ge 10^{-6} \\[8pt]
\dfrac{2}{\max(w, 10^{-6})}\,\mathbf{v}, & s < 10^{-6}
\end{cases}, \qquad s = \sqrt{\|\mathbf{v}\|_2^2 + 10^{-16}}
$$

该小角度泰勒一阶分支 $\theta / \sin(\theta/2) \approx 2$ 确保零旋转附近梯度有限且平滑。

---

## 3. 核心正向任务奖励（4 项）

定义步前姿态误差 $e_t = e(\mathbf{q}_t, \mathbf{q}_g)$ 与步后预测姿态误差 $e_{t+1} = e(\mathbf{q}_{t+1}, \mathbf{q}_g)$（`so3_task.py` L226–L227）。

### 3.1 双向测地线进度奖励 `rot_progress`

代码位于 `so3_task.py` L234：

$$
R_{\text{prog},t} = w_{\text{prog}} \cdot \operatorname{clip}\!\left(\frac{e_t - e_{t+1}}{\Delta t},\; -\omega_{\text{clip}},\; \omega_{\text{clip}}\right) \cdot g_{\text{pos}}
$$

默认配置：$w_{\text{prog}} = 8.0$（`s9_gold`: $15.0$，`s6_ceil`: $14.0$），$\omega_{\text{clip}} = 2.5\,\text{rad/s}$。

#### 核心性质证明：Telescoping（首尾相消）防刷分与时间折现加速

忽略速度截断并取理想居中位置 $g_{\text{pos}} = 1$，将第 $t$ 步积分奖励 $r_{\text{prog},t} = \Delta t \cdot R_{\text{prog},t} = w_{\text{prog}}(e_t - e_{t+1})$ 沿 $H$ 步轨迹累加：

1. **当 $\gamma = 1$（无折扣）：绝对无法刷分**
   $$
   \sum_{t=0}^{H-1} w_{\text{prog}}(e_t - e_{t+1}) = w_{\text{prog}}(e_0 - e_1 + e_1 - e_2 + \cdots + e_{H-1} - e_H) = w_{\text{prog}}(e_0 - e_H)
   $$
   如果策略先把方块转歪 $30^\circ$ 再转回 $30^\circ$，双向差分正负严格抵消，总净收益为 $0$，从数学上彻底堵死“来回晃动刷正进度”的漏洞。

2. **当 $0 < \gamma < 1$（实训 $\gamma = 0.99$）：内生时间贴现“逼着越快越好”**
   使用阿贝尔分部求和（Summation by Parts）展开折扣和：
   $$
   \begin{aligned}
   \sum_{t=0}^{H-1} \gamma^t w_{\text{prog}}(e_t - e_{t+1})
   &= w_{\text{prog}} \left( e_0 + \sum_{t=1}^{H-1}(\gamma^t - \gamma^{t-1}) e_t - \gamma^{H-1} e_H \right) \\
   &= w_{\text{prog}} \left( e_0 - \gamma^{H-1} e_H - (1 - \gamma)\sum_{t=1}^{H-1}\gamma^{t-1} e_t \right)
   \end{aligned}
   $$
   上式严格说明：在固定起终点 $(e_0, e_H)$ 下，**$\gamma < 1$ 等价于每一步向未消除的误差 $e_t$ 征收 $(1-\gamma)w_{\text{prog}}$ 的时间罚息**。因此同样减少 $60^\circ$ 误差，第 1 步完成比第 10 步完成获得更高折扣总回报，自动驱动策略沿测地线以物理允许的最大安全角速度直奔目标。

3. **对称截断 $\omega_{\text{clip}} = 2.5\,\text{rad/s}$ 的作用**
   限制单步有效进度速率上限（约 $143^\circ/\text{s}$），避免世界模型在单步内以暴力甩出（高滑移失控区）获取虚假超高进度梯度。

---

### 3.2 姿态对齐势能 `rot_align`

代码位于 `so3_task.py` L235：

$$
R_{\text{align},t} = \left[w_{\text{align}}\left(1 - \frac{e_{t+1}}{\pi}\right) + w_{\text{prec}}\exp\!\left(-\left(\frac{e_{t+1}}{\sigma_{\text{prec}}}\right)^2\right)\right] g_{\text{pos}}
$$

默认：$w_{\text{align}} = 0.5$，$w_{\text{prec}} = 2.0$（`s9_gold` / `s6_ceil` 为 $2.5$），$\sigma_{\text{prec}} = 0.35\,\text{rad} \approx 20.05^\circ$。

- **全局线性项 $w_{\text{align}}(1 - e_{t+1}/\pi)$**：在大角度区间（$e_{t+1} \in [45^\circ, 180^\circ]$）仍提供恒定非零梯度 $-\frac{w_{\text{align}}}{\pi}$。
- **局部高斯精细势阱 $w_{\text{prec}}\exp(-(e_{t+1}/\sigma_{\text{prec}})^2)$**：在误差进入 $\sim 20^\circ$ 后指数抬升梯度与驻留收益（峰值 $w_{\text{prec}} = 2.5/\text{s}$），不仅引导末端精确对齐，还在到达目标后激励策略主动刹车悬停（保持低误差比乱动收益高）。

---

### 3.3 居中存活奖励 `alive_bonus`

代码位于 `so3_task.py` L233：

$$
R_{\text{alive},t} = w_{\text{alive}}\, g_{\text{pos}}\, (1 - \mathbb{I}_{\text{fall}})
$$

默认及实训均为 $w_{\text{alive}} = 0.6$。只要方块停留在手心附近且未发生硬跌落，每步稳定提供正向存活激励。

---

### 3.4 到达与保持奖励 `goal_reach`（含 STE 可微保持计数）

代码位于 `so3_task.py` L237–L247，用于在满足容差 $\tau_{\text{tol}} = 0.25\,\text{rad} \approx 14.32^\circ$ 并保持 $H_{\text{hold}} = 2$ 步后触发目标切换与完成奖金。

1. **软/硬容差指示**：
   $$
   m_{\text{soft}} = \sigma\!\left(\frac{\tau_{\text{tol}} - e_{t+1}}{0.04}\right), \qquad m_{\text{hard}} = \mathbb{I}(e_{t+1} \le \tau_{\text{tol}})
   $$
2. **Straight-Through Estimator (STE) 保持计数更新**：
   $$
   m_{\text{st}} = m_{\text{hard}} + \big(m_{\text{soft}} - \operatorname{sg}(m_{\text{soft}})\big), \qquad h_{t+1} = \min(h_t + 1,\; H_{\text{hold}})\cdot m_{\text{st}}
   $$
   其中 $\operatorname{sg}(\cdot)$ 表示停止梯度（`.detach()`）。前向传播时 $m_{\text{st}} = m_{\text{hard}} \in \{0, 1\}$，保证 $h_{t+1}$ 严格为整数步计数；反向传播时 $\frac{\partial h_{t+1}}{\partial e_{t+1}} = \min(h_t + 1, H_{\text{hold}})\frac{\partial m_{\text{soft}}}{\partial e_{t+1}}$，避免阶跃函数在阈值处梯度为零。
3. **软达标脉冲与速率**：
   $$
   p_{\text{reach}} = m_{\text{soft}} \cdot \sigma\!\left(\frac{h_{t+1} - H_{\text{hold}} + 0.5}{0.35}\right) \cdot \mathbb{I}(h_t < H_{\text{hold}})
   $$
   $$
   R_{\text{reach},t} = w_{\text{reach}}\, m_{\text{soft}} + \frac{w_{\text{complete}}}{\Delta t}\, p_{\text{reach}}
   $$
   - 除以 $\Delta t$ 是因为外层总奖励要再乘以 $\Delta t$，使得达标瞬间的单步积分奖金 $\Delta t \cdot \frac{w_{\text{complete}}}{\Delta t} = w_{\text{complete}}$（`s9_gold`: $5.5$；`s6_ceil`: $6.0$）保持与仿真步长无关的恒定绝对值。
   - 当硬完成条件 $\big(h_{t+1} \ge H_{\text{hold}} - 10^{-4}\big) \land \big(e_{t+1} \le \tau_{\text{tol}}\big)$ 满足时，在真实环境与想象展开中均立即重采样下一个 $\mathrm{SO}(3)$ 目标（`train_so3_supermimic.py` L752–L770, L1248–L1260）。

---

## 4. 任务动力学与正则化惩罚（7 项）

本节 7 项对应 `SO3Task.reward_rates`（`so3_task.py` L249–L280）中的负向惩罚率 $P_{\text{task},t}$，实训时 $p_s = 1.0$。

### 4.1 正交空转惩罚 `ortho_spin`

代码位于 `so3_task.py` L250–L256：

1. **目标最短测地线单位轴**：
   $$
   \mathbf{r}_g = \mathrm{Log}(\mathbf{q}_g \otimes \mathbf{q}_t^*), \qquad \hat{\mathbf{u}}_g = \frac{\mathbf{r}_g}{\sqrt{\|\mathbf{r}_g\|_2^2 + 10^{-8}}}
   $$
2. **实际单步角速度向量及正交分解**：
   $$
   \boldsymbol{\omega}_{\text{step}} = \frac{1}{\Delta t}\mathrm{Log}(\mathbf{q}_{t+1} \otimes \mathbf{q}_t^*), \qquad \boldsymbol{\omega}_\parallel = (\boldsymbol{\omega}_{\text{step}} \cdot \hat{\mathbf{u}}_g)\,\hat{\mathbf{u}}_g
   $$
   $$
   \omega_\perp = \min\!\left(\sqrt{\|\boldsymbol{\omega}_{\text{step}} - \boldsymbol{\omega}_\parallel\|_2^2 + 10^{-8}},\; 4.0\right)
   $$
3. **远距门控与惩罚率**：
   $$
   g_{\text{far}} = \sigma\!\left(\frac{e_t - 0.12}{0.04}\right), \qquad P_{\text{ortho},t} = w_{\text{ortho}}\, p_s\, g_{\text{far}}\, \omega_\perp
   $$
   默认及实训参数：$w_{\text{ortho}} = -0.35$。
   - **物理意义**：在远离目标（$e_t \gg 0.12\,\text{rad} \approx 6.9^\circ$）时，任何垂直于目标最短测地轴 $\hat{\mathbf{u}}_g$ 的无效绕轴旋转 $\omega_\perp$ 都会受到线性惩罚；而在接近对齐时（$e_t < 6.9^\circ$），由于目标轴方向对微扰高度敏感，门控 $g_{\text{far}} \to 0$ 自动关闭该惩罚以免干扰悬停微调。

---

### 4.2 手心锚点位置漂移惩罚 `pos_drift`

代码位于 `so3_task.py` L261：

$$
P_{\text{drift},t} = -w_{\text{pos\_drift}}\, p_s\, \max\!\left(d_{\text{pos}} - d_{\text{free}},\, 0\right)^2
$$

允许半径 $d_{\text{free}}$ 默认 $0.015\,\text{m}$（`s9_gold`/`s6_ceil` 收紧至 $0.01\,\text{m}$ = $1\,\text{cm}$），权重由默认 $120.0$ 提高至 $350.0$（`s9_gold`）/ $340.0$（`s6_ceil`），强力锁定方块在手心区域内原位旋转。

---

### 4.3 物体世界系线速度惩罚 `object_linvel_penalty`

代码位于 `so3_task.py` L262：

$$
P_{\text{linvel},t} = w_{\text{linvel}}\, p_s\, \|v_{t+1}^w\|_1 = w_{\text{linvel}}\, p_s \sum_{k \in \{x,y,z\}} |v_{t+1,k}^w|
$$

默认与实训参数：$w_{\text{linvel}} = -0.3$。抑制整块物体的平动弹跳与抛飞。

---

### 4.4 关节姿态偏离惩罚 `pose_diff_penalty`

代码位于 `so3_task.py` L259, L263：

$$
P_{\text{pose},t} = w_{\text{pose}}\, p_s \sum_{j=1}^{n_j} \max\!\left(|q_{t+1,j} - q_{\text{reset},j}| - \delta_{\text{pose}},\, 0\right)^2
$$

参数：$w_{\text{pose}} = -0.15$，容差死区 $\delta_{\text{pose}} = 0.35\,\text{rad} \approx 20.05^\circ$（相对于本回合重置时的安全抓取姿态 $q_{\text{reset}}$）。防止手指出离常规步态姿态发生怪异扭曲。

---

### 4.5 力矩平方与机械功率惩罚 `torque_work`

代码位于 `gear_yaw.py` L32, L77–L88 与 `so3_task.py` L264, L316–L327。

在实训中均采用精确解析伺服模型（`--torque analytic`），计入已标定的硬件编码器零偏 $b_{\text{enc}} \in \mathbb{R}^{n_j}$ 得到的物理指令 $u_{\text{phys}} = u_{t+1} - b_{\text{enc}}$，伺服输出力矩与惩罚率为：

$$
\tau_j = \operatorname{clip}\!\Big(k_{p,j}\,\operatorname{clip}(u_{\text{phys},j} - q_{t+1,j},\; -0.15,\; 0.15) - k_{d,j}\,\dot{q}_{t+1,j},\; -\tau_{\text{lim},j},\; \tau_{\text{lim},j}\Big)
$$

$$
P_{\tau w,t} = p_s \left(-0.1 \sum_{j=1}^{n_j} \tau_j^2 - 0.05 \left(\sum_{j=1}^{n_j} \tau_j \dot{q}_{t+1,j}\right)^2 \right)
$$

其中 $\tau_{\text{lim},j}$ 为当前环境下经域随机化后的执行器力矩上限，`W_TORQUE = -0.1`、`W_WORK = -0.05`、`LEAD_CLAMP = 0.15`。同时在辅助选项 `--torque learned` 下，该项由世界模型内置的 2 层 MLP 辅助头 $\text{aux}(u_{t+1} - q_{t+1}, \dot{q}_{t+1}, c) \cdot \sigma_{\text{aux}}$ 预测提供（以真实仿真的力矩与功率惩罚率做回归监督）。

---

### 4.6 硬跌落惩罚 `object_fallen`

代码位于 `so3_task.py` L265：

$$
P_{\text{fall},t} = w_{\text{fall}}\, \mathbb{I}_{\text{fall}}
$$

默认值 $w_{\text{fall}} = -15.0$，二阶段精调中大幅加严至 $-55.0$（`s9_gold`）/ $-50.0$（`s6_ceil`）。

---

### 4.7 动作变化率平滑惩罚 `action_rate`

代码位于 `so3_task.py` L279–L280：

$$
P_{\Delta a,t} = w_{\text{act\_rate}}\, p_s\, \frac{1}{n_j} \|a_t - a_{t-1}\|_2^2
$$

默认 $w_{\text{act\_rate}} = -0.01$，`s9_gold` 设为 $-0.08$，`s6_ceil` 设为 $-0.05$。直接抑制高频舵机指令抖振，保护真机减速器与连杆。

---

## 5. 硬件安全势垒与世界模型软掉落（7 项，想象展开专属）

为了保证策略可安全部署至真机且无关节超矩/自碰撞/限位冲击，训练阶段在可微世界模型想象展开（`train_so3_supermimic.py` L1171–L1240）中叠加了 6 项**硬件安全势垒**与 1 项**世界模型软掉落惩罚**。

首先定义随模型更新步数 $k$ 线性爬坡的安全权重缩放因子 $\alpha_{\text{safe}}$（`train_so3_supermimic.py` L1135–L1137）：

$$
\alpha_{\text{safe}}(k) = \alpha_0 + (1 - \alpha_0)\min\!\left(1,\; \frac{\max(0,\, k - K_{\text{wm}} - K_{\text{cw}})}{K_{\text{ramp}}}\right)
$$

（在二阶段精调 `s9_gold` 与 `s6_ceil` 中均直接从 $\alpha_0 = 1.0, K_{\text{ramp}} = 1$ 全额开启，即 $\alpha_{\text{safe}} \equiv 1.0$）。

此外，为了避免饱和钳位后梯度消失，**安全势垒一律使用未截断的原始 PD 需求力矩**（`finetune_safety.py` L293）：

$$
\tilde{\tau}_j(q, \dot{q}) = k_{p,j}(u_{\text{phys},j} - q_j) - k_{d,j}\dot{q}_j
$$

并记步中线性插值状态为 $\bar{q} = \frac{1}{2}(q_t + q_{t+1})$、$\bar{\dot{q}} = \frac{1}{2}(\dot{q}_t + \dot{q}_{t+1})$。

---

### 5.1 持续力矩预算惩罚 `effort_budget`

代码位于 `finetune_safety.py` L291–L295，`train_so3_supermimic.py` L1174–L1179。

相对域随机化上限 $\tau_{\text{lim},j}$ 的归一化力矩需求 $\rho_j(q, \dot{q}) = |\tilde{\tau}_j(q, \dot{q})| / \tau_{\text{lim},j}$：

$$
C_{\text{eff}}(q, \dot{q}) = \sum_{j=1}^{n_j} \max\!\left(\rho_j(q, \dot{q}) - B_{\text{eff}},\; 0\right)^2
$$

$$
P_{\text{eff},t} = -w_{\text{eff}}\, \alpha_{\text{safe}}\, \max\!\Big(C_{\text{eff}}(q_t, \dot{q}_t),\; C_{\text{eff}}(q_{t+1}, \dot{q}_{t+1})\Big)
$$

其中 `s9_gold`: $w_{\text{eff}}=5.0, B_{\text{eff}}=0.32$；`s6_ceil`: $w_{\text{eff}}=2.0, B_{\text{eff}}=0.35$。

---

### 5.2 峰值力矩势垒 `effort_peak`（步首/步中/步尾三点峰值）

代码位于 `finetune_safety.py` L298–L305，`train_so3_supermimic.py` L1180–L1189。

定义超限量 $x_j = \max(\rho_j(q, \dot{q}) - B_{\text{peak}}, 0)$，核部 $c_j = \min(x_j, 0.5)$，线性尾部 $t_j = \max(x_j - 0.5, 0)$：

$$
C_{\text{peak}}(q, \dot{q}) = \sum_{j=1}^{n_j} \left(c_j^2 + 4c_j^3 + 4t_j\right)
$$

$$
P_{\text{peak},t} = -w_{\text{peak}}\, \alpha_{\text{safe}}\, \max\!\Big(C_{\text{peak}}(q_t, \dot{q}_t),\; C_{\text{peak}}(\bar{q}, \bar{\dot{q}}),\; C_{\text{peak}}(q_{t+1}, \dot{q}_{t+1})\Big)
$$

- 在分段点 $x_j = 0.5$ 处，$\frac{d}{dx}(x^2+4x^3)\big|_{0.5} = 2(0.5) + 12(0.25) = 4$，与线性尾 $4t_j$ 的斜率严格匹配，满足 **$C^1$ 一阶连续可微**，既在微超限处形成陡峭三次方墙，又在极端过载时保持梯度有界不爆炸。
- `s9_gold` 采用严格低预算高压制（$w_{\text{peak}} = 140.0, B_{\text{peak}} = 0.36$）；`s6_ceil` 放宽至 $w_{\text{peak}} = 45.0, B_{\text{peak}} = 0.48$。

---

### 5.3 额定上限力矩天花板 `torque_ceil`（含 2 倍最大单关节惩罚）

代码位于 `train_so3_supermimic.py` L1190–L1213。

针对固定真机额定力矩上限 $\tau_{\text{nom},j}$（不受单环境 DR `0.7~1.0` 缩放的影响，反映真实物理电机额定峰值）定义归一化需求比 $\eta_j(q, \dot{q}) = |\tilde{\tau}_j(q, \dot{q})| / \tau_{\text{nom},j}$ 与超限 $o_j = \max(\eta_j - B_{\text{ceil}}, 0)$。

构造在 $o = 0.25$ 处同样满足 **$C^1$ 连续**的光滑二次-线性函数：

$$
\phi(o) = \min(o,\; 0.25)^2 + 0.50\,\max(o - 0.25,\; 0)
$$

（在 $o=0.25$ 处左右导数均为 $0.50$）。单状态天花板代价为所有关节之和再加上**单步最大超限关节的两倍权重**：

$$
C_{\text{ceil}}(q, \dot{q}) = \sum_{j=1}^{n_j} \phi(o_j) + 2.0\,\phi\!\left(\max_{1 \le j \le n_j} o_j\right)
$$

同样对步首 $(q_t,\dot{q}_t)$、步中 $(\bar{q},\bar{\dot{q}})$、步尾 $(q_{t+1},\dot{q}_{t+1})$ 三点取最大：

$$
P_{\text{ceil},t} = -w_{\text{ceil}}\, \alpha_{\text{safe}}\, \max\!\Big(C_{\text{ceil}}(q_t, \dot{q}_t),\; C_{\text{ceil}}(\bar{q}, \bar{\dot{q}}),\; C_{\text{ceil}}(q_{t+1}, \dot{q}_{t+1})\Big)
$$

该设计专门抑制“整手平均力矩很低，但某 1 个手指关节瞬时飙升到接近 $100\%$ 额定力矩（Top-1 joint peak）”的现象：
- `s9_gold`（$w_{\text{ceil}}=900.0, B_{\text{ceil}}=0.50$）把 36 秒验证中的 Top-1 稳态峰值牢牢压在 **$0.601$ 额定上限**；
- `s6_ceil`（$w_{\text{ceil}}=600.0, B_{\text{ceil}}=0.56$）允许更高瞬态爆发，对应 Top-1 稳态峰值为 **$0.958$ 额定上限**。

---

### 5.4 拇指-掌心可微间隙势垒 `thumb_palm_clearance`

代码位于 `finetune_safety.py` L98–L157, L308–L312，`train_so3_supermimic.py` L1214–L1216。

离线阶段在 MuJoCo 中对拇指近端 3 个铰链关节空间以步长 $0.025\,\text{rad}$ 网格采样拇指碰撞体到掌心碰撞体的精确几何距离（`mj_geomDistance`），在线训练时通过 PyTorch `F.grid_sample` 三线性插值得到光滑可微的间隙函数 $g_{\text{tp}}(q)$（m）。取步中与步尾最小间隙并计算相对于安全边距 $m_{\text{tp}}$ 的侵入比 $\xi$：

$$
g_{\min} = \min\!\big(g_{\text{tp}}(\bar{q}),\; g_{\text{tp}}(q_{t+1})\big), \qquad \xi = \max\!\left(\frac{m_{\text{tp}} - g_{\min}}{m_{\text{tp}}},\; 0\right)
$$

$$
C_{\text{tp}} = \begin{cases} \xi^2, & \xi \le 1 \\ 2\xi - 1, & \xi > 1 \end{cases}, \qquad P_{\text{tp},t} = -w_{\text{tp}}\, \alpha_{\text{safe}}\, C_{\text{tp}}
$$

在 $\xi = 1$（刚好接触，$g_{\min}=0$）处左右导数均为 $2$，深穿透时保持恒定线性梯度防止梯度爆炸。实训参数：`s9_gold` 为 $w_{\text{tp}}=2.8, m_{\text{tp}}=3.0\,\text{mm}$；`s6_ceil` 为 $w_{\text{tp}}=2.2, m_{\text{tp}}=2.8\,\text{mm}$。

---

### 5.5 关节软限位缓冲区 `joint_limit_margin`

代码位于 `train_so3_supermimic.py` L1217–L1222。

在计入标定零偏后的编码器坐标系角 $q_{\text{lim}} = q_{t+1} + b_{\text{enc}}$ 下，计算各关节距软件限位 $[q_j^{\text{lo}}, q_j^{\text{hi}}]$ 的最小裕度 $d_{\text{lim},j} = \min(q_{\text{lim},j} - q_j^{\text{lo}},\, q_j^{\text{hi}} - q_{\text{lim},j})$：

$$
P_{\text{lim},t} = -w_{\text{lim}}\, \alpha_{\text{safe}} \sum_{j=1}^{n_j} \max\!\left(\frac{m_{\text{lim}} - d_{\text{lim},j}}{m_{\text{lim}}},\; 0\right)^2
$$

其中缓冲宽度 $m_{\text{lim}} = \text{rad}(2.2^\circ)$，`s9_gold` 权重为 $0.45$，`s6_ceil` 为 $0.35$。

---

### 5.6 学习型自碰撞风险势垒 `self_contact`

代码位于 `train_so3_supermimic.py` L524–L536, L629–L634, L1018–L1022, L1223–L1225。

在真实环境中，`OperatingSafetyMonitor` 在每个物理子步监测全手连杆自碰撞标志，记录该控制步内发生自碰撞的子步比例 $y_{\text{sc}} \in [0, 1]$。世界模型旁挂一个可微 2 层 MLP 风险头 $f_{\text{sc}}$（由二元交叉熵损失监督训练），输出单步自碰撞风险概率 $\hat{p}_{\text{sc}}$：

$$
\hat{p}_{\text{sc}} = \sigma\!\Big(f_{\text{sc}}\big(q_t,\, q_{t+1},\, \dot{q}_{t+1},\, u_{t+1}\big)\Big) \in (0, 1), \qquad P_{\text{sc},t} = -w_{\text{sc}}\, \alpha_{\text{safe}}\, \hat{p}_{\text{sc}}
$$

`s9_gold` 权重高达 $450.0$，`s6_ceil` 为 $320.0$，实测使双策略在长期评估中的自碰撞率稳定压低至 $0$。

---

### 5.7 世界模型软掉落概率惩罚 `term_drop`

代码位于 `train_so3_supermimic.py` L1008–L1011, L1237–L1240。

世界模型的终结头（`wm.term`）预测当前展开步触发环境终止（掉方块等 `done == 1`）的概率 $p_t = \sigma(\text{logit}_{\text{term}}(s_{t+1})) \in (0, 1)$：

$$
P_{\text{term},t} = -w_{\text{term}}\, p_t
$$

> [!IMPORTANT]
> **为什么有“双保险”防掉落机制？**
> `term_drop` **不乘以** $\alpha_{\text{safe}}$，始终以全权重生效（`s9_gold`: $380.0$，`s6_ceil`: $300.0$）。与此同时，$p_t$ 还直接缩减累计存活概率 $S_{t+1} = S_t(1-p_t)$，使策略同时承担**当步大额负分惩罚**与**丢失后续所有未来折现收益与 Critic 终值**的双重代价。

---

## 6. 想象展开 BPTT 目标与 Critic $\mathrm{TD}(\lambda)$ 优化闭环

### 6.1 Actor 目标函数（全可微 BPTT）

代码位于 `train_so3_supermimic.py` L1138–L1272。

在 $H = 16$ 步世界模型想象展开中，初始存活概率 $S_0 = 1$，每步递推：

$$
S_{t+1} = S_t\,(1 - p_t)
$$

若展开期间到达当前目标（`completed_hard` 为真），立即从无梯度采样器抽取下一个 $\mathrm{SO}(3)$ 目标姿态并清零保持计数器 $h$，从而使单段 $0.80\,\text{s}$ 轨迹可以无缝跨越目标切换。Actor 的完整优化目标为**存活加权折扣回报加上终点 Critic 价值Bootstrapping**：

$$
J(\theta) = \mathbb{E}\!\left[\sum_{t=0}^{H-1} \gamma^t S_t\, r_t + \gamma^H S_H\, V_\phi(x_H)\right], \qquad \mathcal{L}_\pi(\theta) = -J(\theta)
$$

其中 $x_t$ 为包含当前状态、误差四元数、`rot6d`、李代数差 $\mathrm{Log}(\Delta\mathbf{q})$、保持进度与环境物理上下文 $c$ 的 Critic 特权特征向量（`so3_critic_features`，`so3_task.py` L283–L314）。

### 6.2 Critic $\mathrm{TD}(\lambda)$ 回归目标

代码位于 `train_so3_supermimic.py` L1292–L1314。

价值网络 $V_\phi$ 不参与 Actor 反向图，基于当前展开轨迹按逆向递推（Backward Recursion）计算 $\mathrm{TD}(\lambda)$ 回报目标（其中环境继续概率为 $1 - p_t$）：

$$
G_H^\lambda = V_\phi(x_H), \qquad G_t^\lambda = r_t + \gamma(1 - p_t)\Big[(1-\lambda)V_\phi(x_{t+1}) + \lambda G_{t+1}^\lambda\Big]
$$

为防止异常外推干扰值函数训练，先依据任务理论最大步奖励 $r_{\max}$（`so3_task.py` L197–L206）对目标值进行对称截断：

$$
r_{\max} = 1.5\,\Delta t \left(w_{\text{alive}} + w_{\text{align}} + w_{\text{prog}}\,\omega_{\text{clip}} + w_{\text{prec}} + w_{\text{reach}} + \frac{w_{\text{complete}}}{\Delta t}\right)
$$

$$
T_t = \operatorname{clip}\!\left(G_t^\lambda,\; -\frac{r_{\max}}{1 - \gamma},\; \frac{r_{\max}}{1 - \gamma}\right), \qquad \mathcal{L}_V(\phi) = \mathbb{E}\!\left[\big(V_\phi(x_t) - \operatorname{sg}(T_t)\big)^2\right]
$$

---

## 7. 全部 18 项奖励/惩罚实训参数对照表

下表对比 `train_so3_supermimic.py` 代码默认值与两个核心代表策略在二阶段精调中的实际参数（源自 [s9_gold/args.json](file:///home/shuyang/revo3_yaw_fresh/experiments/so3_optb_supermimic/runs/so3_optb_fast_s9_gold_20261130/train_01/args.json) 与 [s6_ceil/args.json](file:///home/shuyang/revo3_yaw_fresh/experiments/so3_optb_supermimic/runs/so3_optb_fast_s6_ceil_20261130/train_01/args.json)）：

| 类别 | 奖励/惩罚项 | 关键参数名 | 代码默认 | `s9_gold` (安全最优) | `s6_ceil` (高机动) | 核心功能与物理意义 |
| :--- | :--- | :--- | :---: | :---: | :---: | :--- |
| **正向** | `rot_progress` | `w_prog` / `omega_clip` | `8.0` / `2.5` | **`15.0`** / `2.5` | **`14.0`** / `2.5` | 双向测地线进度，Telescoping 防刷分，$\gamma<1$ 促高速 |
| **正向** | `rot_align` | `w_align` / `w_prec` / `prec_scale` | `0.5` / `2.0` / `0.35` | `0.5` / **`2.5`** / `0.35` | `0.5` / **`2.5`** / `0.35` | 全局线性引导 + 局部 $20^\circ$ 高斯精细停稳势阱 |
| **正向** | `alive_bonus` | `w_alive` | `0.6` | `0.6` | `0.6` | 手心居中未跌落基础存活率 |
| **正向** | `goal_reach` | `w_reach` / `w_complete` / `goal_tol_rad` | `2.0` / `3.0` / `0.25` | **`3.0`** / **`5.5`** / `0.25` | **`3.0`** / **`6.0`** / `0.25` | STE 可微到达保持奖金（达标切目标） |
| **正则** | `ortho_spin` | `w_ortho` | `-0.35` | `-0.35` | `-0.35` | 惩罚远离目标时的正交轴无效空转 |
| **正则** | `pos_drift` | `w_pos_drift` / `pos_free_m` | `120.0` / `0.015` | **`350.0`** / **`0.01`** | **`340.0`** / **`0.01`** | 锚点 $1\,\text{cm}$ 死区外二次惩罚，防止手边甩动 |
| **正则** | `object_linvel_penalty` | `w_linvel` | `-0.3` | `-0.3` | `-0.3` | 抑制方块世界系 $L_1$ 平动速度 |
| **正则** | `pose_diff_penalty` | `w_pose` / `pose_tol` | `-0.15` / `0.35` | `-0.15` / `0.35` | `-0.15` / `0.35` | 限制关节偏离重置抓握姿态 $>20^\circ$ |
| **正则** | `torque_work` | `W_TORQUE` / `W_WORK` | `-0.1` / `-0.05` | `-0.1` / `-0.05` | `-0.1` / `-0.05` | 抑制全手力矩平方与瞬时机械功率平方 |
| **正则** | `object_fallen` | `w_fall` | `-15.0` | **`-55.0`** | **`-50.0`** | 硬跌落（$z<0.2\,\text{m}$ 或漂移 $>8\,\text{cm}$）重罚 |
| **正则** | `action_rate` | `w_act_rate` | `-0.01` | **`-0.08`** | **`-0.05`** | 抑制动作高频跳变与舵机抖振 |
| **安全** | `effort_budget` | `effort_weight` / `effort_budget` | `3.2` / `0.32` | **`5.0`** / `0.32` | **`2.0`** / **`0.35`** | 步首/尾相对 DR 上限的持续力矩超额抑制 |
| **安全** | `effort_peak` | `effort_peak_weight` / `budget` | `45.0` / `0.48` | **`140.0`** / **`0.36`** | `45.0` / `0.48` | 步首/中/尾三点 $C^1$ 三次方峰值力矩墙 |
| **安全** | `torque_ceil` | `torque_ceil_weight` / `budget` | `0.0` / `0.56` | **`900.0`** / **`0.50`** | **`600.0`** / `0.56` | 相对固定硬件额定上限 + $2\times$ 最大单关节天花板墙 |
| **安全** | `thumb_palm_clearance` | `thumb_clearance_weight` / `mm` | `0.50` / `1.5` | **`2.8`** / **`3.0`** | **`2.2`** / **`2.8`** | 拇指-掌心网格插值距离防挤压势垒 |
| **安全** | `joint_limit_margin` | `joint_margin_weight` / `deg` | `0.18` / `2.2` | **`0.45`** / `2.2` | **`0.35`** / `2.2` | 编码器视角距软件限位 $2.2^\circ$ 内平滑缓冲 |
| **安全** | `self_contact` | `self_contact_weight` | `22.0` | **`450.0`** | **`320.0`** | 物理子步监测头监督的连杆自碰撞概率惩罚 |
| **安全** | `term_drop` | `term_drop_penalty` | `80.0` | **`380.0`** | **`300.0`** | 世界模型预测软掉落概率惩罚（无斜坡衰减） |

### 设计直觉总结：`s9_gold` 与 `s6_ceil` 的权衡规律

1. **驱动与收敛**：`rot_progress`（Telescoping）+ $\gamma=0.99$ 负责让方块以最快速度走最短球面测地线；`rot_align` 的双尺度结构确保大角有拉扯、近目标能高精停稳；`goal_reach` + STE 让“保持并切换目标”全路径可微。
2. **真机可迁移边界**：所有硬件物理约束（力矩峰值、单关节额定天花板、拇指掌心防夹、自碰撞、限位、平滑度、软掉落）全部在想象轨迹上与任务奖励共同参与 **端到端梯度反向传播（BPTT）**。
3. **风格差异来源**：`s9_gold` 凭借更严格的 `effort_peak_budget = 0.36`（权重 140）、`torque_ceil_budget = 0.50`（权重 900）、`self_contact_weight = 450` 与 `w_act_rate = -0.08`，牺牲少许极速换取了稳态最高仅 $60\%$ 额定力矩的真机安全余量；`s6_ceil` 则适当放松三项力矩阈值与权重并提高 `w_complete = 6.0`，换取更高的瞬态翻折机动性。
