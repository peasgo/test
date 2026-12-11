# Revo3 视觉 SuperMimic 当前卡点与根因诊断报告

> 后续复核记录更新了旧基线，并用相同实测动作分别检查真实观测解码、世界模型盲推和策略执行。原文的 GRU 锁定、Critic 梯度截断和模型容量判断须结合对照实验解读。 [复核与实验](visual-supermimic-review-implementation-20261206.md)

整理于 2026-12-06（UTC+8）。本报告基于 [visual-supermimic-handoff-20261206.md](visual-supermimic-handoff-20261206.md) 交接文档、源码核查、检查点权重实测，以及交接暂停后刚产出的 `strict_contact_geometry` 大样本验证结果编写。

---

## 一、一页核心结论与最新进展同步

1. **当前性能现状**：在固定 24 物体、`train` split、随机 SO(3) 目标（25°–55°）、6 秒闭环、误差 $< 0.25\text{ rad}$（14.3°）连续保持 2 步的严格口径下，当前严格谱系（image-only lineage）代表策略 [fresh_incumbent/report.json](../runs/own_visual_goal80_20261205/public_direct/strict_online_replicated_actions_control/fresh_incumbent/report.json) 成功率为 **3.91%（30/768）**，最新随机候选回放对照 [fresh/report.json](../runs/own_visual_goal80_20261205/public_direct/strict_online_replicated_actions_control/fresh/report.json) 为 **3.26%（25/768）**，距离 **80%** 验收线差距巨大。
2. **交接后最新实验结果（15:38–15:39，Angular Impulse 分支）**：交接文档暂停时正在运行的大样本采集与离线拟合（266 训练抓握 / 135 留出抓握）已产出结果，**未能打破瓶颈**：
   - [held_impulse.json](../runs/own_visual_goal80_20261205/public_direct/strict_contact_geometry/impulse_fit/contact_impulse/held_impulse.json)：即使角冲量标签在物理子步内与真实角速度变化高度对齐（训练集 `1157/1157`、留出集 `487/487` 同向，平均余弦 `0.993`），在留出抓握上世界模型预测出的角冲量方向仍然接近随机猜测——第 1 步 `272/560`（**48.6%**，$R^2 = -0.0077$），第 4 步 `448/876`（**51.1%**，$R^2 = -0.0970$）。
   - [contact_impulse/held_choices.json](../runs/own_visual_goal80_20261205/public_direct/strict_contact_geometry/impulse_fit/contact_impulse/held_choices.json) vs [control/held_choices.json](../runs/own_visual_goal80_20261205/public_direct/strict_contact_geometry/impulse_fit/control/held_choices.json)（`20_replication`）：加入角冲量监督后，`model_actor_training_objective` 选动作把第 20 步目标误差减少 **0.724°**，与无角冲量对照组（**0.724°**）完全持平；而真实奖励 `true_shaped_reward` 可减少 **3.000°**。
   - [context_probe.json](../runs/own_visual_goal80_20261205/public_direct/strict_contact_geometry/panel/context_probe.json)：从公开循环隐状态 `z_t`（`public_recurrent`）线性读出接触状态时，接触判别 `contact_f1 = 0.695`，但有效力臂 RMSE 高达 **23.21 mm**（接近半个方块边长），接触力 RMSE 为 **7.31 N**，接触力矩相对常数的误差缩减为 **−0.0043**（完全读不出力矩方向与大小）。甚至连直接输入仿真特权状态 + 接触几何的简单线性交互回归（`measured_context_and_contact`），在第 4/8/20 步的 $R^2$ 也只有 `-0.073 / -0.044 / +0.006`。
3. **总判断**：**当前 3%–4% 的根本原因，不是“Stage 2 缺了某一个物理监督标签”**，而是整套实现存在**表征锁死、世界模型/解码器严重欠容量、损失尺度淹没旋转信号、Stage 3 训练期用带偏估计充当奖励目标、Critic 失效，以及训练规模与 Replay 比可行基准小 1–2 个数量级**等五大结构性卡点。在不改这些结构问题的前提下继续往 Stage 2 堆辅助 loss，大概率仍会停留在 3%–5%。

---

## 二、先澄清“GPU 训练 vs CPU 存 Replay”的问题

### 1. 在线主训练已在 GPU 上运行，且必须继续全部用 GPU

在线三阶段主入口 [train.py](../image_goal_latent/train.py) 目前已经是在物理 GPU（RTX 4090 24 GB，GPU 6）上运行：MuJoCo Warp 物理仿真、D405 图像渲染、Encoder/GRU、Latent WM、Shared Decoder、Critic 更新和 20 步 BPTT 全部在 CUDA 上计算。**绝不能把训练放到 CPU 上跑**。

### 2. 代码里真正卡住吞吐与规模的两个存储/计算错位

| 问题点 | 源码位置 | 当前行为 | 实际后果 |
| --- | --- | --- | --- |
| **`SequenceReplay` 全部占在 GPU 显存里，且每步重复存静态目标图** | [learning.py#L18-L29](../image_goal_latent/learning.py#L18-L29), [train.py#L332-L334](../image_goal_latent/train.py#L332-L334), [train.py#L547](../image_goal_latent/train.py#L547) | `Replay` 用 `x.new_empty` 开在 CUDA 上；每个 tick 都把整局不变的 `goal_image` 和 `other_goal_image` 复制存一遍（加上当前帧 `image`，单环境单步光图像就占约 `144 KB`） | `256 × 112 = 28,672` 步就要占用约 **4.1 GB 显存**；显存限制直接把 `envs` 卡死在 `112`、`Replay` 卡死在 `256` 步（2.87 万帧，每 ~42 轮就被完全覆盖）。而本机实际拥有 **1.0 TiB 主机内存（空闲可用 775 GiB）** 未被利用！ |
| **离线 Stage 2 拟合与探针脚本实际跑在 CPU 上** | [fit_action_library_response.py#L100-L189](../runs/own_visual_goal80_20261205/fit_action_library_response.py#L100-L189) | 显式设置 `map_location="cpu"` 和 `torch.set_num_threads(4)`，`batch=6`，仅跑 `200–220` updates | 离线实验吞吐极低、批次过小，只能做小样本试跑，无法支撑大规模 Stage 2 动力学拟合。 |

> [!IMPORTANT]
> 正确的软硬件分工是：**计算 100% 在 GPU，Replay 存储放到 CPU Pinned RAM（每局只存一次 `goal_image`）**——这正是同仓库能跑通单方块 SuperMimic（[train_multiobj_supermimic.py#L1004](../../so3_rgb_supermimic/multiobj/train_multiobj_supermimic.py#L1004) `--replay-device cpu`）的标准做法。

---

## 三、五大核心卡点深度诊断

### 卡点 1：隐空间被结构性锁死 + 世界模型严重欠容量 + 损失尺度淹没短步旋转信号（最致命）

#### 1.1 GRU 前 192 维（75% 容量）被锁死成无记忆透传，物理状态被挤在 64 维里

在 [transfer_policy.py#L42-L54](../image_goal_latent/transfer_policy.py#L42-L54) 中，`TransferredEncoder` 将 `256` 维 `GRUCell(192+63, 256)` 的前 `192` 维做了如下初始化：
- `weight_ih[512:704, :192] = 0.15 * I`（候选状态新输入只做单帧视觉对角透传）；
- `bias_ih[256:448] = -3.0`（更新门 `sigmoid(-3.0) ≈ 0.047`，即接近**完全不保留历史隐状态**）。

实测检查当前严格基线权重 [models_00280.pt](../runs/own_visual_goal80_20261205/public_direct/strict_online_early_goal_gap_early_gap_280/models_00280.pt) 证实，跑完整个谱系后这 192 维依然几乎完全冻结在初始化状态：
- 更新门偏置 `bias_ih[256:448]`：均值 **`-2.968`**（范围 `-3.040 ~ -2.928`）；
- 新输入对角线 `weight_ih[512:704, :192]`：对角均值 **`0.1487`**，非对角 RMS 仅 **`0.0039`**。

原因在于：[settings.json](../runs/own_visual_goal80_20261205/public_direct/strict_online_early_goal_gap_early_gap_280/settings.json#L51-L58) 把 `vision_lr` 设为 `2e-6`、`memory_lr` 设为 `5e-5`，同时把 `latent_mse_weight` 拉到 **`1.0`**，并在 [learning.py#L496-L502](../image_goal_latent/learning.py#L496-L502) 叠加了前 192 维余弦锁定 `visual_alignment`（权重 `0.05`）。结果：
- 256 维中的 **192 维** 被迫当成“单帧高噪 CNN 特征预测器”，既不能记历史，也不能编码手指/接触动力学；
- 仅剩的 **64 维**（`z[192:256]`）要同时压缩：21 维关节位置 `q`、21 维关节速度 `qd`、21 维伺服命令与零偏 `cmd/bias`、物体位置/线速度/角速度/6D 姿态、24 种物体的几何形状与惯量、随机摩擦/kp/kd/延迟、以及多指接触几何。这在信息容量上根本不可能。

**直接铁证**：在 [reanchor_incumbent.json](../runs/own_visual_goal80_20261205/public_direct/strict_contact_probe900/reanchor_incumbent.json#L19-L294) 的分拆诊断中，即使**完全不用世界模型盲推**（`reencoded`：每一步直接把真实图像和真实本体送进 Encoder+GRU 再用共享解码器读出）：
- 第 1 步 `joint_position` 动作差异解释率 $R^2 = \mathbf{-37.78}$；
- 第 4 步 `object_angular_velocity` 动作差异真实 RMS 为 `0.848 rad/s`，`reencoded` 解码仅 **`0.0367 rad/s`**（`projected_response_fraction = 0.00177`，**99.8% 的转动响应信号在 Encoder+GRU+Decoder 这一步就已经丢光**）；
- 第 20 步盲推 `imagined` 的 `object_rotation` 差异真实 RMS 为 `0.319 rad`（约 18.3°），模型仅预测出 **`0.0265 rad`**（约 1.5°），`projected_response_fraction = -0.0128`。

#### 1.2 世界模型与共享解码器严重欠容量 + `0.15 * tanh` 硬限幅

对比 [learning.py#L204-L272](../image_goal_latent/learning.py#L204-L272) 与同仓库已跑通的单方块 S9 SuperMimic（[model.py#L105-L181](../../yaw_upstream_v10/upstream_src/in_hand_rotation_mjlab/world_model/model.py#L105-L181)、[args.json](../../so3_optb_supermimic/runs/so3_optb_fast_s9_gold_20261130/train_01/args.json#L20)）：

| 维度 | 能训通的单方块 S9 SuperMimic | 当前 24 物体纯隐空间 `LatentWorld` |
| --- | --- | --- |
| **任务对象** | 1 个固定方块 + 特权物理状态 + `ctx` | 24 种异形物体 + 全 DR + 仅公共隐状态 `(z_t, a_t)` |
| **动力学网络结构** | **3 隐层 `1024 × 1024 × 1024`** + LayerNorm + SiLU（**~240 万参数**） | **1 隐层 `277 -> 384 -> 256`**（**~20.5 万参数**，连带解码器总计仅 36.8 万） |
| **解码器结构** | 无需解码（直接输出物理状态增量） | **1 隐层 `256 -> 256 -> 58`**（~8.1 万参数） |
| **状态更新形式** | 按步长显式积分 `q' = q + dt*qd' + o_qc`, `quat' = exp(dt*w' + o_rc) * quat` | `state + 0.15 * delta.tanh() * evolving`（强行限制每步每维最多变 ±0.15） |

用一个 **1/12 参数量** 的单隐层 MLP 去硬扛复杂 10 倍的 24 物体部分可观测接触动力学，模型容量严重不足。

#### 1.3 `state_loss` 按全回合标准差归一化，把单步转动误差彻底淹没

- S9 的 `StateError`（[model.py#L223-L241](../../yaw_upstream_v10/upstream_src/in_hand_rotation_mjlab/world_model/model.py#L223-L241)）按**单步物理变化量的 RMS** 归一化（例如单步转角 `sr ~ 0.02–0.03 rad`），且用平方误差（$L_2$）加和，因此单步哪怕差 1° 都会产生显著梯度。
- 而 [learning.py#L339-L343](../image_goal_latent/learning.py#L339-L343)、[learning.py#L438-L444](../image_goal_latent/learning.py#L438-L444) 的 `state_loss` 用**整段采样状态的全回合 std**（实查 `models_00280.pt` 的 `world.scale`：角速度 `1.06–1.98 rad/s`，`rot6` 分量 `0.22–0.32`）归一化，再套 `smooth_l1_loss(beta=1.0)` 并对 `(q, qd, p, v, w, rot6)` 六组等权平均。
- **数量级核算**：若单步产生 $2^\circ$（$0.035\text{ rad}$）转动误差，按 `rot6` 尺度 `0.28` 归一化后仅 `0.125`，在 `beta=1.0` 的 `smooth_l1` 中为 $0.5 \times 0.125^2 = 0.0078$，六组平均后贡献到 `state_loss` 仅 **`0.0013`**。而同一训练步里的 `latent_mse` 为 `~0.055`、`goal_aux_loss` 为 `~0.25–0.35`、`command_memory_loss` 为 `~0.18`——**关键的物体旋转响应误差比其余辅助损失小 40–200 倍**，模型收敛到“预测均值不动”是最省力的全局解。

---

### 卡点 2：Stage 3 训练期自我设限（假目标奖励）+ Critic 严重失效 + Actor 缺乏交互结构

#### 2.1 把“部署零特权”误延伸到“Stage 3 训练奖励也禁用真值目标”

按照你定义的架构（见 [visual-supermimic-handoff-20261206.md#L215-L241](visual-supermimic-handoff-20261206.md#L215-L241)），硬约束是：
- 部署 Actor 只吃 `[I_t, q_t, qdot_t, a_{t-1}, I_goal]`；
- 世界模型只吃 `(z_t, a_t)`；
- 不使用 GoalDex 特权教师动作蒸馏。

但 [audit_image_only_lineage.py#L8](../runs/own_visual_goal80_20261205/audit_image_only_lineage.py#L8) 和当前配置（`actor_command_reference = false`, `visual_reward_goal = true`）进一步禁用了**训练期计算奖励的真实目标 `goal_q`**，强迫 Stage 3 在 [learning.py#L795-L800](../image_goal_latent/learning.py#L795-L800) 里用 `reward_goal_head(z, goal)` 估算出来的旋转目标给 Actor 打分与反传梯度。

实测误差数据（[comparison.json](../runs/own_visual_goal80_20261205/public_direct/strict_goal_optics_panel/comparison.json#L8-L38) 与交接文档 L824）：
- 视觉目标读出在起始抓姿上的平均误差为 **17.2°–18.9° MAE**；
- 在抓握中后段（手指标遮挡增加）升至 **24°–26° MAE**；
- 而任务成功容差只有 **14.3°（0.25 rad）**！
- 同批起点的直接消融已经证实（交接文档 L840）：Stage 3 训练奖励改用真实指令旋转，闭环命中从 **2/384 直接升到 11/384（5.5×）**。用误差比容差还大的“假目标”去算 BPTT 梯度，Actor 学到的方向本身就是歪的。

#### 2.2 Critic 严重欠拟合且 85%–95% 梯度常年被截断

- `critic`（[learning.py#L345-L346](../image_goal_latent/learning.py#L345-L346)）只是一个单隐层 MLP（`448 -> 192 -> 1`，仅 8.68 万参数），每轮只用 `batch=24` 更新 **1 次**，且在训练期只吃带噪的 `z_t`。
- 查看 [metrics.jsonl](../runs/own_visual_goal80_20261205/public_direct/strict_online_early_goal_gap_early_gap_280/metrics.jsonl#L21-L67)：Actor 开始更新后，`bootstrap_clip_fraction` 几乎每轮都在 **0.85–0.95**（85%–95% 的样本终端价值梯度被 `0.3` 强行裁掉）。
- 直接后果：1 秒（`H=20`）之后的长期收益无法回传，策略只学会短平快的小角度扭动，遇到需要多步调整或倒手的 35°–55° 目标直接崩溃（[fresh_incumbent/report.json#L489-L523](../runs/own_visual_goal80_20261205/public_direct/strict_online_replicated_actions_control/fresh_incumbent/report.json#L489-L523)）：
  - `25°–35°`：21/236（8.9%，其中 191 次转出足够幅度但仅 24 次进容差）；
  - `35°–45°`：3/290（1.0%）；
  - `45°–55°`：6/242（2.5%，其中 **170/242** 连最小转角都没达到）。

#### 2.3 Direct Actor 缺少目标-状态显式交互

当前启用 `--direct-latent-actor` 时 `actor_goal_interaction` 为 `false`（[settings.json#L23](../runs/own_visual_goal80_20261205/public_direct/strict_online_early_goal_gap_early_gap_280/settings.json#L23)、[deploy.py#L53-L68](../image_goal_latent/deploy.py#L53-L68)），Actor 只是把 `z_t(256)` 和 `z_goal(192)` 简单拼成 448 维送进两层 ELU MLP，没有构造 `z_g - p(z_t)` 或 `z_g ⊙ p(z_t)` 等交互项。在 25°–55° 随机轴任务下让两层 MLP 从原始拼接里隐式求三维相对旋转轴，极易退化为“平均朝某个偏好轴转”（[fresh_incumbent/report.json#L381-L441](../runs/own_visual_goal80_20261205/public_direct/strict_online_replicated_actions_control/fresh_incumbent/report.json#L381-L441) 实测：`x+` 11/108、`x-` **0/108**、`y+` 6/135、`y-` 10/135、`z+` 2/141、`z-` 1/141；且 6 秒末端平均误差反而**恶化 −12.25°**）。

---

### 卡点 3：训练规模、Replay 容量与探索覆盖存在 1–2 个数量级鸿沟

| 配置项 | 已跑通的 S9 单方块 SuperMimic | 当前 24 物体视觉隐空间版 | 量级差距 |
| --- | --- | --- | --- |
| 并行环境 `envs` | `4096`（全给 1 个物体） | `112`（分给 24 个物体，每物体 **4.6 个**） | **36×** |
| Replay 容量 | `900 × 4096 = 369 万步` | `256 × 112 = 2.87 万步` | **128×** |
| 每轮 WM 训练样本 | `10 × 2048 = 20,480` 段 | `3 × 24 = 72` 段（+30 fork） | **~280×** |
| 每轮 Actor 想象起点 | `4096` | `64`（×2 paired） | **32×–64×** |
| 累计仿真步数 / 更新数 | `> 5,000 万步`，~9,500 次更新 | 整条严格谱系累计仅 **`~100 万步`**、~1,430 次 Actor 更新（单轮实验常仅 280 轮） | **~50×** |
| 探索策略 | 低噪声 + 课程/步态引导 | `exploration=0.45, rho=0.92` 大幅度相关随机噪声 | 高效成功样本极少 |

**数据覆盖瓶颈的直接证据**：在 [replicated_report.json](../runs/own_visual_goal80_20261205/public_direct/strict_candidate_selection/replicated_report.json#L54-L62) 中，即使使用 MuJoCo 真值在 21 个候选动作里“开挂”挑选最优动作（`truth_best_in_library`），第 20 步命中率也只有 **1.1%（1/90）**，第 96 步只有 **2.2%–4.4%**。说明在当前高噪无序探索下，策略与 Replay 周围本身就严重缺乏“把物体稳定转进容差并保持住”的高质量动作覆盖。

---

### 卡点 4：20 步开环盲推遭遇接触混沌 + 全套硬件 DR 导致部分可观测

1. **20 步（1.0 s）开环轨迹的接触分岔**：在 [response_context_probe.json](../runs/own_visual_goal80_20261205/public_direct/strict_candidate_selection/response_context_probe.json#L27-L55) 和 [context_probe.json](../runs/own_visual_goal80_20261205/public_direct/strict_contact_geometry/panel/context_probe.json#L33-L61) 中，从同一抓握重复执行完全相同的 20 步动作，物理本身的不可重复度 RMSE 在第 4 步仅 `0.18°–0.43°`，到第 20 步发散到 **`4.44°–7.55°`**。在 S9 中，WM 多步拟合窗口是 `wm_k = 8`、`horizon = 16`，远端全靠强 Critic 衔接；而当前拿一个极小确定性模型去硬拟合 20 步跨接触分岔的长盲推，必然诱发模糊均值预测。
2. **默认全开重度硬件 DR + 24 物体混合几何**：[multiobj_env.py#L665-L696](../../so3_rgb_supermimic/multiobj/multiobj_env.py#L665-L696) 与 [pure_yaw_dr.py#L6-L20](../../yaw_active_v9/pure_yaw_dr.py#L6-L20) 默认开启 `0–50 ms` 随机动作延迟（`dr_delay_steps=(0, 10)`）、高达 `13.5°` 的编码器零偏、大范围 `kp/kd`（`0.4×–1.65×`）与摩擦（`0.15–1.2`）随机化。当 192 维 GRU 记忆被锁死、有效容量只剩 64 维时，策略根本无法从历史交互中隐式辨识（System ID）当前物体的质量、摩擦、零偏和延迟。

---

### 卡点 5：任务难度上限对照（24 物体 + 全 DR + 6 秒）

在**完全同一套 24 物体 + 硬件 DR + 6 秒环境**中，其他已经接入特权信息或精读出器的方法当前成绩如下：
- **原 S9 数值目标 + 模拟 6D 姿态策略**：[visual-supermimic-handoff-20261206.md#L630](visual-supermimic-handoff-20261206.md#L630) 记录仅 **22.5%（259/1152）**；
- **多物体特权状态 PPO 教师**：[teacher_train](../../so3_rgb_supermimic/runs/live_pose_20261204/teacher_train/) 训练 490 万步后，`ema_dir` 仅 **0.093 rad/s**（6 秒平均约 32°），[teacher.json](../../so3_rgb_supermimic/runs/live_pose_20261204/teacher.json) 在 55°–180° / 0.4 rad 口径下仅 `8/240`；
- **同目录另一条带 $<2^\circ$ 精确相对姿态读出器的视觉 SuperMimic 线**：[campaign.json](../../so3_rgb_supermimic/runs/fixed24_policy90/campaign.json) 目前 dev 最佳为 **37.5%（18/48）**。

这说明**“24 物体 + 全硬件 DR + 6 秒 + 14.3° 达 80%”本身就是一个尚未在任何路线上被攻克的高难度目标**。直接在这个最难配置上靠 280 轮小微调验证框架改进，会把“框架本身没配对”和“多物体全 DR 任务太难”彻底混在一起，无法定位问题。

---

## 四、已验证无效的微调补丁清单（避免后续重复踩坑）

| 尝试过的改动 | 局部指标变化 | 6 秒闭环实测结果 | 失效原因总结 |
| --- | --- | --- | --- |
| 执行器限幅 + 关节目标 latent 写回 | 20 步关节目标误差 `7.08° → 2.85°` | `17/512` vs 原版 `19/512`；物体方向排序仅 `32/67 → 34/67` | 手指命令预测准了，但 GRU/WM 缺物体旋转响应表征 |
| 降门槛前 8 步小角度差异监督（≥1°） | 训练集略有拟合 | `28/768` vs `25/768`（95% CI 跨零） | 仅微调 280 轮 + 模型欠容量 + 尺度被淹没 |
| 可复现候选动作回放重训 | 训练集方向排序 `60/104 → 84/104` | 开发 `15/512` vs `16/512`；新种子 `25/768` vs `30/768` | 跨抓握过拟合，表征里缺少决定旋转响应的信息 |
| 二元接触门控 + Stage 2 接触监督 | 接触预测略有改善 | `22/768` vs `18/768`（95% CI 跨零） | 只有接触有无，缺几何力臂/力矩且 64 维隐空间装不下 |
| 物理子步积分角冲量头（最新） | 物理标签同向率 `100%`（cos `0.993`） | 留出角冲量方向预测 `51.1%`（$R^2 < 0$）；选动作收益 **`0.724° vs 0.724°`** | 当前冻结 `z_t` 根本读不出力臂/力矩，WM 容量不足 |
| 交替松指探针 | 接触点数减少 | 后续转动分离 `1.41° → 1.26°`（无改善） | 未解决抓握后段执行器限位与目标对准 |
| 视觉首帧参照 / 额外 145 维目标读出 | 首帧把读出误差降至 ~16–18° | 首帧参照 `16/768` vs `27/768`；全记忆 `160/1152` vs `153/1152` | 训练奖励仍带 ~18° 噪声，且未修 WM 与 Critic |
| 前 8 步奖励加权 | 种子 1 `+2.01 pp` | 换种子 `-0.70 pp`（未复现） | 未根本解决长期信用分配与模型偏差 |
