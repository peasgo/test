# Revo3 视觉 SuperMimic 破局与 80% 冲刺方案

> 实施口径沿用现有验收协议。Stage 2 使用仿真物理监督，Stage 3 使用图像目标、公开观测锚点和 Grad-Clamped Critic。近期已验证的回放、容量及转动监督改动，以及各自的闭环结果，集中记录在复核文档。 [复核与实验](visual-supermimic-review-implementation-20261206.md)

整理于 2026-12-06（UTC+8）。本方案基于 [visual-supermimic-problem-analysis-20261206.md](visual-supermimic-problem-analysis-20261206.md) 的根因诊断，**严格保留你定义的“三阶段纯隐空间视觉 SuperMimic”核心方法**，给出从 GPU 架构、代码改造到三阶段门控实验的完整可执行路线图。

---

## 一、红线约束与合法优化边界

| 类别 | 具体内容 |
| --- | --- |
| **不可突破的红线** | 1. **部署零特权**：推理路径严格为 `[RGB, ΔD] + (q, qdot, a_{t-1}) + I_goal -> Encoder + GRU -> z_t -> Actor -> a_t`，零仿真状态输入、零 `LatentWorld` / `Shared Decoder` 依赖。<br>2. **纯隐空间世界模型**：`LatentWorld` 仅接收 `(z_t, a_t)`，在隐空间内自回归推演 $H$ 步，期间 **0 次 CNN 调用**、严禁输入仿真特权状态。<br>3. **共享状态解码器**：真实观测隐状态 `z_t` 与盲推隐状态 `\hat{z}_{t+k}` 共用同一套解码器权重。<br>4. **不用 GoalDex 教师蒸馏**：Actor 从随机正交初始化（隐藏层 $\sqrt{2}$、输出层 `0.40`）出发，完全靠 Stage 3 沿世界模型 + 共享解码器的可微奖励 BPTT 学习。 |
| **训练期完全合法的工程优化** | 1. **全流程 GPU 计算 + 主机内存 Replay 存储**。<br>2. **Stage 3 训练奖励使用仿真真实 `goal_q` 与真实起始锚点**（训练奖励本来就是用仿真物理真值监督；这只改变训练期 reward 打分，部署 Actor 与 WM 依然 100% 纯图像/零特权）。<br>3. **训练期 Critic 可采用非对称特权物理特征**（如 `SO3Task.so3_critic_features` 或 `z_t` 拼接仿真物理状态，Critic 在部署时不导出）。<br>4. **扩大 Encoder/GRU/WM/Decoder 容量、按单步增量归一化损失、结构化探索与三阶段渐进课程**。 |

---

## 二、GPU 计算 + 主机内存 Replay 架构设计

> [!IMPORTANT]
> **结论：全部仿真、训练与离线拟合都必须跑在 GPU 上；CPU 只用来当大容量 Pinned RAM 存储 Replay Buffer（并异步搬运样本到 GPU）。**

### 1. 计算与存储分工

```mermaid
flowchart LR
    SIM["GPU: MuJoCo Warp 仿真 + D405 渲染 (envs=256~512)"] -->|"每步仅存 image/prop/state/action; goal_image 按局去重"| CPU["CPU Pinned RAM: SequenceReplay (50万~100万步, ~30-50GB)"]
    CPU -->|"non_blocking=True 异步拷贝 minibatch"| GPU_TRAIN["GPU: Stage 2 (Encoder+GRU+WM+Decoder) & Stage 3 (Critic+Actor BPTT)"]
    GPU_TRAIN -->|"同步最新 Actor 权重"| SIM
```

### 2. 显存与主机内存预算（RTX 4090 24 GB + 1 TiB 主机内存）

1. **修复 `SequenceReplay` 显存浪费（[learning.py#L18-L29](../image_goal_latent/learning.py#L18-L29)、[train.py#L332-L334](../image_goal_latent/train.py#L332-L334)）**：
   - 将 `Replay` 存储全部迁到 CPU（`pin_memory()`），参考 [train_multiobj_supermimic.py#L1004](../../so3_rgb_supermimic/multiobj/train_multiobj_supermimic.py#L1004) 的 `--replay-device cpu`。
   - **按回合去重静态字段**：目前每一步都在存 2 张静态目标图 `goal_image` 与 `other_goal_image`（各 `4×96×128 uint8 ≈ 49 KB`）。改成按 `episode_id` 索引独立 Goal 表，**单步内存立刻缩小 ~3 倍**（降至 ~`55 KB/步`）。
   - 容量预算：存入 **50 万–100 万步** 轨迹（相当于 `envs=512` 保留近 1,000–2,000 个控制步，即 50–100 秒历史）仅占 **28–55 GB 主机内存**（主机当前可用 **775 GiB**），**GPU 显存占用为 0**。
2. **GPU 算力配置与混合精度**：
   - 24 GB 显存从 Replay 解放后，全部留给仿真与训练：`envs = 256–512`、WM (`1024×3`)、Decoder (`512×2`)、`wm_batch = 256–512`、`actor_starts = 512–1024`。
   - 参考 S9 [model.py#L166](../../yaw_upstream_v10/upstream_src/in_hand_rotation_mjlab/world_model/model.py#L166)，对 CNN 和大 MLP 前向开启 `torch.autocast("cuda", dtype=torch.bfloat16)`，而四元数/SO(3) 测地线与几何积分保持 `float32`。
3. **离线诊断脚本迁移到 GPU**：
   - 将 [fit_action_library_response.py](../runs/own_visual_goal80_20261205/fit_action_library_response.py) 及后续离线探针从 CPU（`batch=6`）迁回 GPU（`batch=64–256`），避免在 CPU 上用微批次测试得出假阴性结论。
   - 宿主环境注记：本机存在 NVIDIA 用户态库与内核驱动版本不匹配（`NVML 595.112`），继续沿用此前 GPU 6 已验证匹配的本地用户态库路径启动脚本，并在每次运行前断言 `torch.cuda.is_available()`。

---

## 三、四大核心代码改造（精确到文件与超参）

### 改造 A：解除隐空间锁死，恢复时序记忆与接触感知编码

涉及文件：[transfer_policy.py](../image_goal_latent/transfer_policy.py)、[deploy.py](../image_goal_latent/deploy.py)、[learning.py](../image_goal_latent/learning.py)、[train.py](../image_goal_latent/train.py)。

1. **取消前 192 维 GRU 冻结式初始化，扩宽隐状态至 `512` 维**：
   - 废弃 [transfer_policy.py#L45-L54](../image_goal_latent/transfer_policy.py#L45-L54) 中对更新门偏置 `bias_ih[256:448] = -3.0` 和输入 `0.15 * I` 的硬性锁定。
   - 将 `GRUCell` 隐状态从 `256` 维扩至 **`512` 维**，所有门控正常初始化，允许全部 512 维自由记录手部运动历史、接触演化与隐式动力学参数。
   - 若需复用预训练视觉目标比对头，通过一个可学习的线性投影 `Linear(512, 192)` 映射，不再用硬索引切片 `z[..., :192]` 绑死状态空间。
2. **下调 `latent_mse_weight`、去掉余弦锁定，放开 `Encoder/GRU` 学习率**：
   - 去掉 [learning.py#L496-L502](../image_goal_latent/learning.py#L496-L502) 对前 192 维的 `visual_alignment` 余弦损失；
   - 将 `latent_mse_weight` 从 `1.0` 降回 **`0.05–0.10`**（真正作为温和的防漂移正则，而不是逼世界模型去拟合高噪单帧视觉特征）；
   - 将 `memory_lr` 从 `5e-5` 提高到 **`2e-4`**，`vision_lr` 从 `2e-6` 提高到 **`2e-5`**（训练期保持 `FixedPalmView` 为普通可微 `nn.Module` 而非 `torch.jit.trace`，仅在导出 `policy.ts` 时再 script/trace）。

### 改造 B：世界模型与共享解码器扩容 + 单步增量归一化重构

涉及文件：[learning.py](../image_goal_latent/learning.py)、[fork_loss.py](../image_goal_latent/fork_loss.py)。

1. **模型扩容并移除 `0.15 * tanh` 硬限幅**：
   - `LatentWorld.transition`（[learning.py#L207](../image_goal_latent/learning.py#L207)）：从单隐层 `384` 升级为 **3 隐层 `1024 -> 1024 -> 1024`**（`LayerNorm + SiLU`），可叠加动作 FiLM 调制（`a_t` 生成 scale/shift 调制隐特征），输出层严格零初始化。
   - 移除 [learning.py#L270-L271](../image_goal_latent/learning.py#L270-L271) 的 `0.15 * delta.tanh()` 硬压缩，改为无界残差或可学习通道缩放（初始小尺度），不再限制状态演化步幅。
   - `LatentWorld.decoder`（[learning.py#L208](../image_goal_latent/learning.py#L208)）：从单隐层 `256` 升级为 **`512 -> 512 -> 58`**（或手部 42 维与物体 16 维双分支输出，共享底层隐特征）。
   - 推荐结合并校准显式旋转积分 `integrated_rotation=True`（参考 S9 [model.py#L172-L178](../../yaw_upstream_v10/upstream_src/in_hand_rotation_mjlab/world_model/model.py#L172-L178) 与 [learning.py#L272-L285](../image_goal_latent/learning.py#L272-L285)），让 `w_t` 与 `R_t` 在运动学上自洽。
2. **用 S9 `StateError` 口径重写 `state_loss`**：
   - 将 [learning.py#L339-L343](../image_goal_latent/learning.py#L339-L343) 按全回合 std 归一化，替换为按**单步物理变化量 RMS** 归一化（对齐 [model.py#L223-L241](../../yaw_upstream_v10/upstream_src/in_hand_rotation_mjlab/world_model/model.py#L223-L241) 的 `sq, sqd, sp, sv, sw, sr`），让 `0.02 rad` 的单步旋转误差获得与关节速度同量级的梯度权重。
   - 显式增加多步相对旋转测地线损失 `geodesic_error(R_pred, R_true) / sr` 与单步角速度误差 `||w_pred - w_true|| / sw` 的权重，彻底消除“预测不动就是最省 loss”的均值回归陷阱。
3. **收敛 Stage 2 监督窗口与损失项**：
   - 将 Stage 2 主监督窗口定在 **`K = 8–12`**（避开第 16–20 步接触混沌分岔区；若保留 `K=20`，对 `t > 10` 的权重做指数衰减）。
   - **清理冗余且互相打架的 Stage 2 辅助 loss**：先关掉 `fork_contact_impulse`、`fork_goal_gap` 等约 10 个堆叠补丁，只保留：**当前重建 `L_recon` + 未来多步物理预测 `L_pred`（含测地线旋转/角速度） + 温和 latent 一致性（0.05–0.1） + 可选接触有无 BCE**，先把最基础的 1–8 步动力学预测精度拉起来。

### 改造 C：修复 Stage 3 奖励目标、Critic 与 Actor 交互结构

涉及文件：[learning.py](../image_goal_latent/learning.py)、[deploy.py](../image_goal_latent/deploy.py)、[audit_image_only_lineage.py](../runs/own_visual_goal80_20261205/audit_image_only_lineage.py)。

1. **Stage 3 训练奖励恢复真实仿真目标与起始锚点**：
   - 在 Stage 3 计算想象奖励时，恢复使用生成目标图像时的**真实相对旋转 `goal_q`** 和真实起始手姿/掌心锚点（即合理启用 `actor_command_reference` 对应的训练期奖励标签），彻底根除 17°–26° 视觉读出偏置对 Actor 梯度的污染。
   - 同步调整 [audit_image_only_lineage.py](../runs/own_visual_goal80_20261205/audit_image_only_lineage.py)：审计焦点放在**部署包只吃图像+本体**、**世界模型只吃 `(z_t, a_t)`**、**无教师动作蒸馏**，而不再把“训练期算物理奖励用真值目标”列为禁用项。
2. **Actor 加入显式状态-目标交互**：
   - 修改 [deploy.py#L53-L68](../image_goal_latent/deploy.py#L53-L68) 的 `Actor`：将 `z_t` 投影到与 `z_goal` 同维（`p = Proj(z_t)`），构造交互特征 `[z_t, z_goal, z_goal - p, z_goal * p]` 后送入 `512 -> 256 -> 21` 的 `ELU` MLP（保持隐藏层正交 $\sqrt{2}$、输出层 `0.40` 初始化和 `pre-tanh` 正则），帮助策略直接提取三维旋转轴与正反方向。
3. **彻底修复 Critic 失效（解决 85%–95% 梯度截断）**：
   - 把 `critic` 扩至 `512 -> 256 -> 1`，每轮从 `batch=24, 1 步` 提升到 **`batch ≥ 512, 4–8 步`**，`critic_lambda = 0.95`，并设 `critic_warmup = 50` 轮。
   - **强烈建议在训练期使用非对称 Critic**：输入拼接仿真真实物理状态（`SO3Task.so3_critic_features`，[so3_task.py#L283-L314](../../so3_optb_supermimic/so3_task.py#L283-L314)）或由解码物理状态构成的无噪特征，彻底解决 Critic 拟合不准导致的 `bootstrap_clip_fraction ≈ 0.90`。
   - 借鉴 S9 视觉线 [train_multiobj_supermimic.py#L334,L1790](../../so3_rgb_supermimic/multiobj/train_multiobj_supermimic.py#L334)，引入逐轨迹梯度跟踪裁剪 `TrajectoryGradTracker`，防止 20 步 BPTT 中少数奇异接触轨迹把梯度炸歪。

### 改造 D：训练规模扩容与结构化探索

涉及文件：[train.py](../image_goal_latent/train.py)、[multiobj_env.py](../../so3_rgb_supermimic/multiobj/multiobj_env.py)。

1. **把单轮算力与吞吐拉到实用量级**：
   - `envs = 256–512`，CPU Replay `500k–1M` 步；
   - 每轮采样 `wm_batch = 256–512`、`model_steps = 8–10`、`independent_starts = 512–1024`（配合 `success_fraction` 与合理 `reset_start_fraction = 0.15`）；
   - 将单次实验长度从 280 轮微调拉长到 **3,000–10,000 轮**（**1,000 万–3,000 万+ 环境步**）。
2. **引入结构化步态探索 + 角度课程**：
   - 把 `exploration = 0.45, rho = 0.92` 的纯随机大噪声替换为较小主噪声（`0.12 -> 0.05`）+ 复用同仓库验证过的多指协调步态探索 `BlindFingerGaitExplorer`（[train_multiobj_supermimic.py#L1143](../../so3_rgb_supermimic/multiobj/train_multiobj_supermimic.py#L1143)），专门产出真实可旋转的轨迹供 Replay 学习；
   - 保持 `x± / y± / z±` 六个主轴方向均衡采样，并用 `goal_curriculum` 从 `15°–30°` 渐进过渡到 `25°–55°`。

---

## 四、三阶段门控实验路线（Phase 0 → Phase 1 → Phase 2）

**原则：先在单方块轻 DR 上把框架跑通到 80%，再放开 24 物体和全硬件 DR。绝不在 3% 基线上直接盲目长训 24 物体全 DR。**

```mermaid
flowchart TD
    P0["Phase 0: 单方块 + 轻/无 DR (验证三阶段纯隐空间闭环上限)"] --> G0{"Stage 2 探针 & 6s 闭环 ≥ 80%?"}
    G0 -- "未达标: 检查诊断树" --> FIX0["修表征 / WM / 奖励 / H=12~20"]
    G0 -- "通过 (≥80%)" --> P1["Phase 1: 24 物体 + 轻 DR (长训 10M-30M 步 + 步态探索 + 课程)"]
    P1 --> G1{"24 物体轻 DR ≥ 80% 且六轴均衡?"}
    G1 -- "未达标" --> FIX1["加视觉编码预训练 / 扩 WM 与 Replay"]
    G1 -- "通过 (≥80%)" --> P2["Phase 2: 24 物体 + 全硬件 DR 渐进爬坡 (延迟/零偏/摩擦)"]
    P2 --> G2{"3,072 局独立验收 ≥ 80% & 隔离/BPTT 全过?"}
```

### Phase 0：单物体 + 轻/无 DR（机制生死验证，目标 ≥ 80%）

- **环境配置**：仅保留标准 `56.7 mm` 纹理方块；关闭动作延迟（`dr_delay_steps=(0,0)`）、编码器零偏（`zero_bias_start_scale=0.0`）和极端摩擦/kp/kd 随机化。目标 `25°–55°`（前 500 轮 `15°–35°` 课程预热），评估口径不变（6 秒、$< 0.25\text{ rad}$ 保持 2 步）。
- **必须先过的 Stage 2 门控（不达标不进长训）**：
  - `reencoded` 与 `imagined` 在第 4、8 步的物体角速度响应 `projected_response_fraction > 0.35`；
  - 8 步动作二选一排序准确率 `> 75%`；
  - 第 8 步盲推相对旋转误差 `< 5°`（必须大幅优于“预测零转动”基线）。
- **Stage 3 退出标准**：独立新种子 6 秒闭环成功率 **`≥ 80%`**。如果这一步过不了 80%，说明问题纯在当前网络/BPTT 算法本身，可集中火力快速排查，避免在 24 物体上浪费算力。

### Phase 1：24 物体 + 轻 DR（多物体泛化，目标 ≥ 80%）

- **环境配置**：打开全部 24 个 `train` 物体，保持轻 DR（无大延迟/大零偏）；启用 6 轴均衡采样 + `BlindFingerGaitExplorer` + `15°–30° -> 25°–55°` 课程，跑满 **1,000 万–3,000 万环境步**。
- **退出标准**：24 物体轻 DR 下 6 秒闭环成功率 **`≥ 80%`**，且 `x± / y± / z±` 六个方向均不出现坍塌（单轴不低于 `65%`）。

### Phase 2：24 物体 + 全硬件 DR 渐进爬坡 → 正式 3,072 局验收

- **环境配置**：在 Phase 1 达标检查点上，参照 S9 的爬坡机制逐步打开 `zero_bias_scale`、动作延迟 `0–50 ms` 及摩擦/`kp`/`kd` 随机化（保留部分轻 DR 回放防遗忘），让 `512` 维 GRU 在交互前 10–20 步完成隐式系统辨识。
- **最终正式验收**：冻结策略后，按 [protocol.json](../runs/own_visual_goal80_20261205/protocol.json) 跑满 12 个独立测试种子 × 128 抓握 × 正反目标 = **3,072 次尝试**，核对匹配成功率与全尝试成功率（及 95% 单侧置信下界）**均 ≥ 80%**，并通过部署零特权隔离与 20 步 BPTT 梯度连通性测试。

---

## 五、诊断树与止损/分支决策表

| 出现阶段 | 观测现象 | 根因判断 | 下一步决策 |
| --- | --- | --- | --- |
| **Phase 0 Stage 2** | `reencoded` 角速度 `projected_response_fraction` 仍 `< 0.15` | 视觉编码/GRU 仍未把接触与微小转动编进 `z_t` | 检查 `96×128` ROI 裁剪是否切掉指尖；放开视觉骨干 `vision_lr` 至 `5e-5`；核对 `q, qdot` 在 GRU 输入里的缩放 |
| **Phase 0 Stage 2** | `reencoded` 达标但 `imagined` 第 8 步仍差 | 世界模型预测失真或过拟合 | 检查 `state_loss` 归一化 `sr/sw` 量级；将 `K` 收缩至 `8`；加入动作条件 FiLM 调制 |
| **Phase 0 Stage 3** | Stage 2 排序 `>75%`，但闭环卡在 40%–60% | `H=20` 远端噪声干扰 BPTT，或 Critic 自举仍失真 | 对照 `H=12 / 16 / 20`（保持纯隐空间结构），进一步强化非对称 Critic，增大 `actor_starts` 至 `1024` |
| **Phase 1 (24 物体)** | 单方块 ≥80%，24 物体卡在 40%–60% | 多物体几何/纹理差异导致 `z_t` 或 `z_goal` 跨物体表征混叠 | 检查 `by_object` 成功率分布；用高吞吐离线预训练加强 `Encoder` 的跨物体相对姿态对齐（目标把 MAE 从 18° 压到 `< 8°`） |
| **Phase 2 (全 DR)** | 轻 DR ≥80%，开全 DR 后大幅掉点 | 延迟/零偏破坏了当前帧与动作的因果对齐 | 延长 GRU 预热观察长度与 DR 渐进爬坡周期；检查 `z_t` 是否能在前 15 步内回归出 `encoder_bias` 与延迟参数 |

---

## 六、每次代码改造后的必过工程验收清单

1. **部署零特权隔离测试**：导出 `policy.ts` 后在仅加载 PyTorch 的独立进程运行，随机与实测 D405 输入下导出前后 21 维动作最大绝对差 `== 0.0`；确认 `policy.ts` 不包含 `world`、`decoder`、`critic` 或任何仿真状态字段。
2. **BPTT 梯度连通性与参数冻结测试**：仅计算第 $H$ 步（第 20 步）解码物理旋转奖励，切断中间动作直连梯度后反传，`step 0` Actor 输出梯度范数 `> 0`；Stage 3 结束后 `Encoder`、`GRU`、`LatentWorld`、`Shared Decoder` 参数变化量为 `0`、梯度写入数为 `0`；想象期间 CNN 调用次数 `== 0`。
3. **GPU 利用率与 CPU Replay 吞吐基线**：确认 GPU 显存不再随 `Replay` 容量增长，在 `envs=256–512` 下实测采集与端到端 FPS 比当前（`324–445 FPS`）有数倍提升，且无 CPU/GPU 同步卡顿。
4. **Stage 2 物理响应前置探针**：每次进入长训前，先在留出抓握上跑 `reencoded` vs `imagined` 响应回归，确认第 4/8 步物体角速度与旋转响应为显著正相关，**严禁在模型仍预测“零转动”时盲目跑长训**。
