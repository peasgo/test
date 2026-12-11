# SO(3) + D405 RGB SuperMimic 接口对齐清单 (`DESIGN.md`)

> 非破坏性隔离开发目录：`revo3_yaw_fresh/experiments/so3_rgb_supermimic/`
> 严禁修改 `so3_optb_supermimic/`、`yaw_active_v9/` 或底层第三方库既有可用文件。

---

## 1. 状态与观测张量契约（Exact Tensor Shapes & Meanings）

对照上游 `record.py` (`Layout`, `nj = 21`) 与 `so3_optb_supermimic/{so3_task.py, train_so3_supermimic.py}`：

### 1.1 物理环境原始状态 `s_t`（`Layout.dim = 76`）与连续 6D 内部状态 `s_rot6d_t`（`78` 维）
| 符号 | 维度 | 物理含义 | 说明 |
|---|---:|---|---|
| `s_t` (raw `read_state`) | `(B, 76)` | `[q(21), qd(21), cmd(21), p(3), quat_wxyz(4), v(3), w(3)]` | 坐标系：`left_hand_base_link`；`q`/`cmd` 为 21 个灵巧手关节角，旋转为四元数 `(w, x, y, z)` |
| `s_rot6d_t` (WM/Vis 主状态) | `(B, 78)` | `[q(21), qd(21), cmd(21), p(3), rot6d(6), v(3), w(3)]` | 严格满足**契约 C**：四元数替换为连续 **6D 旋转表示（`rot6d` = 旋转矩阵前两列 `[col0(3), col1(3)]`，经 Gram-Schmidt 正交化还原）**，消除 `q / -q` 符号跳变与 BPTT 奇异点 |

`state_slices_rot6d(nj=21)` 切片索引：
- `jq = slice(0, 21)`, `jv = slice(21, 42)`, `cmd = slice(42, 63)`
- `oq = slice(63, 66)` (cube pos `p`), `or6 = slice(66, 72)` (cube `rot6d`), `ov = slice(72, 75)` (linear vel `v`), `ow = slice(75, 78)` (angular vel `w`)
- `obj = slice(63, 78)` (15D cube 6D pose + velocities)

### 1.2 本体观测 `o_prop_t`、视觉特征 `z_t`、目标 `g_t`、动作 `a_t` 与环境参数 `xi`
| 符号 | 维度 | 物理含义与计算来源 |
|---|---:|---|
| `o_prop_t` | `(B, 42)` | 仅限受限本体关节观测：`concat([q_meas - q_default (21), prev_action_or_cmd_delta (21)])`；真实采集/评测加编码器噪声 `eta_t`（`obs_noise = 0.01`），脑补阶段按解析映射 `(s_hat_t[:, jq] + eta_q - q_default, act_prev)` 生成 |
| `z_t` | `(B, d_z)` (`d_z = 128` 默认，可配 `128` 或 `192`) | 经 D405 RGB 图像 `I_t` 过 `E_vis` 提取的紧凑视觉特征；**Buffer 绝不存储高分辨率原始 RGB 图像** |
| `g_t` | `(B, 6)` | 数字目标朝向的连续 `rot6d` 表示（旋转矩阵前两列 `R_goal[:, :2]`）；取代原先含欧拉角/四元数跳变的表示 |
| `a_t` | `(B, 21)` | `tanh` 后归一化的关节目标增量动作，经 `CommandMap` 映射为下一帧底层舵机位置指令 `cmd_next` |
| `xi` | `(B, d_xi)` | 随每局采样的物理域随机化上下文向量（摩擦、质量、PD 刚度/阻尼、关节偏置、延迟等），来自 `R.context_full(env)` / `varying_columns` |
| `actor_obs_t` | `(B, L * (42 + d_z) + 6)` | **契约 D**：长度 `L`（默认 `L = 4`，可配 `4` 或 `8`）滑窗拼接 `flatten(o_prop_{t-L+1:t}, z_{t-L+1:t})` 再拼接当前 6D 目标 `g_t`。`L=4, d_z=128` 时为 `4 * 170 + 6 = 686` 维 |
| `critic_obs_t` | `(B, 78 + 6 + 15 + d_xi)` | 特权状态拼接 `[s_rot6d_t(78), g_t(6), so3_critic_features(15), xi]`，Critic `V_psi` 读取，推理阶段完全丢弃 |

---

## 2. D405 RGB 相机规范、增强与视觉编码器 (`E_vis`)

### 2.1 RealSense D405 仿真相机配置（严格对齐硬件约束）
- **标定基准配置**：`revo3_yaw_fresh` 外部资产 `/home/shuyang/dynamic-pose-main/configs/revo3_u21_left_d405_extrinsics.json`
  - `parent_frame`: `robot/left_hand_base_link`
  - 名义外参平移：`translation_m = [0.16774344, 0.01861691, -0.00269347]`
  - 名义光学外参四元数 `xyzw = [-0.30927310, -0.33103074, 0.63075984, 0.63000860]` -> MuJoCo 相机姿态四元数（经绕光学 X 轴旋转 180° 转至 MuJoCo `-Z` 前向）`quat_mj_wxyz = [0.30927310, 0.63000860, 0.63075984, 0.33103074]`
- **视场角与分辨率**：
  - **`fovy = 58.0°`**（严格照抄 D405 垂直视场角 ~58°；在 `160x96` 或 `120x160` 分辨率下对应水平视场角 ~85°–87°，严禁使用 MuJoCo 默认 `45°` 窄视角）
  - 默认分辨率 `96 x 160` (HxW，16:9.6 ≈ D405 16:9 宽视场，也可 CLI 配 `120x160`)，渲染 `data_types=("rgb",)`，`enabled_geom_groups=(0, 1, 2)` 同时渲染灵巧手骨架、16 个 `*_rubber_link` 橡胶指腹及 `cube/cube_geom` 六面异色方块（`arucocube` 材质：`[紫, 蓝, 红, 青, 绿, 黑]`）。
- **每局外参域随机化**：每次 `reset` 对相机外参施加 **±3 mm 位置扰动**（uniform `[-0.003, +0.003]` m）和 **±2° 姿态旋转扰动**（axis-angle `<= 2.0°`）。
- **近距反光与曝光域随机化 (`D405PhotometricAugmenter`)**：送入 `E_vis` 前按 batch 施加 GPU 向量化图像增强：
  1. 曝光/亮度随机缩放与偏置；
  2. 对比度随机调整；
  3. 色温 / RGB 三通道独立白平衡增益漂移；
  4. 局部 2D 高斯高光反射斑（模拟近距补光在 `rubber_link` 指腹与彩色方块表面产生的局部高光眩光）。

### 2.2 视觉编码器 `E_vis` 与防塌缩空间投影头 (`proj_head`)
- **Conv 骨干**：4 层 `Conv2d + GroupNorm + ELU`（通道 `3 -> 32 -> 64 -> 96 -> 128`，总下采样 16x，输出空间特征图 `f_map: (B, 128, H', W')`）。支持 `--vis-backbone-ckpt` 从已跑通的 `goaldex_so3/.../visual_encoder_latest.pt` 加载其 Conv+GN 骨干层参数 `0..10`（自动跳过其末尾的 `AdaptiveAvgPool2d` 与旧线性层）。
- **空间投影头 `proj_head`（契约 B：严禁普通 Global Average Pooling）**：
  - `--vis-proj-type spatial_softmax`（默认）：`SpatialSoftmaxProjHead`（1x1 Conv 投影至 `K=64` 通道热图，temperature-scaled Spatial Softmax 提取 2D 期望坐标 `(u_k, v_k)` 与置信度/空间方差特征后经 MLP 映射至 `d_z` 并做 `LayerNorm`）；
  - `--vis-proj-type cross_attn`：Multi-head 2D Sinusoidal Positional Cross-Attention，使用 `M=16` 个可学习空间 query 交叉注意 `f_map + pos_emb_2d`，再投影至 `d_z`。
- **编码器训练模式**：
  - `--freeze-vis-encoder`（默认开启 / 可关闭微调 `proj_head`）：锁死整个 `E_vis`；
  - 若开启 `proj_head` 微调：Replay Buffer 旁的 `ProbeFeatureRing` 仅缓存 **fp16 空间特征图 `f_map`**（总显存上限严格控制在 `<= 4.0 GB`），`proj_head` **仅**通过辅助位姿探针损失 `L_probe = MSE(pose_probe(z_t), [gt_cube_rot6d(6), gt_cube_pos(3)])` 更新。

---

## 3. 增量视觉观测头 `delta_g` 与三阶段解耦训练闭环

### 3.1 `delta_g` 结构与状态增量 `delta_s_j`
- 输入拼接向量 `[delta_s_j(78), s_hat_j(78), z_0.detach()(d_z)]`，总输入维度 `156 + d_z`：
  - `delta_s_j`（78 维）计算规范（契约 C & D）：
    - 关节位置/速度/指令、方块位置/线速度/角速度：`s_hat_j[..., slice] - s_0[..., slice]`
    - **方块旋转增量**：计算相对旋转矩阵 `R_rel = R_0^T @ R_hat_j` 的连续 6D 表示 `matrix_to_rot6d(R_rel)`，**严禁将四元数或 rot6d 直接做数值相减作为旋转增量主项**。
  - `s_hat_j` 包含全部 21 个手指关节状态与方块 6D 状态（满足契约 D 预测手指遮挡）。
- 网络结构：**3 层 MLP（隐藏层宽 512，LayerNorm + SiLU），最后一层 `Linear(512, d_z)` 的 `weight` 和 `bias` 必须全零初始化**。
- 残差预测：
  $$\hat{z}_j = z_0.\text{detach}() + \Delta g(\text{concat}([\Delta s_j, \hat{s}_j, z_0.\text{detach}()]))$$
  在 $j=0$ 且无状态误差时，输出严格满足 $\hat{z}_0 \equiv z_0$（零初始化恒等）。

### 3.2 三阶段严格解耦
1. **Stage 1 (Collect data)**：仅此处调用 `env.scene["d405_rgb"]` 批量渲染、增强并调用 `E_vis(I_t)` 生成 `z_t`；Replay Buffer 存储 `(s_rot6d_t, o_prop_t, z_t, g_t, a_t, r_t, d_t, xi)`；严禁缓存任何 `ndim >= 4` 图像张量。
2. **Stage 2 (Fit world model, `k = 8`)**：
   - `f_omega` 推演 $\hat{s}_j = f_\omega(\hat{s}_{j-1}, a_{j-1}, \xi)$（在 `s_rot6d` 上预测切空间旋转更新 `so3_exp(w_rot) @ R_{j-1}` 与其余状态增量，保持输出 `rot6d` 严格正交）；
   - `delta_g` 预测 $\hat{z}_j$，视觉损失 $L_{\text{vis}} = \text{mean}(\|\hat{z}_j - z_j.\text{detach}()\|_2^2)$；
   - 若微调 `proj_head`，在 `ProbeFeatureRing` 上独立执行 `L_probe` 优化步，保证 $L_{\text{vis}}$ 绝不向 `E_vis / proj_head` 反传梯度。
3. **Stage 3 (Improve policy, `H = 32` BPTT)**：
   - 全程冻结 `f_omega` 与 `delta_g`，**渲染器调用次数 = 0，`E_vis` 调用次数 = 0**；
   - 起点 `t = 0` 从 Replay Buffer 取出真实前 `L` 步历史 `(o_prop, z)` 初始化 `RollingObsWindow`，每脑补一步滚动更新滑窗；
   - `--vis-grad-mode {detached, closed_loop}`（契约 E）：
     - `detached`：`z_hat_t.detach()` 送入 Actor；
     - `closed_loop`：`z_hat_t` 保留梯度链路（`z_hat_t -> delta_g -> s_hat_t`），对 `actor.net` 参数梯度按每条想象轨迹 `b` 计算范数 $G_b$，并以 $\text{scale}_b = \text{clamp}(10.0 \cdot \text{median}(G) / (G_b + 10^{-8}), \max=1.0)$ 进行按轨迹加权裁剪。

---

## 4. 验收测试矩阵 (`test_so3_rgb_smoke.py`)

1. **`test_01_zero_init_identity`**：初始化瞬间 `t=0` 输入 `(s_0, s_0, z_0)` 验证 `||z_hat_0 - z_0||_max == 0.0`（严格零误差）。
2. **`test_02_zero_privileged_leakage`**：构建 `RGBPolicyInference`（纯无特权评测封装），固定 `I_t`、`o_prop_t`、`g_t`，将底层环境特权方块位置与姿态随机篡改 5 次，断言 Actor 输出动作 `a_t` 逐元素完全一致（最大差 `0.0`）。
3. **`test_03_anti_collapse_grad_isolation`**：在未冻结 `proj_head` 条件下对完整 `L_WM + L_vis` 执行 `backward()`，断言 `E_vis` 与 `proj_head` 所有参数 `.grad` 为 `None` 或全 `0`；随后独立验证 `L_probe.backward()` 仅更新 `proj_head` 与 `pose_probe`。
4. **`test_04_gpu_smoke_closed_loop`**：在真实 GPU MuJoCo/mjlab + D405 RGB 环境下跑通 60 次迭代（含 `detached` 与 `closed_loop` 模式及 10x median 裁剪验证），打印 `collect_fps`、VRAM 峰值 (GB)、`L_WM`、`L_vis`、`vis_skill_score`、`z_std`、平均存活步数，断言 0 次脑补渲染/编码调用、无 NaN、无 OOM。
