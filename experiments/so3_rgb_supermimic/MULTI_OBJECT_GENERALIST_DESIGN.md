# Cross-Object Generalist Visual SuperMimic + GoalDex Design Specification

> **定位**：本文档为 [so3_rgb_supermimic](file:///home/shuyang/revo3_yaw_fresh/experiments/so3_rgb_supermimic/) 的多物体泛化扩展技术规范（阶段二切换用），在完全保留当前单卡 2000+ FPS **增量视觉世界模型（$f_{\omega_1} + \Delta g_{\omega_2}$）+ Replay Buffer + H=16 BPTT** 核心架构与零特权真机部署契约的前提下，融合 GoalDex（arXiv:2611.02171）的**连续对比目标对齐损失**与**跨物体物理重建探针**，并严格执行 5 项防踩坑工程约束。

---

## 0. 总体架构与五项强约束总览

| 约束编号 | 所属模块 | 强制约束条款 | 规避的风险 |
| :--- | :--- | :--- | :--- |
| **约束 1** | 模块 1 | 第 4 通道 $\Delta D$ 严禁减去前景中位数 `d_med`，必须减去**手掌中心在相机系下的固定标称深度 $d_{\text{palm}}$** | 消除手指伸曲遮挡导致的物体表面 $\Delta D$ 整体飘移 |
| **约束 2** | 模块 2 & 3 | `E_vis` 保留未归一化特征 $z_{\text{raw}} \in \mathbb{R}^{128}$ 供 Replay Buffer 与 $\Delta g_{\omega_2}$ 做线性残差累加，仅在计算内积/探针/送入策略前做**无参 $L_2$ 归一化** | 防止 $\Delta g_{\omega_2}$ 多步 rollout 模长漂移与非线性畸变 |
| **约束 3** | 模块 3 & 4 | 目标图 $I_{\text{goal}}$ 统一定义为**“五指张开（`q_open_palm`）将物体按目标朝向 $R_g$ 托在掌心”**的真实同域图像 | 消除仿真悬空纯黑背景目标图在真机无法拍摄的 OOD 鸿沟 |
| **约束 4** | 模块 2 | 所有资产尽量赋予非对称多色块纹理；对仍具旋转对称群 $\mathcal{G}_{\text{sym}}$ 的几何体，损失对 $\arg\min_{S \in \mathcal{G}_{\text{sym}}}$ 对齐 | 防止圆柱/无纹理正方体相同视觉图像对应多个相互冲突的旋转标签 |
| **约束 5** | 模块 4 | 多物体并行仿真优先使用参数化 `geom_size` 变体或按环境屏蔽未激活网格的 `contype/conaffinity` 与 `geom_rgba[..., 3]=0` | 守住单张 RTX 4090 `2000+ FPS` 采集吞吐 |

---

## 一、模块 1：4 通道 `Masked RGB + ΔD` 输入与编码器输出契约

### 1.1 预处理函数 `build_rgbd_4ch(rgb_bchw, depth_m_b1hw, d_palm_b111)`（仿真/真机共用）
1. **前景与闭运算**：
   $$\text{fg\_raw} = (D > 0.04\text{ m}) \land (D \le 0.25\text{ m}), \qquad \text{fg} = \operatorname{close}_{5\times 5}(\text{fg\_raw})$$
   - 仿真训练期施加小概率随机空洞、深度传感高斯底噪 $\sigma_D = 1.5\text{ mm}$ 与边缘 dropout；RGB 背景 (`~fg`) 施加 Episode 级结构化桌面/鼠标/线缆杂物增强。
2. **相对手掌标称深度第 4 通道（执行约束 1，禁用 `d_med`）**：
   - 由左腕部 D405 外参实时计算掌心标称参考点在相机光学系下的深度标量 $d_{\text{palm}}$：
     $$d_{\text{palm}} = \big(R_{\text{cam}\leftarrow\text{hand}}(\delta R_{\text{ext}}) \, p_{\text{palm\_center}} + t_{\text{cam}\leftarrow\text{hand}}(\delta t_{\text{ext}})\big)_z$$
     - 仿真中 $\delta R_{\text{ext}}, \delta t_{\text{ext}}$ 与每局外参随机化（预训练 `±35mm / ±8°`）严格同步；
     - 真机中采用标定好的 `revo3_u21_left_d405_extrinsics.json` 计算常数 $d_{\text{palm}}$。
   - 归一化深度通道：
     $$\Delta D = \operatorname{clamp}\!\left(\frac{D - d_{\text{palm}}}{0.05\text{ m}},\, -1.0,\, 1.0\right) \cdot \text{fg}$$
3. **拼接与分辨率**：
   - 将 `[rgb_fg (3), ΔD (1)]` 拼接并双线性插值至 **`(B, 4, 96, 128)`**（比单方块 `120×160` 减少 36% 光追像素开销）。

### 1.2 `VisualEncoder`（$z_{\text{raw}}$ 与无参单位向量分离，执行约束 2）
- 骨干网首层升级为 `Conv2d(4, 32, kernel_size=3, stride=2, padding=1)`，输出特征图 `(B, 128, 12, 16)`。
- 接去质心平移鲁棒 `SpatialSoftmaxProjHead`（`centroid(2) + centered (du_c, dv_c, su_c, sv_c) + ln_kp + ln_reg` -> MLP -> `d_z = 128`），输出**未归一化特征 $z_{\text{raw}} \in \mathbb{R}^{128}$**。
- 下游提供无参纯函数视图：
  $$\hat{z}_{u} = \operatorname{unit\_vec}(z_{\text{raw}}) = \frac{z_{\text{raw}}}{\max(\|z_{\text{raw}}\|_2,\, 10^{-8})} \in \mathbb{S}^{127}$$

---

## 二、模块 2：多物体离线 `E_vis` 预训练（连续对比对齐 + 对称消歧）

### 2.1 多物体资产池（32 训练 + 8 OOD 测试）
- **参数化基本体（17 族，每局叠加 `±15%` 连续尺寸扰动）**：
  - 长方体（扁盒、长条、近正方，覆盖 `42 ~ 78 mm`）、正方体（保留 **15% 采样权重**给 56.7mm 真机二维码方块）、椭圆/正圆柱、椭球、胶囊、L/T 双盒拼接体。
- **真实日常网格（15 训练 + 8 OOD 测试，源自 `benchmark50_real_raw/objects/`）**：
  - 筛选最长边 `42 ~ 78 mm` 适配左手的物体，预处理简化碰撞凸壳与 `< 2000` 面片视觉网格，并预先采样物体规范系表面 `16` 个最远点构成固定形状指纹。
- **对称性消歧（执行约束 4）**：
  - 默认给所有基本体分配**非对称多色块纹理**；对 25% 无纹理纯几何样本及存在已知离散/连续对称群 $\mathcal{G}_{\text{sym}}$ 的物体，训练期计算当前姿态 $R_t$ 与目标姿态 $R_g$ 的最优群等价对齐元素：
    $$S^* = \arg\min_{S \in \mathcal{G}_{\text{sym}}} d_\theta(R_t S,\, R_g), \qquad d_\theta^* = d_\theta(R_t S^*,\, R_g), \qquad R_{\text{rel}}^* = R_g (R_t S^*)^\top$$

### 2.2 同域掌上目标图 $I_{\text{goal}}$ 采集与三合一损失（执行约束 2 & 3）
- 每次采样同局光照/外参下的连续带手双帧 $(x_{t-1}, x_t)$，以及同物体在**五指张开掌托配置 `q_open_palm` + 目标姿态 $R_g$ + 相同 `base_cradle`/背景分布**下渲染的无遮挡目标图 $x_g$。
- 编码得到 $z_{\text{raw}, t-1}, z_{\text{raw}, t}, z_{\text{raw}, g}$，分别做无参 $L_2$ 归一化得单位向量 $z_{t-1}, z_t, z_g \in \mathbb{S}^{127}$，最小化：
  $$\mathcal{L}_{\text{pretrain}} = \mathcal{L}_{\text{cont}} + \mathcal{L}_{\text{dir\_rel}} + \mathcal{L}_{\text{phys}}$$
  1. **连续对比角度对齐损失 $\mathcal{L}_{\text{cont}}$**（$\alpha = 1.5, w_{\text{cont}} = 2.0$）：
     $$\mathcal{L}_{\text{cont}} = w_{\text{cont}} \Big( \langle z_t, z_g \rangle - \exp\!\big(-\alpha \, d_\theta^*\big) \Big)^2$$
  2. **手掌系有向相对旋转探针 $\mathcal{L}_{\text{dir\_rel}}$**（消去物体任意局部坐标系并保留旋转轴正负方向）：
     $$\hat{r}_{\text{rel}} = \text{MLP}_{\text{rel}}\big([z_t,\, z_g,\, z_t - z_g,\, z_t \odot z_g]\big), \qquad \mathcal{L}_{\text{dir\_rel}} = \|\hat{r}_{\text{rel}} - \text{rot6d}(R_{\text{rel}}^*)\|_2^2 + 1.5 \|\hat{R}_{\text{rel}} - R_{\text{rel}}^*\|_F^2$$
  3. **跨物体通用物理重建探针 $\mathcal{L}_{\text{phys}}$**：
     - $\text{MLP}_{\text{geom}}(z_t) \to (\hat{p}_t \in \mathbb{R}^3,\, \hat{b}_t \in \mathbb{R}^3)$ 监督掌心系质心位置与包围盒尺寸 $[l, w, h]$；
     - $\text{MLP}_{\text{vel}}([z_{t-1}, z_t]) \to (\hat{v}_t \in \mathbb{R}^3,\, \hat{\omega}_t \in \mathbb{R}^3)$ 监督双帧瞬时线速度与角速度：
     $$\mathcal{L}_{\text{phys}} = 100 \|\hat{p}_t - p_t\|_2^2 + 50 \|\hat{b}_t - b\|_2^2 + 0.05\big(\|\hat{v}_t - v_t\|_2^2 + \|\hat{\omega}_t - \omega_t\|_2^2\big)$$
- **离线门控指标**：在 8 个未见 OOD 物体验证集上要求 $\text{corr}(\langle z_t, z_g \rangle, e^{-\alpha d_\theta^*}) > 0.92$、`MLP_rel` 相对旋转误差 `< 12°`；在真机 56.7mm D405 序列上相对旋转误差 `< 15°`。达标后**丢弃所有探针并彻底冻结 `E_vis`**。

---

## 三、模块 3：多物体 `2000+ FPS` 仿真底座与线性空间 $\Delta g_{\omega_2}$

### 3.1 高吞吐多物体物理与目标图渲染（执行约束 3 & 5）
- **单体多槽位掩码门控**：在单个 `cube` 自由刚体上绑定参数化基本体槽位与精简凸网格槽位：
  - Reset 时仅对选中槽位开启 `contype/conaffinity` 与真实尺寸/视觉 `rgba[..., 3]=1` 并写入精确质量/主转动惯量 `body_inertia`；
  - 其余未激活槽位 `geom_size` 缩至 `0.5mm`、清零碰撞掩码并置 `geom_rgba[..., 3]=0`（直接触发 `mujoco_warp` `render.py` 提前 `continue` 跳过光追）。
- **伴随 `GoalObjectRenderer`**：独立轻量化无碰伴随环境（固定 `q_open_palm` 左手模型 + 同款 `base_cradle` + 同外参/光照随机化参数），仅在 `d | reached | timed_out` 环境按需渲染 $I_{\text{goal}}$ 计算 $z_{\text{raw}, g}$，单步开销 `< 0.5 ms`。

### 3.2 特权几何上下文 $\xi_{\text{obj}}$ 与无归一化残差世界模型（执行约束 2）
- 在环境上下文 $\xi$ 中拼入 **16 维特权物体几何描述符 $\xi_{\text{obj}}$**：
  $$\xi_{\text{obj}} = \big[\, b_{l,w,h}\;(3),\;\; m\;(1),\;\; I_{xx,yy,zz}\;(3),\;\; \mu_{\text{obj}}\;(1),\;\; \phi_{\text{pts\_pca}}\;(8) \,\big]$$
- **`RGBReplayBuffer` 存储原始向量**：`z` 字段存未归一化 $z_{\text{raw}, t} \in \mathbb{R}^{128}$，目标字段扩展为 `g` 存储 $z_{\text{raw}, g} \in \mathbb{R}^{128}$（`700×512` CPU Replay 增量仅 ~`180 MB`）。
- **线性空间残差预测 $\Delta g_{\omega_2}$**：
  $$\hat{z}_{\text{raw}, j} = z_{\text{raw}, 0}.\text{detach}() + \Delta g_{\omega_2}\big([\Delta \hat{s}_j,\, \hat{s}_j,\, z_{\text{raw}, 0}.\text{detach}(),\, \xi_{\text{norm}}]\big)$$
  - `fc_out` 保持严格全零初始化；
  - $\mathcal{L}_{\text{vis}}$ 直接用归一化后的 $\hat{z}_{u, j} = \operatorname{normalize}_2(\hat{z}_{\text{raw}, j})$ 与 $z_{u, j} = \operatorname{normalize}_2(z_{\text{raw}, j}).\text{detach}()$ 计算 MSE（等价余弦距离）并可选附加 $\lambda_{\text{raw}} \|\hat{z}_{\text{raw}, j} - z_{\text{raw}, j}\|_2^2$（$\lambda_{\text{raw}}=0.1$）稳住未归一化空间尺度。

---

## 四、模块 4：图像目标条件策略 $\pi_\theta(z_{\text{goal}})$ 与短时序抗遮挡

- **观测构造（严格零特权，继承全部底层修复）**：
  - 历史滑窗长度 `L = 6`（覆盖 `0.3 s` 完整手指拨动遮挡窗口），每帧存 `[o_prop_t (42: q_meas - q_default, cmd - q_default), z_{u, t} (128)]`，严格执行每步前 `rec.clear()` 与非超时掉落监督。
  - 当前步策略拼接滑窗展开向量与归一化对齐特征：
    $$u_{\text{goal}} = \big[\, z_{u, t},\;\; z_{u, g},\;\; z_{u, t} - z_{u, g},\;\; z_{u, t} \odot z_{u, g},\;\; \langle z_{u, t}, z_{u, g} \rangle \,\big] \in \mathbb{R}^{513}$$
    其中无论在想象 rollout（$\hat{z}_{u, t} = \operatorname{normalize}_2(\hat{z}_{\text{raw}, t})$）还是实采/真机（$z_{u, t} = \operatorname{normalize}_2(z_{\text{raw}, t})$），全部先过同一无参 $L_2$ 归一化再喂入全线性 `LayerNorm + ELU` 策略网络，100% 兼容 `TrajectoryGradTracker` 逐轨迹 `10×` 中位数梯度裁剪。
- **真机部署流程**：上机先以张开五指 `q_open_palm` 托举目标物体按期望朝向拍一张 1 秒目标帧计算冻结 $z_{\text{raw}, g}$（自动锁定单位化目标）；运行期以 20 Hz 流式读取 D405 `(RGB, Depth)` 与 `q_meas, cmd`，零外参标定、零 FoundationPose、零特权依赖即可闭环重定向任意同尺寸类别物体。
