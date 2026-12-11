# Visual SuperMimic 方案复核与实现

2026-12-06。复核了 [问题分析](visual-supermimic-problem-analysis-20261206.md) 和 [改造方案](visual-supermimic-solution-plan-20261206.md)，并在 GPU 6 验证了可独立启用的改动。

## 2026-12-07 当前结论

现有视觉 Encoder、因果 GRU、纯隐空间残差世界模型、共享 Decoder 与 20 步 Actor BPTT 已通过独立部署和梯度核验。24 个物体、完整动力学随机化、目标转角 25°～55°、六秒闭环的开发集最好为 **29/384（7.55%）**，目标须在 0.25 rad 内连续两步。独立的 3,072 局验收还没运行。 [任务协议](../runs/own_visual_goal80_20261205/protocol.json) · [开发集选型](../runs/strict_latent512_20261206/paired_gait_release/late_start_online/development_selection.json)

世界模型在晚抓姿上同时高估小动作转动、低估不同动作造成的转动差。对 70 个复跑稳定的动作对，真实后续图像和本体信号经过原 Encoder、GRU、共享 Decoder，转动方向判对 50 个，纯盲推判对 31 个。原部署 Actor 对图像目标及实测反馈都有可测响应，六秒轨迹中的实际指令在后半段趋于稳定。动作对的实测结果支持优先验证世界模型的动作响应，同时用真实闭环衡量 Actor 是否找到有效纠偏。 [真实观测与盲推对照](../runs/strict_latent512_20261206/paired_gait_release/settled_grasp/observed_response.json) · [Actor 实测反馈](../runs/strict_latent512_20261206/paired_gait_release/settled_grasp/actor_feedback.json)

| 160 轮对照 | 对照命中 | 实验命中 |
| --- | ---: | ---: |
| 增加晚期 Stage 2 窗口 | 18/384 | 17/384 |
| 低转动相对姿态监督 | 20/384 | 21/384 |
| 优先回放可重复转动动作 | 20/384 | 19/384 |
| Stage 2 监督长度由 17 步到 20 步 | 16/384 | 24/384 |
| 相同训练交互量下从 48 到 96 并行环境 | 20/384 | 14/384 |
| 容差附近的目标距离监督 | 21/384 | 20/384 |

96 环境的更大采集量长训从 29/384 权重开始，480 轮采集 368,640 个训练环境步。第 80、160、320、480 轮闭环分别命中 16、15、15、13/384。当前仍沿用 29/384 权重，Stage 2 的容差附近监督对照已启动。 [逐项记录](../runs/strict_latent512_20261206/STATUS.md) · [480 轮闭环](../runs/strict_latent512_20261206/paired_gait_release/larger_collection_online/comparison.json)

延后 Stage 3 后，实验 160 轮命中 26/384，早更新对照为 21/384。只更新 Stage 2 的第 80 轮，Actor 权重完全相同，六秒闭环仍由起点 29/384 降到 21/384。Encoder 和 GRU 的表征变化会改变既有 Actor 的行为。已开始验证 Stage 2 能否在更新物理预测时保住相同公开输入上的原指令。 [冻结 Actor 诊断](../runs/strict_latent512_20261206/paired_gait_release/actor_start_delay_online/frozen80/comparison.json) · [更新时点对照](../runs/strict_latent512_20261206/paired_gait_release/actor_start_delay_online/comparison.json)

## 复核判断

| 文档判断 | 代码和实验支持的结论 |
| --- | --- |
| GPU Replay 重复存静态目标图 | 成立。每帧 `[RGB, ΔD]` 是 48 KiB，旧实现每个环境每步存当前帧及两张目标图。改为 CPU 环形存储时，可以把同回合的目标图合并，按批固定内存传回 GPU。更大规模的 FPS 和峰值内存需要单独测量。 |
| 前 192 维 GRU 被锁死 | 这些维度初始化时偏向当前视觉帧，权重仍参与优化。重编码后的角速度差异偏小，测量同时经过视觉编码、GRU 和共享解码器。标准 GRU 初始化、全状态投影和扩容都能单独做对照。 |
| 世界模型对短程动作差异不敏感 | 匹配起点的分支实验支持这个问题。原预测损失优化绝对物理量，增量辅助项可直接监督相邻两步的旋转和角速度变化。网络尺寸是否构成瓶颈，需要用同一批实测分支比较。 |
| 目标读出误差和 Critic 都影响 BPTT | 目标读出误差可大于命中容差，值得测。梯度截断比例记录自举梯度触发上限的频率，单凭该比例无法估计价值拟合误差。真值目标、真值起始锚点和特权 Critic 会改变当前约定的 Stage 3 训练口径。 |

## 已实现

- [Replay 和 Stage 2](../image_goal_latent/learning.py) 支持 CPU 环形存储、目标图按回合去重、采样后固定内存传输。回放覆盖旧数据时，整局最后一条记录移除后才回收目标图。绝对状态重建保留原尺度，新增带有效步掩码的 SO(3) 测地线增量和角速度增量损失。两项各按实测单步 RMS 归一化，带尺度下限。
- [训练入口](../image_goal_latent/train.py) 支持不同尺寸的 GRU、世界模型、共享 Decoder 和 latent Critic。可以独立设置视觉一致性权重、Critic 批量和更新次数。支持普通 GRU 初始化、全隐空间到视觉目标读出的投影、eager 视觉训练和导出时 trace。`--actor-goal-interaction` 复用已有的差值与逐元素乘积交互。
- Stage 3 使用图像目标和公开观测得到的重置锚点，保留 `H=20`、Grad-Clamped Critic 和 Stall Truncation。部署包仅含 Encoder 和 Actor。 [验收协议](../runs/own_visual_goal80_20261205/protocol.json) · [血缘审计](../runs/code_review_20261206/smoke15_verified/lineage.json)

| 模块 | 当前选型的张量 |
| --- | --- |
| 视觉与时序编码 | 单帧掌心张量 `[B,4,96,128]`，本体与上一动作 `[B,63]`，GRU 隐状态 `[B,512]` |
| 目标与控制 | 同一视觉主干输出目标特征 `[B,192]`，Actor 读入合计 704 维，输出 `[B,21]` |
| 隐空间与共享解码 | 世界模型读入 512 维隐状态和 21 维动作，输出 512 维残差。共享 Decoder 输出 57 维物理量和一个掉落 logit |
| 训练轨迹 | Stage 2 采样 `K+1` 帧用于 `K` 步预测。Stage 3 用一组公开起点和目标图在隐空间内滚动 20 步 |

## GPU 6 验证

本次用 12 个环境做 15 轮冒烟，前 4 轮预热世界模型。配置包含 512 维隐状态、三层 1024 宽的 transition、两层 512 宽的共享 Decoder、Stage 2 的 `K=8` 和 Stage 3 的 `H=20`。Critic 每轮做 2 步更新。完整参数记录在 [settings.json](../runs/code_review_20261206/smoke15_verified/settings.json)。

| 指标 | 结果 |
| --- | ---: |
| `state_recon_loss`，首轮 → 末 5 轮均值 | 0.4028 → 0.2819 |
| `multi_step_pred_loss`，首轮 → 末 5 轮均值 | 0.4250 → 0.2859 |
| `actor_grad_norm`，末 5 轮均值 | 0.6409 |
| `wdir`，全程干净采集步 | −0.0345 rad/s |
| 采集 / 端到端吞吐 | 272.3 / 97.0 环境步/秒 |
| 训练期命中 / 掉落 | 0 / 0 次 |

82 项单测通过。从新检查点续跑一次更新并成功导出。用 48 组独立传感器输入核对，独立进程和训练模型的动作及记忆差异均为 0。单独用第 20 步的物理奖励反传，首步动作梯度范数为 `9.49e-6`，冻结参数的梯度写入数为 0。256 维旧检查点也通过同一验证。 [训练报告](../runs/code_review_20261206/smoke15_verified/report.json) · [首步梯度与独立部署核对](../runs/code_review_20261206/smoke15_verified/bptt_check.json) · [续跑报告](../runs/code_review_20261206/resume1/report.json)

冒烟验证了训练、梯度和部署链路。本次没有测新模型的留出动作排序与正式任务成功率。损失下降和最终命中率之间仍缺对应实验。

## 后续实测

512 维组和 20 步可达目标组均已完成同场闭环选型，仍未显示稳定的命中提升。后者第 480 轮命中 13/384，同场参考策略命中 16/384。这轮仅使用选型种子，正式 3,072 局种子仍保留。 [训练和评估记录](../runs/strict_latent512_20261206/STATUS.md)

在 46 个有明确动作差异的留出抓姿上，用图像目标配合实测末步旋转排序能选对 42 对。用真值目标配合世界模型的预测旋转只能选对 17 对。目标读出的平均角误差仍约为 21°，但这组替换实验支持进一步修正世界模型的动作排序。已有成对图像奖励的训练对照，以及将 Stage 2 动作排序监督从 8 步延长到 20 步的对照。两组均沿用原三阶段方法、公开观测和图像目标。 [复跑替换对照](../runs/strict_latent512_20261206/horizon_aligned_hindsight/held_optics_vs_model.json)

单方块机制对照现已接入训练、实测动作采集和评估。实际仿真验证了零延迟、零编码器偏置以及掌心和目标图像的正常推理。800 轮训练采用新的正交 Actor 和既有视觉预训练权重，前 500 轮逐步提高训练目标难度。完整物体池的正式验收配置保持独立。 [诊断预检](../runs/strict_latent512_20261206/single_cube_nominal/visual_preflight.json) · [运行记录](../runs/strict_latent512_20261206/STATUS.md)

## 完整任务与改动取舍

目前最佳选型检查点在 24 物体、25°～55°、六秒闭环条件下命中 27/384（7.0%）。按分析方案增加模型容量、延长监督、改善掉落样本覆盖后，完整物体续训第 160、320 轮分别命中 15/384。命中前掉落从原最佳的 42 次降至 25、22 次。继续使用用户指定的图像目标、共享解码器、20 步 BPTT 以及 Grad-Clamped Critic。正式 3,072 局种子仍保留。 [最佳选型](../runs/strict_latent512_20261206/signed_axis_curriculum/full_object_dev_800/report.json) · [完整物体续训](../runs/strict_latent512_20261206/full_pool_continuation/evaluation_comparison.json)

实测支持同时检查动作数据和模型。正、负 Y 各有 65 个同快照抓姿。每个抓姿 17 个候选动作，按两次仿真执行的实测姿态挑选，两边各 4 个抓姿能在一秒内持稳命中。第 800 轮模型按 Actor 训练目标选择，两边各命中 2 个。增加 Stage 2 的 Y 轴动作差监督，完整物体选型从同配置对照的 8/384 提高到 16/384，低于原最佳 27/384。独立留出动作库的动作排序收益变化区间包含 0。 [同快照正 Y](../runs/strict_latent512_20261206/value_horizon_diagnostic/matched_pulse_choices_selected800_y+.json) · [训练对照](../runs/strict_latent512_20261206/full_pool_axis_response/evaluation_comparison.json) · [独立留出动作](../runs/strict_latent512_20261206/value_horizon_diagnostic/axis_response_variant_vs_control_held_motion.json)

在这批同快照动作中，加入截断 Critic 自举只改变了 11/355 对高重复性动作的局部梯度排序。完整物体续训回退后做交叉部署，原 Actor 配续训 Encoder 命中 22/384、命中前掉落 41 次，续训 Actor 配原 Encoder 命中 12/384、掉落 20 次。固定原 Encoder 只替换 Actor，192 个匹配抓姿的命中差为 −3.91 个百分点，95% 区间 −6.77 至 −1.04。当前闭环回退更多跟随 Actor 的变化。GPU 6 已开始对照较小的 Actor 学习率，保留 V12 和 20 步 BPTT。 [Critic 局部梯度比较](../runs/strict_latent512_20261206/value_horizon_diagnostic/matched_pulse_bptt_critic_comparison.json) · [交叉部署闭环](../runs/strict_latent512_20261206/encoder_actor_swap/comparison.json) · [GPU 6 后续记录](../runs/strict_latent512_20261206/STATUS.md)

较小学习率组已跑完。第 40、80、160 轮分别命中 19、22、14/384，减少了动作饱和，暂未带来稳定的命中收益。进一步加入 Stage 2 的局部动作导数监督。它用同快照物理动作对给旋转导数提供近似标签，直接校准 Actor 在纯隐空间中依赖的动作梯度。97 项单测及 GPU 6 的 20 轮冒烟已通过，独立核验首步动作梯度为 5.18e−5，冻结参数梯度写入为零。160 轮闭环对照已启动。 [较小学习率复跑](../runs/strict_latent512_20261206/lower_actor_lr/comparison.json) · [动作导数冒烟核验](../runs/strict_latent512_20261206/axis_derivative/verify_smoke20.json)

局部导数监督在第 80、160 轮分别命中 22、21/384，同配置对照分别为 22、14/384。独立留出库中的正 Y 动作，真实平均转动 +21.65°，第 160 轮世界模型预测均值 +1.50°。这项改动仍未解决正向转动的幅度低估。 [第 160 轮闭环](../runs/strict_latent512_20261206/axis_derivative/evaluation_comparison.json) · [独立物理分支](../runs/strict_latent512_20261206/axis_derivative/held_response.json)

Stage 3 新增因果 GRU 记忆刷新。用当前 Encoder 重算采样起点之前最多八个公开观测帧，并在首帧仍留在回放时更新奖励锚点。第 160 轮命中 24/384，同配置对照为 14/384，191 个匹配抓姿的命中差 +2.62 个百分点，95% 区间 +0.52 至 +4.71。原最佳命中 27/384，刷新组命中前掉落少 17 次。98 项单测与独立部署、BPTT 核验通过。这个检查点已排入 480 轮续训，用额外三个开发种子复核。 [GRU 刷新闭环](../runs/strict_latent512_20261206/actor_memory_refresh/evaluation_comparison.json) · [长训脚本](../runs/strict_latent512_20261206/actor_memory_long/run_gpu6.sh)

在六个视觉策略都拥有相同物理起点和目标图的 376 个开发回合中，即使事后挑选策略，也只命中 44 局。260 局至少有一个策略转够总角度却从未进入目标容差，其中 142 局沿任务轴的投影仍不足。GRU 刷新组的前 20 步真实转角均值 31.09°，冻结世界模型按完全相同的动作盲推得到 13.72°。在 64 个正 Y 目标回合上，图像目标主轴符号全对，策略实际沿正 Y 的平均进展为 −14.55°。 [六策略覆盖](../runs/strict_latent512_20261206/value_horizon_diagnostic/policy_six_checkpoint_coverage.json) · [闭环动作盲推](../runs/strict_latent512_20261206/actor_memory_refresh/executed_rotation.json)

Stage 2 新增按六个带符号转轴抽样，将 35% 的回放配额分给真实发生过持续转动的窗口。用 384 个已记录闭环回合的真实姿态序列验证，80 批采样中各方向共抽到 95 至 112 个有效窗口。100 项单测通过。这个实验的独立部署和闭环效果由 GPU 6 的排队任务验证。 [实测回放预检](../runs/strict_latent512_20261206/stage2_signed_turn_replay/real_replay_preflight.json) · [Stage 2 对照](../runs/strict_latent512_20261206/stage2_signed_turn_replay/run_gpu6.sh)

GRU 刷新续训的三个检查点在原开发集命中 16、13、9/384，均低于起点的 24/384。额外三个开发种子上，GRU 刷新起点命中 19/384，原最佳命中 17/384，命中前掉落分别为 28 和 59 次。同一批前 20 步轨迹的真实转角为 31.09°，盲推估计 13.72°，用当时真实观测重新编码并解码也只有 12.07°。该结果支持同时改善观察支路和盲推支路对少见大转动的监督。 [续训原开发集](../runs/strict_latent512_20261206/actor_memory_long/development_paired_comparison.json) · [新开发种子](../runs/strict_latent512_20261206/actor_memory_long/new_development_comparison.json) · [同端点双支路对照](../runs/strict_latent512_20261206/actor_memory_refresh/executed_rotation.json)


## 进一步验证

| 完整物体开发对照 | 命中 | 命中前掉落 |
| --- | ---: | ---: |
| 原最佳选型 | 27/384 | 42 |
| GRU 刷新 | 24/384 | 25 |
| GRU 刷新 + 六轴转动回放 | 23/384 | 29 |
| 六轴回放 + 真实观测相对姿态损失 | 24/384 | 23 |
| 真实观测监督 + 实测转动档案 | 26/384 | 32 |

单纹理方块、标称动力学的诊断组最好命中 32/382 个配对目标，全部尝试为 32/384。第 8 步独立动作排序判对 636/1,005 个有实际差别的动作对。同一抓姿有多个动作对，数字只用于定位短窗预测瓶颈。单方块本身仍远低于 80%。 [单方块闭环](../runs/strict_latent512_20261206/single_cube_nominal/diagnostic_evaluation.json) · [动作排序](../runs/strict_latent512_20261206/single_cube_nominal/action_rank_800.json)

加强真实观察支路后，190 个同物理、同图像抓姿的命中差为 +0.26 个百分点，95% 区间 −1.58 至 +2.11。最新观察监督组的前 20 步实测转动、盲推和真实观测重编码均值分别为 29.51°、20.40° 和 14.86°。正 Y 目标的 64 个完整首段仍平均向反方向转动 13.19°。因此，模型对转幅估计不准、策略产生反向动作都能被独立观测到。 [配置差异](../runs/strict_latent512_20261206/balanced_observed_rotation/settings_delta.json) · [闭环配对](../runs/strict_latent512_20261206/balanced_observed_rotation/evaluation_comparison.json) · [同动作诊断](../runs/strict_latent512_20261206/balanced_observed_rotation/executed_rotation.json)

独立实测窗口上的线性 GRU 读出把大转动的平均估计从 12.26° 拉到 24.79°，姿态误差只从 36.38° 到 36.18°。直接在 RGB-D 主干输出上添加空间网格差也未带来可靠改善。在 139 个留出大转动窗口上，加入跨帧网格的反对称相关使平均误差从 31.28° 降到 28.26°，按抓姿计算的改进区间为 +0.07 至 +5.89°。这项诊断支持继续测试时序表征，证据来自离线读出。 [GRU 读出](../runs/strict_latent512_20261206/actor_memory_refresh/observed_rotation_recoverability.json) · [跨帧相关读出](../runs/strict_latent512_20261206/actor_memory_refresh/spatial_motion_correspondence_probe.json)

新增实测转动档案把两份视觉策略产生的 502 个完整转动窗口保留下来。两组保持相同的模型初始化、在线回放、Critic 和 Actor 训练设置，实验组仅在 Stage 2 增加该档案的共享状态监督。101 项单测和 GPU 6 的 20 轮冒烟通过。首步动作梯度为 6.10e−5，冻结模块参数梯度写入为零。160 轮后命中 26/384，对照为 24/384，配对差 +0.53 个百分点，95% 区间 −1.84 至 +2.89。对相同留出动作，第 8 步盲推姿态误差从 7.80° 降到 7.38°，改善的 95% 区间为 +0.02 至 +0.83°。 [档案统计](../runs/strict_latent512_20261206/recorded_motion/collection.json) · [闭环配对](../runs/strict_latent512_20261206/recorded_motion/evaluation_comparison.json) · [留出动作误差](../runs/strict_latent512_20261206/recorded_motion/held_paired_rotation_comparison.json) · [BPTT 核验](../runs/strict_latent512_20261206/recorded_motion/verify_160.json)

在 347 个留出大转动窗口上，联合读取前后两个 GRU 隐状态，把姿态误差从 36.38° 降到 33.84°，判对主转轴方向的次数从 270 到 292。全部 3,559 个窗口的误差从 6.70° 变为 9.50°。单帧二次姿态头在大转动窗口的误差为 42.08°。这支持优先试验跨帧运动表征，局部恢复的结果不能外推到整局命中率。 [留出隐状态读出](../runs/strict_latent512_20261206/actor_memory_refresh/observed_nonlinear_rotation.json)

额外三个开发种子上，档案组、原最佳、GRU 刷新分别命中 18/384、17/384、19/384，命中前掉落为 32、59、28 次。按既定开发选型标准，原最佳检查点保留，正式 3,072 局验收仍未执行。 [额外开发闭环](../runs/strict_latent512_20261206/recorded_motion/new_development_comparison.json)


## 双端点转动监督

跨帧转动读出已作为 Stage 2 辅助监督接入。160 轮后闭环命中 23/384，对照为 26/384，配对区间包含 0。在第 17 步 26 个大转动的留出动作臂中，从真实观测隐状态读出的误差由 33.10° 降到 25.72°。纯隐空间盲推经共享解码的整体误差为 10.88°，对照为 10.82°。此对照说明真实观测里出现的有效转向信息还没充分传入闭环用于优化 Actor 的动态预测。 [闭环](../runs/strict_latent512_20261206/latent_turn_supervision/evaluation_comparison.json) · [同动作留出](../runs/strict_latent512_20261206/latent_turn_supervision/held_paired_errors.json)

训练动作库中只有 9/266 个同抓姿窗口包含能独立复跑达标的两个相反目标。留出库是 3/135。该统计的观测范围为 20 步且使用当前动作候选。对照支持同时改善可达动作采集和方向预测。 [同抓姿覆盖](../runs/strict_latent512_20261206/latent_turn_supervision/reachable_opposite_goal_coverage.json)

新采集覆盖 72 个有匹配动作对的抓姿，两类扰动的首步幅度配平。候选动作组合从一秒延长到两秒时，25° 方向覆盖从 12.23% 到 14.47%，35° 从 3.44% 到 4.69%，在 25°～55° 目标中能两边都复跑达标的抓姿仍为 9/72。原开发集最佳仍为 27/384，验收种子未使用。 [两秒实测覆盖](../runs/strict_latent512_20261206/longer_contact_exploration/coverage.json)


## 动作响应校准与反向目标实测

用同起点动作对校准了潜空间转移，冻结了视觉 Encoder、GRU 和共享解码器。观察方向作为样本权重时，第 17 步转向判对由 256/400 到 271/400，但目标动作排序由 246/387 到 235/387。多方向目标进展监督在短校准中改善了第 20 步排序，三组从相同公开起点训练 Actor 后分别命中 14、20、16/384，低于续训前的 23/384。新增旋转子空间残差已通过 103 项单测和 20 轮在线冒烟，加长校准仍未恢复真实动作的转幅及目标排序。 [动作校准](../runs/strict_latent512_20261206/paired_transition_response/result/comparison.json) · [Actor 闭环](../runs/strict_latent512_20261206/paired_transition_response/closed_loop_comparison.json) · [残差冒烟](../runs/strict_latent512_20261206/paired_transition_response/verify_geometry_smoke20.json)

相同 49 个抓姿分别观察两张反向目标图后，首步关节命令有明显差别，两秒内各自目标稳定命中只有 2/98。使用相同 784 段实测动作做同目标和反向目标的回放对照，独立第 20 步目标排序由 228/390 到 233/390，配对收益区间包含零。当前证据将问题定位到动作如何转化为正确方向的物理旋转，以及数据中可达动作的覆盖。原验收口径和封存种子继续保留。 [反向图采集](../runs/strict_latent512_20261206/opposite_goal_acquisition/comparison.json) · [等轨迹回放对照](../runs/strict_latent512_20261206/opposite_goal_acquisition/replay_comparison.json)

## 梯度方向和动作历史排查

Stage 3 的梯度已经能传到首步动作。用同抓姿、同目标图和等幅命令复跑，正 Y 上沿原 Stage 3 梯度走四步后恢复反馈，第 8 步比反向平均多偏离目标 1.28°，95% 区间为 0.13° 至 2.58°。纯角度梯度也没有平均改善。用该批动作做 Stage 2 校准，正 Y 留出组的 V12 回报排序由 21/43 提到 27/43。两套校准模型续训 Actor 后，完整开发集命中 26/384 和 24/384，原最高仍为 27/384（7.0%）。 [等幅复跑](../runs/strict_latent512_20261206/stage3_action_gradient/y+/comparison.json) · [留出排序](../runs/strict_latent512_20261206/stage3_action_gradient/task_calibration/comparison.json) · [闭环评估](../runs/strict_latent512_20261206/stage3_action_gradient/actor_comparison.json)

世界模型盲推时，最近公开动作能被线性读出的差值明显衰减。加动作历史辅助监督与显式保留动作的残差投影后，第 20 步的可读幅度增大，目标排序由低秩响应组的 256/448 降至 251/448。两套模型都通过 GPU 6 的 20 轮在线冒烟和独立部署检查，105 项单测通过。这一结果把后续判断重点放在同抓姿的动作和转向关系，完整的 3,072 局验收仍保留。 [世界模型对照](../runs/strict_latent512_20261206/stage3_action_gradient/history_projection/comparison.json) · [详细记录](../runs/strict_latent512_20261206/STATUS.md)

在另外四个正 Y 种子的同次采集上，动作历史投影组的梯度第 8 步相对原组多带来 2.32° 的实测进展，95% 区间 +0.70° 至 +4.35°。第 20 步差异区间跨零，三组脉冲都未出现复跑仍达标的动作。该实验说明在固定策略和同一观测条件下，调整 Stage 2 世界模型能改善局部的 Stage 3 梯度方向。 [同抓姿三模型对照](../runs/strict_latent512_20261206/stage3_action_gradient/matched_worlds_y+/comparison.json)

同样续训 96 次 Actor 后，原模型、低秩响应组、历史投影组分别在 384 局完整开发评估中命中 23、21、16 局。固定同一批动作重编码后续真实图像，预测的物体角速度差仍接近零。短程梯度收益没有转成整局达标，且观测支路与盲推支路均存在物体转动读出问题。 [续训对照](../runs/strict_latent512_20261206/stage3_action_gradient/actor_history_comparison.json) · [同动作真图像和盲推对照](../runs/strict_latent512_20261206/stage3_action_gradient/observed_physical_response.json)

已在 Stage 2 接入三步转动差监督，让 Encoder、GRU、世界模型和共享 Decoder 一起拟合两个实测动作臂的转动差。两套 GPU 6 的 20 轮冒烟和独立部署核验通过。实验组在新抓姿上第 4 步观测转角差投影从实测幅度的 20.6% 降至 15.9%，盲推从 5.9% 降至 5.3%。保留该开关供验证，完整任务开发集最高保持 27/384（7.0%）。 [新监督实现](../image_goal_latent/fork_loss.py) · [留出短窗对照](../runs/strict_latent512_20261206/stage3_action_gradient/window_motion/physical_response.json) · [完整运行记录](../runs/strict_latent512_20261206/STATUS.md)

## 固定抓姿的视觉转动校准

在 104 个留出仿真抓姿上，固定相机、手指和物体中心，仅渲染物体转动。现有裁剪和掩码保留约 98.5% 的可见物体像素。训练原视觉编码器和相对旋转读出后，独立的 88 条实际大角度转动轨迹中，第 20 步图像读出误差由 22.67° 至 20.28°，转幅投影由实测的 35% 至 55%。接回真实因果 GRU，63 个正 Y 目标的平均角误差为 19.02°，校准前为 19.06°。图像对的收益需要经过后续闭环验证。 [固定抓姿对照](../runs/strict_latent512_20261206/visual_intervention/optical_support.json) · [真实动作迁移](../runs/strict_latent512_20261206/visual_intervention/calibration/comparison.json) · [因果目标读出](../runs/strict_latent512_20261206/visual_intervention/goal_path_before_online.json)

固定抓姿图像对已接入 Stage 2。105 项单测通过，两套 20 轮冒烟及 160 轮后的独立部署和 BPTT 检查均通过。24 物体完整开发集上，校准组命中 17/384，同配置对照 22/384，现有最佳为 27/384。真实观测和盲推仍有明显差距。相同实测动作在第 8 步的真实观测转角差投影约为实测的三分之一，盲推只达到 8.5% 至 10.9%。 [闭环对照](../runs/strict_latent512_20261206/visual_intervention/online/comparison.json) · [动作分项响应](../runs/strict_latent512_20261206/visual_intervention/online/update160_physical_response.json)

将真实动作图像与固定抓姿渲染混合用于视觉校准后，独立大转动轨迹第 20 步的视觉误差从 22.67° 降至 19.32°，配对改善 3.35°，95% 区间 +0.98° 至 +5.49°。已在 Stage 2 增加对盲推隐状态的光学转动监督，训练时复用该校准读出。 [混合动作留出对照](../runs/strict_latent512_20261206/visual_intervention/mixed_calibration/comparison.json) · [光学转动监督实现](../image_goal_latent/orientation_replay.py)

新增盲推光学约束的两套 GPU 6 冒烟通过。相同留出动作上，实验组第 8 步盲推转角差由实测的 5.5% 到 2.7%，第 20 步由 2.6% 到接近零。现有开发集最佳仍为 27/384，3,072 局正式验收仍封存。 [留出动作对照](../runs/strict_latent512_20261206/visual_intervention/optical_dynamics/physical_response.json) · [独立部署与 BPTT](../runs/strict_latent512_20261206/visual_intervention/optical_dynamics/optical_motion/verify.json)

## 局部转动预测与动作时序

从实测轨迹的多个因果观测起点增加四步盲推监督，20 步留出目标排序由 225/416 到 247/416，相对转角误差从 12.99° 降到 11.68°。只用这些不同世界模型各续训 96 次 Actor，短窗组和等预算盲推对照均命中 24/384。 [短窗校准](../runs/strict_latent512_20261206/transition_refresh/local_windows/comparison.json) · [闭环对照](../runs/strict_latent512_20261206/transition_refresh/actor_local_windows_comparison.json)

从同抓姿交换两个等总量脉冲并固定后续指令，20 步时有 107 对复跑出稳定转动差，平均 12.06°。保留指数动作历史后，隐状态能读出约 87% 的实际命令时序差，物体转动差仍接近零。针对新增结构的 20 轮冒烟、独立部署与首步 BPTT 验证均通过。 [动作时序实测](../runs/strict_latent512_20261206/transition_refresh/order_held/comparison.json) · [历史读出对照](../runs/strict_latent512_20261206/transition_refresh/action_trace/comparison.json) · [完整记录](../runs/strict_latent512_20261206/STATUS.md)

测得前八步合计接触角冲量后，40 个独立动作对中有 37 个读对第 8 步物体转动差的方向半球。只从动作前的公开隐状态和命令预测瞬时冲量差，第 8 步有 20/40 个读对方向，投影约为实测的 0.3%。直接输入公开关节信号做配对冲量诊断，方向为 22/40。当前证据把主要缺口继续缩小到从可见抓姿和动作预测接触响应。 [实测冲量](../runs/strict_latent512_20261206/transition_refresh/impulse_comparison.json) · [公开隐状态读出](../runs/strict_latent512_20261206/transition_refresh/impulse_readout.json) · [关节信号读出](../runs/strict_latent512_20261206/transition_refresh/impulse_paired_readout.json)

## 接触几何与角响应

接触几何作为 Stage 2 辅助监督接入，共享读出同时拟合真实隐状态和盲推隐状态。更新 Encoder 与 GRU 后，第 4 步因果观测中的力臂误差从 20.99 mm 降到 20.66 mm。另一项独立对照用真实机器人模型和公开关节信号计算手指表面，并与视觉解码的物体中心组合。在 1,279 个留出接触上，融合后的力臂 RMSE 从 20.17 mm 降到 18.73 mm。只从动作前的公开隐状态和命令读出瞬时冲量，第 8 步方向为 22/40，投影约为实测的 1.0%。 [接触读出](../runs/strict_latent512_20261206/contact_context/encoder_calibration/comparison.json) · [正运动学对照](../runs/strict_latent512_20261206/contact_context/analytic_contact.json) · [冲量读出](../runs/strict_latent512_20261206/contact_context/impulse_geometry_encoder.json)

GPU 6 的两组 20 轮冒烟均通过独立部署和首步 BPTT 核验。加入接触几何监督后，重建损失从 0.858 降到 0.666，20 步目标动作排序从 232/408 降到 224/408。新增显式接触角残差后，独立冲量组第 4 步的累计方向从 27/52 到 33/52，第 8 步均为 25/45。独立 606 对动作的 20 步排序为无冲量对照 235/408、无结构冲量分支 236/408、显式接触角残差 233/408。这两种改动均保留为可选项。仿真物理量只参与 Stage 2 监督。 [20 步冒烟与复核](../runs/strict_latent512_20261206/STATUS.md) · [角响应配对对照](../runs/strict_latent512_20261206/contact_context/contact_action/comparison.json)

指标口径是 512 维隐状态、完整图像目标特征直接进入 Actor、24 物体、默认全域随机化、25°–55° 和六秒。该分支开发集最高仍为 27/384。较早用 6 维相对旋转作为 Actor 目标输入的分支曾命中 39/384。正式 3,072 局验收种子仍封存。 [直接隐状态 Actor](../runs/strict_latent512_20261206/signed_axis_curriculum/full_object_dev_800/report.json) · [较早的目标读出分支](../runs/own_visual_goal80_20261205/public_feedback/dev_calibrated/report.json) · [评估协议](../runs/own_visual_goal80_20261205/protocol.json)

显式角残差通过正常 20 轮 GPU 6 训练入口、公开传感器独立部署和 BPTT 核验。第 20 步的留出动作排序为对照 214/408、实验 211/408。把八步因果关节历史与视觉隐状态结合，独立第 4 步瞬时冲量方向从 28/50 到 34/50，第 8 步为 21/40，单帧关节基线为 22/40。接触信息改善后仍需在盲推中恢复正确的动作排序。新增接触分支保留为选项，供复跑这些对照。 [显式残差部署](../runs/strict_latent512_20261206/contact_context/contact_action_smoke/contact_action/verify.json) · [公开历史对照](../runs/strict_latent512_20261206/contact_context/impulse_history.json)

## 周期性手指步态与可达数据

完成同快照的 24 物体对照，协调周期与关节打乱周期的每步扰动范数完全匹配，并原样复跑实际命令。119 个起点的原目标超出容差，64 步内原视觉 Actor 可复跑达标 1 个，两类探索候选分别为 7 和 8 个，候选并集为 8 个。126 个有效抓姿中，合并候选能复跑一对相反方向的有 11 个。两种方式各收集 60 个满足同方向、持物且末端转幅要求的 17 步窗口。这些是探索动作库的覆盖数据。 [配对覆盖](../runs/strict_latent512_20261206/matched_finger_cycles/coverage.json) · [窗口档案](../runs/strict_latent512_20261206/matched_finger_cycles/repeated_turn_windows.json)

用 86 个录制窗口校准隐空间转移后，独立 34 个大转动窗口的盲推投影从实测的 3.18% 到 6.17%，平均转角向量误差从 36.71° 到 35.87°。普通任务动作的 20 步排序为对照 234/408、实验 232/408。 [世界模型盲推结果](../runs/strict_latent512_20261206/matched_finger_cycles/world_fit/comparison.json)

两组从相同的 328 个公开起点分别完成 96 次 Stage 3 Actor 更新。标准 24 物体六秒闭环命中为对照 22/384、录制窗口组 23/384。配对差 +0.26 个百分点，95% 区间 −2.09 至 +2.62。两组独立部署与 BPTT 核验通过。本轮最佳检查点仍保留在 27/384，正式验收未运行。 [闭环配对](../runs/strict_latent512_20261206/matched_finger_cycles/actor_comparison.json) · [实验部署核对](../runs/strict_latent512_20261206/matched_finger_cycles/actor_cycle/verify.json)

## 同回合早晚抓持与松指

从相同的连续回合保存第 8、24 步快照，共有 103 个配对抓姿，覆盖 20 个物体。相同的探索步态施加后，关节每步平均 RMS 移动由 0.865° 降到 0.482°，20 步后相反步态产生的可重复物体转动差由 10.50° 降到 3.92°。去掉六步前缀本身带来的转动后，25° 目标网格覆盖从 7.93% 降到 2.34%，配对差 −5.59 个百分点，95% 区间 −7.32 至 −4.05。在晚期短暂松指后，可重复转动差平均升到 5.75°，两组均只复跑达标 1/99 个原目标。 [同回合复跑与可达覆盖](../runs/strict_latent512_20261206/paired_gait_release/coverage.json)

用当前开发集最佳模型从同一公开前缀盲推 20 步，无松指对照的两臂关节位移差从早期实测 2.73° 被压到模型的 0.60°，晚期为实测 1.83°、模型 0.44°。模型物体转动差的方向分别判对 70/155 和 56/111。公开关节活动能粗分同回合的早晚可动性，同一时点的细分动作仍较难排序。 [世界模型配对响应](../runs/strict_latent512_20261206/paired_gait_release/world_response.json) · [公开活动读出](../runs/strict_latent512_20261206/paired_gait_release/public_mobility.json)

公开动作的对称剩余范围可以容纳更高幅度的手指周期。46 个新的同回合比较中，晚期 25° 可重复目标网格覆盖从 2.76% 到 6.59%，配对差 +3.83 个百分点，95% 区间 +2.22 至 +5.68。原任务目标从 0/45 到 1/45。已把有界扰动作为可选采集方法接入 Stage 1，在第 30–55 步使用。另一组 Stage 2 校准只加公开关节位移差监督，晚期第 20 步的关节响应投影由实测的 17.88% 到 30.16%，物体转动方向仍为 36/68 和 37/68。 [有界增幅诊断](../runs/strict_latent512_20261206/paired_gait_release/boost/coverage.json) · [关节动作响应](../runs/strict_latent512_20261206/paired_gait_release/joint_fit/comparison.json) · [配对在线训练配置](../runs/strict_latent512_20261206/paired_gait_release/run_headroom_online_gpu6.sh)

0.42 与 0.86 两组各完成正常入口的 20 轮冒烟，通过独立公开传感器部署和 20 步 BPTT 检查。采集过程中确实执行了 475 和 551 个有界步态环境步。GPU 6 随后开始同一初始权重的 160 轮配对长训，完整开发集成功率仍待该批闭环结果。 [对照冒烟](../runs/strict_latent512_20261206/paired_gait_release/headroom_online/control/smoke20/verify.json) · [增幅冒烟](../runs/strict_latent512_20261206/paired_gait_release/headroom_online/boost/smoke20/verify.json) · [在线运行记录](../runs/strict_latent512_20261206/paired_gait_release/headroom_online_state.log)

## 晚期扰动长训结果

完成两组各 160 轮。增幅组标准 24 物体开发集命中 23/384，对照 19/384。191 个匹配抓姿的差为 +1.05 个百分点，95% 区间 −1.05 至 +3.40。超过 20 步才首次命中的分别为 6、3 局。两套世界模型在完全相同起点判断两条实测动作时，用估计图像目标分别判对 170/317 和 171/317，用实测任务目标评分分别为 180/317 和 177/317。新增 Stage 3 晚抓姿采样以增加第 30 步之后的 BPTT 起点，保持公开观测和 20 步盲推。当前开发集最高仍为 27/384，正式验收种子仍封存。 [配对长训](../runs/strict_latent512_20261206/paired_gait_release/headroom_online/comparison.json) · [时间分段](../runs/strict_latent512_20261206/paired_gait_release/headroom_online/progress_timing.json) · [同动作排序](../runs/strict_latent512_20261206/paired_gait_release/headroom_online/common_action_order.json) · [晚采样脚本](../runs/strict_latent512_20261206/paired_gait_release/run_late_starts_gpu6.sh)

晚采样两组的 20 轮冒烟及独立部署和 BPTT 核验通过，Actor 的晚期起点占比从 21.67% 到 55.42%。当前已启动各 160 轮的后续闭环对照。 [冒烟指标](../runs/strict_latent512_20261206/paired_gait_release/late_start_online/smoke_comparison.json) · [长训状态](../runs/strict_latent512_20261206/paired_gait_release/late_start_state.log)

## 晚期盲推与奖励目标参考

用同协议的已执行动作离线重放世界模型。此前最高检查点在第 80–100 步的实际转角均值为 1.63°，盲推为 7.11°；增幅检查点为 1.47° 和 5.46°。191 个匹配抓姿的正反目标图与各自编码特征均能区分。给此前最高检查点准确目标和实际前缀姿态后，第 30 步起的 20 步进展符号仍只判对 115/206，当前图像读出判对 118/206。新增 Stage 2 晚期回放配额，保留原本的成功、掉落和有向转动采样组。 [盲推分段](../runs/strict_latent512_20261206/paired_gait_release/late_start_online/incumbent_phase_dynamics.json) · [目标参考对照](../runs/strict_latent512_20261206/paired_gait_release/late_start_online/incumbent_goal_anchor.json) · [晚期窗口训练脚本](../runs/strict_latent512_20261206/paired_gait_release/run_late_windows_gpu6.sh)

晚期 Actor 起点训练已完成。第 30 步及以后起点占比从 20.77% 增到 58.02%，六秒闭环命中从对照 29/384 降到 19/384。配对差 −2.62 个百分点，95% 区间 −4.97 至 −0.52。两组主要差在前 20 步，首次命中分别为 21 和 13。当前标准开发集选型更新为 29/384，正式验收尚未运行。下一组从这个权重开始，仅改变 Stage 2 世界模型回放的晚期窗口比例。 [配对结果](../runs/strict_latent512_20261206/paired_gait_release/late_start_online/comparison.json) · [选择记录](../runs/strict_latent512_20261206/paired_gait_release/late_start_online/development_selection.json) · [Stage 2 运行状态](../runs/strict_latent512_20261206/paired_gait_release/late_window_state.log)

晚期世界模型回放的两组 20 轮冒烟已通过。第 30 步以后 Stage 2 窗口的实际占比从 23.33% 到 48.33%，两组继续使用相同的 Actor 采样配置。独立部署和 20 步 BPTT 核验通过，GPU 6 已进入首组 160 轮对照。 [冒烟指标](../runs/strict_latent512_20261206/paired_gait_release/late_window_online/smoke_comparison.json) · [训练状态](../runs/strict_latent512_20261206/paired_gait_release/late_window_state.log)

## 后半段停稳与虚假转动

两组 160 轮长训提高了第 30 步以后 Stage 2 回放的比例，从对照 27.81% 到 46.83%。同协议 384 局分别命中 18、17 局，当前最高仍为 29 局。对照和实验第 80–100 步实测平均转 1.58°、1.72°，世界模型盲推 5.13°、7.05°。实验组在 313 个实测转角不足 2° 的窗口中平均只转 0.50°，盲推为 6.98°。在隐空间里重复首步命令，仍预测约 6.98°。因此仅改变晚期回放的比例没有消除模型误差。 [闭环](../runs/strict_latent512_20261206/paired_gait_release/late_window_online/comparison.json) · [恒定命令诊断](../runs/strict_latent512_20261206/paired_gait_release/late_window_online/late_constant_command.json)

当前最高和其续训对照的 164 个全程持物抓姿中，把同一个公开隐状态对应的目标图反转，后半段 Actor 仍输出明显不同的动作。实际相邻指令的 RMS 则由前段的 0.053、0.047 降为 0.010、0.008。交叉更换 27/384 和 29/384 两套检查点的 Encoder 和 Actor，命中分别为 25/384 和 26/384。下一轮在 Stage 2 添加低转动窗口相对姿态监督，先验证是否减少虚假转动，再用完整闭环判断是否带来收益。 [目标换图](../runs/strict_latent512_20261206/paired_gait_release/late_window_online/incumbent_control_goal_response.json) · [组件互换](../runs/strict_latent512_20261206/paired_gait_release/incumbent_crossover/comparison.json) · [具体改动与运行记录](../runs/strict_latent512_20261206/STATUS.md)

低转动相对姿态监督已完成冒烟和两组各 160 轮训练。在同一批实测终点平均只转 0.45° 的 230 条晚抓姿轨迹上，第 160 轮盲推由 4.44° 降到 3.46°。六秒闭环命中由对照 20/384 变为 21/384，配对差的 95% 区间为 −1.85 至 +2.12 个百分点。当前开发集最高仍为 29/384，正式 3,072 局验收保持封存。 [闭环](../runs/strict_latent512_20261206/paired_gait_release/quiet_rotation_online/comparison.json) · [同真实动作的盲推](../runs/strict_latent512_20261206/paired_gait_release/settled_grasp/quiet_treatment160_arms.json)

增加可重复转动动作的回放配额后，六秒命中由 20/384 到 19/384，命中前掉落由 29 次降到 18 次。用 476 个相同实测窗口把 Stage 2 监督长度从 17 步拓展到 20 步，两组各续训 160 轮，命中由 16/384 到 24/384。当前选择仍为 29/384。下一组在同样的训练交互预算下增加并行环境数，检验独立抓姿覆盖的影响。 [重复动作采样](../runs/strict_latent512_20261206/paired_gait_release/response_replay_online/train_comparison.json) · [训练长度对照](../runs/strict_latent512_20261206/paired_gait_release/horizon_replay_online/train_comparison.json)

48、96 并行环境用相同的 61,440 个训练环境步续训，命中分别为 20/384、14/384。增加并行数在这组对照中提高了吞吐，未提高命中。96 环境组以更高采集总量重新从 29/384 权重开始，冒烟已经完成，480 轮长训已启动。 [同训练交互量对照](../runs/strict_latent512_20261206/paired_gait_release/parallel_replay_online/train_comparison.json) · [更大采集量运行记录](../runs/strict_latent512_20261206/paired_gait_release/larger_collection_online/gpu6_state.log)

更大采集量组的第 480 轮命中 13/384。相同公开首帧上，动作相对起点的 RMS 差从第 80 轮的 0.083 到第 480 轮的 0.397。实测动作的早期命中替换实验里，用真实目标与盲推转动没有重现任何真实命中，用真实转动配图像目标则重现 19 次中的 10 次。现已在 Stage 2 加入可独立启用的容差附近目标距离监督，实测目标只用于训练标签。 [闭环](../runs/strict_latent512_20261206/paired_gait_release/larger_collection_online/comparison.json) · [命中替换](../runs/strict_latent512_20261206/paired_gait_release/larger_collection_online/incumbent_blind_hits.json) · [新对照](../runs/strict_latent512_20261206/paired_gait_release/goal_distance_online/gpu6_state.log)
