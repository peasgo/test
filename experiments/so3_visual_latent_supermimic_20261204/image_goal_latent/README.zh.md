# Revo3 多物体图像目标隐空间策略

## 从随机动作层训练的三阶段视觉 SuperMimic

12 月 6 日的直接隐空间 Actor 将 GRU 输出的 256 维状态和共享视觉主干生成的 192 维目标特征拼成 448 维输入，输出 21 维关节动作。动作层重新正交初始化。训练时用单独的目标图像读出确定每段想象的目标旋转，读出在 20 步展开前调用一次。部署包仅含编码器和 Actor。此前 39/384 的策略在动作层前使用了 6 维相对旋转比较头，该成绩属于对照版本。[直接 Actor](deploy.py) · [训练入口](train.py) · [部署与梯度检查](verify_checkpoint.py)

在对照版本上增加 960 轮联合训练并重新评估 384 个六秒目标回合，第 320、640、960 轮分别命中 33、34、20 次，同场复测的原策略命中 36 次。按原选型规则保留了原策略。第 320 轮世界模型在动作干预测试上的角度排序改善没有转化为本次任务命中率提升。[六秒任务选型](../runs/own_visual_goal80_20261205/public_observed/dev/selection.json) · [动作排序](../runs/own_visual_goal80_20261205/public_observed/ranking320.json)

直接 Actor 在 GPU 6 上完成 20 轮冒烟和 9,600 个环境步。末轮状态重建损失 0.2633，多步预测损失 0.2785，Actor 梯度范数 2.479。2,118 个无探索步的目标方向平均角速度为 −0.1415 rad/s，采集吞吐 992 环境步/秒，含训练的吞吐 386 环境步/秒。用 48 组相机观测在隔离进程重放，动作与训练端一致。第 20 步解码转动奖励对首次 Actor 调用的参数梯度为 0.00117，冻结模块梯度写入数为零。[直接版本冒烟](../runs/own_visual_goal80_20261205/public_direct/smoke20/report.json) · [部署及梯度检查](../runs/own_visual_goal80_20261205/public_direct/smoke_verification.json)

直接 Actor 的冒烟检查点在 384 个六秒开发回合命中 9 次，命中前掉落 20 次。按初始目标角度，25°–35° 命中 8/134，35°–45° 命中 1/96，45°–55° 命中 0/154。[直接 Actor 长训前基线](../runs/own_visual_goal80_20261205/public_direct/dev/val_incumbent/report.json)

直接 Actor 的 900 轮训练采集了 604,800 个环境步，端到端吞吐约 379 环境步/秒。末轮状态重建损失为 0.0961，多步预测损失为 0.1004，Actor 梯度范数为 1.05，整段无探索采集的平均目标方向角速度为 −0.0634 rad/s。[直接 Actor 长训报告](../runs/own_visual_goal80_20261205/public_direct/long900/report.json)

在 384 个开发回合中，第 225、450、675、900 轮分别命中 9、7、6、11 次。选中的第 900 轮在六个新种子中命中 **30/768（3.9%）**，39 个回合在命中前掉落。三个 10° 角度区间从小到大的命中数分别为 24/260、4/282、2/226。第 900 轮的第 20 步转动进度梯度可传回第 0 步 Actor，参数梯度范数为 0.000473。[直接版本开发集](../runs/own_visual_goal80_20261205/public_direct/dev/selection.json) · [六个新种子的结果](../runs/own_visual_goal80_20261205/public_direct/progress/report.json) · [所选权重的部署与反传检查](../runs/own_visual_goal80_20261205/public_direct/selected_verification.json)

目标旋转对照从第 225 轮的同一权重和 897 个已记录传感器起点开始，各执行 205 轮冻结模型的 BPTT。两版分别用图像对估计的旋转、生成目标图像时指定的旋转来给共享解码器输出打分。两版的 Actor 都接收相同格式的完整图像特征。编码器、世界模型、解码器、目标读出和 Critic 权重逐张量一致。[权重检查](../runs/own_visual_goal80_20261205/public_direct/late_bptt_lineage.json) · [指定目标的 BPTT 和部署验证](../runs/own_visual_goal80_20261205/public_direct/late_bptt_reference/verification.json)

这组对照使用指定旋转时命中 11/384，使用图像估计时命中 2/384。191 组抓姿条件可配对，差值为 +2.36 个百分点，95% 配对区间为 [0.52, 4.19]。原第 900 轮也命中 11/384，命中前掉落 10 次，作为续训起点。续训的奖励使用渲染目标图像时指定的旋转。回放优先抽取成功前的已观测轨迹，优化目标仍通过共享解码器和残差隐空间模型传入 Actor。[目标旋转对照](../runs/own_visual_goal80_20261205/public_direct/feedback225/selection.json) · [续训入口](../runs/own_visual_goal80_20261205/run_direct_hindsight.py)

在 503 个实际动作分支角误差相差超过 2° 的有效时刻，用相机和本体重新编码的隐状态来判断哪一支更接近目标，命中率为 79.9%。同一份第 900 轮模型从分支起点按已执行动作盲推，隐特征相似度的排序命中率为 43.9%。这两项统计是配对时刻的排序准确率。新训练会在第二阶段加入目标角距离和配对动作结果的隐空间监督。[观测与盲推对照](../runs/own_visual_goal80_20261205/public_direct/latent_goal_probe_imagined.json)

使用指定目标和优先回放的 720 轮训练采集了 483,840 个环境步。在四个新开发种子的 512 个六秒回合中，第 240、480、720 轮分别命中 16、17、15 次，原第 900 轮同场命中 19 次。继续用原第 900 轮作为起点。[续训报告](../runs/own_visual_goal80_20261205/public_direct/command_reference720/report.json) · [同场开发集结果](../runs/own_visual_goal80_20261205/public_direct/dev_hindsight/selection.json)

所选第 900 轮策略在又一批六个种子上命中 24/768（3.1%），43 个回合在命中前掉落，412 个回合转动幅度达到目标角距离减去容差。下一段 630 轮训练在第二阶段用已观测和预测隐状态共同监督目标角距离，并用实际动作分支监督相对排序。[新种子结果](../runs/own_visual_goal80_20261205/public_direct/hindsight_progress/report.json) · [目标隐特征训练入口](../runs/own_visual_goal80_20261205/run_goal_embedding.py)

目标隐特征训练的第 210、420、630 轮在四个开发种子的 512 个六秒回合中分别命中 7、14、12 次，同场原第 900 轮命中 13 次。在先前相同的 503 个配对时刻上，第 630 轮重新编码的排序正确率为 86.3%，盲推排序为 34.2%。下一版的分支采集在短动作扰动后继续执行 Actor 的实时视觉反馈。CPU 检查的三个物理起点都通过原动作复放检查，六组动作分支在扰动后执行了不同的反馈动作。[开发集选型](../runs/own_visual_goal80_20261205/public_direct/dev_goal_embedding/selection.json) · [目标隐特征与盲推](../runs/own_visual_goal80_20261205/public_direct/geometry_00630.json) · [反馈分支检查](../runs/own_visual_goal80_20261205/public_direct/feedback_snapshot_cpu/feedback_contract.json)

目标隐特征的第 420 轮在六个新种子的 768 个回合上命中 24 次，命中前掉落 33 次。有 443 个回合转动幅度达到目标角距离减去容差。闭环分支采集在 GPU 6 上取得 516 组可复放的训练动作对，覆盖 258 个物理起点，另留出 158 组用于检验。在这 158 组中，实际任务回报差超过 0.5 的有 45 组，续训前的世界模型按指定目标给其中 26 组正确排序。[新种子结果](../runs/own_visual_goal80_20261205/public_direct/goal_embedding_progress/report.json) · [采集结果](../runs/own_visual_goal80_20261205/public_direct/feedback_snapshots/collection.json) · [续训前的动作排序](../runs/own_visual_goal80_20261205/public_direct/feedback_snapshots/source_return.json)

在闭环分支的 79 个独立物理起点上，复用同一份冻结的手姿和位置参考复算真实回报。普通世界模型回放和近动作旋转监督分别正确排序 26/45 组，增加近动作的完整任务回报监督后为 25/45。保持 20 步展开时，额外提高前 4 或前 8 步奖励权重，两版都正确排序 26/45，配对回报变化的区间均跨过零。下一轮从 17°–26° 的近目标逐步恢复正常训练分布，六秒评估使用原 25°–55° 目标。[固定参考的动作排序](../runs/own_visual_goal80_20261205/feedback_slope160/fixed_anchor/comparison.json) · [BPTT 目标对照](../runs/own_visual_goal80_20261205/feedback_bptt_objectives.json)

闭环分支续训共采集 483,840 个环境步。第 240、480、720 轮在同一批 512 个开发回合中分别命中 12、13、14 次，续训前的策略命中 10 次。在 253 个可匹配的抓姿对上，第 720 轮的命中率差为 +0.79 个百分点，95% 区间为 [−0.59, 2.17]。选中的第 720 轮在另外六个种子上命中 20/768（2.6%），命中前掉落 34 次。近目标课程已经从这个检查点开始在 GPU 6 上训练，前 600 轮将近目标采样比例从 75% 恢复到常用的 20%，之后再训练 360 轮。[新种子结果](../runs/own_visual_goal80_20261205/public_direct/feedback_progress/report.json) · [配对结果](../runs/own_visual_goal80_20261205/public_direct/dev_continued_feedback/selected_vs_incumbent.json) · [课程训练设置](../runs/own_visual_goal80_20261205/public_direct/curriculum960/settings.json)

以固定物理参考比较近目标课程的第 320 轮和课程起点。45 组明显回报差异中，按指定目标做完整 20 步排序从 26 组正确变为 29 组，选择收益的平均差为 +0.025，95% 区间为 [−0.030, 0.094]。另以相对转角分组增加动作明显的分支采样，动作附近的排序从普通采样的 28/45 变为 29/45，配对收益区间仍跨过零。[课程固定参考对照](../runs/own_visual_goal80_20261205/curriculum320_return_comparison.json) · [动作分支采样对照](../runs/own_visual_goal80_20261205/feedback_sampling160/fixed_anchor/comparison.json)

近目标课程的第 320、640、960 轮在同一批 512 个开发回合中分别命中 14、15、20 次，课程起点同场命中 15 次。在 255 个可匹配的抓姿对上，第 960 轮命中率差为 +0.98 个百分点，95% 区间为 [−0.78, 2.55]。选中的第 960 轮在另外六个种子中按原 25°–55° 指标命中 30/768（3.9%），命中前掉落 44 次。后续接近目标的分支在一段真实抓持观测后生成目标图像，再分别执行两个动作和各自的视觉反馈。[开发集](../runs/own_visual_goal80_20261205/public_direct/dev_curriculum/selection.json) · [新种子结果](../runs/own_visual_goal80_20261205/public_direct/curriculum_progress/report.json) · [配对结果](../runs/own_visual_goal80_20261205/public_direct/dev_curriculum/selected_vs_incumbent.json) · [目标图像采集检查](../runs/own_visual_goal80_20261205/public_direct/local_goal_cpu/reference_check.json)

单独测试 17°–26° 的近目标时，课程起点命中 86/384，第 320 轮命中 88/384（22.9%）。第 320 轮有 375/384 个回合转出了足够幅度。189 组可匹配的抓姿对上的命中率差为 +0.53 个百分点，95% 区间为 [−2.91, 3.97]。这组诊断表明近目标任务的主要限制依然是朝目标转动并保持在容差内。[近目标诊断](../runs/own_visual_goal80_20261205/public_direct/curriculum_close_diagnostic/comparison.json)

GPU 6 接近目标的闭环采集得到 438 组训练动作对，覆盖 219 个物理起点，另留出 128 组。每个物理起点生成一个相对当前姿态的 17°–26° 目标图像，两支沿用同一个目标图像，短动作扰动后各自用实时观测执行 Actor。世界模型继续以这些实际动作和物理标注接受第二阶段监督。[采集统计](../runs/own_visual_goal80_20261205/public_direct/local_goal_snapshots/collection.json) · [GPU 6 续训](../runs/own_visual_goal80_20261205/public_direct/local_contact720/metrics.jsonl)

下一项对照在第三阶段也抽样这种局部目标。日志中的局部目标只记录足以渲染和评分的指定转动，Actor 读取目标图像的完整隐特征。奖励将该指定转动施加到由起始隐状态解码出的当前姿态，之后 20 步按同一目标评分。常规远角度目标继续参与同一个 Actor 的训练。单元测试验证了图像与指定转动一致、阶段三命令与公共输入分离、整个展开使用同一目标。[局部目标训练入口](../runs/own_visual_goal80_20261205/run_local_actor_goals.py) · [单元测试](test_image_goal.py)

128 组留出近目标动作对包含 256 条 20 步实际轨迹。22 条满足两步命中，7 条曾进入容差但未保持两步，另有 49 条转够必要幅度但未进入容差。六秒评估现在也记录这三项和最小姿态误差。第 240 轮模型的局部 BPTT 梯度使用以解码起点为参考的已指定相对旋转时，在 31 组回报差异明显的动作对中选对 22 组，原有的回合起始参考选对 18 组。真实收益差值的 95% 抓姿配对区间为 [−0.025, 0.338]。[实际动作分支](../runs/own_visual_goal80_20261205/public_direct/local_goal_snapshots/measured_goal_outcomes.json) · [第 240 轮梯度对照](../runs/own_visual_goal80_20261205/public_direct/check_local_contact720_00240/local_gradient_comparison.json)

当前续训使用 S9 的数值奖励系数，停滞阈值和 Critic 梯度上限沿用多物体训练器。局部目标训练入口也支持多物体训练器的原始奖励默认值，可从同一个检查点、同一训练种子复跑。S9 与多物体系数的对照使用相同六秒开发集，再用另一批种子验证所选策略。[奖励适配](task_adapter.py) · [多物体训练器](../../so3_rgb_supermimic/multiobj/train_multiobj_supermimic.py) · [训练入口](../runs/own_visual_goal80_20261205/run_local_actor_goals.py)

近目标闭环数据续训的 720 轮共采集 48.4 万步。开发集原策略与第 240 轮同为 24/512，第 240 轮命中前掉落较少（21 对 28）。其在六个新种子下命中 **31/768（4.0%）**，命中前掉落 33 次。有 418 次转够幅度却未进入容差，5 次进入后未能连续保持两个控制步。第 20 步末端奖励仍可回传至第 0 步 Actor，冻结参数梯度写入为零。[同场选型](../runs/own_visual_goal80_20261205/public_direct/dev_local_contact/selection.json) · [新种子评估](../runs/own_visual_goal80_20261205/public_direct/local_contact_progress/report.json) · [部署及梯度检查](../runs/own_visual_goal80_20261205/public_direct/local_goal_snapshots/verify.json)

第三阶段增加局部图像目标后，GPU 6 完成 20 轮冒烟，末轮重建损失 0.1192、20 步预测损失 0.1349、Actor 梯度范数 3.8955。确定性采集 wdir 为 −0.0388 rad/s，端到端吞吐为 445 环境步/秒。第 20 步奖励对第 0 步 Actor 参数的梯度范数为 0.000702，冻结参数梯度写入为零。独立部署进程在 48 组传感器观测上复算动作和记忆，最大绝对差均为零。[GPU 6 冒烟](../runs/own_visual_goal80_20261205/public_direct/local_actor_smoke20/report.json) · [部署及梯度检查](../runs/own_visual_goal80_20261205/public_direct/local_actor_smoke_verification.json)

第三阶段的调用顺序测试验证了当前图和目标图在想象前编码，之后的 20 次状态转移每次只读取 256 维隐状态和 21 维动作。局部目标长训的第 280 轮在留出近目标分支上预测 20 步转动的平均角误差为 7.11°，零转动基线为 6.39°。实测单步的隐状态变化只有 0.15% 的坐标超出 0.15 残差幅度。用训练分支拟合转动幅度校正后，留出误差为 7.03°。这些诊断使用相同的 256 条实际留出轨迹。[调用测试](test_image_goal.py) · [单步检查](../runs/own_visual_goal80_20261205/public_direct/local_goal_snapshots/latent_steps_local_actor280.json) · [转动校正](../runs/own_visual_goal80_20261205/public_direct/local_goal_snapshots/heldout_rotation_calibration.json)

第三阶段增加局部目标后完成 840 轮，共采集 56.4 万步，端到端吞吐为 376 环境步/秒。常规六秒开发集选出的第 840 轮命中 28/512，起始策略命中 18/512，命中前掉落分别为 49 次和 30 次。在六个新种子的同场复测中，第 840 轮命中 **48/768（6.25%）**，起始策略命中 37/768，382 个精确配对抓姿的命中差值为 +1.44 个百分点，95% 区间为 [−0.26, 3.14]。第 840 轮的命中前掉落为 49 次，起始策略为 36 次。[开发集](../runs/own_visual_goal80_20261205/public_direct/dev_local_actor/selection.json) · [新种子同场复测](../runs/own_visual_goal80_20261205/public_direct/local_actor_progress_control/comparison.json)

六个新种子的第 840 轮策略在相同抓姿的手基系 Y 轴方向上，+Y 命中 4/132，−Y 命中 17/132。排队的继续训练对部分临近目标指定以 +Y 为主轴的旋转，六秒评估仍均匀采样随机转轴。18 个精确匹配抓姿的 CPU 探索对照里，单指联动的两支轨迹平均最大角分离为 5.23°，逐关节扰动为 12.12°。单指联动的首步动作差也较小，当前续训沿用逐关节扰动。[方向统计](../runs/own_visual_goal80_20261205/public_direct/local_actor_progress/signed_axis_paired.json) · [动作扰动对照](../runs/own_visual_goal80_20261205/public_direct/finger_pulse_pilot/comparison.json)

同一批 132 个抓姿在 +Y 和 −Y 的平均最大转动分别为 39.9° 和 43.0°，在最佳时刻平均减少的目标误差分别为 3.5° 和 13.1°。按现有回放的幅度、稳定性和位置条件，876 条近目标训练轨迹只有 6 条实际达到可用于回放的 +Y 姿态，−Y 有 25 条。六秒评估增加了相对于起始姿态的旋转向量分解，记录沿请求轴、反向以及最接近目标时的横向转动。[六秒配对统计](../runs/own_visual_goal80_20261205/public_direct/signed_y_closed_loop_comparison.json) · [实际达到的姿态](../runs/own_visual_goal80_20261205/public_direct/local_goal_snapshots/achieved_poses_by_axis_20_ticks.json)

动作分支训练的旧反向目标用回合重置姿态作参考。128 个近目标留出动作对上，它与当前抓姿的真正反向目标平均偏离约 45°。在同一份固定数据上分别调整反向目标参考和监督逐步的手基系转动，两项 160 轮离线对照各对目标回报差异明显的 31 组动作对选对 16 组，原监督也选对 16 组。这两项仍为离线对照。[反向目标参考检查](../runs/own_visual_goal80_20261205/public_direct/local_goal_snapshots/fork_orientation_reference_audit.json) · [固定物理标注对照](../runs/own_visual_goal80_20261205/local_opposites160/fixed_anchor/comparison.json)

给 17 个可精确配对的抓姿分别显示互为反向的 +Y、−Y 图像后，在 20 步扰动分支中，+Y 沿目标方向的平均峰值为 1.1°，反向平均峰值为 6.2°。−Y 的对应数值为 5.6° 和 0.8°。这两组的平均最大转动分别为 11.6° 和 11.1°。新的多指俯仰扰动对照保留相同 +Y 目标，并将第一步动作差限制在独立扰动的可达幅度，采集阶段的结果用于衡量 +Y 物理数据覆盖。[正反目标动作分支](../runs/own_visual_goal80_20261205/public_direct/signed_y_pilot/comparison.json) · [采集入口](collect_public_snapshot.py)

原多物体奖励系数的 840 轮在同一个六秒开发集上，三个检查点分别命中 16、13、16/512，原策略同场命中 28/512，继续保留原策略。第 20 步末端奖励仍通过共享解码器和世界模型传回首次 Actor 调用。这批评估已将方向分解和六秒、0.25 rad、连续两步的成功条件一起写入报告。[训练报告](../runs/own_visual_goal80_20261205/public_direct/local_actor_multiobj840/report.json) · [开发集与方向对照](../runs/own_visual_goal80_20261205/public_direct/dev_local_actor_multiobj/direction_and_success_comparison.json)

保留的策略在另外六个种子上命中 39/768。强化真实观测序列相对转动监督的 GPU 6 对照已通过 20 轮冒烟，末轮重建损失 0.0956、多步预测损失 0.1085、Actor 梯度范数 1.956，端到端吞吐约 423 环境步/秒，随后按同一协议开始长训。[复测](../runs/own_visual_goal80_20261205/public_direct/local_actor_multiobj_progress/report.json) · [观察支路监督冒烟](../runs/own_visual_goal80_20261205/public_direct/local_actor_multiobj_observed_smoke20/report.json)

等动作幅度的多指俯仰扰动在 18 个 +Y 配对抓姿上的平均朝向峰值为 1.42°，独立逐关节扰动为 1.41°。两组反向峰值分别为 6.99° 和 5.92°。下一轮继续使用独立扰动，在 GPU 6 增采 +Y 目标的实际接触分支，预留 20% 的第二阶段动作分支批次采样这些新数据。独立的方向诊断分支采用不同种子。正式六秒评估仍使用随机转轴和完整 24 种物体。[等动作幅度对照](../runs/own_visual_goal80_20261205/public_direct/signed_y_pilot/pitch_vs_independent.json) · [方向采集与训练入口](../runs/own_visual_goal80_20261205/run_local_actor_goals.py)

用已执行的 20 步动作盲推 +Y 分支时，第 840 轮世界模型估出的平均反向峰值约为 0.5°，实际约为 5.9°。辅助图像方向读出估得目标轴投影约为 17°，该批指令约为 22°。在原固定分支上增加目标轴的带符号转动监督，动作排序从 16/31 变为 15/31，暂未纳入在线训练。[动力学方向诊断](../runs/own_visual_goal80_20261205/public_direct/signed_y_pilot/positive_direction.json) · [固定物理标注对照](../runs/own_visual_goal80_20261205/local_opposites160/fixed_anchor/comparison.json)

真实观测序列的相对转动监督版完成 840 轮，共 56.4 万个环境步，端到端吞吐约 381 环境步/秒。选中的第 840 轮在同一批六个新种子以常规目标命中 **58/768（7.55%）**，原策略为 42/768。382 个精确配对抓姿的差值为 +2.23 个百分点，95% 区间为 [0.79, 3.66]。这一批 +Y 目标命中 1/140。后续 +Y 训练使用该检查点采集真实分支，开训先混合 15°–20° 的近目标，360 轮内恢复原训练角度分布。六秒评估仍为 25°–55°。[常规目标同场比较](../runs/own_visual_goal80_20261205/public_direct/local_actor_multiobj_observed_axis_y_positive_source_control/comparison.json) · [按轴计数](../runs/own_visual_goal80_20261205/public_direct/local_actor_multiobj_observed_progress/report.json)

+Y 定向采集在 GPU 6 保留了 292 组动作对、146 个抓姿，另留出 55 个抓姿。训练侧的 584 条实际分支中有 22 条稳定达到以 +Y 为主的 18°–65° 相对姿态。数据与常规分支混合，占第二阶段动作分支批次的 20%。20 轮冒烟的末轮重建损失为 0.1260、多步预测损失为 0.1480、Actor 梯度范数为 2.7755，端到端吞吐约 415 环境步/秒。隔离进程复算动作通过，冻结参数梯度写入为零。[实际方向数据](../runs/own_visual_goal80_20261205/public_direct/local_actor_multiobj_observed_axis_y_positive_replay/collection.json) · [冒烟及梯度检查](../runs/own_visual_goal80_20261205/public_direct/local_actor_multiobj_observed_axis_y_positive_smoke_verification.json)

第 280 轮再次通过纯视觉部署隔离测试，使用解码转动回报反传至首步 Actor 的梯度范数为 0.000647，冻结参数梯度写入为零。在 55 个留出 +Y 抓姿执行过的动作上，20 步盲推相对转角平均误差由 8.02° 降至 7.64°。每步重新编码真实输入后，单步转角误差仍为 0.93°，同批静止预测为 0.84°。[部署和梯度检查](../runs/own_visual_goal80_20261205/public_direct/check_local_actor_multiobj_observed_axis_y_positive840_00280/deployment.json) · [续训的物理预测](../runs/own_visual_goal80_20261205/focused_axis_replay200/online00280_physical_forecast.json)

另用同一源检查点做 200 次 Stage 2 更新。按 +Y 实测转动幅度增加分支抽样后，留出 +Y 数据的局部动作排序从 5/13 降到 2/13，混合轴从 13/23 降到 10/23；两组比例只统计实际回报差超过 0.5 的动作对。同一 +Y 数据上完整 BPTT 加自举的选择由 5/13 变为 6/13，实际平均回报差的配对 95% 区间跨零。这一采样权重未进入线上训练。[+Y 匹配对照](../runs/own_visual_goal80_20261205/focused_axis_replay200/fixed_anchor/comparison.json) · [混合轴匹配对照](../runs/own_visual_goal80_20261205/focused_axis_replay200/fixed_anchor_mixed_axis/comparison.json) · [BPTT 动作选择](../runs/own_visual_goal80_20261205/focused_axis_replay200/bptt_comparison.json)

以同样的分支抽样额外提高单步角增量差的监督权重，留出 +Y 的完整 BPTT 仍只选对 5/13，局部动作排序为 2/13，混合轴为 10/23。新的权重只在离线对照使用。测试覆盖两条分支转动增量相同时权重为 1，以及掉落及之后的时间步不增加权重。[按时间步加权的 BPTT](../runs/own_visual_goal80_20261205/focused_axis_replay200/axis_tick_mixed_bptt.json) · [实测转动与回报分项](../runs/own_visual_goal80_20261205/focused_axis_replay200/rotation_gradient_comparison.json)

+Y 定向训练完成 840 轮、56.4 万个环境步。端到端吞吐约 379 环境步/秒。开发种子上第 280 轮命中 29/512，原模型命中 24/512，第 560、840 轮均命中 24/512。254 个匹配抓姿上的命中率差为 +0.98 个百分点，95% 区间为 [−0.98, 2.95]。+Y 的 94 个匹配回合上，朝目标方向的峰值转角平均增加 3.14°，区间为 [0.90°, 5.80°]。第 280 轮随后在六个新种子命中 44/768，原模型同场命中 48/768。380 个匹配抓姿的命中率差为 −0.53 个百分点，区间为 [−2.37, 1.18]。+Y 命中从 1/134 到 3/134。后续继续使用原模型采集，独立封存评估尚未触发。[开发选型](../runs/own_visual_goal80_20261205/public_direct/dev_local_actor_multiobj_observed_axis_y_positive/selection.json) · [逐轴配对](../runs/own_visual_goal80_20261205/public_direct/dev_local_actor_multiobj_observed_axis_y_positive/paired_by_signed_axis.json) · [六个新种子同场对照](../runs/own_visual_goal80_20261205/public_direct/local_actor_multiobj_observed_axis_y_positive_fresh_source_control/comparison.json)

45°–55° 定向采集显式使用有界角度采样器。第一次试采的数据审计发现旧函数会把下限截为上限的一半。修正后重采并逐条验证指令，实测范围为 45.0185°–54.9974°。101 个不同抓姿保留 202 条实测分支，其中仅 7 条在 20 步内缩小目标误差至少 10°，这 7 条均出现在第 62 步及之后截取的轨迹。后续采集在第 60～96 步取得 312 对训练分支和独立的 80 对留出分支。训练侧 624 条分支中有 10 条达到同样的进展阈值，留出侧 160 条中有 1 条。[修正后的试采](../runs/own_visual_goal80_20261205/public_direct/late_hard_goal_pilot_bounded/collection.json) · [训练与留出覆盖](../runs/own_visual_goal80_20261205/public_direct/late_hard_goal_replay/collection.json)

另有 16 个种子提供 321 组独立大角度动作对。两个留出集共 401 组，44 组的实测奖励差超过 0.5。用 20% 大角度实测分支做额外 Stage 2 更新后，纯物理回报的 BPTT 动作选择从 23/44 提高到 27/44，平均实测回报差为 +0.0114，配对 95% 区间为 [0.0015, 0.0245]。加入原 Grad-Clamped Critic 自举时从 23/44 到 24/44，实测回报差为 +0.0028，区间为 [−0.0057, 0.0125]。将 Critic 梯度上限从 0.30 调到 0.15 后，大角度样本上从 24/44 到 26/44，混合轴从 17/23 到 18/23，两组平均实测回报差的区间均跨零。各比值只衡量动作排序。[合并留出 BPTT 对照](../runs/own_visual_goal80_20261205/late_hard_goal_replay200/combined_hard_bptt.json) · [Critic 梯度上限对照](../runs/own_visual_goal80_20261205/late_hard_goal_replay200/bootstrap_grad_ratio_comparison.json)

在 321 组大角度动作对上，以两条分支的相对旋转度量配对转角差。对照假设两种动作引起相同的转动。只用同一抓姿的起始隐状态和已执行动作盲推，第 8 步的转角差均方误差比对照低 17.6%，95% 区间 [5.9%, 32.4%]。第 20 步误差高 2.3%，区间跨零。将每条分支实测 RGB+ΔD 和本体序列重新编码后，第 20 步误差比对照低 40.2%，区间 [6.1%, 93.4%]。[实测动作响应](../runs/own_visual_goal80_20261205/hard_extra_paired_mixed.json)

另做 200 次离线 Stage 2 更新，额外监督共同起点之后两条分支的关节和物体运动差。完整 BPTT 从大角度和混合轴留出数据选对的动作数仍为 26/44 和 18/23。将同一个 H=20 回报的前 8 步加权后，动作选择为 24/44 和 17/23。两项配置均只用于对照。[运动差监督对照](../runs/own_visual_goal80_20261205/late_hard_goal_replay200/paired_state_validation/bptt_comparison.json) · [前 8 步回报加权](../runs/own_visual_goal80_20261205/late_hard_goal_replay200/hard_combined_prefix8.json)

两组 Critic 梯度上限在 GPU 6 上完成 20 轮冒烟和 280 轮训练，均通过部署输入隔离和首步 Actor 梯度检查。四个同场开发种子的 512 个回合中，0.30 组命中 28 次，0.15 组命中 32 次，原策略命中 35 次。0.15 对 0.30 的匹配命中率差为 +0.79 个百分点，95% 区间 [−1.39, 2.78]。0.15 组的 45°–55° 回合命中 5/180，原策略为 3/180。继续使用原策略采集和训练。[闭环选型](../runs/own_visual_goal80_20261205/public_direct/hard_goal_critic_control/selection.json) · [逐轴和起始角度对照](../runs/own_visual_goal80_20261205/public_direct/hard_goal_critic_control/against_incumbent.json)

用原策略在 25°–55° 回合记录分叉前 8 步的实际目标误差变化。158 个匹配抓姿产生 316 条分支。分叉时仍离目标至少 18° 的样本中，前 8 步误差减少至少 3° 的 14 条分支，后续均未再减少 5°。其余 286 条分支有 16 条减少至少 5°。这批试采暂未支持按近期进展优先采样。[近期进展标签试采](../runs/own_visual_goal80_20261205/public_direct/prior_motion_pilot/collection.json)

幅度试采从同一个保存的仿真快照恢复，逐条核对 160 个抓姿的传感器历史、物理初态、目标和动作方向。将同一扰动方向缩为 35% 后，在两种幅度于第 8 步都产生超过 0.5° 目标误差差异的 35 个动作对上，32 对选出的较好动作方向相同。按大扰动测到的方向选择小扰动，平均比随机选择多改善 0.335°，配对区间 [0.197°, 0.497°]。原模型的完整 BPTT 在小扰动实测回报差超过 0.5 的 8 个动作对上选对 3 个。另用独立种子采集同快照两种幅度的实际分支，用于对照只混入大扰动与混入两种扰动的 Stage 2 效果。[严格匹配的幅度对照](../runs/own_visual_goal80_20261205/public_direct/matched_pulse_amplitude_pilot/comparison.json) · [原模型的小扰动 BPTT](../runs/own_visual_goal80_20261205/public_direct/matched_pulse_amplitude_pilot/small_bptt.json)

新增 12 个训练种子后，取得 243 个同时包含两种幅度的匹配抓姿。第 8 步两种幅度的实测动作差异都超过 0.5° 的 64 对中，57 对的有利方向相同。Stage 2 对照给新增数据相同的 20% 抽样比例，一组只读实测全幅度分支，另一组等概率读取两种实测幅度。两组都在前述另 160 个抓姿上复测。[新增训练分支覆盖](../runs/own_visual_goal80_20261205/public_direct/measured_pulse_replay/collection.json)

加入全幅度实测分支后，第 8 步小幅扰动方向选对 33/41 组，等量混入两种幅度为 31/41 组。只看实测完整回报差超过 0.5 的小扰动对，两组都选对 4/8。两种幅度混合相对只加入全幅度分支的收益区间跨零。[小扰动留出结果](../runs/own_visual_goal80_20261205/measured_pulse_response200/action_response/small_actual_choices.json)

### 图像奖励路线的闭环验证

第 900 轮直接 Actor 可追溯到正交随机初始化，训练继承链的第三阶段均用图像估计目标和奖励参考。数值目标参考的动作实验继续提供物理数据和诊断对照。正式闭环路线从上述第 900 轮检查点继续，用实测图像和本体序列拟合第三阶段的目标图读出。拟合只更新读出参数。目标读出在选择留出集和另一组物理留出集上的平均角误差分别从 21.65° 到 20.70°、从 19.64° 到 19.36°。物理留出集中，被判为已接近目标的样本从 218 个减为 122 个，其中实测已接近目标的分别为 27 和 28 个。导出 Actor 和编码器的参数逐项相等。[继承链审计](../runs/own_visual_goal80_20261205/strict_lineage_calibrated.json) · [读出校准](../runs/own_visual_goal80_20261205/public_direct/strict_branch_optics900/calibration.json)

闭环对照从同一 Actor 出发，对比原读出与新读出，均以新实测动作补充 Stage 2 回放。两组各先以 20 轮冒烟验证公开输入隔离和第 20 步图像目标奖励到首步 Actor 的梯度。验收仍采用完整 24 种物体、25°–55°、六秒、0.25 rad 容差和连续两步。独立封存评估用 12 个种子、每个种子 128 个抓姿、每个抓姿两个反向目标。匹配与全部尝试的成功率均需达到 80%。[验收协议](../runs/own_visual_goal80_20261205/protocol.json) · [闭环运行日志](../runs/own_visual_goal80_20261205/strict_branch_control_execution.log)

校准后的读出用回合首帧和目标图估计固定奖励目标时，160 个留出抓姿的目标在回合起始坐标系中的误差从 31.59° 到 15.84°，321 个大角度抓姿上从 32.91° 到 18.11°。大角度集上，BPTT 从选对 28/58 个实测回报差明显的动作对到 32/58。配对回报差为 +0.0146，95% 区间 [−0.167, 0.162]。首帧方案用于另一个同种子闭环对照，Actor 仍读取当前图像、目标图像、本体和 GRU 记忆。[一般抓姿](../runs/own_visual_goal80_20261205/public_direct/strict_goal_physics_check/anchor_general.json) · [大角度抓姿](../runs/own_visual_goal80_20261205/public_direct/strict_goal_physics_check/anchor_hard.json) · [BPTT 对照](../runs/own_visual_goal80_20261205/public_direct/strict_goal_physics_check/paired_reset_bptt.json)

第 20 步重新读取真实图像和本体时，一般与大角度抓姿的物体旋转解码平均误差分别为 27.63° 和 28.27°。一般抓姿的 320 条分支中，实测进入容差的有 10 条。给解码的姿态配上实测目标，只判出 2 条接近目标，两条均在容差外。这里的实测目标只用于误差诊断。拟合共享解码器旋转行的 Stage 2 对照同时使用真实观测隐状态和盲推隐状态，校准选择和物理检查使用互斥的抓姿种子。[误差分解](../runs/own_visual_goal80_20261205/public_direct/strict_goal_physics_check/anchor_general_decomposed.json) · [大角度误差分解](../runs/own_visual_goal80_20261205/public_direct/strict_goal_physics_check/anchor_hard_decomposed.json)

两组图像读出各续训 280 轮后，与第 900 轮原版在同一批 512 回合评估。原版、原读出续训和经校准的读出续训分别命中 10、10 和 7 次。两组续训公平对照的差为 −0.59 个百分点，配对 95% 区间 [−1.76, 0.59]。按命中率和命中前掉落数保留第 900 轮。另一个只校准共享解码器旋转行的 Stage 2 实验，在物理留出集把盲推姿态误差从 28.11° 降到 27.62°，相对起点的转动预测误差却从 4.08° 升到 4.38°。[同批闭环评估](../runs/own_visual_goal80_20261205/public_direct/strict_branch_control/selection.json) · [共享旋转解码器](../runs/own_visual_goal80_20261205/public_direct/strict_rotation_decoder900/calibration.json)

把回合首帧作为目标图交给同一个视觉读出，可在真实观测上估计当前物体相对首帧的姿态。第 20 步，一般与大角度抓姿的平均姿态误差分别为 17.03° 和 17.68°，共享解码器在同一批数据上分别为 27.63° 和 28.27°。这是实时观测诊断。单独校准共享解码器的六个旋转输出后，在 58 个实测回报差明显的配对上，完整带 Critic 的 BPTT 选对 31 个，原解码器选对 32 个。[一般抓姿](../runs/own_visual_goal80_20261205/public_direct/strict_goal_physics_check/anchor_general_pair_pose.json) · [大角度抓姿](../runs/own_visual_goal80_20261205/public_direct/strict_goal_physics_check/anchor_hard_pair_pose.json) · [配对 BPTT](../runs/own_visual_goal80_20261205/public_direct/strict_goal_physics_check/paired_rotation_calibration_bptt.json)

后续对照在两个 Stage 2 分支中都加入共享旋转解码监督，覆盖从实测传感器递推的隐状态和从动作序列盲推的隐状态。实验组增加训练用的首帧特征重建头，监督这两条隐状态序列保留同一回合的公开首帧信息。导出组件仍直接使用 256 维 GRU 状态与 192 维目标特征。68 项单元测试通过；另用实测的两个抓姿、两条分支和每条 20 步，验证损失可以同时更新 GRU、隐空间转移和共享解码器。[测量轨迹检查](../runs/own_visual_goal80_20261205/fork_reference_measured_preflight.log) · [单元测试](../runs/own_visual_goal80_20261205/fork_reference_contracts.log) · [闭环对照入口](../runs/own_visual_goal80_20261205/run_reference_memory_control.py)

把 Stage 3 的图像目标参照设成回合首帧后，续训 280 轮的策略在开发集命中 12/512，第 900 轮原版命中 10/512。六个新种子上，首帧参照组命中 16/768，原版命中 27/768。配对差为 −1.44 个百分点，95% 区间 [−2.62, −0.26]。原版继续作为新 Stage 2 对照的起点。首帧参照续训把留出分支第 20 步的盲推相对转动误差从 5.29° 降到 4.36°，以回合首帧为基准的姿态误差仍为 28.32°。[六个新种子配对](../runs/own_visual_goal80_20261205/public_direct/strict_reset_goal_control/fresh_comparison.json) · [第 20 步物理误差](../runs/own_visual_goal80_20261205/public_direct/strict_goal_physics_check/strict_reset_280_blind_pose.json)

动作排序的同策略审计核对策略哈希、前四步的固定脉冲，以及由实际图像和本体历史复算的后续反馈动作。在此前 3 个抓姿的记录中，共复现 192 个反馈动作，最大绝对差为 0.00000124。篡改一条反馈动作时，审计拒绝了该记录。在另一批 321 个实测大角度动作对上，两种评分均读入相同的实测终止信号。58 个实际回报差明显的动作对中，原世界模型重放实测动作时排对 28 个，重新编码真实观测时排对 39 个。第 20 步双方仍持物且角误差差异超过 0.5° 的 125 对里，两种评分分别排对 51 和 77 对。按各自排序选动作时，真实角误差的平均收益相差 +0.38°，配对 95% 区间为 [0.06°, 0.74°]。[反馈动作复现](../runs/own_visual_goal80_20261205/public_direct/on_policy_gradient900/existing_exact_decomposed.json) · [实测动作配对](../runs/own_visual_goal80_20261205/public_direct/on_policy_gradient900/blind_vs_observed.json)

共享旋转监督组续训 280 轮后，在相同 125 对上第 20 步盲推排对 68 对，按模型排序选择动作的实际角误差收益差为 −0.002°，配对 95% 区间 [−0.324°, 0.274°]。实测两动作差异超过 5° 的 27 对只排对 9 对，原模型排对 10 对。当前训练分支的预期抽样中，第 20 步双方持物且目标误差差异超过 10° 和 20° 的动作对分别占 9.17% 和 3.54%。新采集的首批数据取得 7 个抓姿、14 对动作并复现 436 个反馈动作；7 个实测回报差明显的对里，20 步 BPTT 选对 5 对。同批数据继续扩充，闭环成功仍由六秒回合验证。[续训配对](../runs/own_visual_goal80_20261205/public_direct/on_policy_gradient900/pose280_causal_comparison.json) · [训练分支分布](../runs/own_visual_goal80_20261205/public_direct/on_policy_gradient900/training_tail_coverage.json) · [同策略新采集首批](../runs/own_visual_goal80_20261205/public_direct/on_policy_gradient900/on_policy_first_seed.json)

首帧记忆组也完成 280 轮。在相同的 512 个六秒回合里，原版、共享旋转监督组、共享旋转与首帧记忆组分别命中 13、12、12 次，命中前分别掉落 13、24、22 次，保留原版。把目标图读出从诊断中移除后，27 对大差异样本在第 20 步的两支真实相对转角均方根为 31.65°，原世界模型盲推为 2.63°，用实际后续图像与本体重新编码后为 5.34°。首帧记忆组对应为 2.30° 和 7.84°。[同场闭环评估](../runs/own_visual_goal80_20261205/public_direct/strict_reference_memory/selection.json) · [原模型的物理动作响应](../runs/own_visual_goal80_20261205/public_direct/strict_goal_gap_ablation/intrinsic_tail_incumbent.json) · [首帧记忆组的动作响应](../runs/own_visual_goal80_20261205/public_direct/strict_goal_gap_ablation/intrinsic_tail_memory.json)

大差异对照在 Stage 2 监督同一共享解码器输出的两支目标误差差值，只计算两支均持物且实测差值至少 5° 的时刻。实测目标用来构造监督标签，隐空间转移仍仅输入隐状态和动作。在共同的 836 对训练分支上，两组各更新 160 次，Actor 与编码器权重逐张量相同。27 对大差异留出样本的第 20 步角度排序由 9 对正确到 12 对，按排序选动作的实测平均增益 +1.84°，配对 95% 区间 [0.22°, 3.45°]。目标误差差值的预测均方根仍约 1.2°，实测为 22.1°。GPU 6 的闭环对照运行两个 20 轮冒烟和后续各 280 轮，保留原六秒验收协议。[离线训练记录](../runs/own_visual_goal80_20261205/public_direct/strict_goal_gap_ablation/registered.json) · [27 对实测动作](../runs/own_visual_goal80_20261205/public_direct/strict_goal_gap_ablation/tail_comparison.json) · [闭环执行日志](../runs/own_visual_goal80_20261205/strict_goal_gap_control_execution.log)

整个 321 对留出集的第 20 步比较中，两支均持物且目标角误差差异超过 0.5° 的 125 对，盲推正确数从 65 到 71。按模型选择动作的实测角度收益平均多 0.19°，95% 配对区间 [0.03°, 0.43°]。完整任务回报的盲推排序正确数没有增加，带 Critic 的 BPTT 配对回报差区间仍跨零。[完整动作对比较](../runs/own_visual_goal80_20261205/public_direct/strict_goal_gap_ablation/causal_comparison.json)

短步预测审计每隔 1、4、8 或 20 步用真实 RGB+ΔD 和本体重建隐状态。转角只累加模型自己预测的增量。27 对大差异留出轨迹中，原版第 1 步的实测分支相对转角均方根为 1.95°，预测为 0.39°。到第 20 步，实测为 31.65°，全盲推为 2.63°，每一步刷新隐状态为 5.91°。短步的比例误差和滚动期间的累积均可见。下一项 Stage 2 离线对照从实际观测得到的起点隐状态出发，监督下一步的相对转动和两条动作分支的差值。[短步与长程滚动](../runs/own_visual_goal80_20261205/public_direct/strict_contact_probe900/reanchor_incumbent.json)

接触标签试采保留 4 个抓姿、8 对动作。名义分支重复回放的 80 个有效帧接触标签逐项一致。用实际公开传感器历史复算 256 次脉冲后反馈动作，最大绝对差为 0.00000098。只有 Stage 2 损失使用五指和掌面的测量标签，监督观测与盲推状态中的隐空间接触门。实测序列验证了接触损失能向接触门、世界模型转移和 GRU 更新参数。大批量数据采集已排入 GPU 6 队列。[接触测量](../runs/own_visual_goal80_20261205/public_direct/strict_contact_probe900/first_contact_audit.json) · [公开输入动作复现](../runs/own_visual_goal80_20261205/public_direct/strict_contact_probe900/first_contact_feedback_isolation.json) · [实测梯度](../runs/own_visual_goal80_20261205/public_direct/strict_contact_probe900/measured_contact_preflight.json)

短步转动对照在同一批 836 对真实动作上各做 160 次 Stage 2 更新。第 20 步的 27 对大差异留出样本上，两组均排对 9 对，改变选项的实际角误差收益差为 +0.09°，95% 配对区间 [−0.39°, 0.57°]。加入带自举的 BPTT 时，正确数从 13/27 到 12/27。[短步训练对照](../runs/own_visual_goal80_20261205/public_direct/strict_observed_turn_ablation/tail_comparison.json)

接触监督的试采流程用第一个种子的 8 对真实动作各做 12 次 Stage 2 更新，再用第二个独立种子的 8 对动作验证。第 20 步接触交叉熵从 0.597 到 0.588，动作排序均为 3/5。这一轮覆盖了接触标签读取、优化、公开输入复放和配对评分。大批量采集将分别保存训练和留出接触分支，对照组与接触监督组以相同的 25% 比例混入训练接触分支。接触监督系数为 0.35。[小批流水线验证](../runs/own_visual_goal80_20261205/public_direct/strict_contact_probe900/pilot_assay/causal_comparison.json) · [真实闭环入口](../runs/own_visual_goal80_20261205/run_contact_control.py)

在相同 Actor 的前三个种子中，动作扰动 RMS 分别为 0.225、0.210、0.221；相应第 12、36、60 步截取后两支动作在第 20 步的物体转动差异 RMS 为 29.63°、4.62°、0.31°。三个切点使用不同种子。新的早晚试采使用相同种子和同一动作方向，并核对回合首段图像与目标逐项一致、本体差异在规定容差内，再比较关节及物体动作结果。试采的早晚配对用于诊断。[动作响应随抓持时间的观察](../runs/own_visual_goal80_20261205/public_direct/on_policy_gradient900/same_policy_action_authority.json) · [配对审计](../runs/own_visual_goal80_20261205/compare_grasp_ages.py)

大差异监督组在 512 个开发回合命中 12 次，原版命中 9 次，配对续训对照命中 6 次。在六个新种子的 768 个回合，大差异监督组命中 26 次，原版命中 32 次。匹配回合上的差值为 −0.79 个百分点，95% 区间 [−2.10, 0.52]。45°–55° 的 236 个新回合里，两组均命中 3 次。接触采集沿用原版，8 个训练种子中有 4 个采样 40°–55° 的目标。闭环评估的目标范围为 25°–55°。[开发对照](../runs/own_visual_goal80_20261205/public_direct/strict_goal_gap_control/selection.json) · [六个新种子](../runs/own_visual_goal80_20261205/public_direct/strict_goal_gap_control/fresh_comparison.json) · [接触采集配置](../runs/own_visual_goal80_20261205/public_direct/strict_contact_replay/registered.json)

原 6 维比较头版本在六个新种子的 768 个完整目标回合上命中 66 次，命中前掉落 84 次。按初始角度，25°–35° 命中 34/248，35°–45° 命中 22/246，45°–55° 命中 10/274。[新种子六秒结果](../runs/own_visual_goal80_20261205/public_late/progress/report.json)

本轮在 GPU 6 上运行。视觉主干与相对转动读出用本项目的 RGB-D 预训练权重初始化，动作网络使用正交随机初始化。环境复用 `build_multiobj_rgb_env`，目标图像由 `OpenPalmGoalEnv` 提供。训练保留停滞截断，验收保留完整六秒。转动进展、到达和手姿回中由 `SO3Task.reward_rates` 计算，当前运行采用 S9 配置中的奖励系数。仿真物理状态用于第二阶段监督和评估。[运行设置](../runs/own_visual_goal80_20261205/public_v1/long900/settings.json) · [评估协议](../runs/own_visual_goal80_20261205/protocol.json)

| 阶段 | 代码入口 | 每个样本的输入与输出 |
|---|---|---|
| 采集与部署 | `train.py` 的 `Interaction.collect`、`transfer_policy.py`、`deploy.py` | 当前图像 `[4,96,128]` 和目标图共用视觉主干，分别得到 192 维特征。本体输入为 21 维关节位置、21 维速度和 21 维上一步动作。GRU 输出 256 维隐状态，Actor 接收隐状态与目标特征，输出 21 维动作。 |
| 联合拟合 | `learning.py` 的 `model_objective`、`LatentWorld` | 每段含 21 个观测和 20 个动作。世界模型由首个隐状态和动作递推 20 步。真实与预测隐状态进入同一解码器，输出关节位置/速度各 21 维、物体位置/线速度/角速度各 3 维、相对起始帧的旋转 6 维及掉落 logit，共 58 维。 |
| Actor 更新 | `learning.py` 的 `actor_update`、`imagine` 与 `task_adapter.py` | 用起始图像估计目标，用同一解码器从回合首帧隐状态还原手姿及掌内位置基准。20 步中只调用 Actor、隐空间转移和共享解码器，物理奖励和限制梯度幅度的 Critic 自举共同更新动作网络。 |

20 轮冒烟的状态重建损失为 0.3394，多步预测损失为 0.3346，Actor 梯度范数为 2.148，全程目标方向转速为 −0.0836 rad/s，端到端吞吐为 489 环境步/秒。第 450 轮的独立检查使用图像估计奖励目标，第 20 步解码奖励反传至第 0 步动作网络的梯度范数为 0.00264，冻结模块的梯度写入为零。[冒烟报告](../runs/own_visual_goal80_20261205/public_v1/smoke20/report.json) · [部署及梯度检查](../runs/own_visual_goal80_20261205/public_v1/long900/gradient450.json)

900 轮训练共采集 604,800 个环境步，覆盖 24 种物体。在三个开发种子的 384 个完整目标回合中，冒烟起点命中 14 次，第 225、450、675、900 轮分别命中 25、31、30、26 次。选中的第 450 轮命中率为 **8.1%**，44 回合在命中前掉落，309 回合未掉落但未命中。相同抓姿可配对的 191 组上，它相对起点提高 4.45 个百分点，配对区间为 [1.31, 7.59]。该轮使用开发集选型，80% 的最终独立验收尚未触发。[开发集选型](../runs/own_visual_goal80_20261205/public_v1/dev/selection.json) · [配对结果](../runs/own_visual_goal80_20261205/public_v1/dev/selected_vs_smoke.json) · [选中策略](../runs/own_visual_goal80_20261205/public_v1/long900/policy_00450.ts)

以第 450 轮策略再跑六个新种子，全部 1,152 个目标回合命中 109 次。随后用前四个种子的相对转动标签校准视觉目标读出，后两个种子用于检查角度误差。相同 384 回合开发集上，原策略复测命中 30 次，校准后命中 **39 次（10.2%）**，在命中前掉落 35 次。用冻结模型再更新 160 次 Actor 后命中 32 次。校准相对原策略复测的配对差为 +2.34 个百分点，区间 [0.00, 4.69]。后两个种子上，原世界模型盲推 20 步的隐状态均方根误差为 0.580，复制起点为 0.145。[闭环对照](../runs/own_visual_goal80_20261205/public_feedback/selection.json) · [校准策略](../runs/own_visual_goal80_20261205/public_feedback/calibrated/policy.ts) · [真实动作下的盲推误差](../runs/own_visual_goal80_20261205/public_feedback/onpolicy_dynamics.json)

## 12 月 5 日续训，两次独立训练种子的 20 步回报对照

同一份由开发集选出的严格视觉权重（常规回报，续训第 120 轮）在两批共 12 个留出种子中命中 **295/2304（12.8%）**，掉落 **98/2304（4.3%）**。这份策略的直接起点合计命中 278/2304、掉落 95 次。相对起点的配对命中率差为 +0.87 个百分点，95% 区间 [−0.35, 2.10]。上一轮总体选中策略同场命中 302/2302（13.1%），掉落 100 次。新策略相对它的配对命中率差为 −0.39 个百分点，区间 [−1.88, 1.14]。第二批评估沿用了第一批测试开始前已由开发集锁定的策略。55°～125° 目标上新旧策略分别命中 7/384、8/384。六种交互训练池以外的几何上分别为 43/384、36/384。随机材质的 56.7 mm 方块子集，新策略命中 44/96，上一轮总体选中策略命中 44/94。[跨两批留出种子与泛化结果](../runs/strict_prefix8_20261205/combined/report.json) · [综合选型记录](../runs/strict_prefix8_20261205/combined/selection.json)

从上一轮严格视觉版第 600 轮的同一份训练权重出发，保留图像目标、共享物理解码器和完整 20 步 BPTT。实验组将常规折扣回报与归一化的前 8 步回报等权平均。在折扣 0.99 下，前 8 步的名义奖励权重从 42.4% 变为 71.2%。位置与旋转的起点真值校准均关闭。以下为真实仿真交互，两组都沿用原方块 S9 奖励。每个训练种子各续训两组 240 轮，共计 368,640 个仿真步，另外单独跑了 20 轮冒烟。

| 固定取续训第 240 轮 | 常规 20 步命中 | 前 8 步加权命中 | 配对命中率差及 95% 区间 |
|---|---:|---:|---:|
| 训练种子 109，第一组 6 个测试种子 | 123/1152 | 144/1152 | +2.01 个百分点 [0.70, 3.32] |
| 训练种子 141，另 6 个全新测试种子 | 152/1152 | 143/1152 | −0.70 个百分点 [−2.19, 0.79] |

第一组常规与加权策略各掉落 55 次，第二组分别掉落 46 和 54 次。各组内部共享启动权重、训练种子与抓姿缓存，但在 Actor 尚未更新的预热阶段，两个仿真实例的交互轨迹已经出现差异。首次测得的加权收益未在第二个训练种子复现。[首次对照](../runs/strict_prefix8_20261205/report.json) · [独立复验](../runs/strict_prefix8_20261205/replication/report.json) · [运行设置与预热记录](../runs/strict_prefix8_20261205/training_audit.json)

按三个共同开发种子选中常规第 120 轮。在另六个种子、24 种训练池物体、25°～55° 目标上，这份严格视觉策略命中 144/1152（12.5%），掉落 50 次。它的直接起点为上一轮严格第 600 轮，命中 122/1152，掉落 54 次。相对该起点的配对命中率提高 2.00 个百分点，区间 [0.44, 3.66]。上一轮总体选中的奖励参考系校准版命中 146/1152，掉落 57 次。新策略相对它的配对命中率差为 −0.26 个百分点，区间 [−2.27, 1.92]。新策略重复输入首帧后命中 88/1152，掉落 114 次。[本轮严格部署权重](../runs/strict_prefix8_20261205/ordinary20/policy_00120.ts) · [训练权重](../runs/strict_prefix8_20261205/ordinary20/models_00120.pt) · [开发选型](../runs/strict_prefix8_20261205/selection.json)

在相同抓姿上执行两种短时动作干预，1,024 次尝试中有 473 对满足接触与起点匹配。首组两份第 240 轮世界模型都有 469 个双方执行满 8 步且未掉落的抓姿，用模型梯度在两种动作中选择，实际旋转进展相对随机二选一分别多 1.14° 和 1.17°。两种模型之间的配对差为 0.02°，区间 [−0.04°, 0.09°]。20 步时的配对差为 −0.01°，区间 [−0.17°, 0.13°]。[动作干预对照](../runs/strict_prefix8_20261205/heldout_fork_scores/paired.json)

另在固定的宽记忆初始化上，让目标读数使用原先未读取的 145 个 GRU 通道。72,434 对轨迹图像用于训练补充投影，原读数和动作层权重冻结。49,472 个留出样本的平均角误差从 18.79° 变为 18.80°。物理开发集没有选中这项修改。独立物理测试中，原初始化命中 153/1152，新读数命中 160/1152，配对差 +0.61 个百分点，区间 [−0.70, 1.93]。[视觉角误差](../runs/strict_prefix8_20261205/memory_calibration/calibration.json) · [闭环对照](../runs/strict_prefix8_20261205/memory_physical/report.json)

20 轮冒烟的末五轮平均重建损失 0.0976，多步预测损失 0.1179，Actor 梯度范数 2.07。无探索步平均 `wdir` 为 −0.0508 rad/s，采集和端到端吞吐分别为 937 和 258 环境步/秒。36 项单元测试通过。第 120 轮导出权重在 48 组独立进程公开输入上复现完全相同的动作与 GRU 记忆，第 20 步解码旋转进展对第 0 步动作和首次 Actor 调用参数的梯度范数分别为 0.000140 和 0.00230，冻结参数梯度写入数为零。[冒烟](../runs/strict_prefix8_20261205/smoke20/report.json) · [部署与 BPTT](../runs/strict_prefix8_20261205/ordinary20_120_deployment.json) · [单元测试](../runs/strict_prefix8_20261205/contract_tests_final.log)

## 上一轮选定的策略

GPU 6 上分别完成 625、375、400 和 600 轮在线训练，共采集 768,000 个计时仿真步。每组先用自己的开发集提名一个训练后权重，再在共同的三个开发种子上比较四个提名、两种校准初始化和两份旧基线。按正确目标命中率选中了 64 维关节记忆分支的第 100 轮，共同开发集命中 79/574。最终测试使用另外六个种子。 [TorchScript 部署策略](../runs/servo_prior_400/policy_00100.ts) · [对应训练权重](../runs/servo_prior_400/models_00100.pt) · [选型记录](../runs/four_family_final/selection.json)

策略每 50 ms 读取当前掌心图和本体状态，目标图在开始时编码一次。每个初始抓姿分别执行两个相反的 25°～55° 旋转目标，单回合最长 6 秒。命中要求连续两个控制步角误差小于 0.25 rad（14.3°）。全回合掉落计入命中以后的掉落。两臂初始图像和物理条件匹配的回合才进入分母。

四组都以隐状态和动作为世界模型输入。选中分支迁移了原方块 S9 的动作层，BPTT 的奖励使用仿真数值目标，并以回放首帧的物体姿态、掌内位置和关节位置校准奖励的参考系。此操作只在训练端进行。部署包只含感知编码器和 Actor。另行训练的 600 轮分支由目标图推断旋转目标并在 20 步内固定，同时关闭了旋转与位置的首帧真值校准。[选中分支训练设置](../runs/servo_prior_400/settings.json) · [全视觉目标分支](../runs/wide_prior_600/settings.json)

| 六个独立测试种子，24 种物体 | 正确目标命中 | 全回合掉落 |
|---|---:|---:|
| 第 100 轮，实时图像 | 152/1150（13.2%） | 60/1150（5.2%） |
| 第 600 轮，训练奖励目标也由图像估计 | 145/1148（12.6%） | 74/1148（6.4%） |
| 该分支开始 BPTT 前的校准初始化 | 140/1152（12.2%） | 58/1152（5.0%） |
| 第 100 轮，重复首帧、继续读取关节 | 114/1148（9.9%） | 99/1148（8.6%） |
| 上一轮视觉基线 | 96/1152（8.3%） | 121/1152（10.5%） |
| 零动作 | 7/1152（0.6%） | 45/1152（3.9%） |

对 571 个跨策略匹配抓姿，最终策略比旧视觉基线的命中率高 4.64 个百分点，抓姿配对 bootstrap 95% 区间 [2.45, 6.92]。掉落率低 5.34 个百分点，区间 [3.68, 7.09]。在 570 个匹配抓姿上，读取实时图像比重复首帧多命中 3.25 个百分点，区间 [1.32, 5.18]。相对自身校准初始化的增量是 1.14 个百分点，区间 [−0.61, 2.98]，本次数据仍容许零增益。最终策略命中正确目标 152 次，命中相反目标 27 次。整个回合结束时，目标角误差平均比开始时大 12.1°。[完整闭环测试](../runs/four_family_final/report.json)

同六个种子上，原方块 S9 使用数值目标和模拟姿态包，命中 259/1152（22.5%），掉落 61 次。第 100 轮纯视觉策略在 56.7 mm 方块几何的 24 个抓姿上命中 21/48，旧视觉基线命中 2/48。这个子集使用随机材质。将目标扩大为 55°～125° 时，第 100 轮策略命中 8/384，旧基线命中 0/384。将物体换为交互训练池外的六种几何并保持 25°～55° 时，分别命中 36/384 和 38/382，分别掉落 19 和 50 次。[数值目标 S9](../runs/four_family_final/generalization/s9_numeric/report.json) · [大角度](../runs/four_family_final/generalization/wider/report.json) · [六种留出几何](../runs/four_family_final/generalization/ood/report.json)

全视觉奖励目标分支的世界模型共接受 600 轮训练。20 轮冒烟的末 5 轮平均重建损失为 0.1467，多步预测损失 0.1660，Actor 梯度范数 2.01，无探索步 `wdir` −0.0318 rad/s，采集与端到端吞吐分别为 888 和 260 环境步/秒。第 600 轮导出后，物理奖励对首次 Actor 调用的参数梯度范数为 0.00298，冻结参数梯度写入数为零。[部署策略](../runs/wide_prior_600/policy_00600.ts) · [训练权重](../runs/wide_prior_600/models_00600.pt) · [冒烟报告](../runs/wide_prior_smoke20/report.json) · [梯度验证](../runs/wide_prior_selection/post_deployment_bptt.json)

在同一批六个测试种子上，全视觉奖励目标分支比旧策略的配对命中率高 4.05 个百分点，95% 区间 [1.76, 6.34]。该分支自己的初始化命中 152/1150，掉落 61 次。训练后相对自身初始化的配对命中率差为 −0.79 个百分点，区间 [−2.54, 0.96]，掉落率差为 +1.14 个百分点，区间 [0.09, 2.28]。[同场训练前后比较、物体子集及泛化统计](../runs/four_family_final/generalization/comparison.json)

最终分支的 20 轮冒烟测试中，末 5 轮平均当前状态重建损失 0.1675，多步预测损失 0.1841，Actor 梯度范数 2.45。2,275 个无探索采集步的平均有符号进展为 −0.0491 rad/s。仿真采集与含训练的吞吐分别为 827 和 256 环境步/秒。第 100 轮的导出策略在独立进程的 48 组传感器输入上复现相同动作和 GRU 记忆，第 20 步解码旋转进展对首个动作和首次 Actor 调用的参数梯度范数分别为 0.0000708 和 0.00158，冻结参数的梯度写入数为 0。34 项单元测试通过。[20 轮冒烟报告](../runs/servo_prior_smoke20/report.json) · [逐轮损失](../runs/servo_prior_smoke20/metrics.jsonl) · [部署与物理奖励反传测试](../runs/servo_prior_selection/post_deployment_bptt.json) · [单元测试](../runs/reset_anchor_selection/matching_contract_tests_verified.log)

## 128 维关节记忆初始化的独立对照

使用 [reset_context.ts](../runs/reset_wide_motor/reset_context.ts) 可复测这一版。部署输入为当前 RGB+ΔD 掌心图、目标图、21 维关节位置和速度、上一动作，以及上一步的 256 维 GRU 记忆。本版使用 S9 动作层初始化，在纯视觉策略自己采集的轨迹上校准了关节、图像方向和起手历史。匹配这份 Actor 的 Stage 2 世界模型、共享解码器和可继续训练的权重在 [models.pt](../runs/kinematic_wide_world/models.pt)。

在三个开发种子选定权重后，用另外四个种子和 24 种训练池几何运行 768 个仿真回合。每个抓姿都展示两个相反的 25°～55° 图像目标，命中要求连续两个控制步保持误差小于 0.25 rad。

| 物理闭环条件 | 正确目标命中 | 全回合掉落 |
|---|---:|---:|
| 实时图像与 GRU | 99/768（12.9%） | 35/768（4.6%） |
| 同策略重复首帧，关节及记忆继续更新 | 62/768（8.1%） | 45/768（5.9%） |
| 上一轮选出的第 150 轮视觉策略 | 63/768（8.2%） | 75/768（9.8%） |
| 零动作 | 5/768（0.7%） | 30/768（3.9%） |

在 381 个跨策略精确匹配的抓姿上，命中率提高 4.72 个百分点，抓姿配对 bootstrap 95% 区间为 [1.71, 7.61]。掉落率降低 5.12 个百分点，区间为 [2.89, 7.35]。在 383 个可精确匹配的抓姿上，使用实时图像相比重复首帧提高 4.83 个百分点，区间为 [2.48, 7.31]。随机材质的 56.7 mm 方块几何命中 16/32，旧策略为 1/32。这一子集有 16 个独立抓姿。 [开发选型](../runs/reset_wide_dev/selection.json) · [实时视觉](../runs/reset_wide_dev/trained/report.json) · [重复首帧](../runs/reset_wide_dev/held_first_frame/report.json) · [旧策略](../runs/reset_wide_controls/baseline/report.json)

在 48 组仿真传感器输入上，TorchScript 与训练时前向传播的动作和 GRU 状态完全一致。对第 20 步解码得到的旋转进展反传，第 0 步动作梯度范数为 0.000290，第 0 步 Actor 参数梯度范数为 0.00356，冻结参数梯度写入为零。[部署一致性与 BPTT 验证](../runs/kinematic_wide_world/bptt_check.json)

独立进程只拿到 TorchScript 部署包和真实回放中提取的公开输入，复算的动作和记忆均与训练端一致。此进程没有加载仿真、世界模型或训练模块。34 项单元测试通过。 [独立进程验证](../runs/kinematic_wide_world/deployment_bptt.json) · [单测记录](../runs/reset_anchor_selection/matching_contract_tests_verified.log)

64 维关节记忆的另一份初始化也在单独四个留出种子上复测。实时纯视觉策略命中 101/768，掉落 56 次。上一轮视觉基线命中 55/764，掉落 101 次。在 379 个可配对的抓姿上，命中率差为 +5.94 个百分点，95% 区间 [3.17, 8.84]，掉落率差为 −6.07 个百分点，区间 [−8.31, −3.83]。两个版本使用了不同的留出种子。 [64 维版本](../runs/onpolicy_servo_heldout/trained/report.json) · [同场旧基线](../runs/onpolicy_servo_controls/baseline/report.json)

在与 128 维版本相同的四个留出种子上，原方块 S9 读取数值目标和模拟姿态包，命中 194/768（25.3%），掉落 38 次。纯视觉版本命中 99/768（12.9%），掉落 35 次。在 383 个跨策略匹配抓姿上，S9 的命中率高 12.14 个百分点，95% 区间 [9.14, 15.27]，掉落率差为 +0.39 个百分点，区间 [−1.04, 1.83]。两个控制器接收的观测和历史输入均有差异，这组结果只能量化整体差距。[同场数值目标 S9](../runs/reset_wide_generalization/matched_native_true/report.json)

再固定 S9 的动作网络、模拟姿态包和关节输入，仅将数值目标替换为每帧图像估计的目标，命中从 194/768 降到 133/768，两组各掉落 38 次。381 个配对抓姿上的命中率差为 8.01 个百分点，95% 区间 [5.12, 10.89]。进一步用完整视觉策略执行时，命中从 133/768 降到 99/768，配对差为 4.45 个百分点，区间 [1.83, 7.20]。中间组使用模拟姿态把视觉估计转换到 S9 的输入坐标系，只用于诊断。[逐帧图像目标的 S9](../runs/reset_wide_generalization/matched_native_visual/report.json) · [三组配对统计](../runs/reset_wide_generalization/matched_s9_contrasts.json)

策略训练直接复用方块 S9 的旋转奖励。在手基系计算目标与物体的 SO(3) 测地角误差，用连续两步的误差下降量除以控制周期得到有符号进展，限幅至 ±2.5 rad/s 后乘以 15 和位置门控。原配置同时给出近目标精度、连续命中、掌内位置漂移、关节回中和终止掉落项。在想象轨迹上用共享解码器预测的相对姿态计算可微奖励，部署端从当前图和目标图生成动作。[S9 奖励代码](../../so3_optb_supermimic/so3_task.py) · [训练所用系数](../../so3_optb_supermimic/runs/so3_optb_fast_s9_gold_20261130/train_01/args.json) · [视觉适配](task_adapter.py)

## 接口和文件

| 文件 | 职责 |
|---|---|
| `deploy.py` | 当前图与目标图共用 CNN。GRU 保存当前观测的历史，Actor 输出归一化的 21 维关节增量指令。此文件仅依赖 PyTorch 和标准库。 |
| `train.py` | 多物体真实仿真交互、目标图渲染、同回合采样、训练循环、指标与部署包导出。 |
| `learning.py` | 序列回放、残差状态转移、共享解码器、世界模型和价值拟合、Actor 的 20 步 BPTT。 |
| `task_adapter.py` | 将仿真状态转换为相对旋转监督，并把解码器输出接到现有 SO(3) 奖励。 |
| `test_image_goal.py` | 独立进程部署、末步物理奖励到首步动作的梯度、冻结参数、回合屏蔽及标签约定测试。 |

| 单个批次的张量 | 形状和约定 |
|---|---|
| 当前图与目标图 | 各 `[B,4,96,128]`，RGB 取值 0～1，ΔD 是相对掌心参考深度的有符号量。两路统一裁切 `y=0:80, x=16:112`。 |
| 本体输入 | `[B,63]`，依次为测得的关节位置、关节速度和前一个已执行动作，各 21 维。回合初始动作和 GRU 记忆置零。 |
| 图像特征、隐状态、动作 | 冒烟策略的目标图特征为 `[B,128]`，迁移视觉策略为 `[B,192]`。两者的 GRU 状态均为 `[B,256]`，动作均为 `[B,21]`。世界模型的唯一输入为隐状态和动作。 |
| 共享物理解码 | 57 维连续量依次为 q、q̇、掌内位置、线速度、角速度、相对旋转，分组维度为 21、21、3、3、3、6。第 58 维为掉落 logit，经 sigmoid 得到概率。 |
| 相对旋转 | 在手基坐标系表达 `R_t R_resetᵀ` 的前两列，目标奖励标签用同一参考。更换物体模型局部坐标约定时，右侧的共同变换会抵消。 |
| 序列 | 一条样本有 K+1 次观测和 K 次动作。冒烟 K=16、H=20。回放保留原始物理真值和重置前的终止状态。 |

## 三阶段基础配置的 GPU 6 冒烟

本次使用共享的 128 维图像编码器，从随机初始化开始，直接加载方块 S9 的 SO(3) 任务奖励系数。在 32 个仿真环境、24 种物体上完成 20 轮，K=16，H=20。前 4 轮预热世界模型，后 16 轮更新 Actor。预采集 768 步，计时阶段 2,560 步。

| 指标 | 结果 |
|---|---|
| 当前状态重建损失，末 5 轮均值 | 0.2930 |
| 多步状态预测损失，末 5 轮均值 | 0.2957 |
| Actor 裁剪前梯度范数，16 个实际更新 | 1.2505～5.4462 |
| 无探索噪声的 640 步平均 wdir | −0.2416 rad/s |
| 仿真采集 / 端到端吞吐 | 661 / 300 个环境步每秒 |

导出后在 32 组回放观测上复算，动作最大绝对差为 0。全程记录到 62 次停滞截断、0 次掉落和 0 次命中。负 wdir 表示这批确定性动作平均增大了目标角误差。14 项 CPU 单测通过，包含独立部署、冻结权重和末步物理奖励回传至首步动作。[本次报告](../runs/strict_three_stage_s9_smoke20/report.json) · [逐轮记录](../runs/strict_three_stage_s9_smoke20/metrics.jsonl)

当前代码在同一物理 GPU 6 上另做了 20 轮复测，保留预采集，并从第 1 轮起更新 Actor。最后 5 轮平均重建损失为 0.3595，多步预测损失为 0.3582。20 轮的裁剪前 Actor 梯度范数为 0.9312～11.4817。640 个确定性物理步上的平均 wdir 为 −0.1770 rad/s，采集与端到端吞吐分别为 508 和 254 环境步/秒。共有 4 次命中、79 次停滞截断，导出动作最大差为 0。18 项 CPU 测试通过。在 32 组额外的仿真相机观测上，单独反传第 20 步转动进展，首步动作梯度范数为 3.70×10⁻⁵，首步 Actor 输出层权重梯度范数为 5.21×10⁻⁴，冻结参数梯度写入为 0。 [本次复测](../runs/strict_three_stage_recheck_gpu6_20/report.json) · [BPTT 实测](../runs/strict_three_stage_recheck_gpu6_20/bptt_check.json)

## 三阶段

1. 采集复用 `multiobj_env.build_multiobj_rgb_env`、`read_d405_rgbd_4ch` 和 `OpenPalmGoalEnv.render_goal_rgbd`。目标图使用本回合的物体、材质和相机外参。连续 32 步累计进展不足 6°，或位置偏移超过 0.055 m，会在开始 Actor 更新后触发停滞截断。终止、超时、命中和停滞均清空记忆，只有物理非超时终止用于掉落监督。每四个环境有一个只执行确定性策略，用于 wdir。
2. 从回合首帧恢复 GRU 前缀记忆，截断前缀梯度。窗口内的真实隐状态与自回归预测隐状态均进入同一个解码器。训练损失为当前重建、多步预测、0.1 倍停止目标梯度的隐状态一致性之和。连续标签以预采集统计作分组归一化，掉落分类使用二元交叉熵。跨回合的监督与一致性项由掩码屏蔽。另用真实回放奖励拟合独立的 Critic，慢速目标网络用于自举。
3. 从窗口首帧和此前记忆得到初始隐状态，目标图只编码一次。20 步想象期间，Actor、残差世界模型与共享解码器循环执行。奖励调用 `SO3Task.reward_rates` 的转动进展、目标接近、握姿回中、位置、速度与动作项，另加预测终止、时间和 pre-tanh 项。因解码器没有电机力矩输出，力矩功率辅助项取零。自举的末态梯度范数上限为末步物理回报梯度范数的 0.30 倍，沿用现有多物体训练器的做法。Actor 隐层和输出层正交初始化增益分别为 √2 和 0.40。

`wdir` 为有符号的目标误差下降速度，单位 rad/s。它只统计无探索噪声环境的有效物理步。采集 FPS 和端到端 FPS 都以真实环境转移计数，端到端计时包含编码器、世界模型、Critic 和 Actor 更新。FPS 排除预采集、环境构建和导出。

## 运行

从项目根目录运行 CPU 测试。

```bash
bash python_left_upstream_v8.sh experiments/so3_visual_latent_supermimic_20261204/image_goal_latent/test_image_goal.py
```

在物理 GPU 6 单卡执行 20 轮冒烟，新运行使用一个尚未存在的输出目录。

```bash
flock -n dexterity/results/gpu6.lock env CUDA_VISIBLE_DEVICES=GPU-49752511-2258-d259-b033-14e44ace3dc7 \
  bash python_left_upstream_v8.sh experiments/so3_visual_latent_supermimic_20261204/image_goal_latent/train.py \
  --smoke --updates 20 --wm-only 4 \
  --reward-from experiments/so3_optb_supermimic/runs/so3_optb_fast_s9_gold_20261130/train_01/args.json \
  --out /tmp/revo3_image_goal_smoke
```

`policy.ts` 可直接用 `torch.jit.load` 加载。每回合调用一次 `encode_goal(goal_image)`，再逐帧调用 `step(current_image, proprio, goal_feature, previous_memory)`，将返回的记忆传给下一步。

掌心参考深度可由相机与手之间的标定得到。训练预处理对 0.04～0.25 m 深度范围生成前景掩码，保留 RGB，并用 `clamp((D - d_palm)/0.06, -1, 1)` 生成前景 ΔD。部署包接收已按相同约定预处理的 4 通道图像。

冒烟产物中，`models.pt` 保存编码器、世界模型、共享解码器、Actor 和两个 Critic 的参数。`report.json` 记录最终部署包在真实回放图像上的动作核对、训练配置和汇总指标，每轮数据在 `metrics.jsonl`。

## 同一抓姿配相反目标图

`train.py --paired-goals` 在物体、材质和相机外参固定时渲染两张目标图，旋转相对起点互逆。采集时执行其中一个目标。Stage 2 的辅助头从真实隐状态和目标图特征回归目标相对当前物体的 6D 旋转。Stage 3 从同一个起点对两张图做 BPTT，各自的回报由对应的姿态标签计算。128 维冒烟模型只在训练时使用该辅助头。192 维迁移模型的 Actor 也使用图像比较器。可用 `--wm-only` 设定开始更新 Actor 前的轮数，用 `--model-steps` 设置每轮世界模型的更新次数。

`evaluate.py` 用不同随机种子重建环境，逐起点验证正反两次运行的初态、本体、物体、材质及两张图匹配。两个配对回合展示相反目标图，均持续到首次物理终止或 6 秒超时；期间分别记录是否曾连续两步进入各目标的 0.25 rad 容差。由此可比较同一起点、同一评分目标分别配正确图和错误图的表现，计算命中率、最佳与终点角度进展的配对差。区间按种子分层、以抓姿为单位重采样。测试覆盖训练物体的新抓姿与目标。

`compare_policies.py` 用独立验证种子对定期导出的策略排序，按正确图相对错误图的命中率差、正确目标命中数、最佳角度进展差、较少物理非超时终止依次择优。选定文件与 SHA-256 写入 `selection.json` 后，才对测试种子执行训练策略、冒烟基线和零动作对照。使用 `--validation-only` 可仅完成验证和选型。

使用 `--pretrained-vision` 可将现有 4 通道 ROI 编码器的权重迁入两路共享 CNN，保留张掌目标适配层。GRU 仍输出 256 维隐状态，前 192 个通道用当前视觉特征进行初始化和弱一致性监督。Actor 内的图像对比较器从隐状态和目标特征估计相对方向，调制动作头。Stage 2 以较小学习率更新共享 CNN，Stage 3 冻结感知及动力学，沿 20 步想象更新动作头。小型冒烟模型保持 128 维图像特征。两种部署包都可在仅有 PyTorch 的环境加载。

`collect_forks.py` 采集新训练种子的成对仿真序列，保存分叉前实际相机/本体历史、两组实际执行动作、终止前物理标签及有效步掩码。`--forks` 在 Stage 2 额外监督两条未来轨迹的旋转差；Stage 3 仍只根据隐空间推演优化 Actor。检查点的动作排序可用 `probe_dynamics.py` 在独立种子上测量。

## 12 月 5 日夜间续训

原方块配置来自 `experiments/so3_optb_supermimic/runs/so3_optb_fast_s9_gold_20261130/train_01/args.json`。通过 `--reward-from` 显式加载相同的测地角进展、接近及保持奖励、掌内位置、握姿、动作变化和掉落系数。旧策略依赖的力矩和自碰撞量没有进入这个视觉模型。训练时的真值可用作回报标签。部署 Actor 仍只读取当前隐状态和目标图特征。

第一轮从上一版第 200 轮权重出发，在 1,890 对新采集的动作轨迹上增加分支位移监督，同时训练在线回放。验证种子 99641 和 99642 覆盖原任务的 24 个训练物体。新策略第 480 轮命中 39/382，原策略命中 20/384。在输入精确匹配的 189 个抓姿上，命中率提高 5.03 个百分点，95% 区间为 [2.12, 7.94]。整段 6 秒内的掉落率增加 4.23 个百分点，区间为 [−0.53, 8.99]。此表述仅用于开发选型。选型细节见 `runs/overnight_selection_s9_480/selection.json` 和同目录下的 `paired_vs_previous.json`。

第二轮引入三项监督。其一是在轨迹中选择同一抓握内确实到达并短暂稳定的姿态，重渲染为额外目标图。其二是在同一接触状态对两个动作的实测回报差进行监督，校准局部动作梯度。其三是沿用方块版的 TD(λ) 思路，让部分回合持续到成功、掉落或超时，以便 Critic 观察到掉落前的状态。固定留出种子 99711～99714 与上述开发种子分开。

## 12 月 5 日恢复后的闭环对照

在开发种子 99641、99642 上，每个抓姿分别执行正反两张目标图。仿真步长 50 ms，观测到 6 秒或掉落为止。命中要求目标误差小于 0.25 rad 并连续保持两步。

| 策略 | 正确图命中 | 相反图命中 | 命中前掉落 |
|---|---:|---:|---:|
| 第 480 轮策略复测 | 36/382 | 8/382 | 74/382 |
| 从第 480 轮继续训练的第 640 轮策略 | 22/384 | 9/384 | 44/384 |
| 接触监督与动作分支训练，第 900 轮 | 24/382 | 4/382 | 38/382 |
| 固定第 480 轮手指控制器，重新校准图像方向读出 | 37/384 | 11/384 | 70/384 |

单独给第 480 轮控制器提供仿真真值方向，仍使用部署包生成的实际视觉记忆，命中 32/382。这个干预只在诊断进程里运行。校准版在另外 288 组真实仿真抓握图像上的平均方向误差从 18.66° 降到 17.32°。开发集上校准版相对第 480 轮的配对命中率差为 +0.26 个百分点，95% 区间为 [−2.37, 2.90]。 [闭环评估](../runs/resume_calibrated_validation/report.json) · [配对差](../runs/resume_calibrated_validation/paired_vs_anchor480.json) · [方向干预](../runs/resume_direction_diagnostic_deployed/report.json)

第 900 轮训练使用 1,562 对新增分支轨迹。每条轨迹前 4 步执行干预，之后 16 步让视觉策略根据新图像和关节观测控制。全程共 345,600 个计时仿真步。与第 480 轮相比，190 个完全匹配的抓姿上，整段掉落率减少 10.26 个百分点，命中率减少 3.16 个百分点。 [900 轮训练](../runs/resume_contact_feedback_900/report.json) · [配对差](../runs/resume_feedback_selection/val_policy_00900/paired_vs_anchor480.json)

## 四个独立种子的视觉策略评估

开发集对比了本轮第 180、360、540、720 轮以及上一轮的图像方向校准版本。校准版以 37/384 个正确目标命中入选。固定其 SHA-256 后，使用种子 99711～99714，在 24 个训练物体的新抓姿上执行 25°～55° 随机轴目标，最多 6 秒。每组抓姿执行两个相反目标。配对分析只使用初始物理状态、图像及目标均匹配的抓姿。 [选型记录](../runs/resume_response_selection/selection.json) · [独立评估](../runs/resume_response_heldout/report.json) · [选中部署权重](../runs/resume_optical_calibration/goal_calibrated.ts)

| 条件 | 正确目标命中 | 相反目标命中 | 全回合掉落 |
|---|---:|---:|---:|
| 校准版，实时掌心图 | 52/766 | 14/766 | 130/766 |
| 同一权重，固定首帧掌心图，本体保持实时 | 47/768 | 13/768 | 186/768 |
| 原第 200 轮策略 | 33/766 | 19/766 | 119/766 |
| 零动作 | 7/766 | 6/766 | 31/766 |

实时图组比原第 200 轮的配对命中率高 2.37 个百分点，95% 区间 [0.39, 4.34]。对同一权重，实时图相比固定首帧使掉落率减少 7.20 个百分点，区间 [4.32, 10.08]。命中率增加 0.65 个百分点，区间 [−1.05, 2.23]。实时图组的终点姿态误差平均比起点大 15.26°。原方块 S9 控制器使用模拟姿态测量和数值目标，在相同开发协议上命中 92/382，视觉策略在开发集命中 37/384。 [原 S9 开发集参照](../runs/resume_native_s9_reference/report.json)

## GPU 6 上的 1,200 轮续训

使用上表的视觉策略作为起点。开发种子上将 Actor 输出层的权重和偏置整体乘以 0.65 或 1.45，分别命中 23/384 和 31/384，同时复测的原幅度命中 32/382。长训保留原幅度。 [幅度对照](../runs/gain_diagnostic_validation/selection.json)

每个 Actor 更新从回放独立抽取 128 个真实观测和各自的 GRU 前缀记忆。纠正了独立抽样路径遗漏另一张目标图重标记的问题。现在可为同一起点选取该抓握内曾达到且连续两帧稳定的姿态，重新渲染为目标图。`actor_achieved_goal_fraction` 统计实际替换的比例。30% 的训练目标先按 18°～32° 采样，12% 的训练目标再按 55°～125° 采样，其余目标沿用 25°～55°。开发和主要测试保持 25°～55°。在探索回合中，部分动作按视觉方向和先前实测的局部转动响应作扰动。确定性策略和部署包仅执行 Actor 输出。

20 轮冒烟最后五轮的平均重建和预测损失为 0.1886、0.1987，裁剪前 Actor 梯度范数均值为 5.34。确定性步的全程平均 wdir 为 −0.0139 rad/s，采集与端到端吞吐为 823 和 294 环境步/秒。完整训练同样使用 K=20、H=20，开发选型使用 99641、99642，独立测试为 99821～99824。 [冒烟报告](../runs/guided_hindsight_smoke20/report.json) · [完整训练配置](../runs/guided_hindsight_1200/settings.json)

在独立的动作分叉上，`score_contact_forks.py --local-gradient` 对两组动作的中点反传，预测向哪一组动作调整可使目标误差更小。第 200 轮在 490 个合法的八步起点上，选中动作比随机选平均多进展 1.04°，95% 区间 [0.73°, 1.37°]，入场策略为 0.82°。另一组干预在第八步后改回实时视觉控制，第 400 轮在第 16 步的收益仅为 0.14°，区间 [−0.20°, 0.48°]。 [八步动作分叉](../runs/overnight_contact_dev/guided200_bptt_slope.json) · [恢复实时反馈的分叉](../runs/resume_guided_perturbation_dev/guided400_bptt_slope.json)

长训共 460,800 个计时仿真步，采集 639 FPS、端到端 281 FPS，全程确定性 wdir 为 −0.0484 rad/s。最后 100 轮的平均重建损失为 0.1553，多步预测损失为 0.1772。开发集选中第 400 轮。用 48 组独立观测检查，该部署包的动作和 GRU 记忆与训练模型完全一致，第 20 步转动进展对首步动作的梯度范数为 1.03×10⁻⁴。 [长训报告](../runs/guided_hindsight_1200/report.json) · [第 400 轮部署包](../runs/guided_hindsight_1200/policy_00400.ts) · [梯度和导出核对](../runs/guided_hindsight_evaluation/selected_bptt.json)

| 99821～99824 的六秒独立仿真 | 命中 | 相反目标命中 | 全回合掉落 | 平均终点角度进展 |
|---|---:|---:|---:|---:|
| 第 400 轮，实时图 | 51/766 | 12/766 | 100/766 | −13.27° |
| 同一权重，固定首帧 | 52/766 | 12/766 | 133/766 | −19.56° |
| 长训前的校准策略，实时图 | 55/766 | 10/766 | 141/766 | −17.33° |
| 零动作 | 5/766 | 5/766 | 33/766 | −10.02° |

在 383 个匹配的抓姿上，第 400 轮相对校准策略的命中率差为 −0.52 个百分点，95% 区间 [−2.48, 1.44]。掉落率降低 5.35 个百分点，区间 [2.87, 7.96]，终点角误差改善 4.07°，区间 [1.87°, 6.29°]。51 次命中的首次到达时间中位数为 0.85 秒，19 次在回合末帧仍处于容差内。 [独立评估](../runs/guided_hindsight_evaluation/report.json) · [到达时间](../runs/guided_hindsight_evaluation/trained/time_to_goal.json)

### 大角度与原方块控制器对照

目标扩大到 55°～125° 时，第 400 轮策略正确命中 4/510、掉落 103/510，旧视觉策略命中 1/512、掉落 139/512。相同物理起点的配对比较中，掉落率降低 6.89 个百分点，95% 区间为 [3.94, 9.84]。命中率差为 +0.59 个百分点，区间为 [0.00, 1.38]。 [大角度实测](../runs/guided_wide_heldout/report.json)

原方块 S9 读取模拟相机姿态包及数值目标。它在 25°～55° 的开发集上命中 92/382。把目标和相机姿态一起转换到每次抓握的起点参考系后，命中 88/384。在同一开发协议上，用视觉 GRU 估计历史输入并复用 S9 动作层，65% 和 100% 混合系数分别命中 15/384 和 8/384，同时复测的旧视觉策略命中 31/384。以上两个初始化均未入选。 [S9 原坐标](../runs/resume_native_s9_reference/report.json) · [S9 相对坐标](../runs/s9_relative_frame_diagnostic/report.json) · [视觉动作迁移开发集](../runs/relative_motor_dev/selection.json)

在两个独立种子的 11,354 个实测时间点，将 S9 的一个输入替换成视觉隐状态的估计值，其他输入保持实测。单独替换位置历史、关节指令历史或图像间目标方向后，归一化动作相对原输出的均方根误差分别为 0.344、0.441 和 0.051。各项误差有关联，应分别解释。 [逐项输入干预](../runs/relative_motor_fit/input_diagnostic.json)

在第 400 轮权重上加入关节指令辅助监督、两目标 Critic 和想象起点手姿及位置校准，GPU 6 的 20 轮冒烟覆盖 24 种物体。最后五轮平均重建损失 0.1486、多步预测损失 0.1765、Actor 梯度范数 4.5776。全程无探索动作的 wdir 为 −0.0156 rad/s，采集和端到端吞吐分别为 818 与 286 环境步/秒。26 项 CPU 测试通过，覆盖部署进程独立性、末步物理奖励回传首步动作、冻结参数梯度及回合时序。 [冒烟报告](../runs/paired_servo_smoke20/report.json) · [测试代码](test_image_goal.py)

## 方块 S9 奖励的多物体视觉长训

长训在 GPU 6 从第 150 轮完整检查点恢复，换随机种子并重建优化器和回放，继续 750 轮。按三个开发种子的命中率选中第 150 轮。另四个留出种子覆盖训练物体池中的 24 种几何、新抓姿和 25°～55° 随机目标。每个抓姿分别展示两个相反目标。

| 留出条件 | 命中 | 全回合掉落 |
|---|---:|---:|
| 第 150 轮视觉策略 | 60/762 | 77/762 |
| 同策略重复首帧，关节和记忆继续更新 | 51/764 | 122/764 |
| 之前的视觉基线 | 67/766 | 135/766 |
| 零动作 | 11/768 | 31/768 |

377 组输入逐字节匹配的抓姿上，长训策略相对旧基线的命中率差为 −1.06 个百分点，95% 区间 [−3.18, 0.93]。掉落率差为 −7.56 个百分点，区间 [−10.34, −4.77]。策略在起始误差 25°～35°、35°～45° 和 45°～55° 三组分别命中 39/234、13/266 和 8/262。56.7 mm 方块几何命中 3/30。该子集包含随机材质。导出验证使用 48 组传感器输入，动作和记忆误差均为零，第 20 步奖励回传首步动作的梯度范数为 0.000134，冻结参数梯度写入为零。 [部署策略](../runs/paired_servo_900/policy_00150.ts) · [配对留出评估](../runs/paired_servo_selection/report.json) · [梯度检查](../runs/paired_servo_selection/selected_bptt.json)

在两个独立开发种子上，原方块 S9 保留数值目标与模拟姿态包时命中 88/384。保留其测得的历史输入，仅在第 0 步用目标图与当前图推算目标时，命中 59/384。逐帧用图像比较更新目标时命中 65/382。这两项是对 S9 输入的干预实验。 [数值目标](../runs/s9_relative_frame_diagnostic/report.json) · [首帧目标](../runs/native_visual_target_once/report.json) · [逐帧目标](../runs/native_visual_target_updated/report.json)

在 256 维 GRU 中保留 16 维首帧视觉特征和一个更新标志后，本轮标准 Actor 完成 20 轮冒烟和 625 轮在线长训。长训计时段采集 240,000 个环境步，末 100 轮的重建、多步预测损失和 Actor 梯度范数为 0.1816、0.1935、3.0751。全程无探索动作的 wdir 为 −0.0494 rad/s，采集及端到端速度分别为 616 和 261 环境步/秒。 [625 轮训练记录](../runs/reset_anchor_625/report.json) · [首帧保留验证](../runs/reset_anchor_initial/calibration.json)

将想象奖励的目标旋转由起始图像对估计，并在完整 20 步内固定后，单独做了 20 轮冒烟。末五轮的重建、多步损失及 Actor 梯度范数为 0.2210、0.2284、5.2771。全程 wdir 为 −0.0109 rad/s，采集及端到端速度为 815 和 280 环境步/秒。第 20 步的独立物理奖励在第 0 步动作上产生 0.0000840 的梯度范数，冻结参数梯度写入为零。 [纯视觉目标冒烟](../runs/measured_goal_smoke20/report.json) · [独立梯度检查](../runs/measured_goal_smoke20/bptt_check.json)

另一个视觉初始化沿用 S9 的动作层。用两批纯视觉策略自己执行的轨迹监督关节和姿态历史，再用真实图像对校准目标方向。三个开发种子上正确目标命中 63/576、相反目标命中 14/576、全回合掉落 28 次。同场复测的第 150 轮视觉策略命中 52/574、掉落 65 次。在可精确配对的 287 个抓姿上，命中率差为 +1.57 个百分点，95% 区间 [−1.57, 4.70]，掉落率差为 −6.45 个百分点，区间 [−9.23, −3.66]。这一步的变化来自输入校准和动作初始化，BPTT 训练收益须与该初始化单独比较。 [开发选型](../runs/onpolicy_servo_dev/selection.json) · [同抓姿差值](../runs/onpolicy_servo_dev/paired_vs_incumbent.json)

## 首版已验证的策略

从 `runs/image_goal_transfer_forks_300/policy_00200.ts` 加载部署策略。对应的训练参数为同目录的 `models_00200.pt`。`policy.ts` 是该次训练的末轮导出。模型在 GPU 6 训练了 300 轮，前 60 轮先训练世界模型。三个候选检查点在同一验证集上比较，第 200 轮正确目标命中 14/192，相反目标命中 5/192。选型记录、策略哈希和完整留出结果在 `runs/image_goal_comparison_transfer/`。

同一迁移架构另行通过 GPU 6 的 20 轮冒烟验证。32 个并行环境共采集 2,560 步，前 4 轮预热，后 16 轮 Actor 梯度范数为 1.165～1.657。最后 5 轮平均重建损失 0.2303，多步预测损失 0.2346。全程无噪声步的 `wdir` 为 −0.0248 rad/s，采集 557 FPS，端到端 138 FPS。详见 `runs/image_goal_transfer_smoke_20/report.json`。选定的第 200 轮策略在 576 组仿真图像上导出前后的动作和 GRU 记忆完全一致。仅用第 20 步角度进展反传，首步动作梯度范数为 9.73×10⁻⁵，冻结参数的梯度写入数为 0。

评估使用训练集中 24 个物体的新抓姿与目标。两个独立测试种子各产生 96 个抓姿，每个抓姿执行两个相反的目标，共 384 个回合。命中要求误差小于 0.25 rad 并连续保持两个控制步。下表的掉落统计覆盖整个 6 秒观测期，包括已经命中后继续运行的时段。

| 策略 | 正确目标命中 | 相反目标命中 | 掉落 | 相对起点的平均最佳进展 |
|---|---:|---:|---:|---:|
| 第 200 轮视觉策略 | 15/384 | 7/384 | 49/384 | 7.20° |
| 第 20 轮冒烟策略 | 9/384 | 12/384 | 28/384 | 5.99° |
| 零动作 | 3/384 | 2/384 | 14/384 | 2.92° |

选中策略的正确图相比相反图，命中率提高 2.08 个百分点，抓姿配对 bootstrap 95% 区间为 [0.26, 4.17]，最佳角度进展多 2.02°，区间为 [1.24°, 2.83°]。与冒烟策略有 190 个抓姿在两次评估中的输入逐字节匹配，正确图命中率差为 +1.58 个百分点，区间为 [−0.53, 3.68]。掉落率差为 +5.53 个百分点，区间为 [1.05, 10.00]。当前证据支持仿真中的目标图对转向有贡献，绝对成功率仍低。真实手和未见物体尚待验证。

额外对照固定每个抓姿自己的第一张相机图，继续更新关节反馈、上一动作和 GRU 记忆。该组命中 16/384。191 个可跨条件精确匹配的抓姿上，实时图相对固定首帧的命中率差为 −0.26 个百分点，95% 区间为 [−2.09, 1.83]。此次评估尚未观察到后续图像改善命中率。逐样本结果与配对差分别在 `held_first_frame/` 和 `live_minus_held_first_frame.json`。

在另一组 288 个已核对物理初态、抓握图和两张目标图的起点，目标方向读出的平均角误差为 19.04°。对同一起点附近两个动作分别做 8 步隐空间推演，在实际效果相差超过 0.5° 的 220 对中选对了 116 对。相对随机选择的平均收益为 0.01°，95% 区间为 [−0.90°, 1.00°]。按仿真实际结果每次选较好动作可得 4.35°。这个检查直接衡量世界模型能否为 Actor 选出更有利的动作。结果见 `runs/image_goal_dynamics_transfer_matched/report.json`。

从项目根目录可以用已有的动作分支训练数据复现这组选型实验。以下命令使用新的输出目录。

```bash
experiment=experiments/so3_visual_latent_supermimic_20261204
vision=experiments/so3_rgb_supermimic/runs/multiobj_pretrain_v8_fullso3/multiobj_encoder_pretrained.pt
gpu=GPU-49752511-2258-d259-b033-14e44ace3dc7
flock -n dexterity/results/gpu6.lock env CUDA_VISIBLE_DEVICES="$gpu" bash python_left_upstream_v8.sh \
  "$experiment/image_goal_latent/train.py" --updates 300 --envs 48 --batch 8 --model-steps 2 --wm-only 60 \
  --paired-goals --exploration 0.26 --explore-rho 0.86 --motion-weight 1 --fork-batch 8 \
  --forks "$experiment/runs/image_goal_action_forks_train" --pretrained-vision "$vision" \
  --checkpoint-every 100 --out "$experiment/runs/transfer_replica"
flock -n dexterity/results/gpu6.lock env CUDA_VISIBLE_DEVICES="$gpu" bash python_left_upstream_v8.sh \
  "$experiment/image_goal_latent/compare_policies.py" --train "$experiment/runs/transfer_replica" \
  --baseline "$experiment/runs/image_goal_gpu6_verified/policy.ts" --out "$experiment/runs/comparison_replica"
```
