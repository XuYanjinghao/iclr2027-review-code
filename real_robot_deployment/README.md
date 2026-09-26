# 真机单机部署（相机 + 推理 + 双臂控制）

这个目录的运行架构是**一台控制电脑内的单进程闭环**，不需要推理服务器：

`3 路 RealSense → 384×384 RGB → 本地 V3 Stage2 → 30×D324 → MuJoCo 逆解 → ROS iiwa + USB-CAN DexHand`

相机顺序、坐标系和硬件映射固定为训练数据合同：

- `first_person, wrist_left, wrist_right`，每路输入 `384×384`；策略内部取当前帧与 `step-8` 帧。
- D324 使用数据集自己的 MuJoCo world 坐标系，不要求第三人称相机外参。
- canonical left = 右 iiwa + 左 DexHand；canonical right = 左 iiwa + 右 DexHand。
- 策略输出必须是绝对动作 `[30,324]`，不是归一化动作。

## 1. 在训练服务器上生成可搬运目录

训练结束后运行（把参数换成最终 Stage2 产物）：

```bash
cd /path/to/workspace/Dex/real_robot_deployment
python scripts/build_transfer_bundle.py \
  --stage2-config /absolute/path/to/final_stage2.yaml \
  --checkpoint /absolute/path/to/final_stage2_checkpoint.pth \
  --latent-stats /absolute/path/to/latent_statistics.pt \
  --vjepa-repo /absolute/path/to/vjepa2 \
  --vjepa-weights /absolute/path/to/vjepa2_weights.pth
```

脚本会复制推理源码、V-JEPA、normalizer/statistics 和权重，并生成 `artifacts/manifest.json` 哈希清单。之后整体复制 `real_robot_deployment/` 到控制电脑即可。

打包脚本会先展开训练 YAML 的 `extends`，把在线视觉输入切换为 raw RGB，并启用 inference-only 图。复制完成后，在控制电脑运行的 `preflight.py` 会重新计算 checkpoint、V-JEPA、latent statistics 和展开后配置的 SHA256，防止移动过程中损坏或混用权重。

## 2. 控制电脑准备

需要 NVIDIA GPU/CUDA、与训练环境兼容的 PyTorch、ROS1（含 `rospy/sensor_msgs/std_msgs`）、librealsense/`pyrealsense2`、MuJoCo 和 DexHand 官方 `pyzlg_dexhand` SDK。

```bash
pip install -r requirements.txt
```

编辑 `configs/hand.yaml`，把 `/opt/pyzlg_dexhand` 改成控制电脑上的 SDK 目录。确认左右 CAN 设备序号；当前沿用采集源码：右手 index 0，左手 index 1。确认 `configs/iiwa.yaml` 的四个 ROS topic 与现场一致。

先做离线检查：

```bash
python scripts/preflight.py --load-model
python scripts/preflight.py --load-model --check-cameras
```

## 3. 必须先做 MuJoCo 与 dry-run

机器人上电但不允许下发动作时，读取一次真实姿态和三路图像：

```bash
python scripts/capture_snapshot.py --output snapshot.npz
python scripts/mujoco_validate.py \
  --snapshot snapshot.npz --task-id <训练配置中的任务ID> --output predicted_chunk.mp4
```

逐帧检查 30 帧回放中的左右手、方向、抓取趋势和关节突变。通过后至少运行一次真机 dry-run；它会连接相机与硬件反馈并完成本地推理/逆解，但绝不发布命令：

```bash
python scripts/run_local_policy.py --task-id <训练配置中的任务ID>
```

日志位于 `logs/*.jsonl`，包含每次 D324 状态、动作、物理关节命令、IK 残差、相机时差和推理耗时。

在训练服务器上还可以先用原始真机数据做多次重规划的 teacher-forced 回放。它按训练合同读取 `first_person, wrist_left, wrist_right`，使用真实 D324 state 和 RGB 观测，每 8 帧推理一次并拼接动作；输出视频从左到右是原始 RGB、模型轨迹、记录动作参考：

MuJoCo 场景采用数据集记录的实体配对：左 DexHand 装在 `right_iiwa`，右 DexHand 装在 `left_iiwa`。`configs/calibration.json` 同时校验主场景和两份手臂 XML 的哈希。

```bash
CUDA_VISIBLE_DEVICES=1 python scripts/dataset_model_replay.py \
  --config configs/deployment_server_validation.yaml \
  --task-id task1 --episode-index 24 --execute-horizon 8 \
  --output-dir outputs/dataset_model_replay
```

默认回放整个 episode；`--max-steps` 可用于短片段调试。视频回放需要系统安装 `ffmpeg`。测试会生成可直接播放的 H.264 MP4、预测/参考 D324 的 NPZ 和 JSON 指标，并用部署配置里的 IK/关节跳变阈值写出 `deployment_safety.passed`。即使动作未通过安全检查，离线视频也会完整渲染并标记为不可用于真机执行。它验证的是完整部署推理链路及开环趋势，不等价于真机闭环成功率；图像与 state 都来自数据集，模型预测不会反过来改变下一帧观测。任何动态验证片段的 `deployment_safety.passed=false` 都禁止直接真机执行。

## 4. 真机执行门

只有同时完成以下条件才会发命令：

1. 现场有可触及的物理急停，机械臂低速、无人员处于工作空间；
2. 将 `configs/deployment.yaml` 的 `hardware_execution_enabled` 手工改为 `true`；
3. 命令同时包含 `--execute` 和精确风险确认字符串。

```bash
python scripts/run_local_policy.py \
  --task-id <训练配置中的任务ID> \
  --execute \
  --acknowledge-risk I_HAVE_A_PHYSICAL_ESTOP
```

第一次测试建议把 `execute_horizon` 设为 1，并在远离物体的位置测试很短时间。任何相机不同步、反馈过期、NaN、IK 超差或单步目标跳变都会 fail-closed：保持当前臂位并停止。Ctrl-C 同样请求 hold。

注意：当前执行器采用保守的“推理一个 chunk，再执行其前 N 帧”方式。请根据日志确认本机推理耗时；若耗时会造成明显 chunk 间停顿，不应直接提高速度，而应先启用/验证异步 RTC 执行器。
