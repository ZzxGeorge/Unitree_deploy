# G1 恢复策略部署

本文对应平地 [config.yaml](config/config.yaml)。Climb 系列在按键和站姿上有差异，详见 [Climb 说明](README_CLIMB_SIM2SIM_ZH.md)。

## 模型与配置

两组模型均随本仓库提供，原始迁移来源为 `unitree_lab_deploy/deploy/robots/g1_29dof/config/policy`。

| 状态 | 目标策略目录 | 采用的源模型 |
| --- | --- | --- |
| Recovery | `config/policy/recovery/v5` | 配置固定为 v5 `exported/policy.onnx` |
| Mimic_GangnamRecovery | `config/policy/mimic/gangnam_style_recovery` | 源目录当前的 `exported/policy.onnx` |

只迁移选中的版本、部署参数、对应训练元数据和 Gangnam 动作 CSV。无需依赖 lab 目录运行。
Recovery 保留 50 Hz 推理、29 关节映射、PD 参数、动作缩放、5 帧观测历史，以及
`max_acceleration: [0.5, 0.5, 0.5]` 的速度指令限制。
未配置 `max_acceleration` 的原有策略仍直接使用原来的速度指令。

Gangnam 使用独立 `State_MimicRecovery`，不会替换原有 `State_Mimic`。
其 60 Hz CSV 按源实现插值到 50 Hz 控制周期，按 SDK 电机顺序读取后转换为策略关节顺序。
为避免覆盖原有 Mimic 的观测注册，新部署 YAML 中的运动指令、锚点方向和时间步观测项增加了
`recovery_` 前缀；模型输入组仍为 `obs`（154 维）和 `time_step`（1 维），数值和拼接顺序保持一致。

## 切换按键

| 当前状态 | 目标状态 | 手柄 | 键盘 |
| --- | --- | --- | --- |
| Passive / Velocity | Recovery | RB + Y | 7 |
| Velocity | Mimic_GangnamRecovery | RB + B | 6 |
| 两个新增状态 | Passive | LT + B | 1 |
| 两个新增状态 | Velocity | RT + A | 3 |

RB + X 和键盘 4 继续进入原有 Mimic_Backflip；RB + A 和键盘 5 继续进入 Mimic_Kongfan。

Gangnam 相对目标躯干倾角超过 0.65 rad 时暂停动作进度，向同一个 Gangnam 模型发送
`recovery_joint_pos` 和零关节速度命令。倾角、关节位置误差、角速度和关节速度分别满足
0.20 rad、0.15 rad RMS、0.60 rad/s、0.75 rad/s RMS，并连续保持 1 秒后，从跌倒采样点续播。
恢复期间不计入动作播放时间；动作结束回到 Velocity。单独的 Recovery 通过手动按键退出。
`recovery_root_height` 与源配置保持一致；当前策略观测不包含根部高度，该字段不参与电机命令计算。
DDS 超时转 Passive 的原有检查仍适用于新增状态。

## 编译和运行

在仓库根目录执行。

```bash
./g1 build
./g1 -c config.yaml
```

## 离线验证

在仓库根目录运行 `./g1 test`。如只需要单独运行恢复测试，进入 `deploy/robots/g1` 后执行以下命令。

```bash
cmake -S tests -B /tmp/g1-recovery-tests -DCMAKE_BUILD_TYPE=Release
cmake --build /tmp/g1-recovery-tests -j2
ctest --test-dir /tmp/g1-recovery-tests --output-on-failure
```

测试使用内存中的 LowState / LowCmd，编译真实策略源码并运行 ONNX 推理，不创建 DDS 通道。
覆盖原有与新增状态的加载和推理、模型输入维度、CSV 插值、关节映射、速度指令限制、
跌倒暂停、稳定站立等待、恢复续播及超时检查。离线验证不能替代仿真或真机运动效果验证。
