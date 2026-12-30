# G1 深度策略 sim2sim

日常入口见 [仓库 README](../../../README.md)，场景维护见 [MuJoCo 目录说明](../../../mujoco/README.md)。以下命令在仓库根目录执行。

## 选择策略

```bash
./g1 list
./g1 -c config_climb_depth_ppo_30000.yaml
```

每次运行选择一份配置。要分别看仿真和控制日志，可在两个终端各运行一条。

```bash
./g1 sim -c config_climb_depth_ppo_30000.yaml
./g1 ctrl -c config_climb_depth_ppo_30000.yaml
```

| 配置 | 策略目录，相对 `config/policy/climb/` | 本体维度 | Actor 输入 | 采集频率 | 默认延迟 |
| --- | --- | --- | --- | --- | --- |
| `config_climb.yaml` | `v2` | 96 | 160 | 30 Hz | 0 ms |
| `config_climb_depth_ppo_30000.yaml` | `depth_ppo_30000` | 96 | 160 | 30 Hz | 20 ms |
| `config_climb_v0.yaml` | `v0` | 480 | 544 | 25 Hz | 0 ms |
| `config_climb_v1.yaml` | `v1` | 480 | 544 | 25 Hz | 0 ms |

PPO 30000 的导出来源、训练配置名和 5 个原始文件的 SHA-256 见 [source_manifest.json](config/policy/climb/depth_ppo_30000/source_manifest.json)。`./g1 check` 会核对这些摘要。

## 深度相机模式

从仓库根目录启动。以下三条命令任选一条。PPO 30000 默认使用 `play`。

```bash
./g1 -c config_climb_depth_ppo_30000.yaml --depth-mode clean
./g1 -c config_climb_depth_ppo_30000.yaml --depth-mode play
./g1 -c config_climb_depth_ppo_30000.yaml --depth-mode train
```

| 模式 | 模拟延迟 | 图像扰动 |
| --- | --- | --- |
| `clean` | 0 ms | 关闭 |
| `play` | 固定 20 ms | 关闭 |
| `train` | 启动和每次重置时在 0–40 ms 均匀抽取基础延迟，逐帧叠加 ±5 ms 均匀抖动，最低为 0 ms。整帧丢失率 1% | 读取所选策略的 `params/deploy.yaml` 中的 `depth_camera` |

`train` 仅适用于单帧本体的 PPO 30000 和 DAgger v2。模拟器启动时在一个采集周期内随机选择相位。重置会清空等待交付的图像，保留采集相位，并立即交付带噪首帧初始化历史。只有新采集的图像会加噪。控制器在 50 Hz 控制周期中重复使用同一帧时，像素保持不变。MuJoCo 预览显示最近交付的图像。日志中的 `age_ms` 还包含采集与控制周期的时间差，丢帧时会增大。

PPO 30000 按其训练配置使用以下图像扰动。

- 高斯噪声标准差随深度从近端 0.01 m 线性增至远端 0.03 m。单像素丢失概率为 1%。
- 水平邻域内深度差超过 0.25 m 时，远侧边缘以 30% 概率缺失。每个 2×3 像素块另有 0.5% 概率缺失。
- 每帧有 50% 概率进行 3×3 高斯模糊，仅对有效点加权。另有 0.2% 概率用随机异常图像替换整帧。这种异常帧仍可交付，整帧丢失时则继续使用上一帧。

DAgger v2 按自己的配置只加固定标准差 0.01 m 的像素噪声和 1% 的单像素缺失，并启用其时序随机化。所有扰动仅用于仿真测试，参数来自训练假设，不能用作实机相机的标定或延迟补偿。

### 复测相机扰动

```bash
./g1 check -c config_climb_depth_ppo_30000.yaml --depth-mode train --depth-seed 42
./g1 -c config_climb_depth_ppo_30000.yaml --depth-mode train --depth-seed 42
```

第一条在固定姿态下检查 1 秒仿真时间，输出采集、丢弃和交付帧数，统计包含重置首帧。截止时仍在排队的帧尚未计入交付。第二条启动模拟器和控制器。省略 `--depth-seed` 时会生成随机种子并打印在启动日志中。固定种子能在同一构建和相同采集、重置顺序下复现扰动序列，无法保证机器人轨迹相同，也无法与 PyTorch 按种子逐像素复现。

分开运行时只给 `./g1 sim` 添加深度参数。原有 `--depth-delay-ms 0` 和 `--depth-delay-ms 20` 分别等同于 `clean` 和 `play`，不能与 `--depth-mode` 同时传入。`train` 不会叠加原配置的固定 20 ms 延迟。

如需用 `-c` 长期选择同一组参数，可在 `deploy/robots/g1/config/` 新建一个继承配置。命令行模式优先，`simulation.depth_mode` 优先于继承的 `depth_delay_ms`。仅在 `train` 下可选填 `depth_seed`，范围为 0 至 4294967295。

```yaml
extends: config_climb_depth_ppo_30000.yaml
simulation:
  depth_mode: train
  depth_seed: 42
```

## 键盘与状态切换

在控制器终端用数字键切换状态。聚焦仿真窗口后按 `R` 复位，按空格暂停或继续。请先确认窗口中有深度图，再进入 Climb。

| 状态 | 键盘 | 手柄 | 行为 |
| --- | --- | --- | --- |
| Passive | `1` | LT + B | Climb 系列配置下 kp、kd 和前馈力矩均为 0 |
| FixStand | `2` | LT + 方向上 | 2 秒插值到训练默认站姿 |
| Climb | `3` | RT + A | 需要新鲜深度帧 |
| Velocity | `4` | RT + 方向上 | `velocity/v0` |
| Recovery | `7` | RB + Y | `recovery/v5` |

Passive 可按 `2` 进入 FixStand，站稳后按 `4` 测速度或按 `3` 切换深度策略。也可沿用 `7 → 4 → 3`。可用切换路径见 [config_climb.yaml](config/config_climb.yaml)。平地 `config.yaml` 的 `3` 和 `4` 有不同含义。

Climb 下按小写 `w` 请求前向 1 m/s，`s` 请求后退，`a/d` 横移，`q/e` 转向。无速度键且手柄回中时目标速度为零。键盘基于终端字符和按键重复，松开后在读键超时后回零。速度指令和实际行进速度可能有差异。

## 观测与动作

```text
速度指令、投影重力、骨盆角速度、关节相对位置、关节速度、上一原始动作
    → policy_normalizer.npz 只归一化本体
4 × 32 × 48 深度 → 0-depth.onnx → 64 维特征
[本体, 64 维特征] → actor.onnx → 29 维确定性动作
q_target = default_joint_pos + 1.0 × action
```

v2 与 PPO 只使用单帧本体，归一化向量长 6240，只有前 96 维参与 `(x - mean) / (std + eps)`。Hist5 按观测项各自堆叠五帧，向量长 6624，前 480 维参与归一化。数值由对应版本的 NPZ 提供。进入状态或重置后清空历史，首张有效图填满四帧。

单帧场景启动时验证 29 个策略、MuJoCo 和 SDK 关节映射，校验 pelvis 主 IMU、wxyz 四元数和局部 XYZ 角速度。MuJoCo 使用直接力矩 motor，显式 PD 仅由 SDK 桥接计算一次，按配置限制力矩并抑制越过速度上限后的继续加速。这与训练时 ImplicitActuator 的数值积分及硬速度约束仍有差异。

## 相机与时序

- 单帧版使用 `climb/scene_climb_v2.xml`。训练配置顶层 `depth_camera` 定义目标流，`scene.depth_camera` 定义渲染代理。当前 848×480 源内参来自训练回退值，`fx=446.802773`、`fy=432.971461`、`cx=423.5`、`cy=239.5`，没有使用实机标定。
- 代理为 48×32，方形像素焦距约 24.236943。按半像素约定和 floor 选择源像素中心，按 float32 nearest、`align_corners=False` 和 ties-to-even 选取代理像素。对选中的像素发射射线，将距离乘以光轴余弦得到米制 Z。
- 射线包含机器人可见网格和场景 group 1、2，保留自身遮挡。几何射线和 RTX 在材质、可见性及边缘采样上仍可能有差异。有限且在 [0.3, 3.0] m 内的 Z 线性映射到 [0, 1]，其余点映射为 1。
- 物理步长 5 ms，按仿真时间和绝对截止时刻采集，实际间隔 30 或 35 ms。深度 UDP 地址为 `127.0.0.1:15151`。控制端依据 `LowState.tick` 每 20 ms 更新一次历史，按旧到新排列，无新图时沿用最近已到达帧。旧序列和退役 session 会被拒绝。
- v0/v1 使用 `climb/scene_climb.xml`、旧投影和 25 Hz 相机。启动器自动省略 `--depth-config`。

### 看到告警时

单帧方案通过仿真时钟协调，没有动作确认的严格锁步。日志中 `RTF` 是仿真时间与墙钟时间的比值，`age_ms` 是当前图像帧龄，`held_steps` 和 `max_lateness_ms` 显示漏拍与调度迟到。

`sim2sim.allow_slow_simulation: true` 时，RTF 低于 0.8 会告警并继续，高于 1.2 仍触发保护。允许短暂漏拍，保持上一动作和图像，按绝对时间网格恢复。当前配置下单次迟到超过 60 ms、滚动一秒漏掉超过 3 个控制周期，或仿真时钟、图像超过 0.5 秒无更新，都可能退回 Passive。长时间暂停窗口也会触发超时。

## 可选离线工具

`./g1 test` 运行已登记的回归。给新单帧策略单独验证 ONNX、本体和标准 v2 场景，可以运行以下命令并替换最后的版本目录。这个 C++ 测试使用临时回环 UDP 端口。

```bash
G1=deploy/robots/g1
"$G1/tests/build/climb_depth_offline_test" --policy "$G1" "$G1/config/policy/climb/depth_ppo_30000"
```

需要重新生成参数时，先准备匹配版本的训练源码、env.yaml、agent.yaml、导出模型和含 NumPy、PyYAML 的 Python 环境。以下操作会写入所选版本的 `params/deploy.yaml`。日常切换策略无需执行。

```bash
/usr/bin/python3 deploy/robots/g1/tools/prepare_climb_v2.py \
  --training-root ../instinct_xu \
  --policy-dir deploy/robots/g1/config/policy/climb/depth_ppo_30000 \
  --parameters-only
```

`prepare_climb_v2.py` 仅在选择 v2 且省略 `--parameters-only` 时重建共享 v2 XML 和更新 FixStand。`prepare_climb_assets.py` 专用于旧版 v0 参数和旧箱体，保留共用控制配置。`verify_climb_v2_reference.py` 可用带 PyTorch 的环境对照训练源码，运行前请检查匹配的训练版本。
