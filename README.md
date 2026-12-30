# Unitree_deploy · G1 29DoF 统一部署框架

在 Linux 上用同一套 C++ 控制器和 MuJoCo 测试不同策略。`-c` 选择一份控制器 YAML，仓库根目录的 `./g1` 同时读取其中的场景、策略版本和深度延迟。运行时无需 Isaac Lab、训练仓库或另一份 unitree_mujoco 源码。

**[Stage 4A 视觉连续翻越使用说明](deploy/robots/g1/README_STAGE4A_ZH.md)** 介绍 6612D 单图策略、连续箱体、深度噪声对照及云端回归。编译后用 `./g1 -c config_climb_stage4a_7000.yaml --course-seed 42` 启动。

## 安装与编译

以下步骤按 **Ubuntu 24.04 x86_64** 编写。本机验证使用 CMake 3.28、C++17、系统 Python 3.12、Unitree SDK2 和 MuJoCo 3.11.0。仓库内已包含控制器、定制仿真器源码、ONNX Runtime 1.22.0、G1 策略和场景资产。当前入口面向 **本机 sim2sim**。

### 1. 安装系统依赖并克隆仓库

```bash
sudo apt update
sudo apt install -y git curl ca-certificates build-essential cmake pkg-config \
  libboost-program-options-dev libyaml-cpp-dev libeigen3-dev libfmt-dev \
  libspdlog-dev zlib1g-dev libglfw3-dev python3 python3-yaml

git clone https://github.com/ZzxGeorge/Unitree_deploy.git unitree_mjlab_deploy
cd unitree_mjlab_deploy
```

后续命令均在仓库根目录执行。启动脚本使用 `/usr/bin/python3`，需要 Python 3.8 及以上和系统 PyYAML。建议使用 CMake 3.16 至 3.x。请用 Git 克隆以保留可执行权限和相对符号链接。

### 2. 安装 Unitree SDK2

已有兼容 SDK2 且包含 `unitree/dds_wrapper` 时可跳过。以下命令使用与本机验证一致的 [SDK2 提交](https://github.com/unitreerobotics/unitree_sdk2/commit/21d0a3b2c46ee48c8fdf2783becb6be3beb0a59b)，将 SDK 源码放在本仓库的同级目录。

```bash
git clone https://github.com/unitreerobotics/unitree_sdk2.git ../unitree_sdk2
git -C ../unitree_sdk2 checkout --detach 21d0a3b2c46ee48c8fdf2783becb6be3beb0a59b
cmake -S ../unitree_sdk2 -B ../unitree_sdk2/build \
  -DBUILD_EXAMPLES=OFF -DCMAKE_INSTALL_PREFIX=/opt/unitree_robotics
cmake --build ../unitree_sdk2/build -j 4
sudo cmake --install ../unitree_sdk2/build
```

### 3. 安装 MuJoCo

需要 [MuJoCo 3.11.0 完整 Linux 发布包](https://github.com/google-deepmind/mujoco/releases/tag/3.11.0)，编译窗口程序时会用到包内的 `simulate/` 源码。仅安装 Python 的 `mujoco` 包无法提供完整的构建目录。以下命令适用于 x86_64。

```bash
mkdir -p "$HOME/.mujoco"
curl -fL https://github.com/google-deepmind/mujoco/releases/download/3.11.0/mujoco-3.11.0-linux-x86_64.tar.gz \
  -o "$HOME/.mujoco/mujoco-3.11.0-linux-x86_64.tar.gz"
tar -xzf "$HOME/.mujoco/mujoco-3.11.0-linux-x86_64.tar.gz" -C "$HOME/.mujoco"
export MUJOCO_DIR="$HOME/.mujoco/mujoco-3.11.0"
```

如果已安装到上述默认目录，可以跳过下载和解压。使用其他位置时，将 `MUJOCO_DIR` 指向包含 `include/`、`lib/` 和 `simulate/` 的目录。

### 4. 编译与首次检查

```bash
./g1 build -j 4
./g1 list
./g1 check
```

编译会生成 `deploy/robots/g1/build/g1_ctrl` 和 `mujoco/simulate/build/unitree_mujoco`。`check` 无需图形桌面，会加载各配置和 XML，并对深度场景采样首帧。实际启动仿真窗口需要可用的图形桌面。

## 启动与切换策略

选择一条命令运行。切换到其他策略时先退出当前进程。

```bash
# 平地测试
./g1 -c config.yaml

# 单帧深度 DAgger
./g1 -c config_climb.yaml

# 单帧深度 PPO 30000
./g1 -c config_climb_depth_ppo_30000.yaml
```

最后一条等价于 `./g1 run -c config_climb_depth_ppo_30000.yaml`。它先加载场景做预检，再启动模拟器和控制器。默认仅用 `lo`、DDS domain 0。每次只运行一组进程，避免共用控制话题和深度端口。在控制器终端用数字键切换状态，聚焦 MuJoCo 窗口后可同时按住 W/S、A/D、Q/E 控制三轴速度。终端单键和手柄仍可用。按 `Ctrl+C` 停止联合启动的两个进程。更换配置时退出后重新运行，无需重新编译。

| 选择文件 | 主要策略 | 场景 | 深度 |
| --- | --- | --- | --- |
| `config.yaml` | Velocity、Recovery、3 个 Mimic 状态 | `scene_29dof.xml` | 关闭 |
| `config_climb.yaml` | DAgger v2 单帧本体 | `climb/scene_climb_v2.xml` | 30 Hz，0 ms |
| `config_climb_depth_ppo_30000.yaml` | Depth PPO 30000 单帧本体 | `climb/scene_climb_v2.xml` | 30 Hz，20 ms |
| `config_climb_stage4a_7000.yaml` | Stage 4A 6612D | `climb/scene_climb_stage4a.xml` 动态生成连续箱体 | 30 Hz，20 ms，可切换噪声 |
| `config_climb_v0.yaml` | v0 Hist5 | `climb/scene_climb.xml` | 25 Hz，0 ms |
| `config_climb_v1.yaml` | v1 Hist5 | `climb/scene_climb.xml` | 25 Hz，0 ms |

**按键随配置变化。** 平地配置中 `3` 是 Velocity、`4` 是后空翻。Climb 系列中 `3` 是 Climb、`4` 是 Velocity。两组均以 Passive 启动，`1` 返回 Passive，`2` 进入 FixStand，`7` 进入 Recovery。可用的切换路径由各状态的 `transitions` 决定。详见 [Climb 操作与时序](deploy/robots/g1/README_CLIMB_SIM2SIM_ZH.md) 和 [平地恢复与动作策略](deploy/robots/g1/README_RECOVERY_ZH.md)。

### PPO 30000 深度相机随机化

默认使用 `play`，固定延迟 20 ms，关闭随机噪声。用 `train` 开启训练时的图像噪声、局部缺失、模糊、异常帧、延迟抖动和丢帧。用 `clean` 检查无噪声、零附加延迟的基线。

```bash
# 每次启动随机采样
./g1 -c config_climb_depth_ppo_30000.yaml --depth-mode train

# 固定种子进行离线预检，去掉 check 即可用同一组相机扰动启动仿真
./g1 check -c config_climb_depth_ppo_30000.yaml --depth-mode train --depth-seed 42
```

分开启动时只给 `./g1 sim` 加深度参数。随机化仅作用于 MuJoCo，参数和复测方法见 [深度相机模式](deploy/robots/g1/README_CLIMB_SIM2SIM_ZH.md#深度相机模式)。

### 分两个终端运行

```bash
# 终端 1
./g1 sim -c config_climb_depth_ppo_30000.yaml

# 终端 2
./g1 ctrl -c config_climb_depth_ppo_30000.yaml
```

原控制器入口仍可配合已启动的模拟器使用。原生 `g1_ctrl` 只启动控制端。

```bash
./deploy/robots/g1/build/g1_ctrl -n lo -c config_climb_depth_ppo_30000.yaml
```

## 目录与修改入口

```text
unitree_mjlab_deploy/
├── g1                               # 构建、选配置、预检和启动
├── deploy/
│   ├── include/                      # 参数、FSM、观测、动作、推理
│   ├── health_logger/                # 可选运行记录
│   ├── thirdparty/                   # cnpy、ONNX Runtime 1.22.0 和许可
│   └── robots/g1/
│       ├── config/
│       │   ├── config*.yaml          # 一个启动方案一份文件
│       │   └── policy/               # velocity、recovery、mimic、climb
│       ├── main.cpp、include/、src/  # G1 控制器及策略状态
│       ├── tools/                    # 可选离线参数生成和训练侧对照
│       └── tests/                    # 配置、推理和时序回归
└── mujoco/
    ├── simulate/                     # 定制模拟器、SDK2 桥接、深度发布
    └── scenes/g1/                    # 平地、箱体、相机和共享 STL
```

[配置目录](deploy/robots/g1/config/) 管理可选方案。[场景说明](mujoco/README.md) 给出 XML 对应关系和修改箱体的方法。`deploy/robots/g1/config/scenes` 只保留兼容链接。修改深度头文件请到 `mujoco/simulate/src/`，测试也直接编译这一份。其他机型的原有目录已保留，缺少完整策略资产，本入口只覆盖 G1 29DoF。

## 加入一个新策略

以接口与 v2 兼容的新深度策略为例。

1. 在 `deploy/robots/g1/config/policy/climb/` 下新建版本目录，例如 `depth_ppo_40000/`。将本次导出的 `actor.onnx`、`0-depth.onnx`、`policy_normalizer.npz` 放入 `exported/`，将配套的 `deploy.yaml`、`env.yaml` 和 `agent.yaml` 放入 `params/`。模型有外部权重时一并保留。不要复制旧的 `source_manifest.json`。
2. 新建 `deploy/robots/g1/config/config_climb_depth_ppo_40000.yaml`。沿用现有相机、站姿与场景时只需写入以下差异。

```yaml
extends: config_climb.yaml
simulation:
  depth_delay_ms: 20
FSM:
  Climb:
    policy_dir: config/policy/climb/depth_ppo_40000
```

3. 用 `./g1 check -c config_climb_depth_ppo_40000.yaml` 检查资源和场景，`./g1 -c config_climb_depth_ppo_40000.yaml --dry-run` 查看即将执行的两条指令。去掉 `--dry-run` 后启动。新导出仍需单独核对观测、动作和训练时的相机参数。

`extends` 相对当前 YAML 解析。映射递归合并，列表和标量整体替换。父配置的状态顺序保留，新增状态追加到末尾。要删掉父配置的状态或切换边，请独立写完整配置。仓库配置将 Passive 放在第一位。`policy_dir` 和 `motion_file` 从 `deploy/robots/g1/` 解析，`simulation.scene` 从 `mujoco/scenes/g1/` 解析。策略路径要写到实际含 `exported/` 和 `params/` 的版本目录，避免自动选择版本。

同样可以继承 `config.yaml`，只覆盖 `FSM.Velocity.policy_dir` 或某个 Mimic 的 `policy_dir` 和 `motion_file`。普通策略使用 `exported/policy.onnx`。所有启用的状态都会在启动时创建，所需模型和动作必须齐全。新的观测或动作接口需要相应 C++ 适配。

## 离线验证与排错

```bash
./g1 check -c config_climb_depth_ppo_30000.yaml
./g1 -c config_climb_depth_ppo_30000.yaml --dry-run
./g1 test
./deploy/robots/g1/build/g1_ctrl --dump-config -c config_climb_depth_ppo_30000.yaml
```

- `list` 在编译前列出文件名，编译后同时显示场景和版本。配置按 `config/` 下的 YAML 自动发现。
- `check` 检查生效配置、依赖文件、已有的 SHA-256 清单，并用 MuJoCo 加载 XML 和采样首帧。指定单份配置时显示详细输出。该命令不启动 GUI、DDS 或 UDP。
- `test` 编译并运行预检、配置测试、已登记的 ONNX 和控制时序回归，使用内存机器人消息及临时本机 UDP 端口。新模型加入回归集的方法见 Climb 说明。
- `--dump-config` 输出控制器解析继承后的完整 YAML，并在 DDS 初始化前退出。

| 现象 | 检查方法 |
| --- | --- |
| 找不到 `unitree_sdk2Config.cmake` 或 `dds_wrapper` | 确认 SDK2 版本和安装目录。自定义安装可设置 `CMAKE_PREFIX_PATH`，检查两个构建目录的 `CMakeCache.txt` 中 `unitree_sdk2_DIR` 是否一致。 |
| 找不到 `simulate.cc` 或 `libmujoco.so` | 核对 `MUJOCO_DIR` 和完整发布包，确认符号链接存在，再执行 `./g1 build`。 |
| 控制器一直等待连接 | 确认仿真端已加载 XML、两端均使用 `lo` 和 domain 0，且没有第二个控制器。 |
| 无法进入 Climb | 先运行单配置预检，检查深度预览、两端的配置名及本机 UDP 端口 15151。 |

## Git 管理

将本目录作为独立仓库根目录。保留相对符号链接、模型、归一化参数、动作 CSV/NPZ、网格、第三方库及各自的许可证。`.gitignore` 已排除构建、运行日志、压缩包、缓存和本机环境文件。`.gitattributes` 保留二进制资产及训练快照的原始字节。

部分训练快照及 ONNX 元数据保留导出时的训练机路径。运行时使用仓库内的资产，无需创建这些目录。更换模型后，请同时更新对应版本的部署参数、来源清单及配置，并运行预检和回归测试。
