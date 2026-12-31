# Stage 4B.1 · G1 Stage 4A 深度策略连续翻越

在 Linux 图形桌面中从部署仓库根目录运行。用 `-c` 选择 [Stage 4A 第 7000 轮](config/config_climb_stage4a_7000.yaml) 或 [Stage 4A.1 第 9000 轮](config/config_climb_stage4a1_9000.yaml)。每次由一个 ONNX 策略连续控制平地行走、上台、台上运动和下台。没有自动对准、按距离切换技能、参考动作接管或跨箱复位。仅用于本机 Sim2Sim。

## 准备 Linux 环境

已有独立克隆时在该目录执行以下命令。

```bash
cd /root/gpufree-data/climb/Unitree_deploy
git switch main
git pull --ff-only origin main
```

首次安装时用下列命令代替上面的拉取步骤。以 Ubuntu 24.04 x86_64 为例。在系统终端操作，若 Conda 改写了库搜索路径，先退出 Conda。已有 SDK2、MuJoCo 3.11.0 完整包时可以跳过对应安装。

```bash
sudo apt update
sudo apt install -y git curl ca-certificates build-essential cmake pkg-config \
  libboost-program-options-dev libyaml-cpp-dev libeigen3-dev libfmt-dev \
  libspdlog-dev zlib1g-dev libglfw3-dev python3 python3-yaml python3-venv

cd /root/gpufree-data/climb
git clone -b main https://github.com/ZzxGeorge/Unitree_deploy.git Unitree_deploy
cd Unitree_deploy

git clone https://github.com/unitreerobotics/unitree_sdk2.git ../unitree_sdk2
git -C ../unitree_sdk2 checkout --detach 21d0a3b2c46ee48c8fdf2783becb6be3beb0a59b
cmake -S ../unitree_sdk2 -B ../unitree_sdk2/build \
  -DBUILD_EXAMPLES=OFF -DCMAKE_INSTALL_PREFIX=/opt/unitree_robotics
cmake --build ../unitree_sdk2/build -j 4
sudo cmake --install ../unitree_sdk2/build

mkdir -p "$HOME/.mujoco"
curl -fL https://github.com/google-deepmind/mujoco/releases/download/3.11.0/mujoco-3.11.0-linux-x86_64.tar.gz \
  -o "$HOME/.mujoco/mujoco-3.11.0-linux-x86_64.tar.gz"
tar -xzf "$HOME/.mujoco/mujoco-3.11.0-linux-x86_64.tar.gz" -C "$HOME/.mujoco"
```

### 编译、检查和启动

```bash
export MUJOCO_DIR="$HOME/.mujoco/mujoco-3.11.0"
./g1 build -j 4
./g1 list
./g1 check -c config_climb_stage4a_7000.yaml --course-seed 42
./g1 -c config_climb_stage4a_7000.yaml --course-seed 42 --dry-run
./g1 -c config_climb_stage4a_7000.yaml --course-seed 42 --box-count 10
```

`check` 校验资产摘要，加载模型、场景和相机配置并采样深度。单图的动作数值对齐由下方的离线回归测试验证。`--dry-run` 将种子和布局路径发往 stderr，stdout 仅含可执行命令。`run` 的预检和正式进程共用一次生成的 XML 与同一个深度种子。一次运行一组进程。

## 操控

1. 控制器终端初始为 Passive。按 **2** 进入 FixStand，约两秒后确认站稳且窗口已有深度图，按 **3** 切到 Climb。
2. 聚焦 **MuJoCo 主窗口**，按住 W 前进。按 E 同时右转，松 E 保持直行，单松 W 则保留转向。W+A+Q 同时前进、左移和左转。各轴反向对按抵消。全部松开后回到终端单键或手柄输入，手柄居中时目标为零。
3. 上台、转向或下台中均可实时改令。**空格**暂停或继续仿真，**R** 在同一条路线复位，复位后需重新按键。默认观察视角跟随骨盆，启动加 `--free-camera` 可改为自由视角。
4. 切回控制器终端，**1** 进入 Passive，**4** 进入 Velocity，**7** 进入 Recovery，Ctrl+C 结束联合进程。数字键对应 Climb 配置，平地配置仍按它自己的映射。

| 轴 | 窗口按键与默认速度 | Stage 4A 范围 |
| --- | --- | --- |
| 前后 | W / S，+1.1 / −0.7 m/s | −0.7 至 1.1 m/s |
| 左右 | A / D，±0.7 m/s | −0.7 至 0.7 m/s |
| 偏航 | Q / E，±1.2 rad/s | −1.2 至 1.2 rad/s |

按键默认取各方向部署限幅。编辑 [子配置](config/config_climb_stage4a_7000.yaml) 的 `FSM.Climb.keyboard` 可逐键调低速度，无需修改带摘要的策略文件。控制器在指令变化时每秒最多打印一次实际三轴输入。窗口事件通过 127.0.0.1:15152 即时发送，50 Hz 心跳补发完整状态。失焦、关窗或按 R 复位时清空按键，断流 150 ms 释放。旧 Climb、Velocity、Recovery 使用相同输入层，沿用各自限幅和加速度设置。深度数据独立走 127.0.0.1:15151。

## 通用观测噪声与配对对照

适用于相同的 6612 维视觉接口。模拟器和控制器共同读取 [observation_noise.yaml](../../../mujoco/simulate/observation_noise.yaml)。四种模式共用已有的策略、动作、PD、摩擦和路线生成器。切换时只需重新启动，无需重新导出。更新代码后先重新编译两个进程。

```bash
cd /root/gpufree-data/climb/Unitree_deploy
git pull --ff-only origin main
export MUJOCO_DIR="$HOME/.mujoco/mujoco-3.11.0"
./g1 build -j 4
./g1 check -c config_climb_stage4a_7000.yaml --course-seed 42 --obs-noise full --noise-seed 7
```

在同一目录逐条运行，结束当前进程后再启动下一项。

```bash
# 无额外噪声，标称相机，固定 20 ms 交付延迟
./g1 -c config_climb_stage4a_7000.yaml --course-seed 42 --obs-noise off --noise-seed 7

# 仅深度图、安装外参和交付时序随机化
./g1 -c config_climb_stage4a_7000.yaml --course-seed 42 --obs-noise depth --noise-seed 7

# 仅本体观测噪声，相机与 off 相同
./g1 -c config_climb_stage4a_7000.yaml --course-seed 42 --obs-noise proprio --noise-seed 7

# 以上两类噪声同时生效
./g1 -c config_climb_stage4a_7000.yaml --course-seed 42 --obs-noise full --noise-seed 7
```

分开启动时，两个终端均进入部署仓库根目录，使用同一份策略配置、模式和噪声种子。仅模拟器接收地形参数。

```bash
# 终端一
./g1 sim -c config_climb_stage4a_7000.yaml --course-seed 42 --obs-noise full --noise-seed 7
# 终端二
./g1 ctrl -c config_climb_stage4a_7000.yaml --obs-noise full --noise-seed 7
```

**观测生成**

- 深度图在 30 Hz 采集时按训练投影重映射，按 0.3–3.0 m 的光轴深度计算 1–3 cm 线性变化的噪声标准差。每次只加噪一次。1% 像素缺失，水平 5 像素邻域中比最近点远 0.25 m 以上的像素按 30% 缺失，同列每三行共享随机判定。2×3 块缺失率 0.5%。50% 概率执行 3×3 有效像素归一化高斯模糊，σ 为 1 像素。无效点归一化为 1。每次采集有 0.2% 概率用截断至 [0,1] 的 0.5 + 0.25 × 标准正态噪声替换整帧。
- 位置误差按躯干轴独立采样 ±2 mm，安装角按相机支架局部 roll/pitch/yaw 采样 ±0.3°、±0.5°、±0.3°。启动时应用到实际相机，内参固定。初始采集相位随机，每回合基础延迟 0–40 ms，每帧抖动 ±5 ms，1% 整帧丢失。R 复位保留安装误差和采集相位，重新抽取基础延迟并立即交付新首帧。策略按 50 Hz 取 [12, 6, 2, 0] 槽，未到达新图时沿用上一帧。
- 本体在当前测量入历史之前加入独立均匀噪声。重力投影、角速度、相对关节角、关节速度的半宽为 0.05、0.20 rad/s、0.01 rad、1.5 rad/s。复位时同一带噪首帧填满五个槽，旧值和漏步保持值不重新采样。实发上一动作、实时速度指令、原始 LowState 与 PD 反馈不加噪。仅本机 Climb 实例启用。
- 启动日志给出模式、种子、安装位置与四元数、扰动量及启用的噪声参数。新模式用本机 G1D2 消息分别传输采集和交付时刻。窗口的 `ONNX` 表示控制器已回传实际推理所用的帧号。尚未进入 Climb 或超过 0.2 仿真秒无确认时显示 `delivered`，预览最近已交付的图像。确认采用非阻塞 UDP，预览状态不参与控制。

**比较策略**

仓库已包含 [Stage 4A.1 策略包](config/policy/climb/stage4a1_9000/)，无需再次导入。其配置继承 Stage 4A，仅覆盖 `FSM.Climb.policy_dir`。两个模型都在图内执行 RMS 归一化，训练快照中的域随机化参数不会自动启用仿真噪声。以下两条命令使用相同的 10 箱路线和完整噪声，也可将两条命令的 `full` 同时换成 `off`、`depth` 或 `proprio`。

```bash
./g1 -c config_climb_stage4a_7000.yaml --course-seed 42 --box-count 10 --obs-noise full --noise-seed 7
# 在控制器终端按 Ctrl+C 退出后，再启动第二个策略
./g1 -c config_climb_stage4a1_9000.yaml --course-seed 42 --box-count 10 --obs-noise full --noise-seed 7
```

每次退出并重启两个进程，仅替换 `-c`，固定模式、箱数、路线参数、`--course-seed 42` 和 `--noise-seed 7`。地形、像素、时序、外参和本体各有独立随机数流。相同构建和种子下，按采集序号与推理步序号复用随机样本。尽量保持相同的进入 Climb 时间、操控序列和复位时机。按 R 会继续使用当前随机数流，完整重启才能从头复现。不同动作会产生不同视野和运动状态，手动操作与两进程调度也会影响结果。

### 旧深度噪声选项

省略新参数时保留原行为和 G1DP 消息。显式使用 `--obs-noise` 时噪声种子默认 7，允许 0–4294967295。请勿与旧 `--depth-*` 参数混用。

每次选一条命令，退出后再运行下一条。

```bash
# 基线，20 ms 延迟
./g1 -c config_climb_stage4a_7000.yaml --course-seed 42 --depth-mode play --depth-noise off

# 同一路线、固定延迟，只改变像素
./g1 -c config_climb_stage4a_7000.yaml --course-seed 42 --depth-mode play --depth-noise on --depth-seed 7

# 同一路线，训练相机随机化
./g1 -c config_climb_stage4a_7000.yaml --course-seed 42 --depth-mode train --depth-seed 7

# 换随机路线，默认 play
./g1 -c config_climb_stage4a_7000.yaml

# 新随机路线，零附加延迟
./g1 -c config_climb_stage4a_7000.yaml --depth-mode clean --box-count 6
```

- 主窗口显示已交付的最新 48×32 帧，放大至 288×192，近白远黑。图像、UDP 发送和历史读取共享同一次采集结果。复位首帧立即交付。
- `play` 默认关闭噪声，`--depth-noise on` 每次采集加 0.01 m 高斯噪声和 1% 像素缺失，仍为 20 ms 延迟。`train` 同时启用随机采集相位、0–40 ms 基础延迟、±5 ms 抖动、1% 整帧丢失。无旧 PPO 额外模糊和异常帧。`clean` 关闭附加延迟和噪声。
- `--depth-seed` 仅用于带噪 play 或 train。图像和时序使用不同随机数流，均独立于场景。`train` 仅切换仿真相机，未启动训练。

### 路线

参数位于子配置的 `simulation.course`。首箱投影近端距起点 2.5 m，相邻箱体旋转后的 X 投影净距为 2.5–3.5 m。每箱只绕世界 Z 轴转 ±10°，中心 y=0，顶面水平。默认 10 箱，`--box-count` 可覆盖。

- 长度节点为 3、1.5、1、0.7128330469 m，宽度节点为 3、1.5、1.2、1.0438431501 m。标准、只变长、只变宽、同时变化的概率为 10%、15%、15%、60%。`size_mode: uniform` 让变化轴在最小值与 3 m 间连续采样。
- 高度取最终 UP、DOWN 范围的交集 0.47–0.66 m。30% 为 0.5858430266 m，50% 在整个范围均匀采样，低端和高端各 10% 在最外侧 20% 范围抽样。
- 训练快照的箱体摩擦为 0.5，随机化材质事件作用于机器人。手测按方案独立采样每箱 μ∈[0.5,1.0]。按 [MuJoCo 接触参数规则](https://mujoco.readthedocs.io/en/stable/modeling.html#contact-parameters) 使用高优先级箱体和 condim=3。查看每箱与不同部位首次接触的 `Course contact` 日志，对照 `configured_mu` 和实际 `friction[0]`。地面未变。
- 每次启动在 `mujoco/scenes/g1/climb/` 生成 `scene_climb_stage4a_course.xml` 与同名 JSON，记录 seed、各箱中心、尺寸、偏航、摩擦和间距。文件不入库。复现时传回种子并保持相同箱数及配置，换路线请退出后重启。

## 策略与对齐

[策略目录](config/policy/climb/stage4a_7000/) 内 `exported/model_7000.onnx` 与 JSON 来自同一导出，`params/` 保留去除本机路径的训练快照和生成的部署参数。运行时无需训练仓库或教师。模型为 opset 17，动态 batch 在控制器绑定为 1，输入 `obs`，输出 `actions`。图内已有前 468 维 RMS、CNN 和 Actor。

| 半开区间 | 内容 |
| --- | --- |
| 0–3 | 当前三轴指令 |
| 3–18、18–33 | 骨盆重力投影、角速度，各五帧 |
| 33–178、178–323、323–468 | 相对关节角、关节速度、上一原始动作，各五帧 |
| 468–6612 | 四帧 32×48 光轴深度，距当前 240、120、40、0 ms |

物理步长 5 ms，按 LowState.tick 每 20 ms 推理一次。本体按项从旧到新展开，D435i 以 30 Hz 采集，按 50 Hz 维护 13 个控制槽。无新图时保持，漏步补槽且不追跑推理。进入 Climb、仿真重置和相机会话改变时清空旧历史并预填首样本，上一动作归零。深度范围 0.3–3.0 m，无效点映射为 1。位姿、限幅和增益已与共用 v2 模型核对。目标角为默认角加原始动作，按策略序到 SDK 序映射一次，桥接端执行显式 PD。

### 导入其他轮次或 Stage 4A.1

将训练目录中的 `exported/model_N.onnx`、同名 JSON 和 `params/{agent,env}.yaml` 一起导入。下面以已导出第 2000 轮为例，输入实际训练目录。使用独立输出目录，已有包内容不同时脚本拒绝覆盖。省略新增参数仍使用原来的 `model_7000.onnx` 和 `stage4a_7000`。

```bash
cd /root/gpufree-data/climb/Unitree_deploy
python3 -m venv .venv
.venv/bin/python -m pip install numpy PyYAML onnx
read -r -p '输入包含 exported 和 params 的训练目录 > ' RUN
.venv/bin/python deploy/robots/g1/tools/prepare_stage4a.py "$RUN" \
  --model model_2000.onnx --output-dir deploy/robots/g1/config/policy/climb/stage4a1_2000

PROFILE=deploy/robots/g1/config/config_climb_stage4a1_2000.yaml
if [ ! -e "$PROFILE" ]; then
  cat > "$PROFILE" <<'YAML'
extends: config_climb_stage4a_7000.yaml
FSM:
  Climb:
    policy_dir: config/policy/climb/stage4a1_2000
YAML
fi
./g1 check -c "$PROFILE" --course-seed 42 --obs-noise full --noise-seed 7
./g1 -c "$PROFILE" --course-seed 42 --obs-noise full --noise-seed 7
```

子配置继承相同的场景和键盘范围，只切换策略目录。传感器参数全部在仿真侧维护，原 ONNX、训练快照和部署文件无需编辑。

## 云端离线回归

在 Linux 上执行。常规启动无需 Python ONNX Runtime。完整测试用 PATH 中的 python3 对齐 C++ 输出，建议用独立环境。

```bash
python3 -m venv .venv
.venv/bin/python -m pip install numpy PyYAML onnxruntime==1.22.0
export MUJOCO_DIR="$HOME/.mujoco/mujoco-3.11.0"
PATH="$PWD/.venv/bin:$PATH" ./g1 test -j 4
```

包含旧配置回归、四种模式联合与分开启动、组合键与断流、旋转净距和复现、实际相机外参及复位、交付时间与预览确认测试。`stage4a_policy` 使用 21 步输入，覆盖重复帧、漏拍、复位、本体噪声边界、历史及种子复现，比较 6612 维观测、同输入 29 维动作及 SDK 关节目标。测试使用内存消息，不连接机器人。

Windows 开发端已用实际的 `model_9000.onnx` 完成导入和静态接口检查。两版 `deploy.yaml` 仅模型文件名不同。未在本地编译或运行 MuJoCo。C++ 数值一致性、图形窗口、SDK2 及连续翻越表现留待 Linux 验证。
