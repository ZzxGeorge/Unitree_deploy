# MuJoCo 场景与桥接

这里集中维护 G1 仿真所需的 C++ 桥接、深度发布器、XML 和网格。模拟器源自本机定制的 `unitree_mujoco`，上游基线为 `ae6a8403e272733e9996ef59990880330496177f`，包含本地修改。上游许可见 [LICENSE](LICENSE)，joystick 和 lodepng 的许可保存在各自源码目录。

## 场景对应关系

以下路径都从 [scenes/g1/](scenes/g1/) 开始。场景文件定义环境、箱体和物理选项，机器人文件定义关节、执行器、传感器和相机。三个模型共用 `meshes/` 下的 Rev 1.0 网格。

| 场景 | include 的模型 | 物理步长 | 用途 |
| --- | --- | --- | --- |
| [scene_29dof.xml](scenes/g1/scene_29dof.xml) | `g1_29dof.xml` | 2 ms | 平地，保留原弹力带选项 |
| [climb/scene_climb.xml](scenes/g1/climb/scene_climb.xml) | `climb/g1_29dof_depth.xml` | 2 ms | v0、v1 直接投影 |
| [climb/scene_climb_v2.xml](scenes/g1/climb/scene_climb_v2.xml) | `climb/g1_29dof_depth_v2.xml` | 5 ms | v2、PPO 单帧本体，训练代理重采样 |

`climb/scene_climb_legacy_metadata.yaml` 只记录旧版 25 Hz 场景。单帧策略的 `depth_camera`、相机时序、关节映射及限位从所选策略的 `params/deploy.yaml` 读取。`simulate/config.yaml` 负责全局手柄、弹力带和独立启动默认值。根目录启动器会显式传入所选场景和本机网络参数。

## 修改箱体或新增场景

1. 在 `scenes/g1/climb/` 下复制 `scene_climb_v2.xml`，例如命名为 `scene_climb_low.xml`。保留同目录的 `include`，无需复制模型和 STL。
2. 修改 `worldbody` 中 `name="climb_box"` 的 `geom`。`pos` 是中心坐标，`size` 为三个方向的半尺寸，单位均为米。保持竖直时箱顶高度为 `pos.z + size.z`。保留 `group="2"` 让深度射线能看见它。
3. 在 `deploy/robots/g1/config/` 新建一份继承配置，示例如下。

```yaml
extends: config_climb_depth_ppo_30000.yaml
simulation:
  scene: climb/scene_climb_low.xml
```

4. 在仓库根目录执行 `./g1 check -c 新配置文件名.yaml`，确认相机、物理步长、关节和 IMU 预检通过。以 `./g1 -c 新配置文件名.yaml` 运行。比较场景时请保持相同策略及延迟。

## 单独调试

从仓库根目录执行。`--check` 使用真正的 MuJoCo 加载器和射线采样，不打开窗口或网络。

```bash
./mujoco/simulate/build/unitree_mujoco --check -r g1 -s scene_29dof.xml
./mujoco/simulate/build/unitree_mujoco --check -r g1 -s climb/scene_climb_v2.xml \
  --require-depth --depth-delay-ms 20 \
  --depth-config deploy/robots/g1/config/policy/climb/depth_ppo_30000/params/deploy.yaml
```

`-s` 接受相对于 `mujoco/scenes/<robot>/` 的场景名或绝对路径。`--depth-config` 由启动器按当前 Climb 策略自动提供，Hist5 沿用旧投影，省略该选项。新建深度场景时使用 `--require-depth` 防止遗漏 `climb_depth` 相机。

如需检查 PPO 30000 的随机化，把上例的 `--depth-delay-ms 20` 换成 `--depth-mode train --depth-seed 42`。也可以直接运行 `./g1 sim -c config_climb_depth_ppo_30000.yaml --depth-mode train` 启动带随机化的模拟器。详见 [深度相机模式](../deploy/robots/g1/README_CLIMB_SIM2SIM_ZH.md#深度相机模式)。

MuJoCo 窗口中按 `R` 重置仿真，按空格暂停或继续。平地场景中 `9` 开关弹力带，`7` 和 `8` 调整长度。深度场景跳过弹力带。控制器状态切换按键由运行控制器的终端接收。
