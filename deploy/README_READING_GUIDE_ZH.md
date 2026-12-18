# Deploy 代码阅读路线

这份文档用于指导阅读本仓库的 `deploy` 目录。

启动、切换策略和新增配置请查阅 [根目录说明](../README.md)。下面按平地配置梳理控制器调用链。
深度策略另见 [Climb 说明](robots/g1/README_CLIMB_SIM2SIM_ZH.md) 和 [MuJoCo 说明](../mujoco/README.md)。

## 阅读主线

优先阅读 G1 29DoF 速度策略，不要一开始阅读 `thirdparty`、DDS 底层或 ONNX Runtime 头文件。

```text
g1/main.cpp
    |
    v
param::helper() 读取 -c 配置并解析 extends
    |
    v
Unitree DDS 初始化，创建 lowcmd / lowstate
    |
    v
CtrlFSM 根据 YAML 创建状态机
    |
    v
Passive -> FixStand -> Velocity
                    |
                    v
              State_RLBase
                    |
                    v
       ManagerBasedRLEnv::step()
                    |
        +-----------+-----------+
        |                       |
        v                       v
  读取机器人状态             组织观测
        |                       |
        +-----------+-----------+
                    v
              OrtRunner
                    |
                    v
             ONNX 策略推理
                    |
                    v
              ActionManager
                    |
                    v
             缩放和偏置动作
                    |
                    v
             写入 lowcmd.q()
                    |
                    v
              DDS 发布电机命令
```

## 推荐阅读顺序

### 1. 启动入口

- [联合启动脚本](../g1) 和 [仓库 README](../README.md)
- `deploy/robots/g1/main.cpp`
- `deploy/include/param.h`
- `deploy/robots/g1/CMakeLists.txt`

需要回答的问题：

- 程序从哪里开始？
- `config.yaml` 从哪里加载？
- `--network=lo` 或实际网卡参数在哪里使用？
- CMake 编译了哪些 `.cpp` 文件？

### 2. FSM 状态机

- `deploy/robots/g1/config/config.yaml`
- `deploy/include/FSM/BaseState.h`
- `deploy/include/FSM/CtrlFSM.h`
- `deploy/include/FSM/FSMState.h`
- `deploy/include/FSM/State_Passive.h`
- `deploy/include/FSM/State_FixStand.h`
- `deploy/include/FSM/State_RLBase.h`

重点理解：

- `Passive`、`FixStand`、`Velocity` 的职责。
- `pre_run()`、`run()`、`post_run()` 的调用顺序。
- FSM 线程周期为 1 ms。
- 手柄条件如何从 YAML 字符串变成状态切换函数。
- `REGISTER_FSM(...)` 宏如何完成状态注册。

### 3. 策略配置

- `deploy/robots/g1/config/policy/velocity/v0/params/deploy.yaml`
- `deploy/include/isaaclab/envs/manager_based_rl_env.h`
- `deploy/include/isaaclab/manager/observation_manager.h`
- `deploy/include/isaaclab/manager/action_manager.h`
- `deploy/include/isaaclab/manager/manager_term_cfg.h`

重点理解：

- YAML 如何决定关节数量、默认姿态、PD 参数和策略周期。
- YAML 中的 observation 顺序就是输入向量的拼接顺序。
- YAML 中的 action scale/offset 如何把网络输出转换成关节角度。
- `step_dt=0.02` 表示策略线程约 20 ms 更新一次。

### 4. 机器人状态和观测

- `deploy/include/isaaclab/assets/articulation/articulation.h`
- `deploy/include/unitree_articulation.h`
- `deploy/include/isaaclab/envs/mdp/observations/observations.h`
- `deploy/robots/g1/src/State_RLBase.cpp`

重点理解：

- SDK 的 `lowstate` 如何转换成 `ArticulationData`。
- `joint_pos_rel` 为什么是当前关节角减去默认关节角。
- `projected_gravity` 如何由 IMU 四元数得到。
- `velocity_commands` 如何从手柄摇杆得到。
- `gait_phase` 为什么使用正弦和余弦两个数。

### 5. ONNX 推理和动作输出

- `deploy/include/isaaclab/algorithms/algorithms.h`
- `deploy/include/isaaclab/envs/mdp/actions/joint_actions.h`
- `deploy/robots/g1/src/State_RLBase.cpp`

重点理解：

- ONNX 输入名称如何和 observation group 对应。
- 输入张量的 shape 和观测维度如何匹配。
- 输出动作如何经过 scale 和 offset。
- `joint_ids_map` 如何完成策略关节顺序到 SDK 电机顺序的映射。

### 6. Mimic 策略

在速度策略读懂之后再阅读：

- `deploy/robots/g1/include/State_Mimic.h`
- `deploy/robots/g1/src/State_Mimic.cpp`
- `deploy/robots/g1/config/policy/mimic/dance1_subject2/params/deploy.yaml`
- `deploy/thirdparty/cnpy/cnpy.h`

重点理解：

- NPZ 动作文件如何加载。
- 参考动作如何形成观测。
- `motion_anchor_ori_b` 如何计算。
- Mimic 策略为什么比速度策略多一个动作更新流程。

## G1 速度策略的维度核对

当前配置下，G1 29DoF 速度策略的观测为：

```text
base_ang_vel       3
projected_gravity  3
velocity_commands  3
gait_phase         2
joint_pos_rel     29
joint_vel_rel     29
last_action       29
总计              98
```

策略输出为 29 维动作。

任何增加、删除或重新排序 observation 的修改，都可能破坏 ONNX 输入契约。任何修改 `joint_ids_map`、动作 scale/offset 或关节顺序的操作，都必须先在仿真中验证。

## 需要掌握的 C++ 语法

只需先掌握这些内容即可阅读大部分 deploy 代码：

- `class Child : public Parent`：继承。
- `virtual`：允许子类重写函数。
- `std::unique_ptr`：单一所有者的智能指针。
- `std::shared_ptr`：共享所有权的智能指针。
- `auto`：自动推断类型。
- `&`：引用，通常表示不复制对象。
- `std::move`：移动对象资源或所有权。
- `.`、`->`、`::`：对象成员、指针成员、命名空间或类成员访问。
- `YAML::Node` 和 `.as<T>()`：读取 YAML 配置。
- Lambda：`[this] { ... }`、`[&] { ... }`。
- 模板：`BaseArticulation<LowState_t::SharedPtr>`。
- 线程：`std::thread`、`join()`、`std::mutex`。
- 宏注册：`REGISTER_FSM`、`REGISTER_OBSERVATION`、`REGISTER_ACTION`。

## 推荐的小修改练习

按风险从低到高：

1. 修改 `config.yaml` 中的手柄切换条件。
2. 修改 `deploy.yaml` 中的速度范围。
3. 在 C++ 中打印观测向量和动作向量的维度。
4. 修改 `gait_phase` 的周期。
5. 在仿真中调整动作 `scale` 或 `offset`。
6. 阅读并修改 `State_Mimic` 的动作时间范围。

暂时不要直接修改：

- `joint_ids_map`
- DDS 通信代码
- ONNX 输入维度
- 电机 `kp` / `kd`
- 策略线程和 FSM 线程的同步逻辑

## 每次讲解一个模块时的固定方法

对指定模块按以下顺序分析：

1. 它被谁调用。
2. 它依赖哪些数据。
3. 它修改了哪些数据。
4. 它运行在哪个线程、什么周期。
5. 关键 C++ 语法逐行翻译成 C/Python 能理解的形式。
6. 给出一个低风险修改练习。
7. 说明修改后如何在仿真中验证。
