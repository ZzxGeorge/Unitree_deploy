"""Kongfan-Xu extreme task.

This task intentionally inherits the original Dance-style Kongfan-Xu setup:
default-offset actions, observation corruption, physics/material/COM/push
randomization, and 50 Hz control.  The task uses a velocity-policy default-pose
backflip reference with a 1.0 s initial hold, a 0.5 s transition into the
motion, and a 1.5 s final hold, plus standing-phase stability rewards.
"""

from __future__ import annotations

from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

import unitree_rl_lab.tasks.mimic.mdp as mdp
from unitree_rl_lab.tasks.mimic.agents.rsl_rl_ppo_cfg import BasePPORunnerCfg
from unitree_rl_lab.tasks.mimic.robots.g1_29dof.kongfan_xu.tracking_env_cfg import (
    CommandsCfg as BaseCommandsCfg,
    EventCfg as BaseEventCfg,
    RewardsCfg as BaseRewardsCfg,
    RobotEnvCfg as BaseRobotEnvCfg,
    TerminationsCfg as BaseTerminationsCfg,
)


VELOCITY_DEFAULT_MOTION_FILE = (
    "/home/xu/work_isaaclab/unitree_rl_lab/"
    "source/unitree_rl_lab/unitree_rl_lab/tasks/mimic/robots/g1_29dof/"
    "backflip_flat/"
    "G1_Backflip_50hz_velocity_default_hold1s_trans0p5s_end1p5s.npz"
)


@configclass
class CommandsCfg(BaseCommandsCfg):
    """Original Dance command setup, using the velocity-default reference."""


@configclass
class EventCfg(BaseEventCfg):
    """Deployment-oriented DR with static-phase robustness pushes."""

    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (0.25, 1.8),
            "dynamic_friction_range": (0.2, 1.5),
            # The base task's 0.5 restitution is too bouncy for real floors.
            "restitution_range": (0.0, 0.15),
            "num_buckets": 64,
        },
    )
    add_joint_default_pos = EventTerm(
        func=mdp.randomize_joint_default_pos,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*"]),
            "pos_distribution_params": (-0.02, 0.02),
            "operation": "add",
        },
    )
    base_com = EventTerm(
        func=mdp.randomize_rigid_body_com,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
            "com_range": {"x": (-0.04, 0.04), "y": (-0.06, 0.06), "z": (-0.05, 0.05)},
        },
    )
    add_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names="torso_link"),
            "mass_distribution_params": (0.85, 1.15),
            "operation": "scale",
        },
    )
    actuator_gains = EventTerm(
        func=mdp.randomize_actuator_gains,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", joint_names=[".*"]),
            "stiffness_distribution_params": (0.85, 1.15),
            "damping_distribution_params": (0.8, 1.2),
            "operation": "scale",
        },
    )
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity_static,
        mode="interval",
        interval_range_s=(0.8, 1.5),
        params={
            "command_name": "motion",
            "velocity_threshold": 0.15,
            "velocity_range": {
                "x": (-0.7, 0.7),
                "y": (-0.6, 0.6),
                "z": (-0.15, 0.15),
                "roll": (-0.45, 0.45),
                "pitch": (-0.45, 0.45),
                "yaw": (-0.6, 0.6),
            },
        },
    )


@configclass
class RewardsCfg(BaseRewardsCfg):
    """Original Dance rewards plus gated front/back standing stability terms."""

    # Keep the dynamic backflip free to change actions quickly. During static
    # reference frames the extra -0.20 makes the total action-rate weight
    # -0.22, eleven times the dynamic-only -0.02 without overwhelming the
    # positive standing rewards as the previous -1.10 total did.
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.02)
    static_action_rate = RewTerm(
        func=mdp.action_rate_l2_static,
        weight=0.2,
        params={"command_name": "motion", "velocity_threshold": 0.15},
    )

    # These terms are gated by reference joint velocity, so they do not fight
    # the dynamic takeoff/flip/landing part of the sequence.
    motion_static_joint_pos = RewTerm(
        func=mdp.motion_static_joint_position_error_exp,
        weight=2.0,
        params={"command_name": "motion", "std": 0.12, "velocity_threshold": 0.15},
    )
    motion_static_joint_vel = RewTerm(
        func=mdp.motion_static_joint_velocity_error_exp,
        weight=1.0,
        params={"command_name": "motion", "std": 1.0, "velocity_threshold": 0.15},
    )
    motion_static_base_vel = RewTerm(
        func=mdp.motion_static_base_velocity_error_exp,
        weight=1.5,
        params={
            "command_name": "motion",
            "lin_std": 0.5,
            "ang_std": 1.0,
            "velocity_threshold": 0.15,
        },
    )
    motion_static_anchor_ori = RewTerm(
        func=mdp.motion_static_anchor_orientation_error_exp,
        weight=1.0,
        params={"command_name": "motion", "std": 0.25, "velocity_threshold": 0.15},
    )
    motion_static_feet_contact = RewTerm(
        func=mdp.motion_static_feet_contact,
        weight=0.5,
        params={
            "command_name": "motion",
            "sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names=["left_ankle_roll_link", "right_ankle_roll_link"]
            ),
            "force_threshold": 10.0,
            "velocity_threshold": 0.15,
        },
    )


def _landing_termination_params() -> dict:
    return {
        "command_name": "motion",
        "sensor_cfg": SceneEntityCfg(
            "contact_forces", body_names=["left_ankle_roll_link", "right_ankle_roll_link"]
        ),
        "joint_pos_rmse_threshold": 0.10,
        "joint_vel_rmse_threshold": 0.50,
        "base_lin_vel_threshold": 0.20,
        "base_ang_vel_threshold": 0.35,
        "anchor_ori_threshold": 0.20,
        "foot_force_threshold": 10.0,
    }


@configclass
class TerminationsCfg(BaseTerminationsCfg):
    """A completion is successful only after a settled two-foot landing."""

    motion_end = DoneTerm(func=mdp.motion_end_stable, params=_landing_termination_params())
    motion_end_unstable = DoneTerm(func=mdp.motion_end_unstable, params=_landing_termination_params())


@configclass
class ExtremePPORunnerCfg(BasePPORunnerCfg):
    """Save fine-tuning checkpoints every 100 learning iterations."""

    save_interval = 100


@configclass
class RobotEnvCfg(BaseRobotEnvCfg):
    """Kongfan-Xu Extreme training configuration."""

    commands: CommandsCfg = CommandsCfg()
    events: EventCfg = EventCfg()
    rewards: RewardsCfg = RewardsCfg()
    terminations: TerminationsCfg = TerminationsCfg()

    def __post_init__(self):
        super().__post_init__()
        # configclass fields are instance fields; set the motion path after
        # construction instead of accessing BaseCommandsCfg.motion as a class
        # attribute during module import.
        self.commands.motion.motion_file = VELOCITY_DEFAULT_MOTION_FILE
        # Short-clip phase bootstrap: keep 20 fine-grained bins and initialize
        # every episode from an adaptively sampled phase. A 40% true uniform
        # mixture preserves all phases while 60% of resets still focus on
        # failed takeoff/flip/landing bins.
        self.commands.motion.adaptive_bin_count = 20
        self.commands.motion.adaptive_kernel_size = 5
        self.commands.motion.adaptive_lambda = 0.8
        self.commands.motion.adaptive_uniform_ratio = 0.4
        self.commands.motion.adaptive_uniform_mix = True
        self.commands.motion.fixed_start_frame = None
        # A completed suffix is a successful terminal episode. The next phase
        # is sampled only after a full reset, which also clears last_action and
        # avoids an unrelated action-rate jump at clip wrap.
        self.commands.motion.terminate_at_motion_end = True
        self.commands.motion.adaptive_failure_terms = [
            "anchor_pos",
            "anchor_ori",
            "ee_body_pos",
            "motion_end_unstable",
        ]
        # The velocity-default reference is 8.90 s. motion_end normally fires
        # first; this timeout is only a safety margin for a frame-zero reset.
        self.episode_length_s = 9.5


@configclass
class RobotPlayEnvCfg(RobotEnvCfg):
    """Clean evaluation: one environment, frame zero, no random disturbances."""

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1
        self.episode_length_s = 1e9
        self.commands.motion.fixed_start_frame = 0
        # MotionCommand performs its own reference-state reset randomization;
        # this is separate from EventCfg randomization and must also be removed
        # for a genuinely deterministic play evaluation.
        self.commands.motion.pose_range = {
            "x": (0.0, 0.0),
            "y": (0.0, 0.0),
            "z": (0.0, 0.0),
            "roll": (0.0, 0.0),
            "pitch": (0.0, 0.0),
            "yaw": (0.0, 0.0),
        }
        self.commands.motion.velocity_range = {
            "x": (0.0, 0.0),
            "y": (0.0, 0.0),
            "z": (0.0, 0.0),
            "roll": (0.0, 0.0),
            "pitch": (0.0, 0.0),
            "yaw": (0.0, 0.0),
        }
        self.commands.motion.joint_position_range = (0.0, 0.0)
        # Evaluate the learned policy itself.  Training keeps all Extreme
        # randomization/noise; only play mode removes artificial disturbances.
        self.observations.policy.enable_corruption = False
        self.events.physics_material = None
        self.events.add_joint_default_pos = None
        self.events.base_com = None
        self.events.add_base_mass = None
        self.events.actuator_gains = None
        self.events.push_robot = None
