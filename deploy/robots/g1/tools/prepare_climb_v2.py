"""Generate single-frame depth deployment parameters and optional scene assets."""
import argparse
import ast
from copy import deepcopy
import math
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np
import yaml

G1 = Path(__file__).resolve().parents[1]
SCENE = G1.parents[2] / "mujoco/scenes/g1/climb"


class TrainingLoader(yaml.SafeLoader):
    pass


for tag in ("python/tuple", "python/object/apply:builtins.slice"):
    TrainingLoader.add_constructor("tag:yaml.org,2002:" + tag,
                                   lambda loader, node: loader.construct_sequence(node))


def match(value, joint, default=None):
    if not isinstance(value, dict):
        return value
    matches = [v for pattern, v in value.items() if re.fullmatch(pattern, joint)]
    if len(matches) > 1:
        raise ValueError(f"Ambiguous parameter for {joint}")
    return matches[0] if matches else default


def generate(training_root, scene_source, policy=None, parameters_only=False):
    policy = policy or G1 / "config/policy/climb/v2"
    env = yaml.load((policy / "params/env.yaml").read_text(), Loader=TrainingLoader)
    agent = yaml.safe_load((policy / "params/agent.yaml").read_text())
    module = training_root / "source/instinctlab/instinctlab/tasks/locomotion/config/g1/omni_loco_env_cfg.py"
    tree = ast.parse(module.read_text())
    policy_joints = list(next(ast.literal_eval(node.value) for node in tree.body
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and
            t.id == "OMNI_LOCO_JOINT_ORDER" for t in node.targets)))
    sdk = [f"{side}_{name}_joint" for side in ("left", "right")
           for name in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")]
    sdk += ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
    sdk += [f"{side}_{name}_joint" for side in ("left", "right")
            for name in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow",
                         "wrist_roll", "wrist_pitch", "wrist_yaw")]
    assert len(set(policy_joints)) == 29 and set(policy_joints) == set(sdk)
    robot = env["scene"]["robot"]

    def actuator(field, joint):
        configs = [cfg for cfg in robot["actuators"].values()
                   if any(re.fullmatch(pattern, joint) for pattern in cfg["joint_names_expr"])]
        assert len(configs) == 1, joint
        value = match(configs[0][field], joint)
        assert value is not None and math.isfinite(value), (field, joint)
        return float(value)

    defaults = [float(match(robot["init_state"]["joint_pos"], joint, 0.)) for joint in policy_joints]
    assert all(float(match(robot["init_state"]["joint_vel"], joint, 0.)) == 0. for joint in policy_joints)
    action = env["actions"]["joint_pos"]
    assert action["joint_names"] == [".*"] and action["use_default_offset"] and action["clip"] is None
    assert action["scale"] == 1.
    # DAgger stores the schema under algorithm; depth PPO stores it at the root.
    schema = agent.get("student_obs_schema", agent["algorithm"].get("student_obs_schema"))
    assert schema == [["velocity_command", 3], ["projected_gravity", 3], ["base_ang_vel", 3],
                      ["joint_pos_rel", 29], ["joint_vel", 29], ["last_action", 29], ["depth_image", 6144]]
    terms = {}
    aliases = {"velocity_command": "climb_velocity_commands", "joint_vel": "joint_vel_rel"}
    for name, width in schema[:-1]:
        term = env["observations"]["policy"][name]
        assert term["history_length"] == 1 and term["scale"] is None and term["clip"] is None
        terms[aliases.get(name, name)] = dict(params=term["params"], scale=None, clip=None, history_length=1)
    camera = deepcopy(env["depth_camera"])
    if camera["calibration_file"] is not None:
        raise ValueError("Supply resolved calibration contents before generating a portable deployment")
    if all(camera[k] is None for k in ("fx", "fy", "ppx", "ppy")):
        assert (camera["source_width"], camera["source_height"]) == (848, 480)
        camera.update(fx=848 / (2 * math.tan(math.radians(87) / 2)),
                      fy=480 / (2 * math.tan(math.radians(58) / 2)), ppx=423.5, ppy=239.5)
        camera["nominal_intrinsics"] = True
    assert all(v == 0 for v in camera["distortion_coeffs"])
    rx = max(camera["ppx"] + .5, camera["source_width"] - .5 - camera["ppx"]) / camera["fx"]
    ry = max(camera["ppy"] + .5, camera["source_height"] - .5 - camera["ppy"]) / camera["fy"]
    focal = min((camera["render_width"]/2 - 1)/rx, (camera["render_height"]/2 - 1)/ry)
    proxy = env["scene"]["depth_camera"]
    assert (proxy["width"], proxy["height"]) == (camera["render_width"], camera["render_height"])
    proxy_focal = proxy["width"] * proxy["spawn"]["focal_length"] / proxy["spawn"]["horizontal_aperture"]
    assert math.isclose(focal, proxy_focal, rel_tol=1e-12)
    assert math.isclose(proxy["update_period"], 1/30, rel_tol=1e-12)
    camera.update(projection="training_proxy_remap", proxy_focal_px=focal,
                  capture_period_s=env["depth_update_period_s"], control_period_s=.02,
                  physics_dt=env["sim"]["dt"], near_m=env["depth_near_m"], far_m=env["depth_far_m"],
                  noise_std_m=env["depth_noise_std_m"], dropout_prob=env["depth_dropout_prob"])
    # The extra image-space corruption block is present only in depth PPO exports.
    if "depth_dr" in env:
        camera["depth_dr"] = deepcopy(env["depth_dr"])
    deploy = dict(joint_ids_map=[sdk.index(j) for j in policy_joints],
        step_dt=env["sim"]["dt"] * env["decimation"],
        stiffness=[actuator("stiffness", j) for j in sdk],
        damping=[actuator("damping", j) for j in sdk],
        effort_limits=[actuator("effort_limit_sim", j) for j in sdk],
        velocity_limits=[actuator("velocity_limit_sim", j) for j in sdk],
        armature=[actuator("armature", j) for j in sdk],
        default_joint_pos=defaults,
        commands={"base_velocity": dict(fixed_command=None, ranges={
            name: env["commands"]["base_velocity"]["ranges"][name]
            for name in ("lin_vel_x", "lin_vel_y", "ang_vel_z")})},
        actions={"JointPositionAction": dict(clip=None, joint_names=[".*"], scale=[1.]*29,
                                            offset=defaults, joint_ids=None)},
        observations={"proprio": terms},
        policy_contract=dict(proprio_dim=96, observation_dim=6240, feature_dim=64, action_dim=29),
        sim2sim=dict(use_sim_time=True, allow_slow_simulation=True,
                     clock_timeout_s=.5, max_realtime_error=.2,
                     max_control_lateness_s=.06, max_skipped_steps_per_second=3),
        depth_camera=camera, policy_joint_names=policy_joints, sdk_joint_names=sdk)
    assert deploy["step_dt"] == .02
    assert agent["normalizers"]["policy"]["passthrough_slices"] == [[96, 6240]]
    z = np.load(policy / "exported/policy_normalizer.npz")
    assert z["mean"].shape == z["std"].shape == (1, 6240)
    assert z["mean"].dtype == z["std"].dtype == np.float32
    assert z["normalize_mask"].dtype == np.bool_
    assert np.isfinite(z["mean"]).all() and np.isfinite(z["std"]).all()
    assert (z["std"] >= 0).all()
    np.testing.assert_array_equal(z["normalize_mask"], np.arange(6240) < 96)
    assert float(z["eps"]) == .01
    (policy / "params/deploy.yaml").write_text(
        f"# Generated from {policy.name} env.yaml, agent.yaml and OMNI_LOCO_JOINT_ORDER.\n" +
        yaml.safe_dump(deploy, sort_keys=False))
    # A new export must not overwrite the shared v2 scene or the base FSM.
    if parameters_only or policy.resolve() != (G1 / "config/policy/climb/v2").resolve():
        print(f"Generated {policy / 'params/deploy.yaml'}; existing scene assets preserved.")
        return
    scene_dir = SCENE
    base = ET.parse(scene_source)
    # Preserve the current active robot and add only v2's projection and physical-step baseline.
    source_robot = scene_source.parent / base.find("include").get("file")
    model = ET.parse(source_robot)
    model.find("compiler").set("meshdir", "../meshes")
    joint_elements = {j.get("name"): j for j in model.findall(".//joint") if j.get("name")}
    for j in sdk:
        joint_elements[j].set("armature", str(actuator("armature", j)))
    actuators = model.findall("actuator/*")
    assert len(actuators) == 29
    print("policy_index policy_joint MuJoCo_joint_id SDK_motor_index MuJoCo_actuator_index")
    mj_joints = [j.get("name") for j in model.iter() if j.tag in ("joint", "freejoint") and j.get("name")]
    for i, name in enumerate(policy_joints):
        sdk_id = sdk.index(name)
        assert actuators[sdk_id].get("joint") == name
        assert actuators[sdk_id].tag == "motor"
        actuators[sdk_id].set("ctrlrange", f"{-deploy['effort_limits'][sdk_id]} {deploy['effort_limits'][sdk_id]}")
        print(i, name, mj_joints.index(name), sdk_id, sdk_id)
    # Apply this run's reset pose in the compiled MuJoCo joint order.
    dynamic_joints = [j for j in model.iter() if j.tag in ("joint", "freejoint") and j.get("name")]
    moving = [j.get("name") for j in dynamic_joints
              if j.tag != "freejoint" and j.get("type") != "free"]
    assert set(moving) == set(sdk) and len(moving) == 29
    home = model.find("keyframe/key[@name='home']")
    if home is None:
        raise ValueError("Source scene requires a home keyframe")
    qpos = list(robot["init_state"]["pos"]) + list(robot["init_state"]["rot"])
    qpos += [float(match(robot["init_state"]["joint_pos"], j, 0.)) for j in moving]
    home.set("qpos", " ".join(map(str, qpos)))
    controller_path = G1 / "config/config_climb.yaml"
    controller = yaml.safe_load(controller_path.read_text())
    stand = controller["FSM"]["FixStand"]
    desired = dict(kp=deploy["stiffness"], kd=deploy["damping"],
                   qs=[[], [defaults[policy_joints.index(j)] for j in sdk]])
    if any(stand[key] != value for key, value in desired.items()):
        stand.update(desired)
        controller_path.write_text(yaml.safe_dump(controller, sort_keys=False))
    lens = model.find(".//camera[@name='climb_depth']")
    lens.set("focalpixel", f"{focal:.14g} {focal:.14g}")
    lens.set("sensorsize", "48 32")
    lens.set("resolution", "48 32")
    w, x, y, z = env["scene"]["depth_camera"]["offset"]["rot"]
    lens.set("quat", " ".join(map(str, (-x, w, z, -y))))
    lens.set("pos", " ".join(map(str, env["scene"]["depth_camera"]["offset"]["pos"])))
    pelvis = model.find(".//body[@name='pelvis']")
    root_site = ET.SubElement(pelvis, "site", name="v2_root_imu", size=".001", rgba="0 0 0 0")
    sensors = model.find("sensor")
    sensors.find("framequat[@name='imu_quat']").set("objname", root_site.get("name"))
    for tag, name in (("gyro", "imu_gyro"), ("accelerometer", "imu_acc")):
        sensors.find(f"{tag}[@name='{name}']").set("site", root_site.get("name"))
    ET.indent(model)
    model.write(scene_dir / "g1_29dof_depth_v2.xml", encoding="utf-8", xml_declaration=True)
    base.find("include").set("file", "g1_29dof_depth_v2.xml")
    option = base.find("option")
    if option is None:
        option = ET.SubElement(base.getroot(), "option")
    option.set("timestep", str(env["sim"]["dt"]))
    option.set("integrator", "implicitfast")
    ET.indent(base)
    base.write(scene_dir / "scene_climb_v2.xml", encoding="utf-8", xml_declaration=True)
    print("Generated v2 deployment and scene. Projection focal =", focal)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-root", type=Path, default=G1.parents[3] / "instinct_xu")
    parser.add_argument("--scene-source", type=Path, default=SCENE / "scene_climb.xml")
    parser.add_argument("--policy-dir", type=Path, default=G1 / "config/policy/climb/v2")
    parser.add_argument("--parameters-only", action="store_true",
                        help="Generate deploy.yaml without changing scene assets or FixStand")
    args = parser.parse_args()
    generate(args.training_root.resolve(), args.scene_source.resolve(),
             args.policy_dir.resolve(), args.parameters_only)
