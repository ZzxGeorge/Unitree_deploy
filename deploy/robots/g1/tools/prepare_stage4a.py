"""Package one 6612D visual ONNX and its training snapshots for the Climb FSM."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import onnx
import yaml

from prepare_climb_v2 import G1, SCENE, TrainingLoader, match


DEFAULT_MODEL = "model_7000.onnx"
DEFAULT_OUTPUT = G1 / "config/policy/climb/stage4a_7000"


def generate(source, model_name=DEFAULT_MODEL, output_dir=None):
    if Path(model_name).name != model_name or Path(model_name).suffix != ".onnx":
        raise ValueError("--model must name an ONNX file inside exported/")
    if model_name != DEFAULT_MODEL and output_dir is None:
        raise ValueError("Specify --output-dir for a new policy to keep the original package intact")
    root = output_dir or DEFAULT_OUTPUT
    model_path = source / "exported" / model_name
    metadata = model_path.with_suffix(".json").read_bytes()
    meta = json.loads(metadata)
    model = onnx.load(str(model_path), load_external_data=False)
    graph = model.graph
    onnx.checker.check_model(model)
    assert model.opset_import[0].version == 17 and not any(t.external_data for t in graph.initializer)
    for group, name, width in ((graph.input, "obs", 6612), (graph.output, "actions", 29)):
        tensor, = group
        dtype = tensor.type.tensor_type
        batch, columns = dtype.shape.dim
        assert tensor.name == name and dtype.elem_type == onnx.TensorProto.FLOAT
        assert batch.dim_param and columns.dim_value == width

    files = {f"exported/{model_name}": model_path.read_bytes(),
             f"exported/{model_path.with_suffix('.json').name}": metadata}
    snapshots = {}
    for name in ("env", "agent"):
        text = (source / f"params/{name}.yaml").read_text(encoding="utf-8")
        text = re.sub(r": /[^\n]*?/instinct_xu/", ": ", text)
        text = text.replace("/tmp/isaaclab/logs", "logs")
        files[f"params/{name}.yaml"] = text.encode()
        snapshots[name] = yaml.load(text, Loader=TrainingLoader)

    env, agent = snapshots["env"], snapshots["agent"]
    assert agent["algorithm"]["student_obs_schema"] == meta["obs_schema"]
    assert agent["normalizers"]["policy"]["passthrough_slices"] == [[468, 6612]]
    assert all(meta[key] == val for key, val in agent["algorithm"]["camera_metadata"].items())
    assert meta["depth_shape"] == [4, 32, 48] and meta["history_order"] == "oldest_first_per_term"
    action = env["actions"]["joint_pos"]
    assert action["use_default_offset"] and action["clip"] is None and action["scale"] == meta["action_scale"] == 1.
    robot = env["scene"]["robot"]
    xml = ET.parse(SCENE / "g1_29dof_depth_v2.xml")
    sdk = [motor.get("joint") for motor in xml.findall("actuator/motor")]
    policy = meta["action_joints"]
    assert len(sdk) == len(policy) == len(set(sdk)) == 29 and set(sdk) == set(policy)
    defaults = [match(robot["init_state"]["joint_pos"], j, 0.) for j in policy]
    assert all(math.isclose(a, b, abs_tol=1e-7) for a, b in zip(defaults, meta["default_joint_pos"]))
    assert all(match(robot["init_state"]["joint_vel"], j, 0.) == 0 for j in sdk)

    def actuator(field, joint):
        cfg, = [c for c in robot["actuators"].values()
                if any(re.fullmatch(pattern, joint) for pattern in c["joint_names_expr"])]
        return float(match(cfg[field], joint))

    drives = {key: [actuator(field, j) for j in sdk] for key, field in (
        ("stiffness", "stiffness"), ("damping", "damping"), ("armature", "armature"),
        ("effort_limits", "effort_limit_sim"), ("velocity_limits", "velocity_limit_sim"))}
    for i, motor in enumerate(xml.findall("actuator/motor")):
        joint = xml.find(f".//joint[@name='{sdk[i]}']")
        assert float(joint.get("armature")) == drives["armature"][i]
        limit = drives["effort_limits"][i]
        assert list(map(float, motor.get("ctrlrange").split())) == [-limit, limit]
    stand = yaml.safe_load((G1 / "config/config_climb.yaml").read_text())["FSM"]["FixStand"]
    assert stand["kp"] == drives["stiffness"] and stand["kd"] == drives["damping"]
    assert stand["qs"][-1] == [defaults[policy.index(j)] for j in sdk]
    init = robot["init_state"]
    home = xml.find("keyframe/key[@name='home']")
    assert list(map(float, home.get("qpos").split())) == init["pos"] + init["rot"] + stand["qs"][-1]

    # The policy group contains per-term histories. A training length of 0 means current only.
    terms = {}
    aliases = {"velocity_command": "climb_velocity_commands", "joint_vel": "joint_vel_rel"}
    for name, width in meta["obs_schema"][:-1]:
        term = env["observations"]["policy"][name]
        count = term["history_length"] or 1
        assert count == (1 if name == "velocity_command" else 5)
        assert term["clip"] is None and term["scale"] is None
        # Stage 4A.1 noisy_proprio(name) wraps the clean measurement. Its selector
        # belongs to the training sensor, not the SDK's clean observation term.
        params = term["params"]
        if params == {"name": name}:
            params = {}
        terms[aliases.get(name, name)] = dict(params=params, scale=None, clip=None, history_length=count)
    terms["use_gym_history"] = False

    camera = dict(meta["depth_camera"])
    proxy = env["scene"]["depth_camera"]
    focal = proxy["width"] * proxy["spawn"]["focal_length"] / proxy["spawn"]["horizontal_aperture"]
    lens = xml.find(".//body[@name='torso_link']/camera[@name='climb_depth']")
    w, x, y, z = meta["depth_optical_quaternion_wxyz"]
    assert list(map(float, lens.get("quat").split())) == [-x, w, z, -y]
    assert list(map(float, lens.get("pos").split())) == meta["depth_position"]
    assert math.isclose(float(lens.get("focalpixel").split()[0]), focal)
    dt = env["sim"]["dt"]
    assert dt == .005 and dt * env["decimation"] == meta["control_dt_s"] == .02
    camera.update(projection="training_proxy_remap", proxy_focal_px=focal, frame=meta["depth_frame"],
                  position=meta["depth_position"], optical_quaternion_wxyz=meta["depth_optical_quaternion_wxyz"],
                  capture_period_s=meta["depth_update_period_s"], control_period_s=meta["control_dt_s"],
                  physics_dt=dt, near_m=meta["depth_near_m"], far_m=meta["depth_far_m"],
                  noise_std_m=meta["depth_noise_std_m"], dropout_prob=meta["depth_dropout_prob"])
    # Stage 4A deployment caps are narrower than the original training ranges.
    limits = dict(lin_vel_x=[-.7, 1.1], lin_vel_y=[-.7, .7], ang_vel_z=[-1.2, 1.2])
    velocity = dict(fixed_command=None, ranges=limits,
                    keyboard=dict(w=1.1, s=-.7, a=.7, d=-.7, q=1.2, e=-1.2))
    deploy = dict(joint_ids_map=[sdk.index(j) for j in policy], step_dt=meta["control_dt_s"], **drives,
                  default_joint_pos=defaults, commands=dict(base_velocity=velocity),
                  actions=dict(JointPositionAction=dict(clip=None, joint_names=[".*"], scale=[1.]*29,
                                                       offset=defaults, joint_ids=None)),
                  observations=dict(proprio=terms),
                  policy_contract=dict(format="stage4a_onnx", model=model_path.name, depth_taps=meta["depth_taps"],
                                       proprio_dim=468, observation_dim=6612, feature_dim=64, action_dim=29),
                  sim2sim=dict(use_sim_time=True, allow_slow_simulation=True, clock_timeout_s=.5,
                               max_realtime_error=.2, max_control_lateness_s=.06, max_skipped_steps_per_second=3),
                  depth_camera=camera, policy_joint_names=policy, sdk_joint_names=sdk)
    files["params/deploy.yaml"] = yaml.safe_dump(deploy, sort_keys=False).encode()
    source_id = source.name
    if "instinct_xu" in source.parts:
        source_id = "/".join(source.parts[source.parts.index("instinct_xu"):])
    stage = env["run_name"].removesuffix("_6612D")
    manifest = dict(source=source_id, training_config=f"ComposableDepth{stage}EnvCfg",
                    scene="climb/scene_climb_stage4a.xml",
                    sha256={name: hashlib.sha256(data).hexdigest() for name, data in files.items()})
    files["source_manifest.json"] = (json.dumps(manifest, indent=2) + "\n").encode()
    # Check every destination before writing anything. Re-imports are idempotent.
    for name, data in files.items():
        destination = root / name
        if destination.exists() and destination.read_bytes() != data:
            raise FileExistsError(f"{destination} differs. Select a new --output-dir.")
    for name, data in files.items():
        destination = root / name
        if destination.exists():
            continue
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open("xb") as stream:
            stream.write(data)
    print(f"Verified 6612D input/output, camera mount, drives and reset pose. Packaged {root}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, help="Training run containing params/ and exported/")
    parser.add_argument("--model", default=DEFAULT_MODEL, help="Filename under exported/ (default: %(default)s)")
    parser.add_argument("--output-dir", type=Path, help=f"Policy package directory (default: {DEFAULT_OUTPUT})")
    args = parser.parse_args()
    generate(args.source, args.model, args.output_dir)
