"""Generate deployment parameters and update the base scene obstacle placement.

Run from the original training workspace. The generated deploy directory itself
does not need Isaac Lab or the training repository at runtime.
"""

import ast
import argparse
import importlib.util
import math
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import numpy as np
import yaml

G1 = Path(__file__).resolve().parents[1]
SCENE = G1.parents[2] / "mujoco/scenes/g1/climb"


def fmt(values):
    return " ".join(f"{float(x):.12g}" for x in values)


def scalar_constants(path):
    values = {}
    for node in ast.parse(path.read_text(encoding="utf8")).body:
        if isinstance(node, ast.Assign) and len(node.targets)==1 and isinstance(node.targets[0], ast.Name):
            name=node.targets[0].id
            if name.startswith(("ARMATURE_", "STIFFNESS_", "DAMPING_", "NATURAL_FREQ")):
                values[name]=eval(compile(ast.Expression(node.value),str(path),"eval"),{"__builtins__":{}},values)
    return values


def generate(training_root):
    LAB = training_root / "source/instinctlab/instinctlab"
    constants=scalar_constants(LAB/"assets/unitree_g1.py")
    cfgpath=LAB/"tasks/locomotion/config/g1/omni_loco_env_cfg.py"
    tree=ast.parse(cfgpath.read_text(encoding="utf8"))
    policy_joints=ast.literal_eval(next(n.value for n in tree.body if isinstance(n,ast.Assign)
        and any(isinstance(t,ast.Name) and t.id=="OMNI_LOCO_JOINT_ORDER" for t in n.targets)))
    sdk_joints = [f"{side}_{name}_joint" for side in ("left","right")
        for name in ("hip_pitch","hip_roll","hip_yaw","knee","ankle_pitch","ankle_roll")]
    sdk_joints += ["waist_yaw_joint","waist_roll_joint","waist_pitch_joint"]
    sdk_joints += [f"{side}_{name}_joint" for side in ("left","right")
        for name in ("shoulder_pitch","shoulder_roll","shoulder_yaw","elbow","wrist_roll","wrist_pitch","wrist_yaw")]
    assert len(sdk_joints)==29 and set(sdk_joints)==set(policy_joints)
    mapping=[sdk_joints.index(n) for n in policy_joints]

    defaults={r".*_hip_pitch_joint":-.312,r".*_knee_joint":.669,r".*_ankle_pitch_joint":-.363,
        r".*_elbow_joint":.6,"left_shoulder_roll_joint":.2,"right_shoulder_roll_joint":-.2,
        "left_shoulder_pitch_joint":.2,"right_shoulder_pitch_joint":.2}
    def default(name):
        return next((v for pattern,v in defaults.items() if re.fullmatch(pattern,name)),0.)
    def motor_type(name):
        if "hip_roll" in name or "knee" in name: return "7520_22",1
        if "hip_pitch" in name or "hip_yaw" in name or "waist_yaw" in name: return "7520_14",1
        if "ankle" in name or name in ("waist_pitch_joint","waist_roll_joint"): return "5020",2
        if "wrist_pitch" in name or "wrist_yaw" in name: return "4010",1
        return "5020",1
    kp=[constants["STIFFNESS_"+motor_type(n)[0]]*motor_type(n)[1] for n in sdk_joints]
    kd=[constants["DAMPING_"+motor_type(n)[0]]*motor_type(n)[1] for n in sdk_joints]
    offset=[default(n) for n in policy_joints]
    observations={}
    for name,dim in (("climb_velocity_commands",3),("projected_gravity",3),("base_ang_vel",3),
                     ("joint_pos_rel",29),("joint_vel_rel",29),("last_action",29)):
        observations[name]=dict(params={"command_name":"base_velocity"} if name=="climb_velocity_commands" else {},
                                clip=None,scale=[1.]*dim,history_length=5)
    deploy=dict(joint_ids_map=mapping,step_dt=.02,stiffness=kp,damping=kd,default_joint_pos=offset,
        commands={"base_velocity":{"fixed_command":None,"ranges":{
            "lin_vel_x":[-.5,1.],"lin_vel_y":[-.5,.5],"ang_vel_z":[-1.5,1.5]}}},
        actions={"JointPositionAction":dict(clip=None,joint_names=[".*"],scale=[1.]*29,offset=offset,joint_ids=None)},
        observations={"proprio":observations},policy_joint_names=list(policy_joints),sdk_joint_names=sdk_joints)
    policy=G1/"config/policy/climb/v0"; (policy/"params").mkdir(parents=True,exist_ok=True)
    (policy/"params/deploy.yaml").write_text(yaml.safe_dump(deploy,sort_keys=False),encoding="utf8")

    # The shared controller profile and single-frame scene are managed separately.
    motionpath=LAB/"tasks/shadowing/beyondmimic/config/g1/motions/parkour/climb_58/climb_58_clip_02_retargeted.npz"
    module_path=LAB/"tasks/shadowing/perceptive/config/g1/masked_transition_motion.py"
    spec=importlib.util.spec_from_file_location("climb_motion",module_path)
    module=importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    motion=module.TransitionMotion(motionpath,LAB/"assets/resources/unitree_g1/official_rev10/g1_29dof_rev_1_0.urdf")
    start=motion.start_pos-motion.normal*1.
    yaw=math.atan2(motion.normal[1],motion.normal[0]); c,s=math.cos(-yaw),math.sin(-yaw)
    rotation=np.array([[c,-s,0],[s,c,0],[0,0,1.]])
    box_pos=rotation@(motion.box_pos-start); box_pos[2]=motion.box_pos[2]
    yaw_quat=np.array([math.cos(-yaw/2),0,0,math.sin(-yaw/2)])
    box_quat=module.quat_mul(yaw_quat,motion.box_quat)
    # The bundled scene uses the scene_29dof robot and its original dynamics.
    # Update the obstacle placement without rebuilding the robot from training assets.
    scene=SCENE
    xml=ET.parse(scene/"scene_climb.xml")
    box=xml.find("worldbody/geom[@name='climb_box']")
    box.set("pos",fmt(box_pos)); box.set("quat",fmt(box_quat))
    box.set("size",fmt(motion.box_size/2))
    fx=24/math.tan(math.radians(87)/2); fy=fx
    ET.indent(xml.getroot())
    xml.write(scene/"scene_climb.xml",encoding="utf-8",xml_declaration=True)
    metadata=dict(base_scene="scene_29dof.xml",robot_model="g1_29dof_depth.xml",initial_pose="home",
        depth_excludes_camera_body=False,box_position=box_pos.tolist(),box_quaternion_wxyz=box_quat.tolist(),box_size=motion.box_size.tolist(),
        box_top_z=float(motion.box_pos[2]+motion.box_size[2]/2),entry_distance_m=-motion.entry_s+1.,
        camera=dict(width=48,height=32,fx=fx,fy=fy,period_s=.04,near_m=.3,far_m=3.,projection="isaaclab_rtx_square_pixels"),
        policy_joint_names=list(policy_joints),sdk_joint_names=sdk_joints)
    (scene/"scene_climb_legacy_metadata.yaml").write_text(yaml.safe_dump(metadata,sort_keys=False),encoding="utf8")
    print("Generated:",policy/"params/deploy.yaml",scene/"scene_climb.xml",sep="\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-root", type=Path, default=G1.parents[3] / "instinct_xu")
    generate(parser.parse_args().training_root.resolve())
