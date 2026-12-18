"""Offline Python/ONNX/MuJoCo checks only; never creates robot DDS channels."""

import argparse
import json
from pathlib import Path
import struct
import shutil
import tempfile

import numpy as np
import yaml

G1=Path(__file__).resolve().parents[1]


def check(require_mujoco=False, policy_version="v0"):
    import onnxruntime as ort

    cfg=yaml.safe_load((G1/'config/config_climb.yaml').read_text(encoding='utf8'))
    assert set(cfg['FSM']['_'])=={'Passive','FixStand','Velocity','Recovery','Climb'}
    assert all(x==0 for x in cfg['FSM']['Passive']['kd'])
    policy=G1/'config/policy/climb'/policy_version
    deploy=yaml.safe_load((policy/'params/deploy.yaml').read_text(encoding='utf8'))
    assert sorted(deploy['joint_ids_map'])==list(range(29))
    assert deploy['step_dt']==.02
    command=deploy['commands']['base_velocity']
    assert command['fixed_command'] is None
    assert 'fixed_forward_velocity' not in command
    assert command['ranges']['lin_vel_x']==[-.5,1.0]
    assert command['ranges']['lin_vel_y']==[-.5,.5]
    assert command['ranges']['ang_vel_z']==[-1.5,1.5]
    assert all(x==1 for x in deploy['actions']['JointPositionAction']['scale'])
    terms=deploy['observations']['proprio']
    assert list(terms)==['climb_velocity_commands','projected_gravity','base_ang_vel','joint_pos_rel','joint_vel_rel','last_action']
    widths=(3,3,3,29,29,29)
    assert sum(width*term['history_length'] for width,term in zip(widths,terms.values()))==480
    assert all(term['scale'] is None or all(value==1. for value in term['scale']) for term in terms.values())
    path=policy/'exported'
    options=ort.SessionOptions(); options.intra_op_num_threads=1
    cnn=ort.InferenceSession(str(path/'0-depth.onnx'),options,providers=['CPUExecutionProvider'])
    actor=ort.InferenceSession(str(path/'actor.onnx'),options,providers=['CPUExecutionProvider'])
    assert cnn.get_inputs()[0].shape==[1,4,32,48]
    assert actor.get_inputs()[0].shape==[1,544]
    with np.load(path/'policy_normalizer.npz',allow_pickle=False) as z:
        mean,std=z['mean'],z['std']; eps=float(z['eps']); mask=z['normalize_mask']
        assert mean.shape==std.shape==(1,6624) and mask.sum()==480 and mask[:480].all() and not mask[480:].any()
        proprio=np.zeros((1,480),np.float32)
        for name,width in [('climb_velocity_commands',3),('projected_gravity',3)]:
            start=0 if name.startswith('climb') else 15
            for frame in range(5): proprio[0,start+frame*width+(0 if start==0 else 2)]=1 if start==0 else -1
        normalized=(proprio-mean[:,:480])/(std[:,:480]+eps)
        feature=cnn.run(None,{'input':np.ones((1,4,32,48),np.float32)})[0]
        output=actor.run(None,{'input':np.concatenate([normalized,feature],axis=1).astype(np.float32)})[0]
        assert feature.shape==(1,64) and output.shape==(1,29) and np.isfinite(output).all()
        # Split export equals the same fixed normalization followed by CNN and MLP.
        raw=np.concatenate([proprio,np.ones((1,6144),np.float32)],axis=1)
        all_norm=raw.copy(); all_norm[:,mask]=(raw[:,mask]-mean[:,mask])/(std[:,mask]+eps)
        feature2=cnn.run(None,{'input':all_norm[:,480:].reshape(1,4,32,48)})[0]
        output2=actor.run(None,{'input':np.concatenate([all_norm[:,:480],feature2],axis=1)})[0]
        np.testing.assert_allclose(output,output2,atol=1e-6)
    result={'fsm_states':5,'policy_input':6624,'actor_input':544,'actions':29,'onnx_finite':True}
    try:
        import mujoco
    except ImportError:
        if require_mujoco: raise
        result['mujoco']='not installed'
        return result
    # MuJoCo's Windows file API cannot open some non-ASCII workspace paths.
    # Copy only the self-contained scene into the OS temporary directory.
    with tempfile.TemporaryDirectory(prefix='g1_climb_verify_') as temporary:
        scene=Path(temporary)/'scene'
        shutil.copytree(G1.parents[2]/'mujoco/scenes/g1',scene)
        model=mujoco.MjModel.from_xml_path(str(scene/'climb/scene_climb.xml'))
    data=mujoco.MjData(model)
    home=mujoco.mj_name2id(model,mujoco.mjtObj.mjOBJ_KEY,'home')
    if home>=0: mujoco.mj_resetDataKeyframe(model,data,home)
    else: mujoco.mj_resetData(model,data)
    mujoco.mj_forward(model,data)
    sdk=deploy['sdk_joint_names']; policy=deploy['policy_joint_names']
    assert model.nu==29 and model.nq==36 and model.nv==35
    for i,name in enumerate(sdk):
        assert mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_JOINT,int(model.actuator_trnid[i,0]))==name
        assert model.sensor_adr[i]==i and model.sensor_adr[i+29]==i+29 and model.sensor_adr[i+58]==i+58
    for name,address in [('imu_quat',87),('imu_gyro',91),('imu_acc',94),('frame_pos',97),('frame_vel',100)]:
        assert model.sensor_adr[model.sensor(name).id]==address
    np.testing.assert_allclose(data.sensordata[87:91],data.xquat[model.body('pelvis').id],atol=1e-12)
    np.testing.assert_allclose(data.sensordata[97:100],data.xpos[model.body('pelvis').id],atol=1e-12)
    camera=model.camera('climb_depth').id
    rotation=data.cam_xmat[camera].reshape(3,3); origin=data.cam_xpos[camera]
    expected=np.array([np.cos(.8307767239493009),0,-np.sin(.8307767239493009)])
    np.testing.assert_allclose(-rotation[:,2],expected,atol=1e-9)
    fx=24/np.tan(np.deg2rad(87)/2); fy=fx
    image=np.zeros((32,48),np.float32)
    groups=np.array([0,1,1,0,0,0],np.uint8)
    geom=np.zeros(1,np.int32)
    for y in range(32):
        for x in range(48):
            ray=np.array([(x+.5-24)/fx,-(y+.5-16)/fy,-1.])
            norm=np.linalg.norm(ray)
            distance=mujoco.mj_ray(model,data,origin,rotation@(ray/norm),groups,1,-1,geom,None)
            image[y,x]=distance/norm if distance>=0 else 0
    assert np.isfinite(image).all()
    valid=(image>=.3)&(image<=3.)
    assert valid.mean()>.1, 'Camera is mostly occluded/out of range; inspect the scene before control'
    header=struct.pack('<4sHHQdQ',b'G1DP',48,32,1,float(data.time),123)
    packet=header+image.astype('<f4').tobytes()
    assert len(packet)==6176
    np.testing.assert_array_equal(np.frombuffer(packet,dtype='<f4',offset=32).reshape(32,48),image)
    result.update(mujoco='scene and 1536 geometric depth rays passed',depth_valid_fraction=float(valid.mean()),
                  camera_position=origin.tolist(),packet_bytes=len(packet))
    # Exercise the same torque-PD convention as the SDK bridge with a held
    # FixStand pose. This checks basic scene dynamics, not learned locomotion.
    target=np.array([deploy['default_joint_pos'][deploy['joint_ids_map'].index(i)] for i in range(29)])
    for _ in range(200):
        data.ctrl[:]=np.array(deploy['stiffness'])*(target-data.sensordata[:29])-np.array(deploy['damping'])*data.sensordata[29:58]
        mujoco.mj_step(model,data)
        assert np.isfinite(data.qpos).all() and np.isfinite(data.qvel).all()
    assert .5<data.qpos[2]<1., 'Nominal FixStand dynamics collapsed; inspect contacts and PD mapping'
    result['one_second_fixstand_root_z']=float(data.qpos[2])
    return result


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--require-mujoco',action='store_true')
    parser.add_argument('--policy-version',default='v0',choices=['v0','v1'])
    args=parser.parse_args()
    print(json.dumps(check(args.require_mujoco,args.policy_version),indent=2))
