"""Compare actual training depth/normalizer code with the C++ v2 implementation.

Requires CPU PyTorch, numpy and PyYAML. Uses ephemeral loopback UDP test ports.
The compiled offline test binary never creates robot DDS channels.
"""
import argparse
from collections import deque
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace

import numpy as np
import torch
import yaml


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def verify(training_root, g1, binary):
    torch.set_num_threads(1)
    config_root = training_root / "source/instinctlab/instinctlab/tasks/shadowing/perceptive/config/g1"
    geometry = load(config_root / "depth_distillation_utils.py", "training_depth_geometry")
    timing = load(config_root / "depth_timing.py", "training_depth_timing")
    normalizers = load(training_root / "source/instinct_rl/instinct_rl/modules/normalizer.py", "training_normalizers")
    policy = g1 / "config/policy/climb/v2"
    deploy = yaml.safe_load((policy / "params/deploy.yaml").read_text())
    settings = SimpleNamespace(**deploy["depth_camera"])
    settings.calibration_file = None
    grid = geometry.depth_ray_grid(settings, "cpu")
    proxy = torch.arange(32*48, dtype=torch.float32).reshape(1,32,48)
    # Sampling an index image directly reveals grid_sample's selected pixels.
    selected = geometry.remap_depth(proxy, grid)[0].to(torch.int64)
    indices = torch.stack((selected % 48, selected // 48), dim=-1).numpy()
    raw = .3 + 2.7 * proxy / (32*48-1)
    raw.flatten()[::29] = 0
    raw.flatten()[1::127] = float("nan")
    raw.flatten()[2::131] = float("inf")
    raw.flatten()[3::137] = .2
    raw.flatten()[4::139] = 3.1
    remapped = geometry.remap_depth(raw, grid)
    normalized_depth = geometry.preprocess_depth(remapped, noise_std_m=0, dropout_prob=0)
    source = np.load(policy / "exported/policy_normalizer.npz")
    normalizer = normalizers.EmpiricalNormalizationWithPassthrough(
        6240, passthrough_slices=[(96,6240)], eps=float(source["eps"]))
    with torch.no_grad():
        normalizer.emp_norm._mean.copy_(torch.from_numpy(source["mean"][:,:96]))
        normalizer.emp_norm._std.copy_(torch.from_numpy(source["std"][:,:96]))
    normalizer.eval()
    defaults = np.array(deploy["default_joint_pos"], dtype=np.float32)
    q = defaults + np.arange(1,30,dtype=np.float32)*np.float32(.01)
    proprio = np.concatenate((np.array([.4,-.2,.3,np.sin(.4),0,-np.cos(.4),.1,-.2,.3],np.float32),
                             q-defaults,np.arange(1,30,dtype=np.float32)*np.float32(.02),
                             np.zeros(29,np.float32)))
    full = torch.from_numpy(np.concatenate((proprio,np.tile(normalized_depth.numpy().reshape(-1),4))).reshape(1,-1))
    # Repeating a flattened frame is equivalent to four identical channel slices.
    normalized_proprio = normalizer(full)[:,:96].detach().numpy()
    with tempfile.TemporaryDirectory(prefix="climb-v2-reference-") as tmp:
        tmp = Path(tmp)
        def reference(depth):
            np.savez(tmp/"input.npz",depth=np.asarray(depth,dtype=np.float32),
                     normalized_proprio=normalized_proprio)
            subprocess.run([str(binary),"--reference",str(policy/"exported"),str(tmp/"input.npz"),
                            str(tmp/"output.npz")],check=True)
            return np.load(tmp/"output.npz")["actor_output"].copy()
        depth = np.tile(normalized_depth.numpy(), (1,4,1,1))
        actor_output = reference(depth)
        history_values = np.array([0.,0.,1.,1.,.5],np.float32)
        history = deque(maxlen=4)
        history_actions = []
        for value in history_values:
            if not history:
                history.extend([np.full((32,48),value,np.float32)]*4)
            else:
                history.append(np.full((32,48),value,np.float32))
            history_actions.append(reference(np.stack(list(history))[None]))
        np.savez(tmp/"golden.npz",proxy_indices=indices,remapped_raw=remapped.numpy(),
                 normalized_depth=normalized_depth.numpy(),actor_output=actor_output,
                 history_values=history_values,history_actions=np.concatenate(history_actions))
        subprocess.run([str(binary),str(g1),str(tmp/"golden.npz")],check=True)
        # Compare simulator delivery at every 50 Hz control timestamp with training classes.
        for delay in (0.,.02):
            clock = timing.CaptureClock(1/30)
            delivery = timing.DepthDelivery(torch.zeros(1,1,1),0.,1/30,(delay,delay),0.,0.)
            times = [(0.,0.)]
            for step in range(1,201):
                if clock.tick(.005):
                    delivery.push(torch.tensor([0]),torch.ones(1,1,1),clock.now)
                if step%4==0:
                    delivery.read(clock.now)
                    times.append((clock.now,float(delivery.timestamp[0])))
            actual = np.loadtxt(f"/tmp/climb_v2_delivery_{int(delay*1000)}.csv",delimiter=",",skiprows=1)
            np.testing.assert_allclose(actual,np.array(times),atol=1e-9,rtol=0)
        bad = tmp/"bad"
        bad.mkdir()
        for name in ("0-depth.onnx","actor.onnx"):
            (bad/name).symlink_to(policy/"exported"/name)
        arrays = {key:source[key].copy() for key in source.files}
        cases = {}
        value = deepcopy(arrays);value["mean"]=value["mean"].astype(np.int32);cases["integer_mean"]=value
        value = deepcopy(arrays);value["normalize_mask"]=value["normalize_mask"].astype(np.uint8);cases["uint8_mask"]=value
        value = deepcopy(arrays);value["std"][0,0]=-1.;cases["negative_std"]=value
        value = deepcopy(arrays);value["mean"][0,0]=np.nan;cases["nan_mean"]=value
        value = deepcopy(arrays);value["normalize_mask"][96]=True;cases["wrong_mask"]=value
        value = deepcopy(arrays);value["eps"]=np.array(.001);cases["wrong_epsilon"]=value
        value = deepcopy(arrays);value["mean"]=value["mean"].reshape(-1);cases["wrong_shape"]=value
        for name, values in cases.items():
            np.savez(bad/"policy_normalizer.npz",**values)
            subprocess.run([str(binary),"--reject-normalizer",str(bad)],check=True)
            print("Rejected",name)
    print(json.dumps(dict(proxy_pixels=1536,nearest_indices="exact",
        preprocessing="training source matched",history="control-step old-to-new",
        delivery_modes_ms=[0,20],normalizer_rejections=len(cases),
        policy_versions=["v0","v1","v2"]),indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--training-root",type=Path,required=True)
    parser.add_argument("--g1",type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument("--test-binary",type=Path,required=True)
    args = parser.parse_args()
    verify(args.training_root.resolve(),args.g1.resolve(),args.test_binary.resolve())
