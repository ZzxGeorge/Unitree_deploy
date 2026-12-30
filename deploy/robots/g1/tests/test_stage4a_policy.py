"""Compare the real C++ 50 Hz policy path against Python using the exported metadata."""
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import onnxruntime as ort
import yaml


def samples(taps, sdk_index, default):
    rng = np.random.default_rng(42)
    # Run past a complete ring wrap, skip two control slots, then reset in motion.
    steps = max(taps) + 9
    data = np.zeros((steps, 70 + 32 * 48), dtype=np.float32)
    data[[0, -3], 0] = 1
    data[-6, 1] = 2
    for i, row in enumerate(data):
        row[2:5] = rng.uniform([-.3, -.2, -.5], [.8, .2, .5])
        row[5:9] = np.r_[1, rng.normal(0, .05, 3)]
        row[5:9] /= np.linalg.norm(row[5:9])
        row[9:12] = rng.normal(0, .25, 3)
        row[12 + sdk_index] = default + rng.normal(0, .03, 29)
        row[41:70] = rng.normal(0, .45, 29)
        if row[0] or i % 3 != 1:
            row[70:] = rng.uniform(.1, 3.5, 32 * 48)
            row[70:75] = [np.nan, np.inf, -1., .3, 3.]
        else:
            row[70:] = data[i - 1, 70:]  # same delivered image in two control slots
    return data


def compare(executable, folder):
    cfg = yaml.safe_load((folder / "params/deploy.yaml").read_text())
    model = folder / "exported" / cfg["policy_contract"]["model"]
    meta = json.loads(model.with_suffix(".json").read_text())
    ids = np.array([cfg["sdk_joint_names"].index(name) for name in meta["action_joints"]])
    default = np.asarray(meta["default_joint_pos"], dtype=np.float32)
    taps = meta["depth_taps"]
    near, far = np.float32(meta["depth_near_m"]), np.float32(meta["depth_far_m"])
    data = samples(taps, ids, default)
    with tempfile.TemporaryDirectory() as tmp:
        source, output = Path(tmp) / "samples.npy", Path(tmp) / "output.npy"
        np.save(source, data)
        subprocess.run([executable, folder, source, output], check=True)
        observations, actions, targets = np.split(np.load(output), [6612, 6641], axis=1)

    session = ort.InferenceSession(str(model), providers=["CPUExecutionProvider"])
    max_error = 0.
    for i, row in enumerate(data):
        reset, held = row[:2]
        w, x, y, z = row[5:9]
        gravity = np.array([2*(w*y-x*z), -2*(w*x+y*z), 2*(x*x+y*y)-1], np.float32)
        body = (gravity, row[9:12], row[12 + ids] - default, row[41 + ids])
        metric = row[70:]
        image = np.where((metric >= near) & (metric <= far), (metric-near)/(far-near), 1.)
        if reset:
            previous = np.zeros(29, np.float32)
            history = [(*body, previous)] * 5
            frames = [image] * (max(taps)+1)
        for _ in range(int(held)):
            history.append((*history[-1][:4], previous))
            frames.append(frames[-1])
        history.append((*body, previous))
        frames.append(image)
        expected = np.concatenate([row[2:5], *(np.concatenate(term) for term in zip(*history[-5:])),
                                   *(frames[-1-tap] for tap in taps)])
        np.testing.assert_allclose(observations[i], expected, rtol=0, atol=2e-6, err_msg=f"obs step {i}")
        # Compare ONNX on exactly the same input. Feed back the action actually
        # applied by C++ so numerical differences cannot accumulate across steps.
        action = session.run(["actions"], {"obs": observations[i:i+1].copy()})[0][0]
        np.testing.assert_allclose(actions[i], action, atol=2e-5, rtol=1e-4, err_msg=f"act step {i}")
        np.testing.assert_allclose(targets[i, ids], default + actions[i], rtol=0, atol=1e-6)
        previous = actions[i]
        max_error = max(max_error, float(np.abs(actions[i] - action).max()))
    print(f"PASS Stage 4A {len(data)} steps, 6612D input, 29D actions, SDK targets, max error {max_error:.3g}")


if __name__ == "__main__":
    compare(sys.argv[1], Path(sys.argv[2]))
