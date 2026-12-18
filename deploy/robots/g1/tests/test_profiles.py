"""Check real CLI resolution without opening a viewer or starting DDS."""
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest

import yaml

G1 = Path(__file__).resolve().parents[1]
ROOT = G1.parents[2]
CONFIG = G1 / "config"
CTRL = G1 / "build/g1_ctrl"
LAUNCHER = ROOT / "g1"
SIM = ROOT / "mujoco/simulate"


def effective(path):
    output = subprocess.check_output([CTRL, "-n", "lo", "-c", path, "--dump-config"],
                                     cwd=G1, text=True)
    return yaml.safe_load(output)


def preview(name, *opts):
    # There is also a simulator config.yaml in this directory.
    output = subprocess.check_output([LAUNCHER, "-c", name, "--dry-run", *opts],
                                     cwd=SIM, text=True)
    return [shlex.split(line) for line in output.splitlines()]


class Profiles(unittest.TestCase):
    def test_flat(self):
        sim, ctrl = preview("config.yaml")
        self.assertEqual(ctrl, [str(CTRL), "-n", "lo", "-c", str(CONFIG / "config.yaml")])
        self.assertEqual(Path(sim[sim.index("-s") + 1]).name, "scene_29dof.xml")
        self.assertNotIn("--depth-config", sim)
        self.assertNotIn("--require-depth", sim)
        self.assertEqual(effective("config.yaml")["FSM"]["_"]["Velocity"]["id"], 3)

    def test_climb_versions(self):
        for name, version, delay in [
            ("config_climb.yaml", "v2", 0),
            ("config_climb_depth_ppo_30000.yaml", "depth_ppo_30000", 20),
            ("config_climb_v0.yaml", "v0", 0),
            ("config_climb_v1.yaml", "v1", 0),
        ]:
            with self.subTest(name=name):
                sim, ctrl = preview(name)
                fsm = effective(ctrl[-1])["FSM"]
                self.assertEqual(list(fsm["_"]), ["Passive", "FixStand", "Velocity", "Recovery", "Climb"])
                self.assertEqual(fsm["FixStand"]["transitions"]["Climb"]["keyboard"], "3")
                policy = G1 / fsm["Climb"]["policy_dir"]
                self.assertEqual(policy.name, version)
                self.assertIn("--require-depth", sim)
                self.assertEqual(int(sim[sim.index("--depth-delay-ms") + 1]), delay)
                if version in ("v0", "v1"):
                    self.assertNotIn("--depth-config", sim)
                    self.assertTrue(sim[sim.index("-s") + 1].endswith("/climb/scene_climb.xml"))
                else:
                    self.assertEqual(Path(sim[sim.index("--depth-config") + 1]), policy / "params/deploy.yaml")
                    self.assertTrue(sim[sim.index("-s") + 1].endswith("/climb/scene_climb_v2.xml"))

    def test_old_name_and_override(self):
        old = "config_climb_depth_ppo_24000.yaml"
        new = "config_climb_depth_ppo_30000.yaml"
        self.assertEqual(effective(old), effective(new))
        root = CONFIG / "policy/climb"
        self.assertTrue((root / "depth_ppo_24000").samefile(root / "depth_ppo_30000"))
        sim, _ = preview(old, "--depth-delay-ms", "0")
        self.assertEqual(sim[sim.index("--depth-delay-ms") + 1], "0")

    def test_inheritance(self):
        with tempfile.TemporaryDirectory() as directory:
            parent = Path(directory) / "parent.yaml"
            child = Path(directory) / "child.yaml"
            parent.write_text(f"extends: {CONFIG / 'config_climb.yaml'}\nsimulation: {{depth_delay_ms: 20}}\n")
            child.write_text("extends: parent.yaml\nFSM: {FixStand: {ts: [0, 1, 2]}}\n")
            result = effective(child)
            self.assertEqual(result["simulation"]["depth_delay_ms"], 20)
            self.assertEqual(result["FSM"]["FixStand"]["ts"], [0, 1, 2])
            parent.write_text("extends: child.yaml\n")
            error = subprocess.run([CTRL, "--dump-config", "-c", child], capture_output=True, text=True)
            self.assertNotEqual(error.returncode, 0)
            self.assertIn("cycle", error.stderr)

    def test_incompatible_scene(self):
        result = subprocess.run([SIM / "build/unitree_mujoco", "--check", "--require-depth",
                                 "-s", "scene_29dof.xml"], capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("climb_depth", result.stderr)


if __name__ == "__main__":
    unittest.main()
