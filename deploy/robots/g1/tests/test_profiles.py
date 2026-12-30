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

    def test_depth_delay_override(self):
        sim, _ = preview("config_climb_depth_ppo_30000.yaml", "--depth-delay-ms", "0")
        self.assertEqual(sim[sim.index("--depth-delay-ms") + 1], "0")
        self.assertNotIn("--depth-mode", sim)

    def test_stage4a(self):
        profile = "config_climb_stage4a_7000.yaml"
        fixed = ("--course-seed", "42", "--box-count", "4")
        sim, ctrl = preview(profile, *fixed)
        self.assertEqual(effective(ctrl[-1])["FSM"]["Climb"]["policy_dir"], "config/policy/climb/stage4a_7000")
        self.assertIn("--require-depth", sim)
        self.assertIn("--depth-config", sim)
        self.assertEqual(sim[sim.index("--depth-mode")+1], "play")
        layout = Path(sim[sim.index("-s")+1]).with_suffix(".json")
        original = layout.read_bytes()
        noisy, = preview(profile, "sim", *fixed, "--depth-noise", "on", "--depth-seed", "7")
        self.assertEqual(noisy[noisy.index("--depth-noise")+1], "on")
        self.assertEqual(noisy[noisy.index("--depth-seed")+1], "7")
        self.assertEqual(layout.read_bytes(), original)
        train, = preview(profile, "sim", *fixed, "--depth-mode", "train", "--depth-seed", "7")
        self.assertEqual(train[train.index("--depth-mode")+1], "train")
        self.assertEqual(preview(profile, "ctrl"), [ctrl])
        self.assertEqual(layout.read_bytes(), original)

    def test_observation_noise(self):
        profile = "config_climb_stage4a_7000.yaml"
        terrain = ("--course-seed", "42")
        sim, _ = preview(profile, *terrain)
        layout = Path(sim[sim.index("-s")+1]).with_suffix(".json")
        expected = layout.read_bytes()
        for mode in ("off", "depth", "proprio", "full"):
            opts = ("--obs-noise", mode, "--noise-seed", "7")
            sim, ctrl = preview(profile, *terrain, *opts)
            self.assertEqual(preview(profile, "sim", *terrain, *opts), [sim])
            self.assertEqual(preview(profile, "ctrl", *opts), [ctrl])
            for cmd in (sim, ctrl):
                self.assertEqual(cmd[cmd.index("--obs-noise")+1], mode)
                self.assertEqual(cmd[cmd.index("--noise-seed")+1], "7")
                self.assertEqual(Path(cmd[cmd.index("--noise-config")+1]), SIM / "observation_noise.yaml")
                self.assertNotIn("--depth-mode", cmd)
                self.assertNotIn("--depth-noise", cmd)
            subprocess.run([*ctrl, "--dump-config"], check=True, stdout=subprocess.DEVNULL)
            self.assertEqual(layout.read_bytes(), expected)
        for mode in ("depth", "full"):
            report = subprocess.check_output([LAUNCHER, "check", "-c", profile, *terrain,
                                              "--obs-noise", mode], text=True)
            self.assertIn(f"Observation noise={mode} seed=7", report)
            self.assertIn("captures=31 ", report)
            settings = [line for line in report.splitlines() if line.startswith("Depth train:")]
            self.assertTrue(any("far_noise_std_m=" in line for line in settings))
            if mode == "depth":
                depth_settings = settings
            else:
                self.assertEqual(settings, depth_settings)

    def test_depth_modes(self):
        for profile, mode in [("config_climb_depth_ppo_30000.yaml", "clean"),
                              ("config_climb_v0.yaml", "play"), ("config_climb_v1.yaml", "clean")]:
            with self.subTest(profile=profile, mode=mode):
                sim, ctrl = preview(profile, "--depth-mode", mode)
                self.assertEqual(sim[sim.index("--depth-mode") + 1], mode)
                self.assertNotIn("--depth-delay-ms", sim)
                self.assertNotIn("--depth-seed", sim)
                self.assertNotIn("--depth-mode", ctrl)
        for seed in ("0", "4294967295"):
            sim, = preview("config_climb_depth_ppo_30000.yaml", "sim",
                           "--depth-mode", "train", "--depth-seed", seed)
            self.assertEqual(sim[sim.index("--depth-seed") + 1], seed)
            self.assertNotIn("--depth-delay-ms", sim)
        sim, ctrl = preview("config_climb.yaml", "--depth-mode", "train")
        self.assertEqual(sim[sim.index("--depth-mode") + 1], "train")
        self.assertTrue(0 <= int(sim[sim.index("--depth-seed") + 1]) < 2**32)
        self.assertNotIn("--depth-seed", ctrl)

    def test_depth_preflight(self):
        command = [LAUNCHER, "check", "-c", "config_climb_depth_ppo_30000.yaml"]

        def check(*opts):
            output = subprocess.check_output([*command, *opts], cwd=SIM, text=True)
            return "\n".join(line for line in output.splitlines() if line.startswith("Depth "))

        default = check()
        self.assertIn("Depth mode = play", default)
        self.assertIn("delay = 20 ms", default)
        clean = check("--depth-mode", "clean")
        self.assertIn("delay = 0 ms", clean)
        self.assertIn("no image noise", clean)
        args = ("--depth-mode", "train", "--depth-seed", "42")
        train = check(*args)
        self.assertIn("Depth mode = train", train)
        self.assertIn("seed=42 ", train)
        self.assertIn("captures=31 ", train)
        self.assertEqual(check(*args), train)

    def test_depth_yaml_overrides(self):
        with tempfile.TemporaryDirectory() as directory:
            profile = Path(directory) / "train.yaml"
            profile.write_text(f"extends: {CONFIG / 'config_climb_depth_ppo_30000.yaml'}\n"
                               "simulation: {depth_mode: train, depth_seed: 123}\n")
            sim, _ = preview(profile)
            self.assertEqual(sim[sim.index("--depth-mode") + 1], "train")
            self.assertEqual(sim[sim.index("--depth-seed") + 1], "123")
            self.assertNotIn("--depth-delay-ms", sim)
            sim, _ = preview(profile, "--depth-seed", "0")
            self.assertEqual(sim[sim.index("--depth-seed") + 1], "0")
            sim, _ = preview(profile, "--depth-mode", "play")
            self.assertEqual(sim[sim.index("--depth-mode") + 1], "play")
            self.assertNotIn("--depth-seed", sim)
            sim, _ = preview(profile, "--depth-delay-ms", "0")
            self.assertNotIn("--depth-mode", sim)
            self.assertNotIn("--depth-seed", sim)
            self.assertEqual(sim[sim.index("--depth-delay-ms") + 1], "0")

    def test_invalid_depth_options(self):
        modern = "config_climb.yaml"
        for profile, args, message in [
            ("config.yaml", ["--depth-mode", "clean"], "没有深度策略"),
            ("config_climb_v1.yaml", ["--depth-mode", "train"], "单帧"),
            (modern, ["ctrl", "--depth-mode", "play"], "只用于"),
            (modern, ["--depth-mode", "train", "--depth-delay-ms", "0"], "--depth-delay-ms"),
            (modern, ["--depth-seed", "42"], "只适用于 train"),
            (modern, ["--depth-mode", "clean", "--depth-seed", "0"], "只适用于 train"),
            (modern, ["--depth-mode", "train", "--depth-seed", "-1"], "4294967295"),
            (modern, ["--depth-mode", "train", "--depth-seed", "4294967296"], "4294967295"),
            (modern, ["--depth-mode", "play", "--depth-noise", "on"], "Stage 4A"),
            (modern, ["--obs-noise", "full"], "6612D"),
            (modern, ["--obs-noise", "off", "--depth-noise", "off"], "--depth-"),
            (modern, ["--noise-seed", "7"], "--obs-noise"),
            (modern, ["--obs-noise", "depth", "--noise-seed", "-1"], "4294967295"),
            ("config_climb_stage4a_7000.yaml", ["--depth-mode", "clean", "--depth-noise", "on"], "play"),
            ("config_climb_stage4a_7000.yaml", ["--depth-seed", "7"], "带噪 play"),
        ]:
            with self.subTest(profile=profile, args=args):
                result = subprocess.run([LAUNCHER, "-c", profile, "--dry-run", *args],
                                        capture_output=True, text=True)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(message, result.stderr)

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
