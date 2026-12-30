"""Pure XML/layout checks, no MuJoCo installation required."""
import json
import math
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET

import yaml

G1 = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(G1 / "tools"))
from stage4a_course import generate_course


class Stage4ACourse(unittest.TestCase):
    def test_course(self):
        sim = yaml.safe_load((G1 / "config/config_climb_stage4a_7000.yaml").read_text())["simulation"]
        with tempfile.TemporaryDirectory() as temp:
            template = Path(shutil.copy(G1.parents[2] / "mujoco/scenes/g1" / sim["scene"], temp))
            cfg = sim["course"]
            scene, layout = generate_course(template, cfg, 42)
            self.assertNotIn("23", scene.name)
            data = scene.read_bytes(), layout.read_bytes()
            generate_course(template, cfg, 42)
            self.assertEqual(data, (scene.read_bytes(), layout.read_bytes()))
            geoms = ET.parse(scene).findall("worldbody/geom[@type='box']")
            self.assertEqual(len(geoms), 10)
            boxes = json.loads(layout.read_text())["boxes"]
            self.assertEqual(len(boxes), 10)
            end = 0.
            for i, (geom, box) in enumerate(zip(geoms, boxes)):
                x, y, z = map(float, geom.get("pos").split())
                w, qx, qy, qz = map(float, geom.get("quat").split())
                self.assertEqual((y, qx, qy), (0, 0, 0))
                theta = 2 * math.atan2(qz, w)
                self.assertAlmostEqual(math.degrees(theta), box["yaw_deg"])
                self.assertLessEqual(abs(math.degrees(theta)), 10)
                a, b, c = map(float, geom.get("size").split())
                self.assertIn(2*a, cfg["lengths"])
                self.assertIn(2*b, cfg["widths"])
                self.assertAlmostEqual(z+c, box["height"])
                self.assertTrue(.47 <= z+c <= .66)
                self.assertEqual((geom.get("priority"), geom.get("group")), ("1", "2"))
                self.assertEqual(float(geom.get("friction").split()[0]), box["friction"])
                radius = abs(a * math.cos(theta)) + abs(b * math.sin(theta))
                gap = x - radius - end
                self.assertAlmostEqual(gap, box["gap_before"])
                if i:
                    self.assertTrue(2.5 <= gap <= 3.5)
                else:
                    self.assertAlmostEqual(gap, 2.5)
                end = x + radius
            generate_course(template, dict(cfg, size_mode="uniform"), 9, 3)
            self.assertEqual(len(ET.parse(scene).findall("worldbody/geom[@type='box']")), 3)


if __name__ == "__main__":
    unittest.main()
