"""Generate a fixed, replayable Stage 4A course beside its MJCF template."""
import json
import math
import random
import xml.etree.ElementTree as ET


def sample_course(cfg, seed, count=None):
    rng = random.Random(seed)
    count = cfg["box_count"] if count is None else count
    if count < 1:
        raise ValueError("box count must be positive")
    mode = cfg["size_mode"]
    if mode not in ("nodes", "uniform"):
        raise ValueError("course.size_mode must be nodes or uniform")

    def axis(values, vary):
        if not vary:
            return values[0]
        return rng.choice(values[1:]) if mode == "nodes" else rng.uniform(min(values), max(values))

    low, high = cfg["height"]
    band = (high - low) * cfg["edge_fraction"]
    boxes = []
    previous_end = 0.
    for i in range(count):
        shape = rng.choices(range(4), cfg["size_probabilities"])[0]
        length = axis(cfg["lengths"], shape in (1, 3))
        width = axis(cfg["widths"], shape in (2, 3))
        group = rng.choices(range(4), cfg["height_probabilities"])[0]
        if group == 0:
            height = cfg["reference_height"]
        else:
            height = rng.uniform(*((low, high), (low, low + band), (high - band, high))[group - 1])
        yaw = rng.uniform(*cfg["yaw_deg"])
        theta = math.radians(yaw)
        radius = (abs(math.cos(theta)) * length + abs(math.sin(theta)) * width) / 2
        gap = cfg["start_distance"] if i == 0 else rng.uniform(*cfg["gap"])
        center_x = previous_end + gap + radius
        previous_end = center_x + radius
        boxes.append(dict(index=i+1, center=[center_x, 0., height - .375], length=length,
                          width=width, height=height, yaw_deg=yaw, friction=rng.uniform(*cfg["friction"]),
                          gap_before=gap))
    return dict(seed=seed, size_mode=mode, boxes=boxes)


def generate_course(template, cfg, seed, count=None):
    course = sample_course(cfg, seed, count)
    tree = ET.parse(template)
    world = tree.find("worldbody")
    for box in course["boxes"]:
        half = math.radians(box["yaw_deg"]) / 2
        # Higher priority makes the box's sliding friction effective even below the foot's mu.
        ET.SubElement(world, "geom", name=f"stage4a_box_{box['index']:02d}", type="box", group="2",
                      pos=" ".join(map(str, box["center"])), quat=f"{math.cos(half)} 0 0 {math.sin(half)}",
                      size=f"{box['length']/2} {box['width']/2} 0.375", rgba="0.42 0.44 0.48 1",
                      priority="1", condim="3", friction=f"{box['friction']} 0.005 0.0001")
    # The SDK bridge infers 23DoF from the scene filename. Never put a seed in it.
    scene = template.with_name("scene_climb_stage4a_course.xml")
    layout = scene.with_suffix(".json")
    tree.write(scene, encoding="utf-8", xml_declaration=True)
    layout.write_text(json.dumps(course, indent=2) + "\n", encoding="utf-8")
    return scene, layout
