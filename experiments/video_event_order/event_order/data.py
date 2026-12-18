"""Generate paired clips with identical frame content and counterbalanced choices."""

from pathlib import Path

import cv2
import numpy as np

from recording_plan import write_json
from video_baseline import FRAMES

SEED = 8419
QUESTION = "Which object moved first?"
OBJECTS = ("circle", "square", "triangle", "diamond", "star", "hexagon")
COUNTS = {"fit": 80, "validation": 24, "test": 48}
PALETTE = ((242, 214, 97), (97, 204, 231), (248, 137, 152), (160, 223, 146))
# The leading and trailing frame are static and identical in either order.
PERMUTATION = [0, *range(8, 15), *range(1, 8), 15]


def make_manifest(root):
    rng = np.random.default_rng(SEED)
    scenes = []
    for split, count in COUNTS.items():
        for index in range(count):
            objects = rng.choice(OBJECTS, 2, replace=False).tolist()
            colors = rng.choice(len(PALETTE), 2, replace=False).tolist()
            scenes.append(dict(
                id=f"{split}-{index:03d}", split=split, objects=objects, colors=colors,
                positions=[[int(rng.integers(82, 106)), int(rng.integers(82, 142))],
                           [int(rng.integers(214, 238)), int(rng.integers(82, 142))]],
                background=rng.integers(18, 65, 3).tolist(),
                axes=rng.integers(0, 2, 2).tolist(),
                sign=rng.choice([-1, 1], 2).tolist(),
                # Relative onset within each slot varies independently of order.
                timing=rng.integers(0, 3, 2).tolist(),
                foreground_first=int(rng.integers(0, 2)),
            ))
    write_json(root / "manifest.json", scenes)
    return scenes


def motion(delay):
    return (0, 0, 30, 49, 30, 0, 0) if delay == 1 else (
        (0, 30, 49, 30, 0, 0, 0) if delay == 0 else (0, 0, 0, 30, 49, 30, 0)
    )


def draw(scene, moving=None, offset=0):
    frame = np.full((224, 320, 3), scene["background"], dtype=np.uint8)
    for i, shape in enumerate(scene["objects"]):
        center = np.array(scene["positions"][i])
        if i == moving:
            center[scene["axes"][i]] += scene["sign"][i] * offset
        color = PALETTE[scene["colors"][i]]
        if shape == "circle":
            cv2.circle(frame, tuple(center), 26, color, -1, cv2.LINE_AA)
        elif shape == "square":
            cv2.rectangle(frame, tuple(center - 24), tuple(center + 24), color, -1)
        else:
            count = dict(triangle=3, diamond=4, star=10, hexagon=6)[shape]
            angles = np.arange(count) * (2 * np.pi / count) - np.pi / 2
            radius = np.where(np.arange(count) % 2, 12, 29) if shape == "star" else 29
            points = center + np.column_stack((np.cos(angles), np.sin(angles))) * (
                radius[:, None] if shape == "star" else radius
            )
            cv2.fillPoly(frame, [points.round().astype(np.int32)], color, cv2.LINE_AA)
    return frame


def videos(scene):
    static = draw(scene)
    first = scene["foreground_first"]
    frames = np.stack([
        static, *(draw(scene, first, x) for x in motion(scene["timing"][first])),
        *(draw(scene, 1-first, x) for x in motion(scene["timing"][1-first])), static,
    ])
    return frames, frames[PERMUTATION]


def metadata():
    return dict(total_num_frames=FRAMES, fps=4, frames_indices=list(range(FRAMES)))


def prompt(scene, layout):
    a, b = scene["objects"][::(-1 if layout else 1)]
    return f"Watch the video. A. The {a}. B. The {b}. {QUESTION} Reply with A or B."


def truth(scene, order, layout):
    return scene["foreground_first"] ^ order ^ layout


def timing_targets(scene, order):
    first = scene["foreground_first"] ^ order
    return [(scene["timing"][i] + 2 + 7 * (i != first)) / FRAMES for i in range(2)]


def write_previews(root, scene):
    root = Path(root)
    for i, frames in enumerate(videos(scene)):
        path = root / f"preview-order-{i}.mp4"
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 4, (320, 224))
        if not writer.isOpened():
            raise RuntimeError(f"Could not open video writer: {path}")
        try:
            for frame in frames:
                writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
        finally:
            writer.release()
        if not path.is_file() or not path.stat().st_size:
            raise RuntimeError(f"No preview video written: {path}")
