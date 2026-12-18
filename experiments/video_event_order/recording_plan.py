"""Freeze manually selected recording splits before inference."""

import json
from collections import Counter
from pathlib import Path

from evaluations.records import identifier, number, read_json
from video_baseline import LABELS, dataset

SPLITS = ("development", "validation")
GROUPS = ("site", "camera", "source", "sha256")


def load_plan(path):
    plan = read_json(path.read_bytes())
    required = {
        *SPLITS,
        "min_cameras",
        "min_clips_per_label",
        "min_accuracy_gain",
        "min_miss_reduction",
        "timeout_seconds",
    }
    if required - plan.keys() or plan.keys() - (required | {"worker_python"}):
        raise ValueError(
            f"Plan fields must be {sorted(required)} with optional worker_python"
        )
    for key in ("min_cameras", "min_clips_per_label", "timeout_seconds"):
        if type(plan[key]) is not int or plan[key] < 1:
            raise ValueError(f"{key} must be a positive integer")
    if plan["min_cameras"] < 2:
        raise ValueError("Set min_cameras to at least two for camera uncertainty")
    for key in ("min_accuracy_gain", "min_miss_reduction"):
        if number(plan[key], positive=True) > 1:
            raise ValueError(f"{key} must be a fraction")
    for name in SPLITS:
        plan[name] = str((path.parent / identifier(plan[name])).resolve())
    default_python = Path(__file__).parent / "../diffing-toolkit/.venv/bin/python"
    worker = (
        path.parent / identifier(plan["worker_python"])
        if "worker_python" in plan
        else default_python
    )
    # Keep the virtual-environment path. Resolving its executable symlink changes imports.
    plan["worker_python"] = str(worker.absolute())
    return plan


def preflight(plan, *, include_paths=False):
    inventories = {}
    coverage = {}
    paths = {}
    for name in SPLITS:
        root = Path(plan[name])
        if not (root / "manifest.json").is_file():
            raise ValueError(
                f"Missing real recording manifest at {root / 'manifest.json'}"
            )
        mode, clips = dataset(root)
        if mode != "development":
            raise ValueError(f"{name} must use recorded camera footage")
        rows = inventories[name] = [fields for _, fields in clips]
        if include_paths:
            paths[name] = clips
        for row in rows:
            for key in GROUPS:
                identifier(row.get(key))
        # The evaluator resamples cameras. A single site cannot contribute multiple
        # nominally independent cameras to the same statistical comparison.
        cameras = {row["camera"] for row in rows}
        sites = {row["site"] for row in rows}
        if len({(r["camera"], r["site"]) for r in rows}) != len(cameras) or len(
            cameras
        ) != len(sites):
            raise ValueError(f"{name} needs one stable camera ID per independent site")
        if len(cameras) < plan["min_cameras"]:
            raise ValueError(
                f"{name} has {len(cameras)} cameras, below the planned minimum"
            )
        counts = Counter(row["label"] for row in rows)
        if any(counts[label] < plan["min_clips_per_label"] for label in LABELS):
            raise ValueError(
                f"{name} class coverage {dict(counts)} is below the planned minimum"
            )
        coverage[name] = {
            "classes": dict(counts),
            "cameras": len(cameras),
            "sources": len({r["source"] for r in rows}),
            "by_condition": {
                key: {
                    label: dict(
                        Counter(
                            r.get(key, "unrecorded")
                            for r in rows
                            if r["label"] == label
                        )
                    )
                    for label in LABELS
                }
                for key in ("environment", "lighting", "weather")
            },
        }
    for key in GROUPS:
        development = {r[key] for r in inventories["development"]}
        if any(row[key] in development for row in inventories["validation"]):
            raise ValueError(f"Development and validation overlap by {key}")
    result = {"inventories": inventories, "coverage": coverage}
    if include_paths:
        result["clips"] = paths
    return result


def write_json(path, data):
    """Publish a whole report or status update at once."""
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temp.replace(path)
