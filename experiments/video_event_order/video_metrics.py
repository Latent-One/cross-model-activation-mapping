"""Clip-level parcel metrics. All comparisons reuse the same labeled clips."""

import numpy as np

from evaluations import capability, repeatability
from evaluations.records import BASELINE as ARMS
from evaluations.records import VIDEO_LABELS as LABELS

SEED = repeatability.SEED
RESAMPLES = repeatability.RESAMPLES

CODES = {name: i for i, name in enumerate((*LABELS, "invalid"))}
TARGET = CODES["pickup"]


def encode(rows, arm=None):
    return np.fromiter(
        (CODES[r[arm]["prediction"] if arm else r["label"]] for r in rows),
        dtype=np.int32,
        count=len(rows),
    )


def summary(y, pred):
    scores = capability.summarize(y, pred, LABELS, TARGET)
    scores["false_pickup_alerts"] = scores.pop("false_alerts")
    scores["false_pickup_rate"] = scores.pop("false_alert_rate")
    scores["missed_pickups"] = scores.pop("missed")
    return scores


def summarize(rows, arm):
    return summary(encode(rows), encode(rows, arm))


def timing(rows, arm):
    first, *warm = [r[arm]["seconds"] for r in rows]
    combined = [r["decode_seconds"] + r[arm]["seconds"] for r in rows[1:]]
    return {
        "seconds": first + sum(warm),
        "first_seconds": first,
        "warm_n": len(warm),
        "warm_p50_seconds": float(np.median(warm)),
        "warm_p95_seconds": float(np.percentile(warm, 95)),
        "warm_with_decode_p95_seconds": float(np.percentile(combined, 95)),
        "peak_allocated_bytes": max(r[arm]["peak_allocated_bytes"] for r in rows),
        "input_tokens": sum(r[arm]["input_tokens"] for r in rows),
        "output_tokens": sum(r[arm]["output_tokens"] for r in rows),
    }


def comparison(y, full, reference, cameras):
    delta = capability.differences(y, full, reference, TARGET)
    positive = y == TARGET
    out = capability.compare(delta, int(positive.sum()))
    out["false_pickup_rate_reduction"] = out.pop("false_alert_rate_reduction")
    if cameras is not None:
        names, data = repeatability.aggregate(cameras, positive, delta)
        ci = repeatability.intervals(data)
        ci["false_pickup_rate_reduction"] = ci.pop("false_alert_rate_reduction")
        out.update(cameras=len(names), camera_bootstrap_95=ci)
    return out


def paired(rows, reference, camera_groups=False):
    cameras = [r["camera"] for r in rows] if camera_groups else None
    return comparison(
        encode(rows), encode(rows, "full"), encode(rows, reference), cameras
    )


def report(rows, mode, *, arms=ARMS):
    y = encode(rows)
    predictions = {arm: encode(rows, arm) for arm in arms}
    cameras = [r["camera"] for r in rows] if mode == "held_out" else None
    results = {
        arm: {**summary(y, pred), **timing(rows, arm)}
        for arm, pred in predictions.items()
    }
    comparisons = {
        f"full_vs_{arm}": comparison(y, predictions["full"], predictions[arm], cameras)
        for arm in arms[1:]
    }
    if mode == "synthetic":
        scenes = {r["scene"] for r in rows}
        for arm in arms:
            results[arm]["both_directions_correct"] = sum(
                all(
                    r[arm]["prediction"] == r["label"]
                    for r in rows
                    if r["scene"] == scene and r["label"] != "neither"
                )
                for scene in scenes
            )
            results[arm]["direction_pairs"] = len(scenes)
    return {"results": results, "comparisons": comparisons}
