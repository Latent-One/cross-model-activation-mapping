"""Compare a recipient and donor on the same chronological inputs."""

from evaluations import capability, economics, repeatability
from evaluations.records import read

RECIPIENT = ("Qwen/Qwen3-VL-4B-Instruct", "ebb281ec70b05090aa6165b016eac8ec08e71b17")
DONOR = ("Qwen/Qwen3-VL-8B-Instruct", "0c351dd01ed87e9c1b53cbc748cba10e6187ff3b")
INTERNVL = ("OpenGVLab/InternVL3_5-8B-HF", "741a7d03020411e666c6109218ab71e08151ef86")
DONORS = {"qwen": DONOR, "internvl": INTERNVL}


def assess(recipient_path, donor_path, inventory, plan, split):
    recipient, donor = read(recipient_path), read(donor_path)
    expected_mode = "held_out" if split == "validation" else "development"
    for run, model in ((recipient, RECIPIENT), (donor, DONOR)):
        if not run.baseline or run.arms != ("full",) or run.mode != expected_mode:
            raise ValueError("Expected single-model evidence from the scheduled split")
        if (run.identity["model"], run.identity["revision"]) != model:
            raise ValueError("Unexpected model or revision")
        if run.ids != [r["sha256"] for r in inventory]:
            raise ValueError("Evidence does not match the frozen recordings")
        if [run.labels[i] for i in run.y] != [r["label"] for r in inventory]:
            raise ValueError("Ground truth changed")
        for key in ("source", "camera"):
            if run.groups.get(key) != [r[key] for r in inventory]:
                raise ValueError(f"{key} assignments changed")
    if recipient.identity["prompt"] != donor.identity["prompt"]:
        raise ValueError("Prompts differ")
    if recipient.full_inputs != donor.full_inputs:
        raise ValueError("Evaluated frames, timestamps or spatial grids differ")
    donor_pred = donor.pred["full"]
    recipient_pred = recipient.pred["full"]
    truth = recipient.y
    target = recipient.target
    positive = truth == target

    differences = capability.differences(truth, donor_pred, recipient_pred, target)
    comparison = capability.compare(differences, int(positive.sum()))
    camera_ids, counts = repeatability.aggregate(
        recipient.groups["camera"], positive, differences
    )
    confidence = repeatability.intervals(counts)
    bars = {
        "accuracy_gain": plan["min_accuracy_gain"],
        "miss_rate_reduction": plan["min_miss_reduction"],
        "false_alert_rate_reduction": 0,
    }
    point_pass = all(comparison[key] >= value for key, value in bars.items())
    # On validation, require uncertainty estimates for accuracy and miss rate.
    # The false alert margin here is a descriptive check, not noninferiority evidence.
    bounds_pass = all(
        confidence[key] and confidence[key][0] >= bars[key]
        for key in ("accuracy_gain", "miss_rate_reduction")
    )
    decision = "below_target"
    if point_pass:
        decision = (
            "advance"
            if split == "development"
            else ("gap_observed" if bounds_pass else "inconclusive")
        )

    return {
        "split": split,
        "decision": decision,
        "metrics": {
            "recipient": capability.summarize(
                truth, recipient_pred, recipient.labels, target
            ),
            "donor": capability.summarize(truth, donor_pred, donor.labels, target),
        },
        "comparison": comparison,
        "camera_bootstrap_95": confidence,
        "per_camera": repeatability.slices(camera_ids, counts),
        "inference": {
            "recipient": economics.costs(recipient, "full"),
            "donor": economics.costs(donor, "full"),
        },
        "donor_correct_recipient_miss": [
            observation
            for observation, label, a, b in zip(
                recipient.ids, truth, donor_pred, recipient_pred
            )
            if a == label and b != label
        ],
        "evidence_sha256": {"recipient": recipient.digest, "donor": donor.digest},
    }
