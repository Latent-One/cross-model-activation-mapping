"""Evidence-based recommendation only. Never deploy, train, or open new test data."""

import hashlib
import re
from dataclasses import asdict, dataclass

import numpy as np

from . import capability, causality, economics, repeatability
from .records import identifier, number, read_json


@dataclass(frozen=True)
class Policy:
    min_accuracy_gain: float
    min_miss_reduction: float
    max_false_alert_rate: float
    max_p95_seconds: float
    max_usd_per_extra_correct: float
    max_joules_per_clip: float
    min_clips_per_second: float
    concurrency: int
    min_cameras: int
    min_clips: int
    max_disagreement: float
    norm_tolerance: float

    def __post_init__(self):
        for value in asdict(self).values():
            number(value)
        for value in (self.concurrency, self.min_cameras, self.min_clips):
            if type(value) != int or value < 1:
                raise ValueError("Counts must be positive integers")
        if self.min_cameras < 2 or self.min_clips < self.min_cameras:
            raise ValueError("Need at least two cameras and one clip per camera")
        if (
            max(
                self.min_accuracy_gain,
                self.min_miss_reduction,
                self.max_false_alert_rate,
                self.max_disagreement,
                self.norm_tolerance,
            )
            > 1
            or self.norm_tolerance >= 1
        ):
            raise ValueError("Expected fractional rates")

    @classmethod
    def load(cls, raw):
        return cls(**read_json(raw)), hashlib.sha256(raw).hexdigest()


def review(
    run, policy=None, policy_hash=None, priors=None, *, diagnostic_norm_tolerance=0.01
):
    scores = {
        a: capability.summarize(run.y, p, run.labels, run.target)
        for a, p in run.pred.items()
    }
    comparisons = {}
    repeat = {}
    for ref in run.arms[1:] if run.baseline else [run.reference]:
        diff = capability.differences(
            run.y, run.pred[run.candidate], run.pred[ref], run.target
        )
        comparisons[ref] = capability.compare(diff, int((run.y == run.target).sum()))
        if ref == run.reference:
            repeat = repeatability.assess(run, diff)
    if np.all(run.repeated >= 0):
        repeat["disagreement"] = float(np.mean(run.repeated != run.pred[run.candidate]))
    cause = causality.assess(
        run, policy.norm_tolerance if policy else diagnostic_norm_tolerance
    )
    cost = economics.assess(run, scores)
    out = {
        "sha256": run.digest,
        "experiment": run.identity,
        "checked_manifests": run.manifests,
        "mode": run.mode,
        "candidate": run.candidate,
        "reference": run.reference,
        "capability": {"arms": scores, "versus": comparisons},
        "causality": cause,
        "economics": cost,
        "repeatability": repeat,
        "failed": [],
        "missing": [],
    }
    missing, failed = out["missing"], out["failed"]
    if run.baseline:
        missing.append("Single-model baseline has no donor intervention")
        return out
    if run.mode != "held_out":
        missing.append("Diagnostic data only")
        return out
    for key in ("patch_sha256", "protocol_sha256"):
        if not re.fullmatch("[a-f0-9]{64}", run.identity.get(key) or ""):
            missing.append(f"Missing {key}")
    for key in ("model", "revision", "donor", "donor_revision", "device"):
        if not run.identity.get(key):
            missing.append(f"Missing {key}")
        else:
            identifier(run.identity[key])
    if not run.manifests or not all(
        re.fullmatch("[a-f0-9]{64}", m) for m in run.manifests
    ):
        missing.append("Missing prior split checks")
    elif not priors or set(run.manifests) != set(priors):
        missing.append("Supply the matching prior inventories")
    else:
        for prior in priors.values():
            for key in ("sha256", "source", "camera", "site"):
                if key == "site" and (key not in prior or key not in run.groups):
                    missing.append("Need site IDs in held-out and prior inventories")
                    continue
                if not prior[key].isdisjoint(
                    run.ids if key == "sha256" else run.groups[key]
                ):
                    missing.append(
                        f"Prior split overlap by {key} invalidates held-out evidence"
                    )
    if not policy or not policy_hash or run.identity["policy_sha256"] != policy_hash:
        missing.append("Need the exact prespecified policy file")
    if missing:
        return out
    if (
        run.n < policy.min_clips
        or len(repeat["camera"]) < policy.min_cameras
        or len(repeat["site"]) < policy.min_cameras
        or scores[run.candidate]["balanced_accuracy"] is None
    ):
        missing.append("Insufficient clips, cameras or label coverage")
        return out

    missing.extend(cause["missing"])
    failed.extend(cause["failed"])
    gain = comparisons[run.reference]
    for key, minimum in zip(
        repeatability.METRICS, (policy.min_accuracy_gain, policy.min_miss_reduction, 0)
    ):
        interval = repeat["site_bootstrap_95"][key]
        if gain[key] < minimum or (
            key != "false_alert_rate_reduction" and gain[key] <= 0
        ):
            failed.append(f"{key} did not meet the improvement target")
        elif (
            not interval
            or interval[0] < minimum
            or (key != "false_alert_rate_reduction" and interval[0] <= 0)
        ):
            missing.append(f"Inconclusive site interval for {key}")
    if scores["patched"]["invalid"] > scores["clean"]["invalid"]:
        failed.append("More invalid answers")
    if scores["patched"]["false_alert_rate"] > policy.max_false_alert_rate:
        failed.append("False alert budget exceeded")

    for key in ("camera", "environment", "lighting", "weather"):
        if key not in repeat or len(repeat[key]) < 2:
            missing.append(f"Need multiple {key} groups")
        elif any(v["net"] < 0 for v in repeat[key].values()):
            failed.append(f"Accuracy regressed in a {key} group")
        elif sum(v["net"] > 0 for v in repeat[key].values()) < 2:
            missing.append(f"Need gains in multiple {key} groups")
    if "disagreement" not in repeat:
        missing.append("Missing matched repeat predictions")
    elif repeat["disagreement"] > policy.max_disagreement:
        failed.append("Repeated inference is unstable")

    patch = cost["arms"]["patched"]
    for key, limit in (
        ("warm_p95_seconds", policy.max_p95_seconds),
        ("joules", policy.max_joules_per_clip * run.n),
    ):
        if patch.get(key) is None:
            missing.append(f"Need measured {key}")
        elif patch[key] > limit:
            failed.append(f"{key} budget exceeded")
    if patch.get("concurrency") != policy.concurrency:
        missing.append("Need throughput at the requested concurrency")
    elif patch["clips_per_second"] < policy.min_clips_per_second:
        failed.append("Throughput below budget")
    for ref in ("clean", "donor", "simple"):
        versus = cost["versus"].get(ref)
        if not versus or versus["delta_cost_usd"] is None:
            missing.append(f"Missing cost comparison with {ref}")
        elif versus["additional_correct"] <= 0:
            if versus["delta_cost_usd"] >= 0:
                failed.append(f"{ref} is at least as accurate at equal or lower cost")
            elif ref == "simple":
                failed.append("No accuracy improvement over simpler alternative")
        elif versus["cost_usd_per_extra_correct"] > policy.max_usd_per_extra_correct:
            failed.append(f"Marginal cost exceeds budget versus {ref}")
    return out


def evaluate(
    runs, policy=None, policy_hash=None, priors=None, *, diagnostic_norm_tolerance=0.01
):
    if not runs:
        raise ValueError("Need at least one run")
    reviews = [
        review(
            r,
            policy,
            policy_hash,
            priors,
            diagnostic_norm_tolerance=diagnostic_norm_tolerance,
        )
        for r in runs
    ]
    issues = repeatability.replication(runs)
    status = "eligible"
    if issues or any(r["missing"] for r in reviews):
        status = "inconclusive"
    if any(r["failed"] for r in reviews):
        status = "reject"
    return {
        "decision": status,
        "replication_issues": issues,
        "policy_sha256": policy_hash,
        "policy": asdict(policy) if policy else None,
        "runs": reviews,
    }
