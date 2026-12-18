"""Fit a centered ridge map between the two models' order contrasts."""

import numpy as np

RIDGE_FRACTION = 0.1
GAIN = 0.25
SEEDS = (101, 211)
NORM_TOLERANCE = 0.05


def fit(donor, recipient):
    """Return factors for mean_y + (x - mean_x) @ X.T @ dual."""
    x, y = (
        np.array(donor, dtype=np.float64, copy=True),
        np.array(recipient, dtype=np.float64, copy=True),
    )
    if x.ndim != 2 or y.ndim != 2 or len(x) != len(y) or len(x) < 2:
        raise ValueError("Expected matched two-dimensional fit rows")
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError("Nonfinite fit activations")
    x_mean, y_mean = x.mean(axis=0), y.mean(axis=0)
    x -= x_mean
    y -= y_mean
    kernel = x @ x.T
    penalty = float(RIDGE_FRACTION * np.trace(kernel) / len(x))
    if penalty <= 0:
        raise ValueError("Donor fit contrasts have no variation")
    kernel.flat[:: len(x) + 1] += penalty
    return x_mean, y_mean, x, np.linalg.solve(kernel, y)


def predict(donor, factors):
    x_mean, y_mean, x, dual = factors
    return (GAIN * (y_mean + ((donor - x_mean) @ x.T) @ dual)).astype(np.float32)


def shuffled_assignments(n):
    if n < 3:
        raise ValueError("Need three examples for two distinct donor derangements")
    # Seeded cycles guarantee no clip is paired with itself.
    ids = np.arange(n)
    orders = {}
    for seed in SEEDS:
        rng = np.random.default_rng(seed)
        for _ in range(32):
            cycle = rng.permutation(n)
            assignment = ids.copy()
            assignment[cycle] = np.roll(cycle, 1)
            if all(not np.array_equal(old, assignment) for old in orders.values()):
                orders[seed] = assignment
                break
        else:
            raise ValueError("Could not produce distinct donor controls")
    return orders


def rescale(vector, norm):
    length = float(np.linalg.norm(vector))
    if length <= 0 or not np.isfinite(length) or not np.isfinite(norm):
        raise ValueError("Control has no finite direction")
    return (vector * (norm / length)).astype(np.float32)


def finding(result, plan, donor_pickups):
    """Judge this single transfer test independently of product release."""
    cause = result["causality"]
    gain = result["capability"]["versus"]["clean"]
    bounds = result["repeatability"].get("site_bootstrap_95") or {}
    bars = {
        "accuracy_gain": plan["min_accuracy_gain"],
        "miss_rate_reduction": plan["min_miss_reduction"],
    }
    unmet = [
        key for key, bar in bars.items() if gain[key] is not None and gain[key] < bar
    ]
    uncertain = [
        key for key, bar in bars.items() if not bounds.get(key) or bounds[key][0] < bar
    ]
    if gain["false_alert_rate_reduction"] is None:
        uncertain.append("No non-pickup clips for the false alert comparison")
    elif gain["false_alert_rate_reduction"] < 0:
        unmet.append("False pickup alerts increased")
    scores = result["capability"]["arms"]
    if scores["patched"]["invalid"] > scores["clean"]["invalid"]:
        unmet.append("Invalid answers increased")
    for arm, control in cause["controls"].items():
        if (
            "max_relative_norm_error" not in control
            or control["max_relative_norm_error"] > NORM_TOLERANCE
        ):
            continue
        reduction = control["miss_rate_reduction"]
        if reduction is not None and reduction <= 0:
            unmet.append(f"Patch did not miss fewer pickups than {arm}")
        else:
            interval = control.get("grouped_miss_rate_reduction_95")
            if not interval or interval[0] <= 0:
                uncertain.append(f"Pickup advantage over {arm} is uncertain")
    if donor_pickups["eligible"] == 0:
        uncertain.append("8B got no pickups right that clean 4B missed")
    elif donor_pickups["rescued"] == 0:
        unmet.append("The edit recovered none of the pickups that only 8B got right")
    unmet.extend(cause["failed"])
    uncertain.extend(cause["missing"])
    decision = (
        "not_demonstrated"
        if unmet
        else "inconclusive"
        if uncertain
        else "supported_on_holdout"
    )
    return {"decision": decision, "unmet": unmet, "uncertain": uncertain}
