"""Keep matched predictions and all observations from a camera together."""

import numpy as np

SEED = 1729
RESAMPLES = 5000
METRICS = ("accuracy_gain", "miss_rate_reduction", "false_alert_rate_reduction")


def aggregate(groups, positive, deltas):
    # One dense integer per observation, then only six totals per group.
    # Keep the original evaluator's first-occurrence order. Sorting names would
    # reassign every seeded resample to different cameras.
    lookup = dict.fromkeys(groups)
    indices = {name: i for i, name in enumerate(lookup)}
    names = list(indices)
    ids = np.fromiter(
        map(indices.__getitem__, groups), dtype=np.intp, count=len(groups)
    )
    counts = np.bincount(ids)
    pos = np.bincount(ids, weights=positive, minlength=len(names))
    sums = [np.bincount(ids, weights=v, minlength=len(names)) for v in deltas]
    return names, np.column_stack((*sums, counts, pos, counts - pos)).astype(np.int64)


def intervals(data):
    result = dict.fromkeys(METRICS)
    n = len(data)
    if n < 2:
        return result
    # Limit temporary gathers to about 2 MiB, independent of the clip count.
    batch_size = min(256, max(1, 32768 // n))
    rng = np.random.default_rng(SEED)
    samples = np.empty((RESAMPLES, 6), dtype=np.int64)
    for start in range(0, RESAMPLES, batch_size):
        batch = samples[start : start + batch_size]
        ids = rng.integers(n, size=(len(batch), n))
        batch[:] = data[ids].sum(axis=1)
    for i, key in enumerate(METRICS):
        denom = samples[:, i + 3]
        if np.all(denom):
            values = samples[:, i] / denom
            if np.ptp(values) > 0:
                result[key] = np.percentile(values, [2.5, 97.5]).tolist()
    return result


def slices(names, data):
    return {
        str(name): {
            "total": n,
            "positive": pos,
            "negative": neg,
            "net": g,
            "accuracy_gain": g / n,
            "miss_rate_reduction": m / pos if pos else None,
            "false_alert_rate_reduction": f / neg if neg else None,
        }
        for name, (g, m, f, n, pos, neg) in zip(names, data.tolist())
    }


def assess(run, deltas):
    out = {}
    for key, groups in run.groups.items():
        if key == "source":
            continue  # Recording IDs serve overlap checks only.
        names, data = aggregate(groups, run.y == run.target, deltas)
        out[key] = slices(names, data)
        if key == "camera":
            out["worst_camera"] = str(names[np.argmin(data[:, 0] / data[:, 3])])
            if run.mode == "held_out" and "site" not in run.groups:
                out["camera_bootstrap_95"] = intervals(data)
        if key == "site" and run.mode == "held_out":
            out["site_bootstrap_95"] = intervals(data)
    return out


def replication(runs):
    reference = runs[0]
    seen = {key: set() for key in ("sha256", "source", "camera", "site")}
    issues = []
    if len(runs) < 2:
        issues.append("Need a second independent held-out run")
    for run in runs:
        if run.mode != "held_out":
            issues.append("Only held-out camera runs qualify")
        if run.identity != reference.identity:
            issues.append("The frozen experiment changed across runs")
        for key, prior in seen.items():
            values = run.ids if key == "sha256" else run.groups.get(key, ())
            if prior.intersection(values):
                issues.append(f"Repeated {key} across runs")
            prior.update(values)
    return list(dict.fromkeys(issues))
