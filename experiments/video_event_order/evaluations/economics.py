"""Descriptive end-to-end costs. Do not estimate money or energy from token counts."""

import numpy as np

from .records import number


def costs(run, arm):
    values = run.values[arm]
    result = {}
    for key in ("joules", "cost_usd", "input_tokens", "output_tokens"):
        result[key] = float(values[key].sum()) if key in values else None
    peak = values.get("peak_allocated_bytes")
    result["peak_allocated_bytes"] = int(peak.max()) if peak is not None else None
    seconds = values.get("seconds")
    if seconds is not None:
        result["seconds"] = float(seconds.sum())
        result["first_seconds"] = float(seconds[run.first])
        if run.n > 1:
            latency = np.delete(seconds + run.decode, run.first)
            result["warm_p50_seconds"], result["warm_p95_seconds"] = np.percentile(
                latency, [50, 95]
            ).tolist()
    measured = run.load.get(arm)
    if measured is not None:
        elapsed = number(measured["wall_seconds"], positive=True)
        completed = measured["completed"]
        concurrency = measured["concurrency"]
        if (
            type(completed) != int
            or completed != run.n
            or type(concurrency) != int
            or concurrency < 1
        ):
            raise ValueError(
                "Load test must cover the whole run at a declared concurrency"
            )
        result.update(concurrency=concurrency, clips_per_second=completed / elapsed)
    return result


def assess(run, scores):
    totals = {a: costs(run, a) for a in run.arms}
    current = totals[run.candidate]
    comparisons = {}
    for name in (run.reference,) if run.baseline else ("clean", "donor", "simple"):
        if name not in totals:
            continue
        extra = scores[run.candidate]["correct"] - scores[name]["correct"]
        entry = comparisons[name] = {"additional_correct": extra}
        for key in ("cost_usd", "joules", "seconds"):
            a, b = current.get(key), totals[name].get(key)
            delta = a - b if a is not None and b is not None else None
            entry["delta_" + key] = delta
            entry[key + "_per_extra_correct"] = (
                delta / extra if delta is not None and extra > 0 else None
            )
    return {"arms": totals, "versus": comparisons}
