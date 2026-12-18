"""Paired classification on integer labels. Invalid predictions occupy the final column."""

import numpy as np


def summarize(y, pred, labels, target):
    k = len(labels)
    counts = np.bincount(y * (k + 1) + pred, minlength=k * (k + 1)).reshape(k, k + 1)
    classes = {}
    for i, label in enumerate(labels):
        hits = int(counts[i, i])
        n = int(counts[i].sum())
        calls = int(counts[:, i].sum())
        classes[label] = {
            "support": n,
            "precision": hits / calls if calls else None,
            "recall": hits / n if n else None,
            "f1": 2 * hits / (n + calls) if n + calls else None,
        }
    correct = int(counts.trace())
    positives = classes[labels[target]]["support"]
    tp = int(counts[target, target])
    fp = int(counts[:, target].sum()) - tp
    negatives = len(y) - positives
    complete = all(c["support"] for c in classes.values())
    return {
        "correct": correct,
        "total": len(y),
        "accuracy": correct / len(y),
        "per_class": classes,
        "balanced_accuracy": sum(c["recall"] for c in classes.values()) / k
        if complete
        else None,
        "macro_f1": sum(c["f1"] for c in classes.values()) / k if complete else None,
        "false_alerts": fp,
        "false_alert_rate": fp / negatives if negatives else None,
        "missed": positives - tp,
        "miss_rate": (positives - tp) / positives if positives else None,
        "invalid": int(counts[:, -1].sum()),
        "truth_by_prediction": {
            name: dict(zip((*labels, "invalid"), row))
            for name, row in zip(labels, counts.tolist())
        },
    }


def differences(y, candidate, reference, target):
    gain = (candidate == y).astype(np.int8) - (reference == y)
    pos = y == target
    avoided = (reference == target).astype(np.int8) - (candidate == target)
    return gain, gain * pos, avoided * ~pos


def compare(deltas, positives):
    gain, misses, false = deltas
    negatives = len(gain) - positives
    return {
        "fixed": int(np.count_nonzero(gain > 0)),
        "broken": int(np.count_nonzero(gain < 0)),
        "net": int(gain.sum()),
        "accuracy_gain": float(gain.mean()),
        "miss_rate_reduction": float(misses.sum() / positives) if positives else None,
        "false_alert_rate_reduction": float(false.sum() / negatives)
        if negatives
        else None,
    }
