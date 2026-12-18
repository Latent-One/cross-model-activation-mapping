"""Read the clip log once. Keep numeric columns and group IDs, discard raw payloads."""

import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np

VIDEO_LABELS = ("delivery", "pickup", "neither")
BASELINE = ("full", "endpoints", "shuffled")
GROUPS = ("camera", "source", "site", "environment", "lighting", "weather")


def number(value, *, positive=False):
    if (
        type(value) not in (int, float)
        or not math.isfinite(value)
        or value < 0
        or (positive and not value)
    ):
        raise ValueError(f"Invalid measurement {value!r}")
    return value


def identifier(value):
    if not isinstance(value, str) or not value.strip() or value.strip() != value:
        raise ValueError("Expected a nonempty identifier")
    return value


def unique_object(pairs):
    data = dict(pairs)
    if len(data) != len(pairs):
        raise ValueError("Repeated JSON key")
    return data


def read_json(line):
    return json.loads(line, object_pairs_hook=unique_object)


class Run:
    def __init__(self, header):
        schema = header["schema"]
        self.baseline = schema == 2
        if schema not in (2, 3) or header["kind"] != "start":
            raise ValueError("Expected schema 2 baseline or schema 3 patch run")
        self.mode = header["mode"]
        if self.mode not in ("synthetic", "development", "held_out"):
            raise ValueError("Unknown evaluation mode")
        self.identity = {
            key: header.get(key)
            for key in (
                "schema",
                "model",
                "revision",
                "prompt",
                "donor",
                "donor_revision",
                "patch_sha256",
                "labels",
                "target",
                "arms",
                "protocol_sha256",
                "policy_sha256",
                "device",
                "concurrency",
            )
        }
        if not isinstance(header["arms"], list) or (
            not self.baseline and not isinstance(header["labels"], list)
        ):
            raise ValueError("Expected arm and label lists")
        self.labels = VIDEO_LABELS if self.baseline else tuple(header["labels"])
        self.codes = {identifier(v): i for i, v in enumerate(self.labels)}
        if (
            len(self.codes) != len(self.labels)
            or len(self.codes) < 2
            or "invalid" in self.codes
        ):
            raise ValueError("Expected at least two unique labels excluding invalid")
        self.target = self.codes["pickup" if self.baseline else header["target"]]
        self.codes["invalid"] = len(self.labels)
        self.arms = tuple(identifier(a) for a in header["arms"])
        if len(set(self.arms)) != len(self.arms) or not self.arms:
            raise ValueError("Missing or repeated arm")
        if self.baseline and self.arms not in (BASELINE, ("full",)):
            raise ValueError("Unexpected baseline arms")
        self.candidate = "full" if self.baseline else "patched"
        self.reference = "endpoints" if self.baseline else "clean"
        if self.baseline and self.arms == ("full",):
            self.reference = None
        if self.candidate not in self.arms or (
            self.reference is not None and self.reference not in self.arms
        ):
            raise ValueError("Missing candidate or reference")
        if not self.baseline:
            for name in self.arms:
                if name not in {
                    "patched",
                    "clean",
                    "donor",
                    "simple",
                    "mean",
                } and not re.fullmatch(r"(shuffled|random)_(0|[1-9][0-9]*)", name):
                    raise ValueError(f"Unknown patch arm {name}")
        self.manifests = header.get("checked_manifests", [])
        if not isinstance(self.manifests, list):
            raise TypeError("Expected a list of prior inventory hashes")
        self.inventory = header["inventory"]
        self.n = len(self.inventory)
        if self.n != header["clips"] or not self.n:
            raise ValueError("Empty or mismatched inventory")
        self.ids = [identifier(r["sha256"]) for r in self.inventory]
        if any(not re.fullmatch("[a-f0-9]{64}", value) for value in self.ids):
            raise ValueError("Invalid observation hash")
        self.index = {v: i for i, v in enumerate(self.ids)}
        if len(self.index) != self.n:
            raise ValueError("Duplicate observation")
        self.groups = {}
        for key in GROUPS:
            if any(key in r for r in self.inventory):
                self.groups[key] = [identifier(r[key]) for r in self.inventory]
        if self.mode == "held_out" and (
            not {"source", "camera"} <= self.groups.keys()
            or any("scene" in r for r in self.inventory)
        ):
            raise ValueError(
                "Held-out data needs camera and source for every recording"
            )
        self.y = np.array(
            [self.codes[r["label"]] for r in self.inventory], dtype=np.int32
        )
        if np.any(self.y == len(self.labels)):
            raise ValueError("Invalid ground truth")
        self.pred = {a: np.empty(self.n, dtype=np.int32) for a in self.arms}
        self.full_inputs = [None] * self.n if self.arms == ("full",) else None
        self.first = None
        self.repeated = np.full(self.n, -1, dtype=np.int32)
        self.decode = np.empty(self.n)
        self.values = {a: {} for a in self.arms}
        self.pairing = {
            a: np.empty(self.n, dtype=np.intp)
            for a in self.arms
            if a.startswith("shuffled_") or a == "patched"
        }
        self.seen = np.zeros(self.n, dtype=bool)
        self.load = header.get("load", {})

    def add(self, row):
        if any(
            isinstance(item, dict) and "prediction" in item and name not in self.pred
            for name, item in row.items()
        ):
            raise ValueError("Undeclared prediction arm")
        i = self.index[row["sha256"]]
        if self.seen[i] or any(row.get(k) != v for k, v in self.inventory[i].items()):
            raise ValueError("Repeated clip or mismatch with frozen inventory")
        self.seen[i] = True
        if self.full_inputs is not None:
            arm = row["full"]
            self.full_inputs[i] = (
                row["metadata"]["fps"],
                arm["source_indices"],
                arm["timestamp_indices"],
                arm["grid"],
            )
        if self.first is None:
            self.first = i
        if "repeat_prediction" in row[self.candidate]:
            self.repeated[i] = self.codes[row[self.candidate]["repeat_prediction"]]
        self.decode[i] = number(row["decode_seconds"])
        for arm in self.arms:
            item = row[arm]
            self.pred[arm][i] = self.codes[item["prediction"]]
            if self.baseline or "raw" in item:
                answer = item["raw"].strip().lower().removesuffix(".")
                if item["prediction"] != (
                    answer if answer in self.labels else "invalid"
                ):
                    raise ValueError("Prediction differs from raw answer")
            if arm in self.pairing:
                self.pairing[arm][i] = self.index.get(item.get("donor_id"), -1)
            columns = self.values[arm]
            for key in (
                "seconds",
                "peak_allocated_bytes",
                "input_tokens",
                "output_tokens",
                "joules",
                "cost_usd",
                "edit_norm",
            ):
                if key not in item:
                    continue
                if key not in columns:
                    columns[key] = np.full(self.n, np.nan)
                columns[key][i] = number(
                    item[key], positive=key in ("seconds", "joules")
                )

    def finish(self):
        if not self.seen.all():
            raise ValueError("Missing observations")
        for columns in self.values.values():
            for key in list(columns):
                if np.isnan(columns[key]).any():
                    del columns[key]  # Never extrapolate partial measurements.
        del self.inventory, self.index, self.seen


def read(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        line = f.readline()
        digest.update(line)
        run = Run(read_json(line))
        done = False
        for line in f:
            digest.update(line)
            row = read_json(line)
            if done:
                raise ValueError("Unexpected record after complete")
            if row["kind"] == "clip":
                run.add(row)
            elif row["kind"] == "complete":
                done = True
            elif row["kind"] != "loaded":
                raise ValueError("Unknown record kind")
        if not done:
            raise ValueError("Incomplete run")
    run.finish()
    run.digest = digest.hexdigest()
    return run


def prior_inventory(raw):
    """Build a reusable overlap index from a frozen development inventory."""
    items = read_json(raw)
    if not isinstance(items, list) or not items:
        raise ValueError("Expected a nonempty inventory array")
    result = {
        key: {identifier(item[key]) for item in items}
        for key in ("sha256", "camera", "source")
    }
    if any("site" in item for item in items):
        result["site"] = {identifier(item["site"]) for item in items}
    if any(not re.fullmatch("[a-f0-9]{64}", h) for h in result["sha256"]):
        raise ValueError("Invalid prior observation hash")
    return result
