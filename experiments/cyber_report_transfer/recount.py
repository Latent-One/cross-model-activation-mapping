"""Recount the Zero-Cool-Mini to Qwen3-0.6B cyber-report transfer.

Run from the repo root:

    python experiments/cyber_report_transfer/recount.py

The script only reads results/cyber_report_transfer. A question is correct when
the gold option's score is strictly above every other option in both the
original option order and the reordered option order. Report-level intervals
use the same resample as eidos/metrics.py: 5,000 draws, seed 1729, reports as
the groups. The script exits if a printed count disagrees with the stored
report files.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "results" / "cyber_report_transfer"
ARMS = (
    "full",
    "bare",
    "native",
    "donor",
    "paired",
    "answer_only",
    "mean",
    "shuffled_101",
    "shuffled_211",
    "random_101",
    "random_211",
)


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def panel(records: list[dict]) -> tuple[list[str], dict[str, np.ndarray]]:
    groups = []
    hits = {name: [] for name in ARMS}
    for row in records:
        groups.append(row["report"])
        for name in ARMS:
            gaps = []
            for view_name in ("original", "reordered"):
                view = row[view_name]
                scores = np.array(view["scores"][name], dtype=float)
                gold = view["gold"]
                if scores.ndim != 1 or not 0 <= gold < len(scores) or not np.isfinite(scores).all():
                    raise ValueError(f"Bad score row {row.get('qid')}")
                gaps.append(float(scores[gold] - np.delete(scores, gold).max()))
            hits[name].append(min(gaps) > 0)
            for arm, norm in view["norms"].items():
                if not np.isfinite(norm) or norm <= 0:
                    raise ValueError(f"Invalid edit norm {row.get('qid')} {arm}")
    return groups, {name: np.array(values) for name, values in hits.items()}


def compare(groups: list[str], hits: dict[str, np.ndarray], selected: str = "paired") -> dict:
    keys, idx = np.unique(groups, return_inverse=True)
    idx = idx.ravel()
    counts = np.bincount(idx)
    out = {
        "n": len(groups),
        "groups": len(keys),
        "correct": {name: int(values.sum()) for name, values in hits.items()},
        "selected": selected,
        "vs": {},
    }
    for name, base in hits.items():
        if name == selected:
            continue
        delta = hits[selected].astype(int) - base.astype(int)
        totals = np.bincount(idx, weights=delta)
        rng = np.random.default_rng(1729)
        draws = []
        for _ in range(50):
            sample = rng.integers(len(keys), size=(100, len(keys)))
            draws.extend(totals[sample].sum(1) / counts[sample].sum(1))
        out["vs"][name] = {
            "fixed": int((delta > 0).sum()),
            "broken": int((delta < 0).sum()),
            "net": int(delta.sum()),
            "interval_95": np.quantile(draws, [0.025, 0.975]).tolist(),
        }
    return out


def load_records(directory: Path) -> list[dict]:
    records = []
    for path in sorted(directory.glob("*.json")):
        row = load_json(path)
        row["qid"] = row.get("qid") or path.stem
        records.append(row)
    if not records:
        raise ValueError(f"No records in {directory}")
    return records


def expect_panel(got: dict, stored: dict, label: str) -> None:
    if got["n"] != stored["n"] or got["groups"] != stored["groups"]:
        raise SystemExit(f"{label} size {got['n']}/{got['groups']} != {stored['n']}/{stored['groups']}")
    if got["correct"] != stored["correct"]:
        raise SystemExit(f"{label} correct\n got {got['correct']}\n stored {stored['correct']}")
    for name, row in stored["vs"].items():
        have = got["vs"][name]
        if [have["fixed"], have["broken"], have["net"]] != [row["fixed"], row["broken"], row["net"]]:
            raise SystemExit(f"{label} vs {name} counts {have} != {row}")
        if not np.allclose(have["interval_95"], row["interval_95"], rtol=0, atol=0):
            raise SystemExit(f"{label} vs {name} interval {have['interval_95']} != {row['interval_95']}")


def publisher_counts(records: list[dict], hits: dict[str, np.ndarray], cohorts: list[dict]) -> dict:
    source = {row["qid"]: row["source"] for row in cohorts}
    report = {row["qid"]: row["report"] for row in cohorts}
    for row in records:
        if report[row["qid"]] != row["report"]:
            raise SystemExit(f"cohort report mismatch {row['qid']}")
    totals: dict[str, dict] = {}
    for i, row in enumerate(records):
        bucket = totals.setdefault(source[row["qid"]], {"n": 0, "correct": {name: 0 for name in ARMS}})
        bucket["n"] += 1
        for name in ARMS:
            bucket["correct"][name] += int(hits[name][i])
    return totals


def show(title: str, panel_row: dict) -> None:
    correct = panel_row["correct"]
    print(f"\n{title} | {panel_row['n']} questions in {panel_row['groups']} reports")
    print("  ".join(f"{name} {correct[name]}/{panel_row['n']}" for name in ARMS))
    for name in ("full", "bare", "native", "donor", "answer_only", "mean", "shuffled_101", "shuffled_211", "random_101", "random_211"):
        row = panel_row["vs"][name]
        lo, hi = row["interval_95"]
        print(
            f"  paired vs {name:<14} +{row['fixed']} fixed  -{row['broken']} broken"
            f"  net {row['net']:+d}  95% [{lo:+.4f}, {hi:+.4f}]"
        )


def recovery(hits: dict[str, np.ndarray]) -> dict:
    donor_only = hits["donor"] & ~hits["full"]
    native_opportunities = hits["full"] & ~hits["bare"]
    return {
        "donor_only": int(donor_only.sum()),
        "paired_recovered": int((donor_only & hits["paired"]).sum()),
        "answer_only_recovered": int((donor_only & hits["answer_only"]).sum()),
        "native_opportunities": int(native_opportunities.sum()),
        "paired_native_recovered": int((native_opportunities & hits["paired"]).sum()),
        "paired_correct_donor_wrong": int((hits["paired"] & ~hits["donor"]).sum()),
        "native_matches_full": bool(np.array_equal(hits["native"], hits["full"])),
    }


def main() -> None:
    held_report = load_json(DATA / "heldout" / "report.json")
    if held_report["plan"] != sha256(DATA / "heldout" / "plan.json"):
        raise SystemExit("Held-out plan hash does not match report.json")
    plan = load_json(DATA / "heldout" / "plan.json")
    excluded = Counter(plan["excluded"].values())
    expected_excluded = Counter({
        "source PDF unavailable": 16,
        "donor beyond context limit": 2,
        "ambiguous after rotation": 4,
        "no frozen sixth-letter control": 3,
    })
    if excluded != expected_excluded:
        raise SystemExit(f"Exclusion counts {excluded} != {expected_excluded}")

    cohorts = load_json(DATA / "cohorts.json")
    panels = {}
    for name, folder in (("external", "external"), ("crowdstrike", "crowdstrike")):
        records = load_records(DATA / "heldout" / folder / "test")
        if [row["qid"] for row in records] != sorted(row["qid"] for row in cohorts[name]):
            # identity, not order: the stored report does not depend on file order
            got_ids = {row["qid"] for row in records}
            want_ids = {row["qid"] for row in cohorts[name]}
            if got_ids != want_ids:
                raise SystemExit(f"{name} question ids do not match cohorts.json")
        groups, hits = panel(records)
        got = compare(groups, hits)
        stored = held_report["panels"][name]
        expect_panel(got, stored, name)
        if not np.array_equal(hits["native"], hits["full"]):
            raise SystemExit(f"{name} native hits differ from full")
        stats = recovery(hits)
        if stats["paired_correct_donor_wrong"] != stored["paired_correct_donor_wrong"]:
            raise SystemExit(f"{name} paired-correct donor-wrong mismatch")
        if stats["donor_only"] != stored["donor_only"]:
            raise SystemExit(f"{name} donor_only mismatch")
        if stats["paired_recovered"] != stored["donor_only_recovered"]["paired"]:
            raise SystemExit(f"{name} paired recovery mismatch")
        if stats["answer_only_recovered"] != stored["donor_only_recovered"]["answer_only"]:
            raise SystemExit(f"{name} answer_only recovery mismatch")
        by_source = publisher_counts(records, hits, cohorts[name])
        for source, row in stored["per_publisher"].items():
            if source not in by_source or by_source[source]["n"] != row["n"] or by_source[source]["correct"] != row["correct"]:
                raise SystemExit(f"{name} publisher {source} mismatch\n {by_source.get(source)}\n {row}")
        panels[name] = (got, stats, by_source)
        show(name, got)
        print(
            f"  donor-only {stats['donor_only']},"
            f" paired recovered {stats['paired_recovered']},"
            f" answer_only recovered {stats['answer_only_recovered']},"
            f" paired correct while donor wrong {stats['paired_correct_donor_wrong']}"
        )
        print(f"  decision {stored['decision']}: {stored['reasons']}")

    validation = load_records(DATA / "fit" / "validation")
    if {row["qid"] for row in validation} != {row["qid"] for row in cohorts["validation"]}:
        raise SystemExit("Validation ids do not match cohorts.json")
    groups, hits = panel(validation)
    got = compare(groups, hits)
    stored = load_json(DATA / "fit" / "report.json")
    expect_panel(got, stored, "validation")
    show("validation", got)
    print(f"  decision {stored['decision']}: {stored['reasons']}")
    print(f"  letter_support {stored['letter_support']} paired_rank {stored['paired_rank']}")
    if stored["test_scored"]:
        raise SystemExit("Fit report says the test was scored; this file is the validation freeze")
    if stored["frozen"] != sha256(DATA / "fit" / "frozen.json"):
        raise SystemExit(
            f"frozen sha {sha256(DATA / 'fit' / 'frozen.json')} != {stored['frozen']}"
        )

    frozen = load_json(DATA / "fit" / "frozen.json")
    maps_sha = sha256(DATA / "fit" / "maps.npz")
    if frozen["maps"] != maps_sha:
        raise SystemExit(f"maps sha {maps_sha} != {frozen['maps']}")
    maps = np.load(DATA / "fit" / "maps.npz")
    rank = int(maps["paired_rank"])
    rows = int(maps["paired_rows"])
    scale = float(maps["paired_scale"])
    counts = maps["counts"].astype(int).tolist()
    if [rank, rows] != [stored["paired_rank"], 106] or counts != stored["letter_support"]:
        raise SystemExit(f"map rank/rows/counts {[rank, rows, counts]} disagree with the fit report")
    if sum(counts) != rows:
        raise SystemExit("letter_support does not cover every fit row")
    print(
        f"\nmap paired rows {rows} rank {rank} scale {scale:.6f}"
        f" letter_support {counts} sha256 {maps_sha}"
    )
    print(f"held-out plan sha256 {held_report['plan']}")
    print(f"excluded {dict(excluded)}")
    fit_reports = Counter(row["report"] for row in cohorts["fit"])
    validation_reports = Counter(row["report"] for row in cohorts["validation"])
    print(f"fit reports {dict(fit_reports)}")
    print(f"validation reports {dict(validation_reports)}")
    if sum(fit_reports.values()) != 53 or sum(validation_reports.values()) != 53:
        raise SystemExit("Fit or validation cohort is not 53")
    if set(Counter(row["source"] for row in cohorts["fit"])) != {"CrowdStrike"}:
        raise SystemExit("Fit cohort is not all CrowdStrike")
    if set(Counter(row["source"] for row in cohorts["validation"])) != {"CrowdStrike"}:
        raise SystemExit("Validation cohort is not all CrowdStrike")
    print("recount ok")


if __name__ == "__main__":
    try:
        main()
    except BrokenPipeError:
        sys.exit(0)
