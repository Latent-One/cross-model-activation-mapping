"""Recount the World Heritage runs by meaning as well as by format.

The run files grade a reply as right only when it begins with an accepted country name
(after dropping a leading "the city of", "the town of" or "the municipality of"; see
harness/audit_platos_key_scoring.py). So " the country of Iran." counts as wrong.

This script adds a looser count: a reply is right when an accepted country name appears
anywhere in its first line (case-insensitive substring match). It reads two frozen run
files, prints both counts for each set of 96 sites, and lists which answers each fix
broke or repaired under the looser count. It changes no files.

Usage, from the repository root:
    python analysis/count_by_meaning.py
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ESTIMATORS = ROOT / "results" / "lre_residual_map_estimators_run2.jsonl"
WORDINGS = ROOT / "results" / "lre_residual_map_target_variants_run2.jsonl"


def load(path):
    with open(path) as handle:
        return [json.loads(line) for line in handle]


def first_line(text):
    return text.strip().split("\n")[0]


def first_line_right(text, answers):
    line = first_line(text).lower()
    return any(answer.lower() in line for answer in answers)


def setup_results(records, cohort, arm):
    for record in records:
        if record["kind"] == "clean" and arm == "clean" and record["cohort"] == cohort:
            return record["results"]
        if record["kind"] == "arm" and record.get("arm") == arm and record["cohort"] == cohort:
            return record["results"]
    raise KeyError((cohort, arm))


def report(name, records, cohort, sites, setups):
    donor = next(r for r in records if r["kind"] == "donor")[cohort]
    assert len(donor) == len(sites)
    print(f"\n{name} ({len(sites)} sites)")
    print(f"  {'Setup':<38}{'Starts with country':>20}{'Country in first line':>24}")
    rows = {}
    for label, arm in [("Qwen3-1.7B alone", "clean")] + setups:
        results = setup_results(records, cohort, arm)
        assert len(results) == len(sites)
        strict = sum(bool(r["correct"]) for r in results)
        loose = [first_line_right(r["text"], s["answers"]) for r, s in zip(results, sites)]
        rows[label] = (results, loose)
        print(f"  {label:<38}{strict:>20}{sum(loose):>24}")
    donor_strict = sum(bool(r["correct"]) for r in donor)
    donor_loose = [first_line_right(r["text"], s["answers"]) for r, s in zip(donor, sites)]
    print(f"  {'Qwen3-8B alone':<38}{donor_strict:>20}{sum(donor_loose):>24}")

    _, alone = rows["Qwen3-1.7B alone"]
    for label, _ in setups:
        _, loose = rows[label]
        broke = [i for i in range(len(sites)) if alone[i] and not loose[i]]
        fixed = [i for i in range(len(sites)) if loose[i] and not alone[i]]
        known = sum(donor_loose[i] for i in broke)
        print(f"  {label}: repaired {len(fixed)}, broke {len(broke)} "
              f"(Qwen3-8B had the right country on {known} of the {len(broke)} it broke)")
    return rows, donor


def main():
    estimators = load(ESTIMATORS)
    manifest = estimators[0]
    setups = [("8B's fix (full Procrustes map)", "legacy_full_procrustes"),
              ("Single fix (shared mean)", "shared_mean")]
    report("First set: development cohort", estimators, "development", manifest["development"], setups)
    rows, donor = report("Second set: fresh cohort", estimators, "test", manifest["fresh"], setups)

    sites = manifest["fresh"]
    alone_results, alone = rows["Qwen3-1.7B alone"]
    fix_results, fix = rows[setups[0][0]]
    _, single = rows[setups[1][0]]
    print("\n  Answers the 8B's fix broke on the second set (first line of each reply, cut at 60 characters):")
    for i in (i for i in range(len(sites)) if alone[i] and not fix[i]):
        print(f"  - {sites[i]['subject']}: alone {first_line(alone_results[i]['text'])[:60]!r}"
              f" -> fix {first_line(fix_results[i]['text'])[:60]!r}"
              f" | 8B {first_line(donor[i]['text'])[:60]!r} | Single fix also broke it: {not single[i]}")

    wordings = load(WORDINGS)
    setups = [("8B's fix, rebuilt from up to 4 wordings", "multi_template_map"),
              ("Single fix, rebuilt from up to 4 wordings", "multi_mean"),
              ("8B's fix from 1 wording", "single_rewrite_map"),
              ("Shuffled map, seed 101", "multi_shuffle_101"),
              ("Shuffled map, seed 211", "multi_shuffle_211"),
              ("Shuffled map, seed 307", "multi_shuffle_307")]
    report("Third set: fresh cohort, rebuilt fixes", wordings, "test", wordings[0]["fresh"], setups)


if __name__ == "__main__":
    main()
