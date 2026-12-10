"""Compare the original and expanded Procrustes fits on one fresh cohort."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import torch

from test_platos_key_lre_direction import REFERENCE_SHA256, digest, prepare_replay
from test_platos_key_lre_followup import (
    BATCH_SIZE, BLOCK, CONTROL_SEEDS, DATA, DATA_REVISION, DIRECTORY, TOKEN_BUDGET, Fact,
    generate, grade, load_model, run_arm, select_cases, shuffled_indices, subject_key, summarize,
)


SEED = "fit-comparison-1"
CAPS = {"extra_fit": 72, "test": 96}
MAX_JOINT_PER_RELATION = 20
RANDOM_SEEDS = CONTROL_SEEDS[:2]


def prepare_comparison():
    models, fit, earlier_fresh, *_ = prepare_replay()
    with (DIRECTORY / "platos_key_lre_swaps.jsonl").open(encoding="utf-8") as stream:
        manifest = json.loads(next(stream))
    used = {subject_key(f.subject) for f in earlier_fresh}
    used.update(subject_key(row["subject"]) for split in manifest["splits"].values() for row in split)
    cohorts = {name: [] for name in CAPS}
    for filename in sorted(manifest["file_hashes"]):
        path = DATA / filename
        relation = json.loads(path.read_bytes())
        before, after = relation["prompt_templates_zs"][0].split("{}")
        answers = defaultdict(set)
        for row in relation["samples"]:
            subject = row["subject"].strip()
            key = subject_key(subject)
            if key and key not in used:
                answers[subject].add(row["object"].strip())
        selected = defaultdict(list)
        for subject in sorted(answers, key=lambda text: subject_hash(f"{path.stem}:{text}")):
            key = subject_key(subject)
            cohort = "extra_fit" if subject_hash(key)[0] < 128 else "test"
            selected[cohort].append(Fact(path.stem, subject, before + subject + after, len(before),
                                         tuple(sorted(answers[subject]))))
        for cohort, cap in CAPS.items():
            cohorts[cohort].extend(selected[cohort][:cap])

    extra_fit, test = cohorts.values()
    ids = [{subject_key(f.subject) for f in rows} for rows in (extra_fit, test)]
    if (ids[0] & ids[1]) or (set.union(*ids) & used):
        raise ValueError("A subject overlaps fitting, test, or a prior Relations run")

    # Preserve the padding and other rows in the last original fitting batch.
    padding_rows = (-len(fit)) % BATCH_SIZE
    return models, fit, (fit + earlier_fresh[:padding_rows]), extra_fit, test


def subject_hash(subject):
    return hashlib.sha256(f"{SEED}:{subject}".encode()).digest()


def joint_indices(facts, responses):
    counts = Counter()
    indices = []
    for i, fact in enumerate(facts):
        if counts[fact.relation] < MAX_JOINT_PER_RELATION and all(rows[i]["correct"] for rows in responses.values()):
            indices.append(i)
            counts[fact.relation] += 1
    return indices, counts


def fit_maps(donor_fit, recipient_fit, donors):
    source, target = donor_fit.float(), recipient_fit.float()
    source_mean, target_mean = source.mean(0), target.mean(0)
    x, y = source - source_mean, target - target_mean
    norms = (x.norm(), y.norm())
    if not all(torch.isfinite(n) and n > 0 for n in norms):
        raise ValueError("Both fitting tables need finite, nonzero variation")
    scale = norms[1] / norms[0]
    centered_donors = donors.float() - source_mean

    def translate(rotation):
        return target_mean + (centered_donors @ rotation) * scale

    def fit(permutation=None):
        targets = y if permutation is None else y[permutation]
        u, singular, vh = torch.linalg.svd(x.T @ targets, full_matrices=False)
        tolerance = singular[0] * max(x.shape[1], y.shape[1]) * torch.finfo(singular.dtype).eps
        rank = int((singular > tolerance).sum())
        return translate(u @ vh), dict(scale=float(scale), singular_values=singular.tolist(),
                                      tolerance=float(tolerance), rank_at_tolerance=rank)

    return fit, translate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspect", action="store_true", help="Check source inputs and candidate splits without inference")
    parser.add_argument("--output", type=Path, default=DIRECTORY / "platos_key_lre_fit_comparison.jsonl")
    args = parser.parse_args()
    models, fit, original_batch, extra, test = prepare_comparison()
    print(f"Original fit {len(fit)} | additional fit candidates {len(extra)} | fresh test candidates {len(test)}", flush=True)
    if args.inspect:
        return

    with args.output.open("x", encoding="utf-8", buffering=1) as log:
        def write(kind, **record):
            print(json.dumps(dict(kind=kind, **record), ensure_ascii=False, allow_nan=False), file=log)

        write("manifest", reference_sha256=REFERENCE_SHA256, script_sha256=digest(Path(__file__)),
              dataset_revision=DATA_REVISION, models=models, block=BLOCK, torch_version=torch.__version__,
              original_fit=[asdict(f) for f in fit], extra_fit=[asdict(f) for f in extra], test=[asdict(f) for f in test],
              token_budget=TOKEN_BUDGET, cohort_seed=SEED, max_joint_per_relation=MAX_JOINT_PER_RELATION,
              shuffle_seeds=CONTROL_SEEDS, random_seeds=RANDOM_SEEDS)

        states = {}
        clean = {"extra_fit": {}, "test": {}}
        for role in ("large", "small"):
            print(f"Capturing block {BLOCK} for {models[role]['name']}", flush=True)
            model, tokenizer = load_model(models[role])
            vectors, _ = generate(model, tokenizer, original_batch, (BLOCK,))
            states[role] = {"original": vectors[BLOCK][:len(fit)]}
            for group, facts in (("extra_fit", extra), ("test", test)):
                vectors, answers = generate(model, tokenizer, facts, (BLOCK,))
                states[role][group] = vectors[BLOCK]
                for row, fact in zip(answers, facts, strict=True):
                    row["matched_answer"] = grade(row["text"], row["stop"], fact.answers)
                    row["correct"] = row["matched_answer"] is not None
                clean[group][role] = answers
                write("clean", cohort=group, model=role, results=answers)
            if role == "large":
                del model
                torch.cuda.empty_cache()

        additions, fit_coverage = joint_indices(extra, clean["extra_fit"])
        cases, test_coverage = select_cases(test, clean["test"])
        planned = [(i, slot) for i, (_, donors) in enumerate(cases) for slot in range(len(donors))]
        write("selection", additional_fit_indices=additions, fit_coverage=fit_coverage,
              test_coverage=test_coverage, cases=cases, planned=planned)
        print(f"Paired fit rows {len(fit)} vs {len(fit) + len(additions)} | candidate swaps {len(cases)}", flush=True)
        if not cases or not additions:
            write("decision", result="insufficient_joint_recall")
            return

        excluded = set()
        clean_states = []
        for rows, original in run_arm(model, tokenizer, test, cases, planned):
            for row in rows:
                if row["matched_answer"] not in test[cases[row["case"]][0]].answers:
                    excluded.add(row["case"])
            write("clean_recipient", results=rows)
            clean_states.append(original)
        scored = set(range(len(cases))) - excluded
        write("baseline_eligibility", scored_cases=sorted(scored), excluded_cases=sorted(excluded))
        print(f"Verified recipient baselines {len(scored)}/{len(cases)}", flush=True)
        if not scored:
            write("decision", result="no_verified_recipient_baselines")
            return
        live = torch.cat(clean_states)
        donors = [cases[i][1][slot] for i, slot in planned]

        summaries, intended_cases = {}, {}

        def evaluate(arm, values):
            results = []
            for rows, _ in run_arm(model, tokenizer, test, cases, planned, values):
                for row in rows:
                    row["scored"] = row["case"] in scored
                write("batch", arm=arm, results=rows)
                results.extend(row for row in rows if row["scored"])
            summary = summarize(results, cases, test)
            summaries[arm] = summary
            intended_cases[arm] = {row["case"] for row in results if row["donor_slot"] == 0 and row["intended"]}
            write("arm", arm=arm, summary=summary)
            print(f"{arm} {summary['primary_flips']}/{summary['primary_pairs']} primary | "
                  f"{summary['both_follow']}/{summary['two_donor_cases']} both follow", flush=True)

        evaluate("native", states["small"]["test"][donors])
        for name in ("original", "expanded"):
            print(f"Fitting {name} map", flush=True)
            facts = fit if name == "original" else fit + [extra[i] for i in additions]
            tables = []
            for role in ("large", "small"):
                table = states[role]["original"]
                if name == "expanded":
                    table = torch.cat((table, states[role]["extra_fit"][additions]))
                tables.append(table)
            fit_map, translate = fit_maps(*tables, states["large"]["test"][donors])
            mapped, diagnostics = fit_map()
            write("fit", arm=name, **diagnostics)
            evaluate(name, mapped)
            for seed in CONTROL_SEEDS:
                arm = f"{name}_shuffled_{seed}"
                print(f"Fitting {arm}", flush=True)
                permutation = shuffled_indices(facts, seed)
                values, diagnostics = fit_map(permutation)
                write("fit", arm=arm, permutation=permutation, **diagnostics)
                evaluate(arm, values)

            mapped_norm = (mapped.to(live).float() - live.float()).norm(dim=1, keepdim=True)
            for seed in RANDOM_SEEDS:
                shape = (tables[0].shape[1], tables[1].shape[1])
                random = torch.randn(shape, generator=torch.Generator().manual_seed(seed))
                axes, triangular = torch.linalg.qr(random, mode="reduced")
                delta = translate(axes * triangular.diag().sign()) - live.float()
                norm = delta.norm(dim=1, keepdim=True).clamp_min(torch.finfo(delta.dtype).tiny)
                evaluate(f"{name}_random_{seed}", live.float() + delta * (mapped_norm / norm))

        old, new = intended_cases["original"], intended_cases["expanded"]
        gains, losses = sorted(new - old), sorted(old - new)
        write("complete", summaries=summaries, expanded_only=gains, original_only=losses, shared=sorted(old & new))
        print(f"Paired comparison | expanded only {len(gains)} | original only {len(losses)} | both {len(old & new)}",
              flush=True)


if __name__ == "__main__":
    main()
