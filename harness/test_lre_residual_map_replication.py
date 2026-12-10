"""Evaluate the original residual-map fit and controls on new landmark subjects."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
from time import perf_counter

import torch
from safetensors.torch import safe_open
from transformers import AutoTokenizer

from compare_capital_residual import checkpoint_for
from test_lre_donor_positions import batches, matched_control
from test_lre_full_replacement import CONTROL_SEEDS, PREVIOUS_SEARCH, order, prepare_cohort
from test_lre_residual_map import BLOCK, DIRECTORY, HOLDOUT_LIMIT, RELATION, Fact, load_model, run_final, subject_key
from test_platos_key_lre_capped_fit import fit_family
from test_platos_key_lre_rescue import manifest
from test_platos_key_lre_rescue_strength import net_outcome, prepare


REPORT = DIRECTORY / "lre_residual_map.jsonl"
REPORT_SHA256 = "54b5b848dd95adfe21ef64ea79fa59d781bc2f10c4d93d43e96599d5668334e8"
DONOR_CACHE_SHA256 = "1e45ac3c68a3222e8924cd9509fd6a5a00360512d7377421c43fb4a06770224a"
REFERENCE_SOURCES = {
    "test_lre_residual_map.py": "334b8731eda1a75f639e06c0d6f2beb9e68d7c58d2d64feff13731f919b03b32",
    "find_donor_patch.py": "202a73d5498d7bee8c322fa0e4b6c6d341f5a2a6d3ec3d6d9e10bea0759e79b0",
    "test_platos_key_lre_capped_fit.py": "7b7013e15a3875a7d32b934b8381075b6bb1a41393c917545562456fc32d60e4",
}


def read_frozen(path, sha256):
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError(f"Frozen input has changed: {path}")
    return raw


def prepare_replication(cache_dir):
    for name, digest in REFERENCE_SOURCES.items():
        read_frozen(DIRECTORY / name, digest)
    history = [json.loads(line) for line in read_frozen(REPORT, REPORT_SHA256).splitlines()]
    first = history[0]
    if first["relation"] != RELATION or first["block"] != BLOCK or history[-1]["kind"] != "complete":
        raise ValueError("Expected the completed one-relation residual experiment")
    specs, fit, _, old_full, relations, hashes = prepare_cohort(cache_dir)
    if first["models"] != specs or first["file_hashes"] != hashes:
        raise ValueError("The checkpoint or dataset differs from the original run")
    _, _, _, development, old_strength, _ = prepare(cache_dir)
    seen = {subject_key(f.subject) for f in fit + old_full + development + old_strength}
    swap = manifest(DIRECTORY / "platos_key_lre_swaps.jsonl")
    comparison = manifest(DIRECTORY / "platos_key_lre_fit_comparison.jsonl")
    old_search = manifest(PREVIOUS_SEARCH)
    donor_position = manifest(DIRECTORY / "lre_donor_positions.jsonl")
    recall_target = manifest(DIRECTORY / "lre_recall_target_map.jsonl")
    examined = (*swap["splits"].values(), manifest(DIRECTORY / "platos_key_lre_followup_retry1.jsonl")["fresh"],
                comparison["extra_fit"], comparison["test"], manifest(DIRECTORY / "platos_key_lre_capped_fit.jsonl")["test"],
                manifest(DIRECTORY / "platos_key_lre_rescue.jsonl")["facts"], *old_search["facts"].values(),
                *donor_position["cohorts"].values(), recall_target["fresh"], recall_target["candidates"],
                first["fresh"], first["fitting"], [f for _, f in first["paraphrases"]])
    seen.update(subject_key(row["subject"]) for group in examined for row in group)

    relation = relations[RELATION]
    left, right = relation["prompt_templates_zs"][0].split("{}")
    labels = defaultdict(set)
    for row in relation["samples"]:
        subject, answer = row["subject"].strip(), row["object"].strip()
        if subject_key(subject) and answer:
            labels[subject].add(answer)
    fresh = []
    # Continue the original ordering after excluding every subject in its first holdout.
    for subject in sorted(labels, key=lambda s: order(f"residual-map:{s}")):
        key = subject_key(subject)
        if key in seen:
            continue
        seen.add(key)
        fresh.append(Fact(RELATION, subject, left + subject + right, len(left), tuple(sorted(labels[subject]))))
        if len(fresh) == HOLDOUT_LIMIT:
            break
    if not fresh:
        raise ValueError("No unused subjects remain in the frozen relation")

    selected = next(r for r in history if r["kind"] == "selection")
    fit_ids = [int(i) for i in selected["selected"]]
    paraphrase_ids = list(selected["selected"].values())
    if len(fit_ids) != 13:
        raise ValueError("Expected the original thirteen fitting pairs")
    cache = cache_dir / f"residual_map_donor_{first['donor_key'][:16]}.safetensors"
    read_frozen(cache, DONOR_CACHE_SHA256)
    with safe_open(cache, framework="pt", device="cpu") as file:
        if file.metadata()["key"] != first["donor_key"]:
            raise ValueError("Original donor cache fingerprint mismatch")
        donor_fit = file.get_tensor("fit")[fit_ids]
    fits = {r["arm"]: r for r in history if r["kind"] == "fit"}
    return first, specs, selected, fit_ids, paraphrase_ids, donor_fit, fits, fresh


def check_replay(expected, actual):
    return [i for i, (old, new) in enumerate(zip(expected, actual, strict=True))
            if old["correct"] != new["correct"] or old["answer"] != new["answer"]]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspect", action="store_true", help="Verify frozen cases, cache, and token positions on CPU")
    parser.add_argument("--cache-dir", type=Path, default=DIRECTORY / "platos_key_capped_fit_captures")
    parser.add_argument("--output", type=Path, default=DIRECTORY / "lre_residual_map_replication.jsonl")
    args = parser.parse_args()
    first, specs, selection, fit_ids, para_ids, donor_fit, reference_fits, fresh = prepare_replication(args.cache_dir)
    fitting = [Fact(**row) for row in first["fitting"]]
    paraphrases = [Fact(**row) for _, row in first["paraphrases"]]
    print(f"Frozen {len(fit_ids)} fitting pairs | block {BLOCK} final token | {len(fresh)} new subjects", flush=True)
    if args.inspect:
        for role, spec in specs.items():
            tokenizer = AutoTokenizer.from_pretrained(checkpoint_for(spec), local_files_only=True)
            for group in (fresh,) if role == "large" else (fitting, paraphrases, fresh):
                for _, (_, mask, _) in batches(tokenizer, group):
                    if not bool(mask[:, -1].all()):
                        raise ValueError("Final token points to padding")
        print("Holdout accepted answers", dict(Counter(f.answers[0] for f in fresh)), flush=True)
        return

    with args.output.open("x", encoding="utf-8", buffering=1) as log:
        def write(kind, **row):
            print(json.dumps(dict(kind=kind, **row), ensure_ascii=False, allow_nan=False), file=log)

        write("manifest", models=specs, block=BLOCK, relation=RELATION, source_report_sha256=REPORT_SHA256,
              donor_cache_sha256=DONOR_CACHE_SHA256, original_sources=REFERENCE_SOURCES,
              script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), fit_ids=fit_ids,
              paraphrase_ids=para_ids, fresh=[asdict(f) for f in fresh])

        def load(role):
            started = perf_counter()
            model, tokenizer = load_model(specs[role])
            torch.cuda.synchronize()
            write("load", role=role, seconds=perf_counter() - started)
            return model, tokenizer

        # The prior run cached donor fit rows. Only capture 8B on the new holdout.
        donor, tokenizer = load("large")
        donor_clean, donor_test = run_final(donor, tokenizer, batches(tokenizer, fresh), capture=True)
        write("donor", results=donor_clean)
        del donor
        torch.cuda.empty_cache()

        model, tokenizer = load("small")
        direct, base = run_final(model, tokenizer, batches(tokenizer, fitting), capture=True)
        alternate, recovered = run_final(model, tokenizer, batches(tokenizer, paraphrases), capture=True)
        direct_drift = check_replay(selection["direct"], direct)
        paraphrase_drift = check_replay(selection["paraphrases"], alternate)
        write("fit_replay", direct=direct, paraphrases=alternate, direct_grading_drift=direct_drift,
              paraphrase_grading_drift=paraphrase_drift)
        if set(fit_ids).intersection(direct_drift) or set(para_ids).intersection(paraphrase_drift):
            write("decision", reason="frozen_fitting_answers_changed")
            print("Stopped before applying edits. A frozen fitting answer changed.", flush=True)
            return

        changes = recovered[para_ids] - base[fit_ids]
        fit_map, _ = fit_family(donor_fit, changes, donor_test)
        predictions = {}
        for name, old in reference_fits.items():
            predicted, stats = fit_map(False, permutation=old["permutation"])
            same_fit = (stats["rank_at_tolerance"] == old["rank"]
                        and math.isclose(stats["scale"], old["scale"], rel_tol=1e-5))
            write("fit", arm=name, rank=stats["rank_at_tolerance"], scale=stats["scale"],
                  permutation=old["permutation"], agrees_with_reference=same_fit)
            if not same_fit:
                write("decision", reason="frozen_fit_statistics_changed", arm=name)
                print(f"Stopped before applying edits. Fit statistics changed for {name}.", flush=True)
                return
            predictions[name] = predicted
        estimate = predictions["paired"]
        directions = {"mean": changes.mean(dim=0).expand_as(estimate)}
        for seed in CONTROL_SEEDS:
            name = f"shuffled_{seed}"
            directions[name] = predictions[name]
        directions["random_101"] = torch.randn(estimate.shape, generator=torch.Generator().manual_seed(101))

        test_batches = batches(tokenizer, fresh)
        clean, live = run_final(model, tokenizer, test_batches, capture=True)
        write("clean", results=clean)
        misses = [i for i, row in enumerate(clean) if not row["correct"]]
        guards = [i for i, row in enumerate(clean) if row["correct"]]
        donor_misses = [i for i in misses if donor_clean[i]["correct"]]
        print(f"Clean 1.7B {len(guards)}/{len(fresh)} | {len(donor_misses)} donor-correct misses", flush=True)

        paired = live + estimate
        arms = {"paired": paired}
        for name, direction in directions.items():
            norms = direction.norm(dim=-1)
            if not torch.all(torch.isfinite(norms) & (norms > 0)):
                write("decision", reason="cannot_norm_match_control", arm=name)
                print(f"Stopped before applying edits. Cannot match {name} edit size.", flush=True)
                return
            arms[name] = matched_control(live, paired, direction)

        summaries = {}
        for name, replacement in arms.items():
            started = perf_counter()
            rows, _ = run_final(model, tokenizer, test_batches, replacement=replacement)
            correct = [row["correct"] for row in rows]
            outcome = net_outcome(correct, misses, guards)
            outcome["donor_correct_rescues"] = sum(correct[i] for i in donor_misses)
            summaries[name] = outcome
            applied = replacement.to(torch.bfloat16).float() - live
            write("arm", arm=name, summary=outcome, results=rows, edit_norms=applied.norm(dim=1).tolist(),
                  seconds=perf_counter() - started)
            print(f"{name} | {outcome['rescued']} rescued | {outcome['lost']} lost | net {outcome['net']:+d}", flush=True)
        strongest = max(summaries[name]["net"] for name in directions)
        wins = summaries["paired"]["net"] > max(0, strongest)
        write("complete", total=len(fresh), fit_rows=len(fit_ids), summaries=summaries,
              wins_on_net=wins, donor_correct_misses=len(donor_misses))
        print(f"Complete | beats clean and all controls: {wins} | report {args.output}", flush=True)


if __name__ == "__main__":
    main()
