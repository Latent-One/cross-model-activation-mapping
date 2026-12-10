"""Test the frozen block 11 map for same-fact rescue and regressions."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch
from transformers import AutoTokenizer

from compare_capital_residual import checkpoint_for
from test_platos_key_lre_capped_fit import fit_family
from test_platos_key_lre_followup import (
    BATCH_SIZE, BLOCK, CONTROL_SEEDS, DATA, DATA_REVISION, DIRECTORY, TOKEN_BUDGET, Fact,
    encode_batch, generate, grade, load_model, run_arm, shuffled_indices, subject_key,
)
from test_platos_key_lre_native_gap import REFERENCE, REFERENCE_SHA256, load_reference


CANDIDATES_PER_RELATION = 96
GUARDS_PER_RELATION = 16
RANDOM_SEEDS = CONTROL_SEEDS[:2]
SEED = "same-fact-rescue-1"


def manifest(path):
    with path.open(encoding="utf-8") as stream:
        return json.loads(next(stream))


def prepare_trials(cache_dir):
    specs, earlier, _, _, _, cached = load_reference(cache_dir)
    fit = [Fact(**fact) for fact in manifest(REFERENCE)["fit"]]
    original = manifest(DIRECTORY / "platos_key_lre_swaps.jsonl")
    followup = manifest(DIRECTORY / "platos_key_lre_followup_retry1.jsonl")
    comparison = manifest(DIRECTORY / "platos_key_lre_fit_comparison.jsonl")
    prior = [*original["splits"].values(), followup["fresh"], comparison["extra_fit"], comparison["test"]]
    used = {subject_key(fact["subject"]) for group in prior for fact in group}
    used.update(subject_key(fact.subject) for fact in earlier)

    facts, paraphrases = [], {}
    for file in sorted(original["file_hashes"]):
        path = DATA / file
        relation = json.loads(path.read_bytes())
        templates = relation["prompt_templates_zs"]
        before, after = templates[0].split("{}")
        alternate = list(dict.fromkeys(templates[1:]))
        subjects = defaultdict(set)
        for row in relation["samples"]:
            subject = row["subject"].strip()
            if subject_key(subject) and subject_key(subject) not in used:
                subjects[subject].add(row["object"].strip())
        ordered = sorted(subjects, key=lambda s: hashlib.sha256(f"{SEED}:{path.stem}:{s}".encode()).digest())
        added = 0
        for subject in ordered:
            key = subject_key(subject)
            if key in used:
                continue
            used.add(key)
            labels = tuple(sorted(subjects[subject]))
            paraphrases[len(facts)] = [Fact(path.stem, subject, left + subject + right, len(left), labels)
                                       for left, right in (template.split("{}") for template in alternate)
                                       if (left, right) != (before, after)]
            facts.append(Fact(path.stem, subject, before + subject + after, len(before), labels))
            added += 1
            if added == CANDIDATES_PER_RELATION:
                break
    if not facts:
        raise ValueError("No fresh Relations subjects are available")
    return specs, fit, {role: tensors["fit"] for role, tensors in cached.items()}, facts, paraphrases


def grade_rows(rows, facts):
    for row, fact in zip(rows, facts, strict=True):
        row["matched_answer"] = grade(row["text"], row["stop"], fact.answers)
        row["correct"] = row["matched_answer"] is not None


def select_cohort(facts, clean):
    misses, guards = [], []
    counts = Counter()
    for i, fact in enumerate(facts):
        if clean["small"][i]["correct"]:
            if counts[fact.relation] < GUARDS_PER_RELATION:
                guards.append(i)
                counts[fact.relation] += 1
        elif clean["large"][i]["correct"]:
            misses.append(i)
    return misses, guards


def outcome_counts(answers, misses, recoverable, guards):
    return dict(rescues=sum(answers[i] for i in misses), misses=len(misses),
                paraphrase_rescues=sum(answers[i] for i in recoverable), paraphrase_misses=len(recoverable),
                guard_losses=sum(not answers[i] for i in guards), guards=len(guards))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspect", action="store_true", help="Check the frozen fit, candidate subjects, and tokenization on CPU")
    parser.add_argument("--cache-dir", type=Path, default=DIRECTORY / "platos_key_capped_fit_captures")
    parser.add_argument("--output", type=Path, default=DIRECTORY / "platos_key_lre_rescue.jsonl")
    args = parser.parse_args()
    specs, fit, anchors, facts, paraphrases = prepare_trials(args.cache_dir)
    print(f"Frozen fit {len(fit)} | fresh direct prompts {len(facts)} | blocks {BLOCK} to {BLOCK}", flush=True)
    if args.inspect:
        for role in ("large", "small"):
            tokenizer = AutoTokenizer.from_pretrained(checkpoint_for(specs[role]), local_files_only=True)
            prompts = facts if role == "large" else facts + [p for group in paraphrases.values() for p in group]
            for start in range(0, len(prompts), BATCH_SIZE):
                encode_batch(tokenizer, prompts[start:start + BATCH_SIZE], "cpu")
        return

    with args.output.open("x", encoding="utf-8", buffering=1) as log:
        def write(kind, **record):
            print(json.dumps(dict(kind=kind, **record), ensure_ascii=False, allow_nan=False), file=log)

        write("manifest", reference_sha256=REFERENCE_SHA256, dataset_revision=DATA_REVISION,
              script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              models=specs, block=BLOCK, token_budget=TOKEN_BUDGET, seed=SEED,
              facts=[asdict(f) for f in facts], guard_cap=GUARDS_PER_RELATION, random_seeds=RANDOM_SEEDS,
              shuffle_seeds=CONTROL_SEEDS, eligibility_probe="published Relations zero-shot paraphrases")
        clean, states = {}, {}
        for role in ("large", "small"):
            started = perf_counter()
            model, tokenizer = load_model(specs[role])
            vectors, answers = generate(model, tokenizer, facts, (BLOCK,) if role == "large" else ())
            grade_rows(answers, facts)
            clean[role] = answers
            write("screen", model=role, results=answers, seconds=perf_counter() - started)
            if role == "large":
                states["large"] = vectors[BLOCK]
                del model
                torch.cuda.empty_cache()

        misses, guards = select_cohort(facts, clean)
        if not misses:
            write("decision", result="no_donor_correct_recipient_misses", guard_candidates=len(guards))
            print("No donor-correct recipient misses in this cohort.", flush=True)
            return

        # The evaluation layout is the same in the clean replay and every edit arm.
        trial_ids = misses + guards
        cases = [(i, [i]) for i in trial_ids]
        planned = [(row, 0) for row in range(len(trial_ids))]
        live_rows, clean_replay = [], {}
        for rows, original in run_arm(model, tokenizer, facts, cases, planned):
            live_rows.append(original)
            for row in rows:
                i = trial_ids[row["case"]]
                row["fact_index"] = i
                clean_replay[i] = row["matched_answer"] in facts[i].answers
            write("clean_replay", results=rows)
        verified_misses = [i for i in misses if not clean_replay[i]]
        verified_guards = [i for i in guards if clean_replay[i]]
        if not verified_misses:
            write("decision", result="no_verified_recipient_misses", candidates=misses)
            print("All selected misses changed on the clean replay.", flush=True)
            return

        # Confirm independent recall before scoring any intervention.
        probes = [(i, prompt) for i in verified_misses for prompt in paraphrases[i]]
        native_alternates = {}
        if probes:
            probe_facts = [prompt for _, prompt in probes]
            vectors, answers = generate(model, tokenizer, probe_facts, (BLOCK,))
            grade_rows(answers, probe_facts)
            for (i, prompt), row, vector in zip(probes, answers, vectors[BLOCK], strict=True):
                write("paraphrase", fact_index=i, prompt=prompt.prompt, result=row)
                if row["correct"]:
                    native_alternates.setdefault(i, vector)
        confirmed = sorted(native_alternates)
        write("selection", trial_ids=trial_ids, misses=verified_misses, guards=verified_guards,
              paraphrase_confirmed=confirmed,
              with_paraphrase_probe=[i for i in verified_misses if paraphrases[i]],
              excluded=sorted(set(trial_ids) - set(verified_misses) - set(verified_guards)))
        print(f"Verified misses {len(verified_misses)} | paraphrase confirmed {len(confirmed)} | "
              f"verified guards {len(verified_guards)}", flush=True)

        live = torch.cat(live_rows)
        fit_map, translate = fit_family(anchors["large"], anchors["small"], states["large"][trial_ids])
        summaries, outcomes = {}, {}

        def evaluate(name, replacements, only_confirmed=False):
            started = perf_counter()
            answers = {}
            for rows, _ in run_arm(model, tokenizer, facts, cases, planned, replacements):
                for row in rows:
                    i = trial_ids[row["case"]]
                    row["fact_index"] = i
                    answers[i] = row["matched_answer"] in facts[i].answers
                write("batch", arm=name, results=rows)
            summary = outcome_counts(answers, confirmed if only_confirmed else verified_misses,
                                     confirmed, [] if only_confirmed else verified_guards)
            outcomes[name] = answers
            summaries[name] = summary
            write("arm", arm=name, seconds=perf_counter() - started, summary=summary)
            if only_confirmed:
                print(f"{name} {summary['paraphrase_rescues']}/{summary['paraphrase_misses']} paraphrase-confirmed",
                      flush=True)
            else:
                print(f"{name} {summary['rescues']}/{summary['misses']} rescues | "
                      f"{summary['paraphrase_rescues']}/{summary['paraphrase_misses']} paraphrase-confirmed | "
                      f"{summary['guard_losses']}/{summary['guards']} guard losses", flush=True)

        mapped, stats = fit_map(False)
        write("fit", arm="mapped", scale=stats["scale"], singular_values=stats["singular_values"])
        evaluate("mapped", mapped)
        if confirmed:
            native = live.clone()
            for row, i in enumerate(trial_ids):
                if i in native_alternates:
                    native[row] = native_alternates[i]
            evaluate("native_paraphrase", native, only_confirmed=True)
        controls = []
        for seed in CONTROL_SEEDS:
            name = f"shuffled_{seed}"
            permutation = shuffled_indices(fit, seed)
            replacements, _ = fit_map(False, permutation)
            write("permutation", arm=name, rows=permutation)
            evaluate(name, replacements)
            controls.append(name)

        live_float = live.float()
        matched_norm = (mapped.to(live).float() - live_float).norm(dim=1, keepdim=True)
        dims = anchors["large"].shape[1], anchors["small"].shape[1]
        for seed in RANDOM_SEEDS:
            name = f"random_norm_matched_{seed}"
            random = torch.randn(dims, generator=torch.Generator().manual_seed(seed))
            axes, triangular = torch.linalg.qr(random, mode="reduced")
            delta = translate(axes * triangular.diag().sign()) - live_float
            length = delta.norm(dim=1, keepdim=True).clamp_min(torch.finfo(delta.dtype).tiny)
            evaluate(name, live_float + delta * (matched_norm / length))
            controls.append(name)

        unique = [i for i in verified_misses if outcomes["mapped"][i] and not any(outcomes[name][i] for name in controls)]
        write("complete", summaries=summaries, mapped_rescues_without_control_hit=unique)
        print(f"Mapped rescues with no matching shuffled or random rescue {len(unique)}", flush=True)


if __name__ == "__main__":
    main()
