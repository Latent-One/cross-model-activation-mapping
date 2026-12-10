"""Evaluate frozen block 11 swaps on unused Relations subjects."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from random import Random
import re

import torch
from transformers import AutoTokenizer

from audit_platos_key_scoring import QUOTES, TOKEN_BUDGET, match_answer
from compare_capital_residual import checkpoint_for
from find_donor_patch import BATCH_SIZE, load_model, run_batch
from test_platos_key_lre_swaps import DATA, DATA_REVISION, DIRECTORY, Fact, encode_batch, generate, subject_key


BASELINE_SHA256 = "985f08ef32fb16eaa36f187660bbec9afb4e92128e85140d4d4351a10d74b4f8"
BLOCK = 11
CANDIDATES_PER_RELATION = 64
PAIRS_PER_RELATION = 8
COHORT_SEED = 20261206
CONTROL_SEEDS = (101, 211, 307, 401, 503)
COUNTRY_PREFIX = re.compile(r"^the country of ", re.IGNORECASE)


def grade(text, stop, answers):
    first = text.lstrip().lstrip(QUOTES)
    return match_answer(COUNTRY_PREFIX.sub("", first), stop, answers)


def prepare():
    baseline = (DIRECTORY / "platos_key_lre_swaps.jsonl").read_bytes()
    if hashlib.sha256(baseline).hexdigest() != BASELINE_SHA256:
        raise ValueError("The baseline log differs from the audited run")
    records = [json.loads(line) for line in baseline.splitlines()]
    manifest = records[0]
    coverage = next(row for row in records if row["kind"] == "coverage")
    selection = next(row for row in records if row["kind"] == "selection")
    if manifest["data_revision"] != DATA_REVISION or selection["blocks"] != [BLOCK, BLOCK]:
        raise ValueError("Unexpected baseline dataset or blocks")

    old_facts = sum((manifest["splits"][split] for split in ("fit", "validation", "test")), [])
    old_subjects = {subject_key(fact["subject"]) for fact in old_facts}
    fit = [Fact(**old_facts[i]) for i in coverage["fit"]]
    if len(fit) != 155 or any(i >= len(manifest["splits"]["fit"]) for i in coverage["fit"]):
        raise ValueError("Expected the original 155 fitting rows")

    fresh = []
    rng = Random(COHORT_SEED)
    for filename, digest in sorted(manifest["file_hashes"].items()):
        path = DATA / filename
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != digest:
            raise ValueError(f"Dataset hash mismatch for {filename}")
        relation = json.loads(data)
        before, after = relation["prompt_templates_zs"][0].split("{}")
        subjects = defaultdict(set)
        for row in relation["samples"]:
            subject = row["subject"].strip()
            if subject_key(subject) not in old_subjects:
                subjects[subject].add(row["object"].strip())
        names = sorted(subjects)
        rng.shuffle(names)
        fresh.extend(Fact(path.stem, subject, before + subject + after, len(before), tuple(sorted(subjects[subject])))
                     for subject in names[:CANDIDATES_PER_RELATION])
    return manifest, coverage["fit"], fit, fresh


def select_cases(facts, clean):
    """Use baseline answers to form disjoint units before applying any edit."""
    relations = defaultdict(list)
    for index, fact in enumerate(facts):
        if all(rows[index]["correct"] for rows in clean.values()):
            relations[fact.relation].append(index)

    used = set()
    cases = []
    counts = {relation: len(indices) for relation, indices in relations.items()}
    for indices in relations.values():
        count = 0
        for recipient in indices:
            target = facts[recipient]
            if subject_key(target.subject) in used:
                continue
            baseline = clean["small"][recipient]
            subjects = {subject_key(target.subject)}
            answers = {subject_key(answer) for answer in target.answers}
            donors = []
            for candidate in indices:
                source = facts[candidate]
                name = subject_key(source.subject)
                labels = {subject_key(answer) for answer in source.answers}
                if name in used or name in subjects or not answers.isdisjoint(labels):
                    continue
                if grade(baseline["text"], baseline["stop"], source.answers) is not None:
                    continue
                donors.append(candidate)
                subjects.add(name)
                answers.update(labels)
                if len(donors) == 2:
                    break
            if donors:
                cases.append((recipient, donors))
                used.update(subjects)
                count += 1
                if count == PAIRS_PER_RELATION:
                    break
    return cases, counts


def shuffled_indices(facts, seed):
    """Derange rows within each relation. Singleton relations stay fixed."""
    relations = defaultdict(list)
    for index, fact in enumerate(facts):
        relations[fact.relation].append(index)
    permutation = list(range(len(facts)))
    rng = Random(seed)
    for indices in relations.values():
        rng.shuffle(indices)
        for left, right in zip(indices, indices[1:] + indices[:1], strict=True):
            permutation[left] = right
    return permutation


def run_arm(model, tokenizer, facts, cases, planned, replacement=None):
    """Capture the live recipient row before replacement and score its continuation."""
    for start in range(0, len(planned), BATCH_SIZE):
        batch = planned[start:start + BATCH_SIZE]
        output = []
        ids, attention, positions = encode_batch(tokenizer, [facts[cases[i][0]] for i, _ in batch], model.device)
        patch = None if replacement is None else (BLOCK, replacement[start:start + len(batch)].to(model.device))
        captured, completions = run_batch(model, tokenizer, ids, attention, positions, (BLOCK,), patch, True,
                                          replace=patch is not None)
        original = captured[BLOCK]
        # run_batch checks that the next block received this exact cast value.
        delivered = original if patch is None else replacement[start:start + len(batch)].to(original)
        edit_norms = (delivered.float() - original.float()).norm(dim=1).tolist()
        positions = positions.cpu()
        ids, attention = ids.cpu(), attention.cpu()
        for row, ((case_index, slot), tokens) in enumerate(zip(batch, completions, strict=True)):
            recipient, donors = cases[case_index]
            eos = tokenizer.eos_token_id in tokens
            if eos:
                tokens = tokens[:tokens.index(tokenizer.eos_token_id)]
            text = tokenizer.decode(tokens, skip_special_tokens=True)
            stop = "eos" if eos else "token_limit"
            source = facts[donors[slot]]
            other = facts[donors[1 - slot]].answers if len(donors) == 2 else ()
            answers = tuple(source.answers) + tuple(other) + tuple(facts[recipient].answers)
            matched = grade(text, stop, answers)
            output.append(dict(case=case_index, donor_slot=slot, text=text, stop=stop, matched_answer=matched,
                               intended=matched in source.answers, crossed=matched in other,
                               subject_token_index=int(positions[row] - (attention[row] == 0).sum()),
                               subject_token_id=int(ids[row, positions[row]]), edit_norm=edit_norms[row]))
        yield output, original


def summarize(rows, cases, facts):
    by_relation = defaultdict(lambda: dict(flips=0, pairs=0))
    by_case = defaultdict(list)
    for row in rows:
        by_case[row["case"]].append(row)
        if row["donor_slot"] == 0:
            counts = by_relation[facts[cases[row["case"]][0]].relation]
            counts["flips"] += int(row["intended"])
            counts["pairs"] += 1
    diagnostic = [group for group in by_case.values() if len(group) == 2]
    return dict(primary_flips=sum(c["flips"] for c in by_relation.values()),
                primary_pairs=sum(c["pairs"] for c in by_relation.values()),
                by_relation=dict(by_relation), two_donor_cases=len(diagnostic),
                both_follow=sum(all(row["intended"] for row in group) for group in diagnostic),
                intended=sum(row["intended"] for group in diagnostic for row in group),
                crossed=sum(row["crossed"] for group in diagnostic for row in group))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspect", action="store_true", help="Check the pinned data and tokenizer offsets on CPU")
    parser.add_argument("--output", type=Path, default=DIRECTORY / "platos_key_lre_followup.jsonl")
    args = parser.parse_args()
    manifest, fit_ids, fit, fresh = prepare()
    specs = manifest["models"]
    print(f"Original fit rows {len(fit)} | fresh candidates {len(fresh)} | blocks {BLOCK} to {BLOCK}", flush=True)
    if args.inspect:
        for spec in specs.values():
            tokenizer = AutoTokenizer.from_pretrained(checkpoint_for(spec), local_files_only=True)
            for start in range(0, len(fit) + len(fresh), BATCH_SIZE):
                encode_batch(tokenizer, (fit + fresh)[start:start + BATCH_SIZE], "cpu")
        return

    with args.output.open("x", encoding="utf-8", buffering=1) as log:
        def write(kind, **record):
            print(json.dumps(dict(kind=kind, **record), ensure_ascii=False, allow_nan=False), file=log)

        sources = (Path(__file__), *(DIRECTORY / name for name in ("test_platos_key_lre_swaps.py",
                   "find_donor_patch.py", "audit_platos_key_scoring.py", "compare_capital_residual.py")))
        write("manifest", baseline_sha256=BASELINE_SHA256, models=specs, blocks=[BLOCK, BLOCK],
              dataset_revision=DATA_REVISION, fit_ids=fit_ids, fresh=[asdict(f) for f in fresh],
              source_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources},
              control_seeds=CONTROL_SEEDS, cohort_seed=COHORT_SEED, pairs_per_relation=PAIRS_PER_RELATION,
              candidates_per_relation=CANDIDATES_PER_RELATION, token_budget=TOKEN_BUDGET,
              torch_version=torch.__version__, scorer="first answer with fixed country prefix normalization")
        states, clean = {}, {}
        for role in ("large", "small"):
            print(f"Capturing block {BLOCK} for {specs[role]['name']} on {len(fit) + len(fresh)} prompts", flush=True)
            model, tokenizer = load_model(specs[role])
            vectors, responses = generate(model, tokenizer, fit + fresh, (BLOCK,))
            states[role] = vectors[BLOCK]
            clean[role] = responses[len(fit):]
            for prompt, row in zip(fresh, clean[role], strict=True):
                row["matched_answer"] = grade(row["text"], row["stop"], prompt.answers)
                row["correct"] = row["matched_answer"] is not None
            write("clean", model=role, results=clean[role])
            if role == "large":
                del model
                torch.cuda.empty_cache()

        cases, coverage = select_cases(fresh, clean)
        planned = [(i, slot) for i, (_, donors) in enumerate(cases) for slot in range(len(donors))]
        write("selection", cases=cases, joint_by_relation=coverage, primary_donor_slot=0)
        if not cases:
            write("decision", result="no_eligible_pairs")
            print("No eligible swaps after clean recall screening.", flush=True)
            return
        print(f"Eligible primary swaps {len(cases)} | two-donor cases {len(planned) - len(cases)}", flush=True)
        donor_indices = [len(fit) + cases[i][1][slot] for i, slot in planned]
        donor_vectors = states["large"][donor_indices].float()
        live = []
        excluded = set()
        for rows, original in run_arm(model, tokenizer, fresh, cases, planned):
            for row in rows:
                target = fresh[cases[row["case"]][0]]
                row["recipient_correct"] = row["matched_answer"] in target.answers
                if not row["recipient_correct"]:
                    excluded.add(row["case"])
            write("clean_recipient", results=rows)
            live.append(original.float())
        scored_cases = set(range(len(cases))) - excluded
        two_donor_cases = sum(len(cases[i][1]) == 2 for i in scored_cases)
        write("baseline_eligibility", scored_cases=sorted(scored_cases), excluded_cases=sorted(excluded),
              primary_pairs=len(scored_cases), two_donor_cases=two_donor_cases)
        print(f"Verified recipient baselines {len(scored_cases)}/{len(cases)} | two-donor cases {two_donor_cases}",
              flush=True)
        if not scored_cases:
            write("decision", result="no_verified_recipient_baselines")
            return
        # Preserve the clean batch layout for every intervention, including excluded rows.
        clean_recipient = torch.cat(live)

        donor_fit, recipient_fit = (states[role][:len(fit)].float() for role in ("large", "small"))
        source_mean, target_mean = donor_fit.mean(0), recipient_fit.mean(0)
        x, y = donor_fit - source_mean, recipient_fit - target_mean
        source_norm, target_norm = x.norm(), y.norm()
        if not all(torch.isfinite(norm) and norm > 0 for norm in (source_norm, target_norm)):
            raise ValueError("Both centered fitting tables need finite, nonzero variation")
        scale = target_norm / source_norm

        def fit_rotation(name, permutation):
            u, singular, vh = torch.linalg.svd(x.T @ y[permutation], full_matrices=False)
            tolerance = singular[0] * max(x.shape[1], y.shape[1]) * torch.finfo(singular.dtype).eps
            rank = int((singular > tolerance).sum())
            write("fit", arm=name, permutation=permutation, scale=float(scale), singular_values=singular.tolist(),
                  tolerance=float(tolerance), rank_at_tolerance=rank)
            return u @ vh, vh[:rank].T.contiguous()

        def translate(rotation):
            return target_mean + ((donor_vectors - source_mean) @ rotation) * scale

        def evaluate(name, values):
            results = []
            for rows, _ in run_arm(model, tokenizer, fresh, cases, planned, values):
                for row in rows:
                    row["scored"] = row["case"] in scored_cases
                write("batch", arm=name, results=rows)
                results.extend(row for row in rows if row["scored"])
            summary = summarize(results, cases, fresh)
            write("arm", arm=name, summary=summary)
            print(f"{name} {summary['primary_flips']}/{summary['primary_pairs']} primary | "
                  f"{summary['both_follow']}/{summary['two_donor_cases']} both follow | "
                  f"{summary['intended']} intended vs {summary['crossed']} crossed", flush=True)
            return summary["primary_flips"]

        print("Fitting the paired map", flush=True)
        rotation, basis = fit_rotation("mapped", list(range(len(fit))))
        mapped = translate(rotation)
        del rotation
        native = states["small"][donor_indices].float()
        mapped_score = evaluate("mapped", mapped)
        native_score = evaluate("native", native)
        evaluate("native_projected", target_mean + ((native - target_mean) @ basis) @ basis.T)
        scores = {"shuffled": [], "random_norm_matched": []}
        mapped_edit_norm = (mapped.to(states["small"].dtype).float() - clean_recipient).norm(dim=1, keepdim=True)
        for seed in CONTROL_SEEDS:
            print(f"Running shuffled and random controls for seed {seed}", flush=True)
            name = f"shuffled_{seed}"
            rotation, _ = fit_rotation(name, shuffled_indices(fit, seed))
            scores["shuffled"].append(evaluate(name, translate(rotation)))
            del rotation

            samples = torch.randn((x.shape[1], y.shape[1]), generator=torch.Generator().manual_seed(seed))
            axes, triangular = torch.linalg.qr(samples, mode="reduced")
            random_delta = translate(axes * triangular.diag().sign()) - clean_recipient
            random_norm = random_delta.norm(dim=1, keepdim=True).clamp_min(torch.finfo(random_delta.dtype).tiny)
            scores["random_norm_matched"].append(evaluate(f"random_norm_matched_{seed}",
                                                          clean_recipient + random_delta * (mapped_edit_norm / random_norm)))
        write("complete", primary_pairs=len(scored_cases), two_donor_cases=two_donor_cases,
              mapped=mapped_score, native=native_score, controls=scores)
        print(f"Primary flip counts out of {len(scored_cases)} | mapped {mapped_score} | native {native_score} | "
              f"shuffled {scores['shuffled']} | random {scores['random_norm_matched']}", flush=True)


if __name__ == "__main__":
    main()
