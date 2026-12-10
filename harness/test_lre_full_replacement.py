"""Evaluate full donor activation replacement with the existing PyTorch hooks."""

import argparse
from collections import defaultdict
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path

import torch
from transformers import AutoTokenizer

from compare_capital_residual import checkpoint_for
from test_platos_key_lre_capped_fit import fit_family
from test_platos_key_lre_followup import (
    BATCH_SIZE, BLOCK, DATA, DIRECTORY, Fact, TOKEN_BUDGET, encode_batch, generate,
    load_model, shuffled_indices, subject_key,
)
from test_platos_key_lre_native_gap import candidate_ids, score_candidates
from test_platos_key_lre_rescue import manifest
from test_platos_key_lre_rescue_strength import audit_grade, net_outcome, prepare


CONTROL_SEEDS = (101, 211)
PREVIOUS_SEARCH = DIRECTORY / "platos_key_easysteer_search/report.jsonl"
REFERENCE_STRENGTH = 0.25
LIMIT_PER_RELATION = 64
RANK_LIMIT = 50


def order(value):
    return hashlib.sha256(f"full-replacement-1:{value}".encode()).digest()


def prepare_cohort(cache):
    specs, fit, anchors, development, previous_test, _ = prepare(cache)
    original = manifest(DIRECTORY / "platos_key_lre_swaps.jsonl")
    followup = manifest(DIRECTORY / "platos_key_lre_followup_retry1.jsonl")
    comparison = manifest(DIRECTORY / "platos_key_lre_fit_comparison.jsonl")
    capped = manifest(DIRECTORY / "platos_key_lre_capped_fit.jsonl")
    rescue = manifest(DIRECTORY / "platos_key_lre_rescue.jsonl")
    search = manifest(PREVIOUS_SEARCH)
    used = {subject_key(f.subject) for f in fit + development + previous_test}
    for group in (*original["splits"].values(), followup["fresh"], comparison["extra_fit"], comparison["test"],
                  capped["test"], rescue["facts"], *search["facts"].values()):
        used.update(subject_key(row["subject"]) for row in group)

    facts, relations = [], {}
    for filename, digest in sorted(original["file_hashes"].items()):
        path = DATA / filename
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError(f"Changed relation data: {path}")
        relation = json.loads(raw)
        relations[path.stem] = relation
        left, right = relation["prompt_templates_zs"][0].split("{}")
        labels = defaultdict(set)
        for row in relation["samples"]:
            subject, answer = row["subject"].strip(), row["object"].strip()
            if subject_key(subject) and answer:
                labels[subject].add(answer)
        count = 0
        for subject in sorted(labels, key=lambda name: order(f"{path.stem}:{name}")):
            key = subject_key(subject)
            if key in used:
                continue
            used.add(key)
            facts.append(Fact(path.stem, subject, left + subject + right, len(left), tuple(sorted(labels[subject]))))
            count += 1
            if count == LIMIT_PER_RELATION:
                break
    if not facts:
        raise ValueError("No unused Relations subjects remain")
    return specs, fit, anchors, facts, relations, original["file_hashes"]


def diagnostic_inputs(facts, relations):
    test_subjects = {subject_key(fact.subject) for fact in facts}
    answer_pool, example_pool = {}, {}
    for name, relation in relations.items():
        answers = sorted({row["object"].strip() for row in relation["samples"]})
        answer_pool[name] = {subject_key(answer): answer for answer in answers if subject_key(answer)}
        examples = {}
        for sample in relation["samples"]:
            subject, answer = sample["subject"].strip(), sample["object"].strip()
            subject_id, answer_id = subject_key(subject), subject_key(answer)
            if subject_id and subject_id not in test_subjects and answer_id:
                examples.setdefault(subject_id, (subject, answer, answer_id))
        example_pool[name] = [examples[key] for key in sorted(examples, key=lambda key: order(f"example:{name}:{key}"))]

    inputs = []
    for fact in facts:
        relation = relations[fact.relation]
        templates = list(dict.fromkeys(relation["prompt_templates_zs"][1:]))
        gold = {subject_key(answer): answer for answer in fact.answers}
        examples = []
        used_answers = set(gold)
        for subject, answer, answer_id in example_pool[fact.relation]:
            if answer_id not in used_answers:
                examples.append(relation["prompt_templates_zs"][0].format(subject) + " " + answer)
                used_answers.add(answer_id)
            if len(examples) == 3:
                break
        fewshot = "\n".join([*examples, fact.prompt]) if len(examples) == 3 else None
        distractors = sorted(answer_pool[fact.relation].keys() - gold,
                             key=lambda key: order(f"{fact.relation}:{fact.subject}:{key}"))
        choices = [(answer, True) for answer in gold.values()]
        choices.extend((answer_pool[fact.relation][key], False) for key in distractors[:max(0, RANK_LIMIT - len(gold))])
        generation = []
        for template in templates:
            left, right = template.split("{}")
            prompt = left + fact.subject + right
            if prompt != fact.prompt:
                generation.append(("paraphrase", replace(fact, prompt=prompt, subject_start=len(left))))
        if fewshot:
            offset = len(fewshot) - len(fact.prompt)
            generation.append(("three_examples", replace(fact, prompt=fewshot, subject_start=offset + fact.subject_start)))
        inputs.append((generation, choices if distractors and len(gold) < RANK_LIMIT else []))
    return inputs


def scored_rows(raw, facts):
    for i, (row, fact) in enumerate(zip(raw, facts, strict=True)):
        answer = audit_grade(row["text"], row["stop"], fact)
        row.update(fact_index=i, answer=answer, correct=answer is not None)
    return raw


def score_answers(model, tokenizer, fact, choices):
    scores = []
    for start in range(0, len(choices), BATCH_SIZE):
        batch = choices[start:start + BATCH_SIZE]
        labels = {group: [answer for answer, correct in batch if correct == (group == "gold")]
                  for group in ("gold", "distractor")}
        rows, = score_candidates(model, tokenizer, [fact], [labels])
        scores.extend(dict(label=row["label"], gold=row["group"] == "gold", mean_logprob=row["mean_logp"])
                      for row in rows)
    return scores


def recoverability(model, tokenizer, facts, inputs, misses, write):
    tasks = [(i, kind, probe) for i in misses for kind, probe in inputs[i][0]]
    prompts = [probe for _, _, probe in tasks]
    _, raw = generate(model, tokenizer, prompts)
    results = defaultdict(list)
    for (i, kind, probe), row in zip(tasks, scored_rows(raw, prompts), strict=True):
        results[i].append(dict(kind=kind, prompt=probe.prompt, result=row))
    recovered = []
    for i in misses:
        scores = score_answers(model, tokenizer, facts[i], inputs[i][1])
        ranked_first = bool(scores) and max(r["mean_logprob"] for r in scores if r["gold"]) > max(
            r["mean_logprob"] for r in scores if not r["gold"])
        passed = ranked_first or any(probe["result"]["correct"] for probe in results[i])
        if passed:
            recovered.append(i)
        write("recoverability", fact_index=i, probes=results[i], ranking=scores, ranked_first=ranked_first, recovered=passed)
    return recovered


def inspect_inputs(specs, facts, diagnostics):
    for role, spec in specs.items():
        tokenizer = AutoTokenizer.from_pretrained(checkpoint_for(spec), local_files_only=True)
        for start in range(0, len(facts), BATCH_SIZE):
            encode_batch(tokenizer, facts[start:start + BATCH_SIZE], "cpu")
        if role == "small":
            for fact, (generation, choices) in zip(facts, diagnostics, strict=True):
                if generation:
                    encode_batch(tokenizer, [probe for _, probe in generation], "cpu")
                prompt_ids = tokenizer.encode(fact.prompt, add_special_tokens=False)
                for answer, _ in choices:
                    candidate_ids(tokenizer, fact, answer, prompt_ids)
    print(f"Probe coverage | examples={sum(any(kind == 'three_examples' for kind, _ in g) for g, _ in diagnostics)} | "
          f"paraphrases={sum(any(kind == 'paraphrase' for kind, _ in g) for g, _ in diagnostics)} | "
          f"ranking={sum(bool(r) for _, r in diagnostics)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspect", action="store_true", help="Validate cached inputs and tokenization on CPU")
    parser.add_argument("--cache-dir", type=Path, default=DIRECTORY / "platos_key_capped_fit_captures")
    parser.add_argument("--output", type=Path, default=DIRECTORY / "lre_full_replacement_pytorch.jsonl")
    args = parser.parse_args()
    specs, fit, anchors, facts, relations, file_hashes = prepare_cohort(args.cache_dir)
    diagnostics = diagnostic_inputs(facts, relations)
    print(f"Frozen block {BLOCK} to {BLOCK} | {len(fit)} fit facts | {len(facts)} test subjects", flush=True)
    if args.inspect:
        inspect_inputs(specs, facts, diagnostics)
        return

    with args.output.open("x", encoding="utf-8", buffering=1) as log:
        def write(kind, **row):
            print(json.dumps(dict(kind=kind, **row), ensure_ascii=False, allow_nan=False), file=log)

        write("manifest", runtime="PyTorch", models=specs, block=BLOCK, fit=[asdict(f) for f in fit],
              facts=[asdict(f) for f in facts], controls=CONTROL_SEEDS, reference_strength=REFERENCE_STRENGTH,
              file_hashes=file_hashes, token_budget=TOKEN_BUDGET, batch_size=BATCH_SIZE,
              rank_limit=RANK_LIMIT, rank_score="mean answer token log probability",
              source_hashes={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (
                  Path(__file__), DIRECTORY / "find_donor_patch.py", DIRECTORY / "test_platos_key_lre_swaps.py",
                  DIRECTORY / "test_platos_key_lre_capped_fit.py", DIRECTORY / "test_platos_key_lre_native_gap.py")})

        print("Capturing 8B donor activations", flush=True)
        model, tokenizer = load_model(specs["large"])
        states, raw = generate(model, tokenizer, facts, (BLOCK,))
        donor = scored_rows(raw, facts)
        donor_states = states[BLOCK]
        write("donor", results=donor)
        del model
        torch.cuda.empty_cache()

        print("Scoring clean 1.7B", flush=True)
        model, tokenizer = load_model(specs["small"])
        states, raw = generate(model, tokenizer, facts, (BLOCK,))
        clean = scored_rows(raw, facts)
        write("clean", results=clean)
        recipient = states[BLOCK].float()
        misses = [i for i, row in enumerate(clean) if not row["correct"]]
        guards = [i for i, row in enumerate(clean) if row["correct"]]
        donor_correct_misses = [i for i in misses if donor[i]["correct"]]

        fit_map, _ = fit_family(anchors["large"], anchors["small"], donor_states)
        mapped, stats = fit_map(False)
        write("fit", rank=stats["rank_at_tolerance"], scale=stats["scale"])
        edit_norm = (mapped - recipient).norm(dim=1, keepdim=True)
        outcomes = {}

        def evaluate(name, replacements):
            _, raw = generate(model, tokenizer, facts, patch=(BLOCK, replacements))
            rows = scored_rows(raw, facts)
            outcomes[name] = [row["correct"] for row in rows]
            summary = net_outcome(outcomes[name], misses, guards)
            write("arm", arm=name, summary=summary, results=rows)
            print(f"{name} | {sum(outcomes[name])}/{len(facts)} correct | {summary['rescued']} rescued | "
                  f"{summary['lost']} lost | net {summary['net']:+d}", flush=True)
            return summary

        summaries = {"full": evaluate("full", mapped),
                     "quarter": evaluate("quarter", recipient.lerp(mapped, REFERENCE_STRENGTH))}
        for seed in CONTROL_SEEDS:
            permutation = shuffled_indices(fit, seed)
            shuffled, _ = fit_map(False, permutation=permutation)
            random = torch.randn(recipient.shape, generator=torch.Generator().manual_seed(seed))
            for name, change in ((f"shuffled_{seed}", shuffled - recipient), (f"random_{seed}", random)):
                edits = change * (edit_norm / change.norm(dim=1, keepdim=True).clamp_min(1e-30))
                summaries[name] = evaluate(name, recipient + edits)

        print(f"Checking recoverability on {len(misses)} clean misses", flush=True)
        recovered = recoverability(model, tokenizer, facts, diagnostics, misses, write)
        dark = sorted(set(donor_correct_misses).intersection(recovered))
        groups = dict(donor_correct_misses=donor_correct_misses, recoverable_misses=recovered, dark_memories=dark)
        group_counts = {group: {name: sum(answers[i] for i in ids) for name, answers in outcomes.items()}
                        for group, ids in groups.items()}
        best_control = max(s["net"] for name, s in summaries.items() if name.startswith(("shuffled_", "random_")))
        write("complete", total=len(facts), clean_8b=sum(row["correct"] for row in donor), clean_1_7b=len(guards),
              arms=summaries, groups=groups, group_rescues=group_counts,
              full_beats_clean_and_controls=summaries["full"]["net"] > max(0, best_control),
              full_minus_quarter=summaries["full"]["net"] - summaries["quarter"]["net"])
        print(f"Dark memories {len(dark)}/{len(donor_correct_misses)} donor-correct misses | "
              f"full rescued {group_counts['dark_memories']['full']}/{len(dark)} | report {args.output}", flush=True)


if __name__ == "__main__":
    main()
