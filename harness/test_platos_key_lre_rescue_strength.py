"""Select an edit strength on the rescue pilot and evaluate it on fresh subjects."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import re

import torch
from transformers import AutoTokenizer

from audit_platos_key_scoring import QUOTES
from compare_capital_residual import checkpoint_for
from test_platos_key_lre_capped_fit import fit_family
from test_platos_key_lre_followup import (
    BATCH_SIZE, BLOCK, CONTROL_SEEDS, DATA, DATA_REVISION, DIRECTORY, TOKEN_BUDGET, Fact,
    encode_batch, generate, grade, load_model, run_arm, shuffled_indices, subject_key,
)
from test_platos_key_lre_rescue import RANDOM_SEEDS, manifest, prepare_trials, select_cohort


PILOT = DIRECTORY / "platos_key_lre_rescue.jsonl"
PILOT_HASH = "1868486c7f938ec9dfc4c31e94d83f8a4b790595371e507f28466956f6e6d210"
DOSES = (0.125, 0.25, 0.5, 0.75, 1.0)
TEST_LIMIT = 72
SEED = "rescue-strength-1"
COMPANY_SUFFIXES = ("Inc", "Ltd", "LLC", "Corp", "PLC")


def audit_grade(text, stop, fact):
    """Accept a leading answer, or an explicitly selected option in a generated quiz."""
    answer = text.lstrip().lstrip(QUOTES)
    aliases = tuple(fact.answers)
    if fact.relation == "landmark_on_continent":
        answer = re.sub(r"^the continent of ", "", answer, flags=re.IGNORECASE)
    if fact.relation == "product_by_company":
        aliases += tuple(f"{name} {suffix}" for name in aliases for suffix in COMPANY_SUFFIXES)
    direct = grade(answer, stop, aliases)
    if direct is not None:
        return direct

    # An option list alone or an unfinished answer marker earns no credit.
    if not re.match(r"^(?:_{2,}\.?[ \t]*\n|[A-D][.)][ \t]+)", text.lstrip()):
        return None
    selected = list(re.finditer(r"^Answer:[ \t]*([A-D])[.)]?[ \t]*$", text, flags=re.MULTILINE | re.IGNORECASE))
    if len(selected) != 1:
        return None
    options = re.findall(r"^([A-D])[.)][ \t]+([^\n]+)$", text[:selected[0].start()], flags=re.MULTILINE)
    if len(options) < 2 or len({letter for letter, _ in options}) != len(options):
        return None
    choice = dict(options).get(selected[0][1].upper())
    if choice is None:
        return None
    if fact.relation == "landmark_on_continent":
        choice = re.sub(r"^the continent of ", "", choice, flags=re.IGNORECASE)
    return grade(choice, "eos", aliases)


def prepare(cache_dir):
    raw = PILOT.read_bytes()
    if hashlib.sha256(raw).hexdigest() != PILOT_HASH:
        raise ValueError("The pilot log differs from the reviewed rescue run")
    rows = [json.loads(line) for line in raw.splitlines()]
    specs, fit, anchors, pilot_facts, _ = prepare_trials(cache_dir)
    if rows[0]["facts"] != [asdict(f) | {"answers": list(f.answers)} for f in pilot_facts]:
        raise ValueError("The pilot cohort differs from the saved prompt and answer labels")
    selection = next(r for r in rows if r["kind"] == "selection")
    development = [pilot_facts[i] for i in selection["trial_ids"]]

    # Exclude candidate subjects as well as subjects that reached an intervention.
    original = manifest(DIRECTORY / "platos_key_lre_swaps.jsonl")
    followup = manifest(DIRECTORY / "platos_key_lre_followup_retry1.jsonl")
    comparison = manifest(DIRECTORY / "platos_key_lre_fit_comparison.jsonl")
    capped = manifest(DIRECTORY / "platos_key_lre_capped_fit.jsonl")
    groups = [*original["splits"].values(), followup["fresh"], comparison["extra_fit"], comparison["test"],
              capped["test"], rows[0]["facts"]]
    used = {subject_key(f["subject"]) for group in groups for f in group}
    fresh = []
    for name in sorted(original["file_hashes"]):
        path = DATA / name
        relation = json.loads(path.read_bytes())
        before, after = relation["prompt_templates_zs"][0].split("{}")
        labels = {}
        for sample in relation["samples"]:
            subject = sample["subject"].strip()
            key = subject_key(subject)
            if key and key not in used:
                labels.setdefault(subject, set()).add(sample["object"].strip())
        ordered = sorted(labels, key=lambda s: hashlib.sha256(f"{SEED}:{path.stem}:{s}".encode()).digest())
        count = 0
        for subject in ordered:
            key = subject_key(subject)
            if key in used:
                continue
            used.add(key)
            fresh.append(Fact(path.stem, subject, before + subject + after, len(before), tuple(sorted(labels[subject]))))
            count += 1
            if count == TEST_LIMIT:
                break
    return specs, fit, anchors, development, fresh, rows


def net_outcome(answers, misses, guards):
    rescued = sum(answers[i] for i in misses)
    lost = sum(not answers[i] for i in guards)
    return dict(rescued=rescued, misses=len(misses), lost=lost, guards=len(guards), net=rescued-lost)


def assess(stage, facts, specs, fit, anchors, write, frozen_dose=None):
    """Use one fixed prompt layout within a cohort and one full-map fit."""
    clean = {}
    for role in ("large", "small"):
        print(f"{stage} | screening {len(facts)} prompts with {specs[role]['name']}", flush=True)
        model, tokenizer = load_model(specs[role])
        vectors, responses = generate(model, tokenizer, facts, (BLOCK,) if role == "large" else ())
        for fact, row in zip(facts, responses, strict=True):
            row["audited_answer"] = audit_grade(row["text"], row["stop"], fact)
            row["correct"] = row["audited_answer"] is not None
        clean[role] = responses
        write("screen", stage=stage, model=role, results=responses)
        if role == "large":
            donor_states = vectors[BLOCK]
            del model
            torch.cuda.empty_cache()

    misses, guards = select_cohort(facts, clean)
    ids = misses + guards
    if not misses or not guards:
        write("decision", stage=stage, result="insufficient_baseline_coverage", misses=len(misses), guards=len(guards))
        return None, {}
    cases, planned = [(i, [i]) for i in ids], [(j, 0) for j in range(len(ids))]
    live, correct = [], {}
    for rows, original in run_arm(model, tokenizer, facts, cases, planned):
        live.append(original)
        for row in rows:
            i = ids[row["case"]]
            row["fact_index"] = i
            row["audited_answer"] = audit_grade(row["text"], row["stop"], facts[i])
            correct[i] = row["audited_answer"] is not None
        write("baseline", stage=stage, results=rows)
    misses = [i for i in misses if not correct[i]]
    guards = [i for i in guards if correct[i]]
    write("selection", stage=stage, ids=ids, misses=misses, guards=guards,
          excluded=sorted(set(ids) - set(misses) - set(guards)))
    print(f"{stage} | verified misses {len(misses)} | verified guards {len(guards)}", flush=True)
    if not misses or not guards:
        write("decision", stage=stage, result="insufficient_verified_coverage")
        return None, {}

    live = torch.cat(live)
    state = live.float()
    fit_map, translate = fit_family(anchors["large"], anchors["small"], donor_states[ids])
    full, stats = fit_map(False)
    write("fit", stage=stage, scale=stats["scale"], singular_values=stats["singular_values"])
    scores = {}

    def evaluate(arm, replacement):
        answers = {}
        for rows, _ in run_arm(model, tokenizer, facts, cases, planned, replacement):
            for row in rows:
                i = ids[row["case"]]
                row["fact_index"] = i
                row["audited_answer"] = audit_grade(row["text"], row["stop"], facts[i])
                answers[i] = row["audited_answer"] is not None
            write("batch", stage=stage, arm=arm, results=rows)
        summary = net_outcome(answers, misses, guards)
        scores[arm] = summary
        write("arm", stage=stage, arm=arm, summary=summary)
        print(f"{stage} {arm} | {summary['rescued']}/{len(misses)} rescued | "
              f"{summary['lost']}/{len(guards)} lost | net {summary['net']:+d}", flush=True)
        return summary["net"]

    if frozen_dose is None:
        # With equal net gains, use the smaller edit.
        net = {dose: evaluate(f"mapped_{dose:g}", torch.lerp(state, full, dose)) for dose in DOSES}
        dose = max(DOSES, key=lambda value: (net[value], -value))
        if net[dose] <= 0:
            write("decision", stage=stage, result="no_positive_net_dose", best_dose=dose, best_net=net[dose])
            return None, scores
    else:
        dose = frozen_dose
        evaluate(f"mapped_{dose:g}", torch.lerp(state, full, dose))

    target = torch.lerp(state, full, dose).to(live)
    target_norm = (target.float() - state).norm(dim=1, keepdim=True)

    def match_norm(value):
        delta = value - state
        length = delta.norm(dim=1, keepdim=True).clamp_min(torch.finfo(delta.dtype).tiny)
        return state + delta * (target_norm / length)

    for seed in CONTROL_SEEDS:
        shuffled, _ = fit_map(False, shuffled_indices(fit, seed))
        evaluate(f"shuffled_{seed}", match_norm(shuffled))
    dims = anchors["large"].shape[1], anchors["small"].shape[1]
    for seed in RANDOM_SEEDS:
        random = torch.randn(dims, generator=torch.Generator().manual_seed(seed))
        axes, triangular = torch.linalg.qr(random, mode="reduced")
        evaluate(f"random_{seed}", match_norm(translate(axes * triangular.diag().sign())))
    return dose, scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspect", action="store_true", help="Check the frozen inputs and tokenizer positions on CPU")
    parser.add_argument("--cache-dir", type=Path, default=DIRECTORY / "platos_key_capped_fit_captures")
    parser.add_argument("--output", type=Path, default=DIRECTORY / "platos_key_lre_rescue_strength.jsonl")
    args = parser.parse_args()
    specs, fit, anchors, development, fresh, pilot = prepare(args.cache_dir)
    print(f"Frozen fit {len(fit)} | development prompts {len(development)} | fresh test candidates {len(fresh)}", flush=True)
    if args.inspect:
        for spec in specs.values():
            tokenizer = AutoTokenizer.from_pretrained(checkpoint_for(spec), local_files_only=True)
            for facts in (development, fresh):
                for start in range(0, len(facts), BATCH_SIZE):
                    encode_batch(tokenizer, facts[start:start + BATCH_SIZE], "cpu")
        return

    with args.output.open("x", encoding="utf-8", buffering=1) as log:
        def write(kind, **record):
            print(json.dumps(dict(kind=kind, **record), ensure_ascii=False, allow_nan=False), file=log)

        write("manifest", pilot_sha256=PILOT_HASH, dataset_revision=DATA_REVISION, models=specs, block=BLOCK,
              script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), seed=SEED,
              token_budget=TOKEN_BUDGET, doses=DOSES, development=[asdict(f) for f in development],
              fresh=[asdict(f) for f in fresh], shuffle_seeds=CONTROL_SEEDS, random_seeds=RANDOM_SEEDS,
              grader="first answer or explicit multiple-choice selection, with continent prefix and legal company suffixes")
        old_ids = next(row["trial_ids"] for row in pilot if row["kind"] == "selection")
        for row in pilot:
            if row["kind"] == "batch" and row["arm"] == "mapped":
                for result in row["results"]:
                    i = result["case"]
                    assert old_ids[i] == result["fact_index"]
                    answer = audit_grade(result["text"], result["stop"], development[i])
                    if (answer is None) != (result["matched_answer"] is None):
                        write("grader_change", case=i, prior=result["matched_answer"], audited=answer,
                              text=result["text"])

        dose, dev = assess("development", development, specs, fit, anchors, write)
        if dose is None:
            print("Development produced no qualifying strength. Fresh prompts remain unevaluated.", flush=True)
            write("complete", frozen_dose=None, development=dev)
            return
        write("freeze", dose=dose)
        print(f"Frozen strength {dose:g} | opening fresh test", flush=True)
        _, test = assess("test", fresh, specs, fit, anchors, write, dose)
        write("complete", frozen_dose=dose, development=dev, test=test)


if __name__ == "__main__":
    main()
