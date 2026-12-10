"""Test mapped 8B activations at the subject and final prompt token."""

import argparse
from collections import defaultdict
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch
from transformers import AutoTokenizer

from compare_capital_residual import checkpoint_for
from test_lre_full_replacement import CONTROL_SEEDS, PREVIOUS_SEARCH, order, prepare_cohort, scored_rows
from test_lre_patch_positions import generate
from test_platos_key_lre_capped_fit import fit_family
from test_platos_key_lre_followup import BATCH_SIZE, BLOCK, DIRECTORY, Fact, encode_batch, load_model, shuffled_indices, subject_key
from test_platos_key_lre_rescue import manifest
from test_platos_key_lre_rescue_strength import net_outcome, prepare


SITE_REPORT = DIRECTORY / "lre_patch_positions.jsonl"
SITE_REPORT_SHA256 = "e784672d0eb3aa3f6d0d5dba1c3d7833fe3d5e3d1625dfb165f9fb0c640815a8"
SITES = ("subject", "final")
LAYOUTS = {"subject": (0,), "final": (1,), "both": (0, 1)}
FRESH_LIMIT = 24


def inputs(cache_dir):
    raw = SITE_REPORT.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SITE_REPORT_SHA256:
        raise ValueError("The completed position diagnostic has changed")
    records = [json.loads(line) for line in raw.splitlines()]
    if records[-1]["kind"] != "complete":
        raise ValueError("The native position diagnostic is incomplete")
    diagnostic = [Fact(**row) for row in records[0]["facts"]]
    specs, fit, subject_fit, previous, relations, file_hashes = prepare_cohort(cache_dir)
    if records[0]["model"] != specs["small"] or records[0]["block"] != BLOCK:
        raise ValueError("The diagnostic used a different recipient or block")

    _, _, _, development, earlier_test, _ = prepare(cache_dir)
    used = {subject_key(f.subject) for f in fit + development + earlier_test + previous + diagnostic}
    original = manifest(DIRECTORY / "platos_key_lre_swaps.jsonl")
    comparison = manifest(DIRECTORY / "platos_key_lre_fit_comparison.jsonl")
    groups = (*original["splits"].values(), manifest(DIRECTORY / "platos_key_lre_followup_retry1.jsonl")["fresh"],
              comparison["extra_fit"], comparison["test"], manifest(DIRECTORY / "platos_key_lre_capped_fit.jsonl")["test"],
              manifest(DIRECTORY / "platos_key_lre_rescue.jsonl")["facts"], *manifest(PREVIOUS_SEARCH)["facts"].values())
    used.update(subject_key(row["subject"]) for group in groups for row in group)
    fresh = []
    for name, relation in relations.items():
        left, right = relation["prompt_templates_zs"][0].split("{}")
        answers = defaultdict(set)
        for row in relation["samples"]:
            subject, answer = row["subject"].strip(), row["object"].strip()
            if subject_key(subject) and answer:
                answers[subject].add(answer)
        count = 0
        for subject in sorted(answers, key=lambda s: order(f"donor-positions:{name}:{s}")):
            key = subject_key(subject)
            if key in used:
                continue
            used.add(key)
            fresh.append(Fact(name, subject, left + subject + right, len(left), tuple(sorted(answers[subject]))))
            count += 1
            if count == FRESH_LIMIT:
                break
    if not fresh:
        raise ValueError("No untested subjects remain in the pinned data")
    return specs, fit, subject_fit, dict(diagnostic=diagnostic, fresh=fresh), file_hashes


def batches(tokenizer, facts):
    return [(facts[start:start + BATCH_SIZE], encode_batch(tokenizer, facts[start:start + BATCH_SIZE], "cpu"))
            for start in range(0, len(facts), BATCH_SIZE)]


@torch.inference_mode()
def capture_final_fit(model, fit_batches):
    captured = []

    def capture(_module, _args, output):
        captured.append(output[:, -1].cpu())

    handle = model.model.layers[BLOCK - 1].register_forward_hook(capture)
    try:
        for _, (ids, attention, _) in fit_batches:
            model(input_ids=ids.to(model.device), attention_mask=attention.to(model.device), use_cache=False, logits_to_keep=1)
    finally:
        handle.remove()
    if len(captured) != len(fit_batches):
        raise RuntimeError("Expected exactly one training capture per batch")
    return torch.cat(captured)


def baseline(model, tokenizer, encoded):
    rows, vectors = [], []
    for facts, batch in encoded:
        raw, hidden = generate(model, tokenizer, batch, capture=True)
        positions = batch[2]
        vectors.append(torch.stack((hidden[torch.arange(len(facts)), positions], hidden[:, -1]), dim=1))
        rows.extend(raw)
    return scored_rows(rows, [f for facts, _ in encoded for f in facts]), torch.cat(vectors).float()


def patch_batch(batch, changes, layout):
    ids, _, subjects = batch
    mask = torch.zeros(ids.shape, dtype=torch.bool)
    values = []
    for row, subject in enumerate(subjects.tolist()):
        positions = (subject, ids.shape[1] - 1)
        # The final map supplies the value if the last subject token is also the final token.
        edits = {positions[site]: changes[row, site] for site in layout}
        for index, value in sorted(edits.items()):
            mask[row, index] = True
            values.append(value)
    return mask, torch.stack(values)


def matched_control(recipient, mapped, direction):
    norm = (mapped - recipient).norm(dim=-1, keepdim=True)
    return recipient + direction * (norm / direction.norm(dim=-1, keepdim=True).clamp_min(1e-30))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspect", action="store_true", help="Check frozen inputs and patch positions on CPU")
    parser.add_argument("--cache-dir", type=Path, default=DIRECTORY / "platos_key_capped_fit_captures")
    parser.add_argument("--output", type=Path, default=DIRECTORY / "lre_donor_positions.jsonl")
    args = parser.parse_args()
    specs, fit, subject_fit, cohorts, file_hashes = inputs(args.cache_dir)
    print(f"8B → 1.7B at block {BLOCK} | fit={len(fit)} | " + " | ".join(f"{k}={len(v)}" for k, v in cohorts.items()), flush=True)
    if args.inspect:
        for spec in specs.values():
            tokenizer = AutoTokenizer.from_pretrained(checkpoint_for(spec), local_files_only=True)
            for split in (fit, *cohorts.values()):
                batches(tokenizer, split)
        return

    with args.output.open("x", encoding="utf-8", buffering=1) as log:
        def write(kind, **row):
            print(json.dumps(dict(kind=kind, **row), ensure_ascii=False, allow_nan=False), file=log)

        write("manifest", models=specs, block=BLOCK, fit=[asdict(f) for f in fit], file_hashes=file_hashes,
              cohorts={name: [asdict(f) for f in facts] for name, facts in cohorts.items()},
              subject_map="cached subject fit", final_map="final token of the same fitting prompts", seeds=CONTROL_SEEDS,
              reference_sha256=SITE_REPORT_SHA256, script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        vectors, final_fit, clean = {}, {}, {}
        for role in ("large", "small"):
            spec = specs[role]
            print(f"Capturing {role} model", flush=True)
            started = perf_counter()
            model, tokenizer = load_model(spec)
            torch.cuda.synchronize()
            write("load", role=role, seconds=perf_counter() - started)
            started = perf_counter()
            final_fit[role] = capture_final_fit(model, batches(tokenizer, fit))
            write("fit_capture", role=role, seconds=perf_counter() - started)
            encoded = {name: batches(tokenizer, facts) for name, facts in cohorts.items()}
            vectors[role], clean[role] = {}, {}
            for name, cohort_batches in encoded.items():
                rows, vectors[role][name] = baseline(model, tokenizer, cohort_batches)
                clean[role][name] = rows
                write("clean", role=role, cohort=name, results=rows)
            if role == "large":
                del model
                torch.cuda.empty_cache()

        donor = torch.cat([vectors["large"][name] for name in cohorts])
        recipient = torch.cat([vectors["small"][name] for name in cohorts])
        fits = [fit_family(anchors["large"], anchors["small"], donor[:, i])[0]
                for i, anchors in enumerate((subject_fit, final_fit))]

        def translate(seed=None):
            permutation = None if seed is None else shuffled_indices(fit, seed)
            mapped = []
            for site, fit_map in zip(SITES, fits, strict=True):
                started = perf_counter()
                vector, stats = fit_map(False, permutation=permutation)
                mapped.append(vector)
                write("fit", site=site, shuffle_seed=seed, seconds=perf_counter() - started,
                      rank=stats["rank_at_tolerance"], scale=stats["scale"])
            return torch.stack(mapped, dim=1)

        mapped = translate()
        controls = {}
        for seed in CONTROL_SEEDS:
            shuffled = translate(seed)
            controls[f"shuffled_{seed}"] = matched_control(recipient, mapped, shuffled - recipient)
            noise = torch.randn(recipient.shape, generator=torch.Generator().manual_seed(seed))
            controls[f"random_{seed}"] = matched_control(recipient, mapped, noise)

        offset = 0
        results = {}
        for name, facts in cohorts.items():
            results[name] = {}
            rows = clean["small"][name]
            misses = [i for i, row in enumerate(rows) if not row["correct"]]
            guards = [i for i, row in enumerate(rows) if row["correct"]]
            donor_correct = [i for i in misses if clean["large"][name][i]["correct"]]
            print(f"{name} | clean {len(guards)}/{len(facts)} | {len(donor_correct)} donor-correct misses", flush=True)
            for layout, positions in LAYOUTS.items():
                results[name][layout] = {}
                for variant, replacements in {"mapped": mapped, **controls}.items():
                    started = perf_counter()
                    raw = []
                    cursor = offset
                    for batch_facts, batch in encoded[name]:
                        end = cursor + len(batch_facts)
                        patch = patch_batch(batch, replacements[cursor:end], positions)
                        generated, _ = generate(model, tokenizer, batch, replacements=patch)
                        raw.extend(generated)
                        cursor = end
                    rows = scored_rows(raw, facts)
                    correct = [row["correct"] for row in rows]
                    summary = net_outcome(correct, misses, guards)
                    rescue = sum(correct[i] for i in donor_correct)
                    results[name][layout][variant] = summary | {"donor_correct_rescues": rescue}
                    write("arm", cohort=name, layout=layout, variant=variant, summary=summary, results=rows,
                          donor_correct_rescues=rescue, seconds=perf_counter() - started)
                    print(f"{name} {layout} {variant} | {summary['rescued']} rescued | {summary['lost']} lost | "
                          f"net {summary['net']:+d} | donor-correct rescues {rescue}/{len(donor_correct)}", flush=True)
            offset += len(facts)
        fresh = results["fresh"]
        subject_net = fresh["subject"]["mapped"]["net"]
        improves = {layout: fresh[layout]["mapped"]["net"] > max(
            0, subject_net, *(fresh[layout][control]["net"] for control in controls)) for layout in ("final", "both")}
        write("complete", cohort_sizes={name: len(facts) for name, facts in cohorts.items()}, results=results,
              improves_net_over_clean_subject_and_controls=improves)
        print(f"Complete | report {args.output}", flush=True)


if __name__ == "__main__":
    main()
