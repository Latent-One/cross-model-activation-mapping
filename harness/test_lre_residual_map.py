"""Test whether 8B predicts a useful 1.7B recall edit within one relation."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import torch
from safetensors.torch import safe_open, save
from transformers import AutoTokenizer

from compare_capital_residual import checkpoint_for
from find_donor_patch import run_batch
from test_lre_donor_positions import batches, matched_control
from test_lre_full_replacement import CONTROL_SEEDS, PREVIOUS_SEARCH, order, prepare_cohort, scored_rows
from test_platos_key_lre_capped_fit import fit_family
from test_platos_key_lre_followup import BLOCK, DIRECTORY, TOKEN_BUDGET, Fact, load_model, shuffled_indices, subject_key
from test_platos_key_lre_rescue import manifest
from test_platos_key_lre_rescue_strength import net_outcome, prepare


RELATION = "landmark_in_country"
HOLDOUT_LIMIT = 64
REFERENCE = DIRECTORY / "lre_recall_target_map.jsonl"
REFERENCE_SHA256 = "6f2d37981a9be39162d0dee0c67c2f6834c2ac30c2edc536f32bf02ecd5cae74"


def inputs(cache):
    raw = REFERENCE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != REFERENCE_SHA256:
        raise ValueError("The completed recall-target report changed")
    reference = [json.loads(line) for line in raw.splitlines()]
    position_run = [json.loads(line) for line in (DIRECTORY / "lre_donor_positions.jsonl").read_bytes().splitlines()]
    full_run = [json.loads(line) for line in (DIRECTORY / "lre_full_replacement_pytorch.jsonl").read_bytes().splitlines()]
    specs, fit, _, previous, relations, hashes = prepare_cohort(cache)
    if reference[0]["models"] != specs or reference[0]["block"] != BLOCK or reference[0]["file_hashes"] != hashes:
        raise ValueError("Reference model, block, or data revision differs")

    _, _, _, development, old_test, _ = prepare(cache)
    first = manifest(DIRECTORY / "platos_key_lre_swaps.jsonl")
    comparison = manifest(DIRECTORY / "platos_key_lre_fit_comparison.jsonl")
    examined = (*first["splits"].values(), manifest(DIRECTORY / "platos_key_lre_followup_retry1.jsonl")["fresh"],
                comparison["extra_fit"], comparison["test"], manifest(DIRECTORY / "platos_key_lre_capped_fit.jsonl")["test"],
                manifest(DIRECTORY / "platos_key_lre_rescue.jsonl")["facts"], *manifest(PREVIOUS_SEARCH)["facts"].values(),
                *position_run[0]["cohorts"].values(), reference[0]["fresh"], reference[0]["candidates"])
    seen = {subject_key(f.subject) for f in fit + development + old_test + previous}
    seen.update(subject_key(row["subject"]) for group in examined for row in group)

    def clean(rows, kind, **filters):
        return next(r for r in rows if r["kind"] == kind and all(r.get(k) == v for k, v in filters.items()))

    pools = (
        (reference[0]["candidates"], clean(reference, "donor")["training"], clean(reference, "selection")["direct"]),
        (reference[0]["fresh"], clean(reference, "donor")["test"], clean(reference, "clean")["results"]),
        (position_run[0]["cohorts"]["fresh"], clean(position_run, "clean", role="large", cohort="fresh")["results"],
         clean(position_run, "clean", role="small", cohort="fresh")["results"]),
        (full_run[0]["facts"], clean(full_run, "donor")["results"], clean(full_run, "clean")["results"]),
    )
    candidates = {}
    for facts, donor, recipient in pools:
        for fact, source, target in zip(facts, donor, recipient, strict=True):
            if fact["relation"] == RELATION and source["correct"] and not target["correct"]:
                candidates.setdefault(subject_key(fact["subject"]), Fact(**fact))
    fitting = list(candidates.values())
    relation = relations[RELATION]
    left, right = relation["prompt_templates_zs"][0].split("{}")
    alternatives = []
    for i, fact in enumerate(fitting):
        for template in dict.fromkeys(relation["prompt_templates_zs"][1:]):
            start, end = template.split("{}")
            prompt = start + fact.subject + end
            if prompt != fact.prompt:
                alternatives.append((i, replace(fact, prompt=prompt, subject_start=len(start))))

    labels = defaultdict(set)
    for row in relation["samples"]:
        subject, answer = row["subject"].strip(), row["object"].strip()
        if subject_key(subject) and answer:
            labels[subject].add(answer)
    holdout = []
    seen.update(candidates)
    for subject in sorted(labels, key=lambda s: order(f"residual-map:{s}")):
        key = subject_key(subject)
        if key in seen:
            continue
        seen.add(key)
        holdout.append(Fact(RELATION, subject, left + subject + right, len(left), tuple(sorted(labels[subject]))))
        if len(holdout) == HOLDOUT_LIMIT:
            break
    if not fitting or not alternatives or not holdout:
        raise ValueError("No fitting prompts, paraphrases, or untouched holdout subjects in the selected relation")
    return specs, fitting, alternatives, holdout, hashes


def run_final(model, tokenizer, encoded, *, capture=False, replacement=None):
    completions, states, all_facts = [], [], []
    start = 0
    for facts, (ids, attention, subjects) in encoded:
        end = start + len(facts)
        positions = torch.full_like(subjects, ids.shape[1] - 1, device=model.device)
        edit = None if replacement is None else (BLOCK, replacement[start:end].to(model.device))
        capture_blocks = (BLOCK,) if capture else ()
        vectors, outputs = run_batch(model, tokenizer, ids.to(model.device), attention.to(model.device), positions,
                                     capture_blocks, edit, True, replace=edit is not None)
        if capture:
            states.append(vectors[BLOCK])
        for tokens in outputs:
            eos = tokenizer.eos_token_id in tokens
            if eos:
                tokens = tokens[:tokens.index(tokenizer.eos_token_id)]
            completions.append(dict(text=tokenizer.decode(tokens, skip_special_tokens=True),
                                    stop="eos" if eos else "token_limit"))
        all_facts.extend(facts)
        start = end
    return scored_rows(completions, all_facts), torch.cat(states).float() if capture else None


def donor_captures(spec, fitting, holdout, cache, key, write):
    if cache.exists():
        with safe_open(cache, framework="pt", device="cpu") as file:
            meta = file.metadata()
            if meta["key"] != key:
                raise ValueError("Donor cache fingerprint differs from this run")
            return json.loads(meta["fit_clean"]), file.get_tensor("fit"), json.loads(meta["test_clean"]), file.get_tensor("test")
    started = perf_counter()
    model, tokenizer = load_model(spec)
    torch.cuda.synchronize()
    write("load", role="large", seconds=perf_counter() - started)
    started = perf_counter()
    fit_clean, fit_vectors = run_final(model, tokenizer, batches(tokenizer, fitting), capture=True)
    test_clean, test_vectors = run_final(model, tokenizer, batches(tokenizer, holdout), capture=True)
    write("capture", role="large", seconds=perf_counter() - started)
    del model
    torch.cuda.empty_cache()
    payload = save({"fit": fit_vectors, "test": test_vectors}, metadata={"key": key,
                   "fit_clean": json.dumps(fit_clean), "test_clean": json.dumps(test_clean)})
    with NamedTemporaryFile(dir=cache.parent) as stream:
        stream.write(payload)
        stream.flush()
        try:
            cache.hardlink_to(stream.name)
        except FileExistsError:
            pass  # Another process published the same fingerprint.
    return fit_clean, fit_vectors, test_clean, test_vectors


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspect", action="store_true", help="Check frozen inputs and tokenization on CPU")
    parser.add_argument("--cache-dir", type=Path, default=DIRECTORY / "platos_key_capped_fit_captures")
    parser.add_argument("--output", type=Path, default=DIRECTORY / "lre_residual_map.jsonl")
    args = parser.parse_args()
    specs, fitting, alternatives, holdout, hashes = inputs(args.cache_dir)
    paraphrases = [f for _, f in alternatives]
    print(f"{RELATION} | block {BLOCK} final token | {len(fitting)} fit candidates | {len(holdout)} unused subjects", flush=True)
    if args.inspect:
        for role, spec in specs.items():
            tokenizer = AutoTokenizer.from_pretrained(checkpoint_for(spec), local_files_only=True)
            for group in ((fitting, holdout) if role == "large" else (fitting, paraphrases, holdout)):
                for _, (_, attention, _) in batches(tokenizer, group):
                    if not bool(attention[:, -1].all()):
                        raise ValueError("The final prompt token points to padding")
        print("Holdout answers", dict(Counter(f.answers[0] for f in holdout)), flush=True)
        return

    source_paths = (Path(__file__), DIRECTORY / "find_donor_patch.py", DIRECTORY / "test_platos_key_lre_swaps.py",
                    DIRECTORY / "test_platos_key_lre_rescue_strength.py")
    donor_config = dict(model=specs["large"], block=BLOCK, token_budget=TOKEN_BUDGET,
                        fit=[asdict(f) for f in fitting], test=[asdict(f) for f in holdout],
                        source_hashes={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source_paths})
    key = hashlib.sha256(json.dumps(donor_config, sort_keys=True).encode()).hexdigest()
    cache = args.cache_dir / f"residual_map_donor_{key[:16]}.safetensors"
    with args.output.open("x", encoding="utf-8", buffering=1) as log:
        def write(kind, **row):
            print(json.dumps(dict(kind=kind, **row), ensure_ascii=False, allow_nan=False), file=log)

        write("manifest", relation=RELATION, block=BLOCK, models=specs, file_hashes=hashes, donor_key=key,
              donor_cached=cache.exists(), reference_sha256=REFERENCE_SHA256, fitting=donor_config["fit"],
              fresh=donor_config["test"], paraphrases=[(i, asdict(f)) for i, f in alternatives])
        fit_donor, x, donor_test, x_test = donor_captures(specs["large"], fitting, holdout, cache, key, write)
        write("donor", fit=fit_donor, test=donor_test)
        started = perf_counter()
        model, tokenizer = load_model(specs["small"])
        torch.cuda.synchronize()
        write("load", role="small", seconds=perf_counter() - started)
        started = perf_counter()
        direct, y = run_final(model, tokenizer, batches(tokenizer, fitting), capture=True)
        paraphrased, yp = run_final(model, tokenizer, batches(tokenizer, paraphrases), capture=True)
        selected = {}
        for j, ((i, _), result) in enumerate(zip(alternatives, paraphrased, strict=True)):
            if fit_donor[i]["correct"] and not direct[i]["correct"] and result["correct"]:
                selected.setdefault(i, j)
        write("selection", selected=selected, direct=direct, paraphrases=paraphrased, seconds=perf_counter() - started)
        print(f"Verified {len(selected)} fitting pairs", flush=True)
        if len(selected) < 3:
            write("decision", reason="insufficient_verified_fitting_pairs")
            return

        fit_ids, para_ids = list(selected), list(selected.values())
        changed = yp[para_ids] - y[fit_ids]
        fit_map, _ = fit_family(x[fit_ids], changed, x_test)

        def predict(name, permutation=None):
            started = perf_counter()
            change, stats = fit_map(False, permutation=permutation)
            write("fit", arm=name, rank=stats["rank_at_tolerance"], scale=stats["scale"],
                  seconds=perf_counter() - started, permutation=permutation)
            return change

        estimate = predict("paired")
        frozen_facts = [fitting[i] for i in fit_ids]
        directions = {"mean": changed.mean(dim=0).expand_as(estimate)}
        for seed in CONTROL_SEEDS:
            name = f"shuffled_{seed}"
            directions[name] = predict(name, shuffled_indices(frozen_facts, seed))
        directions["random_101"] = torch.randn(estimate.shape, generator=torch.Generator().manual_seed(101))

        test_batches = batches(tokenizer, holdout)
        started = perf_counter()
        clean, live = run_final(model, tokenizer, test_batches, capture=True)
        write("clean", results=clean, seconds=perf_counter() - started)
        misses = [i for i, row in enumerate(clean) if not row["correct"]]
        guards = [i for i, row in enumerate(clean) if row["correct"]]
        donor_misses = [i for i in misses if donor_test[i]["correct"]]
        print(f"Clean 1.7B {len(guards)}/{len(holdout)} | {len(donor_misses)} donor-correct misses", flush=True)
        paired = live + estimate
        arms = {"paired": paired}
        for name, direction in directions.items():
            norms = direction.norm(dim=-1)
            if not torch.all(torch.isfinite(norms) & (norms > 0)):
                write("decision", reason="cannot_norm_match_control", arm=name)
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
        best_control = max(summaries[name]["net"] for name in directions)
        write("complete", fit_rows=len(selected), total=len(holdout), summaries=summaries,
              wins_on_net=summaries["paired"]["net"] > max(0, best_control),
              donor_correct_misses=len(donor_misses))
        print(f"Complete | report {args.output}", flush=True)


if __name__ == "__main__":
    main()
