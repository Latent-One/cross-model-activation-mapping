"""Compare a successful native paraphrase with a mapped donor on known misses."""

import argparse
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch
from transformers import AutoTokenizer

from compare_capital_residual import checkpoint_for
from test_lre_full_replacement import prepare_cohort, scored_rows
from test_platos_key_lre_capped_fit import fit_family
from test_platos_key_lre_followup import BLOCK, DIRECTORY, encode_batch, generate, load_model


REFERENCE = DIRECTORY / "lre_full_replacement_pytorch.jsonl"
REFERENCE_SHA256 = "b19cae4cc7f98d231088af2285789fbcb07a99d5dd6a1ffa535c8075d8cb7513"
RANDOM_SEED = 101


def select_cases(cache):
    raw = REFERENCE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != REFERENCE_SHA256:
        raise ValueError("The completed full replacement reference has changed")
    records = [json.loads(line) for line in raw.splitlines()]
    specs, fit, anchors, facts, relations, file_hashes = prepare_cohort(cache)
    original = records[0]
    if (original["file_hashes"] != file_hashes or original["models"] != specs or original["block"] != BLOCK
            or original["facts"] != [asdict(f) | {"answers": list(f.answers)} for f in facts]
            or original["fit"] != [asdict(f) | {"answers": list(f.answers)} for f in fit]):
        raise ValueError("The model, fitting data, or prompt cohort differs from the completed run")
    dark = set(records[-1]["groups"]["dark_memories"])
    sources, direct, paraphrases = [], [], []
    for row in records:
        if row["kind"] != "recoverability" or row["fact_index"] not in dark:
            continue
        i = row["fact_index"]
        probe = next((p for p in row["probes"] if p["kind"] == "paraphrase" and p["result"]["correct"]), None)
        if probe is None:
            continue
        fact = facts[i]
        template = next(t for t in relations[fact.relation]["prompt_templates_zs"][1:]
                        if t.format(fact.subject) == probe["prompt"])
        paraphrases.append(replace(fact, prompt=probe["prompt"], subject_start=len(template.split("{}")[0])))
        direct.append(fact)
        sources.append(i)
    if len(sources) != 14 or len(set(sources)) != len(sources):
        raise ValueError("Expected 14 distinct dark memories with a successful paraphrase")
    return specs, anchors, sources, direct, paraphrases


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspect", action="store_true", help="Verify frozen case selection and tokenization on CPU")
    parser.add_argument("--cache-dir", type=Path, default=DIRECTORY / "platos_key_capped_fit_captures")
    parser.add_argument("--output", type=Path, default=DIRECTORY / "lre_native_paraphrase.jsonl")
    args = parser.parse_args()
    specs, anchors, sources, direct, paraphrases = select_cases(args.cache_dir)
    print(f"{len(direct)} paraphrase-confirmed cases from the completed run | block {BLOCK} to {BLOCK}", flush=True)
    if args.inspect:
        for role, spec in specs.items():
            tokenizer = AutoTokenizer.from_pretrained(checkpoint_for(spec), local_files_only=True)
            encode_batch(tokenizer, direct, "cpu")
            if role == "small":
                encode_batch(tokenizer, paraphrases, "cpu")
        return

    with args.output.open("x", encoding="utf-8", buffering=1) as log:
        def write(kind, **row):
            print(json.dumps(dict(kind=kind, **row), ensure_ascii=False, allow_nan=False), file=log)

        write("manifest", reference_sha256=REFERENCE_SHA256, block=BLOCK, models=specs, seed=RANDOM_SEED,
              case_indices=sources, direct=[asdict(f) for f in direct], paraphrases=[asdict(f) for f in paraphrases],
              script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())

        def load(role):
            started = perf_counter()
            model, tokenizer = load_model(specs[role])
            torch.cuda.synchronize()
            write("load", role=role, seconds=perf_counter() - started)
            return model, tokenizer

        def run(name, prompts, capture=False, replacement=None):
            started = perf_counter()
            states, raw = generate(model, tokenizer, prompts, (BLOCK,) if capture else (),
                                   patch=None if replacement is None else (BLOCK, replacement))
            rows = scored_rows(raw, prompts)
            write("generation", arm=name, results=rows, seconds=perf_counter() - started)
            return rows, states.get(BLOCK)

        model, tokenizer = load("large")
        donor_clean, donor_states = run("8b_direct", direct, capture=True)
        del model
        torch.cuda.empty_cache()

        model, tokenizer = load("small")
        clean, recipient_states = run("1_7b_direct", direct, capture=True)
        paraphrased, native = run("1_7b_paraphrase", paraphrases, capture=True)
        verified = [i for i, (donor, baseline, probe) in enumerate(zip(donor_clean, clean, paraphrased, strict=True))
                    if donor["correct"] and not baseline["correct"] and probe["correct"]]
        write("verified", case_indices=[sources[i] for i in verified],
              drift=[dict(case_index=sources[i], donor=donor_clean[i]["correct"], recipient=clean[i]["correct"],
                          paraphrase=paraphrased[i]["correct"]) for i in range(len(sources)) if i not in verified])
        print(f"Verified {len(verified)}/{len(sources)} original cases in the new batch", flush=True)
        if not verified:
            write("decision", result="no_verified_cases")
            return

        started = perf_counter()
        fit, _ = fit_family(anchors["large"], anchors["small"], donor_states)
        mapped, stats = fit(False)
        write("fit", seconds=perf_counter() - started, rank=stats["rank_at_tolerance"], scale=stats["scale"])
        recipient = recipient_states.float()
        native_change = native.float() - recipient
        random = torch.randn(recipient.shape, generator=torch.Generator().manual_seed(RANDOM_SEED))
        random = random * (native_change.norm(dim=1, keepdim=True) / random.norm(dim=1, keepdim=True))

        outcomes = {}
        for arm, vector in (("native_paraphrase", native), ("mapped_8b", mapped), ("random_native_norm", recipient + random)):
            results, _ = run(arm, direct, replacement=vector)
            outcomes[arm] = [results[i]["correct"] for i in verified]
            print(f"{arm}: {sum(outcomes[arm])}/{len(verified)} rescued", flush=True)
        per_case = [dict(case_index=sources[i], **{arm: results[j] for arm, results in outcomes.items()})
                    for j, i in enumerate(verified)]
        counts = {arm: sum(results) for arm, results in outcomes.items()}
        write("complete", counts=counts, per_case=per_case,
              native_only=sum(r["native_paraphrase"] and not r["mapped_8b"] and not r["random_native_norm"] for r in per_case),
              mapped_only=sum(r["mapped_8b"] and not r["native_paraphrase"] and not r["random_native_norm"] for r in per_case))


if __name__ == "__main__":
    main()
