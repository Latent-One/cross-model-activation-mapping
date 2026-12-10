"""Compare ordinary and capped-contribution Procrustes fits on fresh subjects."""

import argparse
from collections import defaultdict
from dataclasses import asdict
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import torch
from safetensors import safe_open
from safetensors.torch import save

from test_platos_key_lre_fit_comparison import RANDOM_SEEDS, prepare_comparison
from test_platos_key_lre_followup import (
    BATCH_SIZE, BLOCK, CONTROL_SEEDS, DATA, DATA_REVISION, DIRECTORY, TOKEN_BUDGET, Fact,
    encode_batch, generate, grade, load_model, run_arm, select_cases, shuffled_indices, subject_key, summarize,
)


REFERENCE = DIRECTORY / "platos_key_lre_fit_comparison.jsonl"
REFERENCE_HASH = "f304d106e6200a96f932edb41a054e006486a01e636687d504c4c8385442462c"
TEST_SEED = "capped-fit-1"
TEST_CAP = 96
CAPTURE_SCHEMA = 1


def prepare_experiment():
    reference = REFERENCE.read_bytes()
    if hashlib.sha256(reference).hexdigest() != REFERENCE_HASH:
        raise ValueError("The previous map comparison has changed")
    prior = json.loads(reference.splitlines()[0])
    models, fit, original_batch, _, _ = prepare_comparison()
    history = []
    for name in ("platos_key_lre_swaps.jsonl", "platos_key_lre_followup_retry1.jsonl"):
        with (DIRECTORY / name).open(encoding="utf-8") as stream:
            history.append(json.loads(next(stream)))
    groups = [*history[0]["splits"].values(), history[1]["fresh"], prior["extra_fit"], prior["test"]]
    used = {subject_key(f["subject"]) for group in groups for f in group}
    test = []
    for filename in sorted(history[0]["file_hashes"]):
        path = DATA / filename
        relation = json.loads(path.read_bytes())
        before, after = relation["prompt_templates_zs"][0].split("{}")
        labels = defaultdict(set)
        for row in relation["samples"]:
            subject = row["subject"].strip()
            key = subject_key(subject)
            if key and key not in used:
                labels[subject].add(row["object"].strip())
        ordered = sorted(labels, key=lambda s: hashlib.sha256(f"{TEST_SEED}:{path.stem}:{s}".encode()).digest())
        test.extend(Fact(path.stem, subject, before + subject + after, len(before), tuple(sorted(labels[subject])))
                    for subject in ordered[:TEST_CAP])
    if not test or used.intersection(subject_key(f.subject) for f in test):
        raise ValueError("Expected a fresh Relations evaluation cohort")
    return models, fit, original_batch, test


def fit_family(donor_fit, recipient_fit, donors):
    source, target = donor_fit.float(), recipient_fit.float()
    source_mean, target_mean = source.mean(0), target.mean(0)
    x, y = source - source_mean, target - target_mean
    x_norm, y_norm = x.norm(), y.norm()
    if not all(torch.isfinite(n) and n > 0 for n in (x_norm, y_norm)):
        raise ValueError("Expected finite, nonzero fitting variation")
    scale = y_norm / x_norm
    centered_donors = donors.float() - source_mean

    def translate(rotation):
        return target_mean + (centered_donors @ rotation) * scale

    def fit(cap, permutation=None):
        targets = y if permutation is None else y[permutation]
        # The norm of an outer product is the product of the two row norms.
        size = x.norm(dim=1) * targets.norm(dim=1)
        limit = size.median()
        if cap and limit <= 0:
            raise ValueError("The median paired row contribution is zero")
        weights = (limit / size.clamp_min(torch.finfo(size.dtype).tiny)).clamp(max=1) if cap else torch.ones_like(size)
        weighted = targets * weights[:, None] if cap else targets
        u, singular, vh = torch.linalg.svd(x.T @ weighted, full_matrices=False)
        # These signed terms sum to the first singular value, up to rounding.
        contribution = (x @ u[:, 0]) * (weighted @ vh[0])
        tolerance = singular[0] * max(x.shape[1], y.shape[1]) * torch.finfo(singular.dtype).eps
        concentration = contribution.abs().max() / contribution.abs().sum().clamp_min(torch.finfo(size.dtype).tiny)
        stats = dict(scale=float(scale), singular_values=singular.tolist(), rank_at_tolerance=int((singular > tolerance).sum()),
                     tolerance=float(tolerance), contribution_cap=float(limit) if cap else None,
                     row_outer_product_norms=size.tolist(), weights=weights.tolist(),
                     leading_contributions=contribution.tolist(), largest_absolute_share=float(concentration))
        return translate(u @ vh), stats

    return fit, translate


def capture_role(role, spec, fit, original_batch, test, cache_path, key, write):
    if cache_path.exists():
        started = perf_counter()
        with safe_open(cache_path, framework="pt", device="cpu") as file:
            metadata = file.metadata()
            if metadata["key"] != key:
                raise ValueError(f"Capture inputs differ from {cache_path}")
            vectors = {name: file.get_tensor(name) for name in ("fit", "test")}
        for name, count in (("fit", len(fit)), ("test", len(test))):
            if vectors[name].shape != (count, spec["width"]) or vectors[name].dtype != torch.bfloat16:
                raise ValueError(f"Unexpected {name} tensor shape or dtype in {cache_path}")
        write("timing", stage="cache_read", model=role, seconds=perf_counter() - started,
              bytes=cache_path.stat().st_size)
        model, tokenizer = None, None
        if role == "small":
            started = perf_counter()
            model, tokenizer = load_model(spec)
            torch.cuda.synchronize()
            write("timing", stage="model_load", model=role, seconds=perf_counter() - started)
        return model, tokenizer, vectors, json.loads(metadata["answers"])

    started = perf_counter()
    model, tokenizer = load_model(spec)
    torch.cuda.synchronize()
    write("timing", stage="model_load", model=role, seconds=perf_counter() - started)
    started = perf_counter()
    anchors, _ = generate(model, tokenizer, original_batch, (BLOCK,))
    fresh, answers = generate(model, tokenizer, test, (BLOCK,))
    for row, fact in zip(answers, test, strict=True):
        row["matched_answer"] = grade(row["text"], row["stop"], fact.answers)
        row["correct"] = row["matched_answer"] is not None
    write("timing", stage="clean_capture", model=role, seconds=perf_counter() - started,
          prompts=len(original_batch) + len(test))
    started = perf_counter()
    tokens = []
    for facts in (original_batch, test):
        for start in range(0, len(facts), BATCH_SIZE):
            ids, mask, positions = encode_batch(tokenizer, facts[start:start + BATCH_SIZE], "cpu")
            tokens.extend(zip((positions - (mask == 0).sum(1)).tolist(), ids[torch.arange(len(positions)), positions].tolist()))
    vectors = {"fit": anchors[BLOCK][:len(fit)].contiguous(), "test": fresh[BLOCK].contiguous()}
    # Publish a complete file and preserve an existing cache if another process wrote it.
    with NamedTemporaryFile(dir=cache_path.parent) as temp:
        temp.write(save(vectors, metadata={"key": key, "checkpoint": json.dumps(spec), "block": str(BLOCK),
                                           "answers": json.dumps(answers), "subject_tokens": json.dumps(tokens)}))
        temp.flush()
        cache_path.hardlink_to(temp.name)
    write("timing", stage="cache_write", model=role, seconds=perf_counter() - started,
          bytes=cache_path.stat().st_size)
    return model, tokenizer, vectors, answers


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspect", action="store_true", help="Validate the frozen inputs without inference")
    parser.add_argument("--output", type=Path, default=DIRECTORY / "platos_key_lre_capped_fit.jsonl")
    parser.add_argument("--cache-dir", type=Path, default=DIRECTORY / "platos_key_capped_fit_captures")
    args = parser.parse_args()
    models, fit, original_batch, test = prepare_experiment()
    print(f"Fit {len(fit)} facts | {len(test)} fresh test candidates | block {BLOCK} to {BLOCK}", flush=True)
    if args.inspect:
        return

    with args.output.open("x", encoding="utf-8", buffering=1) as log:
        def write(kind, **data):
            print(json.dumps(dict(kind=kind, **data), ensure_ascii=False, allow_nan=False), file=log)

        started = perf_counter()
        args.cache_dir.mkdir(parents=True, exist_ok=True)
        sources = (Path(__file__), DIRECTORY / "test_platos_key_lre_followup.py",
                   DIRECTORY / "test_platos_key_lre_swaps.py", DIRECTORY / "find_donor_patch.py",
                   DIRECTORY / "audit_platos_key_scoring.py", DIRECTORY / "compare_capital_residual.py")
        source_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}
        manifest = dict(reference_hash=REFERENCE_HASH, source_hashes=source_hashes,
                        models=models, dataset_revision=DATA_REVISION, block=BLOCK, batch_size=BATCH_SIZE,
                        token_budget=TOKEN_BUDGET, fit=[asdict(f) for f in fit], test=[asdict(f) for f in test],
                        torch_version=torch.__version__, transformers_version=version("transformers"),
                        device=torch.cuda.get_device_name(0), shuffle_seeds=CONTROL_SEEDS, random_seeds=RANDOM_SEEDS)
        write("manifest", **manifest)
        # Map fitting code can change while the captured inputs and generation code stay fixed.
        capture_inputs = {field: manifest[field] for field in ("models", "block", "batch_size", "token_budget", "fit",
                                                               "test", "torch_version", "transformers_version", "device")}
        capture_inputs.update(source_hashes={p.name: source_hashes[p.name] for p in sources[1:]},
                              original_batch=[asdict(f) for f in original_batch], schema=CAPTURE_SCHEMA)
        key = hashlib.sha256(json.dumps(capture_inputs, sort_keys=True).encode()).hexdigest()
        states, clean = {}, {}
        for role in ("large", "small"):
            cache = args.cache_dir / f"{role}.safetensors"
            print(f"{models[role]['name']} | {'reading saved activations' if cache.exists() else 'capturing activations'}", flush=True)
            model, tokenizer, states[role], clean[role] = capture_role(role, models[role], fit, original_batch, test, cache, key, write)
            if role == "large" and model is not None:
                del model
                torch.cuda.empty_cache()

        cases, coverage = select_cases(test, clean)
        planned = [(i, slot) for i, (_, donors) in enumerate(cases) for slot in range(len(donors))]
        write("selection", cases=cases, planned=planned, joint_by_relation=coverage)
        if not cases:
            write("decision", result="no_eligible_test_swaps")
            return
        excluded, clean_rows = set(), []
        stage = perf_counter()
        for rows, original in run_arm(model, tokenizer, test, cases, planned):
            for row in rows:
                if row["matched_answer"] not in test[cases[row["case"]][0]].answers:
                    excluded.add(row["case"])
            clean_rows.append(original)
            write("clean_recipient", results=rows)
        write("timing", stage="clean_recipient", seconds=perf_counter() - stage)
        scored = set(range(len(cases))) - excluded
        write("baseline_eligibility", scored_cases=sorted(scored), excluded_cases=sorted(excluded))
        if not scored:
            write("decision", result="no_verified_recipient_baselines")
            return
        print(f"Verified recipient baselines {len(scored)}/{len(cases)}", flush=True)

        live = torch.cat(clean_rows)
        donors = [cases[i][1][slot] for i, slot in planned]
        fit_map, translate = fit_family(states["large"]["fit"], states["small"]["fit"], states["large"]["test"][donors])
        summaries, hits = {}, {}

        def evaluate(name, values):
            stage = perf_counter()
            results = []
            for rows, _ in run_arm(model, tokenizer, test, cases, planned, values):
                for row in rows:
                    row["scored"] = row["case"] in scored
                results.extend(row for row in rows if row["scored"])
                write("batch", arm=name, results=rows)
            summary = summarize(results, cases, test)
            summaries[name] = summary
            hits[name] = {row["case"] for row in results if row["donor_slot"] == 0 and row["intended"]}
            write("arm", arm=name, summary=summary)
            seconds = perf_counter() - stage
            write("timing", stage="edited_inference", arm=name, seconds=seconds)
            print(f"{name} {summary['primary_flips']}/{summary['primary_pairs']} primary | "
                  f"{summary['both_follow']}/{summary['two_donor_cases']} both follow | {seconds:.2f}s", flush=True)

        evaluate("native", states["small"]["test"][donors])
        mapped = {}
        for name, cap in (("original", False), ("capped", True)):
            for seed in (None, *CONTROL_SEEDS):
                arm = name if seed is None else f"{name}_shuffled_{seed}"
                permutation = None if seed is None else shuffled_indices(fit, seed)
                print(f"Fitting {arm}", flush=True)
                stage = perf_counter()
                values, stats = fit_map(cap, permutation)
                write("timing", stage="fit", arm=arm, seconds=perf_counter() - stage)
                write("fit", arm=arm, permutation=permutation, **stats)
                evaluate(arm, values)
                if seed is None:
                    mapped[name] = values

        shape = states["large"]["fit"].shape[1], states["small"]["fit"].shape[1]
        for seed in RANDOM_SEEDS:
            stage = perf_counter()
            random = torch.randn(shape, generator=torch.Generator().manual_seed(seed))
            axes, triangular = torch.linalg.qr(random, mode="reduced")
            delta = translate(axes * triangular.diag().sign()) - live.float()
            norm = delta.norm(dim=1, keepdim=True).clamp_min(torch.finfo(delta.dtype).tiny)
            write("timing", stage="random_rotation", seed=seed, seconds=perf_counter() - stage)
            for name, values in mapped.items():
                mapped_norm = (values.to(live).float() - live.float()).norm(dim=1, keepdim=True)
                evaluate(f"{name}_random_{seed}", live.float() + delta * (mapped_norm / norm))

        gains, losses = sorted(hits["capped"] - hits["original"]), sorted(hits["original"] - hits["capped"])
        shared = sorted(hits["capped"] & hits["original"])
        write("complete", summaries=summaries, capped_only=gains, original_only=losses, shared=shared,
              total_seconds=perf_counter() - started)
        print(f"Paired comparison | capped only {len(gains)} | original only {len(losses)} | both {len(shared)}", flush=True)


if __name__ == "__main__":
    main()
