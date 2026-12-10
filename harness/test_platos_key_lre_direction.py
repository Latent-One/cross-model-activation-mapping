"""Ablate the leading singular direction on the completed Relations follow-up."""

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import torch

from test_platos_key_lre_followup import BLOCK, DIRECTORY, generate, load_model, prepare, run_arm, summarize


REFERENCE = DIRECTORY / "platos_key_lre_followup_retry1.jsonl"
REFERENCE_SHA256 = "7584a2bf851dc7b3afbdda94d1ea5bd534a6d0ef8e13414bbb379be64e7df56d"
REPLAY_FIELDS = ("subject_token_index", "subject_token_id", "matched_answer", "intended", "crossed")


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare_replay():
    data = REFERENCE.read_bytes()
    if hashlib.sha256(data).hexdigest() != REFERENCE_SHA256:
        raise ValueError("The saved follow-up differs from the reviewed run")
    records = [json.loads(line) for line in data.splitlines()]
    reference = records[0]
    manifest, fit_ids, fit, fresh = prepare()
    if (reference["blocks"] != [BLOCK, BLOCK] or reference["fit_ids"] != fit_ids
            or reference["models"] != manifest["models"] or reference["dataset_revision"] != manifest["data_revision"]
            or reference["fresh"] != [asdict(fact) | {"answers": list(fact.answers)} for fact in fresh]):
        raise ValueError("The current inputs differ from the frozen follow-up")
    for name, expected in reference["source_sha256"].items():
        if digest(DIRECTORY / name) != expected:
            raise ValueError(f"The original follow-up dependency has changed: {name}")

    selection = next(row for row in records if row["kind"] == "selection")
    cases = selection["cases"]
    eligibility = next(row for row in records if row["kind"] == "baseline_eligibility")
    scored = set(eligibility["scored_cases"])
    planned = [(i, slot) for i, (_, donors) in enumerate(cases) for slot in range(len(donors))]
    historical = {(row["case"], row["donor_slot"]): row for batch in records
                  if batch["kind"] == "batch" and batch["arm"] == "mapped" for row in batch["results"]}
    if set(historical) != set(planned) or {i for (i, _), row in historical.items() if row["scored"]} != scored:
        raise ValueError("The saved rows do not match the frozen case layout")
    old_fit = next(row for row in records if row["kind"] == "fit" and row["arm"] == "mapped")
    return manifest["models"], fit, fresh, cases, planned, scored, historical, old_fit


def components(donor_fit, recipient_fit, donor_states):
    donor_fit, recipient_fit = donor_fit.float(), recipient_fit.float()
    donor_mean, recipient_mean = donor_fit.mean(0), recipient_fit.mean(0)
    x, y = donor_fit - donor_mean, recipient_fit - recipient_mean
    x_norm, y_norm = x.norm(), y.norm()
    if not all(torch.isfinite(norm) and norm > 0 for norm in (x_norm, y_norm)):
        raise ValueError("Both fitting tables need finite, nonzero centered variation")
    scale = y_norm / x_norm
    u, singular, vh = torch.linalg.svd(x.T @ y, full_matrices=False)
    donor = donor_states.float() - donor_mean

    # Replay the original multiplication order for the full map.
    full = (donor @ (u @ vh)) * scale
    leading = ((donor @ u[:, :1]) @ vh[:1]) * scale
    remaining = ((donor @ u[:, 1:]) @ vh[1:]) * scale
    norms = dict(full=full.norm(dim=1).tolist(), leading=leading.norm(dim=1).tolist(),
                 remaining=remaining.norm(dim=1).tolist(),
                 reconstruction_error=(full - (leading + remaining)).norm(dim=1).tolist())
    return recipient_mean, full, leading, remaining, singular, scale, norms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspect", action="store_true", help="Verify the frozen run and inputs without inference")
    parser.add_argument("--output", type=Path, default=DIRECTORY / "platos_key_lre_direction.jsonl")
    args = parser.parse_args()
    specs, fit, fresh, cases, planned, scored, historical, old_fit = prepare_replay()
    print(f"Frozen run | fit {len(fit)} | scored primary cases {len(scored)} | planned slots {len(planned)}", flush=True)
    if args.inspect:
        return

    with args.output.open("x", encoding="utf-8", buffering=1) as log:
        def write(kind, **record):
            print(json.dumps(dict(kind=kind, **record), ensure_ascii=False, allow_nan=False), file=log)

        write("manifest", reference=str(REFERENCE), reference_sha256=REFERENCE_SHA256,
              script_sha256=digest(Path(__file__)), models=specs, blocks=[BLOCK, BLOCK],
              cases=cases, planned=planned, scored_cases=sorted(scored), torch_version=torch.__version__)
        states = {}
        for role in ("large", "small"):
            print(f"Recapturing original batches for {specs[role]['name']}", flush=True)
            model, tokenizer = load_model(specs[role])
            vectors, _ = generate(model, tokenizer, fit + fresh, (BLOCK,))
            states[role] = vectors[BLOCK]
            if role == "large":
                del model
                torch.cuda.empty_cache()

        failed = set()
        for results, _ in run_arm(model, tokenizer, fresh, cases, planned):
            for row in results:
                recipient = cases[row["case"]][0]
                if row["matched_answer"] not in fresh[recipient].answers:
                    failed.add(row["case"])
            write("clean_recipient", results=results)
        if scored != set(range(len(cases))) - failed:
            write("decision", result="clean_cohort_changed", failed_cases=sorted(failed))
            print("The clean replay changed which cases qualify. See clean_cohort_changed.", flush=True)
            return

        donor_indices = [len(fit) + cases[i][1][slot] for i, slot in planned]
        mean, full, leading, remaining, singular, scale, norms = components(
            states["large"][:len(fit)], states["small"][:len(fit)], states["large"][donor_indices])
        write("fit", singular_values=singular.tolist(), scale=float(scale), reference_scale=old_fit["scale"],
              reference_leading_singular_values=old_fit["singular_values"][:2], centered_norms=norms)

        def evaluate(arm, replacements):
            outcomes = []
            for rows, _ in run_arm(model, tokenizer, fresh, cases, planned, replacements):
                for row in rows:
                    row["scored"] = row["case"] in scored
                write("batch", arm=arm, results=rows)
                outcomes.extend(row for row in rows if row["scored"])
            summary = summarize(outcomes, cases, fresh)
            write("arm", arm=arm, summary=summary)
            print(f"{arm} {summary['primary_flips']}/{summary['primary_pairs']} primary | "
                  f"{summary['both_follow']}/{summary['two_donor_cases']} both follow | "
                  f"{summary['intended']} intended vs {summary['crossed']} crossed", flush=True)
            return outcomes, summary

        replay, full_summary = evaluate("full", mean + full)
        mismatches = []
        for row in replay:
            key = row["case"], row["donor_slot"]
            old = historical[key]
            differences = {field: [old[field], row[field]] for field in REPLAY_FIELDS if old[field] != row[field]}
            if differences:
                mismatches.append(dict(case=key[0], slot=key[1], fields=differences))
        write("full_replay", mismatches=mismatches, scored_slots=len(replay))
        if mismatches:
            write("decision", result="full_replay_changed")
            print("The full replay changed scored outcomes. See full_replay_changed.", flush=True)
            return

        summaries = {"full": full_summary}
        primary_hits = {(row["case"], row["donor_slot"]) for row in replay if row["intended"] and row["donor_slot"] == 0}
        for name, values in (("leading_only", mean + leading), ("without_leading", mean + remaining),
                             ("mean_only", mean.expand_as(full))):
            outcomes, summary = evaluate(name, values)
            hits = {(row["case"], row["donor_slot"]) for row in outcomes if row["intended"] and row["donor_slot"] == 0}
            summaries[name] = summary | {"retained_full_primary_flips": len(hits & primary_hits),
                                         "new_primary_flips": len(hits - primary_hits)}
        write("complete", summaries=summaries)


if __name__ == "__main__":
    main()
