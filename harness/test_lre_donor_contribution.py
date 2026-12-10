"""Separate the direction and size of the original residual edit on UNESCO sites."""

import argparse
from collections import Counter
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import re
from time import perf_counter

import torch
from transformers import AutoTokenizer

from compare_capital_residual import checkpoint_for
from test_lre_donor_positions import batches
from test_lre_residual_map import BLOCK, DIRECTORY, RELATION, Fact, load_model, run_final, subject_key
from test_lre_residual_map_replication import REPORT_SHA256, check_replay, prepare_replication, read_frozen
from test_platos_key_lre_capped_fit import fit_family
from test_platos_key_lre_followup import DATA
from test_platos_key_lre_rescue_strength import net_outcome


SOURCE = DIRECTORY / "unesco_world_heritage_2026-12-09.json"
SOURCE_URL = "https://data.unesco.org/explore/dataset/whc001/"
SOURCE_SHA256 = "75a318ffbcde03ed5298d389e08e4cee92abd3a0c632bf3f60e695ab15ca1842"
TEST_COUNT = 96
COUNTRY_CAP = 3
LAST_INSCRIPTION = 2024
COUNTRY_ALIASES = {
    "BO": ("Bolivia",), "CD": ("DR Congo", "DRC", "Congo-Kinshasa"),
    "CG": ("Republic of the Congo", "Congo-Brazzaville"), "CI": ("Ivory Coast",),
    "CV": ("Cape Verde",), "CZ": ("Czech Republic",), "FM": ("Federated States of Micronesia", "Micronesia"),
    "GB": ("United Kingdom", "UK", "Great Britain"), "IR": ("Iran",), "KP": ("North Korea",),
    "KR": ("South Korea",), "LA": ("Laos",), "MM": ("Burma",), "NL": ("Netherlands", "The Netherlands"),
    "RU": ("Russia",), "SY": ("Syria",), "TR": ("Turkey",), "TZ": ("Tanzania",),
    "US": ("United States", "USA", "US"), "VE": ("Venezuela",), "VN": ("Vietnam",),
}


def holdout():
    rows = json.loads(read_frozen(SOURCE, SOURCE_SHA256))
    relation = json.loads((DATA / f"{RELATION}.json").read_bytes())
    left, right = relation["prompt_templates_zs"][0].split("{}")
    seen = set()
    for path in DATA.glob("*.json"):
        seen.update(subject_key(r["subject"]) for r in json.loads(path.read_bytes())["samples"])
    accepted, ids = [], []
    country_counts = Counter()

    def rank(row):
        return hashlib.sha256(f"donor-contribution-unesco-v1:{row['id_no']}".encode()).digest()

    for row in sorted(rows, key=rank):
        countries, codes = row.get("states_names") or [], row.get("iso_codes") or []
        if len(countries) != 1 or len(codes) != 1 or row.get("transboundary") != "false":
            continue
        date, subject = str(row.get("date_inscribed") or ""), (row.get("name_en") or "").strip()
        if not date.isdecimal() or int(date) > LAST_INSCRIPTION or not subject:
            continue
        code, country = codes[0], countries[0]
        if code == "XX" or "Site proposed by" in country or country_counts[code] == COUNTRY_CAP:
            continue
        key = subject_key(subject)
        pieces = re.split(r"\s*[:;,()]\s*", subject)
        if not key or key in seen or any(subject_key(piece) in seen for piece in pieces if len(subject_key(piece)) >= 5):
            continue
        answers = (country, *COUNTRY_ALIASES.get(code, ()))
        if any(re.search(r"(?<!\w)" + re.escape(alias) + r"(?!\w)", subject, re.IGNORECASE) for alias in answers):
            continue
        seen.add(key)
        country_counts[code] += 1
        accepted.append(Fact(RELATION, subject, left + subject + right, len(left), answers))
        ids.append(row["id_no"])
        if len(accepted) == TEST_COUNT:
            break
    if len(accepted) != TEST_COUNT or len(set(ids)) != TEST_COUNT:
        raise ValueError(f"Expected {TEST_COUNT} distinct UNESCO records, got {len(accepted)}")
    return accepted, ids, country_counts


def variants(deltas, train_prediction, test_prediction):
    mean = deltas.mean(dim=0)
    mean_norm = mean.norm()
    fixed_size = train_prediction.norm(dim=-1).median()
    if not torch.isfinite(mean_norm) or not torch.isfinite(fixed_size) or min(mean_norm, fixed_size) <= 0:
        raise ValueError("Expected a nonzero mean direction and finite positive fitting magnitude")
    if not torch.all(torch.isfinite(test_prediction)):
        raise ValueError("Nonfinite paired prediction on the holdout")
    direction = mean / mean_norm
    size = test_prediction.norm(dim=-1, keepdim=True)
    return {"fixed_mean": (fixed_size * direction).expand_as(test_prediction),
            "donor_sized_mean": size * direction, "paired": test_prediction}, float(fixed_size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspect", action="store_true", help="Verify input hashes, tokenization, and held-out sites on CPU")
    parser.add_argument("--cache-dir", type=Path, default=DIRECTORY / "platos_key_capped_fit_captures")
    parser.add_argument("--output", type=Path, default=DIRECTORY / "lre_donor_contribution.jsonl")
    args = parser.parse_args()
    first, specs, selection, fit_ids, para_ids, donor_fit, old_fits, _ = prepare_replication(args.cache_dir)
    fresh, source_ids, countries = holdout()
    fitting = [Fact(**row) for row in first["fitting"]]
    paraphrases = [Fact(**row) for _, row in first["paraphrases"]]
    seen_fitting = {subject_key(f.subject) for f in fitting + paraphrases}
    if seen_fitting.intersection(subject_key(f.subject) for f in fresh):
        raise ValueError("A UNESCO test subject overlaps fitting inputs")
    print(f"{len(fit_ids)} frozen fitting pairs | {len(fresh)} UNESCO sites across {len(countries)} countries | block {BLOCK}", flush=True)
    if args.inspect:
        for role, spec in specs.items():
            tokenizer = AutoTokenizer.from_pretrained(checkpoint_for(spec), local_files_only=True)
            for group in (fresh,) if role == "large" else (fitting, paraphrases, fresh):
                for _, (_, mask, _) in batches(tokenizer, group):
                    if not bool(mask[:, -1].all()):
                        raise ValueError("Final token points to padding")
        return

    with args.output.open("x", encoding="utf-8", buffering=1) as log:
        def write(kind, **row):
            print(json.dumps(dict(kind=kind, **row), ensure_ascii=False, allow_nan=False), file=log)

        write("manifest", models=specs, block=BLOCK, relation=RELATION, source=SOURCE_URL,
              source_sha256=SOURCE_SHA256, reference_sha256=REPORT_SHA256, fit_ids=fit_ids, paraphrase_ids=para_ids,
              fit_dose="median of paired predicted edit norms on the 13 fitting prompts",
              country_cap=COUNTRY_CAP, countries=dict(countries), last_inscription=LAST_INSCRIPTION,
              fresh=[asdict(f) | {"unesco_id": i} for f, i in zip(fresh, source_ids, strict=True)],
              script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())

        def load(role):
            started = perf_counter()
            model, tokenizer = load_model(specs[role])
            torch.cuda.synchronize()
            write("load", role=role, seconds=perf_counter() - started)
            return model, tokenizer

        donor, tokenizer = load("large")
        started = perf_counter()
        donor_clean, donor_test = run_final(donor, tokenizer, batches(tokenizer, fresh), capture=True)
        write("donor", results=donor_clean, seconds=perf_counter() - started)
        del donor
        torch.cuda.empty_cache()

        model, tokenizer = load("small")
        direct, base = run_final(model, tokenizer, batches(tokenizer, fitting), capture=True)
        alternate, successful = run_final(model, tokenizer, batches(tokenizer, paraphrases), capture=True)
        direct_drift = check_replay(selection["direct"], direct)
        paraphrase_drift = check_replay(selection["paraphrases"], alternate)
        write("fit_replay", direct_drift=direct_drift, paraphrase_drift=paraphrase_drift)
        if set(fit_ids).intersection(direct_drift) or set(para_ids).intersection(paraphrase_drift):
            write("decision", reason="frozen_fitting_answers_changed")
            print("Stopped before edits because a frozen fitting answer changed.", flush=True)
            return
        deltas = successful[para_ids] - base[fit_ids]
        fit_map, _ = fit_family(donor_fit, deltas, torch.cat((donor_fit, donor_test)))
        prediction, stats = fit_map(False)
        expected = old_fits["paired"]
        agrees = stats["rank_at_tolerance"] == expected["rank"] and math.isclose(stats["scale"], expected["scale"], rel_tol=1e-5)
        write("fit", rank=stats["rank_at_tolerance"], scale=stats["scale"], agrees_with_reference=agrees)
        if not agrees:
            write("decision", reason="frozen_fit_statistics_changed")
            print("Stopped before edits because the rebuilt fit differs from the original run.", flush=True)
            return

        edits, fixed_size = variants(deltas, prediction[:len(fit_ids)], prediction[len(fit_ids):])
        write("dose", fixed=fixed_size)
        encoded = batches(tokenizer, fresh)
        clean, live = run_final(model, tokenizer, encoded, capture=True)
        write("clean", results=clean)
        flags = {"clean": [row["correct"] for row in clean]}
        misses = [i for i, correct in enumerate(flags["clean"]) if not correct]
        guards = [i for i, correct in enumerate(flags["clean"]) if correct]
        summaries = {}
        print(f"Clean 1.7B {len(guards)}/{len(fresh)} | fixed edit norm {fixed_size:.3f}", flush=True)
        for name, delta in edits.items():
            started = perf_counter()
            replacement = live + delta
            outcomes, _ = run_final(model, tokenizer, encoded, replacement=replacement)
            flags[name] = [row["correct"] for row in outcomes]
            summary = net_outcome(flags[name], misses, guards)
            summaries[name] = summary
            delivered = replacement.to(torch.bfloat16).float() - live
            write("arm", arm=name, summary=summary, results=outcomes, edit_norms=delivered.norm(dim=1).tolist(),
                  seconds=perf_counter() - started)
            print(f"{name} | {summary['rescued']} rescued | {summary['lost']} lost | net {summary['net']:+d}", flush=True)

        comparisons = {}
        for edit, baseline in (("fixed_mean", "clean"), ("donor_sized_mean", "fixed_mean"), ("paired", "donor_sized_mean")):
            wins = sum(a and not b for a, b in zip(flags[edit], flags[baseline], strict=True))
            losses = sum(b and not a for a, b in zip(flags[edit], flags[baseline], strict=True))
            comparisons[f"{edit}_vs_{baseline}"] = dict(wins=wins, losses=losses, net=wins-losses)
        write("complete", summaries=summaries, comparisons=comparisons, clean_correct=len(guards), total=len(fresh))
        for name, result in comparisons.items():
            print(f"{name} | {result['wins']} better | {result['losses']} worse | net {result['net']:+d}", flush=True)
        print(f"Complete | report {args.output}", flush=True)


if __name__ == "__main__":
    main()
