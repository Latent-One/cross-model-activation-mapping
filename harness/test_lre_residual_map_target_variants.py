"""Compare single-rewrite and multi-paraphrase recipient residual targets."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, replace
import hashlib
import json
import re
from pathlib import Path
from time import perf_counter

import torch

from test_lre_donor_contribution import (
    COUNTRY_ALIASES, COUNTRY_CAP, LAST_INSCRIPTION, SOURCE, SOURCE_SHA256,
)
from test_lre_donor_positions import batches
from test_lre_residual_map import BLOCK, DIRECTORY, RELATION, Fact, load_model, run_final, subject_key
from test_lre_residual_map_replication import (
    REPORT_SHA256, check_replay, prepare_replication, read_frozen,
)
from test_platos_key_lre_capped_fit import fit_family
from test_platos_key_lre_followup import DATA
from test_platos_key_lre_rescue_strength import net_outcome


DEVELOPMENT_REPORT = DIRECTORY / "lre_donor_contribution.jsonl"
DEVELOPMENT_SHA256 = "095eb41270abfbcb8373460884462e158c545ea174fd6f4d0b96739b5693d019"
ESTIMATOR_REPORT = DIRECTORY / "lre_residual_map_estimators_run2.jsonl"
ESTIMATOR_SHA256 = "ee3ccf88810aaaffdfe674cdd9ae57e490746265364ac7faec70786c7793cecf"
TEST_TAG = "target-variants-unesco-v1"
MIN_FIT_ROWS = 8
VARIANT_TEMPLATES = (
    "The country containing {} is",
    "{} is located in the country of",
    "Which country is home to {}? The answer is",
)
SHUFFLE_SEEDS = (101, 211, 307)


def verified_records(path, digest):
    raw = read_frozen(path, digest)
    return [json.loads(line) for line in raw.splitlines()]


def estimator_report_path():
    """Resolve the report in the local run folder or published repo layout."""
    candidates = (ESTIMATOR_REPORT, DIRECTORY.parent / "results" / ESTIMATOR_REPORT.name)
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(f"Could not find the frozen estimator report in {candidates}")


def fact_from_manifest(row):
    return Fact(row["relation"], row["subject"], row["prompt"], row["subject_start"], tuple(row["answers"]))


def new_unesco_holdout(previous_manifests, count=96):
    """Choose sites disjoint by site ID and normalized subject from all prior cohorts."""
    raw = json.loads(read_frozen(SOURCE, SOURCE_SHA256))
    relation = json.loads((DATA / f"{RELATION}.json").read_bytes())
    left, right = relation["prompt_templates_zs"][0].split("{}")
    prior_ids = set()
    seen_subjects = set()
    for manifest in previous_manifests:
        for row in manifest["fresh"]:
            prior_ids.add(str(row["unesco_id"]))
            seen_subjects.add(subject_key(row["subject"]))
    for path in DATA.glob("*.json"):
        seen_subjects.update(subject_key(row["subject"]) for row in json.loads(path.read_bytes())["samples"])
    accepted, ids, country_counts = [], [], Counter()

    def order(row):
        return hashlib.sha256(f"{TEST_TAG}:{row['id_no']}".encode()).digest()

    for row in sorted(raw, key=order):
        countries, codes = row.get("states_names") or [], row.get("iso_codes") or []
        if len(countries) != 1 or len(codes) != 1 or row.get("transboundary") != "false":
            continue
        subject = (row.get("name_en") or "").strip()
        date = str(row.get("date_inscribed") or "")
        if not date.isdecimal() or int(date) > LAST_INSCRIPTION or not subject:
            continue
        code, country, site_id = codes[0], countries[0], str(row["id_no"])
        if (code == "XX" or "Site proposed by" in country or country_counts[code] >= COUNTRY_CAP
                or site_id in prior_ids):
            continue
        key = subject_key(subject)
        aliases = (country, *COUNTRY_ALIASES.get(code, ()))
        pieces = re.split(r"\s*[:;,()]\s*", subject)
        if (not key or key in seen_subjects
                or any(subject_key(piece) in seen_subjects for piece in pieces if len(subject_key(piece)) >= 5)
                or any(re.search(r"(?<!\w)" + re.escape(alias) + r"(?!\w)", subject, re.IGNORECASE)
                       for alias in aliases)):
            continue
        seen_subjects.add(key)
        country_counts[code] += 1
        accepted.append(Fact(RELATION, subject, left + subject + right, len(left), (country, *COUNTRY_ALIASES.get(code, ()))))
        ids.append(site_id)
        if len(accepted) == count:
            break
    if len(accepted) != count or len(set(ids)) != count:
        raise ValueError(f"Expected {count} unused UNESCO sites, found {len(accepted)}")
    return accepted, ids, country_counts


def prepare_inputs(cache_dir):
    first, specs, _, fit_ids, para_ids, donor_fit, _, _ = prepare_replication(cache_dir)
    development_records = verified_records(DEVELOPMENT_REPORT, DEVELOPMENT_SHA256)
    development_manifest = next(row for row in development_records if row["kind"] == "manifest")
    frozen_estimator_report = estimator_report_path()
    estimator_records = verified_records(frozen_estimator_report, ESTIMATOR_SHA256)
    estimator_manifest = next(row for row in estimator_records if row["kind"] == "manifest")
    if estimator_records[-1]["kind"] != "complete":
        raise ValueError("The prior estimator comparison is incomplete")
    development, development_ids = [], []
    for manifest in (development_manifest, estimator_manifest):
        for row in manifest["fresh"]:
            development.append(fact_from_manifest(row))
            development_ids.append(str(row["unesco_id"]))
    test, test_ids, countries = new_unesco_holdout((development_manifest, estimator_manifest))
    if len(set(development_ids + test_ids)) != len(development_ids) + len(test_ids):
        raise ValueError("A UNESCO site ID overlaps development and test")
    return (first, specs, fit_ids, para_ids, donor_fit,
            development, development_ids, test, test_ids, countries)


def compare_flags(candidate, baseline):
    wins = sum(a and not b for a, b in zip(candidate, baseline, strict=True))
    losses = sum(b and not a for a, b in zip(candidate, baseline, strict=True))
    return dict(wins=wins, losses=losses, net=wins - losses)


def match_dose(edit, reference_norms):
    norms = edit.norm(dim=-1, keepdim=True)
    if not torch.all(torch.isfinite(norms) & (norms > 1e-8)):
        raise ValueError("Cannot dose-match a zero or nonfinite predicted edit")
    return edit * (reference_norms[:, None] / norms)


def summarize_arm(model, tokenizer, encoded, live, edit, clean_flags, write, cohort, name, donor_flags):
    started = perf_counter()
    rows, _ = run_final(model, tokenizer, encoded, replacement=live + edit)
    flags = [row["correct"] for row in rows]
    misses = [i for i, correct in enumerate(clean_flags) if not correct]
    guards = [i for i, correct in enumerate(clean_flags) if correct]
    outcome = net_outcome(flags, misses, guards)
    outcome["donor_correct_misses"] = sum(not clean_flags[i] and donor_flags[i] for i in range(len(flags)))
    outcome["donor_correct_rescues"] = sum(flags[i] and not clean_flags[i] and donor_flags[i] for i in range(len(flags)))
    delivered = (live + edit).to(torch.bfloat16).float() - live
    write("arm", cohort=cohort, arm=name, summary=outcome, results=rows,
          delivered_norms=delivered.norm(dim=1).tolist(), seconds=perf_counter() - started)
    return flags, outcome


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, required=True,
                        help="Path to the frozen donor/recipient activation cache directory")
    parser.add_argument("--output", type=Path, default=DIRECTORY / "lre_residual_map_target_variants_run1.jsonl")
    parser.add_argument("--plan-only", action="store_true", help="Validate frozen inputs and cohort split without loading models")
    args = parser.parse_args()

    (first, specs, fit_ids, para_ids, donor_fit,
     development, development_ids, test, test_ids, test_countries) = prepare_inputs(args.cache_dir)
    all_fit = [fact_from_manifest(row) for row in first["fitting"]]
    all_old_rewrites = [fact_from_manifest(row) for _, row in first["paraphrases"]]
    fit_prompts = [all_fit[i] for i in fit_ids]
    old_rewrites = [all_old_rewrites[i] for i in para_ids]
    if len(fit_prompts) != 13 or donor_fit.shape[0] != 13:
        raise ValueError("Expected the original thirteen fitting rows and cached donor vectors")
    print(f"Frozen 13 fit facts | 3 new templates | development={len(development)} previously seen sites | fresh test={len(test)} | block {BLOCK}", flush=True)
    if args.plan_only:
        print("Templates:", json.dumps(VARIANT_TEMPLATES))
        print(f"Site IDs disjoint: {len(set(development_ids).intersection(test_ids)) == 0} | fresh test countries={len(test_countries)}")
        return

    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    with args.output.open("x", encoding="utf-8", buffering=1) as log:
        def write(kind, **row):
            print(json.dumps(dict(kind=kind, **row), ensure_ascii=False, allow_nan=False), file=log)

        write("manifest", models=specs, relation=RELATION, block=BLOCK,
              original_fit_ids=fit_ids, original_rewrite_ids=para_ids,
              fitting=[asdict(f) for f in fit_prompts],
              old_rewrite="{} is in the country of", new_templates=list(VARIANT_TEMPLATES),
              development=[asdict(f) | {"unesco_id": site_id} for f, site_id in zip(development, development_ids, strict=True)],
              fresh=[asdict(f) | {"unesco_id": site_id} for f, site_id in zip(test, test_ids, strict=True)],
              fresh_countries=dict(test_countries), source_sha256=SOURCE_SHA256,
              original_residual_report_sha256=REPORT_SHA256,
              development_report_sha256=DEVELOPMENT_SHA256,
              prior_test_report_sha256=ESTIMATOR_SHA256,
              target_rule="per fact: average the frozen rewrite residual and every new-template residual whose generated answer is correct; compare against frozen-rewrite-only fit on the same eligible rows",
              eligibility_rule=f"donor correct on original prompt, recipient misses original, frozen rewrite correct, and at least one new rewrite correct; require at least {MIN_FIT_ROWS} rows",
              dose_rule="all map and mean edits rescaled to the frozen-rewrite map’s per-prompt predicted norm",
              shuffle_seeds=list(SHUFFLE_SEEDS), script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())

        fit_report = [json.loads(line) for line in read_frozen(DIRECTORY / "lre_residual_map.jsonl", REPORT_SHA256).splitlines()]
        frozen_selection = next(row for row in fit_report if row["kind"] == "selection")

        # Reproduce the original 42-row batching before using any of its cached fit targets.
        model, tokenizer = load_model(specs["small"])
        direct_rows, direct_states = run_final(model, tokenizer, batches(tokenizer, all_fit), capture=True)
        old_rows, old_states = run_final(model, tokenizer, batches(tokenizer, all_old_rewrites), capture=True)
        direct_drift = check_replay(frozen_selection["direct"], direct_rows)
        old_drift = check_replay(frozen_selection["paraphrases"], old_rows)
        def mismatches(expected, actual, facts, indexes):
            return [dict(index=i, subject=facts[i].subject, prompt=facts[i].prompt,
                         expected=expected[i], actual=actual[i]) for i in indexes]
        write("frozen_replay", direct_drift=direct_drift, old_rewrite_drift=old_drift,
              direct_mismatches=mismatches(frozen_selection["direct"], direct_rows, all_fit, direct_drift),
              old_rewrite_mismatches=mismatches(frozen_selection["paraphrases"], old_rows, all_old_rewrites, old_drift))
        if direct_drift or old_drift:
            write("decision", reason="frozen_fit_answer_replay_mismatch")
            print("Stopped: original fit answers changed; see logged expected/actual rows.", flush=True)
            return
        y_base = direct_states[fit_ids]
        y_old = old_states[para_ids]
        delta_old_all = y_old - y_base

        variant_rows, variant_deltas = [], []
        for template_index, template in enumerate(VARIANT_TEMPLATES):
            # Preserve the original 42-row batch shape; smaller replay batches
            # have changed greedy answers on near-tied prompts in prior runs.
            prompts = [replace(fact, prompt=template.format(fact.subject),
                               subject_start=len(template.split("{}")[0])) for fact in all_fit]
            rows, states = run_final(model, tokenizer, batches(tokenizer, prompts), capture=True)
            variant_rows.append(rows)
            variant_deltas.append(states[fit_ids] - y_base)
            write("fit_template", template_index=template_index, template=template,
                  prompts=[asdict(f) for f in prompts], results=rows,
                  selected_results=[rows[i] for i in fit_ids])
        del model
        torch.cuda.empty_cache()

        eligible = [i for i in range(len(fit_prompts))
                    if any(variant_rows[j][fit_ids[i]]["correct"] for j in range(len(VARIANT_TEMPLATES)))]
        coverage = {str(j): sum(rows[fit_ids[i]]["correct"] for i in range(len(fit_ids)))
                    for j, rows in enumerate(variant_rows)}
        write("fit_eligibility", eligible_fit_positions=eligible,
              eligible_subjects=[fit_prompts[i].subject for i in eligible],
              per_template_correct=coverage, total_fit_pairs=len(fit_prompts),
              minimum_required=MIN_FIT_ROWS)
        if len(eligible) < MIN_FIT_ROWS:
            write("decision", reason="too_few_fit_subjects_answer_any_new_template",
                  eligible=len(eligible), minimum=MIN_FIT_ROWS)
            print(f"Stopped: only {len(eligible)} fit facts answer a new template; need {MIN_FIT_ROWS}.", flush=True)
            return

        x_fit = donor_fit[eligible]
        d_single = delta_old_all[eligible]
        d_multi = []
        for i in eligible:
            targets = [delta_old_all[i]]
            targets.extend(variant_deltas[j][i] for j in range(len(VARIANT_TEMPLATES))
                           if variant_rows[j][fit_ids[i]]["correct"])
            d_multi.append(torch.stack(targets).mean(0))
        d_multi = torch.stack(d_multi)
        write("fit_targets", rows=len(eligible), legacy_target_norms=d_single.norm(dim=-1).tolist(),
              multi_target_norms=d_multi.norm(dim=-1).tolist(),
              contexts_per_subject=[1 + sum(variant_rows[j][fit_ids[i]]["correct"]
                                            for j in range(len(VARIANT_TEMPLATES)))
                                    for i in eligible])

        # Capture 8B donor vectors and clean answers on development and new test prompts.
        eval_facts = development + test
        model, tokenizer = load_model(specs["large"])
        donor_rows, donor_states = run_final(model, tokenizer, batches(tokenizer, eval_facts), capture=True)
        donor_flags = [row["correct"] for row in donor_rows]
        del model
        torch.cuda.empty_cache()
        split = len(development)
        x_dev, x_test = donor_states[:split], donor_states[split:]
        write("donor", development=donor_rows[:split], test=donor_rows[split:])

        # Fit both target definitions with the same paired examples and the same Procrustes estimator.
        single_fit, _ = fit_family(x_fit, d_single, torch.cat((x_dev, x_test)))
        multi_fit, _ = fit_family(x_fit, d_multi, torch.cat((x_dev, x_test)))
        single_pred, single_stats = single_fit(False)
        multi_pred, multi_stats = multi_fit(False)
        write("fit", eligible_rows=len(eligible), legacy_stats=single_stats, multi_template_stats=multi_stats)
        legacy_pred_dev, legacy_pred_test = single_pred[:split], single_pred[split:]
        multi_pred_dev, multi_pred_test = multi_pred[:split], multi_pred[split:]
        dose_dev, dose_test = legacy_pred_dev.norm(dim=-1), legacy_pred_test.norm(dim=-1)
        multi_pred_dev, multi_pred_test = match_dose(multi_pred_dev, dose_dev), match_dose(multi_pred_test, dose_test)

        controls_dev, controls_test = {}, {}
        for target_name, targets in (("single", d_single), ("multi", d_multi)):
            mean_target = targets.mean(0).expand(len(eval_facts), -1)
            mean_dev, mean_test = mean_target[:split], mean_target[split:]
            controls_dev[f"{target_name}_mean"] = match_dose(mean_dev, dose_dev)
            controls_test[f"{target_name}_mean"] = match_dose(mean_test, dose_test)
            shuffled_fit, _ = fit_family(x_fit, targets, torch.cat((x_dev, x_test)))
            for seed in SHUFFLE_SEEDS:
                permutation = torch.randperm(len(targets), generator=torch.Generator().manual_seed(seed))
                shuffled_prediction, _ = shuffled_fit(False, permutation=permutation)
                shuffled_dev, shuffled_test = shuffled_prediction[:split], shuffled_prediction[split:]
                controls_dev[f"{target_name}_shuffle_{seed}"] = match_dose(shuffled_dev, dose_dev)
                controls_test[f"{target_name}_shuffle_{seed}"] = match_dose(shuffled_test, dose_test)

        model, tokenizer = load_model(specs["small"])
        encoded_dev, encoded_test = batches(tokenizer, development), batches(tokenizer, test)
        clean_dev, live_dev = run_final(model, tokenizer, encoded_dev, capture=True)
        clean_test, live_test = run_final(model, tokenizer, encoded_test, capture=True)
        clean_dev_flags = [row["correct"] for row in clean_dev]
        clean_test_flags = [row["correct"] for row in clean_test]
        donor_dev_flags, donor_test_flags = donor_flags[:split], donor_flags[split:]
        write("clean", cohort="development", results=clean_dev)
        write("clean", cohort="test", results=clean_test)

        dev_arms = {"single_rewrite_map": legacy_pred_dev, "multi_template_map": multi_pred_dev, **controls_dev}
        test_arms = {"single_rewrite_map": legacy_pred_test, "multi_template_map": multi_pred_test, **controls_test}
        summaries = {"development": {}, "test": {}}
        flag_sets = {"development": {}, "test": {}}
        for cohort, facts, encoded, live, clean_flags, donor_correct, arms in (
            ("development", development, encoded_dev, live_dev, clean_dev_flags, donor_dev_flags, dev_arms),
            ("test", test, encoded_test, live_test, clean_test_flags, donor_test_flags, test_arms),
        ):
            for name, edit in arms.items():
                flags, outcome = summarize_arm(model, tokenizer, encoded, live, edit, clean_flags,
                                              write, cohort, name, donor_correct)
                summaries[cohort][name] = outcome
                flag_sets[cohort][name] = flags
        single_test = flag_sets["test"]["single_rewrite_map"]
        multi_test = flag_sets["test"]["multi_template_map"]
        multi_vs_single = compare_flags(multi_test, single_test)
        multi_vs_mean = compare_flags(multi_test, flag_sets["test"]["multi_mean"])
        multi_vs_shuffles = {name: compare_flags(multi_test, flags)
                             for name, flags in flag_sets["test"].items() if name.startswith("multi_shuffle_")}
        test_clean_net = summaries["test"]["multi_template_map"]["net"]
        complete = dict(eligible_fit_rows=len(eligible), test_total=len(test),
                        test_clean_correct=sum(clean_test_flags), development_total=len(development),
                        development_clean_correct=sum(clean_dev_flags),
                        multi_vs_single=multi_vs_single, multi_vs_own_mean=multi_vs_mean,
                        multi_vs_own_shuffles=multi_vs_shuffles,
                        multi_target_beats_all=(test_clean_net > 0 and multi_vs_single["net"] > 0
                            and multi_vs_mean["net"] > 0 and all(v["net"] > 0 for v in multi_vs_shuffles.values())),
                        summaries=summaries)
        write("complete", **complete)
        print(f"Test clean {sum(clean_test_flags)}/{len(test)} | single={summaries['test']['single_rewrite_map']['net']:+d} | multi={summaries['test']['multi_template_map']['net']:+d} | multi_vs_single={multi_vs_single} | beats_all={complete['multi_target_beats_all']} | report {args.output}", flush=True)


if __name__ == "__main__":
    main()
