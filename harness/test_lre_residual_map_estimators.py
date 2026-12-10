"""Select a supported/regularized residual-map estimator on development sites, then test once."""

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

from compare_capital_residual import checkpoint_for
from test_lre_donor_contribution import (
    COUNTRY_ALIASES, COUNTRY_CAP, LAST_INSCRIPTION, SOURCE, SOURCE_SHA256,
    read_frozen,
)
from test_lre_donor_positions import batches
from test_lre_residual_map import (
    BLOCK, DIRECTORY, RELATION, Fact, load_model, run_final, subject_key,
)
from test_lre_residual_map_replication import (
    REPORT_SHA256, check_replay, prepare_replication, read_frozen as read_reference,
)
from test_platos_key_lre_followup import DATA
from test_platos_key_lre_rescue_strength import net_outcome


DEVELOPMENT_REPORT = DIRECTORY / "lre_donor_contribution.jsonl"
DEVELOPMENT_SHA256 = "095eb41270abfbcb8373460884462e158c545ea174fd6f4d0b96739b5693d019"
TEST_TAG = "map-estimator-unesco-v2"
PROCRUSTES_RANKS = (1, 2, 4, 8, 12)
RIDGE_RELATIVE_LAMBDAS = (1e-3, 1e-2, 1e-1, 1.0)


def load_facts(manifest_rows):
    return [Fact(**{k: v for k, v in row.items() if k != "unesco_id"}) for row in manifest_rows]


def next_unesco_holdout(development_manifest, count=96):
    """Select a deterministic second site cohort, disjoint by site ID and subject."""
    raw = json.loads(read_frozen(SOURCE, SOURCE_SHA256))
    relation = json.loads((DATA / f"{RELATION}.json").read_bytes())
    left, right = relation["prompt_templates_zs"][0].split("{}")
    prior_ids = {str(row["unesco_id"]) for row in development_manifest["fresh"]}
    seen_subjects = {subject_key(row["subject"]) for row in development_manifest["fresh"]}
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
        accepted.append(Fact(RELATION, subject, left + subject + right, len(left), aliases))
        ids.append(site_id)
        if len(accepted) == count:
            break
    if len(accepted) != count or len(set(ids)) != count:
        raise ValueError(f"Expected {count} fresh UNESCO sites, found {len(accepted)}")
    return accepted, ids, country_counts


def fit_estimators(x_fit, d_fit, x_eval):
    """Return the legacy map and maps constrained to observed training directions."""
    x_fit, d_fit, x_eval = x_fit.float(), d_fit.float(), x_eval.float()
    x_mean, d_mean = x_fit.mean(0), d_fit.mean(0)
    xc, dc = x_fit - x_mean, d_fit - d_mean
    source_norm, target_norm = xc.norm(), dc.norm()
    if min(float(source_norm), float(target_norm)) <= 0:
        raise ValueError("Fit inputs need nonzero centered variation")
    scale = target_norm / source_norm
    centered_eval = x_eval - x_mean
    u, singular, vh = torch.linalg.svd(xc.T @ dc, full_matrices=False)
    tolerance = singular[0] * max(xc.shape[1], dc.shape[1]) * torch.finfo(singular.dtype).eps
    supported_rank = int((singular > tolerance).sum())
    if supported_rank != 12:
        raise ValueError(f"Expected the frozen 13-pair effective rank 12, got {supported_rank}")

    estimates = {"legacy_full_procrustes": d_mean + (centered_eval @ (u @ vh)) * scale}
    for rank in dict.fromkeys(min(r, supported_rank) for r in PROCRUSTES_RANKS):
        estimates[f"truncated_procrustes_r{rank}"] = (
            d_mean + (centered_eval @ (u[:, :rank] @ vh[:rank, :])) * scale
        )

    gram = xc @ xc.T
    eigenvalues = torch.linalg.eigvalsh(gram)
    positive = eigenvalues[eigenvalues > eigenvalues[-1] * torch.finfo(eigenvalues.dtype).eps * len(x_fit)]
    reference_eigenvalue = positive.median()
    for relative_lambda in RIDGE_RELATIVE_LAMBDAS:
        lam = reference_eigenvalue * relative_lambda
        coefficients = torch.linalg.solve(gram + lam * torch.eye(len(x_fit), device=gram.device), dc)
        weights = xc.T @ coefficients
        estimates[f"ridge_lambda_{relative_lambda:g}"] = d_mean + centered_eval @ weights

    return estimates, dict(rank=supported_rank, tolerance=float(tolerance), scale=float(scale),
                            singular_values=singular.tolist(), ridge_reference_eigenvalue=float(reference_eigenvalue))


def match_dose(direction, reference_norms):
    row_norms = direction.norm(dim=-1, keepdim=True)
    if not torch.all(torch.isfinite(row_norms) & (row_norms > 1e-8)):
        raise ValueError("An estimator produced zero or nonfinite edits")
    return direction * (reference_norms[:, None] / row_norms)


def compare_flags(candidate, baseline):
    wins = sum(a and not b for a, b in zip(candidate, baseline, strict=True))
    losses = sum(b and not a for a, b in zip(candidate, baseline, strict=True))
    return dict(wins=wins, losses=losses, net=wins - losses)


def score_arm(model, tokenizer, encoded, live, edit, clean_flags, write, cohort, name, donor_flags=None):
    started = perf_counter()
    rows, _ = run_final(model, tokenizer, encoded, replacement=live + edit)
    flags = [row["correct"] for row in rows]
    misses = [i for i, value in enumerate(clean_flags) if not value]
    guards = [i for i, value in enumerate(clean_flags) if value]
    result = net_outcome(flags, misses, guards)
    if donor_flags is not None:
        result["donor_correct_misses"] = sum(not clean_flags[i] and donor_flags[i] for i in range(len(flags)))
        result["donor_correct_rescues"] = sum(flags[i] and not clean_flags[i] and donor_flags[i]
                                              for i in range(len(flags)))
    delivered = (live + edit).to(torch.bfloat16).float() - live
    write("arm", cohort=cohort, arm=name, summary=result, results=rows,
          delivered_norms=delivered.norm(dim=1).tolist(),
          seconds=perf_counter() - started)
    return flags, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DIRECTORY / "lre_residual_map_estimators.jsonl")
    parser.add_argument("--cache-dir", type=Path, required=True,
                        help="Path to the local frozen activation captures from the earlier residual-map run")
    args = parser.parse_args()

    history = [json.loads(line) for line in read_frozen(DEVELOPMENT_REPORT, DEVELOPMENT_SHA256).splitlines()]
    development_manifest = next(row for row in history if row["kind"] == "manifest")
    development = load_facts(development_manifest["fresh"])
    test, test_ids, test_countries = next_unesco_holdout(development_manifest)
    first, specs, selection, fit_ids, para_ids, donor_fit, _, _ = prepare_replication(args.cache_dir)
    fitting = [Fact(**row) for row in first["fitting"]]
    paraphrases = [Fact(**row) for _, row in first["paraphrases"]]
    fit_prompts = [fitting[i] for i in fit_ids]
    para_prompts = [paraphrases[i] for i in para_ids]
    print(f"13 frozen fit pairs | development={len(development)} previously seen sites | fresh test={len(test)} | block {BLOCK}", flush=True)

    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    with args.output.open("x", encoding="utf-8", buffering=1) as log:
        def write(kind, **row):
            print(json.dumps(dict(kind=kind, **row), ensure_ascii=False, allow_nan=False), file=log)

        write("manifest", models=specs, block=BLOCK, relation=RELATION,
              fit_ids=fit_ids, paraphrase_ids=para_ids, fitting=[asdict(f) for f in fit_prompts],
              development=[asdict(f) | {"unesco_id": r["unesco_id"]} for f, r in zip(development, development_manifest["fresh"], strict=True)],
              fresh=[asdict(f) | {"unesco_id": site_id} for f, site_id in zip(test, test_ids, strict=True)],
              fresh_countries=dict(test_countries), source_sha256=SOURCE_SHA256,
              development_report_sha256=DEVELOPMENT_SHA256, source_script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              estimator_protocol="rank/lambda selected only on the previous 96-site cohort; final comparison uses a second subject-disjoint 96-site cohort",
              procrustes_ranks=list(PROCRUSTES_RANKS), ridge_relative_lambdas=list(RIDGE_RELATIVE_LAMBDAS))

        # Capture donor states for both evaluation cohorts in one pass.
        model, tokenizer = load_model(specs["large"])
        eval_facts = development + test
        donor_rows, donor_states = run_final(model, tokenizer, batches(tokenizer, eval_facts), capture=True)
        del model
        torch.cuda.empty_cache()
        x_dev, x_test = donor_states[:len(development)], donor_states[len(development):]
        write("donor", development=donor_rows[:len(development)], test=donor_rows[len(development):])

        model, tokenizer = load_model(specs["small"])
        # Replay the complete 42-row cohorts using the original batch partition.
        # Running only the 13 selected rows changes batch shapes and can shift a
        # near-tied greedy token even when prompts, weights, and decoding match.
        direct, y_all = run_final(model, tokenizer, batches(tokenizer, fitting), capture=True)
        alternate, y_good_all = run_final(model, tokenizer, batches(tokenizer, paraphrases), capture=True)
        direct_drift = check_replay(selection["direct"], direct)
        paraphrase_drift = check_replay(selection["paraphrases"], alternate)
        def drift_rows(reference, actual, facts, indices):
            return [dict(index=i, subject=facts[i].subject, prompt=facts[i].prompt,
                         expected=reference[i], actual=actual[i])
                    for i in indices]
        write("fit_replay", direct_drift=direct_drift, paraphrase_drift=paraphrase_drift,
              direct_mismatches=drift_rows(selection["direct"], direct, fitting, direct_drift),
              paraphrase_mismatches=drift_rows(selection["paraphrases"], alternate, paraphrases, paraphrase_drift))
        if direct_drift or paraphrase_drift:
            write("decision", reason="frozen_fit_answers_changed")
            print("Stopped: one or more frozen fitting answers changed.", flush=True)
            return
        y = y_all[fit_ids]
        y_good = y_good_all[para_ids]
        deltas = y_good - y
        x_eval = torch.cat((x_dev, x_test))
        predictions, fit_stats = fit_estimators(donor_fit, deltas, x_eval)
        write("fit", stats=fit_stats, rows=len(fit_ids))
        split = len(development)
        pred_dev = {name: value[:split] for name, value in predictions.items()}
        pred_test = {name: value[split:] for name, value in predictions.items()}
        legacy_norm_dev = pred_dev["legacy_full_procrustes"].norm(dim=-1)
        legacy_norm_test = pred_test["legacy_full_procrustes"].norm(dim=-1)
        mean_direction = deltas.mean(0).expand(len(development), -1)
        mean_test = deltas.mean(0).expand(len(test), -1)
        candidates_dev = {name: match_dose(value, legacy_norm_dev) for name, value in pred_dev.items()}
        candidates_test = {name: match_dose(value, legacy_norm_test) for name, value in pred_test.items()}
        means_dev = match_dose(mean_direction, legacy_norm_dev)
        means_test = match_dose(mean_test, legacy_norm_test)

        encoded_dev = batches(tokenizer, development)
        donor_dev_flags = [row["correct"] for row in donor_rows[:len(development)]]
        clean_dev, live_dev = run_final(model, tokenizer, encoded_dev, capture=True)
        clean_dev_flags = [row["correct"] for row in clean_dev]
        write("clean", cohort="development", results=clean_dev)
        validation_scores = {}
        mean_flags, mean_score = score_arm(model, tokenizer, encoded_dev, live_dev, means_dev,
                                           clean_dev_flags, write, "development", "shared_mean", donor_dev_flags)
        for name, edit in candidates_dev.items():
            flags, score = score_arm(model, tokenizer, encoded_dev, live_dev, edit,
                                     clean_dev_flags, write, "development", name, donor_dev_flags)
            validation_scores[name] = dict(net_clean=score["net"], vs_mean=compare_flags(flags, mean_flags),
                                           complexity=(int(name.rsplit("r", 1)[1]) if name.startswith("truncated") else 10_000 if name.startswith("ridge") else 20_000))
        # Select using development only: maximize paired advantage over its same-dose mean,
        # then clean net gain, then prefer fewer fitted directions.
        selected_name = max(validation_scores, key=lambda name: (
            validation_scores[name]["vs_mean"]["net"], validation_scores[name]["net_clean"],
            -validation_scores[name]["complexity"],
        ))
        write("selection", selected=selected_name, development_scores=validation_scores,
              shared_mean=mean_score)
        print(f"Frozen on development: {selected_name} | paired-vs-mean net {validation_scores[selected_name]['vs_mean']['net']:+d}", flush=True)

        encoded_test = batches(tokenizer, test)
        donor_test_flags = [row["correct"] for row in donor_rows[len(development):]]
        clean_test, live_test = run_final(model, tokenizer, encoded_test, capture=True)
        clean_test_flags = [row["correct"] for row in clean_test]
        write("clean", cohort="test", results=clean_test)
        test_mean_flags, test_mean_score = score_arm(model, tokenizer, encoded_test, live_test, means_test,
                                                    clean_test_flags, write, "test", "shared_mean", donor_test_flags)
        test_scores = {}
        test_flags = {"shared_mean": test_mean_flags}
        for name in ("legacy_full_procrustes", selected_name):
            flags, score = score_arm(model, tokenizer, encoded_test, live_test, candidates_test[name],
                                     clean_test_flags, write, "test", name, donor_test_flags)
            test_scores[name] = dict(summary=score, vs_mean=compare_flags(flags, test_mean_flags))
            test_flags[name] = flags
        # The shuffled control preserves the source/target samples and the delivered dose.
        shuffled_order = torch.randperm(len(deltas), generator=torch.Generator().manual_seed(101))
        shuffled_predictions, shuffled_stats = fit_estimators(donor_fit, deltas[shuffled_order], x_test)
        shuffled_edit = match_dose(shuffled_predictions["legacy_full_procrustes"], legacy_norm_test)
        shuffled_flags, shuffled_score = score_arm(model, tokenizer, encoded_test, live_test, shuffled_edit,
                                                   clean_test_flags, write, "test", "legacy_shuffled_101", donor_test_flags)
        test_scores["legacy_shuffled_101"] = dict(summary=shuffled_score,
                                                  vs_mean=compare_flags(shuffled_flags, test_mean_flags))
        test_flags["legacy_shuffled_101"] = shuffled_flags
        selected_vs_legacy = compare_flags(test_flags[selected_name], test_flags["legacy_full_procrustes"])
        selected_vs_shuffle = compare_flags(test_flags[selected_name], test_flags["legacy_shuffled_101"])
        write("complete", selection=selected_name, validation_scores=validation_scores,
              test_scores=test_scores, test_total=len(test), development_total=len(development),
              test_clean_correct=sum(clean_test_flags), test_clean_misses=len(test)-sum(clean_test_flags),
              shuffled_fit_stats=shuffled_stats, development_mean_summary=test_mean_score,
              paired_vs_mean=test_scores[selected_name]["vs_mean"],
              selected_vs_legacy=selected_vs_legacy, selected_vs_shuffle=selected_vs_shuffle,
              selected_beats_all_controls=(test_scores[selected_name]["summary"]["net"] > 0
                  and selected_vs_legacy["net"] > 0
                  and test_scores[selected_name]["vs_mean"]["net"] > 0
                  and selected_vs_shuffle["net"] > 0))
        print(f"Test clean {sum(clean_test_flags)}/{len(test)} | selected {selected_name} net {test_scores[selected_name]['summary']['net']:+d} | report {args.output}", flush=True)


if __name__ == "__main__":
    main()
