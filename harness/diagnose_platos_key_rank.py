"""Separate recipient information loss from 8B map error at a fixed layer pair."""

import argparse
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from compare_capital_residual import checkpoint_for
from test_platos_key_donor import fit_map, load_cases, prompt_inputs, run_answer, transfer_pairs, translate


DONOR_BLOCK = 13
RECIPIENT_BLOCK = 6
FIT_TEMPLATES = (
    ("In ", ", the capital is"),
    ("The capital city of ", " is"),
    ("The national capital of ", " is"),
    ("The city that serves as the capital of ", " is"),
)


# 1. Reuse the prior prompt split, recall scorer, and fixed subject-token sites.
@torch.inference_mode()
def scan(model, tokenizer, cases, block, device):
    records = {}
    for key, subject, answers, relation in cases:
        ids, position = prompt_inputs(tokenizer, subject, device, relation)
        correct, text, hidden = run_answer(model, tokenizer, ids, position, answers, (block,))
        records[key] = correct, text, hidden[block]
    return records


def encode_fit_context(tokenizer, subject, prefix, suffix, device):
    encoded = tokenizer(prefix + subject + suffix, add_special_tokens=False,
                        return_tensors="pt", return_offsets_mapping=True)
    end = len(prefix) + len(subject)
    positions = [i for i, (lo, hi) in enumerate(encoded.offset_mapping[0].tolist())
                 if lo < end and hi > len(prefix)]
    if not positions:
        raise RuntimeError(f"Could not locate the subject token of {subject!r}")
    return encoded.input_ids.to(device), positions[-1]


@torch.inference_mode()
def scan_fit_contexts(model, tokenizer, fit_cases, block, device):
    recalled = {}
    for key, subject, answers, _ in fit_cases:
        for index, (prefix, suffix) in enumerate(FIT_TEMPLATES):
            ids, position = encode_fit_context(tokenizer, subject, prefix, suffix, device)
            correct, _, hidden = run_answer(model, tokenizer, ids, position, answers, (block,))
            if correct:
                recalled[key, index] = hidden[block]
    return recalled


def project(vector, basis):
    return (vector @ basis) @ basis.T


# 2. Give the native and mapped states exactly the same target-space restriction.
def interchange_vectors(original, native, mapped, target_mean, basis):
    h = original.float()
    y = native.float()
    return {
        "native_full": native,
        "native_projected": target_mean + project(y - target_mean, basis),
        "native_preserved": h + project(y - h, basis),
        "mapped_full": mapped,
        "mapped_preserved": h + project(mapped - h, basis),
    }


def preserving_vectors(original, mapped, shuffled, basis):
    h = original.float()
    paired = h + project(mapped - h, basis)
    shuffled_delta = project(shuffled - h, basis)
    shuffled_size = shuffled_delta.norm()
    if shuffled_size.item() > 0:
        delivered_size = (paired.to(original).float() - h).norm()
        shuffled_delta = shuffled_delta * (delivered_size / shuffled_size)
    return {
        "mapped_full": mapped,
        "mapped_preserved": paired,
        "shuffled_preserved": h + shuffled_delta,
    }


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expanded-fit", action="store_true",
                        help="Add four predeclared wordings for fit subjects only")
    args = parser.parse_args()
    specs, (fit_cases, validation_cases, benchmark) = load_cases(Path(__file__).parent)
    cases = fit_cases + validation_cases + benchmark
    device = torch.device("cuda:0")

    def load_model(size):
        checkpoint = checkpoint_for(specs[size])
        tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            checkpoint, dtype=torch.bfloat16, attn_implementation="eager", local_files_only=True
        ).to(device).eval()
        return model, tokenizer

    print(f"Fixed donor block {DONOR_BLOCK}, recipient block {RECIPIENT_BLOCK}; "
          f"subject token, expanded_fit={args.expanded_fit}", flush=True)
    large, large_tokenizer = load_model("large")
    donor = scan(large, large_tokenizer, cases, DONOR_BLOCK, device)
    extra_source = {}
    if args.expanded_fit:
        extra_source = scan_fit_contexts(large, large_tokenizer, fit_cases, DONOR_BLOCK, device)
        print(f"8B recalled {len(extra_source)} extra fit contexts", flush=True)
    del large
    torch.cuda.empty_cache()
    model, tokenizer = load_model("small")
    recipient = scan(model, tokenizer, cases, RECIPIENT_BLOCK, device)
    extra_target = {}
    if args.expanded_fit:
        extra_target = scan_fit_contexts(model, tokenizer, fit_cases, RECIPIENT_BLOCK, device)
        print(f"1.7B recalled {len(extra_target)} extra fit contexts", flush=True)

    def joint(group):
        return [case for case in group if donor[case[0]][0] and recipient[case[0]][0]]

    fitted = joint(fit_cases)
    if len(fitted) != 34:
        print(f"Summary unevaluable: fit reproduced {len(fitted)}/34 jointly recalled facts", flush=True)
        return
    paired_contexts = sorted(extra_source.keys() & extra_target.keys())
    source = torch.stack([donor[case[0]][2] for case in fitted]
                         + [extra_source[key] for key in paired_contexts])
    target = torch.stack([recipient[case[0]][2] for case in fitted]
                         + [extra_target[key] for key in paired_contexts])
    fit = fit_map(source, target)
    shuffled = fit_map(source, target, shuffle=True)
    target_mean, basis = fit[1], fit[3]
    print(f"Coverage original_fit_joint={len(fitted)} extra_joint={len(paired_contexts)} "
          f"rank={basis.shape[1]} validation_joint={len(joint(validation_cases))} "
          f"benchmark_joint={len(joint(benchmark))}", flush=True)
    if args.expanded_fit and basis.shape[1] <= 33:
        print("Summary unevaluable: the added contexts did not increase the fitted rank", flush=True)
        return
    if not args.expanded_fit and basis.shape[1] != 33:
        print("Summary unevaluable: the original fit did not reproduce rank 33", flush=True)
        return

    def test_vectors(group, case, answers, vectors):
        key, subject, _, relation = case
        ids, position = prompt_inputs(tokenizer, subject, device, relation)
        results = {}
        native = recipient[key][2]
        delivered_norms = {}
        for label, vector in vectors.items():
            correct, text, _ = run_answer(
                model, tokenizer, ids, position, answers, patch=(RECIPIENT_BLOCK, vector)
            )
            results[label] = correct
            delivered_norms[label] = (vector.to(native).float() - native.float()).norm().item()
            print(f"{group} {subject!r} {label} completion={text!r} correct={correct} "
                  f"edit_norm={delivered_norms[label]:.5g}", flush=True)
        if "shuffled_preserved" in delivered_norms:
            size = delivered_norms["mapped_preserved"]
            ratio = delivered_norms["shuffled_preserved"] / size if size else 0.0
            matched = abs(ratio - 1.0) <= 0.01
            results["shuffled_norm_matched"] = matched
            print(f"{group} {subject!r} shuffled_to_paired_norm_ratio={ratio:.5g} matched={matched}",
                  flush=True)
        return results

    def summarize(group, rows):
        if not rows:
            print(f"Summary {group} unevaluable: no eligible cases", flush=True)
            return
        counts = " ".join(f"{key}={sum(row[key] for row in rows)}/{len(rows)}" for key in rows[0])
        print(f"Summary {group} {counts}", flush=True)

    # 3. Interchange checks whether an answer survives compression in the recipient.
    for label, group in (("validation", validation_cases), ("interchange", benchmark)):
        records = []
        for source_case, target_case in transfer_pairs(joint(group)):
            d, r = source_case[0], target_case[0]
            vectors = interchange_vectors(recipient[r][2], recipient[d][2],
                                          translate(donor[d][2], fit), target_mean, basis)
            records.append(test_vectors(label, target_case, source_case[2], vectors))
        summarize(label, records)

    # 4. Check real recall rescue and losses with the other recipient directions kept.
    recalls, guards = [], []
    for case in benchmark:
        key, subject, answers, relation = case
        if recipient[key][0]:
            if len(guards) >= 12:
                continue
            label, output = "guard", guards
        elif donor[key][0]:
            ids, position = prompt_inputs(tokenizer, subject, device, relation, rewrite=True)
            known, _, _ = run_answer(model, tokenizer, ids, position, answers)
            if not known:
                continue
            label, output = "rescue", recalls
        else:
            continue
        source_vector = donor[key][2]
        vectors = preserving_vectors(recipient[key][2], translate(source_vector, fit),
                                     translate(source_vector, shuffled), basis)
        output.append(test_vectors(label, case, answers, vectors))

    summarize("rescue", recalls)
    summarize("guard", guards)
    matched = [row for row in recalls if row["shuffled_norm_matched"]]
    controlled = sum(row["mapped_preserved"] and not row["shuffled_preserved"] for row in matched)
    print(f"Summary preserved_rescues_over_shuffle={controlled}/{len(matched)}", flush=True)


if __name__ == "__main__":
    main()
