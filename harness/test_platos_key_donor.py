"""Paper-style 8B to 1.7B donor transfer with separate subject splits."""

import json
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

from compare_capital_residual import checkpoint_for
from screen_recoverable_capitals import frozen_candidates
from test_capital_recall import FACTS, city_status
from test_shared_recall_direction import EVALUATION


LAYERS = {"large": (8, 13), "small": (6, 10)}
SMALL_FIT_COUNT = 16
PROMPTS = {"capital": (("The capital of ", " is"), ("In ", ", the capital is"))}


# 1. Freeze three disjoint capital sets with established prompts and labels.
def load_cases(directory):
    with safe_open(directory / "capital_activations.safetensors", framework="pt", device="cpu") as file:
        meta = file.metadata()
    probes = [(row["country"], row["city"]) for row in json.loads(meta["rows"])]
    benchmark = [(place, city) for _, place, city in frozen_candidates(directory)]
    groups = (list(FACTS) + list(EVALUATION), probes, benchmark)
    splits = tuple([(place.casefold(), place, frozenset({city.casefold()}), "capital")
                    for place, city in rows] for rows in groups)
    all_ids = [case[0] for group in splits for case in group]
    if len(set(all_ids)) != len(all_ids) or tuple(map(len, splits)) != (44, 8, 70):
        raise RuntimeError("Expected disjoint 44/8/70 calibration, validation, and benchmark sets")
    return json.loads(meta["models"]), splits


def prompt_inputs(tokenizer, subject, device, relation, rewrite=False):
    prefix, suffix = PROMPTS[relation][int(rewrite)]
    tokens = tokenizer(prefix + subject + suffix, add_special_tokens=False,
                       return_tensors="pt", return_offsets_mapping=True)
    end = len(prefix) + len(subject)
    positions = [i for i, (lo, hi) in enumerate(tokens.offset_mapping[0].tolist())
                 if lo < end and hi > len(prefix)]
    if not positions:
        raise RuntimeError(f"Could not find the subject token in {subject!r}")
    return tokens.input_ids.to(device), positions[-1]


# 2. Capture or replace the last subject token during prefill. Greedily score all answer tokens.
@torch.inference_mode()
def run_answer(model, tokenizer, ids, position, answers, captures=(), patch=None):
    hidden, handles, witnessed = {}, [], []

    def capture(block):
        def hook(_module, _args, output):
            hidden[block] = output[0, position].clone().cpu()
        return hook

    def replace(_module, _args, output):
        edited = output.clone()
        edited[0, position] = patch[1].to(output)
        return edited

    def observe(_module, args):
        witnessed.append(args[0][0, position].clone())

    for block in captures:
        handles.append(model.model.layers[block - 1].register_forward_hook(capture(block)))
    if patch is not None:
        handles.append(model.model.layers[patch[0] - 1].register_forward_hook(replace))
        handles.append(model.model.layers[patch[0]].register_forward_pre_hook(observe))
    try:
        output = model(input_ids=ids, use_cache=True, logits_to_keep=1)
    finally:
        for handle in handles:
            handle.remove()
    if patch is not None and (
        len(witnessed) != 1 or not torch.equal(witnessed[0], patch[1].to(witnessed[0]))
    ):
        raise RuntimeError("The next block did not receive the intended donor vector")
    if set(hidden) != set(captures):
        raise RuntimeError("Missing a requested subject-token capture")

    generated_ids = []
    for step in range(10):
        predicted = output.logits[0, -1].argmax()
        token_id = predicted.item()
        ended = token_id == tokenizer.eos_token_id
        if not ended:
            generated_ids.append(token_id)
        text = tokenizer.decode(generated_ids, skip_special_tokens=True)
        states = [city_status(text, answer, ended) for answer in answers]
        if True in states:
            return True, text, hidden
        if None not in states or step == 9:
            return False, text, hidden
        output = model(input_ids=predicted.reshape(1, 1), past_key_values=output.past_key_values,
                       use_cache=True, logits_to_keep=1)


# 3. Fit the rectangular rotation on the observed row space, without a fixed PCA rank.
def row_basis(matrix):
    _, values, vh = torch.linalg.svd(matrix, full_matrices=False)
    tolerance = torch.finfo(values.dtype).eps * max(matrix.shape) * values[0]
    return vh[values > tolerance].T


def fit_map(source, target, shuffle=False):
    source, target = source.float(), target.float()
    mx, my = source.mean(0), target.mean(0)
    x, y = source - mx, target - my
    bx, by = row_basis(x), row_basis(y)
    x_coords, y_coords = x @ bx, y @ by
    if shuffle:
        y_coords = y_coords.roll(1, dims=0)
    left, strength, right = torch.linalg.svd(x_coords.T @ y_coords, full_matrices=False)
    keep = strength > torch.finfo(strength.dtype).eps * max(x_coords.shape) * strength[0]
    if not keep.any().item():
        raise RuntimeError("The calibration pairs have zero cross-covariance rank")
    return mx, my, bx @ left[:, keep], by @ right[keep].T, y.norm() / x.norm()


def cap_rank(fit, rank):
    mx, my, source_axes, target_axes, scale = fit
    return mx, my, source_axes[:, :rank], target_axes[:, :rank], scale


def select_validated(trials):
    if not trials:
        return None
    best = max(trials, key=lambda trial: trial[0])
    return best if best[0] else None


def random_rotation(fit):
    mx, my, source_axes, target_axes, scale = fit
    rank = source_axes.shape[1]
    generator = torch.Generator().manual_seed(42)
    q, r = torch.linalg.qr(torch.randn(rank, rank, generator=generator))
    q = q * r.diag().sign()
    return mx, my, source_axes @ q, target_axes, scale


def translate(vector, fit):
    mx, my, donor_axes, recipient_axes, scale = fit
    return my + (scale * ((vector.float() - mx) @ donor_axes)) @ recipient_axes.T


def transfer_pairs(cases):
    pairs = []
    for i, donor in enumerate(cases):
        for j in range(1, len(cases)):
            recipient = cases[(i + j) % len(cases)]
            if donor[3] == recipient[3] and donor[2].isdisjoint(recipient[2]):
                pairs.append((donor, recipient))
                break
    return pairs


@torch.inference_mode()
def main():
    specs, (fit_cases, validation_cases, test_cases) = load_cases(Path(__file__).parent)
    bulk_cases = fit_cases + test_cases
    device = torch.device("cuda:0")

    def load_model(size):
        checkpoint = checkpoint_for(specs[size])
        tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
        model = AutoModelForCausalLM.from_pretrained(
            checkpoint, dtype=torch.bfloat16, attn_implementation="eager", local_files_only=True,
        ).to(device).eval()
        return model, tokenizer

    def scan(model, tokenizer, size, cases, stage):
        records = {}
        for n, (key, subject, answers, relation) in enumerate(cases, 1):
            ids, pos = prompt_inputs(tokenizer, subject, device, relation)
            correct, text, hidden = run_answer(model, tokenizer, ids, pos, answers, LAYERS[size])
            records[key] = correct, text, hidden
            if stage == "validation" and not correct:
                print(f"Clean validation miss {size} {subject!r} expected={sorted(answers)} "
                      f"completion={text!r}", flush=True)
            if n % 30 == 0 or n == len(cases):
                print(f"Scanned {size} {stage} prompts {n}/{len(cases)}", flush=True)
        return records

    print(f"Known-capital benchmark, last subject token and full swap, "
          f"fit={len(fit_cases)} validation={len(validation_cases)} benchmark={len(test_cases)}",
          flush=True)
    big, big_tokenizer = load_model("large")
    big_scan = scan(big, big_tokenizer, "large", validation_cases, "validation")
    donor_validation = [case for case in validation_cases if big_scan[case[0]][0]]
    if not transfer_pairs(donor_validation):
        print("Summary unevaluable: 8B failed the known-capital validation preflight", flush=True)
        return
    big_scan.update(scan(big, big_tokenizer, "large", bulk_cases, "fit and benchmark"))
    del big
    torch.cuda.empty_cache()
    small, tokenizer = load_model("small")
    small_scan = scan(small, tokenizer, "small", validation_cases, "validation")

    def joint(cases):
        return [case for case in cases if big_scan[case[0]][0] and small_scan[case[0]][0]]

    validation_joint = joint(validation_cases)
    validation = transfer_pairs(validation_joint)
    print(f"Coverage validation donor_correct={len(donor_validation)} "
          f"recipient_correct={sum(small_scan[case[0]][0] for case in validation_cases)} "
          f"joint={len(validation_joint)} usable_swaps={len(validation)}", flush=True)
    if not validation:
        print("Summary unevaluable: no joint known-capital validation swaps", flush=True)
        return
    small_scan.update(scan(small, tokenizer, "small", bulk_cases, "fit and benchmark"))
    expanded_training = joint(fit_cases)
    original_training = expanded_training[:SMALL_FIT_COUNT]
    print(f"Coverage fit donor_correct={sum(big_scan[case[0]][0] for case in fit_cases)} "
          f"recipient_correct={sum(small_scan[case[0]][0] for case in fit_cases)} "
          f"joint={len(expanded_training)}", flush=True)
    print(f"Fit jointly recalled small={len(original_training)} expanded={len(expanded_training)} "
          f"validation_joint={len(validation_joint)} validation_swaps={len(validation)}", flush=True)
    if len(expanded_training) <= SMALL_FIT_COUNT:
        print("Summary unevaluable: too few jointly recalled facts for the larger fit", flush=True)
        return

    def fit_at(training, donor_layer, recipient_layer, shuffle=False):
        source = torch.stack([big_scan[case[0]][2][donor_layer] for case in training])
        target = torch.stack([small_scan[case[0]][2][recipient_layer] for case in training])
        return fit_map(source, target, shuffle)

    def patch_answer(case, answers, block, vector):
        ids, pos = prompt_inputs(tokenizer, case[1], device, case[3])
        correct, text, _ = run_answer(small, tokenizer, ids, pos, answers, patch=(block, vector))
        return correct, text

    for recipient_layer in LAYERS["small"]:
        native_hits = sum(patch_answer(recipient, donor[2], recipient_layer,
                                      small_scan[donor[0]][2][recipient_layer])[0]
                          for donor, recipient in validation)
        print(f"Validation same_model recipient_block={recipient_layer} "
              f"answer_flips={native_hits}/{len(validation)}", flush=True)

    trials = []
    for donor_layer in LAYERS["large"]:
        for recipient_layer in LAYERS["small"]:
            original = fit_at(original_training, donor_layer, recipient_layer)
            expanded = fit_at(expanded_training, donor_layer, recipient_layer)
            arms = {"small_fit": original, "expanded_same_rank": cap_rank(expanded, original[2].shape[1]),
                    "expanded": expanded}
            for label, candidate in arms.items():
                hits = sum(patch_answer(recipient, donor[2], recipient_layer,
                                       translate(big_scan[donor[0]][2][donor_layer], candidate))[0]
                           for donor, recipient in validation)
                trials.append((hits, label, donor_layer, recipient_layer, candidate))
                print(f"Validation {label} donor_block={donor_layer} recipient_block={recipient_layer} "
                      f"answer_flips={hits}/{len(validation)} rank={candidate[2].shape[1]}", flush=True)

    best = select_validated(trials)
    if best is None:
        print("Summary no validated donor layer pair: all validation flip counts are zero", flush=True)
        return
    hits, arm, source_block, target_block, fit = best
    training = original_training if arm == "small_fit" else expanded_training
    shuffled_fit = cap_rank(fit_at(training, source_block, target_block, shuffle=True), fit[2].shape[1])
    random_fit = random_rotation(fit)
    ties = sum(trial[0] == hits for trial in trials)
    print(f"Selected arm={arm} donor_block={source_block} recipient_block={target_block} "
          f"validation_flips={hits}/{len(validation)} tied_arms={ties}", flush=True)

    held_out_swaps = transfer_pairs(joint(test_cases))
    transfer = {"paired": 0, "shuffled": 0, "random": 0, "same_model": 0}
    for donor, recipient in held_out_swaps:
        source = big_scan[donor[0]][2][source_block]
        vectors = {"paired": translate(source, fit), "shuffled": translate(source, shuffled_fit),
                   "random": translate(source, random_fit),
                   "same_model": small_scan[donor[0]][2][target_block]}
        for label, vector in vectors.items():
            transfer[label] += patch_answer(recipient, donor[2], target_block, vector)[0]
    print("Summary heldout_interchange " + " ".join(f"{k}={v}/{len(held_out_swaps)}"
                                                   for k, v in transfer.items()), flush=True)

    misses = [case for case in test_cases if big_scan[case[0]][0] and not small_scan[case[0]][0]]
    recovered = {"eligible": 0, "paired": 0, "shuffled": 0, "random": 0, "paired_only": 0}
    for case in misses:
        key, subject, answers, relation = case
        reworded, pos = prompt_inputs(tokenizer, subject, device, relation, rewrite=True)
        known, _, _ = run_answer(small, tokenizer, reworded, pos, answers)
        if not known:
            continue
        recovered["eligible"] += 1
        source = big_scan[key][2][source_block]
        paired, text = patch_answer(case, answers, target_block, translate(source, fit))
        shuffled, _ = patch_answer(case, answers, target_block, translate(source, shuffled_fit))
        random, _ = patch_answer(case, answers, target_block, translate(source, random_fit))
        recovered["paired"] += paired
        recovered["shuffled"] += shuffled
        recovered["random"] += random
        recovered["paired_only"] += paired and not (shuffled or random)
        print(f"Rescue {subject!r} clean={small_scan[key][1]!r} aligned={text!r} "
              f"paired={paired} shuffled={shuffled} random={random}", flush=True)
    print(f"Summary heldout_recall donor_correct_recipient_miss={len(misses)} "
          + " ".join(f"{k}={v}" for k, v in recovered.items()), flush=True)

    guards = [case for case in test_cases if small_scan[case[0]][0]][:12]
    retained = sum(patch_answer(case, case[2], target_block,
                                translate(big_scan[case[0]][2][source_block], fit))[0]
                   for case in guards)
    print(f"Summary guard retained={retained}/{len(guards)} lost={len(guards) - retained}", flush=True)


if __name__ == "__main__":
    main()
