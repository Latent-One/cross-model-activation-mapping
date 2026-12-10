"""Test native paraphrase replacements at one, two, and many prompt positions."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from time import perf_counter

import torch
from transformers import AutoTokenizer

from compare_capital_residual import checkpoint_for
from test_lre_full_replacement import scored_rows
from test_lre_native_paraphrase import select_cases
from test_platos_key_lre_followup import BLOCK, DIRECTORY, TOKEN_BUDGET, encode_batch, load_model


REFERENCE = DIRECTORY / "lre_native_paraphrase.jsonl"
REFERENCE_SHA256 = "a1ac365230ac7b56d549395161cb37220eb5bed7fc3ce6a384d79200eda07da1"
POSITIONS = ("subject", "final", "subject_and_final", "full_overlap")
SEEDS = (101, 211)


def pair_positions(direct, paraphrase):
    ids, mask, subjects = direct
    alternate_ids, alternate_mask, alternate_subjects = paraphrase
    final, alternate_final = ids.shape[1] - 1, alternate_ids.shape[1] - 1
    groups = {name: [] for name in POSITIONS}
    for row, (subject, alternate_subject, length, alternate_length) in enumerate(zip(
            subjects.tolist(), alternate_subjects.tolist(), mask.sum(1).tolist(),
            alternate_mask.sum(1).tolist(), strict=True)):
        subject_pair = (subject, alternate_subject)
        final_pair = (final, alternate_final)
        overlap = min(length, alternate_length)
        groups["subject"].append([subject_pair])
        groups["final"].append([final_pair])
        both = {subject_pair[0]: subject_pair[1], final_pair[0]: final_pair[1]}
        groups["subject_and_final"].append(list(both.items()))
        groups["full_overlap"].append([(final - offset, alternate_final - offset)
                                      for offset in range(overlap - 1, -1, -1)])
        for pairs in (group[row] for group in groups.values()):
            if any(not mask[row, target] or not alternate_mask[row, source] for target, source in pairs):
                raise ValueError("Patch position points to padding")
    return groups


@torch.inference_mode()
def generate(model, tokenizer, batch, replacements=None, capture=False):
    ids, attention, _ = (tensor.to(model.device) for tensor in batch)
    handles, captured, written, observed = [], [], [], []
    block = model.model.layers[BLOCK - 1]
    if replacements is not None:
        mask, values = (tensor.to(model.device) for tensor in replacements)

    def at_block_output(_module, _args, hidden):
        if hidden.shape[1] != ids.shape[1]:
            return hidden
        if capture:
            captured.append(hidden.cpu())
        if replacements is None:
            return hidden
        edited = hidden.clone()
        edited[mask] = values.to(hidden.dtype)
        written.append(edited)
        return edited

    def at_next_block(_module, args):
        if args[0].shape[1] == ids.shape[1]:
            observed.append(args[0].clone())

    try:
        if capture or replacements is not None:
            handles.append(block.register_forward_hook(at_block_output))
        if replacements is not None:
            handles.append(model.model.layers[BLOCK].register_forward_pre_hook(at_next_block))
        output = model.generate(input_ids=ids, attention_mask=attention, do_sample=False, use_cache=True,
                                max_new_tokens=TOKEN_BUDGET, eos_token_id=tokenizer.eos_token_id,
                                pad_token_id=tokenizer.eos_token_id, return_dict_in_generate=False)
        if replacements is not None and (len(written) != 1 or len(observed) != 1
                                         or not torch.equal(written[0], observed[0])):
            raise RuntimeError("The next block did not receive the exact requested prefill state")
        if capture and len(captured) != 1:
            raise RuntimeError("Expected exactly one prefill capture")
    finally:
        for handle in handles:
            handle.remove()

    raw = []
    for tokens in output[:, ids.shape[1]:].cpu().tolist():
        eos = tokenizer.eos_token_id in tokens
        if eos:
            tokens = tokens[:tokens.index(tokenizer.eos_token_id)]
        raw.append(dict(text=tokenizer.decode(tokens, skip_special_tokens=True), stop="eos" if eos else "token_limit"))
    return raw, captured[0] if capture else None


def make_replacements(original, paraphrased, pairs, seed=None):
    mask = torch.zeros(original.shape[:2], dtype=torch.bool)
    values = []
    generator = None if seed is None else torch.Generator().manual_seed(seed)
    edit_norms = []
    for row, pair in enumerate(pairs):
        target, source = zip(*sorted(pair), strict=True)
        mask[row, list(target)] = True
        base = original[row, list(target)].float()
        replacement = paraphrased[row, list(source)].float()
        if generator is not None:
            noise = torch.randn(base.shape, generator=generator)
            magnitude = (replacement - base).norm()
            replacement = base + noise * (magnitude / noise.norm())
        replacement = replacement.to(original.dtype)
        edit_norms.append(float((replacement.float() - base).norm()))
        values.append(replacement)
    return (mask, torch.cat(values)), edit_norms


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspect", action="store_true", help="Verify case selection and patch positions on CPU")
    parser.add_argument("--cache-dir", type=Path, default=DIRECTORY / "platos_key_capped_fit_captures")
    parser.add_argument("--output", type=Path, default=DIRECTORY / "lre_patch_positions.jsonl")
    args = parser.parse_args()
    raw = REFERENCE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != REFERENCE_SHA256:
        raise ValueError("The completed native paraphrase report has changed")
    specs, _, sources, facts, paraphrases = select_cases(args.cache_dir)
    previous_manifest = json.loads(raw.splitlines()[0])
    if previous_manifest["case_indices"] != sources or previous_manifest["block"] != BLOCK:
        raise ValueError("Case IDs or block differ from the previous native paraphrase run")

    spec = specs["small"]
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_for(spec), local_files_only=True)
    direct = encode_batch(tokenizer, facts, "cpu")
    alternate = encode_batch(tokenizer, paraphrases, "cpu")
    groups = pair_positions(direct, alternate)
    overlap = [len(pairs) for pairs in groups["full_overlap"]]
    print(f"{len(facts)} cases | block {BLOCK} | {min(overlap)}–{max(overlap)} overlapping tokens per prompt", flush=True)
    if args.inspect:
        return

    with args.output.open("x", encoding="utf-8", buffering=1) as log:
        def write(kind, **row):
            print(json.dumps(dict(kind=kind, **row), ensure_ascii=False, allow_nan=False), file=log)

        write("manifest", reference_sha256=REFERENCE_SHA256, model=spec, block=BLOCK, seeds=SEEDS,
              facts=[asdict(f) for f in facts], paraphrases=[asdict(f) for f in paraphrases], case_indices=sources,
              positions=groups, direct_ids=direct[0].tolist(), paraphrase_ids=alternate[0].tolist(),
              script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
        started = perf_counter()
        model, tokenizer = load_model(spec)
        torch.cuda.synchronize()
        write("load", seconds=perf_counter() - started)
        clean_raw, original = generate(model, tokenizer, direct, capture=True)
        probe_raw, paraphrased = generate(model, tokenizer, alternate, capture=True)
        clean, probe = scored_rows(clean_raw, facts), scored_rows(probe_raw, paraphrases)
        verified = [i for i, (a, b) in enumerate(zip(clean, probe, strict=True)) if not a["correct"] and b["correct"]]
        write("baseline", clean=clean, paraphrase=probe, verified=[sources[i] for i in verified])
        print(f"Verified {len(verified)}/{len(facts)} original misses and successful paraphrases", flush=True)
        if not verified:
            write("decision", reason="no_verified_cases")
            return

        outcomes = {}
        for position, pairs in groups.items():
            for seed in (None, *SEEDS):
                encoded_patch, norms = make_replacements(original, paraphrased, pairs, seed)
                arm = f"{position}_native" if seed is None else f"{position}_random_{seed}"
                started = perf_counter()
                raw, _ = generate(model, tokenizer, direct, replacements=encoded_patch)
                rows = scored_rows(raw, facts)
                outcomes[arm] = [rows[i]["correct"] for i in verified]
                count = sum(outcomes[arm])
                write("arm", arm=arm, rescued=count, total=len(verified), edit_norms=norms, results=rows,
                      seconds=perf_counter() - started)
                print(f"{arm}: {count}/{len(verified)} rescued", flush=True)
        counts = {name: sum(outcome) for name, outcome in outcomes.items()}
        per_case = [dict(case_index=sources[i], **{name: values[j] for name, values in outcomes.items()})
                    for j, i in enumerate(verified)]
        write("complete", counts=counts, per_case=per_case)
        print(f"Complete | report {args.output}", flush=True)


if __name__ == "__main__":
    main()
