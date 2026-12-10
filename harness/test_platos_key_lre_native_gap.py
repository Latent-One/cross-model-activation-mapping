"""Trace the seven native-only donor flips from the completed capped-fit run."""

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoTokenizer

from test_platos_key_lre_capped_fit import CAPTURE_SCHEMA, fit_family, prepare_experiment
from test_platos_key_lre_followup import BLOCK, DIRECTORY, Fact, encode_batch, load_model, run_arm
from compare_capital_residual import checkpoint_for


REFERENCE = DIRECTORY / "platos_key_lre_capped_fit.jsonl"
REFERENCE_SHA256 = "a70fd39b133c4b488f8e69a5abe2cc3b7eb71ad7f02f52886119c52c79500ce7"
HALF = 0.5


def load_reference(cache_dir):
    raw = REFERENCE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != REFERENCE_SHA256:
        raise ValueError("The capped-fit log differs from the reviewed run")
    reference = [json.loads(line) for line in raw.splitlines()]
    manifest = reference[0]
    for name, digest in manifest["source_hashes"].items():
        if hashlib.sha256((DIRECTORY / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"The reference dependency has changed: {name}")
    specs, _, original_batch, _ = prepare_experiment()
    capture_inputs = {field: manifest[field] for field in ("models", "block", "batch_size", "token_budget", "fit",
                                                           "test", "torch_version", "transformers_version", "device")}
    capture_inputs.update(source_hashes={k: v for k, v in manifest["source_hashes"].items()
                                         if k != "test_platos_key_lre_capped_fit.py"},
                          original_batch=[asdict(f) for f in original_batch], schema=CAPTURE_SCHEMA)
    key = hashlib.sha256(json.dumps(capture_inputs, sort_keys=True).encode()).hexdigest()
    states = {}
    for role, spec in specs.items():
        with safe_open(cache_dir / f"{role}.safetensors", framework="pt", device="cpu") as file:
            metadata = file.metadata()
            if metadata["key"] != key or json.loads(metadata["checkpoint"]) != spec or int(metadata["block"]) != BLOCK:
                raise ValueError(f"Unexpected activation cache for {role}")
            states[role] = {name: file.get_tensor(name) for name in ("fit", "test")}

    selection = next(r for r in reference if r["kind"] == "selection")
    historical = {}
    for arm in ("original", "native"):
        historical[arm] = {(x["case"], x["donor_slot"]): x for r in reference
                           if r["kind"] == "batch" and r["arm"] == arm for x in r["results"] if x["scored"]}
    historical["clean"] = {(x["case"], x["donor_slot"]): x for r in reference
                           if r["kind"] == "clean_recipient" for x in r["results"]}
    misses = [case for (case, slot), row in historical["native"].items()
              if slot == 0 and row["intended"] and not historical["original"][(case, slot)]["intended"]]
    if len(misses) != 7:
        raise ValueError("Expected seven scored cases with a native flip and a mapped miss")
    return specs, [Fact(**f) for f in manifest["test"]], selection, misses, historical, states


def candidate_ids(tokenizer, fact, label, prompt_ids):
    full = tokenizer.encode(fact.prompt + " " + label, add_special_tokens=False)
    if full[:len(prompt_ids)] != prompt_ids or len(full) == len(prompt_ids):
        raise ValueError(f"Answer tokenization changes the prompt prefix for {fact.subject!r}: {label!r}")
    return full[len(prompt_ids):]


@torch.inference_mode()
def score_candidates(model, tokenizer, facts, labels, replacements=None):
    """Score prescribed answer tokens after each original prompt in one forward pass."""
    ids, attention, positions = encode_batch(tokenizer, facts, "cpu")
    sequences, targets, patch_positions, row_ids = [], [], [], []
    for row, groups in enumerate(labels):
        padding = int((attention[row] == 0).sum())
        prompt = ids[row, padding:].tolist()
        for group, aliases in groups.items():
            for label in aliases:
                continuation = candidate_ids(tokenizer, facts[row], label, prompt)
                sequences.append(prompt + continuation)
                targets.append((row, group, label, len(prompt), continuation))
                patch_positions.append(int(positions[row]) - padding)
                row_ids.append(row)

    device = model.device
    width = max(map(len, sequences))
    tokens = torch.full((len(sequences), width), tokenizer.eos_token_id, dtype=torch.long, device=device)
    mask = torch.zeros_like(tokens)
    for row, sequence in enumerate(sequences):
        tokens[row, :len(sequence)] = torch.tensor(sequence, device=device)
        mask[row, :len(sequence)] = 1
    positions = torch.tensor(patch_positions, device=device)
    rows = torch.arange(len(sequences), device=device)
    handles, expected, delivered = [], [], []

    def edit(_module, _args, output):
        replacement = replacements[row_ids].to(output)
        edited = output.clone()
        edited[rows, positions] = replacement
        expected.append(replacement)
        return edited

    def observe(_module, args):
        delivered.append(args[0][rows, positions])

    if replacements is not None:
        handles.append(model.model.layers[BLOCK - 1].register_forward_hook(edit))
        handles.append(model.model.layers[BLOCK].register_forward_pre_hook(observe))
    try:
        hidden = model.model(input_ids=tokens, attention_mask=mask, use_cache=False).last_hidden_state
        read_rows, read_positions, answer_tokens = [], [], []
        for row, (_, _, _, start, continuation) in enumerate(targets):
            read_rows.extend([row] * len(continuation))
            read_positions.extend(range(start - 1, start + len(continuation) - 1))
            answer_tokens.extend(continuation)
        scores = model.lm_head(hidden[read_rows, read_positions]).float().log_softmax(dim=-1)
        gold = scores.gather(1, torch.tensor(answer_tokens, device=device)[:, None]).flatten().tolist()
    finally:
        for handle in handles:
            handle.remove()
    if replacements is not None and (len(expected) != 1 or len(delivered) != 1 or not torch.equal(expected[0], delivered[0])):
        raise RuntimeError("The score pass did not deliver the replacement to the next block")

    output = [[] for _ in facts]
    offset = 0
    for row, group, label, _, continuation in targets:
        logp = gold[offset:offset + len(continuation)]
        offset += len(continuation)
        output[row].append(dict(group=group, label=label, token_ids=continuation, token_logp=logp,
                                sum_logp=sum(logp), mean_logp=sum(logp) / len(logp)))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspect", action="store_true", help="Check cached inputs and answer tokenization on CPU")
    parser.add_argument("--cache-dir", type=Path, default=DIRECTORY / "platos_key_capped_fit_captures")
    parser.add_argument("--output", type=Path, default=DIRECTORY / "platos_key_lre_native_gap.jsonl")
    args = parser.parse_args()
    specs, facts, selection, misses, historical, states = load_reference(args.cache_dir)
    cases, planned = selection["cases"], selection["planned"]
    focus = {(case, 0) for case in misses}
    recipients = [facts[cases[i][0]] for i in misses]
    labels = [dict(donor=facts[cases[i][1][0]].answers, recipient=facts[cases[i][0]].answers) for i in misses]
    print(f"Diagnostic cohort {len(misses)} native-only cases | original batch layout {len(planned)} slots", flush=True)
    if args.inspect:
        tokenizer = AutoTokenizer.from_pretrained(checkpoint_for(specs["small"]), local_files_only=True)
        for fact, groups in zip(recipients, labels, strict=True):
            prompt = tokenizer.encode(fact.prompt, add_special_tokens=False)
            for aliases in groups.values():
                for label in aliases:
                    candidate_ids(tokenizer, fact, label, prompt)
        return

    with args.output.open("x", encoding="utf-8", buffering=1) as log:
        def write(kind, **record):
            print(json.dumps(dict(kind=kind, **record), ensure_ascii=False, allow_nan=False), file=log)

        write("manifest", reference_sha256=REFERENCE_SHA256, block=BLOCK, cases=misses, models=specs,
              half_strength=HALF, torch_version=torch.__version__)
        model, tokenizer = load_model(specs["small"])
        donor_indices = [cases[i][1][slot] for i, slot in planned]
        fit, _ = fit_family(states["large"]["fit"], states["small"]["fit"], states["large"]["test"][donor_indices])
        mapped, _ = fit(False)
        native = states["small"]["test"][donor_indices]
        modes = {"clean": None, "original": mapped, "native": native}
        results, live = {}, []
        for arm, replacement in modes.items():
            results[arm] = {}
            for batch, original in run_arm(model, tokenizer, facts, cases, planned, replacement):
                if arm == "clean":
                    live.append(original.float())
                for row in batch:
                    key = row["case"], row["donor_slot"]
                    if key in focus:
                        results[arm][key] = row
                        write("greedy", arm=arm, **row)
            if set(results[arm]) != focus:
                raise RuntimeError(f"Missing diagnostic rows in {arm} replay")
        fields = ("matched_answer", "intended", "crossed", "subject_token_index", "subject_token_id")
        mismatches = [dict(arm=arm, case=case, slot=slot, field=field, previous=historical[arm][(case, slot)][field],
                           replay=now[field]) for arm, by_case in results.items() for (case, slot), now in by_case.items()
                      for field in fields if now[field] != historical[arm][(case, slot)][field]]
        write("replay", mismatches=mismatches)
        if mismatches:
            print(f"Replay differed in {len(mismatches)} fields. See the saved replay record.", flush=True)
            return

        clean = torch.cat(live)
        half = torch.lerp(clean, mapped, HALF)
        results["half"] = {}
        for batch, _ in run_arm(model, tokenizer, facts, cases, planned, half):
            for row in batch:
                key = row["case"], row["donor_slot"]
                if key in focus:
                    results["half"][key] = row
                    write("greedy", arm="half", **row)
        if set(results["half"]) != focus:
            raise RuntimeError("Missing diagnostic rows in the half-strength replay")

        selected = [planned.index([i, 0]) for i in misses]
        margins = {}
        for arm, vectors in (modes | {"half": half}).items():
            scores = score_candidates(model, tokenizer, recipients, labels, None if vectors is None else vectors[selected])
            margins[arm] = []
            for case, rows in zip(misses, scores, strict=True):
                margin = (max(r["mean_logp"] for r in rows if r["group"] == "donor")
                          - max(r["mean_logp"] for r in rows if r["group"] == "recipient"))
                margins[arm].append(margin)
                write("answer_scores", arm=arm, case=case, donor_minus_recipient=margin, results=rows)

        for i, (case, recipient) in enumerate(zip(misses, recipients, strict=True)):
            values = " | ".join(f"{arm} {scores[i]:+.2f}" for arm, scores in margins.items())
            print(f"{recipient.subject} | donor minus recipient log probability per token | {values} | "
                  f"half answer {results['half'][(case, 0)]['matched_answer']!r}", flush=True)
        rescues = sum(row["intended"] for row in results["half"].values())
        write("complete", cases=len(misses), half_greedy_flips=rescues)
        print(f"Half-strength greedy flips {rescues}/{len(misses)} diagnostic cases", flush=True)


if __name__ == "__main__":
    main()
