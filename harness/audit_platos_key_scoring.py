"""Rescore the existing capital prompts from saved greedy completions."""

import argparse
import hashlib
import json
import re
import sys
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from unicodedata import normalize

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from compare_capital_residual import checkpoint_for
from diagnose_platos_key_rank import FIT_TEMPLATES
from test_capital_recall import city_status
from test_platos_key_donor import PROMPTS, load_cases, transfer_pairs
from test_platos_key_full_map import regional_cases


TOKEN_BUDGET = 24
LEGACY_BUDGET = 10
OLD_JOINT_COUNTS = {"original_fit": 34, "fit_contexts": 73, "regional_fit": 19,
                    "validation": 8, "benchmark": 28}
ANSWER_WRAPPER = re.compile(r"^the (?:city|town|municipality) of ")
QUOTES = "\"'“”‘’"
ANSWER_BOUNDARY = re.compile(rf"(?:[.,;:!?](?:\s|$)|[{QUOTES}](?:[.,;:!?\s]|$)|[ \t]+\(|[ \t]*\n)")


# 1. Decode once without looking at the expected answer.
@torch.inference_mode()
def complete(model, tokenizer, prompt, device):
    ids = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
    output = model(input_ids=ids, use_cache=True, logits_to_keep=1)
    tokens = []
    for step in range(TOKEN_BUDGET):
        prediction = output.logits[0, -1].argmax()
        token = prediction.item()
        if token == tokenizer.eos_token_id:
            return tokens, "eos"
        tokens.append(token)
        if step + 1 < TOKEN_BUDGET:
            output = model(input_ids=prediction.reshape(1, 1), past_key_values=output.past_key_values,
                           use_cache=True, logits_to_keep=1)
    return tokens, "token_limit"


# 2. Score both ways from the same generated tokens.
def legacy_score(tokenizer, tokens, stop, answers):
    ended_at = len(tokens) if stop == "eos" else None
    for count in range(1, LEGACY_BUDGET + 1):
        ended = ended_at is not None and count > ended_at
        text = tokenizer.decode(tokens[:count], skip_special_tokens=True)
        states = [city_status(text, answer, ended) for answer in answers]
        if True in states or None not in states or count == LEGACY_BUDGET:
            return True in states, text


def match_answer(text, stop, aliases):
    answer = normalize("NFKC", text).casefold().lstrip().lstrip(QUOTES)
    answer = ANSWER_WRAPPER.sub("", answer).lstrip(QUOTES)
    for alias in sorted(aliases, key=lambda value: (-len(value), value)):
        label = normalize("NFKC", alias).casefold()
        label_pattern = r"[^\S\n]+".join(re.escape(word) for word in label.split())
        match = re.match(label_pattern, answer)
        if match is None:
            continue
        tail = answer[match.end():]
        if ANSWER_BOUNDARY.match(tail) or (stop == "eos" and not tail.strip()):
            return alias
    return None


# 3. Use the exact pool and prompts from the mapped run and recount eligibility.
def build_groups(directory):
    specs, (initial, validation, benchmark) = load_cases(directory)
    groups = {"original_fit": initial, "fit_contexts": initial, "regional_fit": regional_cases(),
              "validation": validation, "benchmark": benchmark}
    unique = initial + groups["regional_fit"] + validation + benchmark
    if len({case[0] for case in unique}) != len(unique):
        raise RuntimeError("Expected distinct subjects across the original splits")
    return specs, groups


def rows_for(group, cases):
    for case in cases:
        _, subject, _, relation = case
        templates = FIT_TEMPLATES if group == "fit_contexts" else PROMPTS[relation][:1]
        for index, (prefix, suffix) in enumerate(templates):
            yield case, index, prefix + subject + suffix


def recount(rows, records):
    counts = Counter(legacy_donor=0, legacy_recipient=0, legacy_joint=0,
                     audited_donor=0, audited_recipient=0, audited_joint=0, added=0, removed=0)
    joint_cases = {"legacy": [], "audited": []}
    for case, index, _ in rows:
        key = case[0], index
        donor, recipient = records["large"][key], records["small"][key]
        for policy in joint_cases:
            counts[f"{policy}_donor"] += donor[policy]
            counts[f"{policy}_recipient"] += recipient[policy]
            if donor[policy] and recipient[policy]:
                counts[f"{policy}_joint"] += 1
                joint_cases[policy].append(case)
        legacy_joint = donor["legacy"] and recipient["legacy"]
        audited_joint = donor["audited"] and recipient["audited"]
        counts["added"] += audited_joint and not legacy_joint
        counts["removed"] += legacy_joint and not audited_joint
    return counts, joint_cases


def main():
    directory = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=directory / "platos_key_scoring_audit.jsonl",
                        help="Write a new transcript file at this path")
    args = parser.parse_args()
    specs, groups = build_groups(directory)
    inputs = {name: list(rows_for(name, cases)) for name, cases in groups.items()}
    device = torch.device("cuda:0")
    records = {size: {} for size in specs}
    with args.output.open("x", encoding="utf-8", buffering=1) as log:
        def write(record):
            print(json.dumps(record, ensure_ascii=False), file=log)

        sources = ("audit_platos_key_scoring.py", "test_platos_key_donor.py", "test_capital_recall.py",
                   "test_platos_key_full_map.py", "diagnose_platos_key_rank.py")
        write({"kind": "manifest", "models": specs, "python": sys.version,
               "versions": {name: version(name) for name in ("torch", "transformers", "safetensors")},
               "token_budget": TOKEN_BUDGET, "legacy_budget": LEGACY_BUDGET,
               "attention": "eager", "dtype": "bfloat16", "device": str(device),
               "source_sha256": {name: hashlib.sha256((directory / name).read_bytes()).hexdigest()
                                 for name in sources}})
        print(f"Transcript file {args.output}", flush=True)
        for size in ("large", "small"):
            checkpoint = checkpoint_for(specs[size])
            tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
            model = AutoModelForCausalLM.from_pretrained(
                checkpoint, dtype=torch.bfloat16, attn_implementation="eager", local_files_only=True
            ).to(device).eval()
            for group, rows in inputs.items():
                records[size][group] = scores = {}
                for completed, (case, index, prompt) in enumerate(rows, start=1):
                    key, subject, answers, relation = case
                    tokens, stop = complete(model, tokenizer, prompt, device)
                    text = tokenizer.decode(tokens, skip_special_tokens=True)
                    legacy, prefix = legacy_score(tokenizer, tokens, stop, answers)
                    alias = match_answer(text, stop, answers)
                    scores[key, index] = {"legacy": legacy, "audited": alias is not None}
                    write({"kind": "completion", "model": size, "group": group, "row": index,
                           "subject_id": key, "subject": subject, "relation": relation, "prompt": prompt,
                           "aliases": sorted(answers), "completion": text, "token_ids": tokens,
                           "stop": stop, "legacy_prefix": prefix, "matched_alias": alias,
                           **scores[key, index]})
                    if completed % 32 == 0 or completed == len(rows):
                        print(f"Scanned {size} {group} {completed}/{len(rows)}", flush=True)
            del model
            torch.cuda.empty_cache()

        for group, rows in inputs.items():
            counts, joint_cases = recount(rows, {size: scores[group] for size, scores in records.items()})
            summary = {"kind": "coverage", "group": group, "rows": len(rows),
                       "historical_joint": OLD_JOINT_COUNTS[group], **counts}
            if group in ("validation", "benchmark"):
                for policy, cases in joint_cases.items():
                    summary[f"{policy}_swaps"] = len(transfer_pairs(cases))
            write(summary)
            print(f"Coverage {group} rows={len(rows)} historical_joint={OLD_JOINT_COUNTS[group]} "
                  + " ".join(f"{name}={value}" for name, value in summary.items()
                             if name.endswith("_swaps") or name in counts), flush=True)


if __name__ == "__main__":
    main()
