"""Test individual LRE fact swaps between frozen Qwen3 checkpoints."""

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
from unicodedata import normalize

import torch
from safetensors import safe_open
from transformers import AutoTokenizer

from audit_platos_key_scoring import TOKEN_BUDGET, match_answer
from compare_capital_residual import checkpoint_for
from find_donor_patch import BATCH_SIZE, load_model, run_batch


DIRECTORY = Path(__file__).resolve().parent
DATA_REVISION = "1b9ec3cf2b8368e42bde7e80fcef384312a6ec07"
DATA = DIRECTORY / f"lre-factual-{DATA_REVISION}"
LIST_MAX = {"fit": 48, "validation": 12, "test": 12}
BLOCKS = {"large": (8, 11, 13), "small": (6, 9, 11)}
SEED = 47


@dataclass(frozen=True)
class Fact:
    relation: str
    subject: str
    prompt: str
    subject_start: int
    answers: tuple[str, ...]


def subject_key(value):
    return "".join(char for char in normalize("NFKC", value).casefold() if char.isalnum())


def stable_key(value):
    return hashlib.sha256(f"{SEED}:{value}".encode()).digest()


def cohort(subject):
    roll = int.from_bytes(stable_key(subject_key(subject))[:4], "big") % 10
    return "fit" if roll < 6 else "validation" if roll < 8 else "test"


def load_facts(directory):
    paths = sorted(directory.glob("*.json"))
    if len(paths) != 26:
        raise ValueError(f"Expected 26 factual relation files at {directory}")
    splits = {name: [] for name in LIST_MAX}
    file_hashes = {}
    for path in paths:
        raw = path.read_bytes()
        file_hashes[path.name] = hashlib.sha256(raw).hexdigest()
        relation = json.loads(raw)
        template = relation["prompt_templates_zs"][0]
        before, after = template.split("{}")
        subjects = defaultdict(set)
        for row in relation["samples"]:
            subjects[row["subject"].strip()].add(row["object"].strip())
        rows = defaultdict(list)
        for subject in sorted(subjects, key=lambda value: stable_key(f"{path.stem}:{value}")):
            rows[cohort(subject)].append(Fact(path.stem, subject, before + subject + after,
                                              len(before), tuple(sorted(subjects[subject]))))
        for name, cases in rows.items():
            splits[name].extend(cases[:LIST_MAX[name]])
    ids_by_split = [{subject_key(case.subject) for case in cases} for cases in splits.values()]
    if sum(map(len, ids_by_split)) != len(set.union(*ids_by_split)):
        raise RuntimeError("A subject crosses benchmark splits")
    return splits, file_hashes


def encode_batch(tokenizer, facts, device):
    encoded = tokenizer([f.prompt for f in facts], add_special_tokens=False, padding=True,
                        padding_side="left", return_tensors="pt", return_offsets_mapping=True)
    positions = []
    for fact, offsets in zip(facts, encoded.offset_mapping.tolist(), strict=True):
        end = fact.subject_start + len(fact.subject)
        matches = [i for i, (lo, hi) in enumerate(offsets)
                   if hi > lo and lo < end and hi > fact.subject_start]
        if not matches or offsets[matches[-1]][1] < end:
            raise RuntimeError(f"Could not locate the final token of {fact.subject!r}")
        positions.append(matches[-1])
    return encoded.input_ids.to(device), encoded.attention_mask.to(device), torch.tensor(positions, device=device)


def generate(model, tokenizer, facts, blocks=(), patch=None):
    vectors = {block: [] for block in blocks}
    responses = []
    for start in range(0, len(facts), BATCH_SIZE):
        batch = facts[start:start + BATCH_SIZE]
        ids, attention, positions = encode_batch(tokenizer, batch, model.device)
        edits = None if patch is None else (patch[0], patch[1][start:start + len(batch)].to(model.device))
        captured, completions = run_batch(model, tokenizer, ids, attention, positions, blocks, edits, True,
                                          replace=edits is not None)
        for block, hidden in captured.items():
            vectors[block].append(hidden)
        for fact, tokens in zip(batch, completions, strict=True):
            eos = tokenizer.eos_token_id in tokens
            if eos:
                tokens = tokens[:tokens.index(tokenizer.eos_token_id)]
            answer = tokenizer.decode(tokens, skip_special_tokens=True)
            stop = "eos" if eos else "token_limit"
            responses.append(dict(text=answer, stop=stop, correct=match_answer(answer, stop, fact.answers) is not None))
    return {block: torch.cat(parts) for block, parts in vectors.items()}, responses


def jointly_recalled(responses, indices):
    return [i for i in indices if all(rows[i]["correct"] for rows in responses.values())]


def swap_pairs(facts, eligible, clean_recipient):
    relations = defaultdict(list)
    for index in eligible:
        relations[facts[index].relation].append(index)
    pairs = []
    for indices in relations.values():
        for recipient in indices:
            target = facts[recipient]
            target_answers = {subject_key(answer) for answer in target.answers}
            for donor in sorted(indices, key=lambda x: stable_key(f"swap:{recipient}:{x}")):
                source = facts[donor]
                baseline = clean_recipient[recipient]
                if (subject_key(source.subject) != subject_key(target.subject)
                        and target_answers.isdisjoint(subject_key(answer) for answer in source.answers)
                        and match_answer(baseline["text"], baseline["stop"], source.answers) is None):
                    pairs.append((donor, recipient))
                    break
    return pairs


def fit_rotation(source, target, shuffled=False):
    source, target = source.float(), target.float()
    source_mean, target_mean = source.mean(0), target.mean(0)
    x, y = source - source_mean, target - target_mean
    if x.norm().item() == 0 or y.norm().item() == 0:
        raise ValueError("Alignment needs variation in both models")
    u, singular, vh = torch.linalg.svd(x.T @ (y.roll(1, dims=0) if shuffled else y), full_matrices=False)
    rank = int((singular > singular[0] * max(x.shape[1], y.shape[1]) * torch.finfo(singular.dtype).eps).sum())
    return source_mean, target_mean, u @ vh, y.norm() / x.norm(), vh[:rank].T.contiguous()


def score_arm(model, tokenizer, facts, pairs, block, replacements):
    _, completions = generate(model, tokenizer, [facts[r] for _, r in pairs], patch=(block, replacements))
    for (donor, recipient), result in zip(pairs, completions, strict=True):
        source, target = facts[donor], facts[recipient]
        answer = match_answer(result["text"], result["stop"], source.answers + target.answers)
        result.update(donor=source.subject, recipient=target.subject, relation=target.relation,
                      donor_answers=source.answers, recipient_answers=target.answers,
                      matched_answer=answer, flipped=answer in source.answers)
    return sum(result["flipped"] for result in completions), completions


def mapped_values(donor, fitted):
    source_mean, target_mean, rotation, scale, _ = fitted
    return target_mean + ((donor.float() - source_mean) @ rotation) * scale


def random_rotation(widths):
    samples = torch.randn(widths, generator=torch.Generator().manual_seed(SEED))
    axes, triangular = torch.linalg.qr(samples, mode="reduced")
    return axes * triangular.diag().sign()


def compare(model, tokenizer, facts, pairs, states, blocks, fitted, native, random_map):
    source, target = blocks
    paired, shuffled = fitted
    donors = [donor for donor, _ in pairs]
    donor_state = states["large"][source][donors]
    native_donor = states["small"][target][donors].float()
    mapped = mapped_values(donor_state, paired)
    target_mean, basis = paired[1], paired[4]
    native_projected = target_mean + ((native_donor - target_mean) @ basis) @ basis.T
    random_fitted = paired[:2] + (random_map,) + paired[3:]
    alternatives = dict(mapped=mapped, shuffled=mapped_values(donor_state, shuffled),
                        random_rotation=mapped_values(donor_state, random_fitted), native_projected=native_projected)
    scores, outputs = {"native": native[0]}, {"native": native[1]}
    for name, replacement in alternatives.items():
        scores[name], outputs[name] = score_arm(model, tokenizer, facts, pairs, target, replacement)
    return scores, outputs


def qualifying(scores):
    return scores["native"] > 0 and scores["mapped"] > max(scores["shuffled"], scores["random_rotation"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspect", action="store_true", help="Verify the corpus and subject tokens on CPU")
    parser.add_argument("--output", type=Path, default=DIRECTORY / "platos_key_lre_swaps.jsonl")
    args = parser.parse_args()
    splits, file_hashes = load_facts(DATA)
    facts = sum(splits.values(), [])
    indices = defaultdict(list)
    for i, fact in enumerate(facts):
        indices[cohort(fact.subject)].append(i)
    with safe_open(DIRECTORY / "capital_activations.safetensors", framework="pt", device="cpu") as file:
        specs = json.loads(file.metadata()["models"])
    print(f"LRE candidate facts: {dict((name, len(rows)) for name, rows in splits.items())}", flush=True)
    if args.inspect:
        for spec in specs.values():
            tokenizer = AutoTokenizer.from_pretrained(checkpoint_for(spec), local_files_only=True)
            for i in range(0, len(facts), BATCH_SIZE):
                encode_batch(tokenizer, facts[i:i + BATCH_SIZE], "cpu")
        print("Verified last-subject-token positions in both cached tokenizers", flush=True)
        return

    with args.output.open("x", encoding="utf-8", buffering=1) as log:
        def write(**record):
            print(json.dumps(record, ensure_ascii=False), file=log)

        write(kind="manifest", data_revision=DATA_REVISION, file_hashes=file_hashes, models=specs,
              seed=SEED, blocks=BLOCKS, token_budget=TOKEN_BUDGET, script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              hook_sha256=hashlib.sha256((DIRECTORY / "find_donor_patch.py").read_bytes()).hexdigest(),
              splits={name: [asdict(f) for f in rows] for name, rows in splits.items()})
        states, responses = {}, {}
        for role in ("large", "small"):
            model, tokenizer = load_model(specs[role])
            states[role], responses[role] = generate(model, tokenizer, facts, BLOCKS[role])
            for split in ("fit", "validation"):
                rows = [{"fact_index": i, **responses[role][i]} for i in indices[split]]
                write(kind="clean", model=role, split=split, results=rows)
                print(f"Clean {role} {split}: {sum(row['correct'] for row in rows)}/{len(rows)}", flush=True)
            if role == "large":
                del model
                torch.cuda.empty_cache()

        fit = jointly_recalled(responses, indices["fit"])
        validation = jointly_recalled(responses, indices["validation"])
        pairs = swap_pairs(facts, validation, responses["small"])
        print(f"Joint fit {len(fit)}/{len(indices['fit'])}, validation {len(validation)}/{len(indices['validation'])}, swaps {len(pairs)}", flush=True)
        write(kind="coverage", fit=fit, validation=validation, pairs=pairs,
              fit_relations=Counter(facts[i].relation for i in fit))
        if len(fit) < 2 or not pairs:
            write(kind="decision", result="insufficient_joint_recall")
            return

        best = None
        native = {}
        for target in BLOCKS["small"]:
            native[target] = score_arm(model, tokenizer, facts, pairs, target,
                                       states["small"][target][[donor for donor, _ in pairs]])

        random_map = random_rotation(tuple(states[role][BLOCKS[role][0]].shape[1] for role in ("large", "small")))
        for source in BLOCKS["large"]:
            for target in BLOCKS["small"]:
                blocks = source, target
                x, y = states["large"][source][fit], states["small"][target][fit]
                fitted = fit_rotation(x, y), fit_rotation(x, y, shuffled=True)
                rank = fitted[0][4].shape[1]
                scores, outputs = compare(model, tokenizer, facts, pairs, states, blocks, fitted, native[target], random_map)
                write(kind="validation", blocks=blocks, rank=rank, pair_count=len(pairs), scores=scores, results=outputs)
                print(f"Validation {source}->{target}: {scores} / {len(pairs)}, rank {rank}", flush=True)
                if qualifying(scores) and (best is None or scores["mapped"] > best[0]):
                    best = scores["mapped"], blocks, fitted

        if best is None:
            write(kind="decision", result="no_validation_winner")
            print("No paired map beat both controls with a working native swap. Test kept closed.", flush=True)
            return
        _, blocks, fitted = best
        test = jointly_recalled(responses, indices["test"])
        pairs = swap_pairs(facts, test, responses["small"])
        write(kind="selection", blocks=blocks, test_joint=test, pairs=pairs)
        for role in ("large", "small"):
            rows = [{"fact_index": i, **responses[role][i]} for i in indices["test"]]
            write(kind="clean", model=role, split="test", results=rows)
        if not pairs:
            write(kind="decision", result="no_eligible_test_swaps")
            return
        target = blocks[1]
        native_test = score_arm(model, tokenizer, facts, pairs, target,
                                states["small"][target][[donor for donor, _ in pairs]])
        scores, outputs = compare(model, tokenizer, facts, pairs, states, blocks, fitted, native_test, random_map)
        write(kind="test", blocks=blocks, pair_count=len(pairs), scores=scores, results=outputs,
              control_excess=qualifying(scores))
        print(f"Held-out {blocks}: {scores} / {len(pairs)}", flush=True)


if __name__ == "__main__":
    main()
