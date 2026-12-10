"""Search for a fixed Qwen3-8B-derived edit that improves Qwen3-1.7B recall."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from random import Random

import torch
from safetensors.torch import save
from transformers import AutoModelForCausalLM, AutoTokenizer

from audit_platos_key_scoring import TOKEN_BUDGET, build_groups, match_answer
from compare_capital_residual import checkpoint_for
from diagnose_platos_key_rank import project
from test_platos_key_donor import fit_map, prompt_inputs, translate


DIRECTORY = Path(__file__).resolve().parent
AUDIT = DIRECTORY / "platos_key_scoring_audit.jsonl"
AUDIT_SHA = "5a840aad3955996c04e42fbe0af545b4dd107687ebcf73a5452c888d1c40cca6"
BLOCKS = {"large": (8, 13, 18, 23), "small": (6, 10, 14, 18)}
GAINS = (0.25, 0.5, 1.0)
BATCH_SIZE = 16
SEED = 47
# Secretaría de Gobernación, Calendario Cívico, table of federal entities.
TEST_SOURCE = "https://calendariocivico.segob.gob.mx/work/models/Calendario_Civico/PDF/Calendario2024.pdf#page=12"
MEXICO = """
Aguascalientes|Aguascalientes
Baja California|Mexicali
Baja California Sur|La Paz
Campeche|San Francisco de Campeche|Campeche
Chiapas|Tuxtla Gutiérrez|Tuxtla Gutierrez
Chihuahua|Chihuahua
Coahuila|Saltillo
Colima|Colima
Durango|Victoria de Durango|Durango
Estado de México|Toluca de Lerdo|Toluca
Guanajuato|Guanajuato
Guerrero|Chilpancingo de los Bravo|Chilpancingo
Hidalgo|Pachuca de Soto|Pachuca
Jalisco|Guadalajara
Michoacán|Morelia
Morelos|Cuernavaca
Nayarit|Tepic
Nuevo León|Monterrey
Oaxaca|Oaxaca de Juárez|Oaxaca de Juarez|Oaxaca
Puebla|Puebla de Zaragoza|Puebla
Querétaro|Santiago de Querétaro|Santiago de Queretaro|Querétaro|Queretaro
Quintana Roo|Chetumal
San Luis Potosí|San Luis Potosí|San Luis Potosi
Sinaloa|Culiacán Rosales|Culiacan Rosales|Culiacán|Culiacan
Sonora|Hermosillo
Tabasco|Villahermosa
Tamaulipas|Ciudad Victoria
Tlaxcala|Tlaxcala de Xicohténcatl|Tlaxcala de Xicohtencatl|Tlaxcala
Veracruz|Xalapa|Jalapa|Xalapa-Enríquez|Xalapa-Enriquez
Yucatán|Mérida|Merida
Zacatecas|Zacatecas
""".strip()


def make_splits():
    specs, groups = build_groups(DIRECTORY)
    transcript = AUDIT.read_bytes()
    if hashlib.sha256(transcript).hexdigest() != AUDIT_SHA:
        raise ValueError("The audited baseline transcript differs from the reviewed evidence")
    manifest, *audit_rows = [json.loads(line) for line in transcript.splitlines()]
    if manifest["models"] != specs:
        raise ValueError("The transcript used different checkpoint revisions")

    audited_correct = {(row["model"], row["subject_id"]) for row in audit_rows
                       if row["kind"] == "completion" and row["audited"]
                       and row["group"] in ("original_fit", "regional_fit")}
    fit = [case for case in groups["original_fit"] + groups["regional_fit"]
           if all((size, case[0]) in audited_correct for size in specs)]
    shuffled_benchmark = list(groups["benchmark"])
    Random(SEED).shuffle(shuffled_benchmark)
    discovery = shuffled_benchmark[:35]
    validation = groups["validation"] + shuffled_benchmark[35:]
    test = []
    for row in MEXICO.splitlines():
        state, *answers = row.split("|")
        subject = f"the Mexican state of {state}"
        test.append((subject.casefold(), subject, frozenset(a.casefold() for a in answers), "capital"))
    splits = dict(fit=fit, discovery=discovery, validation=validation, test=test)
    subjects = [case[0] for cases in splits.values() for case in cases]
    if len(set(subjects)) != len(subjects) or tuple(map(len, splits.values())) != (66, 35, 43, 31):
        raise ValueError("Expected 66, 35, 43, and 31 disjoint subjects respectively")
    return specs, splits


def load_model(spec):
    checkpoint = checkpoint_for(spec)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint, dtype=torch.bfloat16, attn_implementation="eager", local_files_only=True
    ).to("cuda").eval()
    return model, tokenizer


def encode_batch(tokenizer, cases, device):
    encoded = [prompt_inputs(tokenizer, case[1], "cpu", case[3]) for case in cases]
    width = max(ids.shape[1] for ids, _ in encoded)
    ids = torch.full((len(cases), width), tokenizer.eos_token_id, dtype=torch.long)
    attention = torch.zeros_like(ids)
    positions = []
    for row, (tokens, subject) in enumerate(encoded):
        start = width - tokens.shape[1]
        ids[row, start:] = tokens[0]
        attention[row, start:] = 1
        positions.append(start + subject)
    return ids.to(device), attention.to(device), torch.tensor(positions, device=device)


@torch.inference_mode()
def run_batch(model, tokenizer, ids, attention, positions, captures, patch, generate, *, replace=False):
    rows = torch.arange(ids.shape[0], device=ids.device)
    handles, captured, expected, delivered = [], {}, [], []

    def capture(block):
        def hook(_module, _args, output):
            if output.shape[1] == ids.shape[1]:
                if block in captured:
                    raise RuntimeError("Expected one prefill capture per block")
                captured[block] = output[rows, positions].cpu()
        return hook

    def edit(_module, _args, output):
        if output.shape[1] != ids.shape[1]:
            return output
        state = output[rows, positions]
        replacement = patch[1].to(state) if replace else (state.float() + patch[1]).to(state)
        edited = output.clone()
        edited[rows, positions] = replacement
        expected.append(replacement)
        return edited

    def observe(_module, args):
        if args[0].shape[1] == ids.shape[1]:
            delivered.append(args[0][rows, positions])

    for block in captures:
        handles.append(model.model.layers[block - 1].register_forward_hook(capture(block)))
    if patch is not None:
        handles.append(model.model.layers[patch[0] - 1].register_forward_hook(edit))
        handles.append(model.model.layers[patch[0]].register_forward_pre_hook(observe))
    try:
        if generate:
            output = model.generate(
                input_ids=ids, attention_mask=attention, do_sample=False, use_cache=True,
                max_new_tokens=TOKEN_BUDGET, eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.eos_token_id, return_dict_in_generate=False,
            )
        else:
            model(input_ids=ids, attention_mask=attention, use_cache=False, logits_to_keep=1)
            output = None
    finally:
        for handle in handles:
            handle.remove()
    if set(captured) != set(captures):
        raise RuntimeError("Missing a requested prefill capture")
    if patch is not None and (len(expected) != 1 or len(delivered) != 1
                              or not torch.equal(expected[0], delivered[0])):
        raise RuntimeError("The next block did not receive the intended subject-token edit")
    return captured, None if output is None else output[:, ids.shape[1]:].cpu().tolist()


def measure(model, tokenizer, cases, captures=(), patch=None, generate=True):
    vectors, results = {block: [] for block in captures}, []
    for start in range(0, len(cases), BATCH_SIZE):
        batch = cases[start:start + BATCH_SIZE]
        ids, attention, positions = encode_batch(tokenizer, batch, model.device)
        captured, completions = run_batch(model, tokenizer, ids, attention, positions,
                                          captures, patch, generate)
        for block, hidden in captured.items():
            vectors[block].append(hidden)
        if completions is not None:
            for case, tokens in zip(batch, completions, strict=True):
                stop = "token_limit"
                if tokenizer.eos_token_id in tokens:
                    tokens = tokens[:tokens.index(tokenizer.eos_token_id)]
                    stop = "eos"
                text = tokenizer.decode(tokens, skip_special_tokens=True)
                alias = match_answer(text, stop, case[2])
                results.append(dict(subject=case[1], text=text, correct=alias is not None))
    return {block: torch.cat(parts) for block, parts in vectors.items()}, results


def matched_norm(vector, reference):
    norm = vector.norm().item()
    if norm == 0:
        raise ValueError("Cannot norm-match an all-zero control")
    return vector * (reference.norm() / norm)


def donor_directions(training_donor, training_recipient, discovery_donor, discovery_recipient):
    paired = fit_map(training_donor, training_recipient)
    shuffled = fit_map(training_donor, training_recipient, shuffle=True)
    donor = discovery_donor.float().mean(0)
    recipient = discovery_recipient.float().mean(0)
    target_axes = paired[3]
    candidate = project(translate(donor, paired) - recipient, target_axes)
    if not candidate.isfinite().all() or candidate.norm().item() == 0:
        raise ValueError("The donor edit must be finite and nonzero")
    mean_only = project(paired[1] - recipient, target_axes)
    wrong_pairs = project(translate(donor, shuffled) - recipient, target_axes)
    random = torch.randn(target_axes.shape[1], generator=torch.Generator().manual_seed(SEED)) @ target_axes.T
    return dict(paired=candidate, shuffled=matched_norm(wrong_pairs, candidate),
                recipient_mean=matched_norm(mean_only, candidate), random=matched_norm(random, candidate))


def outcome(baseline, edited):
    counts = Counter(correct=0, rescued=0, lost=0)
    for old, new in zip(baseline, edited, strict=True):
        if old["subject"] != new["subject"]:
            raise ValueError("Evaluation rows do not match")
        counts["correct"] += new["correct"]
        counts["rescued"] += new["correct"] and not old["correct"]
        counts["lost"] += old["correct"] and not new["correct"]
    return dict(counts)


def donor_wins(arms):
    if set(arms) != {"paired", "shuffled", "recipient_mean", "random"}:
        raise ValueError("A donor result needs all three controls")
    paired = arms["paired"]
    return (paired["rescued"] > 0 and paired["lost"] == 0
            and all(paired["correct"] > scores["correct"] for name, scores in arms.items() if name != "paired"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inspect", action="store_true", help="Verify and print the frozen split counts on CPU")
    parser.add_argument("--output", type=Path, default=DIRECTORY / "donor_patch_search.jsonl")
    args = parser.parse_args()
    specs, splits = make_splits()
    counts = {split: len(cases) for split, cases in splits.items()}
    print(f"Subjects {counts}", flush=True)
    if args.inspect:
        return
    artifact = args.output.with_suffix(".safetensors")
    if artifact.exists():
        raise FileExistsError(artifact)
    with args.output.open("x", encoding="utf-8", buffering=1) as log:
        def write(**record):
            print(json.dumps(record, ensure_ascii=False), file=log)

        write(kind="manifest", models=specs, blocks=BLOCKS, gains=GAINS, seed=SEED, audit_sha256=AUDIT_SHA,
              script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), test_source=TEST_SOURCE,
              cohort={name: [dict(subject=case[1], answers=sorted(case[2])) for case in cases]
                      for name, cases in splits.items()})
        fit, discovery, validation, test = (splits[name] for name in ("fit", "discovery", "validation", "test"))
        model, tokenizer = load_model(specs["large"])
        fit_large, _ = measure(model, tokenizer, fit, BLOCKS["large"], generate=False)
        discovery_large, clean_large = measure(model, tokenizer, discovery, BLOCKS["large"])
        del model
        torch.cuda.empty_cache()

        model, tokenizer = load_model(specs["small"])
        fit_small, _ = measure(model, tokenizer, fit, BLOCKS["small"], generate=False)
        discovery_small, clean_small = measure(model, tokenizer, discovery, BLOCKS["small"])
        selected = [i for i, (large, small) in enumerate(zip(clean_large, clean_small, strict=True))
                    if large["correct"] and not small["correct"]]
        write(kind="discovery", donor=clean_large, recipient=clean_small, selected=selected)
        print(f"Discovery {len(selected)}/{len(discovery)} donor-correct recipient misses", flush=True)
        if not selected:
            print("No usable discovery prompts", flush=True)
            return

        _, clean_validation = measure(model, tokenizer, validation)
        write(kind="validation_baseline", results=clean_validation)

        def compare(cases, clean, source, block, gain, directions, stage):
            results = {}
            for name, vector in directions.items():
                _, edited = measure(model, tokenizer, cases, patch=(block, (gain * vector).to(model.device)))
                results[name] = outcome(clean, edited)
                write(kind=stage, source_block=source, target_block=block, gain=gain,
                      arm=name, scores=results[name], results=edited)
            return results

        best = None
        for source in BLOCKS["large"]:
            for target in BLOCKS["small"]:
                directions = donor_directions(fit_large[source], fit_small[target],
                                              discovery_large[source][selected], discovery_small[target][selected])
                for gain in GAINS:
                    paired = compare(validation, clean_validation, source, target, gain,
                                     {"paired": directions["paired"]}, "validation_trial")
                    print(f"Validation {source}->{target} gain={gain} {paired['paired']}", flush=True)
                    if paired["paired"]["rescued"] == 0 or paired["paired"]["lost"]:
                        continue
                    paired.update(compare(validation, clean_validation, source, target, gain,
                                          {name: vec for name, vec in directions.items() if name != "paired"},
                                          "validation_trial"))
                    if donor_wins(paired):
                        margin = paired["paired"]["correct"] - max(
                            scores["correct"] for name, scores in paired.items() if name != "paired"
                        )
                        rank = paired["paired"]["rescued"], margin, -gain
                        if best is None or rank > best[0]:
                            best = rank, source, target, gain, directions, paired

        if best is None:
            write(kind="decision", result="no_validation_winner")
            print("No donor edit improved validation while retaining clean answers and beating controls", flush=True)
            return

        _, source, target, gain, directions, validation_scores = best
        write(kind="selection", source_block=source, target_block=target, gain=gain, scores=validation_scores)
        print(f"Selected {source}->{target} gain={gain} {validation_scores}", flush=True)
        _, clean_test = measure(model, tokenizer, test)
        write(kind="test_baseline", results=clean_test)
        test_scores = compare(test, clean_test, source, target, gain, directions, "test")
        passed = donor_wins(test_scores)
        write(kind="decision", result="held_out_pass" if passed else "held_out_fail", scores=test_scores)
        print(f"Test {test_scores} passed={passed}", flush=True)
        if passed:
            metadata = dict(model=specs["small"]["name"], revision=specs["small"]["revision"],
                            donor=specs["large"]["name"], donor_revision=specs["large"]["revision"],
                            donor_block=str(source), after_block=str(target), position="last subject token",
                            method="mean projected mapped donor minus recipient", scale=str(gain),
                            evaluation=args.output.name)
            with artifact.open("xb") as file:
                file.write(save({"direction": directions["paired"].contiguous()}, metadata=metadata))
            print(f"Saved fixed donor-derived patch {artifact}", flush=True)


if __name__ == "__main__":
    main()
