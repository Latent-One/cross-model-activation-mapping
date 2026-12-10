"""Evaluate a frozen 1.7B recall direction on new, paraphrase-recoverable facts."""

import hashlib
import json
from pathlib import Path
from random import Random

import torch
from safetensors import safe_open
from safetensors.torch import save
from transformers import AutoModelForCausalLM, AutoTokenizer

from compare_capital_residual import checkpoint_for
from test_capital_recall import FACTS, score_city
from test_shared_recall_direction import (
    DISCOVERY, EVALUATION, ORIGINAL, REWRITE, SEEDS, encode_cases, fit_direction, load_spec,
)


# 1. Freeze the candidate facts and guard selection order.
# U.S. Census Bureau, County Locations of State Capitals, Appendix C.
US_STATES = """
Alabama|Montgomery
Alaska|Juneau
Arizona|Phoenix
Arkansas|Little Rock
California|Sacramento
Colorado|Denver
Connecticut|Hartford
Delaware|Dover
Florida|Tallahassee
Georgia|Atlanta
Hawaii|Honolulu
Idaho|Boise
Illinois|Springfield
Indiana|Indianapolis
Iowa|Des Moines
Kansas|Topeka
Kentucky|Frankfort
Louisiana|Baton Rouge
Maine|Augusta
Maryland|Annapolis
Massachusetts|Boston
Michigan|Lansing
Mississippi|Jackson
Missouri|Jefferson City
Montana|Helena
Nebraska|Lincoln
Nevada|Carson City
New Hampshire|Concord
New Jersey|Trenton
New Mexico|Santa Fe
New York|Albany
North Carolina|Raleigh
North Dakota|Bismarck
Ohio|Columbus
Oklahoma|Oklahoma City
Oregon|Salem
Pennsylvania|Harrisburg
Rhode Island|Providence
South Carolina|Columbia
South Dakota|Pierre
Tennessee|Nashville
Texas|Austin
Utah|Salt Lake City
Vermont|Montpelier
Virginia|Richmond
Washington|Olympia
West Virginia|Charleston
Wisconsin|Madison
Wyoming|Cheyenne
""".strip()

# Government of Canada, Discover Canada, Canada's Regions.
CANADA = (
    ("the Canadian province of Alberta", "Edmonton"),
    ("the Canadian province of British Columbia", "Victoria"),
    ("the Canadian province of Manitoba", "Winnipeg"),
    ("the Canadian province of New Brunswick", "Fredericton"),
    ("the Canadian province of Nova Scotia", "Halifax"),
    ("the Canadian province of Ontario", "Toronto"),
    ("the Canadian province of Prince Edward Island", "Charlottetown"),
    ("the Canadian province of Saskatchewan", "Regina"),
    ("the Canadian territory of Nunavut", "Iqaluit"),
    ("the Canadian territory of Yukon", "Whitehorse"),
    ("Canada's Northwest Territories", "Yellowknife"),
)
# United Nations Group of Experts on Geographical Names and official country references.
COUNTRIES = (
    ("Barbados", "Bridgetown"), ("the Gambia", "Banjul"),
    ("the Central African Republic", "Bangui"),
    ("the Democratic Republic of the Congo", "Kinshasa"),
    ("the Republic of the Congo", "Brazzaville"), ("Liechtenstein", "Vaduz"),
    ("Palau", "Ngerulmud"), ("the Federated States of Micronesia", "Palikir"),
    ("Niue", "Alofi"), ("the Cook Islands", "Avarua"),
)
GUARD_COUNT = 12
REPORTED_NORM = 291.867


def frozen_candidates(directory):
    states = [line.split("|") for line in US_STATES.splitlines()]
    candidates = [
        ("us_state", f"the U.S. state of {state}", capital) for state, capital in states
    ]
    candidates.extend(("canadian_region", place, city) for place, city in CANADA)
    candidates.extend(("country", place, city) for place, city in COUNTRIES)

    with safe_open(directory / "capital_alignment.safetensors", framework="pt", device="cpu") as file:
        previous = {prompt.casefold() for prompt in json.loads(file.metadata()["prompts"])}
    with safe_open(directory / "capital_activations.safetensors", framework="pt", device="cpu") as file:
        previous.update(row["prompt"].casefold() for row in json.loads(file.metadata()["rows"]))
    previous.update(ORIGINAL.format(country=place).casefold() for place, _ in (*FACTS, *EVALUATION))
    prompts = {ORIGINAL.format(country=place).casefold() for _, place, _ in candidates}
    if prompts.intersection(previous) or len(prompts) != len(candidates):
        raise RuntimeError("The screened prompts must be distinct from prior runs and one another")
    Random(42).shuffle(candidates)
    return candidates


# 2. Reproduce the prior edit once, then store its tensor and fit provenance.
@torch.inference_mode()
def freeze_direction(path, spec, model, tokenizer, device):
    metadata = {
        "model": spec["name"], "revision": spec["revision"], "after_block": str(spec["after_block"]),
        "position": "last input token", "method": "mean of rewrite minus original, gain 1",
        "original": ORIGINAL, "rewrite": REWRITE, "discovery": json.dumps(DISCOVERY),
        "activation_dtype": "bfloat16", "attention": "eager", "direction_dtype": "float32",
    }
    exists = path.exists()
    if exists:
        with safe_open(path, framework="pt", device="cpu") as file:
            if file.metadata() != metadata:
                raise RuntimeError("The frozen direction metadata does not match this experiment")
            direction = file.get_tensor("direction").to(device)
    else:
        labels = dict(FACTS)
        discovery = encode_cases(tokenizer, [(place, labels[place]) for place in DISCOVERY], device)
        direction = fit_direction(model, spec["after_block"], tokenizer, discovery)

    if direction.shape != (spec["width"],) or direction.dtype != torch.float32 or not direction.isfinite().all().item():
        raise RuntimeError("The frozen edit must be one finite recipient-width float32 vector")
    norm = direction.norm().item()
    if abs(norm - REPORTED_NORM) > 0.01:
        raise RuntimeError(f"Unexpected reconstructed norm {norm:.6f}; previous run reported {REPORTED_NORM}")
    if not exists:
        payload = save({"direction": direction.contiguous().cpu()}, metadata=metadata)
        with path.open("xb") as file:
            file.write(payload)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    print(f"Frozen direction norm={norm:.6f} sha256={digest}", flush=True)
    return direction


# 3. Identify recoverable misses before applying the patch. Reserve twelve clean guards.
@torch.inference_mode()
def screen(model, after_block, tokenizer, cases):
    eligible, guards = [], []
    original_correct = 0
    for group, (place, city, original, rewrite) in cases:
        clean, text, reference = score_city(model, after_block, tokenizer, original, city)
        if clean:
            original_correct += 1
            if len(guards) < GUARD_COUNT:
                guards.append((group, place, city, original, reference))
            print(f"Screen {group} {place} clean={text!r} correct=True", flush=True)
        else:
            recalled, alternative, _ = score_city(model, after_block, tokenizer, rewrite, city)
            print(f"Screen {group} {place} clean={text!r} rewrite={alternative!r} eligible={recalled}", flush=True)
            if recalled:
                eligible.append((group, place, city, original, reference))

    print(f"Summary screening={len(cases)} clean_correct={original_correct} "
          f"baseline_misses={len(cases) - original_correct} recoverable_misses={len(eligible)} "
          f"guards={len(guards)}", flush=True)
    return eligible, guards


# 4. Use the same saved edit on each original prompt and compare with fixed random controls.
@torch.inference_mode()
def evaluate(model, after_block, tokenizer, cases, directions, cohort):
    hits = dict.fromkeys(directions, 0)
    controlled = 0
    for group, place, city, original_ids, reference in cases:
        original = reference[0, -1]
        scores, reports, norms = {}, [], []
        for label, direction in directions.items():
            replacement = (original.float() + direction).to(original)
            correct, text, incoming = score_city(
                model, after_block, tokenizer, original_ids, city, replacement, reference
            )
            scores[label] = correct
            hits[label] += correct
            reports.append(f"{label}={text!r}({correct})")
            norms.append((incoming[0, -1].float() - original.float()).norm().item())
        controlled += scores["shared"] and not any(scores[f"random_{seed}"] for seed in SEEDS)
        print(f"{cohort} {group} {place} expected={city!r} {' '.join(reports)} "
              f"delivered_norm_range={min(norms):.5g}..{max(norms):.5g}", flush=True)
    counts = " ".join(f"{name}={hits[name]}/{len(cases)}" for name in directions)
    print(f"Summary {cohort} {counts}", flush=True)
    if cohort == "recoverable":
        print(f"Summary controlled_shared_rescues={controlled}/{len(cases)}", flush=True)
    else:
        print(f"Summary shared_clean_correct_lost={len(cases) - hits['shared']}/{len(cases)}",
              flush=True)


@torch.inference_mode()
def main():
    directory = Path(__file__).parent
    spec = load_spec(directory)
    model_path = checkpoint_for(spec)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    device = torch.device("cuda:0")
    candidates = frozen_candidates(directory)
    facts = [(place, city) for _, place, city in candidates]
    cases = list(zip((group for group, _, _ in candidates), encode_cases(tokenizer, facts, device)))
    model = AutoModelForCausalLM.from_pretrained(
        model_path, dtype=torch.bfloat16, attn_implementation="eager", local_files_only=True,
    ).to(device).eval()

    direction = freeze_direction(directory / "shared_capital_recall_direction.safetensors",
                                 spec, model, tokenizer, device)
    norm = direction.norm()
    directions = {"shared": direction}
    for seed in SEEDS:
        generator = torch.Generator(device=device).manual_seed(seed)
        noise = torch.randn(direction.shape, device=device, generator=generator)
        directions[f"random_{seed}"] = noise * (norm / noise.norm())

    eligible, guards = screen(model, spec["after_block"], tokenizer, cases)
    if eligible:
        evaluate(model, spec["after_block"], tokenizer, eligible, directions, "recoverable")
    else:
        print("Summary recoverable test unevaluable: no eligible misses", flush=True)
    if guards:
        evaluate(model, spec["after_block"], tokenizer, guards, directions, "guard")
    else:
        print("Summary guard test unevaluable: no correctly answered originals", flush=True)


if __name__ == "__main__":
    main()
