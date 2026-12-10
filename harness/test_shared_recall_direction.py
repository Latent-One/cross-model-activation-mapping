"""Learn one 1.7B recall edit on five countries and test it on different countries."""

import json
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

from compare_capital_residual import checkpoint_for
from test_capital_recall import FACTS, MAX_NEW_TOKENS, score_city
from test_native_capital_recall import ORIGINAL, PARAPHRASES


# 1. Freeze discovery and evaluation separately before scoring the evaluation prompts.
DISCOVERY = ("Botswana", "Burkina Faso", "Cabo Verde", "Comoros", "Uzbekistan")
REWRITE = PARAPHRASES[1]  # In {country}, the capital is
# United Nations Demographic Yearbook 2025, table 8, and official government references.
EVALUATION = (
    ("Andorra", "Andorra la Vella"), ("the Bahamas", "Nassau"),
    ("Brunei", "Bandar Seri Begawan"), ("Dominica", "Roseau"),
    ("Dominican Republic", "Santo Domingo"), ("El Salvador", "San Salvador"),
    ("Timor-Leste", "Dili"), ("Guyana", "Georgetown"), ("Marshall Islands", "Majuro"),
    ("North Korea", "Pyongyang"), ("South Korea", "Seoul"), ("Saint Lucia", "Castries"),
    ("Suriname", "Paramaribo"), ("Trinidad and Tobago", "Port of Spain"), ("Tuvalu", "Funafuti"),
    ("the United Kingdom", "London"), ("Russia", "Moscow"), ("Saudi Arabia", "Riyadh"),
)
SEEDS = (0, 1, 2)


def load_spec(directory):
    with safe_open(directory / "capital_alignment.safetensors", framework="pt", device="cpu") as artifact:
        metadata = artifact.metadata()
    with safe_open(directory / "capital_activations.safetensors", framework="pt", device="cpu") as probes:
        prior_probes = json.loads(probes.metadata()["rows"])
    seen = {prompt.casefold() for prompt in json.loads(metadata["prompts"])}
    seen.update(row["prompt"].casefold() for row in prior_probes)
    seen.update(ORIGINAL.format(country=country).casefold() for country, _ in FACTS)
    tests = {ORIGINAL.format(country=country).casefold() for country, _ in EVALUATION}
    if seen.intersection(tests) or len(tests) != len(EVALUATION):
        raise RuntimeError("The evaluation must use new, distinct capital prompts")
    return json.loads(metadata["models"])["small"]


def encode_cases(tokenizer, facts, device):
    final_id, = tokenizer.encode(" is", add_special_tokens=False)
    cases = []
    for country, city in facts:
        if not 0 < len(tokenizer.encode(" " + city, add_special_tokens=False)) < MAX_NEW_TOKENS:
            raise RuntimeError(f"The generation budget is too small for {city!r}")
        prompts = (ORIGINAL.format(country=country), REWRITE.format(country=country))
        ids = []
        for prompt in prompts:
            tokens = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").input_ids
            if tokens[0, -1].item() != final_id or city.casefold() in prompt.casefold():
                raise RuntimeError(f"Unexpected final token or answer in prompt {prompt!r}")
            ids.append(tokens.to(device))
        cases.append((country, city, ids[0], ids[1]))
    return cases


# 2. Average (correct wording activation minus missed wording activation).
@torch.inference_mode()
def fit_direction(model, after_block, tokenizer, cases):
    differences = []
    for country, city, original, rewrite in cases:
        original_correct, original_text, original_input = score_city(
            model, after_block, tokenizer, original, city
        )
        recalled, recalled_text, recalled_input = score_city(model, after_block, tokenizer, rewrite, city)
        print(f"Fit {country} original={original_text!r} rewrite={recalled_text!r}", flush=True)
        if original_correct or not recalled:
            raise RuntimeError(f"The discovery contrast failed to reproduce for {country}")
        differences.append(recalled_input[0, -1].float() - original_input[0, -1].float())
    direction = torch.stack(differences).mean(dim=0)
    if not direction.isfinite().all().item() or not direction.norm().item():
        raise RuntimeError("Expected a finite, nonzero mean difference")
    return direction


# 3. Compare a single fixed edit with the prompt rewrite and three fixed random edits.
@torch.inference_mode()
def score_case(model, after_block, tokenizer, case, directions):
    country, city, original, rewrite = case
    clean, clean_text, reference = score_city(model, after_block, tokenizer, original, city)
    reworded, reworded_text, _ = score_city(model, after_block, tokenizer, rewrite, city)
    results = {"clean": clean, "rewrite": reworded}
    outputs = {"clean": clean_text, "rewrite": reworded_text}
    native = reference[0, -1]
    native_float = native.float()
    delivered = []
    for label, direction in directions.items():
        replacement = (native_float + direction).to(native)
        correct, text, incoming = score_city(model, after_block, tokenizer, original, city, replacement, reference)
        results[label] = correct
        outputs[label] = text
        delivered.append((incoming[0, -1].float() - native_float).norm().item())

    detail = " ".join(f"{label}={text!r}({results[label]})" for label, text in outputs.items())
    print(f"Eval {country} expected={city!r} {detail} "
          f"delivered_norm_range={min(delivered):.5g}..{max(delivered):.5g}", flush=True)
    return results


@torch.inference_mode()
def main():
    spec = load_spec(Path(__file__).parent)
    checkpoint = checkpoint_for(spec)
    after_block = spec["after_block"]
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    device = torch.device("cuda:0")
    facts = dict(FACTS)
    discovery = encode_cases(tokenizer, [(country, facts[country]) for country in DISCOVERY], device)
    evaluation = encode_cases(tokenizer, EVALUATION, device)
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint, dtype=torch.bfloat16, attn_implementation="eager", local_files_only=True,
    ).to(device).eval()
    print(f"1.7B only, after block {after_block} at the final input token, "
          f"{len(discovery)} fit countries and {len(evaluation)} new countries", flush=True)

    direction = fit_direction(model, after_block, tokenizer, discovery)
    norm = direction.norm()
    directions = {"shared": direction}
    for seed in SEEDS:
        generator = torch.Generator(device=device).manual_seed(seed)
        random = torch.randn(direction.shape, device=device, generator=generator)
        directions[f"random_{seed}"] = random * (norm / random.norm())
    print(f"Frozen shared and random directions, pre-rounding edit norm={norm.item():.6g}", flush=True)

    results = [score_case(model, after_block, tokenizer, case, directions) for case in evaluation]
    baseline_misses = sum(not row["clean"] for row in results)
    controlled = sum(not row["clean"] and row["shared"] and not any(
        row[f"random_{seed}"] for seed in SEEDS
    ) for row in results)
    for label in results[0]:
        correct = sum(row[label] for row in results)
        rescued = sum(not row["clean"] and row[label] for row in results)
        lost = sum(row["clean"] and not row[label] for row in results)
        print(f"Summary {label} correct={correct}/{len(results)} rescued={rescued}/{baseline_misses} "
              f"clean_correct_lost={lost}", flush=True)
    print(f"Summary controlled_shared_rescues={controlled}/{baseline_misses}", flush=True)


if __name__ == "__main__":
    main()
