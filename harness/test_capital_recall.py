"""Measure whether a frozen 8B-to-1.7B alignment recovers held-out factual answers."""

import json
from pathlib import Path

import torch
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

from compare_capital_ranks import load_inputs, map_donor
from compare_capital_residual import checkpoint_for, forward_at_position


# 1. Freeze the prompts and canonical labels before looking at either model's answers.
# UN Demographic Yearbook 2025, table 8 (capital cities).
FACTS = (
    ("Afghanistan", "Kabul"), ("Bhutan", "Thimphu"), ("Botswana", "Gaborone"),
    ("Burkina Faso", "Ouagadougou"), ("Cabo Verde", "Praia"), ("Comoros", "Moroni"),
    ("Eritrea", "Asmara"), ("Gabon", "Libreville"), ("Lesotho", "Maseru"),
    ("Malawi", "Lilongwe"), ("Mauritania", "Nouakchott"), ("Mauritius", "Port Louis"),
    ("Mozambique", "Maputo"), ("Namibia", "Windhoek"), ("Seychelles", "Victoria"),
    ("Sierra Leone", "Freetown"), ("South Sudan", "Juba"), ("Montenegro", "Podgorica"),
    ("North Macedonia", "Skopje"), ("Tajikistan", "Dushanbe"), ("Uzbekistan", "Tashkent"),
    ("Kyrgyzstan", "Bishkek"), ("New Zealand", "Wellington"),
    ("Papua New Guinea", "Port Moresby"), ("Solomon Islands", "Honiara"), ("Vanuatu", "Port Vila"),
)
MAX_NEW_TOKENS = 8


def prepare_inputs(directory):
    rows, specs, _, fit, _ = load_inputs(directory)
    with safe_open(directory / "capital_alignment.safetensors", framework="pt", device="cpu") as artifact:
        prior = set(json.loads(artifact.metadata()["prompts"]))
    prior.update(row["prompt"] for row in rows)
    prompts = [f"The capital of {country} is" for country, _ in FACTS]
    if set(prompts) & prior or len(set(prompts)) != len(FACTS):
        raise RuntimeError("Expected distinct prompts outside the fit, geometry and swap probes")

    tokenizers = {
        size: AutoTokenizer.from_pretrained(checkpoint_for(spec), local_files_only=True)
        for size, spec in specs.items()
    }
    ids = []
    for prompt, (_, city) in zip(prompts, FACTS):
        large_ids = tokenizers["large"](prompt, add_special_tokens=False, return_tensors="pt").input_ids
        small_ids = tokenizers["small"](prompt, add_special_tokens=False, return_tensors="pt").input_ids
        final_id = tokenizers["small"].encode(" is", add_special_tokens=False)
        answer_ids = tokenizers["small"].encode(" " + city, add_special_tokens=False)
        if not torch.equal(large_ids, small_ids) or final_id != [small_ids[0, -1].item()]:
            raise RuntimeError(f"The two models must share the input and final token for {prompt!r}")
        if not 0 < len(answer_ids) < MAX_NEW_TOKENS:
            raise RuntimeError(f"The generation budget must leave room for the boundary after {city!r}")
        ids.append(small_ids)
    return specs, fit, tokenizers, ids


# 2. Read the model's own greedy completion, including every token of a multi-token city.
def city_status(generated, expected, ended):
    text = generated.lstrip().casefold()
    city = expected.casefold()
    if text == city:
        return True if ended else None
    if text.startswith(city):
        next_character = text[len(city)]
        return next_character.isspace() or next_character in ".,;:!?)]}"
    return None if not ended and city.startswith(text) else False


@torch.inference_mode()
def score_city(model, after_block, tokenizer, prompt_ids, city, replacement=None, reference=None):
    tokens = []
    current_ids = prompt_ids
    position = prompt_ids.shape[1] - 1
    for step in range(MAX_NEW_TOKENS):
        scores, incoming = forward_at_position(model, after_block, current_ids, position, replacement)
        if step == 0:
            first_input = incoming
            if replacement is not None and (
                not torch.equal(incoming[0, position], replacement)
                or not torch.equal(incoming[:, :position], reference[:, :position])
            ):
                raise RuntimeError("The next block did not receive the intended edit at the original final token")

        token_id = scores.argmax().item()
        ended = token_id == tokenizer.eos_token_id
        if not ended:
            tokens.append(token_id)
        generated = tokenizer.decode(tokens, skip_special_tokens=True)
        status = city_status(generated, city, ended)
        if status is not None:
            return status, generated, first_input
        current_ids = torch.cat((current_ids, current_ids.new_tensor([[token_id]])), dim=1)

    return False, generated, first_input


# 3. Replace the 64 aligned coordinates and preserve the native complement.
def within_basis(vector, basis):
    return (vector @ basis) @ basis.T


@torch.inference_mode()
def compare_fact(model, after_block, tokenizer, prompt_ids, city, fit, donor_vector, donor_correct):
    clean, clean_text, reference = score_city(model, after_block, tokenizer, prompt_ids, city)
    original = reference[0, -1]
    original_float = original.float()
    basis = fit["target_basis"].to(original_float)

    def aligned_delta(rotation_key):
        mapped = map_donor(donor_vector, fit, rotation_key).to(original_float)
        return within_basis(mapped - original_float, basis)

    def score_edit(vector):
        replacement = vector.to(original)
        if replacement.shape != original.shape or not replacement.isfinite().all().item():
            raise RuntimeError("The replacement must be finite and have the recipient block's width")
        correct, text, incoming = score_city(
            model, after_block, tokenizer, prompt_ids, city, replacement, reference
        )
        delivered = incoming[0, -1].float() - original_float
        return correct, text, delivered

    aligned, aligned_text, delivered = score_edit(original_float + aligned_delta("rotation"))
    size = delivered.norm()
    edit_norm = size.item()
    outside = delivered - within_basis(delivered, basis)
    outside_fraction = outside.norm().item() / edit_norm if edit_norm else 0.0
    eligible = donor_correct and not clean
    controlled_rescue = False
    control_hits = []
    if eligible:
        identity, identity_text, _ = score_edit(original)
        if (identity, identity_text) != (clean, clean_text):
            raise RuntimeError("The self-swap changed the clean completion")
        directions = {"shuffled": aligned_delta("shuffled_rotation")}
        generator = torch.Generator(device=original.device)
        for seed in (0, 1, 2):
            generator.manual_seed(seed)
            coordinates = torch.randn(basis.shape[1], device=original.device, generator=generator)
            directions[f"random_{seed}"] = coordinates @ basis.T
        for label, direction in directions.items():
            direction_norm = direction.norm()
            if not edit_norm or not direction_norm.item():
                raise RuntimeError(f"Cannot norm-match the {label} edit")
            matched = original_float + direction * (size / direction_norm)
            correct, _, control_edit = score_edit(matched)
            if not torch.isclose(control_edit.norm(), size, rtol=0.01, atol=0).item():
                raise RuntimeError(f"The {label} control missed the actual aligned edit size")
            if correct:
                control_hits.append(label)
        controlled_rescue = aligned and not control_hits

    print(f"  1.7B clean={clean_text!r} aligned={aligned_text!r} eligible={eligible} "
          f"aligned_correct={aligned} controls_correct={','.join(control_hits) or '-'} "
          f"controlled_rescue={controlled_rescue} edit_norm={edit_norm:.6g} "
          f"outside_basis_fraction={outside_fraction:.6g}", flush=True)
    return clean, aligned, eligible, controlled_rescue


# 4. Run both pinned models once each and report recovered answers and regressions.
@torch.inference_mode()
def main():
    specs, fit, tokenizers, prompts = prepare_inputs(Path(__file__).parent)
    device = torch.device("cuda:0")

    def load_model(size):
        return AutoModelForCausalLM.from_pretrained(
            checkpoint_for(specs[size]), dtype=torch.bfloat16, attn_implementation="eager",
            local_files_only=True,
        ).to(device).eval()

    print(f"64-direction edit with native complement preserved, {len(FACTS)} capital prompts", flush=True)
    large = load_model("large")
    donor_runs = []
    for ids, (country, city) in zip(prompts, FACTS):
        correct, generated, incoming = score_city(
            large, specs["large"]["after_block"], tokenizers["large"], ids.to(device), city
        )
        donor_runs.append((correct, incoming[0, -1].contiguous().cpu()))
        print(f"8B {country} expected={city!r} greedy={generated!r} correct={correct}", flush=True)
    del large, incoming
    torch.cuda.empty_cache()

    small = load_model("small")
    results = []
    for ids, (country, city), (donor_correct, donor_vector) in zip(prompts, FACTS, donor_runs):
        print(f"1.7B {country} expected={city!r} 8b_correct={donor_correct}", flush=True)
        results.append(compare_fact(small, specs["small"]["after_block"], tokenizers["small"],
                                    ids.to(device), city, fit, donor_vector, donor_correct))

    eligible = sum(row[2] for row in results)
    rescues = sum(row[1] and row[2] for row in results)
    controlled = sum(row[3] for row in results)
    losses = sum(row[0] and not row[1] for row in results)
    print(f"Summary 8b_clean={sum(correct for correct, _ in donor_runs)}/{len(results)} "
          f"1.7b_clean={sum(row[0] for row in results)}/{len(results)} "
          f"1.7b_aligned={sum(row[1] for row in results)}/{len(results)} "
          f"clean_correct_lost={losses} eligible={eligible} rescues={rescues} "
          f"controlled_rescues={controlled}", flush=True)
    if eligible == 0:
        print("No clean donor-correct recipient-miss cases. Recall rescue was unevaluable.")


if __name__ == "__main__":
    main()
