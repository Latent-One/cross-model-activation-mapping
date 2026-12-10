"""Test whether a correct 1.7B paraphrase can rescue the original wording."""

from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from compare_capital_ranks import load_inputs
from compare_capital_residual import checkpoint_for
from test_capital_recall import FACTS, score_city, within_basis


# 1. Freeze the seven original misses and four alternate wordings.
COUNTRIES = (
    "Botswana", "Burkina Faso", "Cabo Verde", "Comoros", "Mozambique", "Seychelles", "Uzbekistan",
)
ORIGINAL = "The capital of {country} is"
PARAPHRASES = (
    "The capital city of {country} is",
    "In {country}, the capital is",
    "The national capital of {country} is",
    "The city that serves as the capital of {country} is",
)


def prepare_inputs(tokenizer):
    facts = dict(FACTS)
    final_id, = tokenizer.encode(" is", add_special_tokens=False)
    cases = []
    for country in COUNTRIES:
        city = facts[country]
        variants = []
        for template in (ORIGINAL, *PARAPHRASES):
            prompt = template.format(country=country)
            ids = tokenizer(prompt, add_special_tokens=False, return_tensors="pt").input_ids
            if ids[0, -1].item() != final_id or city.casefold() in prompt.casefold():
                raise RuntimeError(f"Unexpected final token or answer in the prompt {prompt!r}")
            variants.append((prompt, ids))
        cases.append((country, city, variants))
    return cases


# 2. Find the first paraphrase that correctly recalls the city on its own.
@torch.inference_mode()
def run_case(model, tokenizer, after_block, basis, city, inputs):
    original_prompt, original_ids = inputs[0]
    original_ids = original_ids.to(basis.device)
    clean, clean_text, reference = score_city(model, after_block, tokenizer, original_ids, city)
    print(f"  clean prompt={original_prompt!r} completion={clean_text!r} correct={clean}", flush=True)
    if clean:
        return False, False, False, False

    for prompt, ids in inputs[1:]:
        correct, text, donor_input = score_city(model, after_block, tokenizer, ids.to(basis.device), city)
        print(f"  paraphrase={prompt!r} completion={text!r} correct={correct}", flush=True)
        if correct:
            break
    else:
        print("  No paraphrase recalled the city", flush=True)
        return True, False, False, False

    # 3. Transfer just the source's 64 coordinates to the original activation.
    original = reference[0, -1]
    original_float = original.float()

    def score_delta(delta):
        replacement = (original_float + delta).to(original)
        correct, text, received = score_city(
            model, after_block, tokenizer, original_ids, city, replacement, reference,
        )
        return correct, text, received[0, -1].float() - original_float

    same, same_text, _ = score_delta(torch.zeros_like(original_float))
    if (same, same_text) != (clean, clean_text):
        raise RuntimeError("The no-op edit changed the clean completion")

    signed_difference = donor_input[0, -1].float() - original_float
    correct, text, actual = score_delta(within_basis(signed_difference, basis))
    norm = actual.norm()
    size = norm.item()
    outside = (actual - within_basis(actual, basis)).norm().item()
    outside_fraction = outside / size if size else 0.0
    print(f"  native_64 completion={text!r} correct={correct} edit_norm={size:.6g} "
          f"outside_basis_fraction={outside_fraction:.6g}", flush=True)
    if not size:
        print("  The intervention had zero delivered size", flush=True)
        return True, True, False, False

    # 4. Compare against three same-size random edits in those same directions.
    random_hit = False
    for seed in (0, 1, 2):
        generator = torch.Generator(device=basis.device).manual_seed(seed)
        coefficients = torch.randn(basis.shape[1], device=basis.device, generator=generator)
        direction = coefficients @ basis.T
        control, control_text, control_delta = score_delta(direction * (norm / direction.norm()))
        if not torch.isclose(control_delta.norm(), norm, rtol=0.01, atol=0).item():
            raise RuntimeError(f"Random seed {seed} missed the delivered edit size")
        random_hit = random_hit or control
        print(f"  random_{seed} completion={control_text!r} correct={control}", flush=True)

    print(f"  controlled_native_rescue={correct and not random_hit}", flush=True)
    return True, True, correct, random_hit


# 5. Load only the pinned 1.7B recipient and report the counts.
def main():
    _, specs, _, fit, _ = load_inputs(Path(__file__).parent)
    small = specs["small"]
    after_block = small["after_block"]
    checkpoint = checkpoint_for(small)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    cases = prepare_inputs(tokenizer)
    device = torch.device("cuda:0")
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint, dtype=torch.bfloat16, attn_implementation="eager", local_files_only=True,
    ).to(device).eval()
    basis = fit["target_basis"].to(device)
    print(f"1.7B only, edit after block {after_block} at the last input token, {basis.shape[1]} directions",
          flush=True)
    results = []
    for country, city, inputs in cases:
        print(f"\n{country}: expected={city!r}", flush=True)
        results.append(run_case(model, tokenizer, after_block, basis, city, inputs))

    misses = sum(miss for miss, _, _, _ in results)
    paraphrases = sum(recalled for _, recalled, _, _ in results)
    rescues = sum(rescued for _, _, rescued, _ in results)
    controlled = sum(rescued and not random for _, _, rescued, random in results)
    random_cases = sum(random for _, _, _, random in results)
    print(f"Summary original_misses={misses}/{len(results)} paraphrase_recalled={paraphrases}/{misses} "
          f"native_rescues={rescues}/{paraphrases} controlled_native_rescues={controlled}/{paraphrases} "
          f"random_hit_cases={random_cases}/{paraphrases}", flush=True)
    if not paraphrases:
        print("No correct paraphrase vector was available for a transplant.")


if __name__ == "__main__":
    main()
