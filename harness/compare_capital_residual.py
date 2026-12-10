"""Compare a translated France-Germany difference at the country token and at ' is'."""

import json
from contextlib import nullcontext
from pathlib import Path

import torch
from diffing.methods.activation_oracle.utils.activation_utils import collect_activations
from diffing.methods.activation_oracle.utils.steering_hooks import add_hook
from safetensors import safe_open
from transformers import AutoModelForCausalLM, AutoTokenizer

from compare_capital_ranks import fit_alignment, load_inputs, map_donor, measure


COUNTRY_TOKEN = 3
FINAL_TOKEN = 4


# 1. Capture the country-token vectors with the pinned checkpoints.
def checkpoint_for(spec):
    return (
        Path.home() / ".cache/huggingface/hub"
        / ("models--" + spec["name"].replace("/", "--")) / "snapshots" / spec["revision"]
    )


def load_model_and_check_tokens(spec, prompts, saved_ids, device):
    checkpoint = checkpoint_for(spec)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    encoded = tokenizer(prompts, add_special_tokens=False, return_tensors="pt", return_offsets_mapping=True)
    if not torch.equal(encoded.input_ids, saved_ids) or saved_ids.shape != (len(prompts), 5):
        raise RuntimeError("Expected the same five-token layout as the previously saved prompts")

    for prompt, offsets in zip(prompts, encoded.offset_mapping[:, COUNTRY_TOKEN:]):
        (country_start, country_end), (final_start, final_end) = offsets.tolist()
        country = prompt.removeprefix("The capital of ").removesuffix(" is")
        if (
            prompt[country_start:country_end].strip() != country
            or prompt[final_start:final_end].strip() != "is"
        ):
            raise RuntimeError(f"Unexpected country or final token for {prompt!r}")

    model = AutoModelForCausalLM.from_pretrained(
        checkpoint, dtype=torch.bfloat16, attn_implementation="eager", local_files_only=True
    ).to(device).eval()
    return model, tokenizer


@torch.inference_mode()
def capture_country(model, after_block, input_ids):
    block = model.model.layers[after_block - 1]
    output = collect_activations(model.model, block, {"input_ids": input_ids, "use_cache": False},
                                 use_no_grad=False)
    if output is None or output.shape[:2] != input_ids.shape:
        raise RuntimeError("Expected one captured block output with one vector per token")
    vectors = output[:, COUNTRY_TOKEN, :].contiguous().cpu()
    if not vectors.isfinite().all().item():
        raise RuntimeError("Found non-finite country-token activations")
    return vectors


# 2. Translate the difference. The two centering means cancel in a subtraction.
def translate_difference(delta, fit, rotation_key):
    source_coordinates = delta @ fit["source_basis"]
    target_coordinates = fit["scale"] * (source_coordinates @ fit[rotation_key])
    return target_coordinates @ fit["target_basis"].T


# 3. Change one position and verify the tensor entering the following block.
@torch.inference_mode()
def forward_at_position(model, after_block, input_ids, position=None, replacement=None):
    edited_block, next_block = model.model.layers[after_block - 1:after_block + 1]
    received = []

    def replace(_module, _args, output):
        edited = output.clone()
        edited[0, position] = replacement
        return edited

    def observe(_module, args):
        received.append(args[0].clone())

    edit = nullcontext() if replacement is None else add_hook(edited_block, replace)
    observer = next_block.register_forward_pre_hook(observe)
    try:
        with edit:
            scores = model(input_ids=input_ids, use_cache=False).logits[0, -1].float()
    finally:
        observer.remove()
    if len(received) != 1:
        raise RuntimeError(f"Expected one next-block input, observed {len(received)}")
    return scores, received[0]


# 4. Compare the aligned residual with a full swap and controlled edits.
@torch.inference_mode()
def compare_position(model, tokenizer, after_block, input_ids, position, fit, large_pair,
                     donor_hidden, clean_scores, clean_hidden, donor_id, recipient_id):
    original = clean_hidden[0, position]
    original_float = original.float()

    def report(label, scores, edit_norm):
        top, probability, gap, rank, tied = measure(scores, donor_id, recipient_id)
        print(f"  {label:>16} top={tokenizer.decode([top])!r} paris_rank={rank} "
              f"tie_for_first={tied} paris_p={probability:.6g} paris_minus_berlin={gap:+.6g} "
              f"edit_norm={edit_norm:.6g}")
        return top, probability, gap

    def swap(label, vector):
        replacement = vector.to(original)
        if replacement.shape != original.shape or not replacement.isfinite().all().item():
            raise RuntimeError(f"Invalid replacement for {label}")
        scores, observed = forward_at_position(model, after_block, input_ids, position, replacement)
        if (
            not torch.equal(observed[0, position], replacement)
            or not torch.equal(observed[:, :position], clean_hidden[:, :position])
            or not torch.equal(observed[:, position + 1:], clean_hidden[:, position + 1:])
        ):
            raise RuntimeError(f"Unexpected change at the next block's input for {label}")
        size = (observed[0, position].float() - original_float).norm()
        return scores, report(label, scores, size.item()), size

    clean = report("clean", clean_scores, 0)
    same_scores, _, _ = swap("self_swap", original)
    if not torch.equal(same_scores, clean_scores):
        raise RuntimeError("The self-swap changed the model's scores")
    _, native, _ = swap("native_swap", donor_hidden[0, position])
    _, full, _ = swap("mapped_full_swap", map_donor(large_pair[0], fit, "rotation"))

    difference = large_pair[0].float() - large_pair[1].float()
    paired_delta = translate_difference(difference, fit, "rotation")
    shuffled_delta = translate_difference(difference, fit, "shuffled_rotation")
    _, paired, size = swap("aligned_residual", original_float + paired_delta.to(original_float))
    _, shuffled, shuffled_size = swap("shuffled_residual", original_float + shuffled_delta.to(original_float))
    if size.item() == 0 or not torch.isclose(shuffled_size, size, rtol=0.01, atol=0).item():
        raise RuntimeError("Expected nonzero aligned and shuffled edits with matched delivered norms")

    controls = [clean, shuffled]
    for seed in (0, 1, 2):
        generator = torch.Generator(device=original.device).manual_seed(seed)
        direction = torch.randn(original.shape, generator=generator, device=original.device)
        _, random, random_size = swap(f"random_{seed}", original_float + direction * (size / direction.norm()))
        if not torch.isclose(random_size, size, rtol=0.01, atol=0).item():
            raise RuntimeError("Random control missed the aligned residual's delivered norm")
        controls.append(random)

    beats_controls = all(paired[1] > control[1] and paired[2] > control[2] for control in controls)
    print(f"Result token_index={position} native_swap_paris_top={native[0] == donor_id} "
          f"mapped_full_paris_top={full[0] == donor_id} aligned_residual_paris_top={paired[0] == donor_id} "
          f"beats_controls={beats_controls} controlled_paris_top={paired[0] == donor_id and beats_controls}")


# 5. Run one France-to-Germany probe at the same blocks for both token positions.
def main():
    directory = Path(__file__).parent
    rows, models, probe, final_fit, fit_count = load_inputs(directory)
    with safe_open(directory / "capital_alignment.safetensors", framework="pt", device="cpu") as file:
        fit_prompts = json.loads(file.metadata()["prompts"])
    by_country = {row["country"]: i for i, row in enumerate(rows)}
    pair = [by_country["France"], by_country["Germany"]]
    donor_id, recipient_id = probe["expected_ids"][pair].tolist()
    prompts = fit_prompts + [rows[i]["prompt"] for i in pair]
    expected_ids = torch.cat((final_fit["input_ids"], probe["input_ids"][pair]))
    device = torch.device("cuda:0")
    all_ids = expected_ids.to(device)

    large_spec, small_spec = models["large"], models["small"]
    print(f"Capturing the country token after 8B block {large_spec['after_block']}", flush=True)
    large, _ = load_model_and_check_tokens(large_spec, prompts, expected_ids, device)
    large_country = capture_country(large, large_spec["after_block"], all_ids)
    del large
    torch.cuda.empty_cache()

    after_block = small_spec["after_block"]
    print(f"Capturing the country token after 1.7B block {after_block}", flush=True)
    small, tokenizer = load_model_and_check_tokens(small_spec, prompts, expected_ids, device)
    small_country = capture_country(small, after_block, all_ids[:-2])
    country_fit = fit_alignment(large_country[:fit_count], small_country[:fit_count], 64)
    validation_rows = slice(fit_count, len(fit_prompts))
    target = small_country[validation_rows].float()
    predicted = map_donor(large_country[validation_rows], country_fit, "rotation")
    mean = country_fit["target_mean"]
    relative_error = (target - predicted).norm() / (target - mean).norm()
    print(f"Country-token alignment geometry relative_error={relative_error.item():.6f}", flush=True)

    donor_scores, donor_hidden = forward_at_position(small, after_block, all_ids[-2:-1])
    clean_scores, clean_hidden = forward_at_position(small, after_block, all_ids[-1:])
    if donor_scores.argmax().item() != donor_id or clean_scores.argmax().item() != recipient_id:
        raise RuntimeError("The clean models did not reproduce the expected answers Paris and Berlin")
    if not torch.equal(
        torch.stack((donor_hidden[0, FINAL_TOKEN], clean_hidden[0, FINAL_TOKEN])).cpu(),
        probe["small_hidden"][pair],
    ):
        raise RuntimeError("The clean final-token captures differ from the previous probe")

    for position, fit, vectors in (
        (FINAL_TOKEN, final_fit, probe["large_hidden"][pair]),
        (COUNTRY_TOKEN, country_fit, large_country[-2:]),
    ):
        token = tokenizer.decode([expected_ids[-1, position].item()])
        print(f"\nGermany recipient token {token!r}, zero-based index {position}", flush=True)
        compare_position(small, tokenizer, after_block, all_ids[-1:], position, fit, vectors,
                         donor_hidden, clean_scores, clean_hidden, donor_id, recipient_id)


if __name__ == "__main__":
    main()
