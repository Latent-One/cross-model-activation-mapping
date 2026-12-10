"""Compare 64- and 80-direction capital swaps on four development pairs."""

import json
from contextlib import nullcontext
from pathlib import Path

import torch
from diffing.methods.activation_oracle.utils.steering_hooks import add_hook
from safetensors import safe_open
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer


PAIRS = (("France", "Germany"), ("Italy", "Spain"), ("Japan", "China"), ("Portugal", "Greece"))
RANKS = (64, 80)


# 1. Read the frozen 64-direction fit and the separately saved probe activations.
def load_inputs(directory):
    probe_path = directory / "capital_activations.safetensors"
    map_path = directory / "capital_alignment.safetensors"
    with safe_open(probe_path, framework="pt", device="cpu") as file:
        probe_metadata = file.metadata()
    with safe_open(map_path, framework="pt", device="cpu") as file:
        map_metadata = file.metadata()

    rows = json.loads(probe_metadata["rows"])
    models = json.loads(probe_metadata["models"])
    if (
        models != json.loads(map_metadata["models"])
        or probe_metadata["position"] != map_metadata["position"]
        or probe_metadata["position"] != "last input token"
        or {row["prompt"] for row in rows}.intersection(json.loads(map_metadata["prompts"]))
    ):
        raise RuntimeError("Expected matching capture sites and disjoint probe and alignment prompts")

    probe, mapping = load_file(probe_path), load_file(map_path)
    if any(not torch.equal(probe[key], probe["expected_ids"]) for key in ("small_top_ids", "large_top_ids")):
        raise RuntimeError("A saved clean run did not select its expected answer")
    if int(map_metadata["components"]) != RANKS[0] or mapping["rotation"].shape != (64, 64):
        raise RuntimeError("The saved mapping must have 64 directions")
    fit_count = int(map_metadata["fit_count"])
    if not RANKS[-1] < fit_count < len(mapping["large_hidden"]):
        raise RuntimeError("Expected enough fit rows for 80 directions and separate validation rows")
    return rows, models, probe, mapping, fit_count


# 2. Fit 80 directions from the same training rows. Reuse the original SVD procedure.
@torch.inference_mode()
def fit_alignment(source, target, count):
    def principal_components(rows):
        mean = rows.mean(dim=0)
        centered = rows - mean
        _, _, vh = torch.linalg.svd(centered, full_matrices=False)
        basis = vh[:count].T.contiguous()
        return mean, basis, centered @ basis

    def rotation_for(source_coords, target_coords):
        u, _, vh = torch.linalg.svd(source_coords.T @ target_coords, full_matrices=False)
        return u @ vh

    source_mean, source_basis, source_coords = principal_components(source.float())
    target_mean, target_basis, target_coords = principal_components(target.float())
    return {
        "source_mean": source_mean,
        "source_basis": source_basis,
        "target_mean": target_mean,
        "target_basis": target_basis,
        "rotation": rotation_for(source_coords, target_coords),
        "shuffled_rotation": rotation_for(source_coords, target_coords.roll(1, dims=0)),
        "scale": target_coords.norm() / source_coords.norm(),
    }


def map_donor(vector, mapping, rotation_key):
    coords = (vector.float() - mapping["source_mean"]) @ mapping["source_basis"]
    return mapping["target_mean"] + (mapping["scale"] * (coords @ mapping[rotation_key])) @ mapping["target_basis"].T


def project_native(vector, mapping):
    mean, basis = mapping["target_mean"], mapping["target_basis"]
    return mean + ((vector.float() - mean) @ basis) @ basis.T


# 3. Use the Diffing Toolkit hook and independently witness the next block's input.
def forward_with_observer(model, after_block, input_ids, replacement=None):
    edited_block, next_block = model.model.layers[after_block - 1:after_block + 1]
    received = []

    def replace_last_token(_module, _args, output):
        edited = output.clone()
        edited[0, -1] = replacement
        return edited

    def observe_next_block(_module, args):
        received.append(args[0].clone())

    edit = nullcontext() if replacement is None else add_hook(edited_block, replace_last_token)
    observer = next_block.register_forward_pre_hook(observe_next_block)
    try:
        with edit, torch.inference_mode():
            scores = model(input_ids=input_ids, use_cache=False).logits[0, -1].float()
    finally:
        observer.remove()
    if len(received) != 1:
        raise RuntimeError(f"Expected one next-block input, observed {len(received)}")
    return scores, received[0]


# 4. Keep the actual chosen token and the donor's score against both baselines.
def measure(scores, donor_id, recipient_id):
    donor_logit = scores[donor_id]
    top_id = scores.argmax().item()
    rank = 1 + (scores > donor_logit).sum().item()
    tied_for_first = donor_logit == scores[top_id] and (scores == donor_logit).sum().item() > 1
    return (
        top_id, scores.softmax(dim=-1)[donor_id].item(), (donor_logit - scores[recipient_id]).item(),
        rank, bool(tied_for_first),
    )


# 5. For each pair, check exact delivery and compare against native, shuffled, and random edits.
@torch.inference_mode()
def run_pair(model, after_block, tokenizer, input_ids, probe, mappings, donor, recipient):
    donor_id, recipient_id = probe["expected_ids"][[donor, recipient]].tolist()
    native_vector = probe["small_hidden"][donor]
    source_vector = probe["large_hidden"][donor]
    clean_scores, clean_input = forward_with_observer(model, after_block, input_ids)
    clean = measure(clean_scores, donor_id, recipient_id)
    original = clean_input[0, -1]
    original_float = original.float()
    if clean[0] != recipient_id or not torch.equal(original.cpu(), probe["small_hidden"][recipient]):
        raise RuntimeError("The clean run differs from the saved recipient activation or answer")

    def report(label, point, norm):
        top_id, probability, gap, rank, tied = point
        print(
            f"  {label:>19}  top={tokenizer.decode([top_id])!r}  donor_rank={rank}  "
            f"tie_for_first={tied}  donor_p={probability:.6g}  donor_gap={gap:+.6g}  edit_norm={norm:.6g}"
        )

    def swap(label, vector):
        replacement = vector.to(original)
        if replacement.shape != original.shape or not replacement.isfinite().all().item():
            raise RuntimeError(f"{label} is not a finite replacement of the expected width")
        scores, incoming = forward_with_observer(model, after_block, input_ids, replacement)
        if not torch.equal(incoming[0, -1], replacement) or not torch.equal(
            incoming[0, :-1], clean_input[0, :-1]
        ):
            raise RuntimeError(f"Incorrect next-block input for {label}")
        point = measure(scores, donor_id, recipient_id)
        norm = (incoming[0, -1].float() - original_float).norm()
        report(label, point, norm.item())
        return scores, point, norm

    report("clean", clean, 0.0)
    self_scores, _, _ = swap("self_swap", original)
    if not torch.equal(self_scores, clean_scores):
        raise RuntimeError("The self-swap changed the clean logits")
    _, full_native, _ = swap("full_native", native_vector)
    if full_native[0] != donor_id:
        raise RuntimeError("The previously successful full native swap did not reproduce")

    outcomes = {}
    for rank, mapping in mappings.items():
        print(f"  {rank} directions")
        _, native, _ = swap("projected_native", project_native(native_vector, mapping))
        _, paired, size = swap("paired_8b", map_donor(source_vector, mapping, "rotation"))
        _, shuffled, _ = swap("shuffled_8b", map_donor(source_vector, mapping, "shuffled_rotation"))
        controls = [clean, shuffled]
        for seed in (0, 1, 2):
            generator = torch.Generator(device=original.device).manual_seed(seed)
            direction = torch.randn(original.shape, generator=generator, device=original.device)
            _, random, actual_size = swap(f"random_{seed}", original_float + direction * (size / direction.norm()))
            if not torch.isclose(actual_size, size, rtol=0.01, atol=0).item():
                raise RuntimeError("The random control missed the delivered edit size")
            controls.append(random)

        beats_controls = all(paired[1] > control[1] and paired[2] > control[2] for control in controls)
        outcome = {
            "native_top": native[0] == donor_id,
            "aligned_top": paired[0] == donor_id,
            "beats_controls": beats_controls,
        }
        outcomes[rank] = outcome
        print(
            f"  result rank={rank} projected_native_top={outcome['native_top']} "
            f"aligned_donor_top={outcome['aligned_top']} beats_controls={beats_controls} "
            f"controlled_top={outcome['aligned_top'] and beats_controls}"
        )
    return outcomes


# 6. Load only the 1.7B checkpoint and evaluate the same four pairs at both ranks.
def main():
    rows, models, probe, saved_map, fit_count = load_inputs(Path(__file__).parent)
    mappings = {
        64: saved_map,
        80: fit_alignment(saved_map["large_hidden"][:fit_count], saved_map["small_hidden"][:fit_count], 80),
    }
    small = models["small"]
    after_block = small["after_block"]
    print(
        f"Development comparison on {len(PAIRS)} pairs, {fit_count} shared fit prompts, "
        f"8B block {models['large']['after_block']} to 1.7B block {after_block}, last input token",
        flush=True,
    )
    checkpoint = (
        Path.home() / ".cache/huggingface/hub"
        / ("models--" + small["name"].replace("/", "--")) / "snapshots" / small["revision"]
    )
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True)
    device = torch.device("cuda:0")
    model = AutoModelForCausalLM.from_pretrained(
        checkpoint, dtype=torch.bfloat16, attn_implementation="eager", local_files_only=True
    ).to(device).eval()

    by_country = {row["country"]: i for i, row in enumerate(rows)}
    results = []
    for donor_country, recipient_country in PAIRS:
        donor, recipient = by_country[donor_country], by_country[recipient_country]
        input_ids = tokenizer(
            rows[recipient]["prompt"], add_special_tokens=False, return_tensors="pt"
        ).input_ids
        if not torch.equal(input_ids[0], probe["input_ids"][recipient]):
            raise RuntimeError(f"Live prompt tokenization differs for {recipient_country}")
        print(f"\n{donor_country} -> {recipient_country}", flush=True)
        results.append(run_pair(model, after_block, tokenizer, input_ids.to(device), probe, mappings, donor, recipient))

    for rank in RANKS:
        native_count = sum(row[rank]["native_top"] for row in results)
        aligned_count = sum(row[rank]["aligned_top"] for row in results)
        control_count = sum(row[rank]["beats_controls"] for row in results)
        controlled_top = sum(row[rank]["aligned_top"] and row[rank]["beats_controls"] for row in results)
        total = len(results)
        print(
            f"Summary rank={rank} projected_native_top={native_count}/{total} aligned_donor_top={aligned_count}/{total} "
            f"beats_controls={control_count}/{total} controlled_top={controlled_top}/{total}", flush=True
        )


if __name__ == "__main__":
    main()
