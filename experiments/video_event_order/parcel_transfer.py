"""Run a single frozen 8B to 4B frame-order intervention on Spark."""

import argparse
import fcntl
import json
import signal
import sys
from contextlib import contextmanager
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
import transformers

import donor_gap
import transfer_math as mapping
from evaluations.acceptance import evaluate
from evaluations.records import read
from recording_plan import load_plan, preflight, write_json
from transfer_math import finding
from video_baseline import (
    FRAMES,
    LABELS,
    PROMPT,
    classify,
    file_hash,
    prepare,
    sample,
    variants,
)

BLOCK = 17  # Zero-based, the midpoint in each pinned 36-block language decoder.
ARMS = (
    "clean",
    "donor",
    "patched",
    "mean",
    *(f"shuffled_{s}" for s in mapping.SEEDS),
    *(f"random_{s}" for s in mapping.SEEDS),
)


@contextmanager
def observe(layers, edit=None):
    """Apply one addition on the first forward at one position, before later blocks."""
    observed = {}

    def at_block(_module, _inputs, output):
        if "before" in observed:
            return None
        if output.ndim != 3 or output.shape[0] != 1 or output.shape[1] < 2:
            raise ValueError("Expected a single full prompt at the transfer site")
        before = output[0, -1].clone()
        observed["before"] = before
        if edit is not None:
            output[0, -1] = (before.float() + edit).to(before.dtype)
        return output

    def downstream(_module, inputs):
        if "downstream" not in observed:
            observed["downstream"] = inputs[0][0, -1].clone()

    handles = [
        layers[BLOCK].register_forward_hook(at_block),
        layers[BLOCK + 1].register_forward_pre_hook(downstream),
    ]
    try:
        yield observed
    finally:
        for handle in handles:
            handle.remove()


class Model:
    def __init__(self, spec):
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        name, revision = spec
        self.internvl = spec == donor_gap.INTERNVL
        model_class = Qwen3VLForConditionalGeneration
        if self.internvl:
            from transformers import InternVLForConditionalGeneration

            model_class = InternVLForConditionalGeneration
        self.processor = AutoProcessor.from_pretrained(
            name, revision=revision, local_files_only=True
        )
        self.model = model_class.from_pretrained(
            name,
            revision=revision,
            dtype=torch.bfloat16,
            device_map="cuda",
            local_files_only=True,
        ).eval()
        self.layers = self.model.model.language_model.layers
        if len(self.layers) != 36:
            raise ValueError("Expected the pinned 36-layer decoder")
        self.prompt = self.format_prompt(PROMPT)

    def format_prompt(self, question):
        return self.processor.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": [{"type": "video"}, {"type": "text", "text": question}],
                }
            ],
            tokenize=False,
            add_generation_prompt=True,
        )

    def inputs(self, frames, metadata, *, prompt=None):
        prompt = self.prompt if prompt is None else prompt
        if self.internvl:
            config = self.model.config
            height, width = config.vision_config.image_size
            # The shipped video processor uses 384 px, which creates an odd
            # patch grid. Use the vision encoder's trained resolution instead.
            inputs = self.processor(
                text=[prompt],
                videos=[frames],
                videos_kwargs={"size": {"height": height, "width": width}},
                do_sample_frames=False,
                return_tensors="pt",
            )
            grid = list(inputs["pixel_values"].shape)
            if grid != [len(frames), 3, height, width]:
                raise ValueError(f"Unexpected InternVL video input shape: {grid}")
            placeholders = inputs["input_ids"].eq(config.image_token_id).sum().item()
            if placeholders != len(frames) * config.image_seq_length:
                raise ValueError(f"Unexpected InternVL image token count: {placeholders}")
        else:
            inputs, grid = prepare(self.processor, prompt, frames, metadata)
        return inputs.to("cuda"), grid

    @torch.inference_mode()
    def generate_text(self, inputs, generation=None):
        kwargs = {"max_new_tokens": 8, "do_sample": False}
        if generation is not None:
            kwargs.update(generation)
        tokens = self.model.generate(**inputs, **kwargs)
        return self.processor.decode(
            tokens[0, inputs["input_ids"].shape[1] :], skip_special_tokens=True
        )

    @torch.inference_mode()
    def forward(self, inputs, *, generate=False, edit=None, generation=None):
        with observe(self.layers, edit) as observed:
            if generate:
                raw = self.generate_text(inputs, generation)
                result = {"prediction": classify(raw), "raw": raw}
            else:
                self.model(**inputs, logits_to_keep=1, use_cache=False)
                result = None
        before, downstream = observed["before"].float(), observed["downstream"].float()
        if edit is None and not torch.equal(before, downstream):
            raise ValueError("Unexpected modification between the two decoder blocks")
        delivered = (downstream - before).cpu().numpy() if edit is not None else None
        return result, before.cpu().numpy(), delivered


def inputs_for(model, path, fields, *, contrast=True):
    if file_hash(path) != fields["sha256"]:
        raise ValueError(f"Clip changed after the split was frozen: {path}")
    start = perf_counter()
    frames, metadata = sample(path)
    decode_seconds = perf_counter() - start
    full, grid = model.inputs(frames, metadata)
    shuffled = None
    if contrast:
        _, images, slots, _ = next(
            item
            for item in variants(frames, metadata, fields["sha256"])
            if item[0] == "shuffled"
        )
        shuffled, shuffled_grid = model.inputs(images, slots)
        if shuffled_grid != grid or not torch.equal(
            full["input_ids"], shuffled["input_ids"]
        ):
            raise ValueError(
                "Chronological and shuffled inputs differ beyond image order"
            )
    return full, shuffled, (grid, metadata), decode_seconds


def capture(model, clips, *, answers=False):
    deltas, predictions, grids = [], [], []
    for path, fields in clips:
        full_inputs, shuffled_inputs, grid, _ = inputs_for(model, path, fields)
        prediction, full, _ = model.forward(full_inputs, generate=answers)
        _, shuffled, _ = model.forward(shuffled_inputs)
        deltas.append(full - shuffled)
        predictions.append(prediction)
        grids.append(grid)
    return np.stack(deltas), predictions, grids


def check_delivery(desired, received):
    length = float(np.linalg.norm(received))
    requested = float(np.linalg.norm(desired))
    if requested <= 0 or not np.isfinite(requested):
        raise RuntimeError("Requested edit has no finite nonzero norm")
    error = float(np.linalg.norm(received - desired) / requested)
    if not np.isfinite(error) or error > mapping.NORM_TOLERANCE or length <= 0:
        raise RuntimeError(
            f"Patch delivery failed with relative vector error {error:.3g}"
        )
    return length, error


def score(
    model, clips, deltas, factors, donor_answers, expected_grids, output, tolerance,
    *, shared_grid=True,
):
    edits = mapping.predict(deltas, factors)
    orders = mapping.shuffled_assignments(len(clips))
    rngs = {seed: np.random.default_rng(seed) for seed in mapping.SEEDS}
    # Measure the actual perturbation after the model's weight dtype rounds it.
    with output.open("a", buffering=1) as log:
        for index, (path, fields) in enumerate(clips):
            inputs, _, grid, decode_seconds = inputs_for(
                model, path, fields, contrast=False
            )
            require_matching_frames(expected_grids[index], grid, shared_grid)
            clean, clean_latent, _ = model.forward(inputs, generate=True)
            patched, before, delivered = model.forward(
                inputs,
                generate=True,
                edit=torch.from_numpy(edits[index]).to("cuda"),
            )
            if not np.array_equal(clean_latent, before):
                raise RuntimeError(
                    "Clean recipient activation changed between comparisons"
                )
            norm, error = check_delivery(edits[index], delivered)
            row = {
                **fields,
                "kind": "clip",
                "decode_seconds": decode_seconds,
                "clean": clean,
                "donor": donor_answers[index],
                "patched": {
                    **patched,
                    "edit_norm": norm,
                    "delivery_error": error,
                    "donor_id": fields["sha256"],
                },
            }
            directions = {"mean": factors[1]}
            directions.update(
                {
                    f"shuffled_{seed}": edits[order[index]]
                    for seed, order in orders.items()
                }
            )
            directions.update(
                {
                    f"random_{seed}": rng.standard_normal(
                        edits.shape[1], dtype=np.float32
                    )
                    for seed, rng in rngs.items()
                }
            )
            for name, direction in directions.items():
                desired = mapping.rescale(direction, norm)
                answer, before, delivered = model.forward(
                    inputs,
                    generate=True,
                    edit=torch.from_numpy(desired).to("cuda"),
                )
                if not np.array_equal(clean_latent, before):
                    raise RuntimeError("Recipient activation changed in a control")
                observed, error = check_delivery(desired, delivered)
                if abs(observed / norm - 1) > tolerance:
                    raise RuntimeError(f"{name} did not match the delivered patch norm")
                row[name] = {**answer, "edit_norm": observed, "delivery_error": error}
            for seed, order in orders.items():
                row[f"shuffled_{seed}"]["donor_id"] = clips[order[index]][1]["sha256"]
            print(json.dumps(row, allow_nan=False), file=log)
            print(f"Scored {index + 1}/{len(clips)}", flush=True)
        print(json.dumps({"kind": "complete"}), file=log)


def require_matching_frames(donor, recipient, shared_grid):
    if donor[1] != recipient[1] or (shared_grid and donor[0] != recipient[0]):
        raise ValueError("Donor and recipient frame sampling or shared grid differs")


def run(plan_path, folder, donor_spec=donor_gap.DONOR):
    plan = load_plan(plan_path)
    signal.alarm(plan["timeout_seconds"])
    frozen = preflight(plan, include_paths=True)
    clips = frozen["clips"]
    folder.mkdir(parents=True, exist_ok=False)
    prior = folder / "development-inventory.json"
    write_json(prior, frozen["inventories"]["development"])
    protocol = {
        "block": BLOCK,
        "gain": mapping.GAIN,
        "ridge_fraction": mapping.RIDGE_FRACTION,
        "seeds": mapping.SEEDS,
        "frames": FRAMES,
        "prompt": PROMPT,
        "plan": plan,
        "fit": frozen["inventories"]["development"],
        "test": frozen["inventories"]["validation"],
        "models": [donor_spec, donor_gap.RECIPIENT],
        "delivery_tolerance": mapping.NORM_TOLERANCE,
        "runtime": {
            "python": sys.version,
            "torch": str(torch.__version__),
            "numpy": np.__version__,
            "device": torch.cuda.get_device_name(),
            "transformers": transformers.__version__,
        },
        "sources": {
            str(path.relative_to(Path(__file__).parent)): file_hash(path)
            for path in [
                Path(__file__),
                Path(mapping.__file__),
                Path(donor_gap.__file__),
                Path(__file__).with_name("video_baseline.py"),
                Path(__file__).with_name("recording_plan.py"),
                *sorted(Path(__file__).with_name("evaluations").glob("*.py")),
            ]
        },
    }
    protocol_path = folder / "protocol.json"
    write_json(protocol_path, protocol)
    print("Capturing 8B order contrasts and clean validation answers.", flush=True)
    donor = Model(donor_spec)
    donor_fit, _, donor_fit_grids = capture(donor, clips["development"])
    donor_test, donor_answers, donor_grids = capture(
        donor, clips["validation"], answers=True
    )
    del donor
    print("Capturing 4B development order contrasts and freezing the map.", flush=True)
    recipient = Model(donor_gap.RECIPIENT)
    recipient_fit, _, recipient_fit_grids = capture(recipient, clips["development"])
    shared_grid = donor_spec == donor_gap.DONOR
    for donor_grid, recipient_grid in zip(donor_fit_grids, recipient_fit_grids, strict=True):
        require_matching_frames(donor_grid, recipient_grid, shared_grid)
    factors = mapping.fit(donor_fit, recipient_fit)
    patch = folder / "map.npz"
    np.savez(
        patch,
        donor_mean=factors[0],
        recipient_mean=factors[1],
        donor_centered=factors[2],
        dual=factors[3],
    )
    output = folder / "transfer.jsonl"
    with output.open("x") as log:
        model, revision = donor_gap.RECIPIENT
        donor_name, donor_revision = donor_spec
        inventory = frozen["inventories"]["validation"]
        print(
            json.dumps(
                {
                    "kind": "start",
                    "schema": 3,
                    "mode": "held_out",
                    "model": model,
                    "revision": revision,
                    "donor": donor_name,
                    "donor_revision": donor_revision,
                    "device": torch.cuda.get_device_name(),
                    "prompt": PROMPT,
                    "labels": LABELS,
                    "target": "pickup",
                    "arms": ARMS,
                    "clips": len(inventory),
                    "inventory": inventory,
                    "checked_manifests": [file_hash(prior)],
                    "patch_sha256": file_hash(patch),
                    "protocol_sha256": file_hash(protocol_path),
                }
            ),
            file=log,
        )
    score(
        recipient,
        clips["validation"],
        donor_test,
        factors,
        donor_answers,
        donor_grids,
        output,
        mapping.NORM_TOLERANCE,
        shared_grid=shared_grid,
    )
    evidence = read(output)
    report = evaluate([evidence], diagnostic_norm_tolerance=mapping.NORM_TOLERANCE)
    result = report["runs"][0]
    correct = {
        arm: evidence.pred[arm] == evidence.y for arm in ("clean", "donor", "patched")
    }
    pickup_misses = (evidence.y == evidence.target) & ~correct["clean"]
    donor_pickups = pickup_misses & correct["donor"]
    report["donor_correct_pickups"] = {
        "eligible": int(donor_pickups.sum()),
        "rescued": int((donor_pickups & correct["patched"]).sum()),
        "rescued_by_control": {
            arm: int((donor_pickups & (evidence.pred[arm] == evidence.target)).sum())
            for arm in result["causality"]["controls"]
        },
    }
    report["transfer_finding"] = finding(result, plan, report["donor_correct_pickups"])
    write_json(folder / "evaluation.json", report)
    print(
        json.dumps(
            {
                "clean_comparison": result["capability"]["versus"]["clean"],
                "donor_controls": result["causality"],
                "transfer_finding": report["transfer_finding"],
                "donor_correct_pickups": report["donor_correct_pickups"],
                "release_decision": report["decision"],
            },
            indent=2,
        )
    )
    signal.alarm(0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--donor", choices=donor_gap.DONORS, default="qwen")
    args = parser.parse_args()
    runs = Path(__file__).with_name("runs")
    runs.mkdir(exist_ok=True)
    try:
        with (runs / ".experiment.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(args.plan.resolve(), args.output.resolve(), donor_gap.DONORS[args.donor])
    except BlockingIOError:
        parser.error("Another Eidos experiment owns the Spark worker")


if __name__ == "__main__":
    main()
