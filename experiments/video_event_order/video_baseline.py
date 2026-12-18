"""Measure package events from local, constant-frame-rate clips on Spark."""

import argparse
import hashlib
import json
import math
import random
import sys
from pathlib import Path
from time import perf_counter

from video_metrics import ARMS, LABELS, RESAMPLES, SEED, report

MODEL = "Qwen/Qwen3-VL-4B-Instruct"
REVISION = "ebb281ec70b05090aa6165b016eac8ec08e71b17"
FRAMES = 16
PROMPT = (
    "A fixed camera shows a drop-off area. Classify the package event. "
    "delivery = a person leaves a parcel in the area. "
    "pickup = a person takes away a parcel that was there. "
    "neither = neither event occurred, including someone passing with a box. "
    "Reply with exactly one word: delivery, pickup, or neither."
)


def file_hash(path):
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def inventory(root, require_groups=False):
    manifest = root / "manifest.json"
    entries = json.loads(manifest.read_text()) if manifest.exists() else []
    records = {r["path"]: r for r in entries}
    if len(records) != len(entries):
        raise ValueError("Repeated path in manifest")
    if require_groups and not records:
        raise ValueError(f"Held-out evaluation needs camera and source IDs in {manifest}")
    clips = []
    seen = {}
    for label in LABELS:
        paths = sorted((root / label).glob("*.mp4"))
        if not paths:
            raise ValueError(f"Add at least one labeled .mp4 to {root / label}")
        for path in paths:
            digest = file_hash(path)
            if digest in seen:
                raise ValueError(f"Duplicate footage: {path} and {seen[digest]}")
            seen[digest] = path
            name = path.relative_to(root).as_posix()
            fields = {"label": label, "sha256": digest}
            if manifest.exists():
                if name not in records:
                    raise ValueError(f"Unlisted clip: {name}")
                entry = records.pop(name)
                if "scene" in entry:
                    if require_groups:
                        raise ValueError("Synthetic scenes cannot enter held-out camera results")
                    fields.update(scene=entry["scene"], event=entry["event"])
                else:
                    for key in ("camera", "source"):
                        value = entry.get(key)
                        if not isinstance(value, str) or not value.strip():
                            raise ValueError(f"Missing {key} ID for {name}")
                        fields[key] = value.strip()
                    for key in ("site", "environment", "lighting", "weather"):
                        if key in entry:
                            if not isinstance(entry[key], str) or not entry[key].strip():
                                raise ValueError(f"Missing {key} for {name}")
                            fields[key] = entry[key].strip()
            clips.append((path, fields))
    if records or set(root.rglob("*.[mM][pP]4")) != set(seen.values()):
        raise ValueError(f"Unscored video or stale manifest entry under {root}")
    for key in ("site", "environment", "lighting", "weather"):
        if len({key in fields for _, fields in clips})>1:
            raise ValueError(f"Partial {key} annotations under {root}")
    return clips


def dataset(root, prior=()):
    clips = inventory(root, require_groups=bool(prior))
    rows = [fields for _, fields in clips]
    mode = "development"
    if any("scene" in r for r in rows):
        mode = "synthetic"
        expected = sorted([("delivery", "delivery"), ("pickup", "pickup"),
                           ("neither", "pass"), ("neither", "occlusion")])
        for scene in {r.get("scene") for r in rows}:
            events = sorted((r["label"], r.get("event")) for r in rows if r.get("scene") == scene)
            if scene is None or events != expected:
                raise ValueError("Each synthetic scene needs the complete four-event set")
    elif prior:
        mode = "held_out"
        for other in prior:
            old = inventory(other, require_groups=True)
            for key in ("sha256", "source", "camera"):
                if {f[key] for _, f in old} & {r[key] for r in rows}:
                    raise ValueError(f"Overlap with {other} by {key}")
    random.Random(SEED).shuffle(clips)
    return mode, clips


def sample(path):
    import cv2
    import numpy as np

    reader = cv2.VideoCapture(str(path))
    try:
        count = int(reader.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = reader.get(cv2.CAP_PROP_FPS)
        if count < FRAMES or not math.isfinite(fps) or fps <= 0:
            raise ValueError(f"Need {FRAMES}+ readable frames and a frame rate: {path}")
        # Rounding keeps the selected source frames identical for a reversed clip.
        indices = np.linspace(0, count - 1, FRAMES).round().astype(int).tolist()
        frames = []
        for i in range(count):
            if not reader.grab():
                raise ValueError(f"Cannot decode frame {i} in {path}")
            timestamp = reader.get(cv2.CAP_PROP_POS_MSEC) * fps / 1000
            if i == 0:
                offset = timestamp
            if not math.isfinite(timestamp) or abs(timestamp - offset - i) > 0.1:
                raise ValueError(f"Missing or irregular timestamp at frame {i} in {path}")
            if i == indices[len(frames)]:
                ok, frame = reader.retrieve()
                if not ok:
                    raise ValueError(f"Cannot read frame {i} in {path}")
                frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if reader.grab():
            raise ValueError(f"More frames than declared: {path}")
        return np.stack(frames), dict(total_num_frames=count, fps=fps, frames_indices=indices)
    finally:
        reader.release()


def variants(frames, metadata, digest):
    # Keep the timestamps monotone, permuting only the interior image content.
    last = len(frames) - 1
    middle = list(range(1, last))
    random.Random(SEED + int(digest, 16)).shuffle(middle)
    if 1 < len(middle) and len(frames) < FRAMES and middle == list(range(1, last)):
        middle = middle[1:] + middle[:1]
    positions = {"full": list(range(len(frames))), "endpoints": [0, last],
                 "shuffled": [0, *middle, last]}
    for arm, order in positions.items():
        source = [metadata["frames_indices"][i] for i in order]
        slots = dict(metadata, frames_indices=sorted(source))
        yield arm, (frames if arm == "full" else frames[order]), slots, source


def prepare(processor, prompt, frames, metadata):
    # Qwen's pixel budget covers the entire video. Scale it with frame count.
    size = {k: getattr(processor.video_processor.size, k) * len(frames) // FRAMES
            for k in ("shortest_edge", "longest_edge")}
    inputs = processor(text=[prompt], videos=[frames], video_metadata=[metadata],
                       videos_kwargs={"size": size}, do_sample_frames=False, return_tensors="pt")
    grid = inputs["video_grid_thw"][0].tolist()
    if grid[0] * processor.video_processor.temporal_patch_size != len(frames):
        raise ValueError("Unexpected processor frame count")
    return inputs, grid


def classify(raw):
    label = raw.strip().lower().removesuffix(".")
    return label if label in LABELS else "invalid"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clips", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--frozen-inventory", type=Path)
    parser.add_argument("--full-only", action="store_true",
                        help="Run only chronological frames for a matched model comparison")
    parser.add_argument("--held-out-against", type=Path, action="append", default=[],
                        help="Check camera, source and file disjointness against each prior split")
    args = parser.parse_args()
    arms = ("full",) if args.full_only else ARMS
    mode, clips = dataset(args.clips, args.held_out_against)
    if args.frozen_inventory:
        frozen = json.loads(args.frozen_inventory.read_bytes())
        observed = [fields for _, fields in clips]
        if observed != frozen:
            raise ValueError("Recording inventory differs from the preflight snapshot")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", buffering=1) as log:
        import cv2
        import numpy as np
        import torch
        import transformers
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

        def record(**fields):
            print(json.dumps(fields, allow_nan=False), file=log)

        source = Path(__file__)
        record(kind="start", schema=2, model=args.model, revision=args.revision, prompt=PROMPT,
               mode=mode, seed=SEED, bootstrap_draws=RESAMPLES, arms=arms,
               scripts={str(p.relative_to(source.parent)): file_hash(p) for p in (
                   source, source.with_name("video_metrics.py"),
                   *sorted((source.parent/"evaluations").glob("*.py")))},
               checked_manifests=[file_hash(p / "manifest.json") for p in args.held_out_against],
               inventory=[fields for _, fields in clips], device=torch.cuda.get_device_name(),
               frames=FRAMES, clips=len(clips), torch=torch.__version__, python=sys.version,
               transformers=transformers.__version__, opencv=cv2.__version__, numpy=np.__version__,
               cuda=torch.version.cuda, dtype="bfloat16", max_new_tokens=8, do_sample=False)
        start = perf_counter()
        processor = AutoProcessor.from_pretrained(args.model, revision=args.revision, local_files_only=True)
        model = Qwen3VLForConditionalGeneration.from_pretrained(
            args.model, revision=args.revision, dtype=torch.bfloat16, device_map="cuda", local_files_only=True
        ).eval()
        torch.cuda.synchronize()
        record(kind="loaded", seconds=perf_counter() - start)
        prompt = processor.apply_chat_template(
            [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": PROMPT}]}],
            tokenize=False, add_generation_prompt=True,
        )

        @torch.inference_mode()
        def predict(frames, metadata):
            torch.cuda.reset_peak_memory_stats()
            start = perf_counter()
            inputs, grid = prepare(processor, prompt, frames, metadata)
            inputs = inputs.to("cuda")
            output = model.generate(**inputs, max_new_tokens=8, do_sample=False)
            tokens = output[0, inputs["input_ids"].shape[1]:].tolist()
            raw = processor.decode(tokens, skip_special_tokens=True)
            torch.cuda.synchronize()
            return dict(raw=raw, prediction=classify(raw), seconds=perf_counter() - start,
                        grid=grid, input_tokens=inputs["input_ids"].shape[1],
                        output_tokens=len(tokens), peak_allocated_bytes=torch.cuda.max_memory_allocated())

        rows = []
        for index, (path, fields) in enumerate(clips):
            if file_hash(path) != fields["sha256"]:
                raise ValueError(f"Clip changed during the run: {path}")
            start = perf_counter()
            frames, metadata = sample(path)
            row = dict(fields, metadata=metadata, decode_seconds=perf_counter() - start)
            if args.full_only:
                inputs = {"full": (frames, metadata, metadata["frames_indices"])}
            else:
                inputs = {a: (f, m, s) for a, f, m, s in variants(frames, metadata, fields["sha256"])}
            offset = index % len(arms)
            row["order"] = arms[offset:] + arms[:offset]
            for arm in row["order"]:
                images, slots, indices = inputs[arm]
                row[arm] = dict(predict(images, slots), source_indices=indices,
                                timestamp_indices=slots["frames_indices"])
            if len({tuple(row[a]["grid"][1:]) for a in arms}) != 1:
                raise ValueError("Unmatched spatial resolution across inputs")
            record(kind="clip", **row)
            rows.append(row)
        scores = report(rows, mode, arms=arms)
        record(kind="complete", **scores)
        print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
