"""Run all seven event-order investigation stages in a frozen local workspace."""

import argparse
import fcntl
import gc
import json
from pathlib import Path

import numpy as np
import torch
import transformers

import donor_gap
import transfer_math
from recording_plan import write_json
from video_baseline import file_hash

from .data import COUNTS, make_manifest, timing_targets, truth, videos, write_previews
from .maps import fit_all, ridge
from .model import SITES, OrderModel

SPECS = {"qwen": donor_gap.DONOR, "internvl": donor_gap.INTERNVL}
SEEDS = transfer_math.SEEDS
GAIN = 0.5
STAGES = ("prepare", "capture", "readout", "native", "alignment", "validation", "test")


def archive(path, **arrays):
    temp = path.with_suffix(".tmp")
    with temp.open("wb") as file:
        np.savez(file, **arrays)
    temp.replace(path)


def read_archive(path):
    with np.load(path, allow_pickle=False) as file:
        return dict(file.items())


def cached(root, name, operation):
    path = root / (name + ".npz")
    if path.exists():
        return read_archive(path)
    value = operation()
    archive(path, **value)
    return value


def release():
    gc.collect()
    torch.cuda.empty_cache()


def capture(model, scenes):
    margins, vectors, token_positions = [], [], []
    for i, scene in enumerate(scenes):
        pair = videos(scene)
        for layout in range(2):
            previous = None
            for frames in pair:
                inputs, positions, grid = model.prepare_order(frames, scene, layout)
                identity = (inputs["input_ids"][0].tolist(), positions, grid)
                if previous is not None and identity != previous:
                    raise ValueError("Only video frame content may differ within an order pair")
                previous = identity
                margin, activations, _ = model.score(inputs, positions, capture=True)
                margins.append(margin)
                vectors.append(activations)
                token_positions.append([positions["question"], positions["prompt"]])
        if (i+1) % 16 == 0 or i+1 == len(scenes):
            print(f"Captured {i+1}/{len(scenes)} scenes", flush=True)
    vectors = np.stack(vectors)
    if not np.isfinite(vectors).all():
        raise RuntimeError("Captured activations contain nonfinite values")
    return {"margins": np.asarray(margins), "activations": vectors,
            "positions": np.asarray(token_positions)}


def labels(scenes):
    return np.asarray([truth(scene, order, layout) for scene in scenes
                       for layout in range(2) for order in range(2)])


def answer(margin):
    return np.where(margin > 0, 0, np.where(margin < 0, 1, -1))


def directions(scenes):
    # Positive margins support A. A and B are counterbalanced in every scene.
    return 1 - 2*labels(scenes)


def order_labels(scenes):
    return np.asarray([timing_targets(scene, order) for scene in scenes
                       for _ in range(2) for order in range(2)], dtype=np.float32)


def summarize_clean(data, scenes):
    got = answer(data["margins"]) == labels(scenes)
    return dict(correct=int(got.sum()), n=len(got),
                both_orders_correct=int(got.reshape(-1, 2).all(1).sum()),
                order_pairs=len(got)//2)


def readout(fit, validation, fit_scenes, val_scenes):
    target = directions(fit_scenes)
    expected = directions(val_scenes)
    scores = []
    for slot in range(len(SITES)):
        x, y = fit["activations"][:, slot], validation["activations"][:, slot]
        if np.linalg.norm(x-x.mean(0)) == 0:
            scores.append(0.0)
            continue
        scores.append(float(np.mean(ridge(x, target[:, None])(y).ravel() * expected > 0)))
    return scores


def apply(model, scenes, baseline, edits, checkpoint):
    """Score a fixed set of edits, plus directions matched to delivered size."""
    outcomes = {name: [] for name in edits}
    for name, (_, _, controls) in edits.items():
        for control in controls:
            outcomes[f"{name}/{control}"] = []
    journal = {name: [] for name in outcomes}
    checkpoint.mkdir(exist_ok=True)
    for scene_index, scene in enumerate(scenes):
        path = checkpoint / (scene["id"] + ".json")
        start = scene_index * 4
        if path.exists():
            saved = json.loads(path.read_text())
            for name in outcomes:
                outcomes[name].extend(saved["outcomes"][name])
                journal[name].extend(saved["delivery"][name])
            continue
        pair = videos(scene)
        for layout in range(2):
            for order, frames in enumerate(pair):
                i = 4*scene_index + 2*layout + order
                inputs, pos, _ = model.prepare_order(frames, scene, layout)
                # This checks that restoring a run reproduces its exact baseline.
                margin, _, _ = model.score(inputs, pos)
                if abs(margin - baseline["margins"][i]) > 1e-3:
                    raise RuntimeError(f"Clean answer margins changed at {scene['id']} layout={layout} order={order}")
                for name, (site, values, controls) in edits.items():
                    delta = values[i].astype(np.float32)
                    margin, _, primary = model.score(inputs, pos, site=site, delta=delta)
                    outcomes[name].append(margin)
                    journal[name].append(primary)
                    for control, rows in controls.items():
                        key = f"{name}/{control}"
                        norm = primary["norm"]
                        if norm == 0:
                            outcomes[key].append(margin)
                            journal[key].append(primary)
                            continue
                        vector = rows[i]
                        if not np.linalg.norm(vector):
                            outcomes[key].append(float(baseline["margins"][i]))
                            journal[key].append(dict(norm=0.0, requested_norm=norm,
                                                     relative_error=1.0, norm_matched=False))
                            continue
                        vector = transfer_math.rescale(vector, norm)
                        value, _, evidence = model.score(inputs, pos, site=site, delta=vector)
                        if abs(evidence["norm"]/norm - 1) > transfer_math.NORM_TOLERANCE:
                            # Bias introduced by activation dtype can be compensated once.
                            if evidence["norm"]:
                                vector = transfer_math.rescale(vector, norm**2 / evidence["norm"])
                                value, _, evidence = model.score(inputs, pos, site=site, delta=vector)
                        evidence["norm_matched"] = (
                            abs(evidence["norm"]/norm - 1) <= transfer_math.NORM_TOLERANCE
                        )
                        outcomes[key].append(value)
                        journal[key].append(evidence)
        write_json(path, {
            "outcomes": {k: v[start:] for k, v in outcomes.items()},
            "delivery": {k: v[start:] for k, v in journal.items()},
        })
        print(f"Scored {scene_index+1}/{len(scenes)} scenes", flush=True)
    return {name: np.array(values) for name, values in outcomes.items()}, journal


def seeded_random(shape, i, seed):
    return np.random.default_rng(np.random.SeedSequence([seed, i])).standard_normal(
        shape, dtype=np.float32
    )


def random_controls(values):
    return {f"random_{seed}": np.stack([seeded_random(v.shape, i, seed)
                                       for i, v in enumerate(values)]) for seed in SEEDS}


def bootstrap(values):
    values = np.asarray(values, dtype=float).reshape(-1, 4).mean(1)
    ids = np.random.default_rng(1729).integers(
        len(values), size=(5000, len(values))
    )
    return np.quantile(values[ids].mean(1), [0.025, 0.975]).tolist()


def summarize(scenes, baseline, outcomes, journal, donor=None):
    reference = labels(scenes)
    clean = answer(baseline["margins"]) == reference
    score = {}
    for name, margin in outcomes.items():
        edit = answer(margin)
        correct = edit == reference
        # A causal swap intentionally supplies the opposite event order.
        intended = edit == (1-reference)
        gain = correct.astype(int) - clean
        relevant = journal[name]
        score[name] = dict(
            correct=int(correct.sum()), rescued=int((correct & ~clean).sum()),
            lost=int((~correct & clean).sum()), net=int(gain.sum()),
            accuracy_gain_95=bootstrap(gain),
            intended=int(intended.sum()), clean_correct_flips=int((intended & clean).sum()),
            intended_pairs=int(intended.reshape(-1, 2).all(1).sum()),
            intended_margin=float(np.mean(margin * -directions(scenes))),
            max_delivery_error=max(row["relative_error"] for row in relevant),
            unmatched_norm=sum(not row.get("norm_matched", True) for row in relevant),
            n=len(margin),
        )
        if donor is not None and name.split("/")[1] == "rescue":
            eligible = ~clean & (answer(donor["margins"]) == reference)
            score[name]["donor_correct_misses"] = int(eligible.sum())
            score[name]["donor_correct_misses_rescued"] = int((correct & eligible).sum())
    return score


def native(model, scenes, baseline, checkpoint, *, picked=None):
    edits = {}
    for slot in (range(len(SITES)) if picked is None else (picked,)):
        values = baseline["activations"][:, slot]
        delta = values[np.arange(len(values)) ^ 1] - values
        edits[f"site{slot}"] = SITES[slot], delta, random_controls(delta)
    outcomes, journal = apply(model, scenes, baseline, edits, checkpoint)
    return summarize(scenes, baseline, outcomes, journal), outcomes, journal


def select_site(results):
    def advantage(slot):
        name = f"site{slot}"
        arm = results[name]
        controls = [results[f"{name}/random_{seed}"] for seed in SEEDS]
        if any(r["unmatched_norm"] for r in controls):
            return 0, 0, -np.inf
        return (
            arm["clean_correct_flips"] - max(r["clean_correct_flips"] for r in controls),
            arm["intended_pairs"],
            arm["intended_margin"]-max(r["intended_margin"] for r in controls),
        )
    passing = [slot for slot in range(len(SITES)) if native_pass(results, slot)]
    return max(passing or range(len(SITES)), key=advantage)


def native_pass(results, slot):
    name = f"site{slot}"
    arm = results[name]
    controls = [results[f"{name}/random_{seed}"] for seed in SEEDS]
    return (
        arm["intended_pairs"] > 0
        and arm["max_delivery_error"] <= transfer_math.NORM_TOLERANCE
        and all(
            arm["clean_correct_flips"] > row["clean_correct_flips"]
            and arm["intended_margin"] > row["intended_margin"] and not row["unmatched_norm"]
            for row in controls
        )
    )


def contrasts(predicted, swap):
    opposite = predicted[np.arange(len(predicted)) ^ 1]
    return (opposite - predicted if swap else predicted - opposite).astype(np.float32)


def wrong_clip(delta, preference, seed):
    n = len(delta)//4
    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    lookup = np.empty_like(order)
    lookup[order] = np.roll(order, 1)
    # Keep the donor's answer preference fixed while changing scene content.
    canonical = delta * preference[:, None]
    return canonical.reshape(n, 4, -1)[lookup].reshape(delta.shape) * preference[:, None]


def different_donor_rows(preference, seed):
    """Pick another scene, preferring a donor that votes for the same answer."""
    rng = np.random.default_rng(seed)
    indices = np.arange(len(preference))
    result = []
    for i, sign in enumerate(preference):
        other = indices // 4 != i // 4
        same = indices[other & (preference == sign)]
        result.append(rng.choice(same if len(same) else indices[other]))
    return np.asarray(result)


def transfer_edits(maps, x, donor_margins, recipient_rows, y_fit, fit_scenes,
                   recipient_site, choices):
    # Train the shared answer direction on fit labels alone. During evaluation
    # the sign comes from the donor's choice for this clip, never the test label.
    average = (contrasts(y_fit, False) * directions(fit_scenes)[:, None]).mean(0)
    preference = np.where(donor_margins > 0, 1.0, -1.0).astype(np.float32)
    other_rows = {seed: different_donor_rows(preference, seed) for seed in SEEDS}
    edits = {}
    for name, gain, mode in choices:
        predicted = maps[name](x)
        if mode == "swap":
            value = contrasts(predicted, True) * gain
            wrong = {seed: wrong_clip(value, preference, seed) for seed in SEEDS}
        else:
            # Rescue sees only the donor activation for the actual input video.
            value = (predicted - recipient_rows) * gain
            wrong = {seed: predicted[indices] - recipient_rows
                     for seed, indices in other_rows.items()}
        shared = preference[:, None] * average * (-1 if mode == "swap" else 1)
        edits[f"{name}@{gain:g}/{mode}"] = SITES[recipient_site], value, {
            "shared_answer": shared,
            **{f"wrong_clip_{seed}": rows for seed, rows in wrong.items()},
            **random_controls(value),
        }
    return edits


def selection(summary, names, mode):
    def rank(name):
        arm = summary[name]
        related = [r for other, r in summary.items() if other.startswith(name + "/")]
        valid = (not any(x["unmatched_norm"] for x in related)
                 and arm["max_delivery_error"] <= transfer_math.NORM_TOLERANCE)
        if mode == "swap":
            metric = "clean_correct_flips"
            return valid, arm[metric] - max(r[metric] for r in related), arm["intended_margin"]
        return valid, arm["net"] - max(0, *(r["net"] for r in related)), arm["net"]
    return max(names, key=rank)


def test_evidence(scenes, baseline, outcomes, selected):
    ref = labels(scenes)
    result = {}
    for arm in selected:
        same_order = arm.endswith("/rescue")
        target = ref if same_order else 1-ref
        eligible = np.ones(len(ref), dtype=bool) if same_order else answer(baseline["margins"]) == ref
        effect = (answer(outcomes[arm]) == target) & eligible
        compare = {"clean": baseline["margins"]}
        for key, values in outcomes.items():
            if key != arm and (key.startswith(arm + "/") or
                               (key.count("/") == 1 and key.endswith("/" + arm.split("/")[-1]))):
                compare[key] = values
        result[arm] = {k: bootstrap(effect.astype(int) -
                                    ((answer(v) == target) & eligible))
                       for k, v in compare.items()}
    return result


def run(root, through):
    manifest = root / "manifest.json"
    scenes = json.loads(manifest.read_text())
    groups = {name: [s for s in scenes if s["split"] == name] for name in COUNTS}
    data = {}
    for role, spec in SPECS.items():
        model = None
        for split in ("fit", "validation"):
            def take():
                nonlocal model
                if model is None:
                    print(f"Loading {spec[0]}", flush=True)
                    model = OrderModel(spec)
                return capture(model, groups[split])
            data[role, split] = cached(root, f"{role}-{split}", take)
        if model is not None:
            del model
            release()

    if through == "capture":
        return
    fit_scene, val_scene = groups["fit"], groups["validation"]
    donor_fit, donor_val = data["qwen", "fit"], data["qwen", "validation"]
    small_fit, small_val = data["internvl", "fit"], data["internvl", "validation"]
    probes = {r: readout(data[r, "fit"], data[r, "validation"], fit_scene, val_scene) for r in SPECS}
    donor_site = int(np.argmax(probes["qwen"]))
    write_json(root / "readout.json", {
        "sites": SITES, "validation_probe_accuracy": probes, "chosen_donor": donor_site,
        "clean": {r: summarize_clean(data[r, "validation"], val_scene) for r in SPECS},
    })
    if through == "readout":
        return
    native_path = root / "native-validation.json"
    if native_path.exists():
        raw = json.loads(native_path.read_text())
        native_summary, recipient_site = raw["results"], raw["chosen_recipient"]
    else:
        recipient = OrderModel(SPECS["internvl"])
        native_summary, outcomes, journal = native(
            recipient, val_scene, small_val, root / "native-val-scenes"
        )
        recipient_site = select_site(native_summary)
        write_json(root / "native-validation.json", {
            "chosen_recipient": recipient_site, "results": native_summary,
            "outcomes": {k: v.tolist() for k, v in outcomes.items()}, "delivery": journal,
        })
        del recipient
        release()

    if through == "native":
        return
    x, xv = (d["activations"][:, donor_site] for d in (donor_fit, donor_val))
    y, yv = (d["activations"][:, recipient_site] for d in (small_fit, small_val))
    maps, alignment = fit_all(x, y, order_labels(fit_scene), xv, yv, order_labels(val_scene))
    write_json(root / "alignment-validation.json", alignment)
    if through == "alignment":
        return
    if probes["qwen"][donor_site] <= 0.5 or not native_pass(native_summary, recipient_site):
        if through == "test":
            write_json(root / "result.json", {"status": "inconclusive_native_or_donor_signal",
                       "donor_site": SITES[donor_site], "recipient_site": SITES[recipient_site]})
        print("Stopped before transfer evaluation. See readout.json and native-validation.json.")
        return

    validation_path = root / "transfer-validation.json"
    retrieval = alignment["validation_retrieval"]
    finalists = ["procrustes", "ridge", "paired_nonlinear", "paired_pullback"]
    for prefix in ("euclidean_", "pullback_"):
        finalists.append(max((name for name in maps if name.startswith(prefix)), key=retrieval.get))
    validation_choices = [(name, GAIN, mode) for name in finalists for mode in ("swap", "rescue")]
    if validation_path.exists():
        validated = json.loads(validation_path.read_text())
        selected = validated["selected"]
        test_choices = [tuple(choice) for choice in validated["test_choices"]]
    else:
        recipient = OrderModel(SPECS["internvl"])
        edits = transfer_edits(maps, xv, donor_val["margins"], yv, y, fit_scene,
                               recipient_site, validation_choices)
        outcomes, journal = apply(
            recipient, val_scene, small_val, edits, root / "transfer-val-scenes"
        )
        summary = summarize(val_scene, small_val, outcomes, journal, donor_val)
        selected = [selection(summary, [k for k in edits if k.endswith("/"+mode)], mode)
                    for mode in ("swap", "rescue")]
        test_choices = [
            choice for choice in validation_choices
            if f"{choice[0]}@{choice[1]:g}/{choice[2]}" in selected
            or choice[0] in ("procrustes", "ridge")
        ]
        write_json(validation_path, {
            "selected": selected, "test_choices": test_choices, "results": summary,
            "outcomes": {k: v.tolist() for k, v in outcomes.items()}, "delivery": journal,
        })
        del recipient
        release()

    if through == "validation":
        return
    test_scene = groups["test"]

    def capture_donor_test():
        model = OrderModel(SPECS["qwen"])
        return capture(model, test_scene)

    donor_test = cached(root, "qwen-test", capture_donor_test)
    release()
    recipient = OrderModel(SPECS["internvl"])
    small_test = cached(root, "internvl-test", lambda: capture(recipient, test_scene))
    xt = donor_test["activations"][:, donor_site]
    edits = transfer_edits(maps, xt, donor_test["margins"],
                           small_test["activations"][:, recipient_site], y, fit_scene,
                           recipient_site, test_choices)
    outcomes, journal = apply(recipient, test_scene, small_test, edits, root / "transfer-test-scenes")
    summary = summarize(test_scene, small_test, outcomes, journal, donor_test)
    intervals = test_evidence(test_scene, small_test, outcomes, selected)
    findings = {}
    for name, bounds in intervals.items():
        controls = [summary[k] for k in summary if k.startswith(name + "/")]
        valid = all(not row["unmatched_norm"] for row in controls)
        valid &= summary[name]["max_delivery_error"] <= transfer_math.NORM_TOLERANCE
        findings[name] = {
            "delivery_valid": valid, "versus_clean_and_controls_95": bounds,
            "positive_vs_clean_and_all_controls": valid and all(v[0] > 0 for v in bounds.values()),
        }
    native_summary, native_outcomes, native_journal = native(
        recipient, test_scene, small_test, root / "native-test-scenes", picked=recipient_site
    )
    native_supported = native_pass(native_summary, recipient_site)
    for name, finding in findings.items():
        finding["supported"] = finding["positive_vs_clean_and_all_controls"] and (
            not name.endswith("/swap") or native_supported
        )
    write_json(root / "result.json", {
        "status": "complete", "sites": {"donor": SITES[donor_site], "recipient": SITES[recipient_site]},
        "clean": {"qwen": summarize_clean(donor_test, test_scene),
                  "internvl": summarize_clean(small_test, test_scene)},
        "native": native_summary, "native_supported": native_supported,
        "selected": selected, "results": summary, "selected_evidence": findings,
        "baseline": {"qwen": donor_test["margins"].tolist(),
                     "internvl": small_test["margins"].tolist()}, "truth": labels(test_scene).tolist(),
        "native_outcomes": {k: v.tolist() for k, v in native_outcomes.items()},
        "native_delivery": native_journal,
        "outcomes": {k: v.tolist() for k, v in outcomes.items()}, "delivery": journal,
    })
    print(f"Completed. Report: {root / 'result.json'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--prepare", action="store_true", help="Generate dataset manifest and MP4 previews")
    parser.add_argument("--through", choices=STAGES, default="test",
                        help="Run through this stage, reusing completed artifacts")
    args = parser.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = root / "manifest.json"
        if not manifest.exists():
            make_manifest(root)
        if args.prepare or args.through == "prepare":
            write_previews(root, json.loads(manifest.read_text())[0])
            print(f"Manifest and previews: {root}", flush=True)
            return
        import ot
        if not torch.cuda.is_available():
            raise SystemExit("The model run requires a GPU.")
        torch.set_num_threads(4)
        source = Path(__file__).resolve().parent
        protocol = dict(models={k: list(v) for k, v in SPECS.items()},
                        manifest_sha256=file_hash(manifest),
                        source={p.name: file_hash(p) for p in
                                (*source.glob("*.py"), *(source.parent / p for p in
                                  ("parcel_transfer.py", "video_baseline.py", "transfer_math.py")))},
                        versions=dict(torch=torch.__version__, transformers=transformers.__version__,
                                      numpy=np.__version__, pot=ot.__version__),
                        device=torch.cuda.get_device_name())
        path = root / "protocol.json"
        if path.exists() and json.loads(path.read_text()) != protocol:
            raise SystemExit("This run directory is bound to a different protocol. Use a new directory.")
        write_json(path, protocol)
        if (root / "result.json").exists():
            print(f"Existing report: {root / 'result.json'}", flush=True)
        else:
            run(root, args.through)


if __name__ == "__main__":
    main()
