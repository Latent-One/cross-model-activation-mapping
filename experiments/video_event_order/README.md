# Video event order: Qwen3-VL-8B and InternVL3.5-8B

The code for the [Dec 17](../../reports/2026-12-17-video-event-order-swaps.md) and [Dec 18](../../reports/2026-12-18-video-model-transfer.md) reports. Two video models watch synthetic clips where two objects move one after the other and answer which one moved first. We compare their hidden states, swap InternVL's own states between twin clips, and move Qwen's mapped state into InternVL.

## What is here

- `event_order/`: the experiment, run as a module. `event_order/README.md` lists its stages and is kept as it was at run time.
- `parcel_transfer.py`, `donor_gap.py`, `video_baseline.py`, `video_metrics.py`, `transfer_math.py`, `recording_plan.py`, `evaluations/`: the helpers it imports (model loading, model names, frame settings, the ridge map, run records and statistics).
- `test_event_order.py`: tests that twin clips differ only in order, that the pullback map's gradients are right, and that the nudge never reads the twin clip.
- `analysis/prh_layer_audit.py`: the cross-model match at every site (needs the activation captures).
- `analysis/export_derived.py`: exports the small per-clip numbers the reports need from the captures.
- `analysis/recount.py`: prints every number in both reports from `results/video_event_order` alone.

These are the exact files the run used. The eight files listed under `source` in `results/video_event_order/protocol.json` match their recorded SHA-256 hashes. `analysis/prh_layer_audit.py` had its default paths made relative before publishing, and the other two analysis scripts are new.

## Recount the reports

From the repository root, with NumPy installed:

```bash
python experiments/video_event_order/analysis/recount.py
```

## Run it again

The run used torch 2.11.0+cu130, transformers 5.12.1, numpy 2.5.5 and POT 0.9.6.post1 on one NVIDIA GB10, with the model revisions in `protocol.json`. It also needs OpenCV and SciPy. From this folder:

```bash
python -m event_order runs/event-order-02
```

This generates the clips, captures both models' states, and runs every stage through the held-back test scenes. A run directory is bound to its protocol, so a changed file needs a new directory. The activation captures are not in this repository.
