"""Export the small per-clip numbers the reports need from the activation captures.

The captures (about 160 MB of NumPy archives) are not redistributed. This writes
results/video_event_order/validation-derived.json with the validation answer margins
of both models and InternVL's per-site state sizes, so the recount can run from
repository files alone.

Run from experiments/video_event_order, next to the run directory:
  python analysis/export_derived.py --run-dir runs/event-order-02
"""
import argparse
import json
from pathlib import Path

import numpy as np

SITES = [[block, kind] for block in (8, 17, 26, 34) for kind in ("question", "prompt")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default="runs/event-order-02")
    parser.add_argument("--out", default="../../results/video_event_order/validation-derived.json")
    args = parser.parse_args()
    run = Path(args.run_dir)
    qwen = np.load(run / "qwen-validation.npz")
    internvl = np.load(run / "internvl-validation.npz")
    states = internvl["activations"].astype(np.float64)
    assert states.shape[:2] == (96, len(SITES)), states.shape
    twin = np.arange(len(states)) ^ 1  # clips are stored as (layout, order) pairs, the twin is the other order
    out = dict(
        sites=SITES,
        qwen_margins=qwen["margins"].astype(float).tolist(),
        internvl_margins=internvl["margins"].astype(float).tolist(),
        internvl_state_norm=np.linalg.norm(states, axis=2).tolist(),
        internvl_twin_delta_norm=np.linalg.norm(states[twin] - states, axis=2).tolist(),
    )
    Path(args.out).write_text(json.dumps(out) + "\n")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
