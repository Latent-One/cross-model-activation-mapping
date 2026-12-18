"""Recount every number in the Dec 17 and Dec 18 video reports from the frozen result files.

Reads only results/video_event_order/*.json (NumPy needed, no GPU, no model weights).
Run from the repository root:
  python experiments/video_event_order/analysis/recount.py
"""
import json
from pathlib import Path

import numpy as np

RES = Path(__file__).resolve().parents[3] / "results" / "video_event_order"
load = lambda name: json.loads((RES / name).read_text())
SITE = {(8, "question"): 0, (8, "prompt"): 1, (17, "question"): 2, (17, "prompt"): 3,
        (26, "question"): 4, (26, "prompt"): 5, (34, "question"): 6, (34, "prompt"): 7}
PROMPT = [(f"after layer {b + 1}", SITE[(b, "prompt")]) for b in (8, 17, 26, 34)]


def answer(m):
    """0 = A, 1 = B, -1 = exact tie (counts as wrong), as in event_order/__main__.py."""
    m = np.asarray(m, dtype=float)
    return np.where(m > 0, 0, np.where(m < 0, 1, -1))


def labels(scenes):
    """Right answer per clip: clips run layout-major, order-minor (event_order.data.truth)."""
    return np.array([s["foreground_first"] ^ order ^ layout for s in scenes for layout in range(2) for order in range(2)])


manifest = load("manifest.json")
split = {k: [s for s in manifest if s["split"] == k] for k in ("fit", "validation", "test")}
print({k: len(v) for k, v in split.items()}, "scenes; 4 clips each")

# ---------- Dec 17: validation split, native swaps and the cross-model match ----------
derived = load("validation-derived.json")
vt = labels(split["validation"])
iv_ok = answer(derived["internvl_margins"]) == vt
qw_ok = answer(derived["qwen_margins"]) == vt
pairs = iv_ok.reshape(-1, 2).all(1)
both = np.repeat(pairs, 2)
print(f"\n[Dec 17] validation: {len(vt)} clips. InternVL right {iv_ok.sum()}, Qwen right {qw_ok.sum()}. "
      f"InternVL got both twins right on {pairs.sum()} of {len(pairs)} pairs = {both.sum()} clips")
native = load("native-validation.json")["outcomes"]
state = np.array(derived["internvl_state_norm"])
delta = np.array(derived["internvl_twin_delta_norm"])
for name, slot in PROMPT:
    changed = ((answer(native[f"site{slot}"]) == 1 - vt) & both).sum()
    q = SITE[(int(name.split()[-1]) - 1, "question")]
    q_changed = ((answer(native[f"site{q}"]) == 1 - vt) & both).sum()
    rnd = [int(((answer(native[f"site{slot}/random_{s}"]) == 1 - vt) & both).sum()) for s in (101, 211)]
    size = 100 * (delta[:, slot] / state[:, slot]).mean()
    print(f"  {name}: own twin state swapped in at the last prompt token changed {changed} of {both.sum()} answers "
          f"(question mark: {q_changed}; random same-size edits: {rnd}); swap size {size:.1f}% of the state")
audit = load("prh_layer_audit.json")["sites"]
for name, slot in PROMPT:
    a = audit[slot]["cross_model_alignment"]
    assert (audit[slot]["block"], audit[slot]["position"]) == (int(name.split()[-1]) - 1, "prompt")
    print(f"  {name}: Qwen -> InternVL map picked the same clip over its twin on "
          f"{a['order_proj_nuisance_stripped']['within_scene_clip_2way_of_96']} of 96 "
          f"(raw states {a['raw']['within_scene_clip_2way_of_96']})")

# ---------- Dec 18: Qwen's mapped state moved into InternVL ----------
result = load("result.json")
assert result["status"] == "complete"
truth = np.array(result["truth"])
assert (labels(split["test"]) == truth).all(), "result.json truth differs from the manifest"
print(f"\n[Dec 18] map from Qwen {result['sites']['donor']} to InternVL {result['sites']['recipient']} "
      f"(zero-based block, token); fit on {4 * len(split['fit'])} clips; chosen on validation: {result['selected']}")
ARM = "procrustes@0.5/rescue"
ROWS = [("same clip's state (rotation map)", ARM), ("letter only", ARM + "/shared_answer"),
        ("another scene, seed 101", ARM + "/wrong_clip_101"), ("another scene, seed 211", ARM + "/wrong_clip_211"),
        ("random, seed 101", ARM + "/random_101"), ("random, seed 211", ARM + "/random_211"),
        ("linear map (ridge)", "ridge@0.5/rescue"), ("map chosen by the rule", "pullback_ldd@0.5/rescue")]


def transfer(title, truth, iv, qw, outcomes):
    iv_ok, qw_ok = answer(iv) == truth, answer(qw) == truth
    only_q = ~iv_ok & qw_ok
    print(f"  {title}: {len(truth)} clips. InternVL right {iv_ok.sum()}, Qwen right {qw_ok.sum()}, "
          f"only Qwen right {only_q.sum()}, only InternVL right {(iv_ok & ~qw_ok).sum()}")
    for label, key in ROWS:
        if key not in outcomes:
            continue
        edit = answer(outcomes[key])
        ok = edit == truth
        broke = ~ok & iv_ok
        ties = (broke & (edit == -1)).sum()
        print(f"    {label:34s} fixed {(ok & only_q).sum():2d} of {only_q.sum()}, broke {broke.sum()} of {iv_ok.sum()} "
              f"({(broke & ~qw_ok).sum()} where Qwen was wrong, {ties} exact ties), total right {ok.sum()}")


transfer("test, 48 new scenes", truth, result["baseline"]["internvl"], result["baseline"]["qwen"], result["outcomes"])
transfer("validation, 24 earlier scenes", vt, derived["internvl_margins"], derived["qwen_margins"],
         load("transfer-validation.json")["outcomes"])
sizes = {k: np.array([r["norm"] for r in result["delivery"][k]]) for k in (ARM, ARM + "/shared_answer")}
ratio = sizes[ARM + "/shared_answer"] / sizes[ARM]
print(f"  letter-only edit size / real edit size on test: {ratio.min():.3f} to {ratio.max():.3f}")
t_both = np.repeat((answer(result["baseline"]["internvl"]) == truth).reshape(-1, 2).all(1), 2)
for key in ("site7", "site7/random_101", "site7/random_211"):
    n = ((answer(result["native_outcomes"][key]) == 1 - truth) & t_both).sum()
    print(f"  test repeat of the native swap after layer 35, {key}: changed {n} of {t_both.sum()}")
