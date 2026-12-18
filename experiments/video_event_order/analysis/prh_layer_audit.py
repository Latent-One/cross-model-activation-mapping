"""Fast CPU audit of cross-model event-order representations vs causal flips."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import transfer_math
from event_order import maps as eo_maps
from event_order.data import timing_targets, truth
from event_order.model import SITES


def load_split_activations(root: Path, model_prefix: str, split: str, scenes: list[dict]):
    """Load NPZ archive and transpose (N, 8, D) -> contiguous (8, N, D)."""
    d = np.load(root / f"{model_prefix}-{split}.npz")
    acts = np.ascontiguousarray(np.transpose(d["activations"], (1, 0, 2)), dtype=np.float32)
    margins = np.asarray(d["margins"], dtype=np.float64)
    expected_n = len(scenes) * 4
    if acts.shape[1] != expected_n:
        raise ValueError(f"{model_prefix}-{split}: expected {expected_n} rows, got {acts.shape[1]}")
    return acts, margins


def build_factorial_signs(scenes: list[dict]):
    """Return exact orthogonal +-1 signs for layout, physical order, and answer letter."""
    s = len(scenes)
    fg = np.array([sc["foreground_first"] for sc in scenes], dtype=np.int64)
    # Reshape axis: (scene, layout in {0,1}, order in {0,1})
    lay_idx = np.broadcast_to(np.array([[0, 0], [1, 1]]), (s, 2, 2))
    ord_idx = np.broadcast_to(np.array([[0, 1], [0, 1]]), (s, 2, 2))
    fg_grid = fg[:, None, None]

    # +1 when layout==0, -1 when layout==1
    s_layout = 1.0 - 2.0 * lay_idx
    # +1 when object 0 moves first (fg ^ order == 0), -1 when object 1 moves first
    first_obj = fg_grid ^ ord_idx
    s_order = 1.0 - 2.0 * first_obj
    # +1 when answer is A (truth == 0), -1 when answer is B (truth == 1)
    ans_truth = fg_grid ^ ord_idx ^ lay_idx
    s_answer = 1.0 - 2.0 * ans_truth

    # Verify against event_order.data.truth
    flat_truth = np.array([
        truth(sc, o, l) for sc in scenes for l in range(2) for o in range(2)
    ], dtype=np.int64)
    assert np.array_equal(ans_truth.reshape(-1), flat_truth), "Truth mismatch vs data.truth"
    return {
        "s_layout": s_layout.astype(np.float32),
        "s_order": s_order.astype(np.float32),
        "s_answer": s_answer.astype(np.float32),
        "y_layout": lay_idx.reshape(-1),
        "y_order": first_obj.reshape(-1),
        "y_answer": ans_truth.reshape(-1),
    }


def decompose_factorial(h: np.ndarray, signs: dict):
    """Exact orthogonal 2x2 Walsh-Hadamard decomposition per scene.

    h: (S*4, D) float32 -> returns dict of (S*4, D) components and energy check.
    """
    s = h.shape[0] // 4
    d = h.shape[1]
    h4 = h.reshape(s, 2, 2, d)

    c_scene_vec = h4.mean(axis=(1, 2), keepdims=True)  # (S, 1, 1, D)
    c_scene = np.broadcast_to(c_scene_vec, (s, 2, 2, d)).reshape(s * 4, d)

    # Orthogonal contrasts: scalar dot with +-1 / 4
    s_lay = signs["s_layout"][..., None]
    s_ord = signs["s_order"][..., None]
    s_ans = signs["s_answer"][..., None]

    d_layout = (h4 * s_lay).mean(axis=(1, 2), keepdims=True)
    d_order = (h4 * s_ord).mean(axis=(1, 2), keepdims=True)
    d_answer = (h4 * s_ans).mean(axis=(1, 2), keepdims=True)

    c_layout = (d_layout * s_lay).reshape(s * 4, d)
    c_order = (d_order * s_ord).reshape(s * 4, d)
    c_answer = (d_answer * s_ans).reshape(s * 4, d)

    recon_err = float(np.max(np.abs(h - (c_scene + c_layout + c_order + c_answer))))
    h_centered = h - h.mean(axis=0, keepdims=True)
    cs_centered = c_scene - c_scene.mean(axis=0, keepdims=True)
    tot_var = float(np.sum(h_centered.astype(np.float64) ** 2))
    v_scene = float(np.sum(cs_centered.astype(np.float64) ** 2))
    v_layout = float(np.sum(c_layout.astype(np.float64) ** 2))
    v_order = float(np.sum(c_order.astype(np.float64) ** 2))
    v_answer = float(np.sum(c_answer.astype(np.float64) ** 2))
    var_err = abs(tot_var - (v_scene + v_layout + v_order + v_answer)) / max(tot_var, 1e-12)
    return {
        "c_scene": c_scene,
        "c_layout": c_layout,
        "c_order": c_order,
        "c_answer": c_answer,
        "d_layout": d_layout[:, 0, 0, :],
        "d_order": d_order[:, 0, 0, :],
        "d_answer": d_answer[:, 0, 0, :],
        "within_scene": h - c_scene,
        "recon_err": recon_err,
        "var_rel_err": var_err,
        "frac_scene": v_scene / tot_var,
        "frac_layout": v_layout / tot_var,
        "frac_order": v_order / tot_var,
        "frac_answer": v_answer / tot_var,
    }


def linear_cka_dual(x: np.ndarray, y: np.ndarray) -> float:
    """Exact linear CKA using N x N centered Gram matrices (L1-resident for N=96)."""
    xc = x.astype(np.float64) - x.mean(axis=0, dtype=np.float64)
    yc = y.astype(np.float64) - y.mean(axis=0, dtype=np.float64)
    gx = xc @ xc.T
    gy = yc @ yc.T
    denom = np.linalg.norm(gx) * np.linalg.norm(gy)
    if denom <= 0:
        return 0.0
    return float(np.sum(gx * gy) / denom)


def fast_procrustes_predict(x_fit: np.ndarray, y_fit: np.ndarray, x_val: np.ndarray) -> np.ndarray:
    """Exact QR-reduced orthogonal Procrustes matching event_order.maps.procrustes."""
    xm = x_fit.mean(axis=0)
    ym = y_fit.mean(axis=0)
    a = x_fit - xm
    b = y_fit - ym
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na <= 0 or nb <= 0:
        return np.broadcast_to(ym, x_val.shape).copy()
    qa, ra = np.linalg.qr(a.T, mode="reduced")
    qb, rb = np.linalg.qr(b.T, mode="reduced")
    u, s, vt = np.linalg.svd(ra @ rb.T, full_matrices=False)
    keep = s > s[0] * 1e-6
    scale = nb / na
    left = qa @ u[:, keep]
    right = vt[keep] @ qb.T
    return ym + scale * ((x_val - xm) @ left) @ right


def subspace_basis_svd(rows: np.ndarray, k: int) -> np.ndarray:
    """Return top-k orthonormal right singular vectors (k, D) from centered/raw rows."""
    _, s, vt = np.linalg.svd(rows.astype(np.float64), full_matrices=False)
    keep = min(k, int(np.sum(s > s[0] * 1e-6)))
    return vt[:keep].astype(np.float32)


def project_out(rows: np.ndarray, basis: np.ndarray) -> np.ndarray:
    if basis.shape[0] == 0:
        return rows.copy()
    return rows - (rows @ basis.T) @ basis


def project_onto(rows: np.ndarray, basis: np.ndarray) -> np.ndarray:
    if basis.shape[0] == 0:
        return np.zeros_like(rows)
    return (rows @ basis.T) @ basis


def eval_retrieval(pred: np.ndarray, target: np.ndarray):
    """Global 96-way top-1 retrieval and within-scene 2-way order-flip retrieval (48 pairs)."""
    dists = cdist(pred, target, metric="euclidean")
    global_top1 = int(np.sum(np.argmin(dists, axis=1) == np.arange(len(pred))))

    # Pairs (2*p, 2*p+1) share exact same scene and option layout; only order flips.
    n_pairs = len(pred) // 2
    d00 = np.diag(dists)[0::2]
    d11 = np.diag(dists)[1::2]
    d01 = dists[np.arange(0, len(pred), 2), np.arange(1, len(pred), 2)]
    d10 = dists[np.arange(1, len(pred), 2), np.arange(0, len(pred), 2)]

    # Clip-wise 2-way (out of 96) and pair-wise 2-way (out of 48)
    clip_2way = int(np.sum(d00 < d01) + np.sum(d11 < d10))
    pair_2way = int(np.sum((d00 + d11) < (d01 + d10)))
    return {
        "global_top1_of_96": global_top1,
        "within_scene_clip_2way_of_96": clip_2way,
        "within_scene_pair_2way_of_48": pair_2way,
    }


def fast_pullback_upper_triangle(decoders, u_rows: np.ndarray, steps: int = 8) -> np.ndarray:
    """Vectorized pullback geodesic distance over all i < j upper-triangle pairs."""
    n = len(u_rows)
    iu, ju = np.triu_indices(n, k=1)
    u_t = torch.as_tensor(u_rows, dtype=torch.float32)
    x = u_t[iu]
    y = u_t[ju]
    dx = y - x
    ts = (torch.arange(steps, dtype=torch.float32) + 0.5) / steps  # (steps,)
    midpoints = x.unsqueeze(0) + ts[:, None, None] * dx.unsqueeze(0)  # (steps, M, r)
    squared = []
    with torch.no_grad():
        for model in decoders:
            first, _, last = model
            hidden = first(midpoints).tanh()
            tangent = (dx @ first.weight.T).unsqueeze(0) * (1.0 - hidden.square())
            squared.append((tangent @ last.weight.T).square().sum(dim=-1))
    return (torch.stack(squared).mean(0) + 1e-12).sqrt().mean(0).numpy()


def fit_ridge_probe_acc(x_fit: np.ndarray, y_fit_pm1: np.ndarray, x_val: np.ndarray, y_val_pm1: np.ndarray) -> float:
    pred_fn = lambda rows: transfer_math.predict(rows, transfer_math.fit(x_fit, y_fit_pm1[:, None])) / transfer_math.GAIN
    preds = pred_fn(x_val).ravel()
    return float(np.mean(preds * y_val_pm1 > 0))


def verify_parity(x_fit, y_fit, x_val, y_val, labels_fit):
    """Verify fast Procrustes and vectorized pullback match event_order.maps exactly."""
    ref_pro, _ = eo_maps.procrustes(x_fit, y_fit)
    ref_pred = ref_pro(x_val)
    fast_pred = fast_procrustes_predict(x_fit, y_fit, x_val)
    pro_err = float(np.max(np.abs(ref_pred - fast_pred)))

    bx = eo_maps.basis(x_fit)
    u_fit = eo_maps.encode(x_fit, bx)
    u_val = eo_maps.encode(x_val, bx)
    dec = eo_maps.train_decoders(u_fit, labels_fit)
    ref_dist = eo_maps.distances(u_val, dec)
    iu, ju = np.triu_indices(len(u_val), k=1)
    fast_tri = fast_pullback_upper_triangle(dec, u_val)
    pb_err = float(np.max(np.abs(ref_dist[iu, ju] - fast_tri)))
    assert pro_err < 1e-4, f"Procrustes parity failed: {pro_err}"
    assert pb_err < 1e-5, f"Pullback parity failed: {pb_err}"
    return {"procrustes_max_abs_diff": pro_err, "pullback_max_abs_diff": pb_err}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", default="runs/event-order-02")
    parser.add_argument("--out", default="runs/event-order-02/prh_layer_audit.json")
    parser.add_argument("--nuisance-k", type=int, default=16)
    parser.add_argument("--answer-k", type=int, default=8)
    args = parser.parse_args()

    t0 = time.perf_counter()
    root = Path(args.run_dir)
    manifest = json.loads((root / "manifest.json").read_text())
    fit_scenes = [s for s in manifest if s["split"] == "fit"]
    val_scenes = [s for s in manifest if s["split"] == "validation"]

    q_fit, _ = load_split_activations(root, "qwen", "fit", fit_scenes)
    q_val, _ = load_split_activations(root, "qwen", "validation", val_scenes)
    i_fit, _ = load_split_activations(root, "internvl", "fit", fit_scenes)
    i_val, _ = load_split_activations(root, "internvl", "validation", val_scenes)

    readout_ref = json.loads((root / "readout.json").read_text())
    native_ref = json.loads((root / "native-validation.json").read_text())

    fit_signs = build_factorial_signs(fit_scenes)
    val_signs = build_factorial_signs(val_scenes)
    fit_timing = np.asarray(
        [timing_targets(sc, o) for sc in fit_scenes for _ in range(2) for o in range(2)],
        dtype=np.float32,
    )
    t_load = time.perf_counter()

    # Parity check on site 5 (block 26 prompt)
    parity = verify_parity(q_fit[5], i_fit[5], q_val[5], i_val[5], fit_timing)
    t_parity = time.perf_counter()

    y_fit_ans = 1.0 - 2.0 * fit_signs["y_answer"]
    y_val_ans = 1.0 - 2.0 * val_signs["y_answer"]
    y_fit_ord = 1.0 - 2.0 * fit_signs["y_order"]
    y_val_ord = 1.0 - 2.0 * val_signs["y_order"]
    y_fit_lay = 1.0 - 2.0 * fit_signs["y_layout"]
    y_val_lay = 1.0 - 2.0 * val_signs["y_layout"]

    tri = np.triu_indices(len(val_scenes) * 4, k=1)
    site_results = []

    for slot, (block, kind) in enumerate(SITES):
        qd_fit = decompose_factorial(q_fit[slot], fit_signs)
        qd_val = decompose_factorial(q_val[slot], val_signs)
        id_fit = decompose_factorial(i_fit[slot], fit_signs)
        id_val = decompose_factorial(i_val[slot], val_signs)

        # Readout probes (fit on 320, test on 96)
        q_probe_ans = fit_ridge_probe_acc(q_fit[slot], y_fit_ans, q_val[slot], y_val_ans)
        i_probe_ans = fit_ridge_probe_acc(i_fit[slot], y_fit_ans, i_val[slot], y_val_ans)
        q_probe_ord = fit_ridge_probe_acc(q_fit[slot], y_fit_ord, q_val[slot], y_val_ord)
        i_probe_ord = fit_ridge_probe_acc(i_fit[slot], y_fit_ord, i_val[slot], y_val_ord)
        q_probe_lay = fit_ridge_probe_acc(q_fit[slot], y_fit_lay, q_val[slot], y_val_lay)
        i_probe_lay = fit_ridge_probe_acc(i_fit[slot], y_fit_lay, i_val[slot], y_val_lay)

        # Fit-only nuisance subspace bases (layout + answer) and pure answer subspace
        q_nuis = subspace_basis_svd(
            np.vstack([qd_fit["d_layout"], qd_fit["d_answer"]]), args.nuisance_k
        )
        i_nuis = subspace_basis_svd(
            np.vstack([id_fit["d_layout"], id_fit["d_answer"]]), args.nuisance_k
        )
        q_ans_basis = subspace_basis_svd(qd_fit["d_answer"], args.answer_k)
        i_ans_basis = subspace_basis_svd(id_fit["d_answer"], args.answer_k)

        q_ws_fit_clean = project_out(qd_fit["within_scene"], q_nuis)
        q_ws_val_clean = project_out(qd_val["within_scene"], q_nuis)
        i_ws_fit_clean = project_out(id_fit["within_scene"], i_nuis)
        i_ws_val_clean = project_out(id_val["within_scene"], i_nuis)

        q_probe_ord_clean = fit_ridge_probe_acc(q_ws_fit_clean, y_fit_ord, q_ws_val_clean, y_val_ord)
        i_probe_ord_clean = fit_ridge_probe_acc(i_ws_fit_clean, y_fit_ord, i_ws_val_clean, y_val_ord)

        # How much val C_answer/C_layout/C_order energy remains after fit-nuisance projection?
        def retained_fraction(comp, basis):
            denom = float(np.sum(comp.astype(np.float64) ** 2))
            if denom <= 0:
                return 0.0
            rem = project_out(comp, basis)
            return float(np.sum(rem.astype(np.float64) ** 2) / denom)

        conditions = {
            "raw": (q_fit[slot], i_fit[slot], q_val[slot], i_val[slot]),
            "within_scene": (
                qd_fit["within_scene"], id_fit["within_scene"],
                qd_val["within_scene"], id_val["within_scene"],
            ),
            "order_proj_nuisance_stripped": (
                q_ws_fit_clean, i_ws_fit_clean,
                q_ws_val_clean, i_ws_val_clean,
            ),
            "order_exact_counterfactual": (
                qd_fit["c_order"], id_fit["c_order"],
                qd_val["c_order"], id_val["c_order"],
            ),
            "answer_only_fit_basis": (
                project_onto(qd_fit["within_scene"], q_ans_basis),
                project_onto(id_fit["within_scene"], i_ans_basis),
                project_onto(qd_val["within_scene"], q_ans_basis),
                project_onto(id_val["within_scene"], i_ans_basis),
            ),
        }

        align_out = {}
        for cname, (xf, yf, xv, yv) in conditions.items():
            pred = fast_procrustes_predict(xf, yf, xv)
            cka = linear_cka_dual(xv, yv)
            ret = eval_retrieval(pred, yv)
            dx = cdist(xv, xv)[tri]
            dy = cdist(yv, yv)[tri]
            euc_r = float(spearmanr(dx, dy).statistic)
            pb_r = None
            if cname in ("raw", "within_scene", "order_proj_nuisance_stripped"):
                bx, by = eo_maps.basis(xf), eo_maps.basis(yf)
                ux, uy = eo_maps.encode(xf, bx), eo_maps.encode(yf, by)
                uxv, uyv = eo_maps.encode(xv, bx), eo_maps.encode(yv, by)
                dec_x = eo_maps.train_decoders(ux, fit_timing)
                dec_y = eo_maps.train_decoders(uy, fit_timing)
                pb_x = fast_pullback_upper_triangle(dec_x, uxv)
                pb_y = fast_pullback_upper_triangle(dec_y, uyv)
                pb_r = float(spearmanr(pb_x, pb_y).statistic)
            align_out[cname] = {
                "linear_cka": cka,
                "euclidean_spearman": euc_r if np.isfinite(euc_r) else None,
                "pullback_spearman": pb_r if (pb_r is not None and np.isfinite(pb_r)) else None,
                **ret,
            }

        nat = native_ref["results"][f"site{slot}"]
        site_results.append({
            "slot": slot,
            "block": block,
            "position": kind,
            "energy_checks": {
                "qwen_val_recon_err": qd_val["recon_err"],
                "qwen_val_var_rel_err": qd_val["var_rel_err"],
                "internvl_val_recon_err": id_val["recon_err"],
                "internvl_val_var_rel_err": id_val["var_rel_err"],
            },
            "variance_fractions_val": {
                "qwen": {
                    "scene": qd_val["frac_scene"],
                    "layout": qd_val["frac_layout"],
                    "order": qd_val["frac_order"],
                    "answer": qd_val["frac_answer"],
                },
                "internvl": {
                    "scene": id_val["frac_scene"],
                    "layout": id_val["frac_layout"],
                    "order": id_val["frac_order"],
                    "answer": id_val["frac_answer"],
                },
            },
            "nuisance_strip_retention_val": {
                "qwen_order_retained": retained_fraction(qd_val["c_order"], q_nuis),
                "qwen_answer_retained": retained_fraction(qd_val["c_answer"], q_nuis),
                "qwen_layout_retained": retained_fraction(qd_val["c_layout"], q_nuis),
                "internvl_order_retained": retained_fraction(id_val["c_order"], i_nuis),
                "internvl_answer_retained": retained_fraction(id_val["c_answer"], i_nuis),
                "internvl_layout_retained": retained_fraction(id_val["c_layout"], i_nuis),
            },
            "readout_accuracy_val": {
                "qwen_answer_ref": readout_ref["validation_probe_accuracy"]["qwen"][slot],
                "qwen_answer": q_probe_ans,
                "qwen_order": q_probe_ord,
                "qwen_order_after_strip": q_probe_ord_clean,
                "qwen_layout": q_probe_lay,
                "internvl_answer_ref": readout_ref["validation_probe_accuracy"]["internvl"][slot],
                "internvl_answer": i_probe_ans,
                "internvl_order": i_probe_ord,
                "internvl_order_after_strip": i_probe_ord_clean,
                "internvl_layout": i_probe_lay,
            },
            "cross_model_alignment": align_out,
            "internvl_native_causal": {
                "correct": nat["correct"],
                "rescued": nat["rescued"],
                "lost": nat["lost"],
                "net": nat["net"],
                "clean_correct_flips": nat["clean_correct_flips"],
                "intended_pairs": nat["intended_pairs"],
                "intended_margin": nat["intended_margin"],
            },
        })

    t_done = time.perf_counter()
    report = {
        "run_dir": str(root),
        "counts": {"fit_scenes": len(fit_scenes), "val_scenes": len(val_scenes)},
        "parity": parity,
        "timing_seconds": {
            "load_and_signs": t_load - t0,
            "parity_check": t_parity - t_load,
            "all_8_sites": t_done - t_parity,
            "total": t_done - t0,
        },
        "sites": site_results,
    }
    out_path = Path(args.out)
    tmp_path = out_path.with_suffix(".tmp")
    tmp_path.write_text(json.dumps(report, indent=2))
    tmp_path.replace(out_path)
    print(f"Done in {t_done - t0:.2f}s -> {out_path}")


if __name__ == "__main__":
    main()
