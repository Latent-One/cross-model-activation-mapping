"""Fit paired and geometry-based maps on frozen activations."""

import numpy as np
import torch
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from scipy.stats import spearmanr
from torch import nn

import transfer_math

RANK = 24
SEED = 4951


def basis(rows):
    mean = rows.mean(0)
    _, values, axes = np.linalg.svd(rows - mean, full_matrices=False)
    rank = min(RANK, int(np.sum(values > values[0] * 1e-6)))
    if not rank:
        raise ValueError("Cannot align activations with no variation")
    scale = float(np.linalg.norm(values[:rank]) / np.sqrt(len(rows)))
    return mean, axes[:rank], scale


def encode(rows, state):
    mean, axes, scale = state
    return ((rows - mean) @ axes.T / scale).astype(np.float32)


def decode(rows, state):
    mean, axes, scale = state
    return rows @ axes * scale + mean


def ridge(x, y):
    factors = transfer_math.fit(x, y)
    return lambda rows: transfer_math.predict(rows, factors) / transfer_math.GAIN


def procrustes(x, y):
    a, b = x - x.mean(0), y - y.mean(0)
    # QR on the transposed row matrices avoids a hidden-width squared SVD.
    qa, ra = np.linalg.qr(a.T, mode="reduced")
    qb, rb = np.linalg.qr(b.T, mode="reduced")
    u, s, vt = np.linalg.svd(ra @ rb.T, full_matrices=False)
    keep = s > s[0] * 1e-6
    scale = np.linalg.norm(b) / np.linalg.norm(a)
    left, right = qa @ u[:, keep], vt[keep] @ qb.T
    rank = int(keep.sum())
    return lambda rows: y.mean(0) + scale * ((rows - x.mean(0)) @ left) @ right, rank


def tensor(rows):
    return torch.as_tensor(rows, dtype=torch.float32)


def network(d_in, d_out):
    return nn.Sequential(nn.Linear(d_in, 48), nn.Tanh(), nn.Linear(48, d_out))


def train_decoders(x, labels):
    models = []
    for k in range(3):
        torch.manual_seed(SEED + k)
        indices = np.random.default_rng(SEED+k).integers(len(x), size=len(x))
        model = network(x.shape[1], labels.shape[1])
        optimizer = torch.optim.AdamW(model.parameters(), lr=0.006)
        for _ in range(180):
            optimizer.zero_grad()
            (model(tensor(x[indices])) - tensor(labels[indices])).square().mean().backward()
            optimizer.step()
        models.append(model.eval().requires_grad_(False))
    return models


def pullback(decoders, x, y, steps=8):
    """Straight-segment lengths under the average decoder pullback metric."""
    x, y = torch.broadcast_tensors(tensor(x), tensor(y))
    dx = y - x
    ts = (torch.arange(steps, dtype=x.dtype) + 0.5) / steps
    ts = ts.reshape((steps,) + (1,) * x.ndim)
    midpoints = x.unsqueeze(0) + ts * dx.unsqueeze(0)
    squared = []
    for model in decoders:
        # Exact Jacobian-vector product for Linear -> Tanh -> Linear.
        first, _, last = model
        hidden = first(midpoints).tanh()
        tangent = (dx @ first.weight.T).unsqueeze(0) * (1 - hidden.square())
        squared.append((tangent @ last.weight.T).square().sum(dim=-1))
    return (torch.stack(squared).mean(0) + 1e-12).sqrt().mean(0)


def distances(rows, decoders=None):
    if decoders is None:
        return cdist(rows, rows)
    result = np.empty((len(rows), len(rows)))
    with torch.no_grad():
        for i in range(0, len(rows), 8):
            result[i:i+8] = pullback(decoders, rows[i:i+8, None], rows[None]).numpy()
    np.fill_diagonal(result, 0)
    return (result + result.T) / 2


def relative_distances(d):
    scale = np.sqrt((d*d).mean())
    if scale <= 0 or not np.isfinite(scale):
        raise ValueError("Degenerate geometry distance matrix")
    return d / scale


def correspondence(x, y, method):
    x, y = relative_distances(x), relative_distances(y)
    cost = cdist(np.sort(x, axis=1), np.sort(y, axis=1), metric="sqeuclidean") / len(x)
    indices, matches = linear_sum_assignment(cost)
    if method == "ldd":
        return matches
    import ot

    uniform = np.full(len(x), 1 / len(x))
    prior = np.zeros_like(cost)
    prior[indices, matches] = uniform
    for alpha in (0.35, 0.65, 0.85):
        prior = ot.gromov.fused_gromov_wasserstein(
            cost, x, y, uniform, uniform, alpha=alpha, G0=prior, max_iter=80
        )
        if (not np.isfinite(prior).all() or prior.min() < -1e-9
                or not np.allclose(prior.sum(0), uniform, atol=1e-7)
                or not np.allclose(prior.sum(1), uniform, atol=1e-7)):
            raise RuntimeError("The fused transport solver returned an invalid coupling")
    return linear_sum_assignment(-prior)[1]


def nonlinear(x, y, geometry=None, refine=False):
    torch.manual_seed(SEED)
    f, g = network(x.shape[1], y.shape[1]), network(y.shape[1], x.shape[1])
    optimizer = torch.optim.AdamW([*f.parameters(), *g.parameters()], lr=0.004)
    a, b = tensor(x), tensor(y)
    if geometry:
        from_x, from_y = geometry
        neighbors = torch.randperm(len(a), generator=torch.Generator().manual_seed(SEED))
        ddx = pullback(from_x, a, a[neighbors]).detach()
        ddy = pullback(from_y, b, b[neighbors]).detach()
    targets_a, targets_b = a, b
    refined = 0
    for epoch in range(240):
        optimizer.zero_grad()
        fa, gb = f(a), g(b)
        loss = (fa - targets_b).square().mean() + (gb - targets_a).square().mean()
        loss += 0.25 * ((g(fa) - a).square().mean() + (f(gb) - b).square().mean())
        if geometry:
            da = pullback(from_y, fa, fa[neighbors])
            db = pullback(from_x, gb, gb[neighbors])
            loss += 0.15 * ((da - ddx).square().mean() + (db - ddy).square().mean())
        loss.backward()
        optimizer.step()
        if refine and epoch == 179:
            with torch.no_grad():
                ab = torch.cdist(f(a), b)
                ba = torch.cdist(g(b), a)
                i = torch.arange(len(a))
                j = ab.argmin(1)
                top = ab.topk(2, largest=False).values
                good = (ba.argmin(1)[j] == i) & (top[:, 0] < 0.8 * top[:, 1]) & (j != i)
                refined = int(good.sum())
                targets_b = b.clone()
                targets_a = a.clone()
                targets_b[i[good]] = b[j[good]]
                targets_a[j[good]] = a[i[good]]
    def predict(rows):
        with torch.inference_mode():
            return f(tensor(rows)).numpy()
    return predict, refined


def evaluate_alignment(x, y, predict):
    rank = np.argmin(cdist(predict(x), y), axis=1)
    return int((rank == np.arange(len(rank))).sum())


def fit_all(x, y, labels, validation_x, validation_y, validation_labels):
    """Return predictions, plus retrieval and geometry evidence from validation."""
    bx, by = basis(x), basis(y)
    u, v = encode(x, bx), encode(y, by)
    uv, vv = encode(validation_x, bx), encode(validation_y, by)
    dec_x, dec_y = train_decoders(u, labels), train_decoders(v, labels)

    def error(models, rows):
        preds = torch.stack([m(tensor(rows)) for m in models]).mean(0).numpy()
        return float(np.mean((preds - validation_labels)**2))

    euclidean = distances(uv), distances(vv)
    curved = distances(uv, dec_x), distances(vv, dec_y)
    triangle = np.triu_indices(len(uv), k=1)

    def agreement(d):
        result = float(spearmanr(d[0][triangle], d[1][triangle]).statistic)
        return result if np.isfinite(result) else None

    pro, rank = procrustes(x, y)
    maps = {"procrustes": pro, "ridge": ridge(x, y)}
    evidence = {
        "procrustes_effective_rank": rank, "pca_ranks": [u.shape[1], v.shape[1]],
        "timing_decoder_mse": [error(dec_x, uv), error(dec_y, vv)],
        "constant_timing_mse": float(np.mean((labels.mean(0) - validation_labels)**2)),
        "distance_correlation": {"raw_euclidean": agreement((distances(validation_x),
                                                              distances(validation_y))),
                                 "pca_euclidean": agreement(euclidean),
                                 "task_pullback": agreement(curved)},
        "fit_correspondences": {},
    }

    def add(name, matches, geometry=None, refine=False):
        # Index only the recipient table. The map never receives the true hidden pairing.
        model, updated = nonlinear(u, v[matches], geometry, refine)
        def predict(rows):
            return decode(model(encode(rows, bx)), by)
        maps[name] = predict
        return updated

    truth = np.arange(len(x))
    add("paired_nonlinear", truth)
    add("paired_pullback", truth, (dec_x, dec_y))
    fit_euclidean = distances(u), distances(v)
    fit_curved = distances(u, dec_x), distances(v, dec_y)
    perm = np.random.default_rng(SEED).permutation(len(y))
    for label, fit_distances in (("euclidean", fit_euclidean), ("pullback", fit_curved)):
        a, b = fit_distances
        for method in ("ldd", "fgw"):
            wrapped = correspondence(a, b[np.ix_(perm, perm)], method)
            matches = perm[wrapped]
            name = f"{label}_{method}"
            geom = (dec_x, dec_y) if label == "pullback" else None
            add(name, matches, geom)
            evidence["fit_correspondences"][name] = int(np.sum(matches == truth))
            if name == "pullback_fgw":
                evidence["refined_assignments"] = add("pullback_fgw_refined", matches, geom, True)
    evidence["validation_retrieval"] = {
        name: evaluate_alignment(validation_x, validation_y, method)
        for name, method in maps.items()
    }
    return maps, evidence
