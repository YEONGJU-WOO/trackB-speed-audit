"""Extended relative phase (ERP) for every joint pair.

Generalises the hip-knee ERP of the IEEE Access 2025 paper to all angle nodes
of a skeleton:
  1. joint-angle signal per node (parent-joint-child triple of the kinematic
     tree), or the first principal component of each joint's trajectory;
  2. Hampel outlier removal + Savitzky-Golay smoothing / derivative;
  3. phase per node, either the original phase-portrait phase
     phi = atan2(x_n, v_n) on min-max normalised angle x_n and velocity v_n
     ("erp"), or the analytic-signal phase of a Hilbert transform ("hilbert");
  4. for every node pair (i<j): relative phase angle d_phi = phi_i - phi_j
     (encoded as cos/sin to avoid wrap-around) and relative phase distance
     d_r = r_i - r_j, where r is the phase-portrait radius / analytic amplitude.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy.interpolate import interp1d
from scipy.signal import hilbert, savgol_filter


@dataclass
class ERPConfig:
    signal: str = "segment"      # "segment" | "angle" | "pc1"
    phase: str = "erp"           # "erp" | "hilbert"
    pos_dims: int = 3            # how many leading dims per joint are positions
    resample_T: int = 128        # common length after resampling (0 = keep)
    hampel_window: int = 5       # half window; 0 disables
    hampel_sigma: float = 3.0
    sg_window: int = 9
    sg_poly: int = 2
    max_nodes: int = 0           # 0 = all nodes
    extra: dict = field(default_factory=dict)


def resample(x: np.ndarray, T: int) -> np.ndarray:
    """Linear resampling along the last axis."""
    if T <= 0 or x.shape[-1] == T:
        return x
    t0 = np.linspace(0.0, 1.0, x.shape[-1])
    t1 = np.linspace(0.0, 1.0, T)
    return interp1d(t0, x, axis=-1)(t1).astype(np.float32)


def angle_triples(kinematic_tree: list[list[int]]) -> list[tuple[int, int, int]]:
    """(parent, joint, child) triples along each chain, de-duplicated."""
    seen, out = set(), []
    for chain in kinematic_tree:
        for a, b, c in zip(chain[:-2], chain[1:-1], chain[2:]):
            if (a, b, c) not in seen and (c, b, a) not in seen:
                seen.add((a, b, c))
                out.append((int(a), int(b), int(c)))
    return out


def joint_angles(pos: np.ndarray, triples) -> np.ndarray:
    """pos: (N, J, P, T) -> angles (N, n_nodes, T) in radians."""
    p = pos[:, [t[0] for t in triples]]
    j = pos[:, [t[1] for t in triples]]
    c = pos[:, [t[2] for t in triples]]
    u, v = p - j, c - j
    cos = (u * v).sum(2) / (np.linalg.norm(u, axis=2) * np.linalg.norm(v, axis=2) + 1e-8)
    return np.arccos(np.clip(cos, -1.0, 1.0)).astype(np.float32)


def bones(kinematic_tree: list[list[int]]) -> list[tuple[int, int]]:
    seen, out = set(), []
    for chain in kinematic_tree:
        for a, b in zip(chain[:-1], chain[1:]):
            if (a, b) not in seen and (b, a) not in seen:
                seen.add((a, b))
                out.append((int(a), int(b)))
    return out


def segment_signals(pos: np.ndarray, bone_list, ref: dict | None):
    """Signed segment-orientation signal per bone (the segment angles used in
    classic continuous-relative-phase studies, without assuming an up axis):
    the unit bone vector's deviation from its mean, projected on the bone's
    principal direction of variation. The direction is fitted once on the
    training set (ref) so the sign is the same for every sequence."""
    a = pos[:, [b[0] for b in bone_list]]
    b = pos[:, [b[1] for b in bone_list]]
    u = b - a
    u = u / (np.linalg.norm(u, axis=2, keepdims=True) + 1e-8)          # (N,B,P,T)
    d = u - u.mean(-1, keepdims=True)
    if ref is None or "seg_dir" not in ref:
        dirs = []
        for k in range(d.shape[1]):
            m = d[:, k].transpose(1, 0, 2).reshape(d.shape[2], -1)    # (P, N*T)
            w = np.linalg.eigh(m @ m.T)[1][:, -1]
            dirs.append(w * np.sign(w[np.argmax(np.abs(w))] + 1e-12))
        ref = dict(ref or {}, seg_dir=np.stack(dirs).astype(np.float32))
    sig = np.einsum("nbpt,bp->nbt", d, ref["seg_dir"])
    return sig.astype(np.float32), ref


def pc1_signals(pos: np.ndarray) -> np.ndarray:
    """First principal component of each joint trajectory, sign fixed so the
    largest-magnitude loading is positive. pos: (N, J, P, T) -> (N, J, T)."""
    xc = pos - pos.mean(-1, keepdims=True)
    N, J, P, T = xc.shape
    out = np.zeros((N, J, T), np.float32)
    for n in range(N):
        for j in range(J):
            m = xc[n, j]                         # (P, T)
            u, s, _ = np.linalg.svd(m @ m.T)
            w = u[:, 0]
            w = w * np.sign(w[np.argmax(np.abs(w))] + 1e-12)
            out[n, j] = w @ m
    return out


def hampel(x: np.ndarray, k: int, nsig: float) -> np.ndarray:
    """Replace outliers by the rolling median. x: (..., T)."""
    if k <= 0 or x.shape[-1] < 2 * k + 1:
        return x
    pad = np.pad(x, [(0, 0)] * (x.ndim - 1) + [(k, k)], mode="edge")
    win = sliding_window_view(pad, 2 * k + 1, axis=-1)
    med = np.median(win, axis=-1)
    mad = 1.4826 * np.median(np.abs(win - med[..., None]), axis=-1)
    bad = np.abs(x - med) > nsig * (mad + 1e-8)
    return np.where(bad, med, x)


def smooth_and_diff(x: np.ndarray, w: int, poly: int):
    T = x.shape[-1]
    w = min(w, T - (1 - T % 2))          # odd and <= T
    if w % 2 == 0:
        w -= 1
    if w <= poly:
        return x, np.gradient(x, axis=-1)
    xs = savgol_filter(x, w, poly, axis=-1)
    v = savgol_filter(x, w, poly, deriv=1, axis=-1)
    return xs.astype(np.float32), v.astype(np.float32)


def node_phase(x: np.ndarray, v: np.ndarray, mode: str):
    """Return (x_n, v_n, phi, r), each (N, n, T)."""
    lo, hi = x.min(-1, keepdims=True), x.max(-1, keepdims=True)
    xn = 2.0 * (x - lo) / np.maximum(hi - lo, 1e-8) - 1.0
    vn = v / np.maximum(np.abs(v).max(-1, keepdims=True), 1e-8)
    if mode == "erp":
        phi = np.arctan2(xn, vn)        # phase-portrait angle, as in the ERP paper
        r = np.sqrt(xn ** 2 + vn ** 2)  # distance from the phase-plane origin
    elif mode == "hilbert":
        z = hilbert(x - x.mean(-1, keepdims=True), axis=-1)
        phi = np.angle(z)
        r = np.abs(z) / (np.sqrt(2.0) * x.std(-1, keepdims=True) + 1e-8)
    else:
        raise ValueError(mode)
    return xn.astype(np.float32), vn.astype(np.float32), phi.astype(np.float32), r.astype(np.float32)


def pair_index(n: int) -> np.ndarray:
    return np.array(np.triu_indices(n, k=1)).T      # (P, 2)


@dataclass
class PhaseGraph:
    ref: dict               # train-fitted quantities, pass back in for the test split
    node: np.ndarray        # (N, n, 5, T)  [x_n, v_n, cos phi, sin phi, r]
    edge: np.ndarray        # (N, P, 3, T)  [cos dphi, sin dphi, d_r]
    static: np.ndarray      # (N, P, 5) [mean cos dphi, mean sin dphi, PLV, mean d_r, std d_r]
    pairs: np.ndarray       # (P, 2)
    node_names: list


def build_phase_graph(x_raw: np.ndarray, kinematic_tree, cfg: ERPConfig,
                      ref: dict | None = None) -> PhaseGraph:
    """x_raw: (N, J, D, T) unnormalised coordinates. Call on the training split
    with ref=None, then on the test split with the returned .ref."""
    pos = x_raw[:, :, : min(cfg.pos_dims, x_raw.shape[2])]
    pos = resample(pos, cfg.resample_T)
    triples = angle_triples(kinematic_tree) if kinematic_tree else []
    if cfg.signal == "segment" and kinematic_tree:
        bl = bones(kinematic_tree)
        sig, ref = segment_signals(pos, bl, ref)
        names = [f"{a}>{b}" for a, b in bl]
    elif cfg.signal == "angle" and len(triples) >= 3:
        sig = joint_angles(pos, triples)
        names = [f"{a}-{b}-{c}" for a, b, c in triples]
    else:
        sig = pc1_signals(pos)
        names = [f"j{j}" for j in range(sig.shape[1])]
    ref = dict(ref or {})
    if cfg.max_nodes and sig.shape[1] > cfg.max_nodes:
        if "keep" not in ref:          # most-moving nodes, chosen on train only
            ref["keep"] = np.sort(np.argsort(-sig.std(-1).mean(0))[: cfg.max_nodes])
        keep = ref["keep"]
        sig, names = sig[:, keep], [names[k] for k in keep]
    sig = hampel(sig, cfg.hampel_window, cfg.hampel_sigma)
    xs, v = smooth_and_diff(sig, cfg.sg_window, cfg.sg_poly)
    xn, vn, phi, r = node_phase(xs, v, cfg.phase)
    node = np.stack([xn, vn, np.cos(phi), np.sin(phi), r], axis=2)
    pairs = pair_index(sig.shape[1])
    dphi = phi[:, pairs[:, 0]] - phi[:, pairs[:, 1]]
    dr = r[:, pairs[:, 0]] - r[:, pairs[:, 1]]
    edge = np.stack([np.cos(dphi), np.sin(dphi), dr], axis=2).astype(np.float32)
    c, si = np.cos(dphi).mean(-1), np.sin(dphi).mean(-1)
    static = np.stack([c, si, np.sqrt(c ** 2 + si ** 2), dr.mean(-1), dr.std(-1)], -1).astype(np.float32)
    return PhaseGraph(ref, node.astype(np.float32), edge, static, pairs, names)
