"""Clinically named PD gait concepts from 3D joints (SMPL order, true left/right).
All sizes are normalised by the subject's own segment lengths, so the approximate
rest skeleton in smpl_fk.py does not leak into the values.
Frame: heading frame from the pelvis (forward f, lateral l, up y). Data are canonicalised
with y up; the heading is the smoothed walking direction of the pelvis, or, if the
subject barely moves, the facing direction from the hips.

Concepts and the direction expected with worse gait (higher UPDRS 3.10):
  arm_swing_L/R/min   wrist fore-aft excursion / arm length          lower
  arm_swing_asym      |L-R| / max(L,R)                               higher
  pci                 Plotnik-style phase coordination index of the
                      two thighs (relative phase vs 180 deg)         higher
  trunk_pelvis_relph  mean |relative phase| of thorax vs pelvis yaw  lower (more in-phase)
  axial_rot_range     range of thorax-minus-pelvis yaw (deg)         lower
  speed               pelvis forward speed / leg length (1/s)        lower
  cadence             steps per minute                               mixed
"""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from smpl_fk import J

EXPECTED = {"arm_swing_min": -1, "arm_swing_mean": -1, "arm_swing_asym": +1, "pci": +1,
            "trunk_pelvis_relph": -1, "axial_rot_range": -1, "speed": -1}
PRIMARY = ["arm_swing_min", "arm_swing_asym", "pci"]


def _hilbert(x):
    n = x.shape[-1]; X = np.fft.fft(x, axis=-1); h = np.zeros(n)
    h[0] = 1
    if n % 2 == 0: h[n // 2] = 1; h[1:n // 2] = 2
    else: h[1:(n + 1) // 2] = 2
    return np.fft.ifft(X * h, axis=-1)


def _bandpass(x, fps, lo=0.3, hi=3.0):
    x = x - x.mean(); n = len(x); f = np.fft.rfftfreq(n, 1 / fps); X = np.fft.rfft(x)
    X[(f < lo) | (f > hi)] = 0
    return np.fft.irfft(X, n)


def _phase(x, fps):
    return np.angle(_hilbert(_bandpass(x, fps)))


def heading_frame(P):
    """Unit forward (T,3) and lateral (T,3) vectors in the horizontal plane."""
    up = np.array([0, 1.0, 0])
    hip = P[:, J["L_hip"]] - P[:, J["R_hip"]]; hip[:, 1] = 0
    # SMPL rest has left = +x, forward = +z, and (+x) x (+y) = +z, so forward = hip x up
    face = np.cross(hip, up); face /= np.linalg.norm(face, axis=1, keepdims=True) + 1e-9
    k = max(3, len(P) // 10)
    ker = np.ones(k) / k
    f = np.stack([np.convolve(face[:, i], ker, mode="same") for i in range(3)], 1)
    f[:, 1] = 0; f /= np.linalg.norm(f, axis=1, keepdims=True) + 1e-9
    lat = np.cross(up, f)                  # points to body left
    return f, lat


def _yaw(vec, f, lat):
    """Yaw angle (rad) of a left-pointing body axis relative to the heading frame."""
    return np.arctan2(-np.einsum("ti,ti->t", vec, f), np.einsum("ti,ti->t", vec, lat))


def concepts(P, fps):
    """P: (T,24,3) joints, canonical frame (y up). Returns dict of scalars."""
    P = np.asarray(P, float); T = len(P); f, lat = heading_frame(P)
    up = np.array([0, 1.0, 0]); pel = P[:, J["pelvis"]]
    out = {}
    # arm swing: wrist fore-aft position relative to shoulder, over arm length
    for s in "LR":
        sh, el, wr = P[:, J[f"{s}_shoulder"]], P[:, J[f"{s}_elbow"]], P[:, J[f"{s}_wrist"]]
        arm = np.median(np.linalg.norm(el - sh, axis=1) + np.linalg.norm(wr - el, axis=1))
        fa = np.einsum("ti,ti->t", wr - sh, f) / arm
        out[f"arm_swing_{s}"] = float(np.percentile(fa, 95) - np.percentile(fa, 5))
    aL, aR = out["arm_swing_L"], out["arm_swing_R"]
    out["arm_swing_min"] = min(aL, aR); out["arm_swing_mean"] = (aL + aR) / 2
    out["arm_swing_asym"] = abs(aL - aR) / max(aL, aR, 1e-6)
    # thigh sagittal angles -> bilateral coordination (PCI-style)
    th = {}
    for s in "LR":
        v = P[:, J[f"{s}_knee"]] - P[:, J[f"{s}_hip"]]
        th[s] = np.arctan2(np.einsum("ti,ti->t", v, f), -(v @ up))
    rp = np.degrees(np.angle(np.exp(1j * (_phase(th["L"], fps) - _phase(th["R"], fps))))) % 360
    m = rp.mean()
    phi_cv = 100 * rp.std() / max(m, 1e-6)
    phi_abs = 100 * np.mean(np.abs(rp - 180)) / 180
    out["pci"] = float(phi_cv + phi_abs); out["leg_relphase_deg"] = float(m)
    # axial coordination: thorax vs pelvis yaw
    yaw_p = np.unwrap(_yaw(P[:, J["L_hip"]] - P[:, J["R_hip"]], f, lat))
    yaw_t = np.unwrap(_yaw(P[:, J["L_shoulder"]] - P[:, J["R_shoulder"]], f, lat))
    d = np.degrees(yaw_t - yaw_p)
    out["axial_rot_range"] = float(np.percentile(d, 95) - np.percentile(d, 5))
    rel = np.angle(np.exp(1j * (_phase(yaw_t, fps) - _phase(yaw_p, fps))))
    out["trunk_pelvis_relph"] = float(np.degrees(np.mean(np.abs(rel))))
    # speed and cadence
    leg = np.median(np.linalg.norm(P[:, J["L_knee"]] - P[:, J["L_hip"]], axis=1)
                    + np.linalg.norm(P[:, J["L_ankle"]] - P[:, J["L_knee"]], axis=1))
    out["speed"] = float(np.mean(np.einsum("ti,ti->t", np.gradient(pel, axis=0) * fps, f)) / leg)
    x = _bandpass(th["L"] - th["R"], fps); F = np.abs(np.fft.rfft(x)); fr = np.fft.rfftfreq(T, 1 / fps)
    out["cadence"] = float(2 * 60 * fr[np.argmax(F)])        # 2 steps per stride
    out["n_frames"] = T
    return out
