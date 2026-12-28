"""End-to-end check on synthetic SMPL walks where the truth is known:
severity s in {0..3} lowers arm swing, makes one arm swing less than the other,
adds left-right timing jitter, makes thorax and pelvis rotate more in phase and slows walking.
Writes the walks as a CARE-PD-shaped pickle, then runs extract + checkpoint on it."""
import os, sys, pickle, json, tempfile, subprocess
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from smpl_fk import J


def rot(axis, a):
    c, s = np.cos(a), np.sin(a); i = "xyz".index(axis); R = np.eye(3)
    j, k = [(1, 2), (0, 2), (0, 1)][i]
    R[j, j], R[j, k], R[k, j], R[k, k] = c, -s, s, c
    if i == 1: R[0, 2], R[2, 0] = s, -s
    return R


def aa(R):
    th = np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))
    if th < 1e-8: return np.zeros(3)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return th / (2 * np.sin(th)) * v


def walk(sev, rng, fps=30, T=240):
    t = np.arange(T) / fps; w = 2 * np.pi * (0.95 - 0.08 * sev + 0.05 * rng.standard_normal())
    jit = np.cumsum(rng.standard_normal(T)) * 0.02 * sev; jit -= jit.mean()
    ph = w * t + rng.uniform(0, 2 * np.pi)
    A, B = 0.45, (0.55 - 0.1 * sev) * (1 + 0.1 * rng.standard_normal())
    weak = rng.integers(2); BL, BR = (B * (1 - 0.18 * sev), B) if weak == 0 else (B, B * (1 - 0.18 * sev))
    phi_ax = np.pi - 0.7 * sev
    pose = np.zeros((T, 24, 3))
    for i in range(T):
        hl, hr = A * np.sin(ph[i]), A * np.sin(ph[i] + np.pi + jit[i])
        pose[i, 0] = aa(rot("y", 0.12 * np.sin(ph[i])))
        pose[i, J["L_hip"]] = aa(rot("x", -hl)); pose[i, J["R_hip"]] = aa(rot("x", -hr))
        pose[i, J["L_knee"]] = aa(rot("x", 0.6 * max(0, np.sin(ph[i] + 0.5))))
        pose[i, J["R_knee"]] = aa(rot("x", 0.6 * max(0, np.sin(ph[i] + np.pi + 0.5 + jit[i]))))
        pose[i, J["spine3"]] = aa(rot("y", 0.15 * np.sin(ph[i] + phi_ax) - 0.12 * np.sin(ph[i])))
        pose[i, J["L_shoulder"]] = aa(rot("x", -BL * np.sin(ph[i] + np.pi + jit[i])) @ rot("z", -1.35))
        pose[i, J["R_shoulder"]] = aa(rot("x", -BR * np.sin(ph[i])) @ rot("z", 1.35))
    pose += 0.01 * rng.standard_normal(pose.shape)
    trans = np.zeros((T, 3)); trans[:, 2] = (1.1 - 0.2 * sev) * t; trans[:, 1] = 0.9
    return dict(pose=pose.reshape(T, 72).astype(np.float32), trans=trans.astype(np.float32),
                beta=np.zeros(10, np.float32), fps=fps, UPDRS_GAIT=int(sev), medication=None, other=None)


if __name__ == "__main__":
    rng = np.random.default_rng(1); d = sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp()
    for c in ["3DGait", "BMCLab", "PD-GaM", "T-SDU-PD"]:
        data = {}
        for s in range(12):
            sev = int(rng.integers(0, 4)); data[f"S{s}"] = {f"W{k}": walk(sev, rng) for k in range(3)}
        pickle.dump(data, open(os.path.join(d, f"{c}_canonical.pkl"), "wb"))
    here = os.path.dirname(os.path.abspath(__file__))
    subprocess.run([sys.executable, "-I", os.path.join(here, "extract_carepd.py"), d, d + "/out"], check=True)
    subprocess.run([sys.executable, "-I", os.path.join(here, "checkpoint_b1.py"), d + "/out/records.json", d + "/out/b1.json"], check=True)
    r = json.load(open(d + "/out/records.json"))
    for s in range(4):
        sel = [x for x in r if x["updrs"] == s]
        print(s, {k: round(float(np.mean([x[k] for x in sel])), 3) for k in
                  ["arm_swing_min", "arm_swing_asym", "pci", "trunk_pelvis_relph", "axial_rot_range", "speed", "cadence", "leg_relphase_deg"]})
