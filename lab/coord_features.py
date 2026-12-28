"""ERP coordination features for one walk (numpy only, standalone; shared by the CARE-PD analysis
and the CNUH lab script). Follows PLAN.md section 2.

Signals (10): sagittal angles L/R arm (upper arm vs trunk), hip, knee, ankle (IEEE Access ERP
definition, as lab_confirm.py) + horizontal-plane yaw of the thorax (shoulder line) and pelvis
(hip line). Coordinates resampled to 30 fps, Hampel then Savitzky-Golay (9, 2). Each signal is
normalised over the whole walk (IQR then min-max to [-1, 1]); phase = atan2(angle, velocity).
Pair statistics are computed in non-overlapping 2.0 s windows (60 frames) and summed, so that
walk length does not bias PLV. Walks shorter than one window give no windows."""
import numpy as np

FPS = 30.0
WIN = 60
UP = np.array([0.0, 1.0, 0.0])
NEED = ["pelvis", "L_hip", "R_hip", "L_knee", "R_knee", "L_ankle", "R_ankle", "L_foot", "R_foot",
        "L_shoulder", "R_shoulder", "L_elbow", "R_elbow"]
LAYOUTS = {
    "smpl24": {"pelvis": 0, "L_hip": 1, "R_hip": 2, "L_knee": 4, "R_knee": 5, "L_ankle": 7, "R_ankle": 8, "L_foot": 10,
               "R_foot": 11, "L_shoulder": 16, "R_shoulder": 17, "L_elbow": 18, "R_elbow": 19},
    # MediaPipe Pose (person's own left/right); pelvis = mid-hip; foot = foot_index (toe tip)
    "mediapipe33": {"L_hip": 23, "R_hip": 24, "L_knee": 25, "R_knee": 26, "L_ankle": 27, "R_ankle": 28, "L_foot": 31,
                    "R_foot": 32, "L_shoulder": 11, "R_shoulder": 12, "L_elbow": 13, "R_elbow": 14},
}
J = {n: i for i, n in enumerate(NEED)}
SIG = ["L_arm", "R_arm", "L_hip", "R_hip", "L_knee", "R_knee", "L_ankle", "R_ankle", "thorax_yaw", "pelvis_yaw"]
SIG_KO = {"L_arm": "왼팔", "R_arm": "오른팔", "L_hip": "왼 고관절", "R_hip": "오른 고관절", "L_knee": "왼 무릎",
          "R_knee": "오른 무릎", "L_ankle": "왼 발목", "R_ankle": "오른 발목", "thorax_yaw": "흉곽 회전", "pelvis_yaw": "골반 회전"}
S = {n: i for i, n in enumerate(SIG)}
# pair types for the person-level subtype features (PLAN 4); each is a list of (a, b) averaged
PAIR_TYPES = {
    "hip_knee": [("L_hip", "L_knee"), ("R_hip", "R_knee")],
    "knee_ankle": [("L_knee", "L_ankle"), ("R_knee", "R_ankle")],
    "hip_hip": [("L_hip", "R_hip")],
    "arm_arm": [("L_arm", "R_arm")],
    "arm_opp_leg": [("L_arm", "R_hip"), ("R_arm", "L_hip")],
    "thorax_pelvis": [("thorax_yaw", "pelvis_yaw")],
}
PAIR_KO = {"hip_knee": "고관절–무릎", "knee_ankle": "무릎–발목", "hip_hip": "좌우 고관절", "arm_arm": "좌우 팔",
           "arm_opp_leg": "팔–반대쪽 다리", "thorax_pelvis": "흉곽–골반 회전"}
STATS = ["plv", "relph", "jitter"]
STAT_KO = {"plv": "위상 고정(PLV)", "relph": "평균 상대 위상", "jitter": "흔들림"}


def to_canonical(X, layout, up):
    X = np.asarray(X, float); P = np.zeros((len(X), len(NEED), 3))
    for n in NEED:
        if n in layout: P[:, J[n]] = X[:, layout[n]]
    if "pelvis" not in layout: P[:, J["pelvis"]] = (P[:, J["L_hip"]] + P[:, J["R_hip"]]) / 2
    if up == "-y": P = P * np.array([1.0, -1.0, -1.0])
    elif up == "z": P = P[:, :, [0, 2, 1]] * np.array([1.0, 1.0, -1.0])
    elif up != "y": raise ValueError("--up must be y, -y or z")
    return P


def heading_frame(P):
    hip = P[:, J["L_hip"]] - P[:, J["R_hip"]]; hip = hip.copy(); hip[:, 1] = 0
    face = np.cross(hip, UP); face /= np.linalg.norm(face, axis=1, keepdims=True) + 1e-9
    k = max(3, len(P) // 10); ker = np.ones(k) / k
    f = np.stack([np.convolve(face[:, i], ker, mode="same") for i in range(3)], 1)
    f[:, 1] = 0; f /= np.linalg.norm(f, axis=1, keepdims=True) + 1e-9
    return f, np.cross(UP, f)


def _yaw(vec, f, lat): return np.arctan2(-np.einsum("ti,ti->t", vec, f), np.einsum("ti,ti->t", vec, lat))


def _bandpass(x, fps, lo=0.3, hi=3.0):
    x = x - x.mean(); n = len(x); fr = np.fft.rfftfreq(n, 1 / fps); X = np.fft.rfft(x); X[(fr < lo) | (fr > hi)] = 0
    return np.fft.irfft(X, n)


def hampel(x, k=3, n_sigma=3.0):
    T = len(x); y = x.copy(); pad = np.pad(x, ((k, k), (0, 0)), mode="edge")
    win = np.stack([pad[i:i + T] for i in range(2 * k + 1)], 0); med = np.median(win, 0)
    mad = 1.4826 * np.median(np.abs(win - med), 0); bad = np.abs(x - med) > n_sigma * mad; y[bad] = med[bad]; return y


def savgol(x, w=9, p=2):
    w = min(w, len(x) - (1 - len(x) % 2)); w = max(w, p + 2 + (p % 2 == 0)); w += (w % 2 == 0); h = w // 2
    c = np.linalg.pinv(np.vander(np.arange(-h, h + 1), p + 1, increasing=True))[0]
    pad = np.concatenate([x[h:0:-1], x, x[-2:-h - 2:-1]], 0)
    return np.stack([np.convolve(pad[:, j], c[::-1], mode="valid") for j in range(x.shape[1])], 1)


def norm_pm1(x):
    q1, q3 = np.percentile(x, [25, 75], axis=0); rb = (x - q1) / np.maximum(q3 - q1, 1e-9)
    lo, hi = rb.min(0), rb.max(0); return 2 * (rb - lo) / np.maximum(hi - lo, 1e-9) - 1


def signals(Q):
    """Q: (T, len(NEED), 3) filtered, 30 fps. Returns (T, 10) angles (rad)."""
    f, lat = heading_frame(Q)
    def v2(a, b): v = Q[:, J[b]] - Q[:, J[a]]; return np.stack([np.einsum("ti,ti->t", v, f), v @ UP], 1)
    def ang(a, b): return np.arctan2(a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0], (a * b).sum(1))
    d = {}
    for s in "LR":
        trunk, thigh = v2(f"{s}_shoulder", f"{s}_hip"), v2(f"{s}_hip", f"{s}_knee")
        shank, foot, arm = v2(f"{s}_knee", f"{s}_ankle"), v2(f"{s}_ankle", f"{s}_foot"), v2(f"{s}_shoulder", f"{s}_elbow")
        d[f"{s}_arm"], d[f"{s}_hip"] = ang(trunk, arm), ang(trunk, thigh)
        d[f"{s}_knee"], d[f"{s}_ankle"] = -ang(thigh, shank), ang(shank, foot)
    d["thorax_yaw"] = _yaw(Q[:, J["L_shoulder"]] - Q[:, J["R_shoulder"]], f, lat)
    d["pelvis_yaw"] = _yaw(Q[:, J["L_hip"]] - Q[:, J["R_hip"]], f, lat)
    return np.stack([np.unwrap(d[n]) for n in SIG], 1)


def speed_cadence(P, fps):
    """Same definitions as trackB_carepd/pd_concepts.py: pelvis forward speed / leg length (1/s);
    cadence from the dominant frequency of the thigh-angle difference (steps/min)."""
    f, _ = heading_frame(P)
    leg = np.median(np.linalg.norm(P[:, J["L_knee"]] - P[:, J["L_hip"]], axis=1) + np.linalg.norm(P[:, J["L_ankle"]] - P[:, J["L_knee"]], axis=1))
    sp = float(np.mean(np.einsum("ti,ti->t", np.gradient(P[:, J["pelvis"]], axis=0) * fps, f)) / leg)
    th = {}
    for s in "LR":
        v = P[:, J[f"{s}_knee"]] - P[:, J[f"{s}_hip"]]; th[s] = np.arctan2(np.einsum("ti,ti->t", v, f), -(v @ UP))
    x = _bandpass(th["L"] - th["R"], fps); F = np.abs(np.fft.rfft(x)); fr = np.fft.rfftfreq(len(x), 1 / fps)
    return sp, float(2 * 60 * fr[np.argmax(F)]), float(leg)


def walk(P, fps):
    """P: (T, len(NEED), 3) canonical (y up). Returns dict with window sums of PLV (10x10),
    complex mean (10x10), jitter (10x10), the number of windows, per-signal ROM, speed, cadence."""
    T = max(20, int(round(len(P) / fps * FPS))); t0, t1 = np.linspace(0, 1, len(P)), np.linspace(0, 1, T)
    Q = P.reshape(len(P), -1); Q = np.stack([np.interp(t1, t0, Q[:, i]) for i in range(Q.shape[1])], 1)
    Q = savgol(hampel(Q, 3), 9, 2).reshape(T, len(NEED), 3)
    A = signals(Q); V = np.gradient(A, 1.0 / FPS, axis=0); phi = np.arctan2(norm_pm1(A), norm_pm1(V))
    n = len(SIG); nw = T // WIN
    plv = np.zeros((n, n)); cm = np.zeros((n, n), complex); jit = np.zeros((n, n)); plv_w = np.zeros((nw, n, n))
    for w in range(nw):
        ph = phi[w * WIN:(w + 1) * WIN]; E = np.exp(1j * ph)
        C = (E[:, :, None] * np.conj(E[:, None, :])).mean(0)           # mean exp(i(phi_a - phi_b))
        D = ph[:, :, None] - ph[:, None, :]; dD = np.angle(np.exp(1j * np.diff(D, axis=0)))
        plv += np.abs(C); cm += C; jit += dD.std(0); plv_w[w] = np.abs(C)
    sp, cad, leg = speed_cadence(P, fps)
    rom = np.degrees(np.percentile(A, 95, 0) - np.percentile(A, 5, 0))
    return {"n_win": nw, "plv": plv, "plv_w": plv_w, "cm": cm, "jit": jit, "speed": sp, "cadence": cad, "leg": leg, "rom": rom, "T30": T}


def pair_features(plv, cm, jit, nwin):
    """Average window sums -> 18 subtype features (dict). relph is raw circular mean in degrees."""
    out = {}
    for k, prs in PAIR_TYPES.items():
        out[f"{k}:plv"] = float(np.mean([plv[S[a], S[b]] for a, b in prs]) / nwin)
        out[f"{k}:jitter"] = float(np.mean([jit[S[a], S[b]] for a, b in prs]) / nwin)
        out[f"{k}:relph"] = float(np.degrees(np.angle(np.mean([cm[S[a], S[b]] for a, b in prs]))))
    return out


def module_count(W, kmax=5):
    """W: (n, n) PLV, diagonal ignored. Eigengap of D^-1/2 W D^-1/2; partition by average linkage
    on 1 - PLV cut to k groups. Returns k, labels."""
    W = W.copy(); np.fill_diagonal(W, 0.0); d = W.sum(1); M = W / np.sqrt(np.outer(d, d) + 1e-12)
    lam = np.sort(np.linalg.eigvalsh(M))[::-1]; gaps = lam[:kmax] - lam[1:kmax + 1]; k = int(np.argmax(gaps)) + 1
    return k, avg_linkage(1 - W, k)


def avg_linkage(Dm, k):
    n = len(Dm); cl = [[i] for i in range(n)]; D = Dm.copy().astype(float); np.fill_diagonal(D, np.inf)
    while len(cl) > k:
        m = len(cl); best = (np.inf, 0, 1)
        for i in range(m):
            for j in range(i + 1, m):
                v = np.mean([Dm[a, b] for a in cl[i] for b in cl[j]])
                if v < best[0]: best = (v, i, j)
        _, i, j = best; cl[i] = cl[i] + cl[j]; del cl[j]
    lab = np.zeros(n, int)
    for c, mem in enumerate(sorted(cl, key=min)):
        lab[mem] = c
    return lab
