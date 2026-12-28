"""SMPL pose parameters -> 24 joint positions by forward kinematics, no SMPL model file.
CARE-PD on Hugging Face ships only SMPL pose/trans with beta = 0. The ERP features use
only bone *directions* and the PD concepts are normalised by limb length, so a rest
skeleton with approximately right bone directions and lengths is enough. REST below is an
approximate SMPL neutral T-pose (metres, parent-relative, +x = body left, +y = up,
+z = facing direction). If an exact h36m export becomes available, prefer it."""
import numpy as np

NAMES = ["pelvis", "L_hip", "R_hip", "spine1", "L_knee", "R_knee", "spine2", "L_ankle", "R_ankle",
         "spine3", "L_foot", "R_foot", "neck", "L_collar", "R_collar", "head", "L_shoulder",
         "R_shoulder", "L_elbow", "R_elbow", "L_wrist", "R_wrist", "L_hand", "R_hand"]
PARENTS = [-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21]
J = {n: i for i, n in enumerate(NAMES)}
REST = np.array([
    [0, 0, 0], [0.06, -0.09, 0], [-0.06, -0.09, 0], [0, 0.11, -0.01],
    [0.04, -0.38, 0], [-0.04, -0.38, 0], [0, 0.14, 0], [0, -0.40, -0.04], [0, -0.40, -0.04],
    [0, 0.06, 0.02], [0.02, -0.06, 0.12], [-0.02, -0.06, 0.12], [0, 0.21, -0.03],
    [0.08, 0.12, -0.01], [-0.08, 0.12, -0.01], [0, 0.09, 0.05], [0.12, 0.04, -0.01],
    [-0.12, 0.04, -0.01], [0.26, 0, -0.01], [-0.26, 0, -0.01], [0.25, 0, 0], [-0.25, 0, 0],
    [0.08, 0, 0], [-0.08, 0, 0]], dtype=np.float64)
# chains for the project's ERP code (bones = consecutive pairs)
KINEMATIC_TREE = [[0, 3, 6, 9, 12, 15], [0, 1, 4, 7, 10], [0, 2, 5, 8, 11],
                  [9, 13, 16, 18, 20], [9, 14, 17, 19, 21]]


def aa_to_rotmat(aa):
    """axis-angle (..., 3) -> rotation matrices (..., 3, 3), Rodrigues."""
    th = np.linalg.norm(aa, axis=-1, keepdims=True)
    k = aa / np.maximum(th, 1e-12)
    kx, ky, kz = k[..., 0], k[..., 1], k[..., 2]
    Z = np.zeros_like(kx)
    K = np.stack([Z, -kz, ky, kz, Z, -kx, -ky, kx, Z], -1).reshape(aa.shape[:-1] + (3, 3))
    s, c = np.sin(th)[..., None], np.cos(th)[..., None]
    return np.eye(3) + s * K + (1 - c) * (K @ K)


def as_pose24(pose):
    """Accept (T,72), (T,66), (T,24,3) or (T,22,3) axis-angle; return (T,24,3)."""
    p = np.asarray(pose, dtype=np.float64)
    if p.ndim == 2:
        if p.shape[1] % 3:
            raise ValueError(f"unexpected pose shape {p.shape}")
        p = p.reshape(len(p), -1, 3)
    if p.shape[1] < 24:
        p = np.concatenate([p, np.zeros((len(p), 24 - p.shape[1], 3))], 1)
    return p[:, :24]


def fk(pose, trans=None):
    """Joint positions (T, 24, 3) in the data's world frame."""
    R = aa_to_rotmat(as_pose24(pose))                       # local rotations (T,24,3,3)
    T = R.shape[0]
    G = np.zeros((T, 24, 3, 3)); P = np.zeros((T, 24, 3))
    G[:, 0] = R[:, 0]
    for j in range(1, 24):
        p = PARENTS[j]
        G[:, j] = G[:, p] @ R[:, j]
        P[:, j] = P[:, p] + np.einsum("tij,j->ti", G[:, p], REST[j])
    if trans is not None:
        P = P + np.asarray(trans, dtype=np.float64).reshape(T, 1, 3)
    return P


if __name__ == "__main__":
    z = np.zeros((2, 72))
    P = fk(z)
    # rest pose: left joints have x > 0
    assert P[0, J["L_wrist"], 0] > 0.5 and P[0, J["R_wrist"], 0] < -0.5
    # 90 deg flexion of the left hip about +x moves the left ankle forward (+z)
    a = np.zeros((1, 24, 3)); a[0, J["L_hip"], 0] = -np.pi / 2
    Q = fk(a)
    print("rest L_ankle", P[0, J["L_ankle"]].round(3), "flexed L_ankle", Q[0, J["L_ankle"]].round(3))
