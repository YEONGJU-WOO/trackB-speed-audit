"""Phone video (frontal: walk toward the camera, turn, walk away) -> MediaPipe world pose -> straight-walk segments
in the lab_confirm / cnuh_subtypes input format. Runs on the lab computer; nothing leaves it.

Needs: pip install mediapipe (Tasks API) and the official model file pose_landmarker_heavy.task
(MediaPipe "Pose landmarker" model page). On Linux servers MediaPipe also needs the system library libEGL (libegl1).

Segments (fixed rule, decided before any CNUH data): facing = sign of image x(left shoulder) - x(right shoulder)
(+ = facing the camera, - = facing away); a straight segment is a run of >= 60 frames with one facing sign and a
monotone change of body size in the image (shoulder width); 10 frames are trimmed at each end to drop the turn.
Writes <out_dir>/walks/<video>_<toward|away>.npy (T, 33, 3) world landmarks and appends rows to <out_dir>/meta_rows.csv
(walk_id, subject, fps, n_frames, est_steps, cadence_2d, approach_speed_bh, f_px, f_assumed); copy those rows into
meta.csv and add group / updrs yourself. Without a measured distance, put approach_speed_bh (body heights per second,
approximate, see speed_proxies.py) in the speed column, the same for every walk.
Usage: python -I video_to_walks.py <video> <subject_id> <model.task> <out_dir>"""
import os, sys, csv
import numpy as np


def extract(video, model):
    import cv2, mediapipe as mp
    from mediapipe.tasks import python as mpt
    from mediapipe.tasks.python import vision
    opt = vision.PoseLandmarkerOptions(base_options=mpt.BaseOptions(model_asset_buffer=open(model, "rb").read()),
                                       running_mode=vision.RunningMode.VIDEO, num_poses=1)
    cap = cv2.VideoCapture(video); fps = cap.get(cv2.CAP_PROP_FPS) or 30.0; Wl, Il = [], []
    size = (int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    with vision.PoseLandmarker.create_from_options(opt) as lm:
        t = 0
        while True:
            ok, fr = cap.read()
            if not ok:
                break
            res = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)),
                                      int(round(t * 1000 / fps))); t += 1
            if res.pose_world_landmarks:
                Wl.append([[p.x, p.y, p.z] for p in res.pose_world_landmarks[0]]); Il.append([[p.x, p.y] for p in res.pose_landmarks[0]])
            else:
                Wl.append(np.full((33, 3), np.nan)); Il.append(np.full((33, 2), np.nan))
    return np.array(Wl), np.array(Il), fps, size


def segments(I, min_len=60, trim=10):
    face = np.sign(np.nan_to_num(I[:, 11, 0] - I[:, 12, 0]))
    size = np.abs(I[:, 11, 0] - I[:, 12, 0]); out = []; s = 0
    for t in range(1, len(face) + 1):
        if t == len(face) or face[t] != face[s]:
            a, b = s + trim, t - trim
            if b - a >= min_len and face[s] != 0:
                k = np.polyfit(np.arange(b - a), size[a:b], 1)[0]
                kind = "toward" if face[s] > 0 else "away"
                if (kind == "toward" and k > 0) or (kind == "away" and k < 0):
                    out.append((kind, a, b))
            s = t
    return out


def est_steps(Wd):
    d = Wd[:, 27, 2] - Wd[:, 28, 2]; d = np.convolve(d, np.ones(5) / 5, mode="same")
    return int(np.sum(np.diff(np.sign(d - np.median(d))) != 0))


def main(video, subject, model, out):
    os.makedirs(os.path.join(out, "walks"), exist_ok=True)
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from speed_proxies import from_mediapipe
    Wl, Il, fps, (wpx, hpx) = extract(video, model); base = os.path.splitext(os.path.basename(video))[0]
    f_px = float(os.environ["F_PX"]) if os.environ.get("F_PX") else None   # focal length in pixels, if known
    rows = []
    for kind, a, b in segments(Il):
        wid = f"{subject}_{base}_{kind}"; np.save(os.path.join(out, "walks", wid + ".npy"), Wl[a:b].astype(np.float32))
        np.save(os.path.join(out, "walks", wid + "_img.npy"), Il[a:b].astype(np.float32))   # for apply_encoders_lab.py
        px = from_mediapipe(Il[a:b], fps, wpx, hpx, f_px)
        rows.append(dict(walk_id=wid, subject=subject, fps=fps, n_frames=b - a, est_steps=est_steps(Wl[a:b]),
                         cadence_2d=round(px["cadence_2d"], 1), approach_speed_bh=round(px["approach_speed_bh"], 3),
                         f_px=round(px["f_px"]), f_assumed=px["f_assumed"], width=wpx, height=hpx))
    path = os.path.join(out, "meta_rows.csv"); new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["walk_id", "subject", "fps", "n_frames", "est_steps", "cadence_2d",
                                          "approach_speed_bh", "f_px", "f_assumed", "width", "height"])
        if new:
            w.writeheader()
        w.writerows(rows)
    print(video, "frames", len(Wl), "segments", [(r["walk_id"], r["n_frames"], r["est_steps"]) for r in rows])


if __name__ == "__main__":
    main(*sys.argv[1:5])
