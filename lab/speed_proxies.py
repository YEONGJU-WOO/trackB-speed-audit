"""Speed proxies from a frontal phone video when walking distance was not measured (numpy only).

All inputs are 2D image landmarks in pixels (T, K, 2), x right, y down, from one straight segment of walking toward
or away from the camera. Nothing here uses MediaPipe world coordinates, whose origin is the hip and which therefore
carry no forward travel.

cadence_2d(L_ankle, R_ankle, height_px, fps)
    Stride time = lag of the first autocorrelation peak (0.6-2.2 s) of the left-minus-right ankle vertical position
    divided by apparent body height (detrended). Cadence = 120 / stride time, steps per minute.
approach_speed_bh(height_px, fps, f_px)
    Pinhole camera: apparent height h = f * H / Z, so 1/h = Z / (f H) and |dZ/dt| / H = f * |d(1/h)/dt|.
    The slope of 1/h over time (robust line fit) times f gives speed in "body heights per second", where body
    height is the shoulder-to-ankle height used for h. f_px is the focal length in pixels; when unknown, the default
    assumes a typical phone main camera (26 mm equivalent, so f = 0.72 x the long side of the frame). The value is
    APPROXIMATE: a wrong f scales every value by the same factor (ranks within one camera setup are unaffected),
    and lens zoom, camera tilt or a person not walking straight at the camera bias it.
body_height_px(shoulders, ankles)
    Vertical pixel distance between shoulder midpoint and ankle midpoint, per frame.
"""
import numpy as np

PHONE_F_RATIO = 0.72          # f_px / long side of the frame for a 26 mm-equivalent phone camera


def body_height_px(sh_l, sh_r, an_l, an_r):
    return np.abs((sh_l[:, 1] + sh_r[:, 1]) / 2 - (an_l[:, 1] + an_r[:, 1]) / 2)


def _detrend(x):
    t = np.arange(len(x)); ok = np.isfinite(x)
    if ok.sum() < 3:
        return np.zeros_like(x)
    b = np.polyfit(t[ok], x[ok], 2); y = x - np.polyval(b, t); y[~ok] = 0
    return y


def cadence_2d(an_l, an_r, h, fps, lo=0.6, hi=2.2):
    s = _detrend((an_l[:, 1] - an_r[:, 1]) / np.maximum(h, 1e-6))
    s = np.convolve(s, np.ones(3) / 3, mode="same"); n = len(s)
    a = np.correlate(s, s, mode="full")[n - 1:] / (np.arange(n, 0, -1) * (s @ s / n) + 1e-12)
    L0, L1 = int(lo * fps), min(int(hi * fps), n - 2)
    if L1 <= L0 + 2:
        return np.nan, np.nan
    seg = a[L0:L1]; pk = [i for i in range(1, len(seg) - 1) if seg[i] >= seg[i - 1] and seg[i] >= seg[i + 1]]
    if not pk:
        return np.nan, np.nan
    i = max(pk, key=lambda j: seg[j]); stride = (L0 + i) / fps
    return 120.0 / stride, stride


def approach_speed_bh(h, fps, f_px):
    t = np.arange(len(h)) / fps; ok = np.isfinite(h) & (h > 1)
    if ok.sum() < 10:
        return np.nan
    y = 1.0 / h[ok]; tt = t[ok]
    slopes = []                                    # Theil-Sen slope (robust to a few bad frames)
    idx = np.arange(len(y)); step = max(1, len(y) // 60)
    for i in idx[::step]:
        d = tt - tt[i]; m = d > 0.2
        slopes += list((y[m] - y[i]) / d[m])
    return float(f_px * abs(np.median(slopes)))


def default_f(width, height):
    return PHONE_F_RATIO * max(width, height)


def from_mediapipe(img_xy, fps, width, height, f_px=None):
    """img_xy: (T, 33, 2) normalised MediaPipe image landmarks for one straight segment."""
    P = img_xy * np.array([width, height])
    h = body_height_px(P[:, 11], P[:, 12], P[:, 27], P[:, 28])
    cad, stride = cadence_2d(P[:, 27], P[:, 28], h, fps)
    return dict(cadence_2d=cad, stride_time_2d=stride,
                approach_speed_bh=approach_speed_bh(h, fps, f_px or default_f(width, height)),
                f_px=f_px or default_f(width, height), f_assumed=f_px is None,
                body_height_px_start=float(np.nanmedian(h[:10])), body_height_px_end=float(np.nanmedian(h[-10:])))
