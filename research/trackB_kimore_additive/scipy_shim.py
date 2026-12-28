"""Minimal numpy stand-ins for the three scipy functions erp.py uses
(interp1d linear, hilbert, savgol_filter mode='interp'), so the project's
erp.py runs unchanged without installing scipy here."""
import sys, types
import numpy as np

def interp1d(x, y, axis=-1):
    y = np.moveaxis(np.asarray(y), axis, -1)
    def f(xn):
        idx = np.clip(np.searchsorted(x, xn) - 1, 0, len(x) - 2)
        w = (xn - x[idx]) / (x[idx + 1] - x[idx])
        out = y[..., idx] * (1 - w) + y[..., idx + 1] * w
        return np.moveaxis(out, -1, axis)
    return f

def hilbert(x, axis=-1):
    x = np.moveaxis(np.asarray(x, float), axis, -1)
    N = x.shape[-1]
    Xf = np.fft.fft(x, axis=-1)
    h = np.zeros(N)
    if N % 2 == 0:
        h[0] = h[N // 2] = 1; h[1:N // 2] = 2
    else:
        h[0] = 1; h[1:(N + 1) // 2] = 2
    return np.moveaxis(np.fft.ifft(Xf * h, axis=-1), -1, axis)

def savgol_filter(x, w, poly, deriv=0, axis=-1):
    x = np.moveaxis(np.asarray(x, float), axis, -1)
    half = w // 2
    t = np.arange(-half, half + 1)
    A = np.vander(t, poly + 1, increasing=True)          # (w, poly+1)
    P = np.linalg.pinv(A)                                 # (poly+1, w)
    import math
    coef = P[deriv] * math.factorial(deriv)               # weights for centre
    T = x.shape[-1]
    out = np.empty_like(x)
    from numpy.lib.stride_tricks import sliding_window_view
    win = sliding_window_view(x, w, axis=-1)              # (..., T-w+1, w)
    out[..., half:T - half] = win @ coef
    # edges: polynomial fitted to first / last window (scipy mode='interp')
    for sl, tt in ((slice(0, w), np.arange(0, half) - half), (slice(T - w, T), np.arange(1, half + 1))):
        c = x[..., sl] @ P.T                              # (..., poly+1) coeffs around window centre
        if deriv:
            c = np.stack([c[..., k] * math.factorial(k) / math.factorial(k - deriv) if k >= deriv else 0 * c[..., k]
                          for k in range(poly + 1)], -1)
            c = np.concatenate([c[..., deriv:], np.zeros(c.shape[:-1] + (deriv,))], -1)
        V = np.vander(tt, poly + 1, increasing=True)      # (half, poly+1)
        vals = c @ V.T
        if sl.start == 0:
            out[..., :half] = vals
        else:
            out[..., T - half:] = vals
    return np.moveaxis(out, -1, axis)

scipy = types.ModuleType("scipy")
si = types.ModuleType("scipy.interpolate"); si.interp1d = interp1d
ss = types.ModuleType("scipy.signal"); ss.hilbert = hilbert; ss.savgol_filter = savgol_filter
scipy.interpolate, scipy.signal = si, ss
sys.modules.update({"scipy": scipy, "scipy.interpolate": si, "scipy.signal": ss})
