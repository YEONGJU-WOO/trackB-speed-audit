"""Masked skeleton transformer autoencoder (E10). Same interface as the notebook's MaskAE:
forward(x, m) -> reconstruction (N,6,T,V); enc(x7, pool=False) -> (N,C,Tp,V)."""
import numpy as np, torch, torch.nn as nn


class TFMaskAE(nn.Module):
    def __init__(s, V=22, T=128, P=16, C=6, d=128, layers=4, heads=4):
        super().__init__(); s.V, s.T, s.P, s.C, s.Tp = V, T, P, C, T // P
        s.inp = nn.Linear(C * P, d); s.mask_tok = nn.Parameter(torch.zeros(d))
        s.jemb = nn.Parameter(torch.randn(V, d) * 0.02); s.pemb = nn.Parameter(torch.randn(s.Tp, d) * 0.02)
        s.norm_in = nn.LayerNorm(C * P)
        s.enc_l = nn.TransformerEncoder(nn.TransformerEncoderLayer(d, heads, 4 * d, 0.1, batch_first=True, norm_first=True), layers)
        s.out = nn.Linear(d, C * P)

    def tokens(s, x):                      # x (N,C,T,V) -> (N, V*Tp, C*P)
        n = x.shape[0]
        return x.reshape(n, s.C, s.Tp, s.P, s.V).permute(0, 4, 2, 1, 3).reshape(n, s.V * s.Tp, s.C * s.P)

    def encode(s, x, m):                   # m (N,1,1,V) 1 = hidden
        n = x.shape[0]; h = s.inp(s.norm_in(s.tokens(x)))
        hid = m.reshape(n, s.V, 1).expand(-1, -1, s.Tp).reshape(n, -1, 1)
        h = h * (1 - hid) + s.mask_tok * hid
        h = h + (s.jemb[:, None, :] + s.pemb[None, :, :]).reshape(1, -1, h.shape[-1])
        return s.enc_l(h)                  # (N, V*Tp, d)

    def forward(s, x, m):
        n = x.shape[0]; o = s.out(s.encode(x, m))                       # (N, V*Tp, C*P)
        return o.reshape(n, s.V, s.Tp, s.C, s.P).permute(0, 3, 2, 4, 1).reshape(n, s.C, s.T, s.V)

    class _Enc:
        def __init__(s, outer): s.o = outer
        def __call__(s, x7, pool=False):
            x, mk = x7[:, :6], x7[:, 6:7, :1, :]
            h = s.o.encode(x, mk); n = x.shape[0]
            return h.reshape(n, s.o.V, s.o.Tp, -1).permute(0, 3, 2, 1)   # (N, d, Tp, V)

    @property
    def enc(s): return TFMaskAE._Enc(s)


def make_train(DEV, batches, V):
    def train_tf(Xn, seed, epochs):
        torch.manual_seed(seed); rng = np.random.default_rng(seed); m = TFMaskAE(V=V, T=Xn.shape[2]).to(DEV)
        opt = torch.optim.AdamW(m.parameters(), 1e-3, weight_decay=1e-4); X = torch.tensor(Xn)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, max(1, epochs))
        for ep in range(epochs):
            m.train()
            for b in batches(len(X), 32, True, rng):
                x = X[b].to(DEV); mk = (torch.rand(len(b), 1, 1, V, device=DEV) < 0.3).float()
                loss = (((m(x, mk) - x) ** 2) * mk).sum() / (mk.sum() * x.shape[1] * x.shape[2] + 1e-6)
                opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
            sched.step()
        m.eval(); return m
    return train_tf
