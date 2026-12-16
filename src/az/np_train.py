"""NumPy trainer for the AlphaZero net (src/az/net.py) - the same losses as
the PyTorch trainer in src/az/train.py (policy cross-entropy over each
position's legal moves + 2 x value MSE, Adam, weight decay 1e-5), with the
gradients written out by hand. Used when PyTorch is not installed (or with
`train.py --numpy`), so the self-play loop runs on any CPU machine.
"""
from __future__ import annotations

import numpy as np

from src.az.encode import HASH_DIM


class _Adam:
    def __init__(self, params, lr, wd=1e-5, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.wd, self.b1, self.b2, self.eps = lr, wd, b1, b2, eps
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t = 0

    def step(self, params, grads):
        self.t += 1
        c1 = 1 - self.b1 ** self.t
        c2 = 1 - self.b2 ** self.t
        for k, g in grads.items():
            g = g + self.wd * params[k]
            if k == "E":
                g[HASH_DIM] = 0.0                  # padding row stays 0
            self.m[k] = self.b1 * self.m[k] + (1 - self.b1) * g
            self.v[k] = self.b2 * self.v[k] + (1 - self.b2) * g * g
            params[k] -= self.lr * (self.m[k] / c1) / (np.sqrt(self.v[k] / c2) + self.eps)


def _trunk(p, x):
    a1 = x @ p["W1"] + p["b1"]
    h1 = np.maximum(a1, 0)
    a2 = h1 @ p["W2"] + p["b2"]
    h = np.maximum(a2, 0)
    return a1, h1, a2, h


def _trunk_back(p, g, x, a1, h1, a2, dh):
    da2 = dh * (a2 > 0)
    g["W2"] += h1.T @ da2
    g["b2"] += da2.sum(0)
    dh1 = (da2 @ p["W2"].T) * (a1 > 0)
    g["W1"] += x.T @ dh1
    g["b1"] += dh1.sum(0)


def _value_fwd_back(p, g, h, z, coef):
    """MSE (mean over all elements) x coef; returns (loss, dh)."""
    av = h @ p["V1"] + p["vb1"]
    vh = np.maximum(av, 0)
    v = vh @ p["V2"] + p["vb2"]
    diff = v - z
    loss = float((diff ** 2).mean())
    dv = coef * 2.0 * diff / diff.size
    g["V2"] += vh.T @ dv
    g["vb2"] += dv.sum(0)
    dav = (dv @ p["V2"].T) * (av > 0)
    g["V1"] += h.T @ dav
    g["vb1"] += dav.sum(0)
    return loss, dav @ p["V1"].T


def train_numpy(params, buf, steps, batch, lr, seed: int = 0):
    S, Z, D, I, P, VS, VZ = buf
    p = {k: np.array(v, np.float32) for k, v in params.items()}
    opt = _Adam(p, lr)
    rng = np.random.default_rng(seed)
    n, nv = len(S), len(VS)
    logs = {"pl": 0.0, "vl": 0.0, "ent": 0.0, "acc": 0.0}
    if n == 0:
        return p, logs
    for step in range(steps):
        g = {k: np.zeros_like(v) for k, v in p.items()}
        bi = rng.integers(0, n, batch)
        x = S[bi].astype(np.float32)
        a1, h1, a2, h = _trunk(p, x)
        # ---- policy
        Db = D[bi].astype(np.float32)                    # B x A x Dd
        Ib = I[bi].astype(np.int64)                      # B x A x K
        hp = h @ p["P"]                                  # B x Hp
        u = hp[:, None, :] + Db @ p["D"] + p["E"][Ib].sum(2) + p["pb"]
        r = np.maximum(u, 0)
        lg = r @ p["pw"] + p["pc"][0]                    # B x A
        pi = P[bi]
        mask = pi >= 0
        lg = np.where(mask, lg, -1e9)
        lg = lg - lg.max(1, keepdims=True)
        e = np.exp(lg) * mask
        sm = e / e.sum(1, keepdims=True)
        logp = np.log(np.maximum(sm, 1e-30))
        target = np.clip(pi, 0, None)
        pl = float(-(target * logp).sum(1).mean())
        dlg = (sm - target) * mask / batch               # B x A
        g["pc"] += dlg.sum()
        g["pw"] += np.einsum("ba,bah->h", dlg, r)
        du = dlg[:, :, None] * p["pw"] * (u > 0)         # B x A x Hp
        g["pb"] += du.sum((0, 1))
        g["D"] += Db.reshape(-1, Db.shape[2]).T @ du.reshape(-1, du.shape[2])
        dflat = du.reshape(-1, du.shape[2])
        for k in range(Ib.shape[2]):
            np.add.at(g["E"], Ib[:, :, k].reshape(-1), dflat)
        dhp = du.sum(1)
        g["P"] += h.T @ dhp
        dh = dhp @ p["P"].T
        # ---- value (positions with a value target)
        zb = Z[bi]
        ok = np.isfinite(zb).all(1)
        coef = 2.0 * (0.5 if nv else 1.0)
        vl = 0.0
        if ok.any():
            hv = h[ok]
            l1, dhv = _value_fwd_back(p, g, hv, zb[ok], coef)
            dh[ok] += dhv
            vl += (0.5 if nv else 1.0) * l1
        _trunk_back(p, g, x, a1, h1, a2, dh)
        # ---- value-only positions
        if nv:
            vi = rng.integers(0, nv, batch)
            xv = VS[vi].astype(np.float32)
            b1, c1, b2, hv2 = _trunk(p, xv)
            l2, dhv2 = _value_fwd_back(p, g, hv2, VZ[vi], 2.0 * 0.5)
            _trunk_back(p, g, xv, b1, c1, b2, dhv2)
            vl += 0.5 * l2
        opt.step(p, g)
        if step >= steps - 50:
            k = min(50, steps)
            logs["pl"] += pl / k
            logs["vl"] += vl / k
            logs["ent"] += float(-(target * np.log(target + 1e-9)).sum(1).mean()) / k
            logs["acc"] += float((lg.argmax(1) == target.argmax(1)).mean()) / k
    return p, logs
