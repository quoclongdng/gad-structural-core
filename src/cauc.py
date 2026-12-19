"""Skill test conditional on the floor.
cAUC(M|F): AUC of score M within each floor-score stratum, pooled by the number of positive-negative pairs. Permutation within strata; Voronoi-BFS block bootstrap."""
import numpy as np, scipy.sparse as sp

def make_strata(sF, y, K=10, min_pos=5, min_neg=5):
    """Strata by quantiles of sF (tied scores share a stratum); merge adjacent strata until each has enough positives/negatives."""
    edges = np.unique(np.quantile(sF, np.linspace(0, 1, K + 1)[1:-1]))
    b = np.searchsorted(edges, sF, side='left')
    ids = np.unique(b); b = np.searchsorted(ids, b); k = len(ids)
    while k > 1:
        pos = np.bincount(b, weights=y, minlength=k); tot = np.bincount(b, minlength=k); neg = tot - pos
        bad = np.flatnonzero((pos < min_pos) | (neg < min_neg))
        if len(bad) == 0: break
        j = bad[np.argmin(pos[bad])]
        nb = [i for i in (j - 1, j + 1) if 0 <= i < k]; tgt = min(nb, key=lambda i: tot[i])
        lo = min(j, tgt); b = np.where(b > lo, b - 1, b); k -= 1
    pos = np.bincount(b, weights=y, minlength=k); neg = np.bincount(b, minlength=k) - pos
    ok = k >= 2 and (pos >= min_pos).all() and (neg >= min_neg).all()
    return b, k, bool(ok)

class Prepared:
    """Sort once by (stratum, score); compute the within-stratum weighted AUC for many weight sets."""
    def __init__(self, s, y, strata):
        o = np.lexsort((s, strata)); self.o = o; ss, st = s[o], strata[o]; self.y = y[o].astype(np.float64); self.st = st
        new = np.r_[True, (ss[1:] != ss[:-1]) | (st[1:] != st[:-1])]; self.g0 = np.flatnonzero(new)          # start of each group of tied scores
        self.gst = st[self.g0]; self.s0 = np.flatnonzero(np.r_[True, st[1:] != st[:-1]])                       # start of each stratum (by element)
        self.gs0 = np.flatnonzero(np.r_[True, self.gst[1:] != self.gst[:-1]])                                   # start of each stratum (by group)
    def stat(self, W=None, y=None):
        """Returns (numerator, denominator) pooled over strata; W: (B, n) weights in ORIGINAL order, or None; y: replacement labels (in sorted order)."""
        yy = self.y if y is None else y
        if W is None: W = np.ones((1, yy.shape[-1]))
        else: W = W[:, self.o]
        wp = W * yy; wn = W * (1 - yy)
        gp = np.add.reduceat(wp, self.g0, axis=1); gn = np.add.reduceat(wn, self.g0, axis=1)
        cn = np.cumsum(gn, axis=1)
        off = np.zeros((cn.shape[0], len(self.gs0))); off[:, 1:] = cn[:, self.gs0[1:] - 1]
        below = cn - gn - np.repeat(off, np.diff(np.r_[self.gs0, len(self.g0)]), axis=1)
        num = (gp * (below + 0.5 * gn)).sum(1)
        sp_ = np.add.reduceat(gp, self.gs0, axis=1); sn_ = np.add.reduceat(gn, self.gs0, axis=1)
        return num, (sp_ * sn_).sum(1)
    def value(self, W=None):
        a, b = self.stat(W); return a / b
    def perm_p(self, rng, B=2000):
        obs_n, den = self.stat(); n = len(self.y); bounds = np.r_[self.s0, n]; cnt = 0; nulls = np.empty(B)
        for i in range(B):
            yp = self.y.copy()
            for a, b in zip(bounds[:-1], bounds[1:]): yp[a:b] = rng.permutation(yp[a:b])
            nulls[i] = self.stat(y=yp)[0][0]
        return float((1 + (nulls >= obs_n[0] - 1e-12).sum()) / (B + 1)), float(obs_n[0] / den[0]), float(nulls.mean() / den[0]), float(nulls.std() / den[0])

def voronoi_blocks(A, G=200, seed=20261125):
    """Voronoi blocks by BFS distance from G seeds; components without a seed are assigned to blocks at random."""
    n = A.shape[0]; rng = np.random.default_rng(seed); seeds = rng.choice(n, size=min(G, n), replace=False)
    lab = np.full(n, -1, np.int64); lab[seeds] = np.arange(len(seeds)); fr = seeds.copy(); ptr, ind = A.indptr, A.indices
    while len(fr):
        deg = ptr[fr + 1] - ptr[fr]; tot = int(deg.sum())
        if tot == 0: break
        starts = np.repeat(ptr[fr], deg); offs = np.arange(tot) - np.repeat(np.cumsum(deg) - deg, deg)
        nb = ind[starts + offs]; src = np.repeat(lab[fr], deg); m = lab[nb] < 0; nb, src = nb[m], src[m]
        if len(nb) == 0: break
        o = np.lexsort((src, nb)); nb, src = nb[o], src[o]; first = np.r_[True, nb[1:] != nb[:-1]]
        lab[nb[first]] = src[first]; fr = nb[first]
    miss = lab < 0
    if miss.any(): lab[miss] = rng.integers(0, len(seeds), miss.sum())
    return lab

def block_weights(blocks_test, G, B, rng):
    """Block-bootstrap weights: number of times the node's block is drawn (G blocks drawn with replacement)."""
    draws = rng.multinomial(G, np.full(G, 1.0 / G), size=B)          # (B, G)
    return draws[:, blocks_test].astype(np.float32)

def iid_weights(n, B, rng):
    return rng.multinomial(n, np.full(n, 1.0 / n), size=B).astype(np.float32)
