"""Structure-only "how it is used" features T0, T1, T2 (pilot groups). Reads no labels and uses no attribute values."""
import os, sys, time, numpy as np, scipy.sparse as sp
from scipy.stats import rankdata
from common import load, DATA, SEED, SETS
FEAT = os.path.join(DATA, 'feat'); os.makedirs(FEAT, exist_ok=True)

def simple_undirected(src, dst, n):
    m = src != dst
    A = sp.coo_matrix((np.ones(m.sum(), np.float32), (src[m], dst[m])), shape=(n, n)).tocsr()
    A = A + A.T; A.data[:] = 1.0; A.sort_indices()
    return A.tocsr()

def t0(d, n):
    src, dst = d['src'], d['dst']; cols = {}
    din = np.bincount(dst, minlength=n).astype(np.float64); dout = np.bincount(src, minlength=n).astype(np.float64)
    cols['deg_in'] = din; cols['deg_out'] = dout; cols['deg_tot'] = din + dout
    for k in ['deg_in', 'deg_out', 'deg_tot']: cols['log_' + k] = np.log1p(cols[k])
    if 'count' in d:
        cols['wdeg_in'] = np.bincount(dst, weights=d['count'], minlength=n); cols['wdeg_out'] = np.bincount(src, weights=d['count'], minlength=n)
    for k in sorted(d):
        if k.startswith('rel_') and k.endswith('_src'):
            r = k[4:-4]
            cols['deg_in_' + r] = np.bincount(d['rel_%s_dst' % r], minlength=n).astype(np.float64)
            cols['deg_out_' + r] = np.bincount(d[k], minlength=n).astype(np.float64)
    return cols

def kcore(A):
    n = A.shape[0]; ptr, ind = A.indptr, A.indices
    deg = np.diff(ptr).astype(np.int64); core = np.zeros(n, np.int64); alive = np.ones(n, bool); k = 0
    while alive.any():
        k = max(k, int(deg[alive].min()))
        fr = np.flatnonzero(alive & (deg <= k))
        while len(fr):
            core[fr] = k; alive[fr] = False
            nb = np.concatenate([ind[ptr[i]:ptr[i + 1]] for i in fr]) if len(fr) < 2000 else A[fr].indices
            nb = nb[alive[nb]]
            if len(nb):
                dec = np.bincount(nb, minlength=n); deg -= dec
                cand = np.flatnonzero(dec); fr = cand[alive[cand] & (deg[cand] <= k)]
            else: fr = np.array([], int)
    return core

def clustering(A, rng):
    n = A.shape[0]; deg = np.diff(A.indptr).astype(np.float64); ptr, ind = A.indptr, A.indices
    s2 = float((deg ** 2).sum()); cc = np.zeros(n)
    if s2 <= 5e9:
        tri = np.zeros(n); step = 256
        for a in range(0, n, step):
            B = A[a:a + step]; tri[a:a + step] = np.asarray((B @ A).multiply(B).sum(1)).ravel()
        ok = deg >= 2; cc[ok] = tri[ok] / (deg[ok] * (deg[ok] - 1)); mode = 'exact'
    else:
        key = np.repeat(np.arange(n, dtype=np.int64), np.diff(ptr)) * n + ind  # sorted (rows sorted, indices sorted)
        S = 200; ok = np.flatnonzero(deg >= 2)
        for a in range(0, len(ok), 20000):
            nodes = ok[a:a + 20000]; dg = deg[nodes][:, None]
            i1 = (rng.random((len(nodes), S)) * dg).astype(np.int64); i2 = (rng.random((len(nodes), S)) * dg).astype(np.int64)
            u = ind[ptr[nodes][:, None] + i1].astype(np.int64); v = ind[ptr[nodes][:, None] + i2].astype(np.int64)
            q = u * n + v; pos = np.searchsorted(key, q); pos[pos >= len(key)] = len(key) - 1
            hit = (key[pos] == q); valid = u != v
            cc[nodes] = hit.sum(1) / np.maximum(valid.sum(1), 1)
        mode = 'sampled200'
    return cc, mode, s2

def two_hop(A, rng):
    n = A.shape[0]; ptr, ind = A.indptr, A.indices; out = np.zeros(n)
    for i in range(n):
        nb = ind[ptr[i]:ptr[i + 1]]
        if len(nb) == 0: continue
        if len(nb) > 50: nb = rng.choice(nb, 50, replace=False)
        parts = []
        for u in nb:
            x = ind[ptr[u]:ptr[u + 1]]
            if len(x) > 200: x = rng.choice(x, 200, replace=False)
            parts.append(x)
        s = np.unique(np.concatenate(parts)); out[i] = len(s) - (1 if i in s else 0) if len(s) < 64 else len(s) - int(np.isin(i, s))
    return out

def pagerank(A, alpha=0.85, iters=100):
    n = A.shape[0]; deg = np.asarray(A.sum(1)).ravel(); inv = np.where(deg > 0, 1 / np.maximum(deg, 1), 0)
    p = np.full(n, 1 / n)
    for _ in range(iters):
        dang = p[deg == 0].sum()
        p = alpha * (A.T @ (p * inv)) + (alpha * dang + 1 - alpha) / n
    return p

def t1(A, seed=SEED):
    n = A.shape[0]; rng = np.random.default_rng(seed); ptr, ind = A.indptr, A.indices
    deg = np.diff(ptr).astype(np.float64); has = deg > 0; cols = {}
    nd = deg[ind]; s1 = A @ deg; s2 = A @ (deg ** 2)
    mean = np.full(n, np.nan); mean[has] = s1[has] / deg[has]
    std = np.full(n, np.nan); std[has] = np.sqrt(np.maximum(s2[has] / deg[has] - mean[has] ** 2, 0))
    mx = np.full(n, np.nan); mn = np.full(n, np.nan)
    if len(nd):
        st = ptr[:-1][has]
        mx[has] = np.maximum.reduceat(nd, st); mn[has] = np.minimum.reduceat(nd, st)
    cols.update(nb_deg_mean=mean, nb_deg_max=mx, nb_deg_min=mn, nb_deg_std=std)
    h2 = two_hop(A, rng); cols['hop2_sampled'] = h2; cols['log_hop2_sampled'] = np.log1p(h2)
    cc, mode, s2sum = clustering(A, rng); cols['clustering'] = cc
    cols['kcore'] = kcore(A).astype(np.float64)
    pr = pagerank(A); cols['pagerank'] = pr; cols['log_pagerank'] = np.log(pr)
    cols['deg_rank_pct'] = rankdata(deg) / n; cols['deg_und'] = deg
    return cols, dict(clustering_mode=mode, sum_deg_sq=s2sum, n_und_edges=int(A.nnz // 2))

def t2(d, A, name):
    x = d['x']; n = x.shape[0]; cols = {}
    cols['idx_pos'] = np.arange(n) / n
    cols['time_step'] = x[:, 0].astype(np.float64) if name == 'elliptic' else np.full(n, np.nan)
    cols['n_nan'] = np.isnan(x).sum(1).astype(np.float64); cols['n_zero'] = (x == 0).sum(1).astype(np.float64)
    cols['n_minus1'] = (x == -1).sum(1).astype(np.float64)
    allz = (x == 0).all(1); cols['all_zero'] = allz.astype(np.float64)
    v = np.ascontiguousarray(x).view(np.dtype((np.void, x.dtype.itemsize * x.shape[1]))).ravel()
    _, inv, cnt = np.unique(v, return_inverse=True, return_counts=True)
    dup = (cnt[inv] - 1).astype(np.float64); cols['n_dup_rows'] = dup
    unl = ~(d['train'].any(1) | d['val'].any(1) | d['test'].any(1)); cols['unlabelled'] = unl.astype(np.float64)
    deg = np.diff(A.indptr).astype(np.float64); has = deg > 0
    def frac(flag):
        f = np.full(n, np.nan); f[has] = (A @ flag.astype(np.float64))[has] / deg[has]; return f
    cols['nb_frac_unlabelled'] = frac(unl); cols['nb_frac_all_zero'] = frac(allz); cols['nb_frac_dup'] = frac(dup > 0)
    return cols

if __name__ == '__main__':
    for name in (sys.argv[1:] or SETS):
        t = time.time(); d = load(name); n = len(d['y']); A = simple_undirected(d['src'], d['dst'], n)
        c0 = t0(d, n); c1, meta = t1(A); c2 = t2(d, A, name)
        np.savez(os.path.join(FEAT, name + '.npz'), T0=np.column_stack(list(c0.values())), T1=np.column_stack(list(c1.values())),
                 T2=np.column_stack(list(c2.values())), T0_names=list(c0), T1_names=list(c1), T2_names=list(c2))
        print(name, 'n', n, 'T0', len(c0), 'T1', len(c1), 'T2', len(c2), meta, 'unlabelled', int(c2['unlabelled'].sum()), '%.0fs' % (time.time() - t), flush=True)
