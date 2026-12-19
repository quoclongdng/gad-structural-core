"""Feature groups S, C, R as specified in the study design. Reads no labels and uses no attribute values.
Differs from features.py (pilot): two-hop sampling with replacement, vectorised; time_step belongs to no group."""
import os, sys, time, numpy as np
from scipy.stats import rankdata
from common import load, DATA, SEED
from features import simple_undirected, t0, kcore, clustering, pagerank
FEAT2 = os.path.join(DATA, 'feat2'); os.makedirs(FEAT2, exist_ok=True)
SETS9 = ['reddit', 'weibo', 'amazon', 'yelp', 'tfinance', 'elliptic', 'tolokers', 'questions', 'tsocial']

def two_hop_vec(A, rng, n1=50, n2=200, chunk=2000):
    n = A.shape[0]; ptr = A.indptr.astype(np.int64); ind = A.indices; deg = np.diff(ptr); out = np.zeros(n)
    nodes_all = np.flatnonzero(deg > 0)
    for a in range(0, len(nodes_all), chunk):
        nodes = nodes_all[a:a + chunk]; c = len(nodes)
        p1 = ptr[nodes][:, None] + (rng.random((c, n1)) * deg[nodes][:, None]).astype(np.int64)
        nb = ind[p1]                                            # (c, n1)
        p2 = ptr[nb][:, :, None] + (rng.random((c, n1, n2)) * deg[nb][:, :, None]).astype(np.int64)
        ids = ind[p2].reshape(c, n1 * n2)
        ids.sort(axis=1)
        distinct = 1 + (np.diff(ids, axis=1) != 0).sum(1)
        self_in = (ids == nodes[:, None]).any(1)
        out[nodes] = distinct - self_in
    return out

def group_S(d, A, seed=SEED):
    n = A.shape[0]; rng = np.random.default_rng(seed); ptr, ind = A.indptr, A.indices
    cols = dict(t0(d, n)); deg = np.diff(ptr).astype(np.float64); has = deg > 0
    s1 = A @ deg; s2 = A @ (deg ** 2)
    mean = np.full(n, np.nan); mean[has] = s1[has] / deg[has]
    std = np.full(n, np.nan); std[has] = np.sqrt(np.maximum(s2[has] / deg[has] - mean[has] ** 2, 0))
    mx = np.full(n, np.nan); mn = np.full(n, np.nan); nd = deg[ind]
    if len(nd):
        st = ptr[:-1][has]; mx[has] = np.maximum.reduceat(nd, st); mn[has] = np.minimum.reduceat(nd, st)
    cols.update(nb_deg_mean=mean, nb_deg_max=mx, nb_deg_min=mn, nb_deg_std=std)
    h2 = two_hop_vec(A, rng); cols['hop2_sampled'] = h2; cols['log_hop2_sampled'] = np.log1p(h2)
    cc, mode, s2sum = clustering(A, rng); cols['clustering'] = cc
    cols['kcore'] = kcore(A).astype(np.float64)
    pr = pagerank(A); cols['pagerank'] = pr; cols['log_pagerank'] = np.log(pr)
    cols['deg_rank_pct'] = rankdata(deg) / n; cols['deg_und'] = deg
    return cols, dict(clustering_mode=mode, sum_deg_sq=s2sum, n_und_edges=int(A.nnz // 2))


def group_C(d, A):
    x = d['x']; n = x.shape[0]; cols = {}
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
    for name in (sys.argv[1:] or SETS9):
        t = time.time(); d = load(name); n = len(d['y']); A = simple_undirected(d['src'], d['dst'], n)
        cS, meta = group_S(d, A); cC = group_C(d, A); R = (np.arange(n) / n)[:, None]
        np.savez(os.path.join(FEAT2, name + '.npz'), S=np.column_stack(list(cS.values())), C=np.column_stack(list(cC.values())), R=R,
                 S_names=list(cS), C_names=list(cC), R_names=['idx_pos'])
        print(name, 'n', n, 'S', len(cS), 'C', len(cC), meta, '%.0fs' % (time.time() - t), flush=True)
