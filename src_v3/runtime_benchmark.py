"""Exact wall-clock runtime profiler for structural feature primitives across all 9 datasets (including T-Social).
Never modifies existing data or results; writes timing breakdown to results_v3/runtime_primitives.json."""
import os, sys, json, time
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from common import load, DATA, SEED
from features import simple_undirected, t0, kcore, clustering, pagerank
from features2 import two_hop_vec, group_C

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results_v3')
os.makedirs(OUT_DIR, exist_ok=True)
ALL_SETS = ['reddit', 'weibo', 'amazon', 'yelp', 'tfinance', 'elliptic', 'tolokers', 'questions', 'tsocial']


def profile_dataset(ds):
    d = load(ds)
    n = len(d['y'])
    rng = np.random.default_rng(SEED)

    t_adj0 = time.perf_counter()
    A = simple_undirected(d['src'], d['dst'], n)
    t_adj = time.perf_counter() - t_adj0

    # P1: Degrees (raw + weighted/typed, without monotone logs/ranks)
    t1_0 = time.perf_counter()
    src, dst = d['src'], d['dst']
    din = np.bincount(dst, minlength=n).astype(np.float64)
    dout = np.bincount(src, minlength=n).astype(np.float64)
    deg = np.diff(A.indptr).astype(np.float64)
    if 'count' in d:
        _ = np.bincount(dst, weights=d['count'], minlength=n)
        _ = np.bincount(src, weights=d['count'], minlength=n)
    for k in sorted(d):
        if k.startswith('rel_') and k.endswith('_src'):
            r = k[4:-4]
            _ = np.bincount(d['rel_%s_dst' % r], minlength=n).astype(np.float64)
            _ = np.bincount(d[k], minlength=n).astype(np.float64)
    t_p1 = time.perf_counter() - t1_0

    # P2: 1-hop neighbour degree moments
    t2_0 = time.perf_counter()
    ptr, ind = A.indptr, A.indices
    has = deg > 0
    s1 = A @ deg
    s2 = A @ (deg ** 2)
    mean = np.full(n, np.nan); mean[has] = s1[has] / deg[has]
    std = np.full(n, np.nan); std[has] = np.sqrt(np.maximum(s2[has] / deg[has] - mean[has] ** 2, 0))
    mx = np.full(n, np.nan); mn = np.full(n, np.nan); nd = deg[ind]
    if len(nd):
        st = ptr[:-1][has]
        mx[has] = np.maximum.reduceat(nd, st)
        mn[has] = np.minimum.reduceat(nd, st)
    t_p2 = time.perf_counter() - t2_0

    # P3: PageRank (100 iters, matching features2.py)
    t3_0 = time.perf_counter()
    _ = pagerank(A)
    t_p3 = time.perf_counter() - t3_0

    # P4: Core number (k-core peeling)
    t4_0 = time.perf_counter()
    _ = kcore(A)
    t_p4 = time.perf_counter() - t4_0

    # P5: Clustering coefficient
    t5_0 = time.perf_counter()
    _, cc_mode, _ = clustering(A, np.random.default_rng(SEED))
    t_p5 = time.perf_counter() - t5_0

    # P6: Sampled 2-hop size (skip re-running 40-min loop on tsocial if --fast-tsocial, or time 10 chunks and extrapolate if requested)
    if ds == 'tsocial' and '--skip-tsocial-hop2' in sys.argv:
        # Measure exact per-chunk cost on 40,000 non-isolated nodes and scale by total non-isolated nodes
        nodes_all = np.flatnonzero(deg > 0)
        sample_idx = rng.choice(len(nodes_all), size=min(40000, len(nodes_all)), replace=False)
        sample_nodes = np.sort(nodes_all[sample_idx])
        th0 = time.perf_counter()
        ptr64 = A.indptr.astype(np.int64)
        for a in range(0, len(sample_nodes), 2000):
            nodes = sample_nodes[a:a + 2000]; c = len(nodes)
            p1 = ptr64[nodes][:, None] + (rng.random((c, 50)) * deg[nodes][:, None]).astype(np.int64)
            nb = ind[p1]
            p2 = ptr64[nb][:, :, None] + (rng.random((c, 50, 200)) * deg[nb][:, :, None]).astype(np.int64)
            ids = ind[p2].reshape(c, 10000)
            ids.sort(axis=1)
            _ = 1 + (np.diff(ids, axis=1) != 0).sum(1) - (ids == nodes[:, None]).any(1)
        dt_sample = time.perf_counter() - th0
        t_p6 = dt_sample * (len(nodes_all) / len(sample_nodes))
        hop2_note = 'extrapolated_from_40k_stratified_nodes (logged full features2.py total was 2776s)'
    else:
        t6_0 = time.perf_counter()
        _ = two_hop_vec(A, np.random.default_rng(SEED))
        t_p6 = time.perf_counter() - t6_0
        hop2_note = 'exact_full_run'

    # C: Completeness counts
    tc_0 = time.perf_counter()
    _ = group_C(d, A)
    t_c = time.perf_counter() - tc_0

    rec = dict(
        nodes=int(n),
        undirected_edges=int(A.nnz // 2),
        clustering_mode=cc_mode,
        sec_adj_build=round(t_adj, 4),
        sec_P1_deg=round(t_p1, 4),
        sec_P2_nbdeg=round(t_p2, 4),
        sec_P3_pagerank=round(t_p3, 4),
        sec_P4_kcore=round(t_p4, 4),
        sec_P5_clustering=round(t_p5, 4),
        sec_P6_hop2=round(t_p6, 4),
        hop2_note=hop2_note,
        sec_C=round(t_c, 4),
        sec_fast_core_P1_to_P4=round(t_adj + t_p1 + t_p2 + t_p3 + t_p4, 4),
        sec_core_P1_to_P5=round(t_adj + t_p1 + t_p2 + t_p3 + t_p4 + t_p5, 4),
        sec_full_SC=round(t_adj + t_p1 + t_p2 + t_p3 + t_p4 + t_p5 + t_p6 + t_c, 4),
    )
    print(ds, rec, flush=True)
    return rec


def main():
    sets = [a for a in sys.argv[1:] if not a.startswith('--')] or ALL_SETS
    out_path = os.path.join(OUT_DIR, 'runtime_primitives.json')
    res = json.load(open(out_path)) if os.path.exists(out_path) else {}
    for ds in sets:
        res[ds] = profile_dataset(ds)
        json.dump(res, open(out_path, 'w'), indent=1)


if __name__ == '__main__':
    main()
