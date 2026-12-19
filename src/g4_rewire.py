"""G4: perturb the graph, recompute ONLY group S on the simple undirected graph, re-run GBDT.
Variants: original | degree-sequence-preserving rewiring | joint-degree-matrix-preserving rewiring | drop 30% of edges | drop 50% of edges; 3 seeds per variant.
  python g4_rewire.py tolokers weibo tfinance     Output: results/g4_rewire.json"""
import os, sys, json, time, numpy as np, scipy.sparse as sp
from sklearn.metrics import average_precision_score, roc_auc_score
from common import load, model, RES, SEED
from features import simple_undirected
from features2 import group_S


def edges_of(A):
    U = sp.triu(A, 1).tocoo(); return U.row.astype(np.int64).copy(), U.col.astype(np.int64).copy()


def to_csr(a, b, n):
    R = sp.coo_matrix((np.ones(len(a), np.float32), (a, b)), shape=(n, n)).tocsr(); R = R + R.T; R.data[:] = 1.0; R.sort_indices(); return R.tocsr()


def rewire_degseq(A, seed, mult=10):
    n = A.shape[0]; a, b = edges_of(A); m = len(a); rng = np.random.default_rng(seed)
    keys = set((a * n + b).tolist()); done = 0; tries = 0; target = mult * m
    while tries < target:
        B = min(200000, target - tries); I = rng.integers(0, m, B).tolist(); J = rng.integers(0, m, B).tolist(); F = (rng.random(B) < 0.5).tolist(); tries += B
        for x, y, fl in zip(I, J, F):
            if x == y: continue
            p, q, r, s = a[x], b[x], a[y], b[y]
            if fl: r, s = s, r
            if p == s or r == q: continue
            k1 = min(p, s) * n + max(p, s); k2 = min(r, q) * n + max(r, q)
            if k1 in keys or k2 in keys or k1 == k2: continue
            keys.discard(min(a[x], b[x]) * n + max(a[x], b[x])); keys.discard(min(a[y], b[y]) * n + max(a[y], b[y]))
            keys.add(k1); keys.add(k2); a[x], b[x] = min(p, s), max(p, s); a[y], b[y] = min(r, q), max(r, q); done += 1
    return to_csr(a, b, n), dict(swaps=done, edges=m, frac_edges_changed=frac_changed(A, a, b, n))


def frac_changed(A, a, b, n):
    a0, b0 = edges_of(A); old = set((a0 * n + b0).tolist()); new = np.minimum(a, b) * n + np.maximum(a, b)
    return float(np.mean([k not in old for k in new.tolist()]))


def rewire_jointdeg(A, seed, mult=10):
    """Swaps preserving the joint-degree matrix: pick two edge ends (u->v), (x->y) with deg(u) = deg(x); replace by (u,y), (x,v)."""
    n = A.shape[0]; a, b = edges_of(A); m = len(a); rng = np.random.default_rng(seed); deg = np.diff(A.indptr)
    end = np.empty(2 * m, np.int64); end[0::2] = a; end[1::2] = b            # stub 2e: source a[e]; stub 2e+1: source b[e]; partner = stub ^ 1
    order = np.argsort(deg[end], kind='stable'); pos = np.empty(2 * m, np.int64); pos[order] = np.arange(2 * m)
    dsorted = deg[end][order]; gstart = np.searchsorted(dsorted, dsorted, side='left'); gend = np.searchsorted(dsorted, dsorted, side='right')
    keys = set((np.minimum(a, b) * n + np.maximum(a, b)).tolist()); endl = end.tolist(); orderl = order.tolist(); posl = pos.tolist()
    gs = gstart.tolist(); ge = gend.tolist(); done = 0; tries = 0; target = mult * m
    while tries < target:
        B = min(200000, target - tries); S1 = rng.integers(0, 2 * m, B).tolist(); U = rng.random(B).tolist(); tries += B
        for s1, uu in zip(S1, U):
            p1 = posl[s1]; lo, hi = gs[p1], ge[p1]
            if hi - lo < 2: continue
            s2 = orderl[lo + int(uu * (hi - lo))]
            if s2 == s1 or (s2 ^ 1) == s1: continue
            u, v, x, y = endl[s1], endl[s1 ^ 1], endl[s2], endl[s2 ^ 1]
            if u == y or x == v or u == x or v == y: continue
            k1 = min(u, y) * n + max(u, y); k2 = min(x, v) * n + max(x, v)
            if k1 in keys or k2 in keys: continue
            keys.discard(min(u, v) * n + max(u, v)); keys.discard(min(x, y) * n + max(x, y)); keys.add(k1); keys.add(k2)
            t1, t2 = s1 ^ 1, s2 ^ 1                                         # the two partner stubs exchange sources: v <-> y
            endl[t1], endl[t2] = y, v
            q1, q2 = posl[t1], posl[t2]; orderl[q1], orderl[q2] = t2, t1; posl[t1], posl[t2] = q2, q1
            done += 1
    e = np.array(endl, dtype=np.int64); a2, b2 = e[0::2], e[1::2]
    return to_csr(a2, b2, n), dict(swaps=done, edges=m, frac_edges_changed=frac_changed(A, a2, b2, n))


def drop_edges(A, seed, frac):
    n = A.shape[0]; a, b = edges_of(A); rng = np.random.default_rng(seed); keep = rng.random(len(a)) >= frac
    return to_csr(a[keep], b[keep], n), dict(edges=int(len(a)), kept=int(keep.sum()))


def floor_S(A, d, seed):
    """Group S computed purely from the simple undirected graph A (in-degree = out-degree = degree; no weights, no relations)."""
    n = A.shape[0]; C = A.tocoo(); dd = dict(src=C.row.astype(np.int32), dst=C.col.astype(np.int32))
    cols, _ = group_S(dd, A, seed=seed); X = np.column_stack(list(cols.values())).astype(np.float64); X = X[:, ~np.isnan(X).all(0)]
    y = d['y']; ap = []; au = []; pi = []; cache = {}
    for t in range(10):
        tr, va, te = d['train'][:, t], d['val'][:, t], d['test'][:, t]; key = (tr.tobytes(), te.tobytes())
        if key not in cache:
            p = model().fit(X[tr], y[tr], X_val=X[va], y_val=y[va]).predict_proba(X[te])[:, 1]
            cache[key] = (average_precision_score(y[te], p), roc_auc_score(y[te], p), y[te].mean())
        r = cache[key]; ap.append(r[0]); au.append(r[1]); pi.append(r[2])
    return dict(auprc=float(np.mean(ap)), auroc=float(np.mean(au)), pi=float(np.mean(pi)), lift=float(np.mean(ap) - np.mean(pi)))


if __name__ == '__main__':
    path = os.path.join(RES, 'g4_rewire.json'); out = json.load(open(path)) if os.path.exists(path) else {}
    for ds in sys.argv[1:]:
        d = load(ds); n = len(d['y']); A = simple_undirected(d['src'], d['dst'], n); res = out.get(ds, {})
        if 'original' not in res:
            res['original'] = [floor_S(A, d, SEED)]; print(ds, 'original', res['original'], flush=True)
        base = res['original'][0]['lift']
        for name, fn in [('degseq', lambda s: rewire_degseq(A, s)), ('jointdeg', lambda s: rewire_jointdeg(A, s)),
                         ('drop30', lambda s: drop_edges(A, s, 0.3)), ('drop50', lambda s: drop_edges(A, s, 0.5))]:
            if len(res.get(name, [])) >= 3: continue
            res[name] = res.get(name, [])
            for s in range(len(res[name]), 3):
                t = time.time(); R, meta = fn(SEED + 1 + s); r = floor_S(R, d, SEED); r.update(meta); r['lift_retained'] = r['lift'] / base
                res[name].append(r); out[ds] = res; json.dump(out, open(path, 'w'), indent=1)
                print(ds, name, s, 'AUPRC %.4f lift con lai %.3f' % (r['auprc'], r['lift_retained']), {k: v for k, v in meta.items()}, '%.0fs' % (time.time() - t), flush=True)
