"""Complete v3 experimental suite for the parsimonious structural baseline S_core:
  S_core = P1_deg (raw/weighted/typed node degrees, excluding linear/monotone duplicates)
         + P2_nbdeg (1-hop neighbour degree mean, max, min, std)
         + P3_pagerank (PageRank)
  Zero completeness/mask columns (C dropped completely), zero monotone log/rank columns,
  zero super-linear/sampling features (kcore, clustering, hop2_sampled dropped).
"""
import os, sys, json, time, warnings
from collections import defaultdict
warnings.filterwarnings('ignore')

import numpy as np
import xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from common import load, model, DATA, SEED
from features import simple_undirected, pagerank
from a2_tune import configs
from g4_rewire import edges_of, to_csr, drop_edges

FEAT2 = os.path.join(DATA, 'feat2')
FEAT3 = os.path.join(DATA, 'feat3')
SC_V3 = os.path.join(DATA, 'scores', 'v3')
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results_v3')
os.makedirs(SC_V3, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

ALL_SETS = ['reddit', 'weibo', 'amazon', 'yelp', 'tfinance', 'elliptic', 'tolokers', 'questions', 'tsocial']


def is_score_col(nm):
    if nm in ('deg_in', 'deg_out', 'deg_und', 'wdeg_in', 'wdeg_out',
              'nb_deg_mean', 'nb_deg_max', 'nb_deg_min', 'nb_deg_std', 'pagerank'):
        return True
    if nm.startswith('deg_in_') or nm.startswith('deg_out_'):
        return True
    return False


def extract_Score_from_cached(ds):
    f = np.load(os.path.join(FEAT2, ds + '.npz'), allow_pickle=True)
    s_names = [str(x) for x in f['S_names']]
    idx = [i for i, nm in enumerate(s_names) if is_score_col(nm)]
    cols = [s_names[i] for i in idx]
    return f['S'][:, idx].astype(np.float64), cols


def compute_Score_undirected(A):
    n = A.shape[0]
    ptr, ind = A.indptr, A.indices
    deg = np.diff(ptr).astype(np.float64)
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
    pr = pagerank(A)
    return np.column_stack([deg, mean, mx, mn, std, pr]).astype(np.float64)


def run_fixed_hgb(ds):
    json_out = os.path.join(OUT_DIR, f'hgb_v3_{ds}.json')
    if os.path.exists(json_out):
        return json.load(open(json_out))
    d = load(ds)
    y = d['y']
    X = d['x'].astype(np.float64)
    S_core, col_names = extract_Score_from_cached(ds)
    N = np.load(os.path.join(FEAT3, ds + '_mean.npy'), mmap_mode='r')[:, :2 * X.shape[1]].astype(np.float64)

    ds_dir = os.path.join(SC_V3, ds)
    os.makedirs(ds_dir, exist_ok=True)
    T = 1 if ds == 'tsocial' else 10

    inputs = {
        'F_Score': S_core,
        'U_core': np.hstack([S_core, X]),
        'U_core+N': np.hstack([S_core, X, N]),
    }
    rec = dict(dataset=ds, score_cols=col_names, n_score_cols=int((~np.isnan(S_core).all(0)).sum()), models={})

    for k, M in inputs.items():
        M = M[:, ~np.isnan(M).all(0)]
        cache = {}
        runs = []
        t_m0 = time.perf_counter()
        for t in range(T):
            out_npy = os.path.join(ds_dir, f'hgb_{k}_t{t}.npy')
            tr, va, te = d['train'][:, t], d['val'][:, t], d['test'][:, t]
            key = (tr.tobytes(), va.tobytes(), te.tobytes())
            if os.path.exists(out_npy) and key not in cache:
                p = np.load(out_npy)
                cache[key] = (p, dict(auprc=float(average_precision_score(y[te], p)), auroc=float(roc_auc_score(y[te], p))))
            elif key not in cache:
                m = model().fit(M[tr], y[tr], X_val=M[va], y_val=y[va])
                p = m.predict_proba(M[te])[:, 1].astype(np.float32)
                cache[key] = (p, dict(auprc=float(average_precision_score(y[te], p)), auroc=float(roc_auc_score(y[te], p)), n_iter=int(m.n_iter_)))
            p, r = cache[key]
            if not os.path.exists(out_npy):
                np.save(out_npy, p)
            runs.append(r)
        rec['models'][k] = dict(
            n_features=int(M.shape[1]),
            auprc_mean=float(np.mean([r['auprc'] for r in runs])),
            auroc_mean=float(np.mean([r['auroc'] for r in runs])),
            seconds=round(time.perf_counter() - t_m0, 2),
            runs=runs,
        )
        print(f"[Fixed HGB] {ds:10s} | {k:10s} | cols={M.shape[1]:4d} | AUPRC={rec['models'][k]['auprc_mean']:.4f} | {rec['models'][k]['seconds']:.1f}s", flush=True)

    json.dump(rec, open(json_out, 'w'), indent=1)
    return rec


def run_tuned_xgb_cuda(ds):
    z = load(ds)
    y = z['y'].astype(int)
    X = z['x'].astype(np.float32)
    d_attr = X.shape[1]
    S_core, _ = extract_Score_from_cached(ds)
    S_core = S_core[:, ~np.isnan(S_core).all(0)].astype(np.float32)
    N = {a: np.load(os.path.join(FEAT3, f'{ds}_{a}.npy'), mmap_mode='r') for a in ('mean', 'sum', 'max')}

    big = ds == 'tsocial'
    T = int(os.environ.get('P14_TSOCIAL_T', '1')) if big else 10
    K = 30 if ds in ('tsocial', 'weibo', 'questions') else 100
    ds_dir = os.path.join(SC_V3, ds)
    os.makedirs(ds_dir, exist_ok=True)
    tune_dir = os.path.join(OUT_DIR, 'tune_v3')
    os.makedirs(tune_dir, exist_ok=True)

    key_fn = lambda t: (z['train'][:, t].tobytes(), z['val'][:, t].tobytes(), z['test'][:, t].tobytes())
    first = {}
    for t in range(T):
        first.setdefault(key_fn(t), t)

    modes = [
        ('xgb_AN', 'AN', True),
        ('xgb_UcoreN', 'UcoreN', True),
        ('xgb_nw_AN', 'AN', False),
        ('xgb_nw_UcoreN', 'UcoreN', False),
    ]

    for t in range(T):
        jpath = os.path.join(tune_dir, f'{ds}_t{t}.json')
        if os.path.exists(jpath):
            continue
        if first[key_fn(t)] != t:
            src = first[key_fn(t)]
            for stem, _, _ in modes:
                np.save(os.path.join(ds_dir, f'{stem}_t{t}.npy'), np.load(os.path.join(ds_dir, f'{stem}_t{src}.npy')))
            json.dump(dict(dataset=ds, split=t, same_as=src), open(jpath, 'w'), indent=1)
            continue

        tr, va, te = z['train'][:, t].astype(bool), z['val'][:, t].astype(bool), z['test'][:, t].astype(bool)
        idx = np.flatnonzero(tr | va | te)
        ytr = y[tr].astype(np.float32)
        yva = y[va]
        yte = y[te]
        w_bal = np.where(ytr == 0, 1.0, (1 - ytr).sum() / max(ytr.sum(), 1)).astype(np.float32)

        cf = configs(t, K)
        base_Ucore = np.hstack([S_core[idx], X[idx]])
        base_A = X[idx]
        loc = {m: mk[idx] for m, mk in (('tr', tr), ('va', va), ('te', te))}
        rec = dict(dataset=ds, split=t, K=K, device='cuda')

        by_aggL = defaultdict(list)
        for i, c_raw in enumerate(cf):
            by_aggL[(c_raw['agg'], c_raw['num_layers'])].append((i, c_raw))

        val_scores = {stem: np.empty(K, dtype=np.float64) for stem, _, _ in modes}
        sec_tot = {stem: 0.0 for stem, _, _ in modes}

        for (agg, L), trial_list in by_aggL.items():
            N_slice = np.asarray(N[agg][:, :L * d_attr], dtype=np.float32)[idx]
            for inp_kind, base_mat in (('AN', base_A), ('UcoreN', base_Ucore)):
                M_all = np.hstack([base_mat, N_slice])
                for stem, mk, use_weight in modes:
                    if mk != inp_kind:
                        continue
                    t_g0 = time.perf_counter()
                    dtr = xgb.QuantileDMatrix(M_all[loc['tr']], label=ytr, weight=(w_bal if use_weight else None))
                    # Native GPU QuantileDMatrix with ref=dtr avoids CPU fallback and runs dart 3x faster!
                    dva = xgb.QuantileDMatrix(M_all[loc['va']], ref=dtr)
                    for i, c_raw in trial_list:
                        c = dict(c_raw)
                        c.pop('num_layers')
                        c.pop('agg')
                        n_rounds = c.pop('n_estimators', 100)
                        params = {
                            'tree_method': 'hist',
                            'device': 'cuda',
                            'objective': 'binary:logistic',
                            'seed': 0,
                        }
                        params.update(c)
                        bst = xgb.train(params, dtr, num_boost_round=n_rounds)
                        p_va = bst.predict(dva)
                        val_scores[stem][i] = float(average_precision_score(yva, p_va))
                    sec_tot[stem] += time.perf_counter() - t_g0
                    del dva, dtr
                del M_all
            del N_slice

        # Predict test set ONCE per mode for the winning trial bi
        for stem, inp_kind, use_weight in modes:
            vs = val_scores[stem]
            bi = int(np.argmax(vs))
            c = dict(cf[bi])
            L = c.pop('num_layers'); agg = c.pop('agg'); n_rounds = c.pop('n_estimators', 100)
            N_slice = np.asarray(N[agg][:, :L * d_attr], dtype=np.float32)[idx]
            base_mat = base_A if inp_kind == 'AN' else base_Ucore
            M_all = np.hstack([base_mat, N_slice])
            dtr = xgb.QuantileDMatrix(M_all[loc['tr']], label=ytr, weight=(w_bal if use_weight else None))
            dte = xgb.QuantileDMatrix(M_all[loc['te']], ref=dtr)
            params = {'tree_method': 'hist', 'device': 'cuda', 'objective': 'binary:logistic', 'seed': 0}
            params.update(c)
            bst = xgb.train(params, dtr, num_boost_round=n_rounds)
            ptest = bst.predict(dte).astype(np.float32)
            del dte, dtr, M_all, N_slice

            np.save(os.path.join(ds_dir, f'{stem}_t{t}.npy'), ptest)
            rec[stem] = dict(
                trials_done=K,
                seconds=round(sec_tot[stem], 2),
                best_trial=bi,
                best_config=cf[bi],
                val_auprc=float(vs[bi]),
                val_auprc_default=float(vs[0]),
                test_auprc=float(average_precision_score(yte, ptest)),
                test_auroc=float(roc_auc_score(yte, ptest)),
            )
            print(f"[Tuned CUDA] {ds:10s} s={t} | {stem:14s} | best#{bi:2d} | val={vs[bi]:.4f} | test={rec[stem]['test_auprc']:.4f} | {sec_tot[stem]:.1f}s", flush=True)

        json.dump(rec, open(jpath, 'w'), indent=1)


def fast_rewire_degseq_dense(A, seed, chunk_pairs=400000, total_mult=5):
    """O(1) boolean-matrix degree-preserving edge swaps for dense graphs with N <= 45,000 (e.g. T-Finance).
    Eliminates 21M-element array sorting completely; runs in ~5s per seed with exact degree verification."""
    n = A.shape[0]
    a, b = edges_of(A)
    m = len(a)
    Adj = np.zeros((n, n), dtype=bool)
    Adj[a, b] = True
    Adj[b, a] = True
    orig_Adj = Adj.copy()

    rng = np.random.default_rng(seed)
    n_steps = max(20, int(np.ceil((total_mult * m) / chunk_pairs)))
    swaps_done = 0

    for _ in range(n_steps):
        # Pick 2 * chunk_pairs distinct edge indices
        k = min(chunk_pairs, m // 2)
        idx = rng.choice(m, size=2 * k, replace=False)
        i1, i2 = idx[:k], idx[k:]
        p, q = a[i1], b[i1]
        r, s = a[i2], b[i2]
        flip = rng.random(k) < 0.5
        r_f = np.where(flip, s, r)
        s_f = np.where(flip, r, s)

        u1, v1 = np.minimum(p, s_f), np.maximum(p, s_f)
        u2, v2 = np.minimum(r_f, q), np.maximum(r_f, q)
        valid = (p != s_f) & (r_f != q) & ~((u1 == u2) & (v1 == v2)) & (~Adj[u1, v1]) & (~Adj[u2, v2])
        cand = np.flatnonzero(valid)
        if len(cand) == 0:
            continue
        k1 = u1[cand] * n + v1[cand]
        k2 = u2[cand] * n + v2[cand]
        all_new = np.concatenate([k1, k2])
        u_vals, u_cnts = np.unique(all_new, return_counts=True)
        c1 = u_cnts[np.searchsorted(u_vals, k1)]
        c2 = u_cnts[np.searchsorted(u_vals, k2)]
        ok = cand[(c1 == 1) & (c2 == 1)]
        if len(ok) == 0:
            continue

        e1_ok, e2_ok = i1[ok], i2[ok]
        Adj[a[e1_ok], b[e1_ok]] = False; Adj[b[e1_ok], a[e1_ok]] = False
        Adj[a[e2_ok], b[e2_ok]] = False; Adj[b[e2_ok], a[e2_ok]] = False
        a[e1_ok], b[e1_ok] = u1[ok], v1[ok]
        a[e2_ok], b[e2_ok] = u2[ok], v2[ok]
        Adj[a[e1_ok], b[e1_ok]] = True; Adj[b[e1_ok], a[e1_ok]] = True
        Adj[a[e2_ok], b[e2_ok]] = True; Adj[b[e2_ok], a[e2_ok]] = True
        swaps_done += int(len(ok))

    R = to_csr(a, b, n)
    assert R.nnz == A.nnz and np.array_equal(np.diff(R.indptr), np.diff(A.indptr)), "Degree sequence mismatch!"
    unchanged = orig_Adj[a, b].sum()
    frac_changed = float(1.0 - unchanged / m)
    return R, dict(swaps=swaps_done, edges=m, frac_edges_changed=frac_changed)


def fast_rewire_jointdeg_dense(A, seed, chunk_pairs=400000, total_mult=5):
    """O(1) boolean-matrix joint-degree-preserving edge swaps for dense graphs with N <= 45,000."""
    n = A.shape[0]
    a, b = edges_of(A)
    m = len(a)
    deg = np.diff(A.indptr).astype(np.int64)
    orig_jdeg = np.sort(np.minimum(deg[a], deg[b]) * (n + 1) + np.maximum(deg[a], deg[b]))

    Adj = np.zeros((n, n), dtype=bool)
    Adj[a, b] = True
    Adj[b, a] = True
    orig_Adj = Adj.copy()

    rng = np.random.default_rng(seed)
    n_steps = max(25, int(np.ceil((total_mult * m) / chunk_pairs)))
    swaps_done = 0

    for _ in range(n_steps):
        k = min(chunk_pairs, m // 2)
        sub = rng.choice(m, size=2 * k, replace=False)
        orient = rng.random(2 * k) < 0.5
        u = np.where(orient, a[sub], b[sub])
        v = np.where(orient, b[sub], a[sub])
        du = deg[u]

        order = np.lexsort((rng.random(2 * k), du))
        p_a, p_b = order[0::2], order[1::2]
        same = du[p_a] == du[p_b]
        p_a, p_b = p_a[same], p_b[same]
        if len(p_a) == 0:
            continue

        e1, e2 = sub[p_a], sub[p_b]
        u1, v1 = u[p_a], v[p_a]
        u2, v2 = u[p_b], v[p_b]
        nu1, nv1 = np.minimum(u1, v2), np.maximum(u1, v2)
        nu2, nv2 = np.minimum(u2, v1), np.maximum(u2, v1)

        valid = (u1 != v2) & (u2 != v1) & (u1 != u2) & (v1 != v2) & ~((nu1 == nu2) & (nv1 == nv2))
        valid &= (~Adj[nu1, nv1]) & (~Adj[nu2, nv2])
        cand = np.flatnonzero(valid)
        if len(cand) == 0:
            continue

        k1 = nu1[cand] * n + nv1[cand]
        k2 = nu2[cand] * n + nv2[cand]
        all_new = np.concatenate([k1, k2])
        u_vals, u_cnts = np.unique(all_new, return_counts=True)
        c1 = u_cnts[np.searchsorted(u_vals, k1)]
        c2 = u_cnts[np.searchsorted(u_vals, k2)]
        ok = cand[(c1 == 1) & (c2 == 1)]
        if len(ok) == 0:
            continue

        e1_ok, e2_ok = e1[ok], e2[ok]
        Adj[a[e1_ok], b[e1_ok]] = False; Adj[b[e1_ok], a[e1_ok]] = False
        Adj[a[e2_ok], b[e2_ok]] = False; Adj[b[e2_ok], a[e2_ok]] = False
        a[e1_ok], b[e1_ok] = nu1[ok], nv1[ok]
        a[e2_ok], b[e2_ok] = nu2[ok], nv2[ok]
        Adj[a[e1_ok], b[e1_ok]] = True; Adj[b[e1_ok], a[e1_ok]] = True
        Adj[a[e2_ok], b[e2_ok]] = True; Adj[b[e2_ok], a[e2_ok]] = True
        swaps_done += int(len(ok))

    R = to_csr(a, b, n)
    new_jdeg = np.sort(np.minimum(deg[a], deg[b]) * (n + 1) + np.maximum(deg[a], deg[b]))
    assert R.nnz == A.nnz and np.array_equal(np.diff(R.indptr), deg), "Degree mismatch in jointdeg!"
    assert np.array_equal(orig_jdeg, new_jdeg), "Joint degree matrix mismatch!"
    unchanged = orig_Adj[a, b].sum()
    frac_changed = float(1.0 - unchanged / m)
    return R, dict(swaps=swaps_done, edges=m, frac_edges_changed=frac_changed)


def run_rewire_Score():
    out_path = os.path.join(OUT_DIR, 'rewire_Score.json')
    out = json.load(open(out_path)) if os.path.exists(out_path) else {}

    def eval_Score_graph(A_g, d):
        X_s = compute_Score_undirected(A_g)
        X_s = X_s[:, ~np.isnan(X_s).all(0)]
        y = d['y']
        tr, va, te = d['train'][:, 0], d['val'][:, 0], d['test'][:, 0]
        p = model().fit(X_s[tr], y[tr], X_val=X_s[va], y_val=y[va]).predict_proba(X_s[te])[:, 1]
        ap = float(average_precision_score(y[te], p))
        au = float(roc_auc_score(y[te], p))
        pi = float(y[te].mean())
        return dict(auprc=ap, auroc=au, pi=pi, lift=ap - pi)

    for ds in ('tolokers', 'weibo', 'tfinance'):
        if ds in out and all(len(out[ds].get(k, [])) >= 3 for k in ('degseq', 'jointdeg', 'drop30', 'drop50')):
            continue
        d = load(ds)
        n = len(d['y'])
        A = simple_undirected(d['src'], d['dst'], n)
        res = out.get(ds, {})
        if 'original' not in res:
            res['original'] = [eval_Score_graph(A, d)]
            print(f"[Rewire S_core] {ds} original: {res['original'][0]}", flush=True)
        base_lift = res['original'][0]['lift']
        for name, fn in [
            ('degseq', lambda s: fast_rewire_degseq_dense(A, s)),
            ('jointdeg', lambda s: fast_rewire_jointdeg_dense(A, s)),
            ('drop30', lambda s: drop_edges(A, s, 0.3)),
            ('drop50', lambda s: drop_edges(A, s, 0.5)),
        ]:
            res[name] = res.get(name, [])
            for s in range(len(res[name]), 3):
                t0 = time.perf_counter()
                R, meta = fn(SEED + 1 + s)
                r = eval_Score_graph(R, d)
                r.update(meta)
                r['lift_retained'] = r['lift'] / base_lift
                res[name].append(r)
                out[ds] = res
                json.dump(out, open(out_path, 'w'), indent=1)
                print(f"[Rewire S_core] {ds:10s} {name:10s} s={s} | chg={meta.get('frac_edges_changed', -1):.2f} | AUPRC={r['auprc']:.4f} | lift_ret={r['lift_retained']:.3f} | {time.perf_counter()-t0:.1f}s", flush=True)


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else 'all'
    sets = sys.argv[2:] if len(sys.argv) > 2 else ALL_SETS
    if mode in ('all', 'rewire'):
        run_rewire_Score()
    if mode in ('all', 'hgb'):
        for ds in sets:
            run_fixed_hgb(ds)
    if mode in ('all', 'xgb'):
        for ds in sets:
            run_tuned_xgb_cuda(ds)


if __name__ == '__main__':
    main()
