"""Fast 9-way parallel master statistical summary for Paper 14 v3.
Caches duplicate splits (Amazon, YelpChi, Elliptic) and runs all 9 datasets in parallel across CPU cores.
Computes paired differences, AUROC & AUPRC tables, Holm-Bonferroni step-down p-values,
and bootstrap intervals under BOTH Size-Balanced RCM Graph Blocks (G=200, primary)
and Voronoi-BFS Blocks (G=200, G=50, G=500, sensitivity), plus comparisons against
official TUNED GADBench GNNs (Table 4 of Tang et al., 2023)."""
import os, sys, json
from concurrent.futures import ProcessPoolExecutor
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from common import load, DATA, RES, SEED
from cauc import Prepared
from rq12 import AP, ci, GAD

SC = os.path.join(DATA, 'scores')
SC_V3 = os.path.join(SC, 'v3')
RES_V3 = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results_v3')
ALL_SETS = ['reddit', 'weibo', 'amazon', 'yelp', 'tfinance', 'elliptic', 'tolokers', 'questions', 'tsocial']

GNN_TUNED_MODELS = [
    'GCN', 'SGC', 'GIN', 'GraphSAGE', 'GAT', 'GT', 'PNA', 'BGNN', 'GAS',
    'DCI', 'PCGNN', 'BernNet', 'AMNet', 'GAT-sep', 'BWGNN', 'GHRN'
]


def load_score(loc, ds, stem, t):
    if loc == 'v3':
        p = os.path.join(SC_V3, ds, f'{stem}_t{t}.npy')
    else:
        p = os.path.join(SC, loc, ds, f'{stem}_t{t}.npy')
    return np.load(p).astype(np.float64) if os.path.exists(p) else None


def load_blocks(ds, scheme='rcm200'):
    if scheme == 'rcm200':
        return np.load(os.path.join(SC_V3, f'blocks_rcm200_{ds}.npy'))
    return np.load(os.path.join(DATA, 'feat2', f'blocks_{ds}.npz'))[scheme]


def lab_ci(c):
    return 'higher' if c[0] > 0 else ('lower' if c[1] < 0 else 'n.s.')


def two_sided_boot_p(diffs):
    B = len(diffs)
    p_pos = (1 + np.sum(diffs <= 0)) / (B + 1)
    p_neg = (1 + np.sum(diffs >= 0)) / (B + 1)
    return float(min(1.0, 2.0 * min(p_pos, p_neg)))


def holm_adjust(p_dict):
    items = sorted(p_dict.items(), key=lambda kv: kv[1])
    m = len(items)
    adj = {}
    running_max = 0.0
    for idx, (k, p) in enumerate(items):
        running_max = max(running_max, min(1.0, (m - idx) * p))
        adj[k] = float(running_max)
    return adj


def paired_boot_eval(ds, d, blocks, model_specs, pairs, T, compute_auroc=True):
    big = ds == 'tsocial'
    B = int(os.environ.get('P14_B_BIG', '1000')) if big else 1000
    chunk = 10 if big else 100
    G = int(blocks.max()) + 1
    y = d['y']
    draws = np.random.default_rng(SEED + 12).multinomial(G, np.full(G, 1.0 / G), size=B)

    names = list(model_specs.keys())
    M = len(names)
    ap = np.zeros((M, T))
    au = np.zeros((M, T))
    bap = np.zeros((M, T, B))
    bau = np.zeros((M, T, B))
    pi = np.zeros(T)
    bpi = np.zeros((T, B))
    cache = {}
    pi_cache = {}

    for t in range(T):
        te = d['test'][:, t].astype(bool)
        te_bytes = te.tobytes()
        yt = y[te].astype(int)
        bt = blocks[te]
        one = np.zeros(len(yt), dtype=int)
        pi[t] = yt.mean()
        Ws = [draws[a:a + chunk][:, bt].astype(np.float32) for a in range(0, B, chunk)] if not big else None
        if te_bytes in pi_cache:
            bpi[t] = pi_cache[te_bytes]
        else:
            bpi[t] = np.concatenate([
                (W * yt).sum(1) / np.maximum(W.sum(1), 1e-12)
                for W in (Ws if Ws else (draws[a:a + chunk][:, bt].astype(np.float32) for a in range(0, B, chunk)))
            ])
            if not big:
                pi_cache[te_bytes] = bpi[t]

        for i, m in enumerate(names):
            loc, stem = model_specs[m]
            s = load_score(loc, ds, stem, t)
            ck = (te_bytes, s.tobytes()) if not big else None
            if ck is not None and ck in cache:
                ap[i, t], au[i, t], bap[i, t], bau[i, t] = cache[ck]
                continue
            Pa = AP(s, yt)
            ap[i, t] = Pa.value()[0]
            Pr = Prepared(s, yt, one) if compute_auroc else None
            au[i, t] = Pr.value()[0] if compute_auroc else 0.0
            it = Ws if Ws else (draws[a:a + chunk][:, bt].astype(np.float32) for a in range(0, B, chunk))
            r1, r2 = [], []
            for W in it:
                r1.append(Pa.value(W))
                if compute_auroc:
                    r2.append(Pr.value(W))
            bap[i, t] = np.concatenate(r1)
            if compute_auroc:
                bau[i, t] = np.concatenate(r2)
            if ck is not None:
                cache[ck] = (ap[i, t], au[i, t], bap[i, t].copy(), bau[i, t].copy())

    mp, mu = ap.mean(1), au.mean(1)
    bp, bu = bap.mean(1), bau.mean(1)
    p0, bp0 = float(pi.mean()), bpi.mean(0)
    ix = {m: i for i, m in enumerate(names)}

    table = {
        m: dict(
            auprc=float(mp[ix[m]]),
            auprc_sd=float(ap[ix[m]].std()),
            auprc_ci=ci(bp[ix[m]]),
            auroc=float(mu[ix[m]]),
            auroc_sd=float(au[ix[m]].std()),
            auroc_ci=ci(bu[ix[m]]) if compute_auroc else [0.0, 0.0],
        )
        for m in names
    }
    diff = {}
    for a, b in pairs:
        if a not in ix or b not in ix:
            continue
        da_vec = bp[ix[a]] - bp[ix[b]]
        c_ap = ci(da_vec)
        rec_d = dict(
            d_auprc=float(mp[ix[a]] - mp[ix[b]]),
            d_auprc_ci=c_ap,
            p_boot=two_sided_boot_p(da_vec),
            label=lab_ci(c_ap),
        )
        if compute_auroc:
            du_vec = bu[ix[a]] - bu[ix[b]]
            c_au = ci(du_vec)
            rec_d.update(d_auroc=float(mu[ix[a]] - mu[ix[b]]), d_auroc_ci=c_au, label_auroc=lab_ci(c_au))
        diff[f'{a} - {b}'] = rec_d
    return dict(prevalence=p0, bpi=bp0, bp=bp, ix=ix, mp=mp, table=table, diff=diff)


def summarize_one(ds):
    gad_tuned = json.load(open(os.path.join(RES, 'gadbench_tuned.json')))['AUPRC']
    runtime = json.load(open(os.path.join(RES_V3, 'runtime_primitives.json')))
    blocks_diag = json.load(open(os.path.join(RES_V3, 'balanced_blocks_diag.json')))

    new_models_map = {
        'ConsisGAD': ('consisgad_fully', 'ConsisGAD'),
        'DGA-GNN': ('dga_fully', 'DGAGNN'),
        'TFM4GAD': ('tfm_full_v2.5', 'TFM4GAD'),
    }

    d = load(ds)
    T = 1 if ds == 'tsocial' else 10
    b_rcm = load_blocks(ds, 'rcm200')

    specs = {
        'A': ('gbdt', 'A'),
        'F_S': ('gbdt', 'F_S'),
        'F_C': ('gbdt', 'F_C'),
        'F_SC': ('gbdt', 'F_SC'),
        'U_full': ('gbdt', 'U'),
        'A+N_hgb': ('a2', 'hgb_A+N'),
        'U_full+N_hgb': ('a2', 'hgb_U+N'),
        'F_Score': ('v3', 'hgb_F_Score'),
        'U_core': ('v3', 'hgb_U_core'),
        'U_core+N_hgb': ('v3', 'hgb_U_core+N'),
        'XGB-Graph_cpu': ('a2', 'xgb_AN'),
        'XGB-Graph': ('v3', 'xgb_AN'),
        'U_full+N_xgb': ('a2', 'xgb_UN'),
        'U_core+N_xgb': ('v3', 'xgb_UcoreN'),
        'XGB-Graph_nw': ('v3', 'xgb_nw_AN'),
        'U_core+N_nw': ('v3', 'xgb_nw_UcoreN'),
    }
    avail_gad = [m for m in GAD if all(load_score('gad', ds, m, t) is not None for t in range(T))]
    for m in avail_gad:
        specs[m] = ('gad', m)
    avail_new = []
    for m, (loc, stem) in new_models_map.items():
        if ds == 'elliptic' and m == 'DGA-GNN':
            continue
        if all(load_score(loc, ds, stem, t) is not None for t in range(T)):
            specs[m] = (loc, stem)
            avail_new.append(m)

    pairs = [
        ('U_core', 'A'),
        ('U_core', 'U_full'),
        ('U_core+N_hgb', 'A+N_hgb'),
        ('U_core+N_hgb', 'U_core'),
        ('U_core+N_hgb', 'U_full+N_hgb'),
        ('U_core', 'F_Score'),
        ('A', 'F_Score'),
        ('F_Score', 'F_S'),
        ('F_Score', 'F_SC'),
        ('U_core+N_xgb', 'XGB-Graph'),
        ('U_core+N_xgb', 'XGB-Graph_cpu'),
        ('XGB-Graph', 'XGB-Graph_cpu'),
        ('U_core+N_xgb', 'U_full+N_xgb'),
        ('U_core+N_nw', 'XGB-Graph_nw'),
        ('U_core+N_nw', 'U_core+N_xgb'),
        ('XGB-Graph_nw', 'XGB-Graph'),
    ]
    for m in avail_gad:
        pairs.append(('U_core', m))
        pairs.append(('U_full', m))
    for m in avail_new:
        pairs.append((m, 'U_core+N_xgb'))
        pairs.append((m, 'U_core+N_nw'))
        pairs.append((m, 'U_full+N_xgb'))

    res_rcm = paired_boot_eval(ds, d, b_rcm, specs, pairs, T, compute_auroc=True)

    best_gad = max(avail_gad, key=lambda m: res_rcm['table'][m]['auprc'])
    gnn_scores = {m: gad_tuned[ds][m] / 100.0 for m in GNN_TUNED_MODELS if gad_tuned[ds].get(m) is not None}
    pure_gnn_scores = {m: v for m, v in gnn_scores.items() if m != 'BGNN'}
    best_tuned_pure_gnn = max(pure_gnn_scores, key=pure_gnn_scores.get)
    best_tuned_any_gnn = max(gnn_scores, key=gnn_scores.get)
    tuned_xgb_gadbench = gad_tuned[ds]['XGB-Graph'] / 100.0

    p0 = res_rcm['prevalence']
    bp0 = res_rcm['bpi']
    bp = res_rcm['bp']
    ix = res_rcm['ix']
    mp = res_rcm['mp']

    floor_r = {}
    for fl in ('F_Score', 'F_S', 'F_SC'):
        b_ref_vec = bp[ix[best_gad]]
        v_ref = mp[ix[best_gad]]
        rb_best = (bp[ix[fl]] - bp0) / np.maximum(b_ref_vec - bp0, 1e-12)
        v_gnn = pure_gnn_scores[best_tuned_pure_gnn]
        v_pub = max(v / 100.0 for v in gad_tuned[ds].values() if v is not None)
        floor_r[fl] = dict(
            r_best_rerun=float((mp[ix[fl]] - p0) / (v_ref - p0)),
            r_best_rerun_ci=ci(rb_best),
            r_best_tuned_gnn=float((mp[ix[fl]] - p0) / (v_gnn - p0)),
            r_best_published=float((mp[ix[fl]] - p0) / (v_pub - p0)),
            low_ceiling=bool(v_ref - p0 < 0.20),
        )

    # Sensitivity across rcm200, G50, G200, G500 (AUPRC only -> 2x faster, only 5 models!)
    sens = {'rcm200': {k: res_rcm['diff'][k] for k in ('U_core+N_xgb - XGB-Graph', 'U_core+N_xgb - XGB-Graph_cpu', 'U_core+N_nw - XGB-Graph_nw')}}
    small_specs = {
        'XGB-Graph': ('v3', 'xgb_AN'),
        'XGB-Graph_cpu': ('a2', 'xgb_AN'),
        'U_core+N_xgb': ('v3', 'xgb_UcoreN'),
        'U_core+N_nw': ('v3', 'xgb_nw_UcoreN'),
        'XGB-Graph_nw': ('v3', 'xgb_nw_AN'),
    }
    for sch in ['G50', 'G200', 'G500']:
        b_s = load_blocks(ds, sch)
        ev_s = paired_boot_eval(
            ds, d, b_s, small_specs,
            [('U_core+N_xgb', 'XGB-Graph'), ('U_core+N_xgb', 'XGB-Graph_cpu'), ('U_core+N_nw', 'XGB-Graph_nw')],
            T, compute_auroc=False,
        )
        sens[sch] = ev_s['diff']

    hgb_meta = json.load(open(os.path.join(RES_V3, f'hgb_v3_{ds}.json')))
    ps_rec = dict(
        prevalence=p0,
        n_score_cols=hgb_meta['n_score_cols'],
        score_cols=hgb_meta['score_cols'],
        avail_gad=avail_gad,
        avail_new=avail_new,
        best_rerun=best_gad,
        best_tuned_pure_gnn=dict(model=best_tuned_pure_gnn, auprc=pure_gnn_scores[best_tuned_pure_gnn]),
        best_tuned_any_gnn=dict(model=best_tuned_any_gnn, auprc=gnn_scores[best_tuned_any_gnn]),
        gadbench_tuned_xgbgraph=tuned_xgb_gadbench,
        rcm=dict(table=res_rcm['table'], diff=res_rcm['diff']),
        floor_r=floor_r,
        runtime=runtime[ds],
        blocks_diag=blocks_diag[ds],
    )
    print(f'Done {ds}', flush=True)
    return ds, ps_rec, sens


def main():
    master = dict(per_set={}, bootstrap_sensitivity={}, holm_tests={})
    with ProcessPoolExecutor(max_workers=9) as ex:
        for ds, ps_rec, sens in ex.map(summarize_one, ALL_SETS):
            master['per_set'][ds] = ps_rec
            master['bootstrap_sensitivity'][ds] = sens

    p_raw_rcm = {ds: master['per_set'][ds]['rcm']['diff']['U_core+N_xgb - XGB-Graph']['p_boot'] for ds in ALL_SETS}
    p_raw_nw = {ds: master['per_set'][ds]['rcm']['diff']['U_core+N_nw - XGB-Graph_nw']['p_boot'] for ds in ALL_SETS}
    master['holm_tests'] = dict(
        weighted_xgb_rcm200=dict(raw=p_raw_rcm, holm=holm_adjust(p_raw_rcm)),
        unweighted_xgb_rcm200=dict(raw=p_raw_nw, holm=holm_adjust(p_raw_nw)),
    )

    out_file = os.path.join(RES_V3, 'v3_master_summary.json')
    json.dump(master, open(out_file, 'w'), indent=1)
    print(f'\nSaved {out_file}!', flush=True)


if __name__ == '__main__':
    main()
