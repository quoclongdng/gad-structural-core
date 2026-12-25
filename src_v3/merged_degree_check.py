"""Multi-relation check on Amazon and YelpChi: S_core with and without the per-relation degree columns.

Same configurations, split, learner and blocks as run_v3_experiments.py; only the deg_in_<rel>/deg_out_<rel>
columns are removed, so the structural columns read the same merged edges as the aggregation N.
Output: results_v3/merged_degree_check.json"""
import os, json
import numpy as np
import xgboost as xgb
from sklearn.metrics import average_precision_score

import v3_summary as V
from run_v3_experiments import extract_Score_from_cached, FEAT3, SC_V3, OUT_DIR
from common import load, model
from a2_tune import configs


def merged_core(ds):
    S, cols = extract_Score_from_cached(ds)
    keep = [i for i, c in enumerate(cols) if not (c.startswith('deg_in_') or c.startswith('deg_out_'))]
    S = S[:, keep]
    return S[:, ~np.isnan(S).all(0)], [cols[i] for i in keep], [c for c in cols if c not in {cols[i] for i in keep}]


def save_all(ds, stem, p):
    for t in range(10):
        np.save(os.path.join(SC_V3, ds, f'{stem}_t{t}.npy'), p.astype(np.float32))


def run(ds):
    z = load(ds)
    y, X = z['y'].astype(int), z['x']
    tr, va, te = (z[k][:, 0].astype(bool) for k in ('train', 'val', 'test'))
    assert all(np.array_equal(z[k][:, t], z[k][:, 0]) for k in ('train', 'val', 'test') for t in range(10))
    S, kept, removed = merged_core(ds)
    print(ds, 'kept', kept, 'removed', removed, flush=True)
    N = {a: np.load(os.path.join(FEAT3, f'{ds}_{a}.npy'), mmap_mode='r') for a in ('mean', 'sum', 'max')}
    d = X.shape[1]

    X64 = X.astype(np.float64)
    for name, M in (('F_Score', S), ('U_core', np.hstack([S, X64])),
                    ('U_core+N', np.hstack([S, X64, N['mean'][:, :2 * d].astype(np.float64)]))):
        m = model().fit(M[tr], y[tr], X_val=M[va], y_val=y[va])
        save_all(ds, f'hgb_{name}_merged', m.predict_proba(M[te])[:, 1])

    ytr = y[tr].astype(np.float32)
    w = np.where(ytr == 0, 1.0, (1 - ytr).sum() / max(ytr.sum(), 1)).astype(np.float32)
    cf = configs(0, 100)
    S32, X32 = S.astype(np.float32), X.astype(np.float32)
    rec = {}
    for stem, wt in (('xgb_UcoreN_merged', w), ('xgb_nw_UcoreN_merged', None)):
        vs, best = np.empty(len(cf)), None
        for i, c0 in enumerate(cf):
            c = dict(c0)
            L, agg, nr = c.pop('num_layers'), c.pop('agg'), c.pop('n_estimators', 100)
            M = np.hstack([S32, X32, np.asarray(N[agg][:, :L * d], dtype=np.float32)])
            dtr = xgb.QuantileDMatrix(M[tr], label=ytr, weight=wt)
            par = dict(tree_method='hist', device='cuda', objective='binary:logistic', seed=0, **c)
            bst = xgb.train(par, dtr, num_boost_round=nr)
            vs[i] = average_precision_score(y[va], bst.predict(xgb.QuantileDMatrix(M[va], ref=dtr)))
            if best is None or vs[i] > vs[best[0]]:
                best = (i, bst.predict(xgb.QuantileDMatrix(M[te], ref=dtr)))
        save_all(ds, stem, best[1])
        rec[stem] = dict(best_trial=int(best[0]), val_auprc=float(vs[best[0]]), config=cf[best[0]])
        print(ds, stem, rec[stem], flush=True)

    specs = {'AN': ('v3', 'xgb_AN'), 'full': ('v3', 'xgb_UcoreN'), 'merged': ('v3', 'xgb_UcoreN_merged'),
             'AN_nw': ('v3', 'xgb_nw_AN'), 'full_nw': ('v3', 'xgb_nw_UcoreN'), 'merged_nw': ('v3', 'xgb_nw_UcoreN_merged'),
             'A_hgb+N': ('a2', 'hgb_A+N'), 'full_hgb+N': ('v3', 'hgb_U_core+N'), 'merged_hgb+N': ('v3', 'hgb_U_core+N_merged'),
             'full_hgb': ('v3', 'hgb_U_core'), 'merged_hgb': ('v3', 'hgb_U_core_merged'),
             'F_full': ('v3', 'hgb_F_Score'), 'F_merged': ('v3', 'hgb_F_Score_merged')}
    pairs = [('full', 'AN'), ('merged', 'AN'), ('full', 'merged'), ('full_nw', 'AN_nw'), ('merged_nw', 'AN_nw'),
             ('full_nw', 'merged_nw'), ('full_hgb+N', 'A_hgb+N'), ('merged_hgb+N', 'A_hgb+N'),
             ('full_hgb', 'merged_hgb'), ('F_full', 'F_merged')]
    out = dict(kept=kept, removed=removed, tuned=rec)
    for sch in ('rcm200', 'G200', 'G500'):
        try:
            b = V.load_blocks(ds, sch)
        except Exception as e:
            print('skip', sch, repr(e)); continue
        r = V.paired_boot_eval(ds, z, b, specs, pairs, 10)
        out[sch] = dict(table={k: (v['auprc'], v['auroc']) for k, v in r['table'].items()}, diff=r['diff'])
        for k, v in r['diff'].items():
            print(ds, sch, k, round(v['d_auprc'], 4), [round(q, 4) for q in v['d_auprc_ci']], 'p', round(v['p_boot'], 4), flush=True)
    print(ds, {k: round(v[0], 4) for k, v in out['rcm200']['table'].items()}, flush=True)
    return out


if __name__ == '__main__':
    res = {ds: run(ds) for ds in ('yelp', 'amazon')}
    json.dump(res, open(os.path.join(OUT_DIR, 'merged_degree_check.json'), 'w'), indent=1, default=float)
