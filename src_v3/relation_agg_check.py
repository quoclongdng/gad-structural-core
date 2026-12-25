"""Relation-wise neighbour aggregation on Amazon and YelpChi.

N_rel concatenates the parameter-free aggregation of XGB-Graph computed separately on each relation. Same search
configurations, learner, split and blocks as run_v3_experiments.py. Output: results_v3/relation_agg_check_<dataset>.json
Usage: relation_agg_check.py verify|run <dataset>"""
import os, sys, json
import numpy as np
import xgboost as xgb
from sklearn.metrics import average_precision_score

import v3_summary as V
from run_v3_experiments import extract_Score_from_cached, FEAT3, SC_V3, OUT_DIR
from common import load
from a2_tune import configs
import torch, dgl
import dgl.function as fn

LMAX = 4


def layers(src, dst, n, X, agg):
    """h_0 = x, h_l = agg over in-neighbours of h_{l-1}; returns [h_1 .. h_LMAX]."""
    g = dgl.graph((torch.from_numpy(src.astype(np.int64)), torch.from_numpy(dst.astype(np.int64))), num_nodes=n)
    h, out = torch.from_numpy(X), []
    f = getattr(fn, agg)
    for _ in range(LMAX):
        with g.local_scope():
            g.ndata['h'] = h
            g.update_all(fn.copy_u('h', 'm'), f('m', 'h'))
            h = g.ndata['h']
        out.append(h.numpy())
    return out


def rels(z):
    return sorted(k[4:-4] for k in z if k.startswith('rel_') and k.endswith('_src'))


def fit(M, y, tr, va, te, w, c0, nr):
    d = xgb.QuantileDMatrix(M[tr], label=y[tr].astype(np.float32), weight=w)
    b = xgb.train(dict(tree_method='hist', device='cuda', objective='binary:logistic', seed=0, **c0), d, num_boost_round=nr)
    return b.predict(xgb.QuantileDMatrix(M[va], ref=d)), b.predict(xgb.QuantileDMatrix(M[te], ref=d))


def main(mode, ds):
    z = load(ds); y, X = z['y'].astype(int), z['x'].astype(np.float32); n, d = X.shape
    tr, va, te = (z[k][:, 0].astype(bool) for k in ('train', 'val', 'test'))
    if mode == 'verify':
        for a in ('mean', 'sum', 'max'):
            N = np.hstack(layers(z['src'], z['dst'], n, X, a)); F = np.load(os.path.join(FEAT3, f'{ds}_{a}.npy'))
            print(ds, a, N.shape, F.shape, 'max rel diff', float(np.max(np.abs(N - F[:, :N.shape[1]]) / (1 + np.abs(F[:, :N.shape[1]])))), flush=True)
        return
    S, _ = extract_Score_from_cached(ds); S = S[:, ~np.isnan(S).all(0)].astype(np.float32)
    ytr = y[tr].astype(np.float32); w = np.where(ytr == 0, 1.0, (1 - ytr).sum() / max(ytr.sum(), 1)).astype(np.float32)
    H = {a: [layers(z[f'rel_{r}_src'], z[f'rel_{r}_dst'], n, X, a) for r in rels(z)] for a in ('mean', 'sum', 'max')}
    cf, rec = configs(0, 100), {}
    old = json.load(open(os.path.join(OUT_DIR, 'tune_v3', f'{ds}_t0.json')))
    for stem, wt in (('xgb_AN', w), ('xgb_nw_AN', None)):   # refit of the stored A+N model must reproduce its scores
        c = dict(cf[old[stem]['best_trial']]); L, a, nr = c.pop('num_layers'), c.pop('agg'), c.pop('n_estimators', 100)
        M = np.hstack([X, np.load(os.path.join(FEAT3, f'{ds}_{a}.npy'), mmap_mode='r')[:, :L * d]])
        p = fit(M, y, tr, va, te, wt, c, nr)[1]; q = V.load_score('v3', ds, stem, 0)
        print(ds, stem, 'refit AUPRC', average_precision_score(y[te], p), 'stored', average_precision_score(y[te], q), flush=True)
    for stem, base, wt in (('xgb_ANrel', X, w), ('xgb_UcoreNrel', np.hstack([S, X]), w), ('xgb_nw_ANrel', X, None), ('xgb_nw_UcoreNrel', np.hstack([S, X]), None)):
        best, vs = None, []
        for i, c in enumerate(cf):
            c = dict(c); L, a, nr = c.pop('num_layers'), c.pop('agg'), c.pop('n_estimators', 100)
            M = np.hstack([base] + [np.hstack(h[:L]) for h in H[a]])
            pv, pt = fit(M, y, tr, va, te, wt, c, nr)
            vs.append(float(average_precision_score(y[va], pv)))
            if best is None or vs[-1] > vs[best[0]]: best = (i, pt)
        for t in range(10): np.save(os.path.join(SC_V3, ds, f'{stem}_t{t}.npy'), best[1].astype(np.float32))
        rec[stem] = dict(best_trial=best[0], val_auprc=vs[best[0]], config=cf[best[0]], n_cols=int(M.shape[1]))
        print(ds, stem, rec[stem], flush=True)
    specs = {k: ('v3', s) for k, s in (('AN', 'xgb_AN'), ('ANrel', 'xgb_ANrel'), ('U', 'xgb_UcoreN'), ('Urel', 'xgb_UcoreNrel'), ('AN_nw', 'xgb_nw_AN'),
             ('ANrel_nw', 'xgb_nw_ANrel'), ('U_nw', 'xgb_nw_UcoreN'), ('Urel_nw', 'xgb_nw_UcoreNrel'))}
    pairs = [(a + s, b + s) for s in ('', '_nw') for a, b in (('ANrel', 'AN'), ('Urel', 'ANrel'), ('Urel', 'U'))]
    out = dict(relations=rels(z), tuned=rec)
    for sch in ('rcm200', 'G200'):
        r = V.paired_boot_eval(ds, z, V.load_blocks(ds, sch), specs, pairs, 10)
        out[sch] = dict(table={k: (v['auprc'], v['auroc']) for k, v in r['table'].items()}, diff=r['diff'])
        for k, v in r['diff'].items():
            print(ds, sch, k, round(v['d_auprc'], 4), [round(q, 4) for q in v['d_auprc_ci']], 'p', round(v['p_boot'], 4), flush=True)
    print(ds, {k: round(v[0], 4) for k, v in out['rcm200']['table'].items()}, flush=True)
    json.dump(out, open(os.path.join(OUT_DIR, f'relation_agg_check_{ds}.json'), 'w'), indent=1, default=float)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
