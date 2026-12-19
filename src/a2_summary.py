"""Step 2a of direction A: paired block-bootstrap differences for the feature-group table (fixed GBDT) and the tuned table (XGBoost),
plus the code checks k1/k2 and the pre-registered counts for Q1-Q3.
  python a2_summary.py   -> results/a2_summary.json"""
import os, json, numpy as np
from sklearn.metrics import average_precision_score
from common import load, DATA, RES, SEED
from cauc import Prepared
from rq12 import AP, ci, SETS
A2 = os.path.join(DATA, 'scores', 'a2')
HGB = {'A': ('gbdt', 'A'), 'A+S': ('a2', 'hgb_A+S'), 'A+C': ('a2', 'hgb_A+C'), 'U': ('gbdt', 'U'), 'A+N': ('a2', 'hgb_A+N'), 'U+N': ('a2', 'hgb_U+N')}
XGB = {'A+N': ('a2', 'xgb_AN'), 'U': ('a2', 'xgb_U'), 'U+N': ('a2', 'xgb_UN')}
PAIRS_H = [('U+N', 'U'), ('U', 'A+N'), ('U+N', 'A+N'), ('U', 'A+S'), ('U', 'A+C'), ('U', 'A')]; PAIRS_X = [('U+N', 'U'), ('U', 'A+N'), ('U+N', 'A+N')]


def lab(c): return 'cao hon' if c[0] > 0 else ('thap hon' if c[1] < 0 else 'khong tach duoc')


def boot(ds, d, blocks, models, pairs, T):
    B = 200 if ds == 'tsocial' else 1000; chunk = 4 if ds == 'tsocial' else 100; y = d['y']; G = 200
    draws = np.random.default_rng(SEED + 12).multinomial(G, np.full(G, 1.0 / G), size=B); names = list(models); M = len(names)
    ap = np.zeros((M, T)); au = np.zeros((M, T)); bap = np.zeros((M, T, B)); bau = np.zeros((M, T, B))
    for t in range(T):
        te = d['test'][:, t]; yt = y[te].astype(int); bt = blocks[te]; one = np.zeros(len(yt), int)
        for i, m in enumerate(names):
            kind, stem = models[m]; s = np.load(os.path.join(DATA, 'scores', kind, ds, '%s_t%d.npy' % (stem, t))).astype(np.float64)
            Pa = AP(s, yt); Pr = Prepared(s, yt, one); ap[i, t] = Pa.value()[0]; au[i, t] = Pr.value()[0]; r1 = []; r2 = []
            for a in range(0, B, chunk):
                W = draws[a:a + chunk][:, bt].astype(np.float32); r1.append(Pa.value(W)); r2.append(Pr.value(W))
            bap[i, t] = np.concatenate(r1); bau[i, t] = np.concatenate(r2)
    mp, mu, bp, bu = ap.mean(1), au.mean(1), bap.mean(1), bau.mean(1); ix = {m: i for i, m in enumerate(names)}
    out = dict(trials=T, B=B, table={m: dict(auprc=float(mp[ix[m]]), auprc_ci=ci(bp[ix[m]]), auroc=float(mu[ix[m]])) for m in names}, diff={})
    for a, b in pairs:
        c = ci(bp[ix[a]] - bp[ix[b]]); dv = float(mp[ix[a]] - mp[ix[b]]); cu = ci(bu[ix[a]] - bu[ix[b]])
        out['diff']['%s - %s' % (a, b)] = dict(d_auprc=dv, d_auprc_ci=c, label=lab(c), within_001=bool(abs(dv) <= 0.01), d_auroc=float(mu[ix[a]] - mu[ix[b]]), d_auroc_ci=cu, label_auroc=lab(cu))
    return out


def main():
    tuned = json.load(open(os.path.join(RES, 'gadbench_tuned.json')))['AUPRC']; out = dict(per_set={})
    for ds in SETS:
        T = 1 if ds == 'tsocial' else 10; tp = [os.path.join(RES, 'a2_tune', '%s_t%d.json' % (ds, t)) for t in range(T)]
        if not all(os.path.exists(p) for p in tp) or not os.path.exists(os.path.join(RES, 'a2_ablate_%s.json' % ds)): print('thieu', ds); continue
        d = load(ds); blocks = np.load(os.path.join(DATA, 'feat2', 'blocks_%s.npz' % ds))['G200']
        tj = [json.load(open(p)) for p in tp]; own = [v for v in tj if 'same_as' not in v]; s0 = tj[0]; te = d['test'][:, 0]
        assert all(v[k]['trials_done'] == v['K'] for v in own for k in ('AN', 'U', 'UN')), 'trials_done < K in ' + ds
        old = float(average_precision_score(d['y'][te], np.load(os.path.join(DATA, 'scores', 'gad', ds, 'XGBGraph_t0.npy'))))
        r = dict(hgb=boot(ds, d, blocks, HGB, PAIRS_H, T), xgb_tuned=boot(ds, d, blocks, XGB, PAIRS_X, T), K=s0['K'], n_distinct_splits=len(own),
                 trials_done={k: [v[k]['trials_done'] for v in own] for k in ('AN', 'U', 'UN')}, seconds={k: float(sum(v[k]['seconds'] for v in own)) for k in ('AN', 'U', 'UN')},
                 best_configs={k: [v[k]['best_config'] for v in own] for k in ('AN', 'U', 'UN')},
                 k1=dict(an_default_t0=s0['AN']['test_auprc_default'], xgbgraph_saved_t0=old, ok=bool(abs(s0['AN']['test_auprc_default'] - old) <= 0.005)),
                 an_tuned_t0=s0['AN']['test_auprc'], gadbench_table4_xgbgraph=tuned[ds]['XGB-Graph'] / 100.0)
        out['per_set'][ds] = r; print(ds, 'xong', flush=True)
    P = out['per_set']; x = lambda ds, k: P[ds]['xgb_tuned']['diff'][k]
    out['counts'] = dict(n_sets=len(P), k1_ok=sum(v['k1']['ok'] for v in P.values()),
        Q1_UN_higher_than_U_gt001=sum(x(s, 'U+N - U')['label'] == 'cao hon' and x(s, 'U+N - U')['d_auprc'] > 0.01 for s in P),
        Q2_U_lower_than_AN_gt001=sum(x(s, 'U - A+N')['label'] == 'thap hon' and abs(x(s, 'U - A+N')['d_auprc']) > 0.01 for s in P),
        Q3_UN_higher_than_AN=sum(x(s, 'U+N - A+N')['label'] == 'cao hon' for s in P))
    c = out['counts']; c.update(Q1_holds=bool(c['Q1_UN_higher_than_U_gt001'] <= 2), Q2_holds=bool(c['Q2_U_lower_than_AN_gt001'] <= 2), Q3_holds=bool(c['Q3_UN_higher_than_AN'] >= 5))
    json.dump(out, open(os.path.join(RES, 'a2_summary.json'), 'w'), indent=1); print(json.dumps(c, indent=1))


if __name__ == '__main__': main()
