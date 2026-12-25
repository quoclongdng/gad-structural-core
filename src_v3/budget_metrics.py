"""Precision and recall at a fixed review budget for the tuned comparison (U_core+N against XGB-Graph).

Budgets: 0.5%, 1% and 5% of the test nodes, and K = number of test positives (precision = recall there).
Same stored scores, splits, RCM-200 blocks and draws as v3_summary.paired_boot_eval.
Usage: budget_metrics.py <dataset> [...]  -> results_v3/budget/<dataset>.json
       budget_metrics.py --merged yelp amazon -> <dataset>_merged.json (U_core without per-relation degrees)"""
import json, os, sys
import numpy as np
import v3_summary as V
from common import load, SEED

KEYS = ('0.005', '0.01', '0.05', 'pos')
B = 1000


def hits(W, Wy):
    """W, Wy: draws x nodes in score order. Precision at each budget, last selected node counted pro rata."""
    cw, cy = np.cumsum(W, 1, dtype=np.float64), np.cumsum(Wy, 1, dtype=np.float64)
    out = []
    for k in KEYS:
        K = cy[:, -1] if k == 'pos' else np.maximum(1.0, np.floor(float(k) * cw[:, -1]))
        row = []
        for i in range(len(W)):
            j = np.searchsorted(cw[i], K[i])
            lo_w, lo_y = (cw[i, j - 1], cy[i, j - 1]) if j else (0.0, 0.0)
            row.append((lo_y + (K[i] - lo_w) * (Wy[i, j] > 0)) / K[i])
        out.append(row)
    return np.array(out).T, cy[:, -1] / cw[:, -1]


def run(ds, suf=''):
    STEMS = ('xgb_AN', 'xgb_UcoreN' + suf, 'xgb_nw_AN', 'xgb_nw_UcoreN' + suf)
    z, blocks = load(ds), V.load_blocks(ds)
    T = 1 if ds == 'tsocial' else 10
    G = int(blocks.max()) + 1
    draws = np.random.default_rng(SEED + 12).multinomial(G, np.full(G, 1.0 / G), size=B).astype(np.float32)
    chunk = 10 if ds == 'tsocial' else 100
    pt, bt, cache = {s: [] for s in STEMS}, {s: [] for s in STEMS}, {}
    for t in range(T):
        te = z['test'][:, t].astype(bool)
        y, b = z['y'][te].astype(np.float32), blocks[te]
        for s in STEMS:
            p = V.load_score('v3', ds, s, t)
            key = (te.tobytes(), p.tobytes()) if ds != 'tsocial' else (s,)
            if key not in cache:
                o = np.argsort(-p, kind='stable')
                yo, bo = y[o], b[o]
                point = hits(np.ones((1, len(yo)), np.float32), yo[None])[0][0]
                boot = np.concatenate([hits(draws[a:a + chunk][:, bo], draws[a:a + chunk][:, bo] * yo)[0]
                                       for a in range(0, B, chunk)])
                cache[key] = (point, boot)
            pt[s].append(cache[key][0]); bt[s].append(cache[key][1])
    P = {s: np.mean(pt[s], 0) for s in STEMS}
    Q = {s: np.mean(bt[s], 0) for s in STEMS}
    rec = dict(T=T, value={s: dict(zip(KEYS, map(float, P[s]))) for s in STEMS}, diff={})
    for tag, a, c in (('w', STEMS[1], STEMS[0]), ('nw', STEMS[3], STEMS[2])):
        d = Q[a] - Q[c]
        rec['diff'][tag] = {k: dict(d=float(P[a][i] - P[c][i]), ci=[float(x) for x in np.percentile(d[:, i], [2.5, 97.5])],
                                    p=float(V.two_sided_boot_p(d[:, i]))) for i, k in enumerate(KEYS)}
    out = os.path.join(V.RES_V3, 'budget'); os.makedirs(out, exist_ok=True)
    json.dump(rec, open(os.path.join(out, ds + suf + '.json'), 'w'), indent=1)
    print(ds, 'w', {k: (round(v['d'], 4), [round(x, 4) for x in v['ci']]) for k, v in rec['diff']['w'].items()},
          '\n   nw', {k: (round(v['d'], 4), [round(x, 4) for x in v['ci']]) for k, v in rec['diff']['nw'].items()}, flush=True)


if __name__ == '__main__':
    suf = '_merged' if '--merged' in sys.argv else ''
    for ds in [a for a in sys.argv[1:] if a != '--merged']:
        run(ds, suf)
