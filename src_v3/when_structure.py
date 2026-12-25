"""Descriptive reading: does the ratio of structure-only to attribute-only lift order the gain from S_core?
One ratio, two outcomes, fixed before computing. Stored results only.
Output: results_v3/when_structure.json"""
import json, os
import numpy as np
from scipy.stats import spearmanr
HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, '..', 'results_v3')
SETS = ['reddit', 'weibo', 'amazon', 'yelp', 'tfinance', 'elliptic', 'tolokers', 'questions', 'tsocial']
M = json.load(open(os.path.join(R, 'v3_master_summary.json')))['per_set']
P = json.load(open(os.path.join(R, 'prune_loop_dev8.json')))['stages']['Attributes_only']
SV = json.load(open(os.path.join(R, 'score_val_dev8.json')))['per_ds']


def main(npz):
    out = {}
    for ds in SETS:
        t, d, pi = M[ds]['rcm']['table'], M[ds]['rcm']['diff'], M[ds]['prevalence']
        f, a = t['F_Score']['auprc'], t['A']['auprc']
        r = dict(pi=pi, F=f, A=a, R_test=(f - pi) / (a - pi),
                 D1=d['U_core - A']['d_auprc'], D2=d['U_core+N_xgb - XGB-Graph']['d_auprc'])
        if ds in SV:
            z = np.load(os.path.join(npz, ds + '.npz'))
            y, va = z['y'], z['val']
            pv = np.mean([y[va[:, i].astype(bool)].mean() for i in range(va.shape[1])])
            r.update(pi_val=float(pv), R_val=(SV[ds]['val_floor'] - pv) / (P[ds]['val_X'] - pv))
        out[ds] = r
    dev = [s for s in SETS if s in SV]
    rho = lambda S, x, y: float(spearmanr([out[s][x] for s in S], [out[s][y] for s in S])[0])
    res = dict(per_set=out, spearman={'R_test,D1 (9)': rho(SETS, 'R_test', 'D1'), 'R_test,D2 (9)': rho(SETS, 'R_test', 'D2'),
                                      'R_val,D1 (8)': rho(dev, 'R_val', 'D1'), 'R_val,D2 (8)': rho(dev, 'R_val', 'D2')})
    json.dump(res, open(os.path.join(R, 'when_structure.json'), 'w'), indent=1)
    for s in sorted(SETS, key=lambda s: -out[s]['R_test']):
        print(s, {k: round(v, 3) for k, v in out[s].items()})
    print(res['spearman'])


if __name__ == '__main__':
    import sys
    main(sys.argv[1])
