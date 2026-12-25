"""Forest plot of the survey: tuned comparison with merged-degree rows (a), DGA-GNN and TFM4GAD (b).
Usage: python make_forest_is.py <output pdf>"""
import json, os, sys
import make_figs_v3 as F
import matplotlib.pyplot as plt

M = json.load(open(os.path.join(F.RES_V3, 'v3_master_summary.json')))['per_set']
C = json.load(open(os.path.join(F.RES_V3, 'merged_degree_check.json')))
left, right = [], []
for ds in F.SETS:
    d = M[ds]['rcm']['diff']
    left.append((F.NAME[ds], d['U_core+N_xgb - XGB-Graph']))
    if ds in C:
        left.append((F.NAME[ds] + ', merged', C[ds]['rcm200']['diff']['merged - AN']))
    right += [(f'{m}, {F.NAME[ds]}', d[k]) for m in ('DGA-GNN', 'TFM4GAD') for k in [f'{m} - U_core+N_xgb'] if k in d]
fig, ax = plt.subplots(1, 2, figsize=(7.1, 3.2), gridspec_kw=dict(width_ratios=[1, 1]))
F.draw_forest_panel(ax[0], left, '(a) Tuned U_core+N minus tuned XGB-Graph', lim=(-0.03, 0.05))
F.draw_forest_panel(ax[1], right, '(b) Later detector minus tuned U_core+N', lim=(-0.04, 0.09))
fig.tight_layout()
fig.savefig(sys.argv[1], metadata={'Creator': None, 'Producer': None, 'CreationDate': None})
print(len(left), len(right), [r[0] for r in right])
