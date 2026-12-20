"""Paired summaries for (a) the ten T-Social splits of the tuned pair and (b) the tuned learner on the primitive set
chosen without the labels of each development dataset. Paired block bootstrap as in v3_summary."""
import os, sys, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, '..', 'src'))
from common import load
import v3_summary as V

OUT = os.path.join(HERE, '..', 'results_v3')
what = sys.argv[1]


def short(ev):
    return dict(table={k: v['auprc'] for k, v in ev['table'].items()}, diff=ev['diff'])


if what == 'tsocial':
    ds = 'tsocial'; d = load(ds)
    per = {}
    for t in range(10):
        r = json.load(open(os.path.join(OUT, 'tune_v3', f'{ds}_t{t}.json')))
        per[t] = {k: r[k]['test_auprc'] for k in ('xgb_AN', 'xgb_UcoreN', 'xgb_nw_AN', 'xgb_nw_UcoreN')}
    dw = [per[t]['xgb_UcoreN'] - per[t]['xgb_AN'] for t in range(10)]
    dn = [per[t]['xgb_nw_UcoreN'] - per[t]['xgb_nw_AN'] for t in range(10)]
    res = dict(per_split=per, diff_w=dw, diff_nw=dn)
    print('w   mean %.4f min %.4f max %.4f' % (np.mean(dw), min(dw), max(dw)))
    print('w=1 mean %.4f min %.4f max %.4f' % (np.mean(dn), min(dn), max(dn)))
    print({k: round(float(np.mean([per[t][k] for t in range(10)])), 4) for k in per[0]}, flush=True)
    specs = {k: ('v3', k) for k in per[0]}
    ev = V.paired_boot_eval(ds, d, V.load_blocks(ds, 'rcm200'), specs,
                            [('xgb_UcoreN', 'xgb_AN'), ('xgb_nw_UcoreN', 'xgb_nw_AN')], 10, compute_auroc=False)
    res.update(short(ev))
    print({k: (round(v['d_auprc'], 4), [round(a, 4) for a in v['d_auprc_ci']], v['label']) for k, v in ev['diff'].items()})
    json.dump(res, open(os.path.join(OUT, 'tsocial_splits.json'), 'w'), indent=1)
else:
    res = {}
    for ds in ['weibo', 'yelp', 'elliptic', 'tfinance', 'tolokers']:
        d = load(ds)
        stems = ['xgb_AN', 'xgb_UcoreN', 'xgb_UlodoN', 'xgb_nw_AN', 'xgb_nw_UcoreN', 'xgb_nw_UlodoN']
        pairs = [('xgb_UlodoN', 'xgb_UcoreN'), ('xgb_UlodoN', 'xgb_AN'), ('xgb_UcoreN', 'xgb_AN'),
                 ('xgb_nw_UlodoN', 'xgb_nw_UcoreN'), ('xgb_nw_UlodoN', 'xgb_nw_AN'), ('xgb_nw_UcoreN', 'xgb_nw_AN')]
        ev = V.paired_boot_eval(ds, d, V.load_blocks(ds, 'rcm200'), {k: ('v3', k) for k in stems}, pairs, 10, compute_auroc=False)
        res[ds] = short(ev)
        print(ds, {k: round(v['auprc'], 4) for k, v in ev['table'].items()})
        for k, v in ev['diff'].items():
            print('   ', k, round(v['d_auprc'], 4), [round(a, 4) for a in v['d_auprc_ci']], v['label'], flush=True)
    json.dump(res, open(os.path.join(OUT, 'lodo_tuned.json'), 'w'), indent=1)
