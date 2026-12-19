"""Later detectors against tuned U_core+N at w=1 (paired, RCM block bootstrap)."""
import os, json
import v3_summary as V
from common import load

LATER = {'TFM4GAD': ('tfm_full_v2.5', 'TFM4GAD', ['reddit', 'weibo', 'amazon', 'tfinance', 'tolokers']),
         'ConsisGAD': ('consisgad_fully', 'ConsisGAD', ['amazon', 'yelp', 'tfinance', 'tsocial']),
         'DGA-GNN': ('dga_fully', 'DGAGNN', ['amazon', 'yelp', 'tfinance', 'tsocial'])}

if __name__ == '__main__':
    out = {}
    for ds in V.ALL_SETS:
        ms = [m for m in LATER if ds in LATER[m][2]]
        if not ms:
            continue
        d = load(ds)
        b = V.load_blocks(ds, 'rcm200')
        T = 1 if ds == 'tsocial' else 10
        specs = {'nw': ('v3', 'xgb_nw_UcoreN'), 'w': ('v3', 'xgb_UcoreN')}
        for m in ms:
            specs[m] = (LATER[m][0], LATER[m][1])
        pairs = [(m, 'nw') for m in ms] + [(m, 'w') for m in ms]
        r = V.paired_boot_eval(ds, d, b, specs, pairs, T, compute_auroc=False)
        out[ds] = dict(table={k: v['auprc'] for k, v in r['table'].items()},
                       diff={k: dict(d=v['d_auprc'], ci=v['d_auprc_ci'], p=v['p_boot']) for k, v in r['diff'].items()})
        print(ds, json.dumps(out[ds]), flush=True)
    json.dump(out, open(os.path.join(V.RES_V3, 'later_vs_nw.json'), 'w'), indent=1)
