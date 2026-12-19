import os, sys, json
import numpy as np
import v3_summary as V
from common import load
if __name__ == '__main__':
    ds = 'tsocial'
    d = load(ds)
    b = V.load_blocks(ds, 'rcm200')
    specs = {'XGB-Graph': ('v3', 'xgb_AN'), 'U_core+N_xgb': ('v3', 'xgb_UcoreN'), 'XGB-Graph_nw': ('v3', 'xgb_nw_AN'), 'U_core+N_nw': ('v3', 'xgb_nw_UcoreN')}
    pairs = [('U_core+N_xgb', 'XGB-Graph'), ('U_core+N_nw', 'XGB-Graph_nw')]
    r = V.paired_boot_eval(ds, d, b, specs, pairs, 1, compute_auroc=False)
    out = {k: {kk: v[kk] for kk in ('d_auprc', 'd_auprc_ci', 'p_boot')} for k, v in r['diff'].items()}
    out['B'] = int(r['bp'].shape[1])
    print(json.dumps(out))
    json.dump(out, open(os.path.join(V.RES_V3, 'check_tsocial_p_B%d.json' % out['B']), 'w'), indent=1)
