"""Paired effect of removing the class weight for tuned U_core+N (w=1 minus weighted)."""
import os, json
import v3_summary as V
from common import load

if __name__ == '__main__':
    out = {}
    for ds in V.ALL_SETS:
        d = load(ds)
        b = V.load_blocks(ds, 'rcm200')
        T = 1 if ds == 'tsocial' else 10
        specs = {'w': ('v3', 'xgb_UcoreN'), 'nw': ('v3', 'xgb_nw_UcoreN')}
        r = V.paired_boot_eval(ds, d, b, specs, [('nw', 'w')], T, compute_auroc=False)
        v = list(r['diff'].values())[0]
        out[ds] = dict(w=r['table']['w']['auprc'], nw=r['table']['nw']['auprc'], d=v['d_auprc'], ci=v['d_auprc_ci'], p=v['p_boot'], T=T)
        print(ds, out[ds], flush=True)
    adj = V.holm_adjust({k: v['p'] for k, v in out.items()})
    for k in out:
        out[k]['p_holm'] = adj[k]
    json.dump(out, open(os.path.join(V.RES_V3, 'weight_pairs.json'), 'w'), indent=1)
    print(json.dumps(adj))
