"""Pipeline check: mean AUROC of each re-run GADBench model compared with Table 12 (default settings).
Passes if |difference| <= 0.02 on >= 3 of the 8 small datasets.   python framecheck.py   Output: results/framecheck.json"""
import os, json, numpy as np
from sklearn.metrics import roc_auc_score, average_precision_score
from common import load, DATA, RES
GAD = ['MLP', 'RF', 'XGBoost', 'RFGraph', 'XGBGraph', 'GCN', 'GraphSAGE', 'GAT', 'GIN', 'BWGNN', 'GHRN', 'PCGNN']
SETS = ['reddit', 'weibo', 'amazon', 'yelp', 'tfinance', 'elliptic', 'tolokers', 'questions', 'tsocial']

if __name__ == '__main__':
    pub = json.load(open(os.path.join(RES, 'gadbench_table12.json'))); out = {}; data = {}
    for ds in SETS:
        if not os.path.exists(os.path.join(DATA, 'npz', ds + '.npz')): continue
        d = None
        for m in GAD:
            fs = [os.path.join(DATA, 'scores', 'gad', ds, '%s_t%d.npy' % (m, t)) for t in range(10)]
            have = [t for t, f in enumerate(fs) if os.path.exists(f)]
            fail = os.path.join(DATA, 'scores', 'gad', ds, m + '.FAILED')
            rec = dict(n_trials=len(have), failed=open(fail).read()[:80] if os.path.exists(fail) else None)
            if have:
                if d is None: d = load(ds)
                au = []; ap = []
                for t in have:
                    te = d['test'][:, t]; s = np.load(fs[t]); au.append(roc_auc_score(d['y'][te], s)); ap.append(average_precision_score(d['y'][te], s))
                pa, pp = pub['AUROC'][m][ds][0] / 100, pub['AUPRC'][m][ds][0] / 100
                rec.update(auroc=float(np.mean(au)), auroc_sd=float(np.std(au)), auprc=float(np.mean(ap)), auprc_sd=float(np.std(ap)),
                           pub_auroc=pa, pub_auroc_sd=pub['AUROC'][m][ds][1] / 100, pub_auprc=pp, diff_auroc=float(np.mean(au) - pa),
                           diff_auprc=float(np.mean(ap) - pp), within=bool(abs(np.mean(au) - pa) <= 0.02 + 5e-4))
            out.setdefault(m, {})[ds] = rec
    summ = {}
    for m in GAD:
        small = [out[m][ds] for ds in SETS[:8] if ds in out[m] and out[m][ds]['n_trials'] == 10]
        k = sum(r['within'] for r in small); summ[m] = dict(n_sets_done=len(small), n_within=k, passed=bool(k >= 3))
        print('%-10s dat %d/%d  %s' % (m, k, len(small), 'QUA' if k >= 3 else 'CHUA'), ' '.join(
            '%s %+.3f' % (ds[:4], out[m][ds]['diff_auroc']) for ds in SETS if ds in out[m] and 'diff_auroc' in out[m][ds]))
    json.dump(dict(per_model=out, summary=summ), open(os.path.join(RES, 'framecheck.json'), 'w'), indent=1)
