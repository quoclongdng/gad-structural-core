"""RQ1-RQ2: AUROC/AUPRC table, r with three denominators + paired block-bootstrap confidence intervals,
differences U - A and U - F_SC, then Friedman / Wilcoxon-Holm / critical difference across datasets.
  python rq12.py <dataset> [...]      -> results/rq12_<dataset>.json
  python rq12.py --summary            -> results/rq12_summary.json (needs rq12_*.json and rq3_*.json)"""
import os, sys, json, itertools, numpy as np
from scipy.stats import friedmanchisquare, wilcoxon, rankdata, studentized_range
from common import load, DATA, RES, SEED, PUB
from features import simple_undirected
from cauc import Prepared, voronoi_blocks
GAD = ['MLP', 'RF', 'XGBoost', 'RFGraph', 'XGBGraph', 'GCN', 'GraphSAGE', 'GAT', 'GIN', 'BWGNN', 'GHRN', 'PCGNN']
GB = ['F_S', 'F_C', 'F_SC', 'F_R', 'A', 'U']
SETS = ['reddit', 'weibo', 'amazon', 'yelp', 'tfinance', 'elliptic', 'tolokers', 'questions', 'tsocial']


def sc(kind, ds, m, t):
    p = os.path.join(DATA, 'scores', kind, ds, '%s_t%d.npy' % (m, t))
    return np.load(p) if os.path.exists(p) else None


class AP:
    """Weighted AUPRC (sklearn's average-precision definition), computed fast for many weight sets."""
    def __init__(self, s, y):
        o = np.argsort(-s, kind='stable'); self.o = o; self.y = y[o].astype(np.float32)
        ss = s[o]; self.end = np.r_[np.flatnonzero(np.diff(ss) != 0), len(ss) - 1]

    def value(self, W=None):
        y = self.y
        if W is None: W = np.ones((1, len(y)), np.float32)
        w = W[:, self.o]; tp = np.cumsum(w * y, 1, dtype=np.float64)[:, self.end]; al = np.cumsum(w, 1, dtype=np.float64)[:, self.end]
        prec = np.divide(tp, al, out=np.zeros_like(tp), where=al > 0); rec = tp / np.maximum(tp[:, -1:], 1e-12)
        return (np.diff(np.c_[np.zeros(len(rec)), rec], axis=1) * prec).sum(1)


def ci(x):
    return [float(np.nanpercentile(x, 2.5)), float(np.nanpercentile(x, 97.5))]


def run(ds):
    big = ds == 'tsocial'; B = 200 if big else 1000; chunk = 4 if big else 100; T = 1 if big else 10
    d = load(ds); y = d['y']; n = len(y); rng = np.random.default_rng(SEED + 12)
    bpath = os.path.join(DATA, 'feat2', 'blocks_%s.npz' % ds)
    if not os.path.exists(bpath):
        A = simple_undirected(d['src'], d['dst'], n); np.savez(bpath, **{'G%d' % g: voronoi_blocks(A, g) for g in (50, 200, 500)}); del A
    blocks = np.load(bpath)['G200']; G = 200; draws = rng.multinomial(G, np.full(G, 1.0 / G), size=B)
    models = [('gad', m) for m in GAD if all(sc('gad', ds, m, t) is not None for t in range(10))] + [('gbdt', m) for m in GB]
    names = [m for _, m in models]; M = len(names)
    ap = np.full((M, T), np.nan); au = np.full((M, T), np.nan); bap = np.full((M, T, B), np.nan); bau = np.full((M, T, B), np.nan)
    pi = np.zeros(T); bpi = np.zeros((T, B)); cache = {}
    for t in range(T):
        te = d['test'][:, t]; yt = y[te].astype(int); bt = blocks[te]; one = np.zeros(len(yt), int); pi[t] = yt.mean()
        Ws = [draws[a:a + chunk][:, bt].astype(np.float32) for a in range(0, B, chunk)] if not big else None
        bpi[t] = np.concatenate([(W * yt).sum(1) / W.sum(1) for W in (Ws if Ws else (draws[a:a + chunk][:, bt].astype(np.float32) for a in range(0, B, chunk)))])
        for i, (kind, m) in enumerate(models):
            s = sc(kind, ds, m, t).astype(np.float64); ck = (te.tobytes(), s.tobytes()) if not big else None
            if ck in cache: ap[i, t], au[i, t], bap[i, t], bau[i, t] = cache[ck]; continue
            Pa = AP(s, yt); Pr = Prepared(s, yt, one); ap[i, t] = Pa.value()[0]; au[i, t] = Pr.value()[0]
            it = Ws if Ws else (draws[a:a + chunk][:, bt].astype(np.float32) for a in range(0, B, chunk))
            r1 = []; r2 = []
            for W in it: r1.append(Pa.value(W)); r2.append(Pr.value(W))
            bap[i, t] = np.concatenate(r1); bau[i, t] = np.concatenate(r2)
            if ck is not None: cache[ck] = (ap[i, t], au[i, t], bap[i, t].copy(), bau[i, t].copy())
        print(ds, 'trial', t, flush=True)
    mp, mu = ap.mean(1), au.mean(1); bp, bu = bap.mean(1), bau.mean(1); p0 = float(pi.mean()); bp0 = bpi.mean(0)
    out = dict(dataset=ds, B=B, trials=T, prevalence=p0, models=names, missing_models=[m for m in GAD if m not in names], table={})
    for i, m in enumerate(names):
        out['table'][m] = dict(auprc=float(mp[i]), auprc_sd=float(ap[i].std()), auprc_ci=ci(bp[i]), auroc=float(mu[i]), auroc_sd=float(au[i].std()), auroc_ci=ci(bu[i]))
    gi = [i for i, m in enumerate(names) if m in GAD]; ix = {m: i for i, m in enumerate(names)}
    if gi:
        order = sorted(gi, key=lambda i: -mp[i]); best = order[0]; top3 = order[:3]
        refs = dict(best_rerun=(mp[best], bp[best], names[best]), median_top3_rerun=(float(np.median(mp[top3])), np.median(bp[top3], 0), [names[i] for i in top3]))
        if ds in PUB: refs['best_published_gadbench'] = (PUB[ds][1], np.full(B, PUB[ds][1]), 'hang so')
        out['r'] = {}
        for f in ('F_S', 'F_C', 'F_SC', 'F_R'):
            out['r'][f] = {}
            for k, (v, bv, who) in refs.items():
                rb = (bp[ix[f]] - bp0) / (bv - bp0)
                out['r'][f][k] = dict(r=float((mp[ix[f]] - p0) / (v - p0)), ci=ci(rb), ref=who, ref_auprc=float(v), low_ceiling=bool(v - p0 < 0.20))
    out['paired'] = {}
    for a, b in (('U', 'A'), ('U', 'F_SC'), ('A', 'F_SC')):
        da = bp[ix[a]] - bp[ix[b]]; du = bu[ix[a]] - bu[ix[b]]; dv = float(mp[ix[a]] - mp[ix[b]])
        out['paired']['%s-%s' % (a, b)] = dict(d_auprc=dv, d_auprc_ci=ci(da), d_auroc=float(mu[ix[a]] - mu[ix[b]]), d_auroc_ci=ci(du),
                                              label='trung thong tin' if abs(dv) <= 0.01 else ('them thong tin' if abs(dv) >= 0.03 else 'o giua'))
    json.dump(out, open(os.path.join(RES, 'rq12_%s.json' % ds), 'w'), indent=1); return out


def multi(table, models, sets):
    """table[ds][model] -> Friedman, average ranks, Nemenyi CD, pairwise Wilcoxon-Holm."""
    X = np.array([[table[ds][m] for m in models] for ds in sets]); N, k = X.shape
    ranks = np.array([rankdata(-row) for row in X]); avg = ranks.mean(0); fr = friedmanchisquare(*X.T)
    cd = float(studentized_range.ppf(0.95, k, np.inf) / np.sqrt(2) * np.sqrt(k * (k + 1) / (6.0 * N)))
    pairs = list(itertools.combinations(range(k), 2)); ps = []
    for i, j in pairs:
        dd = X[:, i] - X[:, j]; ps.append(1.0 if np.allclose(dd, 0) else float(wilcoxon(dd).pvalue))
    o = np.argsort(ps); holm = np.empty(len(ps)); mx = 0.0
    for r, q in enumerate(o): mx = max(mx, min(1.0, (len(ps) - r) * ps[q])); holm[q] = mx
    sig = [dict(a=models[pairs[q][0]], b=models[pairs[q][1]], p=ps[q], p_holm=float(holm[q])) for q in o[:10]]
    return dict(n_sets=N, sets=sets, k=k, friedman_chi2=float(fr.statistic), friedman_p=float(fr.pvalue), avg_rank=dict(zip(models, map(float, avg))),
                cd_nemenyi_05=cd, n_pairs=len(pairs), n_pairs_holm_lt_05=int((holm < 0.05).sum()), smallest_pairs=sig)


def summary():
    R = {ds: json.load(open(os.path.join(RES, 'rq12_%s.json' % ds))) for ds in SETS if os.path.exists(os.path.join(RES, 'rq12_%s.json' % ds))}
    C = {ds: json.load(open(os.path.join(RES, 'rq3_%s.json' % ds))) for ds in SETS if os.path.exists(os.path.join(RES, 'rq3_%s.json' % ds))}
    out = {}
    for label, sets_all in (('9_bo', list(R)), ('8_bo_nho', [s for s in R if s != 'tsocial'])):
        common_gad = [m for m in GAD if all(m in R[s]['table'] for s in sets_all)]
        for met in ('auroc', 'auprc'):
            models = common_gad + ['F_SC', 'A', 'U']
            out['%s|%s' % (met, label)] = multi({s: {m: R[s]['table'][m][met] for m in models} for s in sets_all}, models, sets_all)
        cs = [s for s in sets_all if s in C]; models = [m for m in common_gad if all(m in C[s]['per_model'] for s in cs)] + ['A', 'U']
        if len(cs) >= 3: out['cauc|%s' % label] = multi({s: {m: C[s]['per_model'][m]['cauc'] for m in models} for s in cs}, models, cs)
        K = {s: json.load(open(os.path.join(RES, 'rq3cal_%s.json' % s))) for s in sets_all if os.path.exists(os.path.join(RES, 'rq3cal_%s.json' % s))}   # calibrated cAUC results
        ks = list(K); models = [m for m in common_gad if all(m in K[s]['per_model'] for s in ks)] + ['A', 'U']
        if len(ks) >= 3: out['cauc_adj|%s' % label] = multi({s: {m: K[s]['per_model'][m]['cauc_adj'] for m in models} for s in ks}, models, ks)
    json.dump(out, open(os.path.join(RES, 'rq12_summary.json'), 'w'), indent=1)
    for k, v in out.items(): print(k, 'N=%d k=%d Friedman p=%.4g CD=%.2f cap Holm<0.05: %d/%d' % (v['n_sets'], v['k'], v['friedman_p'], v['cd_nemenyi_05'], v['n_pairs_holm_lt_05'], v['n_pairs']))


if __name__ == '__main__':
    if sys.argv[1] == '--summary': summary()
    else:
        for ds in sys.argv[1:]:
            o = run(ds); print(ds, 'pi %.3f' % o['prevalence'], {f: {k: round(v['r'], 3) for k, v in o['r'][f].items()} for f in o.get('r', {})}, o['paired'], flush=True)
