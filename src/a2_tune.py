"""Step 2a-2 of direction A: random search with the same learner, search space and budget for three inputs.
Learner = the XGBClassifier of GADBench's XGB-Graph detector (hist, class weight #neg/#pos). Inputs: AN (= XGB-Graph: x + neighbour
aggregation), U (S + C + x), UN (S + C + x + neighbour aggregation). Search space = GADBench param_space['XGBGraph']; trial 0 = default.
The same configuration sequence is used for all inputs; selection by validation AUPRC of the same split; test scored for the selected one.
GADBench passes eval_set/eval_metric to fit() without early stopping; that only logs and does not change the model, so it is omitted here.
Run in the GADBench environment (xgboost 3.2.0).
  python a2_tune.py <dataset> [--threads 1] [--splits 0,1]  -> <GAD_DATA>/scores/a2/<dataset>/xgb_<input>_t<t>.npy, results/a2_tune/<dataset>_t<t>.json"""
import os, sys, json, time, numpy as np, xgboost as xgb
from sklearn.metrics import average_precision_score, roc_auc_score
D = os.environ.get('GAD_DATA', 'data'); RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results'); SEED = 20261125
SC = os.path.join(D, 'scores', 'a2'); CAP = float('inf')   # no time cap: every (input, split) runs all K trials
INPUTS = ['AN', 'U', 'UN']


def configs(t, K):
    rng = np.random.default_rng(SEED + 2000 + t); eta = 0.5 * 10 ** np.linspace(-1, 0, 1000); out = [dict(num_layers=2, agg='mean')]
    for _ in range(K - 1):
        out.append(dict(n_estimators=int(rng.integers(10, 201)), eta=float(rng.choice(eta)), reg_lambda=float(rng.choice([0, 1, 10])), subsample=float(rng.choice([0.5, 0.75, 1])),
                        num_layers=int(rng.choice([1, 2, 3, 4])), agg=str(rng.choice(['sum', 'max', 'mean'])), booster=str(rng.choice(['gbtree', 'dart']))))
    return out


def run(name, threads, only=None):
    z = np.load(os.path.join(D, 'npz', name + '.npz')); f = np.load(os.path.join(D, 'feat2', name + '.npz')); y = z['y'].astype(int); X = z['x'].astype(np.float32); d = X.shape[1]
    SCm = np.hstack([f['S'], f['C']]).astype(np.float32); SCm = SCm[:, ~np.isnan(SCm).all(0)]
    N = {a: np.load(os.path.join(D, 'feat3', '%s_%s.npy' % (name, a)), mmap_mode='r') for a in ('mean', 'sum', 'max')}
    big = name == 'tsocial'; T = 1 if big else 10; K = 30 if name in ('tsocial', 'weibo', 'questions') else 100; os.makedirs(os.path.join(SC, name), exist_ok=True)
    key = lambda t: (z['train'][:, t].tobytes(), z['val'][:, t].tobytes(), z['test'][:, t].tobytes())
    first = {}; [first.setdefault(key(t), t) for t in range(T)]; cap = CAP / len(first)       # the 6 h cap per (input, dataset) is shared equally by the distinct splits
    for t in range(T):
        if only is not None and t not in only: continue
        path = os.path.join(RES, 'a2_tune', '%s_t%d.json' % (name, t)); os.makedirs(os.path.dirname(path), exist_ok=True)
        if os.path.exists(path): continue
        if first[key(t)] != t:
            src = first[key(t)]
            if not os.path.exists(os.path.join(RES, 'a2_tune', '%s_t%d.json' % (name, src))): continue
            for k in INPUTS: np.save(os.path.join(SC, name, 'xgb_%s_t%d.npy' % (k, t)), np.load(os.path.join(SC, name, 'xgb_%s_t%d.npy' % (k, src))))
            json.dump(dict(dataset=name, split=t, same_as=src), open(path, 'w'), indent=1); continue
        tr, va, te = z['train'][:, t].astype(bool), z['val'][:, t].astype(bool), z['test'][:, t].astype(bool)
        idx = np.flatnonzero(tr | va | te); ytr = y[tr]; w = np.where(ytr == 0, 1.0, (1 - ytr).sum() / max(ytr.sum(), 1)); cf = configs(t, K); rec = dict(dataset=name, split=t, K=K, cap_seconds=cap, threads=threads)
        base = {'U': np.hstack([SCm[idx], X[idx]]), 'A': X[idx]}; loc = {m: mk[idx] for m, mk in (('tr', tr), ('va', va), ('te', te))}; ncache = {}
        for k in INPUTS:
            best = -1.0; bi = None; ptest = None; done = 0; vals = []; sec = 0.0
            for i, c in enumerate(cf):
                if sec > cap: break
                st = time.time(); c = dict(c); L = c.pop('num_layers'); agg = c.pop('agg')
                if k == 'U': M = base['U']
                else:
                    if (agg, L) not in ncache: ncache.clear(); ncache[(agg, L)] = np.asarray(N[agg][:, :L * d])[idx]
                    M = np.hstack([base['U' if k == 'UN' else 'A'], ncache[(agg, L)]])
                m = xgb.XGBClassifier(tree_method='hist', n_jobs=threads, **c).fit(M[loc['tr']], ytr, sample_weight=w)
                v = float(average_precision_score(y[va], m.predict_proba(M[loc['va']])[:, 1])); vals.append(v); done += 1
                if v > best: best = v; bi = i; ptest = m.predict_proba(M[loc['te']])[:, 1].astype(np.float32)
                if i == 0: p0 = ptest.copy()
                sec += time.time() - st
            np.save(os.path.join(SC, name, 'xgb_%s_t%d.npy' % (k, t)), ptest)
            rec[k] = dict(trials_done=done, seconds=sec, best_trial=bi, best_config=cf[bi], val_auprc=best, val_auprc_default=vals[0], test_auprc=float(average_precision_score(y[te], ptest)), test_auroc=float(roc_auc_score(y[te], ptest)))
            if k == 'AN': rec[k]['test_auprc_default'] = float(average_precision_score(y[te], p0))   # check k1 only
            print(name, t, k, 'done %d best#%d val %.4f test %.4f %.0fs' % (done, bi, best, rec[k]['test_auprc'], sec), flush=True)
        json.dump(rec, open(path, 'w'), indent=1)


if __name__ == '__main__':
    th = int(sys.argv[sys.argv.index('--threads') + 1]) if '--threads' in sys.argv else 1
    only = [int(v) for v in sys.argv[sys.argv.index('--splits') + 1].split(',')] if '--splits' in sys.argv else None
    skip = {sys.argv[i + 1] for i, a in enumerate(sys.argv) if a in ('--threads', '--splits')}
    for name in [a for a in sys.argv[1:] if not a.startswith('--') and a not in skip]: run(name, th, only)
