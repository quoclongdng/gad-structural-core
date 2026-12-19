"""Shared functions: load npz, fixed-configuration GBDT, AUPRC/AUROC scoring."""
import os, json, numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
DATA = os.environ.get('GAD_DATA', os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data'))
NPZ = os.path.join(DATA, 'npz')
RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'results')
SEED = 20261125
SETS = ['reddit', 'weibo', 'amazon', 'yelp', 'tfinance', 'elliptic', 'tolokers', 'questions']
# Published reference values (arXiv 2306.12251): pi from Table 3, best AUPRC/AUROC
PUB = {'reddit': (0.033, 0.0970, 0.722), 'weibo': (0.103, 0.975, 0.995), 'amazon': (0.095, 0.9333, 0.9874),
       'yelp': (0.145, 0.9111, 0.9737), 'tfinance': (0.046, 0.9012, 0.9728), 'elliptic': (0.098, 0.7886, 0.934),
       'tolokers': (0.218, 0.5392, 0.8285), 'questions': (0.030, 0.1857, 0.7304)}
COUNTED = ['reddit', 'yelp', 'tfinance', 'elliptic', 'tolokers', 'questions']
LOW_CEILING = ['reddit', 'questions']

def load(name):
    return dict(np.load(os.path.join(NPZ, name + '.npz')))

def model():
    return HistGradientBoostingClassifier(learning_rate=0.05, max_iter=500, max_leaf_nodes=31, min_samples_leaf=20,
        l2_regularization=1.0, early_stopping=True, n_iter_no_change=50, scoring='loss', random_state=SEED)

def fit_eval(X, d):
    """Run 10 splits; a split identical to an earlier one reuses its result (the model is deterministic)."""
    y = d['y']; out = []; cache = {}
    X = X[:, ~np.isnan(X).all(0)]  # drop columns that are empty over the whole dataset (feature undefined), because sklearn 1.9.1 fails in binning on all-NaN columns
    for t in range(10):
        tr, va, te = d['train'][:, t], d['val'][:, t], d['test'][:, t]
        key = (tr.tobytes(), va.tobytes(), te.tobytes())
        if key not in cache:
            m = model().fit(X[tr], y[tr], X_val=X[va], y_val=y[va])
            p = m.predict_proba(X[te])[:, 1]
            cache[key] = dict(auprc=float(average_precision_score(y[te], p)), auroc=float(roc_auc_score(y[te], p)),
                              pi_test=float(y[te].mean()), n_iter=int(m.n_iter_), n_test=int(te.sum()))
        out.append(cache[key])
    return out

def summ(runs):
    a = np.array([r['auprc'] for r in runs]); b = np.array([r['auroc'] for r in runs]); pi = np.array([r['pi_test'] for r in runs])
    return dict(auprc_mean=float(a.mean()), auprc_std=float(a.std()), auroc_mean=float(b.mean()), auroc_std=float(b.std()),
                pi_test=float(pi.mean()), n_distinct_splits=len({(r['auprc'], r['n_test']) for r in runs}), runs=runs)

def r_ratio(auprc, pi, best):
    return (auprc - pi) / (best - pi)
