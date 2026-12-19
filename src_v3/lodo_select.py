"""Apply the pre-specified selection rule to subsets63_val.json (all-8 and leave-one-dataset-out)."""
import os, json, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
R = os.path.join(HERE, '..', 'results_v3')
D = json.load(open(os.path.join(R, 'subsets63_val.json')))
RT = json.load(open(os.path.join(R, 'runtime_primitives.json')))
DS = list(D.keys())
FULL = 'P1_deg+P2_nbdeg+P3_pagerank+P4_kcore+P5_clustering+P6_hop2'
SUBS = [k for k in D[DS[0]] if k != 'pi_val']


def loss(ds, sub, key):
    full = D[ds][FULL][key]; pi = D[ds]['pi_val']
    return (full - D[ds][sub][key]) / (full - pi)


def cost(sub, dss):
    return sum(RT[ds]['sec_' + p] for ds in dss for p in sub.split('+'))


def choose(dss, eps_a, eps_f=None):
    ok = []
    for s in SUBS:
        la = max(np.mean([loss(d, s, 'val_X') for d in dss]), np.mean([loss(d, s, 'val_XN') for d in dss]))
        lf = np.mean([loss(d, s, 'val_floor') for d in dss])
        if la <= eps_a and (eps_f is None or lf <= eps_f):
            ok.append((len(s.split('+')), cost(s, dss), s))
    return min(ok)[2] if ok else None


out = {'table': {s: {k: float(np.mean([D[d][s][k] for d in DS])) for k in ('val_X', 'val_XN', 'val_floor')} |
                 {'loss_' + k: float(np.mean([loss(d, s, k) for d in DS])) for k in ('val_X', 'val_XN', 'val_floor')} |
                 {'cost_dev8': cost(s, DS)} for s in SUBS}}
for name, ea, ef in [('attr_0.5', .005, None), ('attr_0.25', .0025, None), ('attr_1', .01, None),
                     ('dual_0.5_5', .005, .05), ('dual_0.5_2.5', .005, .025), ('dual_0.5_10', .005, .10)]:
    allc = choose(DS, ea, ef)
    folds = {}
    for h in DS:
        c = choose([d for d in DS if d != h], ea, ef)
        folds[h] = dict(chosen=c, heldout_loss={k: (loss(h, c, k) if c else None) for k in ('val_X', 'val_XN', 'val_floor')})
    out[name] = dict(all8=allc, folds=folds, n_same=sum(v['chosen'] == allc for v in folds.values()))
    print(name, 'all8:', allc, '| same in', out[name]['n_same'], '/8')
    for h, v in folds.items():
        print('   ', h, v['chosen'], {k: round(x, 4) for k, x in v['heldout_loss'].items() if x is not None})
json.dump(out, open(os.path.join(R, 'lodo_val.json'), 'w'), indent=1)
for s in ['P1_deg+P2_nbdeg', 'P1_deg+P2_nbdeg+P3_pagerank', 'P1_deg', FULL]:
    print(s, {k: round(v, 4) for k, v in out['table'][s].items()})
