"""Step 2b (Q4): models published after 2023 in the fully supervised protocol against the baseline, paired block bootstrap on the same
test nodes. A model enters a dataset only if all its splits exist
(10; T-Social 1); otherwise its status (OOT / missing) is recorded from scores/b2_night.jsonl and no number is reported.
Q4 for a model holds if (model - tuned U) is higher with d > 0.01 on at most two of the datasets it runs on.
  python b2_summary.py   -> results/b2_summary.json"""
import os, json, subprocess, numpy as np
from common import load, DATA, RES
from a2_summary import boot
SETS = ['reddit', 'weibo', 'amazon', 'yelp', 'tfinance', 'elliptic', 'tolokers', 'questions', 'tsocial']
NEW = {'ConsisGAD': ('consisgad_fully', 'ConsisGAD', {}), 'DGA-GNN': ('dga_fully', 'DGAGNN', {'yelp': 'yelpchi', 'elliptic': 'elliptic_of_amnet'}),
       'TFM4GAD-v2.5': ('tfm_full_v2.5', 'TFM4GAD', {})}
# runs queued but not finished when the summary is made (updated by hand): reported as 'running', no number
PENDING = {('TFM4GAD-v2.5', 'elliptic'), ('TFM4GAD-v2.5', 'tolokers'), ('TFM4GAD-v2.5', 'questions'), ('TFM4GAD-v2.5', 'yelp'),
           ('ConsisGAD', 'tsocial'), ('DGA-GNN', 'tsocial')}
# reported but not counted for Q4 : the model's own rule (lowest validation loss) kept the epoch-0 checkpoint
EXCLUDE = {('DGA-GNN', 'elliptic'): 'epoch-0 checkpoint selected on 10/10 splits'}
BASE = {'U': ('gbdt', 'U'), 'U tuned': ('a2', 'xgb_U'), 'U+N tuned': ('a2', 'xgb_UN')}


def status(model, ds):
    p = os.path.join(DATA, 'scores', 'b2_night.jsonl'); st = None; key = {'ConsisGAD': 'ConsisGAD', 'DGA-GNN': 'DGAGNN', 'TFM4GAD-v2.5': 'TFM4GAD-v2.5'}[model]
    if os.path.exists(p):
        for line in open(p):
            r = json.loads(line)
            if r.get('model') == key and r.get('set') in (ds, NEW[model][2].get(ds, ds)) and r.get('mode', 'fully') == 'fully' and r.get('status') == 'OOT': st = 'OOT'
    return st


def link(kind, ds, src):
    """the bootstrap reads scores/<kind>/<ds>; DGA-GNN stores some datasets under its own names, so add a directory junction"""
    a = os.path.join(DATA, 'scores', kind, ds); b = os.path.join(DATA, 'scores', kind, src)
    if src != ds and os.path.isdir(b) and not os.path.exists(a): subprocess.run(['cmd', '/c', 'mklink', '/J', a, b], capture_output=True)


def main():
    out = dict(per_set={}); q4 = {m: dict(n_sets=0, higher_gt001=0) for m in NEW}
    for ds in SETS:
        T = 1 if ds == 'tsocial' else 10; d = load(ds); blocks = np.load(os.path.join(DATA, 'feat2', 'blocks_%s.npz' % ds))['G200']
        models = dict(BASE); info = {}
        for m, (kind, stem, ren) in NEW.items():
            link(kind, ds, ren.get(ds, ds)); f = [os.path.join(DATA, 'scores', kind, ds, '%s_t%d.npy' % (stem, t)) for t in range(T)]; n = sum(os.path.exists(x) for x in f)
            if n == T:
                for t in range(T): assert np.load(f[t], mmap_mode='r').shape[0] == int(d['test'][:, t].sum()), (ds, m, t)
                models[m] = (kind, stem); info[m] = dict(status='%d/%d' % (n, T))
            elif (m, ds) in PENDING: info[m] = dict(status='running (%d/%d)' % (n, T))
            elif n or status(m, ds): info[m] = dict(status=(status(m, ds) or 'incomplete') + ' (%d/%d)' % (n, T))
        new = [m for m in NEW if m in models]
        if not info: continue
        pairs = [(m, 'U tuned') for m in new] + [('U', m) for m in new] + [('U+N tuned', m) for m in new]
        r = boot(ds, d, blocks, models, pairs, T) if new else dict(table={}, diff={})
        for m in new:
            info[m].update(auprc=r['table'][m]['auprc'], auroc=r['table'][m]['auroc'], **{'model - U tuned': r['diff']['%s - U tuned' % m], 'U - model': r['diff']['U - %s' % m],
                                                                                        'U+N tuned - model': r['diff']['U+N tuned - %s' % m]})
            if (m, ds) in EXCLUDE: info[m]['excluded'] = EXCLUDE[(m, ds)]; continue
            q = r['diff']['%s - U tuned' % m]; q4[m]['n_sets'] += 1; q4[m]['higher_gt001'] += int(q['label'] == 'cao hon' and q['d_auprc'] > 0.01)
        out['per_set'][ds] = dict(models=info, base={k: r['table'][k]['auprc'] for k in BASE} if new else {})
        json.dump(out, open(os.path.join(RES, 'b2_summary.json'), 'w'), indent=1); print(ds, {m: (v['status'], round(v.get('auprc', -1), 4)) for m, v in info.items()}, flush=True)
    for m in q4: q4[m]['Q4_holds'] = bool(q4[m]['higher_gt001'] <= 2)
    out['counts'] = q4; json.dump(out, open(os.path.join(RES, 'b2_summary.json'), 'w'), indent=1); print(json.dumps(q4, indent=1))


if __name__ == '__main__':
    main()
