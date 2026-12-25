"""Table of per-model test AUPRC grouped by detector family, from stored results only.
Usage: python make_survey_table.py <output tables dir>"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
P = json.load(open(os.path.join(HERE, '..', 'results_v3', 'v3_master_summary.json'), encoding='utf-8'))['per_set']
FIRST = json.load(open(os.path.join(HERE, '..', 'results_v3', 'tsocial_first_split.json'), encoding='utf-8'))['auprc']
SETS = ['reddit', 'weibo', 'amazon', 'yelp', 'tfinance', 'elliptic', 'tolokers', 'questions', 'tsocial']
FAM = [
    ('Attribute-only learners', [('MLP', 'MLP'), ('RF', 'Random forest'), ('XGBoost', 'XGBoost')]),
    ('Trees with neighbour aggregation', [('RFGraph', 'RF-Graph'), ('XGBGraph', 'XGB-Graph')]),
    ('General graph neural networks', [('GCN', 'GCN'), ('GraphSAGE', 'GraphSAGE'), ('GAT', 'GAT'), ('GIN', 'GIN')]),
    ('Anomaly-specific graph neural networks', [('BWGNN', 'BWGNN'), ('GHRN', 'GHRN'), ('PCGNN', 'PC-GNN'),
                                                ('ConsisGAD', 'ConsisGAD$^{\\dagger}$'), ('DGA-GNN', 'DGA-GNN$^{\\dagger}$')]),
    ('Pretrained tabular model on graph features', [('TFM4GAD', 'TFM4GAD$^{\\dagger}$')]),
]
PARTIAL = {('tsocial', m) for m in ('BWGNN', 'GHRN', 'GAT')}  # first split finished, not all ten within the limit
OOT = {(s, 'TFM4GAD') for s in ('yelp', 'elliptic', 'questions')}


def val(s, m):
    if (s, m) in OOT:
        return None
    if (s, m) in PARTIAL:
        return FIRST[m]
    t = P[s]['rcm']['table']
    return t[m]['auprc'] if m in t else None


def cell(s, m, top):
    if (s, m) in OOT:
        return 'OOT'
    v = val(s, m)
    if v is None:
        return '--'
    return ('\\textbf{%.3f}' if v == top[s] else '%.3f') % v + ('$^{\\ddagger}$' if (s, m) in PARTIAL else '')


def main(out):
    top = {s: max(v for _, ms in FAM for m, _ in ms if (v := val(s, m)) is not None) for s in SETS}
    L = ['\\begin{tabular}{@{}lrrrrrrrrr@{}}', '\\toprule',
         'Model & Reddit & Weibo & Amazon & YelpChi & T-Fin. & Elliptic & Tolokers & Quest. & T-Social \\\\']
    for f, ms in FAM:
        L += ['\\midrule', '\\multicolumn{10}{@{}l}{\\emph{%s}} \\\\' % f]
        L += [' & '.join([n] + [cell(s, m, top) for s in SETS]) + ' \\\\' for m, n in ms]
    L += ['\\midrule', '\\multicolumn{10}{@{}l}{\\emph{Compact structural feature set of this survey (fixed learner, untuned)}} \\\\']
    for m, n in [('F_Score', '\\FScore{} (structure only)'), ('U_core', '\\Ucore'), ('U_core+N_hgb', '\\Ucore+N')]:
        L.append(' & '.join([n] + ['%.3f' % val(s, m) for s in SETS]) + ' \\\\')
    L += ['\\midrule', ' & '.join(['Positive share (test)'] + ['%.3f' % P[s]['prevalence'] for s in SETS]) + ' \\\\', '\\botrule', '\\end{tabular}',
          '\\footnotetext{Mean over the stored splits (T-Social: first split). Bold: highest of the fifteen surveyed models, decided before rounding. '
          '$^{\\dagger}$ Published after the benchmark, run at the released configuration; the other twelve use the benchmark defaults. '
          '$^{\\ddagger}$ Finishes this split but not all ten T-Social splits within 6 hours. '
          'OOT: not completed within 6 hours on one 8\\,GB GPU. --: not run (Section~\\ref{sec:models}).}']
    open(os.path.join(out, 'survey.tex'), 'w', encoding='utf-8', newline='\n').write('\n'.join(L) + '\n')
    best = {f: {s: max(((val(s, m), m) for m, _ in ms if val(s, m) is not None), default=None) for s in SETS} for f, ms in FAM}
    base = {f: {s: max((val(s, m), m) for m, _ in ms if val(s, m) is not None and m not in ('ConsisGAD', 'DGA-GNN')) for s in SETS}
            for f, ms in FAM[:4]}
    for f in base:
        print(f[:30].ljust(31), ' '.join('%s %.4f/%s' % (s[:4], *base[f][s]) for s in SETS))
    F = list(base)
    for a in range(4):
        for b in range(a + 1, 4):
            print(F[a][:18], '>', F[b][:18], [s for s in SETS if base[F[a]][s][0] > base[F[b]][s][0]])
    print('top15', {s: [m for _, ms in FAM for m, _ in ms if val(s, m) == top[s]][0] for s in SETS})
    print('XGB->XGB-Graph', {s: round(val(s, 'XGBGraph') - val(s, 'XGBoost'), 3) for s in SETS})
    print('RF->RF-Graph', {s: round(val(s, 'RFGraph') - val(s, 'RF'), 3) for s in SETS})


if __name__ == '__main__':
    main(sys.argv[1])
