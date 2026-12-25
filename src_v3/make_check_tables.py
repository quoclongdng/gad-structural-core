"""Tables of the relation checks, the review-budget metrics and the running times, from stored results only.
Usage: python make_check_tables.py <output tables dir>"""
import json, os, sys
import make_tables_v3 as T
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results_v3')
SETS = [('reddit', 'Reddit'), ('weibo', 'Weibo'), ('amazon', 'Amazon'), ('yelp', 'YelpChi'), ('tfinance', 'T-Finance'),
        ('elliptic', 'Elliptic'), ('tolokers', 'Tolokers'), ('questions', 'Questions'), ('tsocial', 'T-Social')]


def num(v):
    return ('%+.3f' % v).replace('-', '$-$')


def diff(d, ci):
    s = '%s [%s, %s]' % (num(d), num(ci[0]), num(ci[1]))
    return '\\textbf{%s}' % s if ci[0] > 0 or ci[1] < 0 else s


def write(out, name, L):
    open(os.path.join(out, name), 'w', encoding='utf-8', newline='\n').write('\n'.join(L) + '\n')


def relation(out):
    M = json.load(open(os.path.join(R, 'merged_degree_check.json')))
    L = ['\\begin{tabular}{@{}llrll@{}}', '\\toprule',
         'Dataset & Learner & A+N & Degrees by relation ($\\Score$) & Merged degrees only \\\\', '\\midrule']
    for ds, n in (('yelp', 'YelpChi'), ('amazon', 'Amazon')):
        r = M[ds]['rcm200']
        for lab, a, f, m in (('Tuned, weighted', 'AN', 'full', 'merged'), ('Tuned, $w_+ = 1$', 'AN_nw', 'full_nw', 'merged_nw'),
                             ('Fixed learner', 'A_hgb+N', 'full_hgb+N', 'merged_hgb+N')):
            x, y = r['diff'][f'{f} - {a}'], r['diff'][f'{m} - {a}']
            L.append(' & '.join([n, lab, '%.3f' % r['table'][a][0], diff(x['d_auprc'], x['d_auprc_ci']), diff(y['d_auprc'], y['d_auprc_ci'])]) + ' \\\\')
    L += ['\\midrule', 'Dataset & Learner & A+N$_{\\text{rel}}$ & (A+N$_{\\text{rel}}$) $-$ (A+N) & ($\\Ucore$+N$_{\\text{rel}}$) $-$ (A+N$_{\\text{rel}}$) \\\\', '\\midrule']
    for ds, n in (('yelp', 'YelpChi'), ('amazon', 'Amazon')):
        r = json.load(open(os.path.join(R, f'relation_agg_check_{ds}.json')))['rcm200']
        for lab, s in (('Tuned, weighted', ''), ('Tuned, $w_+ = 1$', '_nw')):
            x, y = r['diff'][f'ANrel{s} - AN{s}'], r['diff'][f'Urel{s} - ANrel{s}']
            L.append(' & '.join([n, lab, '%.3f' % r['table']['ANrel' + s][0], diff(x['d_auprc'], x['d_auprc_ci']), diff(y['d_auprc'], y['d_auprc_ci'])]) + ' \\\\')
    L += ['\\bottomrule', '\\end{tabular}',
          '\\footnotetext{Upper part: test AUPRC of A+N and paired differences of $\\Ucore$+N from it, with 95\\% RCM block-bootstrap intervals ($G=200$). '
          'The last column drops the six per-relation degree columns, so that the structural columns and the aggregation N read the same merged edges; '
          'the search configurations are identical. Lower part: N$_{\\text{rel}}$ is the same aggregation computed on each relation separately. Bold: interval excludes zero.}']
    write(out, 'relation.tex', L)


def tuned(out):
    """Table of make_tables_v3 with one extra row per multi-relation graph (per-relation degrees dropped)."""
    M, C = T.J3('v3_master_summary.json'), T.J3('merged_degree_check.json')
    T.OUT = out
    T.t_tuned(M)
    H = {}
    for tag, s in (('weighted_xgb_rcm200', ''), ('unweighted_xgb_rcm200', '_nw')):
        p = dict(M['holm_tests'][tag]['raw'])
        for ds in ('yelp', 'amazon'):
            p[ds] = C[ds]['rcm200']['diff'][f'merged{s} - AN{s}']['p_boot']
        m, H[s] = 0.0, {}
        for i, k in enumerate(sorted(p, key=p.get)):
            m = max(m, min(1.0, (len(p) - i) * p[k])); H[s][k] = m
    print('Holm, merged degrees:', {s: [k for k in H[s] if H[s][k] < 0.05] for s in H})
    p = os.path.join(out, 'tuned.tex')
    L = open(p, encoding='utf-8').read().split('\n')
    for ds, n in (('yelp', 'YelpChi'), ('amazon', 'Amazon')):
        r = C[ds]['rcm200']
        cell = lambda s: T.mark(r['diff'][f'merged{s} - AN{s}'], stack=True, star=H[s][ds] < 0.05)
        i = [j for j, x in enumerate(L) if x.startswith(n + ' & ')][0]
        L.insert(i + 1, ' & '.join(['\\quad merged degrees', '', '%.3f' % r['table']['merged'][0], cell(''), '',
                                    '%.3f' % r['table']['merged_nw'][0], cell('_nw'), '']) + ' \\\\')
    s = '\n'.join(L)
    a = 'across the 9 datasets.'
    assert s.count(a) == 1
    s = s.replace(a, a + ' ``Merged degrees\'\': $\\Ucore$+N without the per-relation degree columns, against the same XGB-Graph; '
                  'with these two rows in place of the rows above them, the weighted gains on Tolokers, T-Social and Weibo pass the correction.')
    open(p, 'w', encoding='utf-8', newline='\n').write(s)


def budget(out):
    L = ['\\begin{tabular}{@{}lrrrrrrl@{}}', '\\toprule',
         ' & \\multicolumn{2}{c}{Precision, top 1\\%} & \\multicolumn{2}{c}{Precision, top 5\\%} & \\multicolumn{3}{c}{Recall, $K$ = number of positives} \\\\',
         'Dataset & XGB-G & $\\Ucore$+N & XGB-G & $\\Ucore$+N & XGB-G & $\\Ucore$+N & Difference [95\\% CI] \\\\', '\\midrule']
    D = {}
    for ds, n in SETS:
        r = json.load(open(os.path.join(R, 'budget', ds + '.json')))
        a, u = r['value']['xgb_AN'], r['value']['xgb_UcoreN']
        d = r['diff']['w']['pos']
        L.append(' & '.join([n] + ['%.3f' % q[k] for k in ('0.01', '0.05', 'pos') for q in (a, u)] + [diff(d['d'], d['ci'])]) + ' \\\\')
        D[n] = r['diff']['w']
        if ds in ('yelp', 'amazon'):
            r = json.load(open(os.path.join(R, 'budget', ds + '_merged.json')))
            u, d = r['value']['xgb_UcoreN_merged'], r['diff']['w']['pos']
            L.append(' & '.join(['\\quad merged degrees'] + [x for k in ('0.01', '0.05', 'pos') for x in ('', '%.3f' % u[k])]
                                + [diff(d['d'], d['ci'])]) + ' \\\\')
    one = ', '.join('%s %s' % (n, diff(D[n]['0.01']['d'], D[n]['0.01']['ci'])) for n in ('Reddit', 'Tolokers', 'Questions'))
    sep = [n for n in D if D[n]['0.05']['ci'][0] > 0 or D[n]['0.05']['ci'][1] < 0]
    five = ', '.join('%s %s' % (n, diff(D[n]['0.05']['d'], D[n]['0.05']['ci'])) for n in sep)
    print('separated at 1%:', [n for n in D if D[n]['0.01']['ci'][0] > 0 or D[n]['0.01']['ci'][1] < 0], 'at 5%:', sep)
    L += ['\\bottomrule', '\\end{tabular}',
          '\\footnotetext{Tuned XGB-Graph (XGB-G) and $\\Ucore$+N with the benchmark class weight, as in Table~\\ref{tab:tuned}. '
          'Budgets are shares of the test nodes. At $K$ equal to the number of positives, precision and recall coincide. '
          'Differences in precision at the top 1\\% where it is below $0.99$: ' + one + '. Separated at the top 5\\%: ' + five + '. Bold: interval excludes zero.}']
    write(out, 'budget.tex', L)


def runtime(out):
    G = (('Attribute-only learners', (('MLP', 'MLP'), ('RF', 'Random forest'), ('XGBoost', 'XGBoost'))),
         ('Trees with neighbour aggregation', (('RFGraph', 'RF-Graph'), ('XGBGraph', 'XGB-Graph'))),
         ('General graph neural networks', (('GCN', 'GCN'), ('GraphSAGE', 'GraphSAGE'), ('GAT', 'GAT'), ('GIN', 'GIN'))),
         ('Anomaly-specific graph neural networks', (('BWGNN', 'BWGNN'), ('GHRN', 'GHRN'), ('PCGNN', 'PC-GNN'), ('ConsisGAD', 'ConsisGAD'), ('DGAGNN', 'DGA-GNN'))),
         ('Pretrained tabular model on graph features', (('TFM4GAD', 'TFM4GAD'),)),
         ('Compact structural feature set of this survey', (('U_core', '$\\Ucore$'), ('U_core+N', '$\\Ucore$+N'), ('U_core+N_xgb', '$\\Ucore$+N, XGB-Graph learner'))))
    sec = lambda v: '%.1f' % v if v < 10 else f'{v:,.0f}'.replace(',', '\\,')
    def cell(m, ds):
        p = os.path.join(R, 'timing', f'{ds}_{m}.json')
        if not os.path.exists(p): return None
        r = json.load(open(p)); assert r['status'] == 'ok'
        return r['sec'] + r.get('features', {}).get('sec', 0), r['ram_peak_gb'], r.get('gpu_peak_gb', 0) if r['device'] == 'cuda' else 0
    L = ['\\begin{tabular}{@{}lrrrrrr@{}}', '\\toprule', ' & \\multicolumn{4}{c}{Time for one fit (s)} & \\multicolumn{2}{c}{Memory (GB)} \\\\',
         'Model & Tolokers & YelpChi & T-Finance & T-Social & Main & GPU \\\\']
    for g, ms in G:
        L += ['\\midrule', '\\multicolumn{7}{@{}l}{\\emph{%s}} \\\\' % g]
        for m, n in ms:
            c = {d: cell(m, d) for d in ('tolokers', 'yelp', 'tfinance', 'tsocial')}
            miss = lambda d: 'OOT' if (m, d) == ('TFM4GAD', 'yelp') else '--'
            t = c['tsocial']
            L.append(' & '.join([n] + [sec(c[d][0]) if c[d] else miss(d) for d in c] + (['%.1f' % t[1], '%.1f' % t[2] if t[2] else '--'] if t else ['--', '--'])) + ' \\\\')
    L += ['\\bottomrule', '\\end{tabular}',
          '\\footnotetext{One fit on the first split at the settings of Table~\\ref{tab:survey}, from feature construction to test scores, without loading the data; ConsisGAD and DGA-GNN: the whole released script. '
          '$\\Ucore$ and $\\Ucore$+N use the fixed learner, and the last row uses the default learner of XGB-Graph; extracting $\\Score$ accounts for 66--74\\,s of their T-Social times. A tuned model repeats the fit for every trial. Memory: peak on T-Social, for the GPU the largest allocation by PyTorch; TFM4GAD peaks at 8.1\\,GB of GPU memory on Tolokers. '
          'Measured one model at a time on an Intel i7-12700K with 64\\,GB of memory and an RTX 3070 with 8\\,GB. '
          'The structural sets, and all trees on T-Social, run on the CPU (GPU memory: --). Models above 8\\,GB spill into main memory, which slows them, so their times describe this card and can differ by a factor of two between runs. '
          'OOT: over 6 hours. TFM4GAD was not run on T-Social.}']
    write(out, 'runtime.tex', L)


if __name__ == '__main__':
    runtime(sys.argv[1]); relation(sys.argv[1]); tuned(sys.argv[1]); budget(sys.argv[1])
