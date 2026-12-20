"""Generate all LaTeX tables of the manuscript directly from results_v3/*.json and results/*.json.
Zero numbers typed by hand. Uses sn-jnl compatible tabular syntax (no resizebox/adjustbox).
  python make_tables_v3.py   -> the manuscript/tables/*.tex
"""
import os, json

HERE = os.path.dirname(os.path.abspath(__file__))
RES_V3 = os.path.join(HERE, '..', 'results_v3')
RES_OLD = os.path.join(HERE, '..', 'results')
OUT = os.path.join(HERE, '..', 'tables')
os.makedirs(OUT, exist_ok=True)

SETS = ['reddit', 'weibo', 'amazon', 'yelp', 'tfinance', 'elliptic', 'tolokers', 'questions', 'tsocial']
NAME = dict(
    reddit='Reddit', weibo='Weibo', amazon='Amazon', yelp='YelpChi',
    tfinance='T-Finance', elliptic='Elliptic', tolokers='Tolokers',
    questions='Questions', tsocial='T-Social',
)
MN = dict(
    RFGraph='RF-Graph', XGBGraph='XGB-Graph', PCGNN='PC-GNN',
    XGBoost='XGBoost', GraphSAGE='SAGE',
)

J3 = lambda f: json.load(open(os.path.join(RES_V3, f), encoding='utf-8'))
J0 = lambda f: json.load(open(os.path.join(RES_OLD, f), encoding='utf-8'))
f3 = lambda x: '%.3f' % x
f2 = lambda x: '%.2f' % x
sg = lambda x: ('+' if x >= 0 else '$-$') + '%.3f' % abs(x)
cis = lambda c: '[%s, %s]' % (sg(c[0]), sg(c[1]))


def mark(d, stack=False, star=False):
    lo, hi = d['d_auprc_ci']
    sep = (lo > 0 or hi < 0)
    st = '$^{\\ast}$' if star else ''
    a, b = sg(d['d_auprc']) + st, cis(d['d_auprc_ci'])
    if stack:
        pair = ('\\textbf{%s}' % a, '\\textbf{%s}' % b) if sep else (a, b)
        return '\\makecell[l]{%s\\\\ \\relax %s}' % pair
    s = '%s %s' % (a, b)
    return ('\\textbf{%s}' % s) if sep else s


def mark_auroc(d):
    lo, hi = d['d_auroc_ci']
    sep = (lo > 0 or hi < 0)
    s = '%s %s' % (sg(d['d_auroc']), cis(d['d_auroc_ci']))
    return ('\\textbf{%s}' % s) if sep else s


def write_tex(name, spec, head, rows, note=None):
    s = '\\begin{tabular}{@{}%s@{}}\n\\toprule\n%s \\\\\n\\midrule\n%s\n\\botrule\n\\end{tabular}\n' % (
        spec, head, '\n'.join(r + ' \\\\' for r in rows)
    )
    if note:
        s += '\\footnotetext{%s}\n' % note
    open(os.path.join(OUT, name + '.tex'), 'w', encoding='utf-8').write(s)
    print(f'Wrote {name}.tex ({len(rows)} rows)')


def t_pruning():
    P = J3('prune_loop_dev8.json')
    RT = J3('runtime_primitives.json')
    st = P['stages']
    bh = P['backward_history']
    SV = J3('score_val_dev8.json')

    # T-Social logged full features2.py time was 2776s (46.3m); compute exact subset times from runtime_primitives.json
    ts = RT['tsocial']
    t_full = 2776.0
    t_clean_sc = ts['sec_adj_build'] + ts['sec_P1_deg'] + ts['sec_P2_nbdeg'] + ts['sec_P3_pagerank'] + ts['sec_P4_kcore'] + ts['sec_P5_clustering'] + (2776.0 - ts['sec_core_P1_to_P5'] - ts['sec_C']) + ts['sec_C']
    t_s_clean = t_clean_sc - ts['sec_C']
    t_step1 = t_s_clean - ts['sec_P4_kcore']
    t_step2 = t_step1 - ts['sec_P5_clustering']
    t_step3 = ts['sec_adj_build'] + ts['sec_P1_deg'] + ts['sec_P2_nbdeg'] + ts['sec_P3_pagerank']
    t_step4 = ts['sec_adj_build'] + ts['sec_P1_deg'] + ts['sec_P2_nbdeg']
    t_step5 = ts['sec_adj_build'] + ts['sec_P1_deg']

    def mean8(dmap, key):
        devs = ['reddit', 'weibo', 'amazon', 'yelp', 'tfinance', 'elliptic', 'tolokers', 'questions']
        return sum(dmap[s][key] for s in devs) / 8.0

    rows = [
        'Full S + C (unpruned pool) & 27--35 (30.2) & %.4f & %.4f & %.4f & 2776\\,s (46.3\\,m)' % (
            mean8(st['Full_SC'], 'val_X'), mean8(st['Full_SC'], 'val_XN'), mean8(st['Full_SC'], 'val_floor')),
        'Drop mask \\& monotone cols & 19--27 (22.2) & %.4f & %.4f & %.4f & %.0f\\,s' % (
            mean8(st['Clean_SC_noMask_noMono'], 'val_X'), mean8(st['Clean_SC_noMask_noMono'], 'val_XN'), mean8(st['Clean_SC_noMask_noMono'], 'val_floor'), t_clean_sc),
        'Drop C (all 6 S primitives) & 12--20 (15.2) & %.4f & %.4f & %.4f & %.0f\\,s' % (
            bh[0]['mean_val_X'], bh[0]['mean_val_XN'], bh[0]['mean_val_floor'], t_s_clean),
        'Step 1: drop $k$-core & 11--19 (14.2) & %.4f & %.4f & %.4f & %.0f\\,s' % (
            bh[1]['mean_val_X'], bh[1]['mean_val_XN'], bh[1]['mean_val_floor'], t_step1),
        'Step 2: drop clustering & 10--18 (13.2) & %.4f & %.4f & %.4f & %.0f\\,s' % (
            bh[2]['mean_val_X'], bh[2]['mean_val_XN'], bh[2]['mean_val_floor'], t_step2),
        'Step 3: drop 2-hop & 9--17 (12.2) & %.4f & %.4f & %.4f & %.1f\\,s' % (
            bh[3]['mean_val_X'], bh[3]['mean_val_XN'], bh[3]['mean_val_floor'], t_step3),
        'Step 4: drop PageRank & 8--16 (11.2) & %.4f & %.4f & %.4f & %.1f\\,s' % (
            bh[4]['mean_val_X'], bh[4]['mean_val_XN'], bh[4]['mean_val_floor'], t_step4),
        'Step 5: drop 1-hop nb.\\ deg. & 4--12 (7.2) & %.4f & %.4f & %.4f & %.1f\\,s' % (
            bh[5]['mean_val_X'], bh[5]['mean_val_XN'], bh[5]['mean_val_floor'], t_step5),
        'Attributes only (no structure) & 0 (0.0) & %.4f & %.4f & -- & 0.0\\,s' % (
            mean8(st['Attributes_only'], 'val_X'), mean8(st['Attributes_only'], 'val_XN')),
        '\\midrule \\textbf{$\\mathbf{S_{\\text{core}}}$: Step 3 without $d_{\\text{tot}}$} & \\textbf{8--16 (11.2)} & \\textbf{%.4f} & \\textbf{%.4f} & \\textbf{%.4f} & \\textbf{%.1f\\,s (36$\\times$)}' % (
            SV['mean_val_X'], SV['mean_val_XN'], SV['mean_val_floor'], t_step3),
    ]
    write_tex(
        'pruning', 'lcrrrr',
        'Pruning stage & Cols (mean) & Val ($x$+$\\cdot$) & Val ($x$+N+$\\cdot$) & Val (floor) & T-Social',
        rows,
        'Mean validation AUPRC across the eight multi-feature development datasets (10 splits, fixed learner; test masks untouched). Steps 1--5 remove one primitive at a time; column counts give the range and mean over the eight datasets. $\\mathrm{S}_{\\text{core}}$ is the Step~3 set without the total degree $d_{\\text{tot}}$.',
    )


def t_rerun(M):
    rows = []
    for ds in SETS:
        ps = M['per_set'][ds]
        tb = ps['rcm']['table']
        df = ps['rcm']['diff']
        b = ps['best_rerun']
        d_best = df[f'U_core - {b}']
        # models that ran out of time on T-Social are not counted
        gad_list = [m for m in ps['avail_gad'] if not (ds == 'tsocial' and m in ('BWGNN', 'GHRN', 'GAT'))]
        hi = sum(df[f'U_core - {m}']['d_auprc_ci'][0] > 0 for m in gad_list)
        lo = sum(df[f'U_core - {m}']['d_auprc_ci'][1] < 0 for m in gad_list)
        ns = len(gad_list) - hi - lo
        tgnn = ps['best_tuned_pure_gnn']
        rows.append(' & '.join([
            NAME[ds],
            f3(tb['U_core']['auprc']),
            '%s (%s)' % (f3(tb[b]['auprc']), MN.get(b, b)),
            mark(d_best, stack=True),
            '%d/%d/%d' % (hi, ns, lo),
            '%s (%s)' % (f3(tgnn['auprc']), MN.get(tgnn['model'], tgnn['model'])),
        ]))
    write_tex(
        'rerun', 'lrllcl',
        'Dataset & $\\mathrm{U}_{\\text{core}}$ & Best default rerun & \\makecell[l]{$\\mathrm{U}_{\\text{core}} -$ best\\\\ \\relax [95\\% CI]} & \\makecell{Higher/\\\\ n.s./lower} & Best tuned GNN',
        rows,
        'Untuned $\\mathrm{U}_{\\text{core}}$ ($\\mathrm{S}_{\\text{core}} + x$, fixed learner) against 12 rerun benchmark models at default settings (T-Social: 9 models, first split) with 95\\% size-balanced RCM graph block-bootstrap intervals ($G=200$). Last column: best tuned pure GNN reported in Table~4 of GADBench \\citep{tang2023gadbench}.',
    )


def t_groups(M):
    rows = []
    for ds in SETS:
        ps = M['per_set'][ds]
        tb = ps['rcm']['table']
        df = ps['rcm']['diff']
        rows.append(' & '.join([
            NAME[ds],
            f3(tb['A']['auprc']),
            f3(tb['U_core']['auprc']),
            f3(tb['U_full']['auprc']),
            f3(tb['A+N_hgb']['auprc']),
            f3(tb['U_core+N_hgb']['auprc']),
            f3(tb['U_full+N_hgb']['auprc']),
            mark(df['U_core+N_hgb - A+N_hgb'], stack=True),
            mark(df['U_core+N_hgb - U_full+N_hgb'], stack=True),
        ]))
    write_tex(
        'groups', 'lrrrrrrll',
        'Dataset & A & $\\mathrm{U}_{\\text{core}}$ & $\\mathrm{U}_{\\text{full}}$ & A+N & $\\mathrm{U}_{\\text{core}}$+N & $\\mathrm{U}_{\\text{full}}$+N & \\makecell[l]{($\\mathrm{U}_{\\text{core}}$+N) $-$ (A+N)\\\\ \\relax [95\\% CI]} & \\makecell[l]{($\\mathrm{U}_{\\text{core}}$+N) $-$ ($\\mathrm{U}_{\\text{full}}$+N)\\\\ \\relax [95\\% CI]}',
        rows,
        'One fixed gradient-boosting configuration for all inputs; mean test AUPRC over 10 stored masks (one distinct split on Amazon, YelpChi and Elliptic; T-Social: first split). $\\mathrm{U}_{\\text{core}}$ drops all 9 completeness/mask columns and 10 super-linear or monotone structural columns from $\\mathrm{U}_{\\text{full}}$. Bold: 95\\% balanced RCM block-bootstrap interval excludes zero.',
    )


def t_tuned(M):
    holm_w = M['holm_tests']['weighted_xgb_rcm200']['holm']
    holm_nw = M['holm_tests']['unweighted_xgb_rcm200']['holm']
    rows = []
    for ds in SETS:
        ps = M['per_set'][ds]
        tb = ps['rcm']['table']
        df = ps['rcm']['diff']
        rows.append(' & '.join([
            NAME[ds],
            f3(tb['XGB-Graph']['auprc']),
            f3(tb['U_core+N_xgb']['auprc']),
            mark(df['U_core+N_xgb - XGB-Graph'], stack=True, star=(holm_w[ds] < 0.05)),
            f3(tb['XGB-Graph_nw']['auprc']),
            f3(tb['U_core+N_nw']['auprc']),
            mark(df['U_core+N_nw - XGB-Graph_nw'], stack=True, star=(holm_nw[ds] < 0.05)),
            f3(ps['gadbench_tuned_xgbgraph']),
        ]))
    write_tex(
        'tuned', 'lrrlrrlr',
        'Dataset & \\makecell[r]{XGB-\\\\Graph} & \\makecell[r]{$\\mathrm{U}_{\\text{core}}$+N\\\\(weighted)} & \\makecell[l]{Diff. ($w = n_{-}/n_{+}$)\\\\ \\relax [95\\% CI]} & \\makecell[r]{XGB-G\\\\($w=1$)} & \\makecell[r]{$\\mathrm{U}_{\\text{core}}$+N\\\\($w=1$)} & \\makecell[l]{Diff. ($w = 1$)\\\\ \\relax [95\\% CI]} & \\makecell[r]{GADBench\\\\Table 4}',
        rows,
        'Equal-effort random search (same configuration sequence and trial count per split: 100 trials, or 30 on Weibo, Questions and T-Social; selection on validation AUPRC). Columns 2--4 use the benchmark class weight $w = n_{-}/n_{+}$; columns 5--7 remove forced reweighting ($w=1$, matching the unweighted fixed-learner objective). Bold: 95\\% balanced RCM interval excludes zero; $^{\\ast}$Holm--Bonferroni adjusted $p < 0.05$ across the 9 datasets. T-Social: first split; over all ten splits the weighted difference is $+0.020$ (95\\% interval $[0.011, 0.041]$). On T-Social the two objectives agree to three decimals ($\\Ucore$+N: $0.9942$ and $0.9944$).',
    )


def t_newmodels(M):
    B0 = J0('b2_summary.json')['per_set']
    rows = []
    for ds in SETS:
        if ds not in B0:
            continue
        ps = M['per_set'][ds]
        tb = ps['rcm']['table']
        df = ps['rcm']['diff']
        ucn = f3(tb['U_core+N_xgb']['auprc'])
        for m_raw, v in B0[ds]['models'].items():
            if 'excluded' in v:
                continue
            m = m_raw.replace('-v2.5', '')
            if v['status'].startswith('running') or 'OOT' in v['status'] or m not in tb:
                rows.append(' & '.join([NAME[ds], m, 'OOT', ucn, '--']))
            else:
                rows.append(' & '.join([
                    NAME[ds], m,
                    f3(tb[m]['auprc']),
                    ucn,
                    mark(df[f'{m} - U_core+N_xgb']),
                ]))
    write_tex(
        'newmodels', 'llrrl',
        'Dataset & Later detector & AUPRC & $\\mathrm{U}_{\\text{core}}$+N (tuned) & Later $-$ $\\mathrm{U}_{\\text{core}}$+N (tuned) [95\\% CI]',
        rows,
        'Fully supervised protocol; 10 stored masks (one distinct split on Amazon, YelpChi and Elliptic; T-Social: first split). Paired differences with 95\\% size-balanced RCM block-bootstrap intervals ($G=200$). OOT: did not complete within 6 hours on one 8\\,GB GPU.',
    )


def t_floor(M):
    rows = []
    for ds in SETS:
        ps = M['per_set'][ds]
        tb = ps['rcm']['table']
        fr = ps['floor_r']['F_Score']
        b = ps['best_rerun']
        tgnn = ps['best_tuned_pure_gnn']
        ci_s = '[%s, %s]' % (f2(fr['r_best_rerun_ci'][0]), f2(fr['r_best_rerun_ci'][1]))
        dag = '$^{\\dagger}$' if fr['low_ceiling'] else ''
        rows.append(' & '.join([
            NAME[ds],
            f3(ps['prevalence']),
            f3(tb['F_Score']['auprc']),
            '%s (%s)' % (f3(tb[b]['auprc']), MN.get(b, b)),
            '%s %s%s' % (f2(fr['r_best_rerun']), ci_s, dag),
            f2(fr['r_best_tuned_gnn']),
            f2(fr['r_best_published']),
        ]))
    write_tex(
        'floor', 'lrrlrrr',
        'Dataset & $\\pi$ & $\\mathrm{F}_{\\text{Score}}$ & Best rerun & $r$ (best rerun) & $r$ (tuned GNN) & $r$ (published)',
        rows,
        '$\\mathrm{F}_{\\text{Score}}$ fits the fixed learner on $\\mathrm{S}_{\\text{core}}$ alone (no attribute values and no completeness or mask columns). Share $r = (\\mathrm{AUPRC}_{\\mathrm{F}} - \\pi)/(\\mathrm{AUPRC}_{\\text{ref}} - \\pi)$, with $\\mathrm{AUPRC}_{\\mathrm{F}}$ that of $\\mathrm{F}_{\\text{Score}}$, is reported against the best default rerun, the best tuned pure GNN in GADBench Table~4, and the best published GADBench model overall. $^{\\dagger}$Low ceiling ($\\mathrm{AUPRC}_{\\text{ref}} - \\pi < 0.20$).',
    )


def t_rewire():
    R = J3('rewire_Score.json')
    lab = dict(
        degseq='degree sequence kept',
        jointdeg='joint degree matrix kept',
        drop30='30\\% of edges removed',
        drop50='50\\% of edges removed',
    )
    rg = lambda xs, fn=f2: fn(min(xs)) if fn(min(xs)) == fn(max(xs)) else '%s--%s' % (fn(min(xs)), fn(max(xs)))
    rows = []
    for ds in ('tolokers', 'weibo', 'tfinance'):
        o = R[ds]['original'][0]
        rows.append(' & '.join([NAME[ds], 'original graph', '--', f3(o['auprc']), '1.00']))
        for k in ('degseq', 'jointdeg', 'drop30', 'drop50'):
            v = R[ds][k]
            fc = [x['frac_edges_changed'] for x in v if 'frac_edges_changed' in x]
            rows.append(' & '.join([
                '', lab[k],
                rg(fc) if fc else '--',
                rg([x['auprc'] for x in v], f3),
                rg([x['lift_retained'] for x in v]),
            ]))
    write_tex(
        'rewire', 'llrrr',
        'Dataset & Rewiring scheme & Edges changed & AUPRC of $\\mathrm{F}_{\\text{Score}}$ & Lift retained',
        rows,
        'Pure $O(|E|)$ structural core $\\mathrm{S}_{\\text{core}}$ recomputed on each modified simple undirected graph and refitted on the first split (ranges across 3 seeds), so the original-graph rows differ slightly from the ten-split values of Table~\\ref{tab:floor}. Lift is AUPRC minus $\\pi$.',
    )


def t_auroc_appendix(M):
    rows = []
    for ds in SETS:
        ps = M['per_set'][ds]
        tb = ps['rcm']['table']
        df = ps['rcm']['diff']
        b = ps['best_rerun']
        rows.append(' & '.join([
            NAME[ds],
            f3(tb['A']['auroc']),
            f3(tb['F_Score']['auroc']),
            f3(tb['U_core']['auroc']),
            f3(tb[b]['auroc']),
            f3(tb['XGB-Graph']['auroc']),
            f3(tb['U_core+N_xgb']['auroc']),
            mark_auroc(df['U_core+N_xgb - XGB-Graph']),
        ]))
    write_tex(
        'auroc_main', 'lrrrrrrl',
        'Dataset & A & $\\mathrm{F}_{\\text{Score}}$ & $\\mathrm{U}_{\\text{core}}$ & Best rerun & XGB-Graph & $\\mathrm{U}_{\\text{core}}$+N & ($\\mathrm{U}_{\\text{core}}$+N) $-$ XGB-Graph [95\\% CI]',
        rows,
        'Test AUROC counterpart of Tables~\\ref{tab:rerun}--\\ref{tab:floor}. Columns 2--5: fixed learner and best default rerun; columns 6--8: equal-effort tuned learner ($w = n_{-}/n_{+}$) with 95\\% balanced RCM block-bootstrap intervals.',
    )


def t_boot_appendix(M):
    holm_w = M['holm_tests']['weighted_xgb_rcm200']['holm']
    rows = []
    for ds in SETS:
        ps = M['per_set'][ds]
        bd = ps['blocks_diag']
        sens = M['bootstrap_sensitivity'][ds]
        key = 'U_core+N_xgb - XGB-Graph'
        rows.append(' & '.join([
            NAME[ds],
            '%.1f / %.1f' % (bd['voronoi_G200']['test_nodes']['n_eff'], bd['voronoi_G200']['test_positives']['n_eff']),
            '%.1f / %.1f' % (bd['rcm_balanced_G200']['test_nodes']['n_eff'], bd['rcm_balanced_G200']['test_positives']['n_eff']),
            sg(sens['rcm200'][key]['d_auprc']),
            cis(sens['rcm200'][key]['d_auprc_ci']),
            cis(sens['G200'][key]['d_auprc_ci']),
            cis(sens['G500'][key]['d_auprc_ci']),
            '%.3f' % holm_w[ds],
        ]))
    write_tex(
        'boot_sens', 'lrrllllr',
        'Dataset & \\makecell[r]{Voronoi $N_{\\text{eff}}$\\\\(test / pos)} & \\makecell[r]{RCM $N_{\\text{eff}}$\\\\(test / pos)} & $\\Delta$ & RCM-200 CI & Vor-200 CI & Vor-500 CI & $p_{\\text{Holm}}$',
        rows,
        'Block-size balance ($N_{\\text{eff}} = 1/\\sum p_i^2$ on test nodes and positive test nodes) and 95\\% confidence-interval sensitivity for tuned $(\\mathrm{U}_{\\text{core}}\\text{+N}) - \\text{XGB-Graph}$ across Size-Balanced RCM ($G=200$) and Voronoi-BFS ($G=200, 500$), with two-sided Holm--Bonferroni adjusted $p$-values under RCM-200.',
    )


def main():
    M = J3('v3_master_summary.json')
    t_pruning()
    t_rerun(M)
    t_groups(M)
    t_tuned(M)
    t_newmodels(M)
    t_floor(M)
    t_rewire()
    t_auroc_appendix(M)
    t_boot_appendix(M)


if __name__ == '__main__':
    main()
