"""Generate publication-quality figures for the manuscript:
  1. figures/pareto_pruning.pdf/.png: Validation-only iterative feature pruning trajectory & T-Social extraction speedup.
  2. figures/forest_v3.pdf/.png: Paired AUPRC differences with 95% Balanced RCM Graph Block-Bootstrap intervals.
"""
import os, json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
RES_V3 = os.path.join(HERE, '..', 'results_v3')
RES_OLD = os.path.join(HERE, '..', 'results')
OUT = os.path.join(HERE, '..', 'figures')
os.makedirs(OUT, exist_ok=True)

SETS = ['reddit', 'weibo', 'amazon', 'yelp', 'tfinance', 'elliptic', 'tolokers', 'questions', 'tsocial']
NAME = dict(
    reddit='Reddit', weibo='Weibo', amazon='Amazon', yelp='YelpChi',
    tfinance='T-Finance', elliptic='Elliptic', tolokers='Tolokers',
    questions='Questions', tsocial='T-Social',
)

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 8,
    'pdf.fonttype': 42,
})


def make_pareto_fig():
    P = json.load(open(os.path.join(RES_V3, 'prune_loop_dev8.json')))
    RT = json.load(open(os.path.join(RES_V3, 'runtime_primitives.json')))
    st = P['stages']
    bh = P['backward_history']
    devs = ['reddit', 'weibo', 'amazon', 'yelp', 'tfinance', 'elliptic', 'tolokers', 'questions']
    mean8 = lambda dmap, k: sum(dmap[s][k] for s in devs) / 8.0

    labels_a = [
        'Full S+C\n(30.2)',
        'Clean S+C\n(22.2)',
        '6 S prims\n(15.2)',
        '- k-core\n(14.2)',
        '- clust.\n(13.2)',
        'S_core\n(11.2)',
        '- PageRank\n(2 prims)',
        'Deg. only\n(1 prim)',
    ]
    labels_b = [
        'Full S+C',
        'Clean S+C',
        '6 S prims',
        '- k-core',
        '- clust.',
        'S_core',
        '- PageRank',
        'Deg. only',
    ]
    val_xn = [
        mean8(st['Full_SC'], 'val_XN'),
        mean8(st['Clean_SC_noMask_noMono'], 'val_XN'),
        bh[0]['mean_val_XN'],
        bh[1]['mean_val_XN'],
        bh[2]['mean_val_XN'],
        bh[3]['mean_val_XN'],
        bh[4]['mean_val_XN'],
        bh[5]['mean_val_XN'],
    ]
    val_x = [
        mean8(st['Full_SC'], 'val_X'),
        mean8(st['Clean_SC_noMask_noMono'], 'val_X'),
        bh[0]['mean_val_X'],
        bh[1]['mean_val_X'],
        bh[2]['mean_val_X'],
        bh[3]['mean_val_X'],
        bh[4]['mean_val_X'],
        bh[5]['mean_val_X'],
    ]
    val_fl = [
        mean8(st['Full_SC'], 'val_floor'),
        mean8(st['Clean_SC_noMask_noMono'], 'val_floor'),
        bh[0]['mean_val_floor'],
        bh[1]['mean_val_floor'],
        bh[2]['mean_val_floor'],
        bh[3]['mean_val_floor'],
        bh[4]['mean_val_floor'],
        bh[5]['mean_val_floor'],
    ]

    ts = RT['tsocial']
    t_clean_sc = 2776.0
    t_s_clean = t_clean_sc - ts['sec_C']
    times_tsoc = [
        2776.0,
        t_clean_sc,
        t_s_clean,
        t_s_clean - ts['sec_P4_kcore'],
        t_s_clean - ts['sec_P4_kcore'] - ts['sec_P5_clustering'],
        ts['sec_adj_build'] + ts['sec_P1_deg'] + ts['sec_P2_nbdeg'] + ts['sec_P3_pagerank'],
        ts['sec_adj_build'] + ts['sec_P1_deg'] + ts['sec_P2_nbdeg'],
        ts['sec_adj_build'] + ts['sec_P1_deg'],
    ]

    x = np.arange(len(labels_a))
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.3, 3.0), gridspec_kw=dict(width_ratios=[1.25, 1.05]))

    ax1.plot(x, val_xn, '-o', color='#0072B2', lw=1.3, ms=4.5, label='x + N + structure')
    ax1.plot(x, val_x, '--s', color='#009E73', lw=1.2, ms=4.0, label='x + structure')
    ax1.axhline(mean8(st['Attributes_only'], 'val_XN'), color='#0072B2', lw=0.7, ls=':', alpha=0.7)
    ax1.axhline(mean8(st['Attributes_only'], 'val_X'), color='#009E73', lw=0.7, ls=':', alpha=0.7)
    ax1.axvline(5, color='#D55E00', lw=1.0, ls='--', alpha=0.85)
    ax1.scatter([5, 5], [val_xn[5], val_x[5]], color='#D55E00', zorder=5, s=36)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels_a, rotation=32, ha='right', fontsize=6.8)
    ax1.set_ylabel('Mean validation AUPRC (8 datasets)')
    ax1.set_ylim(0.648, 0.708)
    ax1.set_title('(a) Validation AUPRC vs. avg. extra columns', fontsize=8)
    ax1.legend(frameon=False, fontsize=7, loc='lower left')
    for sp in ('top', 'right'):
        ax1.spines[sp].set_visible(False)

    ax2_twin = ax2.twinx()
    ax2.bar(x, times_tsoc, width=0.55, color=['#BBBBBB']*5 + ['#D55E00'] + ['#BBBBBB']*2, alpha=0.85, label='T-Social time (s)')
    ax2_twin.plot(x, val_fl, '-^', color='#CC79A7', lw=1.3, ms=4.5, label='Floor-only val AUPRC')
    ax2.set_yscale('log')
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels_b, rotation=36, ha='right', fontsize=7)
    ax2.set_ylabel('T-Social extraction time (s, log scale)')
    ax2_twin.set_ylabel('Floor-only validation AUPRC', color='#993366')
    ax2.set_title('(b) Extraction time vs. structure-only validation AUPRC', fontsize=8)
    ax2.spines['top'].set_visible(False)
    ax2_twin.spines['top'].set_visible(False)
    ax2.annotate('77.4 s\n(36x faster)', xy=(5, times_tsoc[5]), xytext=(3.1, 180),
                 fontsize=7, color='#D55E00', fontweight='bold',
                 arrowprops=dict(arrowstyle='->', color='#D55E00', lw=0.8))

    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'pareto_pruning.pdf'))
    fig.savefig(os.path.join(OUT, 'pareto_pruning.png'), dpi=600)
    plt.close(fig)
    print('Saved pareto_pruning.pdf/.png')


def draw_forest_panel(ax, rows, title, lim=(-0.06, 0.09)):
    for y, (lab, d) in enumerate(rows):
        v = d['d_auprc']
        lo, hi = d['d_auprc_ci']
        sep = lo > 0 or hi < 0
        col = '#0072B2' if sep else '#777777'
        if v < lim[0]:
            ax.annotate('%.3f' % v, xy=(lim[0], y), xytext=(lim[0] + 0.024, y),
                        va='center', fontsize=7,
                        arrowprops=dict(arrowstyle='->', lw=0.7, color=col), color=col)
            continue
        if v > lim[1]:
            ax.annotate('+%.3f' % v, xy=(lim[1], y), xytext=(lim[1] - 0.028, y),
                        va='center', fontsize=7,
                        arrowprops=dict(arrowstyle='->', lw=0.7, color=col), color=col)
            continue
        ax.plot([max(lo, lim[0]), min(hi, lim[1])], [y, y], '-', color=col, lw=1.15)
        ax.plot(v, y, 'o' if sep else 's', color=col, mfc=col if sep else 'white', ms=4.2)
    ax.axvline(0, color='black', lw=0.75)
    for xv in (-0.01, 0.01):
        ax.axvline(xv, color='#999999', lw=0.6, ls=':')
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows])
    ax.invert_yaxis()
    ax.set_xlim(*lim)
    ax.set_xlabel('Paired difference in test AUPRC')
    ax.set_title(title, fontsize=8)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)


def make_forest_fig():
    M = json.load(open(os.path.join(RES_V3, 'v3_master_summary.json')))
    B0 = json.load(open(os.path.join(RES_OLD, 'b2_summary.json')))['per_set']

    left = [(NAME[ds], M['per_set'][ds]['rcm']['diff']['U_core+N_xgb - XGB-Graph']) for ds in SETS]
    right = []
    for ds in SETS:
        ps = M['per_set'][ds]
        tb = ps['rcm']['table']
        df = ps['rcm']['diff']
        for m_raw, v in sorted(B0.get(ds, {}).get('models', {}).items()):
            if 'excluded' in v:
                continue
            m = m_raw.replace('-v2.5', '')
            if m in tb and f'{m} - U_core+N_xgb' in df:
                right.append((f'{m}, {NAME[ds]}', df[f'{m} - U_core+N_xgb']))

    fig, ax = plt.subplots(1, 2, figsize=(7.1, 3.45), gridspec_kw=dict(width_ratios=[1, 1.15]))
    draw_forest_panel(ax[0], left, '(a) Tuned U_core+N minus tuned XGB-Graph')
    draw_forest_panel(ax[1], right, '(b) Later detector minus tuned U_core+N')
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, 'forest_v3.pdf'))
    fig.savefig(os.path.join(OUT, 'forest_v3.png'), dpi=600)
    plt.close(fig)
    print(f'Saved forest_v3.pdf/.png ({len(left)} left, {len(right)} right)')


if __name__ == '__main__':
    make_pareto_fig()
    make_forest_fig()
