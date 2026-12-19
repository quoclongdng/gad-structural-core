"""Size-balanced graph block partitioning (RCM contiguous graph blocks) vs Voronoi-BFS blocks.
Solves the small-world hub concentration issue of Voronoi-BFS where 1 block can absorb 20-37% of nodes.
Never modifies existing block files; saves balanced blocks to <GAD_DATA>/scores/v3/blocks_rcm_<ds>.npy
and diagnostics to results_v3/balanced_blocks_diag.json."""
import os, sys, json, time
import numpy as np
from scipy.sparse.csgraph import reverse_cuthill_mckee

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src'))
from common import load, DATA, SEED
from features import simple_undirected

V3_DATA = os.path.join(DATA, 'scores', 'v3')
OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results_v3')
os.makedirs(V3_DATA, exist_ok=True)
os.makedirs(OUT_DIR, exist_ok=True)

ALL_SETS = ['reddit', 'weibo', 'amazon', 'yelp', 'tfinance', 'elliptic', 'tolokers', 'questions', 'tsocial']


def rcm_balanced_blocks(A, G=200):
    """Order nodes along graph topology via Reverse Cuthill-McKee (bandwidth-minimizing BFS traversal)
    and partition into G equal-sized contiguous graph blocks."""
    n = A.shape[0]
    perm = reverse_cuthill_mckee(A, symmetric_mode=True)
    blocks = np.empty(n, dtype=np.int64)
    # Assign equal contiguous chunks of the RCM graph traversal
    ranks = np.arange(n, dtype=np.int64)
    blocks[perm] = (ranks * G) // n
    return blocks


def block_stats(blocks, d, A, G=200):
    y = d['y']
    te = d['test'][:, 0].astype(bool)
    pos_te = te & (y == 1)

    def conc(mask):
        c = np.bincount(blocks[mask], minlength=G).astype(np.float64)
        p = c / max(c.sum(), 1.0)
        return dict(
            largest_share=round(float(p.max()), 4),
            n_eff=round(float(1.0 / np.sum(p ** 2)), 2),
            nonempty=int((c > 0).sum()),
        )

    # Measure intra-block edge share vs random G-partition expectation (1/G = 0.005)
    src, dst = A.nonzero()
    m_mask = src < dst
    same_block = float(np.mean(blocks[src[m_mask]] == blocks[dst[m_mask]])) if m_mask.any() else 0.0

    return dict(
        all_nodes=conc(np.ones(len(y), dtype=bool)),
        test_nodes=conc(te),
        test_positives=conc(pos_te),
        intra_block_edge_share=round(same_block, 4),
        random_edge_share=round(1.0 / G, 4),
    )


def main():
    sets = sys.argv[1:] or ALL_SETS
    out_path = os.path.join(OUT_DIR, 'balanced_blocks_diag.json')
    diag = json.load(open(out_path)) if os.path.exists(out_path) else {}

    for ds in sets:
        t0 = time.perf_counter()
        d = load(ds)
        n = len(d['y'])
        A = simple_undirected(d['src'], d['dst'], n)
        rcm_b = rcm_balanced_blocks(A, G=200)
        np.save(os.path.join(V3_DATA, f'blocks_rcm200_{ds}.npy'), rcm_b)

        vor_b = np.load(os.path.join(DATA, 'feat2', f'blocks_{ds}.npz'))['G200']
        diag[ds] = dict(
            seconds=round(time.perf_counter() - t0, 2),
            voronoi_G200=block_stats(vor_b, d, A, G=200),
            rcm_balanced_G200=block_stats(rcm_b, d, A, G=200),
        )
        print(ds, f"({diag[ds]['seconds']}s)",
              "Voronoi test n_eff:", diag[ds]['voronoi_G200']['test_nodes']['n_eff'],
              "pos n_eff:", diag[ds]['voronoi_G200']['test_positives']['n_eff'],
              "| RCM test n_eff:", diag[ds]['rcm_balanced_G200']['test_nodes']['n_eff'],
              "pos n_eff:", diag[ds]['rcm_balanced_G200']['test_positives']['n_eff'],
              "intra-edge:", diag[ds]['rcm_balanced_G200']['intra_block_edge_share'],
              flush=True)
        json.dump(diag, open(out_path, 'w'), indent=1)


if __name__ == '__main__':
    main()
