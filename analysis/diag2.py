"""Classify the remaining holes of a solution.
python analysis/diag2.py JWST results/best/JWST.npy
"""
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from planner.prune import load  # noqa: E402
from planner.sim import Grid, OFF  # noqa: E402
from planner.peel import enterable, ENTRY, DIRS  # noqa: E402

problem, path = sys.argv[1], sys.argv[2]
setup, arr = load(problem)
g = Grid(*arr)
ch = np.load(ROOT / path)
end = int(np.where(ch == -1)[0][0]) // 2
for k in range(end):
    g.try_move(int(ch[2 * k]), int(ch[2 * k + 1]))
p = g.pos
tt_at = g.ttype[p[:, 0], p[:, 1], p[:, 2]]
wrong = np.where(tt_at != g.ctype)[0]
ap = g.aps()
print(f"correct {g.n_correct()}/{g.n}; wrong {len(wrong)}: types {dict(Counter(g.ctype[wrong].tolist()))}")
print(f"  wrong in other-type target cell: {int((tt_at[wrong] >= 0).sum())}, outside target: {int((tt_at[wrong] < 0).sum())}, AP: {int(ap[wrong].sum())}")
holes = np.argwhere((g.ttype >= 0) & (g.grid < 0))
print(f"empty holes {len(holes)}: types {dict(Counter(g.ttype[holes[:,0],holes[:,1],holes[:,2]].tolist()))}")
lab, _ = ndimage.label(g.grid < 0)
outside = lab[0, 0, 0]
fake = np.zeros(g.grid.shape, dtype=np.bool_)
occ = g.grid >= 0
cls = Counter()
for h in holes:
    nocc = sum(occ[h[0]+d[0], h[1]+d[1], h[2]+d[2]] for d in DIRS)
    sealed = lab[h[0], h[1], h[2]] != outside
    ent = enterable(occ, fake, fake, h[0], h[1], h[2], *ENTRY)
    cls[(f"nb={nocc}", "sealed" if sealed else "open", "enterable" if ent else "blocked")] += 1
for k, v in sorted(cls.items()):
    print("  ", k, v)
