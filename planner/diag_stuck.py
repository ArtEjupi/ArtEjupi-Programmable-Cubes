import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from planner.sim import Grid, OFF, SHAPE, bfs_all, DIFFS, OCC, EMP, MAPPING, DISP  # noqa

D = ROOT / "data" / "enterprise"
pos = np.load(ROOT / "results" / "stuck_pos.npy")
it = np.load(D / "Initial_Cube_Types.npy")
g = Grid(pos, it, np.load(D / "Target_Config.npy"), np.load(D / "Target_Cube_Types.npy"))
p = g.pos
tt_at = g.ttype[p[:, 0], p[:, 1], p[:, 2]]
wrong = tt_at != g.ctype
ap = g.aps()
mov = np.where(wrong & ~ap)[0]
Y, Z = SHAPE[1], SHAPE[2]
holes = (g.ttype >= 0) & (g.grid < 0)
print("movers", len(mov), "types", Counter(g.ctype[mov].tolist()))
print("empty holes by type", Counter(g.ttype[holes].tolist()))
sizes = []
for i in mov:
    q = p[i]
    g.grid[q[0], q[1], q[2]] = -1
    g.stamp += 1
    k = bfs_all(g.grid, q[0], q[1], q[2], g.stamp, g.mark, g.dist, g.par, g.parm, 10**6,
                DIFFS, OCC, EMP, MAPPING, DISP, g.queue)
    g.grid[q[0], q[1], q[2]] = i
    cells = g.queue[:k]
    cz = cells % Z; cy = (cells // Z) % Y; cx = cells // (Y * Z)
    hz = holes[cx, cy, cz]
    own = (g.ttype[cx, cy, cz] == g.ctype[i]) & hz
    sizes.append((int(i), int(g.ctype[i]), k, int(hz.sum()), int(own.sum()), tuple((q - OFF).tolist())))
sizes.sort(key=lambda s: -s[2])
for s in sizes[:15]:
    print("cube %d type %d reach=%d holes_any=%d holes_own=%d at %s" % s)
print("reach histogram", Counter(min(s[2], 999) // 50 * 50 for s in sizes))
print("cubes with any hole reachable:", sum(s[3] > 0 for s in sizes))
from planner.peel import allowed_holes, peel, DIRS  # noqa
tmask = g.ttype >= 0
occt = -np.ones(SHAPE, dtype=np.int64); occt[p[:, 0], p[:, 1], p[:, 2]] = g.ctype
inR = tmask & (occt != g.ttype)
cells = np.argwhere(inR).astype(np.int64)
removed = np.zeros(SHAPE, dtype=np.bool_)
emp = g.grid[cells[:, 0], cells[:, 1], cells[:, 2]] < 0
ci = np.where(emp)[0].astype(np.int64)
ok = allowed_holes(cells, ci, tmask, inR, removed, DIRS)
# union of reach of all movers
reach = np.zeros(SHAPE, dtype=np.bool_)
for i in mov:
    q = p[i]
    g.grid[q[0], q[1], q[2]] = -1
    g.stamp += 1
    k = bfs_all(g.grid, q[0], q[1], q[2], g.stamp, g.mark, g.dist, g.par, g.parm, 10**6,
                DIFFS, OCC, EMP, MAPPING, DISP, g.queue)
    g.grid[q[0], q[1], q[2]] = i
    c = g.queue[:k]
    reach[c // (Y * Z), (c // Z) % Y, c % Z] = True
print("allowed holes:", int(ok.sum()))
from planner.peel import enterable, ENTRY  # noqa
fake = np.zeros(SHAPE, dtype=np.bool_)
occm = g.grid >= 0
for h in cells[ci][:45]:
    # physically enterable right now (occupancy = actual grid)?
    en = enterable(occm, fake, fake, h[0], h[1], h[2], *ENTRY)
    nb = []
    for d in DIRS:
        q = h + d
        o = g.grid[q[0], q[1], q[2]]
        if o < 0:
            nb.append("E" + ("r" if reach[q[0], q[1], q[2]] else "-") + ("t" if tmask[q[0], q[1], q[2]] else "n"))
        else:
            nb.append("C" if g.ttype[q[0], q[1], q[2]] == g.ctype[o] else ("W" + ("a" if ap[o] else "m")))
    print("hole", tuple((h - OFF).tolist()), "type", g.ttype[h[0], h[1], h[2]], "reached", reach[h[0], h[1], h[2]],
          "enterable", en, " ".join(nb))
# where are the AP wrong cubes
apw = np.where(wrong & ap)[0]
print("AP wrong z", sorted(Counter((p[apw, 2] - OFF[2]).tolist()).items()))
print("AP wrong in target cell:", int((tt_at[apw] >= 0).sum()))
