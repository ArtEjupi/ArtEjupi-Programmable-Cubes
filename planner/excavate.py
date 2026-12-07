"""Excavation endgame: fill holes that are sealed or otherwise unreachable.

For a hole h, grow a set S of occupied cells around it until S ∪ {h} can be
"peeled" with the exact pivot-pattern entry test (planner/peel.py), using the
current occupancy for every other cell.  Because every pivot is reversible, the
peel order is a valid order to dig the cubes of S out, and its reverse is a
valid order to fill h and refill S.  The plan is executed on a copy of the
ensemble (dig -> park each cube outside, fill h, refill S, then greedy direct
fills) and accepted only if the number of correctly placed cubes rises.

Run:
  python planner/excavate.py --problem JWST --inp results/best/JWST.npy \
                             --out results/archive/JWST_excavate.npy --verify
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from planner.sim import (Grid, SHAPE, bfs_all, DIFFS, OCC, EMP, MAPPING, DISP,  # noqa: E402
                         official_fitness)
from planner.peel import peel_exact, ENTRY, DIRS  # noqa: E402

Y, Z = SHAPE[1], SHAPE[2]
PARK_AWAY = 6   # parked cubes must not change the occupancy around the dig site


def load_problem(problem):
    setup = json.loads((ROOT / "problems" / f"{problem}.json").read_text())
    d = ROOT / setup["path"]
    arr = [np.load(d / f"{n}.npy") for n in ("Initial_Config", "Initial_Cube_Types",
                                              "Target_Config", "Target_Cube_Types")]
    return setup, arr


def score(setup, nc, ncmd):
    s = 0.9 * nc / setup["num_cubes"] + 0.1 * (1 - ncmd / setup["max_cmds"])
    return (s - setup["fitness_offset"]) / (1 - setup["fitness_offset"])


def wrong_mask(g):
    p = g.pos
    return g.ttype[p[:, 0], p[:, 1], p[:, 2]] != g.ctype


def apply_path(g, i, path, cmds):
    for m in path:
        assert g.try_move(i, m, check_conn=False)
        cmds.append((i, m))


def fill_cell(g, cell_xyz, cmds, maxdepth, exclude=()):
    """Move the closest misplaced, movable cube of the right type into cell."""
    x, y, z = cell_xyz
    t = g.ttype[x, y, z]
    is_ap = g.aps()
    cand = np.where(wrong_mask(g) & ~is_ap & (g.ctype == t))[0]
    target = (x * Y + y) * Z + z
    best = None
    for i in cand:
        if int(i) in exclude:
            continue
        path = g.path_to(int(i), target, maxdepth=maxdepth if best is None else min(maxdepth, len(best[1])))
        if path is not None and (best is None or len(path) < len(best[1])):
            best = (int(i), path)
    if best is None:
        return False
    apply_path(g, best[0], best[1], cmds)
    return True


def fill_direct(g, cmds, maxdepth):
    """Greedy direct fills (any misplaced movable cube -> nearest own-type hole)."""
    while True:
        is_ap = g.aps()
        movers = np.where(wrong_mask(g) & ~is_ap)[0]
        best = None
        for i in movers:
            d, c = g.nearest_hole(int(i), maxdepth=maxdepth if best is None else min(maxdepth, best[0]))
            if d >= 0 and (best is None or d < best[0]):
                best = (d, int(i), c)
        if best is None:
            return
        d, i, c = best
        apply_path(g, i, g.path_to(i, c, maxdepth=d), cmds)


def park(g, b, avoid, cmds, maxdepth):
    """Move cube b to the nearest empty non-target cell away from the dig site."""
    p = g.pos[b]
    g.grid[p[0], p[1], p[2]] = -1
    g.stamp += 1
    k = bfs_all(g.grid, p[0], p[1], p[2], g.stamp, g.mark, g.dist, g.par, g.parm, maxdepth,
                DIFFS, OCC, EMP, MAPPING, DISP, g.queue)
    g.grid[p[0], p[1], p[2]] = b
    cells = g.queue[:k]
    dist = g.dist[cells]
    for j in np.argsort(dist, kind="stable"):
        c = int(cells[j])
        if dist[j] == 0:
            continue
        x, y, z = c // (Y * Z), (c // Z) % Y, c % Z
        if g.ttype[x, y, z] >= 0:
            continue
        if min(np.max(np.abs(np.array([x, y, z]) - a)) for a in avoid) < PARK_AWAY:
            continue
        path = g.path_to(b, c, maxdepth=int(dist[j]))
        if path is None:
            continue
        apply_path(g, b, path, cmds)
        return True
    return False


def grow_excavation(g, h, rng, max_dig, min_size=0):
    """Return (cells in peel order) for S ∪ {h}, or None.

    Cells are added next to cells that cannot be peeled yet; with min_size the set
    keeps growing (preferring cells that touch the outside space) so that a channel
    to sealed pockets is opened as well."""
    occ = g.grid >= 0
    from scipy import ndimage
    lab, _ = ndimage.label(~occ)
    outside = ~occ & (lab == lab[0, 0, 0])
    tmask = occ.copy()
    tmask[h[0], h[1], h[2]] = True
    removed = np.zeros(SHAPE, dtype=np.bool_)
    S = [tuple(h)]
    while len(S) <= max_dig + 1:
        cells = np.array(S, dtype=np.int64)
        inR = np.zeros(SHAPE, dtype=np.bool_)
        inR[cells[:, 0], cells[:, 1], cells[:, 2]] = True
        left, order = peel_exact(cells, tmask, inR, removed, *ENTRY)
        if left == 0 and len(S) >= min_size:
            return [S[i] for i in np.argsort(order)]
        stuck = cells[order < 0] if left > 0 else cells
        cand = {}
        for u in stuck:
            for d in DIRS:
                c = tuple((u + d).tolist())
                if c in S or not occ[c]:
                    continue
                nbs = [(c[0] + d2[0], c[1] + d2[1], c[2] + d2[2]) for d2 in DIRS]
                exposure = sum(1 for q in nbs if not occ[q]) + 2 * sum(1 for q in nbs if outside[q])
                cand[c] = exposure + rng.random() * 1.5
        if not cand:
            return None
        S.append(max(cand, key=cand.get))
    return None


def try_excavate(g, h, args, rng):
    """Best excavation plan for hole h over several randomized attempts."""
    n0 = g.n_correct()
    best = None
    seen = set()
    for _ in range(args.attempts):
        order = grow_excavation(g, h, rng, args.max_dig, min_size=int(rng.integers(0, args.max_dig + 1)))
        if order is None:
            continue
        key = tuple(sorted(order))
        if key in seen:
            continue
        seen.add(key)
        s = g.clone()
        plan = []
        ok = True
        hx = tuple(h)
        # dig: peel order, skipping h (already empty)
        for c in order:
            if c == hx:
                continue
            b = int(s.grid[c])
            if b < 0:
                continue
            if s.aps()[b] or not park(s, b, [np.array(c) for c in order], plan, args.park_depth):
                ok = False
                break
        if not ok:
            continue
        # fill in reverse peel order (h and every dug cell)
        for c in reversed(order):
            if s.grid[c] >= 0:
                continue
            if not fill_cell(s, c, plan, args.maxdepth):
                ok = False
                break
        if not ok:
            continue
        fill_direct(s, plan, args.maxdepth)
        gain = s.n_correct() - n0
        if gain > 0 and (best is None or (gain, -len(plan)) > (best[0], -len(best[1]))):
            best = (gain, plan, s, len(order) - 1)
    return best


def reach_size(g, i, maxdepth=40):
    p = g.pos[i]
    g.grid[p[0], p[1], p[2]] = -1
    g.stamp += 1
    k = bfs_all(g.grid, p[0], p[1], p[2], g.stamp, g.mark, g.dist, g.par, g.parm, maxdepth,
                DIFFS, OCC, EMP, MAPPING, DISP, g.queue)
    g.grid[p[0], p[1], p[2]] = i
    return k, g.queue[:k].copy(), g.dist[g.queue[:k]].copy()


def try_unstick(g, args, rng):
    """A misplaced cube that cannot move at all is freed by moving a nearby cube b
    first; then the holes are excavated/filled and b's old cell (if it was a
    correct cell) is refilled.  Accepted only if the correct count rises."""
    n0 = g.n_correct()
    stuck = [int(i) for i in np.where(wrong_mask(g))[0] if reach_size(g, int(i), 3)[0] <= 2]
    holes = np.argwhere((g.ttype >= 0) & (g.grid < 0))
    best = None
    for w in stuck:
        pw = g.pos[w]
        sub = g.grid[pw[0] - 2:pw[0] + 3, pw[1] - 2:pw[1] + 3, pw[2] - 2:pw[2] + 3]
        is_ap = g.aps()
        blockers = [b for b in set(sub[sub >= 0].tolist()) if b != w and not is_ap[b]]
        rng.shuffle(blockers)
        for b in blockers:
            k, cells, dist = reach_size(g, b, args.park_depth)
            order = np.argsort(dist, kind="stable")[1:args.unstick_dests + 1]
            for j in order:
                s = g.clone()
                plan = []
                bcell = tuple(s.pos[b].tolist())
                path = s.path_to(b, int(cells[j]), maxdepth=int(dist[j]))
                if path is None:
                    continue
                apply_path(s, b, path, plan)
                if s.aps()[w] or reach_size(s, w, 10)[0] < 10:
                    continue
                # (no direct fills here: they would move b straight back and re-block w)
                for h in holes:
                    if s.grid[tuple(h)] >= 0:
                        continue
                    res = try_excavate(s, h, args, rng)
                    if res is not None:
                        _, p2, s2, _ = res
                        s, plan = s2, plan + p2
                if s.grid[bcell] < 0 and s.ttype[bcell] >= 0:
                    fill_cell(s, bcell, plan, args.maxdepth)
                fill_direct(s, plan, args.maxdepth)
                gain = s.n_correct() - n0
                if gain > 0 and (best is None or (gain, -len(plan)) > (best[0], -len(best[1]))):
                    best = (gain, plan, s)
            if best is not None:
                return best
    return best


def run(args):
    setup, arr = load_problem(args.problem)
    g = Grid(*arr)
    ch = np.load(ROOT / args.inp)
    end = int(np.where(ch == -1)[0][0]) // 2
    cmds = []
    for k in range(end):
        i, m = int(ch[2 * k]), int(ch[2 * k + 1])
        if g.try_move(i, m):
            cmds.append((i, m))
    rng = np.random.default_rng(args.seed)
    n = g.n
    best = (score(setup, g.n_correct(), len(cmds)), len(cmds))
    print(f"start correct={g.n_correct()}/{n} cmds={len(cmds)} score={best[0]:.6f}", flush=True)
    t0 = time.time()
    improved = True
    while improved and g.n_correct() < n and time.time() - t0 < args.time:
        improved = False
        holes = np.argwhere((g.ttype >= 0) & (g.grid < 0))
        for h in holes:
            res = try_excavate(g, h, args, rng)
            if res is None:
                print(f"  hole {tuple(h.tolist())}: no excavation plan", flush=True)
                continue
            gain, plan, s, ndig = res
            g.pos, g.grid = s.pos, s.grid
            cmds.extend(plan)
            sc = score(setup, g.n_correct(), len(cmds))
            print(f"[{time.time()-t0:6.0f}s] excavation (dug {ndig}) +{gain} in {len(plan)} moves -> "
                  f"correct={g.n_correct()}/{n} cmds={len(cmds)} score={sc:.6f}", flush=True)
            if sc > best[0]:
                best = (sc, len(cmds))
                np.save(ROOT / args.out, np.array([v for c in cmds for v in c] + [-1], dtype=np.int64))
            improved = True
            break
        if not improved and g.n_correct() < n:
            res = try_unstick(g, args, rng)
            if res is not None:
                gain, plan, s = res
                g.pos, g.grid = s.pos, s.grid
                cmds.extend(plan)
                sc = score(setup, g.n_correct(), len(cmds))
                print(f"[{time.time()-t0:6.0f}s] unstick + excavation +{gain} in {len(plan)} moves -> "
                      f"correct={g.n_correct()}/{n} cmds={len(cmds)} score={sc:.6f}", flush=True)
                if sc > best[0]:
                    best = (sc, len(cmds))
                    np.save(ROOT / args.out, np.array([v for c in cmds for v in c] + [-1], dtype=np.int64))
                improved = True
            else:
                print("  unstick: no plan", flush=True)
    out = np.array([v for c in cmds[:best[1]] for v in c] + [-1], dtype=np.int64)
    np.save(ROOT / args.out, out)
    print(f"best predicted {best[0]:.6f} cmds={best[1]}")
    if args.verify:
        print(f"OFFICIAL fitness {official_fitness(out, args.problem):.12f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", required=True, choices=["ISS", "JWST", "Enterprise"])
    ap.add_argument("--inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--max-dig", type=int, default=14)
    ap.add_argument("--attempts", type=int, default=40)
    ap.add_argument("--maxdepth", type=int, default=300)
    ap.add_argument("--park-depth", type=int, default=60)
    ap.add_argument("--time", type=float, default=1800)
    ap.add_argument("--unstick-dests", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--verify", action="store_true")
    run(ap.parse_args())
