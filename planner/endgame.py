"""End-game solver: continue a chromosome by direct fills, relays and digs.

Each accepted plan strictly increases the number of correctly placed cubes.
  direct : a misplaced cube walks into an empty hole of its type
  dig    : a blocking cube b (any, non-articulation) is parked elsewhere or
           relayed into a hole of its type; afterwards a misplaced cube fills
           the target hole and (if b left a target cell) the dug cell is
           refilled.  Accepted only if correct count rises.

Run: python planner/endgame.py --inp results/planner3_chromosome.npy --verify
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from planner.sim import Grid, OFF, SHAPE, bfs_all, DIFFS, OCC, EMP, MAPPING, DISP, official_fitness  # noqa

def _arg(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


PROBLEM = _arg("--problem", None)
if PROBLEM is None:
    sys.exit("usage: --problem ISS|JWST|Enterprise is required")
SETUP = json.loads((ROOT / "problems" / f"{PROBLEM}.json").read_text())
D = ROOT / SETUP["path"]
CUBE_VAL = 9 * SETUP["max_cmds"] / SETUP["num_cubes"]   # moves worth one correct cube
MAXC, OFFSET = SETUP["max_cmds"], SETUP["fitness_offset"]
Y, Z = SHAPE[1], SHAPE[2]


def score(nc, ncmd, n):
    return ((0.9 * nc / n + 0.1 * (1 - ncmd / MAXC)) - OFFSET) / (1 - OFFSET)


def cell_xyz(c):
    return c // (Y * Z), (c // Z) % Y, c % Z


def wrong_mask(g):
    p = g.pos
    return g.ttype[p[:, 0], p[:, 1], p[:, 2]] != g.ctype


def apply_path(g, i, path, cmds):
    for m in path:
        assert g.try_move(i, m, check_conn=False)
        cmds.append((i, m))


def best_direct(g, maxdepth, only_type=None, exclude=()):
    """Shortest direct fill: returns (d, cube, cell) or None."""
    is_ap = g.aps()
    movers = np.where(wrong_mask(g) & ~is_ap)[0]
    best = None
    for i in movers:
        if i in exclude or (only_type is not None and g.ctype[i] != only_type):
            continue
        d, c = g.nearest_hole(int(i), maxdepth=maxdepth if best is None else min(maxdepth, best[0]))
        if d >= 0 and (best is None or d < best[0]):
            best = (d, int(i), c)
    return best


def fill_all_direct(g, cmds, maxdepth):
    """Greedy direct fills until none possible. Returns number of fills."""
    k = 0
    while True:
        b = best_direct(g, maxdepth)
        if b is None:
            return k
        d, i, c = b
        apply_path(g, i, g.path_to(i, c, maxdepth=d), cmds)
        k += 1


def reach_cells(g, i, maxdepth=60):
    p = g.pos[i]
    g.grid[p[0], p[1], p[2]] = -1
    g.stamp += 1
    k = bfs_all(g.grid, p[0], p[1], p[2], g.stamp, g.mark, g.dist, g.par, g.parm, maxdepth,
                DIFFS, OCC, EMP, MAPPING, DISP, g.queue)
    g.grid[p[0], p[1], p[2]] = i
    cells = g.queue[:k].copy()
    dist = g.dist[cells].copy()
    return cells, dist


def try_dig_plans(g, args, rng):
    """Search one-blocker dig plans. Returns (gain, cmds, new_grid) of best plan or None."""
    n0 = g.n_correct()
    holes = np.argwhere((g.ttype >= 0) & (g.grid < 0))
    is_ap = g.aps()
    blockers = set()
    for h in holes:
        x0, y0, z0 = h
        sub = g.grid[x0 - 2:x0 + 3, y0 - 2:y0 + 3, z0 - 2:z0 + 3]
        for b in sub[sub >= 0].tolist():
            if not is_ap[b]:
                blockers.add(b)
    blockers = list(blockers)
    rng.shuffle(blockers)
    best = None
    t0 = time.time()
    for b in blockers:
        if time.time() - t0 > args.dig_time:
            break
        cells, dist = reach_cells(g, b, maxdepth=args.park_depth)
        if len(cells) <= 1:
            continue
        cx, cy, cz = cell_xyz(cells)
        tt = g.ttype[cx, cy, cz]
        # destinations: own-type holes (relay) + a few non-target parking cells
        own = np.where((tt == g.ctype[b]) & (dist > 0))[0]
        park = np.where((tt < 0) & (dist >= 1))[0]
        if len(park) > args.n_park:
            park = park[np.sort(rng.choice(len(park), args.n_park, replace=False))]
        dests = list(own[:3]) + list(park)
        for di in dests:
            dest = int(cells[di])
            h = g.clone()
            plan = []
            path = h.path_to(b, dest, maxdepth=int(dist[di]))
            if path is None:
                continue
            apply_path(h, b, path, plan)
            # greedy direct fills after the dig
            fill_all_direct(h, plan, args.maxdepth)
            gain = h.n_correct() - n0
            if gain > 0:
                val = gain * CUBE_VAL - len(plan)
                if best is None or val > best[0]:
                    best = (val, gain, plan, h)
        if best is not None and args.first:
            break
    return best


def dig_options(g, b, rng, args):
    """Candidate destination cells for blocker b: own holes + parking cells."""
    cells, dist = reach_cells(g, b, maxdepth=args.park_depth)
    if len(cells) <= 1:
        return []
    cx, cy, cz = cell_xyz(cells)
    tt = g.ttype[cx, cy, cz]
    own = np.where((tt == g.ctype[b]) & (dist > 0))[0]
    park = np.where((tt < 0) & (dist >= 1))[0]
    if len(park) > args.n_park:
        park = park[np.sort(rng.choice(len(park), args.n_park, replace=False))]
    return [(int(cells[i]), int(dist[i])) for i in list(own[:3]) + list(park)]


def n_wrong_ap(g):
    return int((wrong_mask(g) & g.aps()).sum())


def try_release(g, args, rng):
    """Move a misplaced leaf cube (non-articulation) hanging off misplaced
    articulation cubes, so that those 'bridges' become movable.  Accepted if the
    correct count rises, or stays equal while the number of misplaced
    articulation cubes falls."""
    n0, a0 = g.n_correct(), n_wrong_ap(g)
    if a0 == 0:
        return None
    is_ap = g.aps()
    wrong = wrong_mask(g)
    leaves = [int(i) for i in np.where(wrong & ~is_ap)[0]]
    rng.shuffle(leaves)
    best = None
    t0 = time.time()
    for w in leaves:
        if time.time() - t0 > args.dig_time:
            break
        for dest, d in dig_options(g, w, rng, args):
            s = g.clone()
            plan = []
            path = s.path_to(w, dest, maxdepth=d)
            if path is None:
                continue
            apply_path(s, w, path, plan)
            fill_all_direct(s, plan, args.maxdepth)
            gain, a1 = s.n_correct() - n0, n_wrong_ap(s)
            if gain > 0 or (gain == 0 and a1 < a0):
                val = gain * CUBE_VAL + (a0 - a1) * 50 - len(plan)
                if best is None or val > best[0]:
                    best = (val, gain, plan, s)
    return best


def try_pair_digs(g, args, rng):
    """Two consecutive digs around one hole, then direct fills."""
    n0 = g.n_correct()
    holes = np.argwhere((g.ttype >= 0) & (g.grid < 0))
    rng.shuffle(holes)
    best = None
    t0 = time.time()
    for hcell in holes:
        if time.time() - t0 > args.pair_time:
            break
        x0, y0, z0 = hcell
        def near_blockers(s):
            ap = s.aps()
            sub = s.grid[x0 - 2:x0 + 3, y0 - 2:y0 + 3, z0 - 2:z0 + 3]
            return [b for b in set(sub[sub >= 0].tolist()) if not ap[b]]
        for b1 in near_blockers(g):
            for dest1, d1 in dig_options(g, b1, rng, args):
                s1 = g.clone()
                plan1 = []
                p1 = s1.path_to(b1, dest1, maxdepth=d1)
                if p1 is None:
                    continue
                apply_path(s1, b1, p1, plan1)
                for b2 in near_blockers(s1):
                    if b2 == b1:
                        continue
                    for dest2, d2 in dig_options(s1, b2, rng, args):
                        s2 = s1.clone()
                        plan = list(plan1)
                        p2 = s2.path_to(b2, dest2, maxdepth=d2)
                        if p2 is None:
                            continue
                        apply_path(s2, b2, p2, plan)
                        fill_all_direct(s2, plan, args.maxdepth)
                        gain = s2.n_correct() - n0
                        if gain > 0:
                            val = gain * CUBE_VAL - len(plan)
                            if best is None or val > best[0]:
                                best = (val, gain, plan, s2)
        if best is not None:
            return best
    return best


def run(args):
    ini = np.load(D / "Initial_Config.npy")
    g = Grid(ini, np.load(D / "Initial_Cube_Types.npy"), np.load(D / "Target_Config.npy"),
             np.load(D / "Target_Cube_Types.npy"))
    chrom = np.load(ROOT / args.inp)
    end = int(np.where(chrom == -1)[0][0])
    cmds = []
    for k in range(end // 2):
        i, m = int(chrom[2 * k]), int(chrom[2 * k + 1])
        if g.try_move(i, m):
            cmds.append((i, m))
    n = g.n
    rng = np.random.default_rng(args.seed)
    print(f"start correct={g.n_correct()} cmds={len(cmds)} score={score(g.n_correct(), len(cmds), n):.6f}", flush=True)
    best = (score(g.n_correct(), len(cmds), n), len(cmds))
    np.save(ROOT / args.out, np.array([v for c in cmds for v in c] + [-1], dtype=np.int64))
    t0 = time.time()
    while True:
        k = fill_all_direct(g, cmds, args.maxdepth)
        if k:
            print(f"  direct fills: {k}", flush=True)
        res = try_dig_plans(g, args, rng)
        if res is None and args.release:
            res = try_release(g, args, rng)
            if res is not None:
                print(f"  release step (wrong AP {n_wrong_ap(g)} -> {n_wrong_ap(res[3])})", flush=True)
        if res is None and args.pair:
            print("  single digs exhausted, trying pair digs", flush=True)
            res = try_pair_digs(g, args, rng)
        if res is None:
            print("no dig plan found")
            break
        val, gain, plan, h = res
        g.pos, g.grid = h.pos, h.grid
        cmds.extend(plan)
        nc = g.n_correct()
        sc = score(nc, len(cmds), n)
        if sc > best[0]:
            best = (sc, len(cmds))
            out = np.array([v for c in cmds for v in c] + [-1], dtype=np.int64)
            np.save(ROOT / args.out, out)
        print(f"[{time.time()-t0:6.0f}s] dig plan +{gain} ({len(plan)} moves) -> correct={nc}/{n} "
              f"cmds={len(cmds)} score={sc:.6f}", flush=True)
        if nc == n:
            break
    print(f"best predicted {best[0]:.6f} cmds={best[1]}")
    if args.verify:
        out = np.load(ROOT / args.out)
        print(f"OFFICIAL fitness {official_fitness(out, PROBLEM):.12f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--inp", default="results/planner3_chromosome.npy")
    ap.add_argument("--out", default="results/endgame_chromosome.npy")
    ap.add_argument("--maxdepth", type=int, default=300)
    ap.add_argument("--park-depth", type=int, default=40)
    ap.add_argument("--n-park", type=int, default=6)
    ap.add_argument("--dig-time", type=float, default=120)
    ap.add_argument("--first", action="store_true")
    ap.add_argument("--pair", action="store_true")
    ap.add_argument("--release", action="store_true")
    ap.add_argument("--pair-time", type=float, default=1200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--problem", required=True, choices=["ISS", "JWST", "Enterprise"])
    ap.add_argument("--verify", action="store_true")
    run(ap.parse_args())
