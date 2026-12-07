"""Constructive planner: repeatedly move the misplaced cube with the shortest
legal path into an empty target cell of its own type.

Run:  python analysis/greedy_v1.py [--out results/planner_chromosome.npy]
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from planner.sim import Grid, OFF, official_fitness  # noqa: E402

D = ROOT / "data" / "Enterprise"
SETUP = json.loads((ROOT / "problems" / "Enterprise.json").read_text())
MAXC = SETUP["max_cmds"]
OFFSET = SETUP["fitness_offset"]


def score(n_correct, n_cmds, n_total):
    s = 0.9 * n_correct / n_total + 0.1 * (1 - n_cmds / MAXC)
    return (s - OFFSET) / (1 - OFFSET)


def diagnose(g, correct, is_ap):
    from collections import Counter
    from scipy import ndimage
    p = g.pos
    tt_at = g.ttype[p[:, 0], p[:, 1], p[:, 2]]
    wrong = np.where(~correct)[0]
    print("wrong by type:", Counter(g.ctype[wrong].tolist()))
    print("wrong sitting in target cell of other type:", int((tt_at[wrong] >= 0).sum()),
          " outside target:", int((tt_at[wrong] < 0).sum()), " of which AP:", int(is_ap[wrong].sum()))
    holes = (g.ttype >= 0) & (g.grid < 0)
    print("empty holes by type:", Counter(g.ttype[holes].tolist()))
    # exterior empty region
    empty = g.grid < 0
    lab, _ = ndimage.label(empty)
    ext = lab == lab[0, 0, 0]
    hx = np.argwhere(holes)
    enclosed = [h for h in hx if not ext[h[0], h[1], h[2]]]
    print("empty holes:", len(hx), " enclosed (no empty path to outside):", len(enclosed))
    # holes with at least one exterior empty neighbour
    surf = 0
    for h in hx:
        for d in ((1,0,0),(-1,0,0),(0,1,0),(0,-1,0),(0,0,1),(0,0,-1)):
            q = h + d
            if ext[q[0], q[1], q[2]]:
                surf += 1
                break
    print("holes touching exterior space:", surf)
    zs = Counter((hx[:, 2] - 12).tolist())
    print("hole z-levels:", sorted(zs.items()))
    wz = Counter((p[wrong, 2] - 12).tolist())
    print("wrong-cube z-levels:", sorted(wz.items()))


def run(args):
    ini = np.load(D / "Initial_Config.npy")
    it = np.load(D / "Initial_Cube_Types.npy")
    tgt = np.load(D / "Target_Config.npy")
    tt = np.load(D / "Target_Cube_Types.npy")
    g = Grid(ini, it, tgt, tt)
    n = g.n
    cmds = []
    best = (score(g.n_correct(), 0, n), 0)
    t0 = time.time()
    it_no = 0
    while True:
        it_no += 1
        is_ap = g.aps()
        p = g.pos
        correct = g.ttype[p[:, 0], p[:, 1], p[:, 2]] == g.ctype
        cand = np.where(~correct & ~is_ap)[0]
        best_d, best_i, best_c = 10 ** 9, -1, -1
        for i in cand:
            d, c = g.nearest_hole(int(i), maxdepth=min(args.maxdepth, best_d))
            if 0 <= d < best_d:
                best_d, best_i, best_c = d, int(i), c
                if d == 1:
                    break
        if best_i < 0:
            print(f"stuck: no reachable hole (wrong={int((~correct).sum())}, movable={len(cand)})")
            np.save(ROOT / "results" / "stuck_pos.npy", g.pos - OFF)
            diagnose(g, correct, is_ap)
            break
        path = g.path_to(best_i, best_c, maxdepth=best_d)
        assert path is not None and len(path) == best_d
        for m in path:
            ok = g.try_move(best_i, m, check_conn=False)
            assert ok
            cmds.append((best_i, m))
        assert g.correct(best_i)
        nc = g.n_correct()
        sc = score(nc, len(cmds), n)
        if sc > best[0]:
            best = (sc, len(cmds))
        if it_no % 50 == 0:
            print(f"[{time.time()-t0:7.1f}s] it={it_no} correct={nc}/{n} cmds={len(cmds)} "
                  f"score={sc:.6f} last_d={best_d} cand={len(cand)}", flush=True)
        if nc == n:
            print("ALL CORRECT")
            break

    print(f"best predicted score {best[0]:.6f} at {best[1]} cmds; total cmds {len(cmds)}")
    chrom = np.array([v for c in cmds[:best[1]] for v in c] + [-1], dtype=np.int64)
    out = ROOT / args.out
    np.save(out, chrom)
    print("saved", out)
    if args.verify:
        f = official_fitness(chrom, "Enterprise")
        print(f"OFFICIAL fitness {f:.12f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/planner_chromosome.npy")
    ap.add_argument("--maxdepth", type=int, default=200)
    ap.add_argument("--verify", action="store_true")
    run(ap.parse_args())
