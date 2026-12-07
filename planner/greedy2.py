"""Constructive planner with fill-order feasibility (peeling) and digging.

Run:  python planner/greedy2.py --verify
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from planner.sim import Grid, OFF, SHAPE, official_fitness  # noqa: E402
from planner.peel import peel_exact, allowed_exact, DIRS, ENTRY  # noqa: E402

def _arg(name, default):
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


PROBLEM = _arg("--problem", None)
if PROBLEM is None:
    sys.exit("usage: --problem ISS|JWST|Enterprise is required")
SETUP = json.loads((ROOT / "problems" / f"{PROBLEM}.json").read_text())
D = ROOT / SETUP["path"]
CUBE_VAL = 9 * SETUP["max_cmds"] / SETUP["num_cubes"]   # moves worth one correct cube
MAXC = SETUP["max_cmds"]
OFFSET = SETUP["fitness_offset"]


def score(n_correct, n_cmds, n_total):
    s = 0.9 * n_correct / n_total + 0.1 * (1 - n_cmds / MAXC)
    return (s - OFFSET) / (1 - OFFSET)


class Planner:
    def __init__(self, args):
        self.args = args
        ini = np.load(D / "Initial_Config.npy")
        it = np.load(D / "Initial_Cube_Types.npy")
        tgt = np.load(D / "Target_Config.npy")
        tt = np.load(D / "Target_Cube_Types.npy")
        self.g = Grid(ini, it, tgt, tt)
        self.tmask = self.g.ttype >= 0
        self.dug = np.zeros(SHAPE, dtype=np.bool_)
        self.removed = np.zeros(SHAPE, dtype=np.bool_)
        self.cmds = []
        self.rng = np.random.default_rng(args.seed)
        if args.init:
            # warm start: replay the first --init-cmds commands of an earlier run
            ch = np.load(ROOT / args.init)
            end = int(np.where(ch == -1)[0][0]) // 2
            k = min(end, args.init_cmds) if args.init_cmds > 0 else end
            for j in range(k):
                i, m = int(ch[2 * j]), int(ch[2 * j + 1])
                if self.g.try_move(i, m):
                    self.cmds.append((i, m))

    # ------------------------------------------------------------ R set
    def occupant_type(self):
        g = self.g
        occ = -np.ones(SHAPE, dtype=np.int64)
        p = g.pos
        occ[p[:, 0], p[:, 1], p[:, 2]] = g.ctype
        return occ

    def R_mask(self):
        occ = self.occupant_type()
        return self.tmask & ((occ != self.g.ttype) | self.dug)

    def ensure_peelable(self):
        """Dig correct cubes until all unfilled target cells are peelable."""
        ndug = 0
        while True:
            inR = self.R_mask()
            cells = np.argwhere(inR).astype(np.int64)
            left, order = peel_exact(cells, self.tmask, inR, self.removed, *ENTRY)
            if left == 0:
                return ndug
            stuck = cells[order < 0]
            # pick the stuck cell's neighbour (a correct target cell) that is most exposed
            best, best_sc = None, -1
            for u in stuck:
                for d in DIRS:
                    c = u + d
                    if not self.tmask[c[0], c[1], c[2]] or inR[c[0], c[1], c[2]]:
                        continue
                    sc = 0
                    for d2 in DIRS:
                        q = c + d2
                        if (not self.tmask[q[0], q[1], q[2]]) or inR[q[0], q[1], q[2]]:
                            sc += 1
                    sc = sc * 10 + self.rng.random()
                    if sc > best_sc:
                        best_sc, best = sc, c
            if best is None:
                raise RuntimeError("cannot dig")
            self.dug[best[0], best[1], best[2]] = True
            ndug += 1

    # ------------------------------------------------------------ main loop
    def run(self):
        g, args = self.g, self.args
        n = g.n
        t0 = time.time()
        print(f"initial correct={g.n_correct()}", flush=True)
        best = (score(g.n_correct(), len(self.cmds), n), len(self.cmds))
        it_no = 0
        while True:
            it_no += 1
            inR = self.R_mask()
            cells = np.argwhere(inR).astype(np.int64)
            if len(cells) == 0:
                print("ALL CORRECT")
                break
            empty = g.grid[cells[:, 0], cells[:, 1], cells[:, 2]] < 0
            cand_idx = np.where(empty)[0].astype(np.int64)
            base_left, _ = peel_exact(cells, self.tmask, inR, self.removed, *ENTRY)
            ok = allowed_exact(cells, cand_idx, base_left, self.tmask, inR, self.removed, *ENTRY)

            is_ap = g.aps()
            p = g.pos
            need_move = inR[p[:, 0], p[:, 1], p[:, 2]] | ~self.tmask[p[:, 0], p[:, 1], p[:, 2]]
            movers = np.where(need_move & ~is_ap)[0]
            for mask in (ok, np.ones_like(ok)):
                hole_type = -np.ones(SHAPE, dtype=np.int64)
                hc = cells[cand_idx[mask]]
                hole_type[hc[:, 0], hc[:, 1], hc[:, 2]] = g.ttype[hc[:, 0], hc[:, 1], hc[:, 2]]
                best_d, best_i, best_c = 10 ** 9, -1, -1
                best_key = float("inf")
                saved_tt = g.ttype
                g.ttype = hole_type
                if args.noise > 0:
                    movers = self.rng.permutation(movers)
                for i in movers:
                    lim = best_key if args.noise > 0 else best_d
                    d, c = g.nearest_hole(int(i), maxdepth=int(min(args.maxdepth, lim)))
                    if d < 0:
                        continue
                    key = d + (self.rng.random() * args.noise if args.noise > 0 else 0)
                    if key < best_key:
                        best_key, best_d, best_i, best_c = key, d, int(i), c
                        if d == 1 and args.noise == 0:
                            break
                g.ttype = saved_tt
                if best_i >= 0:
                    break
            if best_i < 0:
                print(f"stuck: R={len(cells)} empty holes={len(cand_idx)} allowed={int(ok.sum())} "
                      f"need_move={int(need_move.sum())} movable={len(movers)}", flush=True)
                np.save(ROOT / "results" / "stuck_pos.npy", g.pos - OFF)
                break
            path = g.path_to(best_i, best_c, maxdepth=best_d)
            for m in path:
                assert g.try_move(best_i, m, check_conn=False)
                self.cmds.append((best_i, m))
            q = g.pos[best_i]
            self.dug[q[0], q[1], q[2]] = False
            nc = g.n_correct()
            sc = score(nc, len(self.cmds), n)
            if sc > best[0]:
                best = (sc, len(self.cmds))
            if it_no % 50 == 0:
                print(f"[{time.time()-t0:7.1f}s] it={it_no} correct={nc}/{n} R={len(cells)} "
                      f"cmds={len(self.cmds)} score={sc:.6f} d={best_d} movers={len(movers)} "
                      f"allowed={int(ok.sum())}/{len(cand_idx)}", flush=True)

        print(f"best predicted score {best[0]:.6f} at {best[1]} cmds; total cmds {len(self.cmds)}")
        chrom = np.array([v for c in self.cmds[:best[1]] for v in c] + [-1], dtype=np.int64)
        out = ROOT / args.out
        np.save(out, chrom)
        print("saved", out)
        if args.verify:
            print(f"OFFICIAL fitness {official_fitness(chrom, PROBLEM):.12f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/planner2_chromosome.npy")
    ap.add_argument("--maxdepth", type=int, default=300)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--problem", required=True, choices=["ISS", "JWST", "Enterprise"])
    ap.add_argument("--noise", type=float, default=0.0)
    ap.add_argument("--init", default="", help="chromosome to warm-start from")
    ap.add_argument("--init-cmds", type=int, default=0, help="how many of its commands to replay (0 = all)")
    ap.add_argument("--verify", action="store_true")
    Planner(ap.parse_args()).run()
