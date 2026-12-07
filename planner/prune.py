"""Shorten a chromosome: delete single commands / same-cube pairs whenever the
final number of correctly placed cubes does not drop.

Run: python planner/prune.py --problem ISS --inp results/ISS_endgame.npy --out results/ISS_pruned.npy --verify
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from planner.sim import Grid, OFF, official_fitness  # noqa: E402


def load(problem):
    setup = json.loads((ROOT / "problems" / f"{problem}.json").read_text())
    d = ROOT / setup["path"]
    arr = [np.load(d / f"{n}.npy") for n in ("Initial_Config", "Initial_Cube_Types",
                                              "Target_Config", "Target_Cube_Types")]
    return setup, arr


class Replayer:
    """Replays command lists with periodic snapshots of positions."""

    def __init__(self, arr, every=20):
        self.base = Grid(*arr)
        self.every = every

    def set_state(self, g, pos):
        g.grid[g.pos[:, 0], g.pos[:, 1], g.pos[:, 2]] = -1
        g.pos[:] = pos
        g.grid[pos[:, 0], pos[:, 1], pos[:, 2]] = np.arange(len(pos))

    def snapshots(self, cmds):
        g = self.base
        self.set_state(g, self.init_pos)
        snaps = {0: g.pos.copy()}
        for k, (i, m) in enumerate(cmds):
            g.try_move(i, m)
            if (k + 1) % self.every == 0:
                snaps[k + 1] = g.pos.copy()
        return snaps, g.n_correct()

    def final_correct(self, cmds, start, snaps, bound=None):
        """Replay cmds[start:] from the snapshot at/before start."""
        g = self.base
        s = (start // self.every) * self.every
        self.set_state(g, snaps[s])
        for k in range(s, len(cmds)):
            i, m = cmds[k]
            g.try_move(i, m)
        return g.n_correct()


def run(args):
    setup, arr = load(args.problem)
    chrom = np.load(ROOT / args.inp)
    end = int(np.where(chrom == -1)[0][0])
    cmds = [(int(chrom[2 * k]), int(chrom[2 * k + 1])) for k in range(end // 2)]
    rp = Replayer(arr)
    rp.init_pos = rp.base.pos.copy()
    snaps, target_nc = rp.snapshots(cmds)
    print(f"start: cmds={len(cmds)} correct={target_nc}", flush=True)
    t0 = time.time()
    improved = True
    while improved and time.time() - t0 < args.time:
        improved = False
        # pass 1: single deletions (from the end, so snapshots before k stay valid)
        k = len(cmds) - 1
        while k >= 0 and time.time() - t0 < args.time:
            trial = cmds[:k] + cmds[k + 1:]
            if rp.final_correct(trial, k, snaps) >= target_nc:
                cmds = trial
                improved = True
            k -= 1
        snaps, nc = rp.snapshots(cmds)
        assert nc >= target_nc
        print(f"[{time.time()-t0:6.0f}s] after single pass: cmds={len(cmds)}", flush=True)
        # pass 2: same-cube pair deletions within a window
        k = len(cmds) - 1
        while k >= 1 and time.time() - t0 < args.time:
            done = False
            for j in range(k - 1, max(-1, k - args.window), -1):
                if cmds[j][0] != cmds[k][0]:
                    continue
                trial = cmds[:j] + cmds[j + 1:k] + cmds[k + 1:]
                if rp.final_correct(trial, j, snaps) >= target_nc:
                    cmds = trial
                    improved = done = True
                    snaps, _ = rp.snapshots(cmds)
                    break
            k -= 2 if done else 1
            k = min(k, len(cmds) - 1)
        snaps, nc = rp.snapshots(cmds)
        assert nc >= target_nc
        print(f"[{time.time()-t0:6.0f}s] after pair pass: cmds={len(cmds)}", flush=True)
        out = np.array([v for c in cmds for v in c] + [-1], dtype=np.int64)
        np.save(ROOT / args.out, out)
    out = np.array([v for c in cmds for v in c] + [-1], dtype=np.int64)
    np.save(ROOT / args.out, out)
    print(f"final cmds={len(cmds)} correct={target_nc}")
    if args.verify:
        print(f"OFFICIAL fitness {official_fitness(out, args.problem):.12f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--problem", required=True, choices=["ISS", "JWST", "Enterprise"])
    ap.add_argument("--inp", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--window", type=int, default=30)
    ap.add_argument("--time", type=float, default=1800)
    ap.add_argument("--verify", action="store_true")
    run(ap.parse_args())
