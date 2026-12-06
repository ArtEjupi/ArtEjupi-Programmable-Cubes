"""Check that planner.sim.Grid reproduces the official movement model exactly."""
import os
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
from planner.sim import Grid, OFF  # noqa: E402
from programmable_cubes_UDP import ProgrammableCubes  # noqa: E402

D = ROOT / "data" / "enterprise"
ini = np.load(D / "Initial_Config.npy")
it = np.load(D / "Initial_Cube_Types.npy")
tgt = np.load(D / "Target_Config.npy")
tt = np.load(D / "Target_Cube_Types.npy")

rng = np.random.default_rng(0)
g = Grid(ini, it, tgt, tt)
off = ProgrammableCubes(ini.copy())
legal = 0
N = int(sys.argv[1]) if len(sys.argv) > 1 else 3000
for k in range(N):
    i = int(rng.integers(len(ini)))
    m = int(rng.integers(6))
    a = g.try_move(i, m)
    b = off.apply_single_update_step(i, m)
    legal += a
    assert bool(a) == bool(b), (k, i, m, a, b)
    assert np.array_equal(g.pos[i] - OFF, off.cube_position[i]), (k, i, m)
assert np.array_equal(g.pos - OFF, off.cube_position)
print(f"OK: {N} commands identical, {legal} legal")
