"""Create ESA Optimize submission files for results/best/*.npy.

The platform expects the full-length decision vector (2*max_cmds + 1 entries,
bounds [-1, 0]*max_cmds + [-1] .. [n-1, 5]*max_cmds + [-1]); everything after
the first -1 is ignored, so the solution is padded with [-1, 0] pairs.
Each padded vector is re-checked with the official UDP before writing.

Run from the project root:  python scripts/make_submissions.py
"""
import json
import sys
import os
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
from programmable_cubes_UDP import programmable_cubes_UDP  # noqa: E402
from submission_helper import create_submission  # noqa: E402

out_dir = ROOT / "submissions"
out_dir.mkdir(exist_ok=True)
for problem in ("ISS", "JWST", "Enterprise"):
    setup = json.loads((ROOT / "problems" / f"{problem}.json").read_text())
    sol = np.load(ROOT / "results" / "best" / f"{problem}.npy").astype(np.int64)
    end = int(np.where(sol == -1)[0][0])
    full = np.array([-1, 0] * setup["max_cmds"] + [-1], dtype=np.int64)
    full[:end] = sol[:end]
    lb, ub = programmable_cubes_UDP(problem).get_bounds()
    assert len(full) == len(lb) and np.all(full >= lb) and np.all(full <= ub)
    udp = programmable_cubes_UDP(problem)
    f_short, f_full = float(udp.fitness(sol)[0]), float(udp.fitness(full)[0])
    assert f_short == f_full, (f_short, f_full)
    fn = out_dir / f"{problem.lower()}_submission.json"
    create_submission("spoc-3-programmable-cubes", problem.lower(), full, str(fn),
                      f"{problem} constructive planner", f"{end // 2} commands, fitness {f_full:.9f}")
    print(f"{problem:<10} len={len(full)} commands={end // 2} fitness={f_full:.9f} -> {fn.name}")
