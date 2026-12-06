"""Verify the best saved solution of every problem with the official UDP.

Run from the project root:  python verify_all.py
"""
from collections import deque
from pathlib import Path
import json
import os

import numpy as np

ROOT = Path(__file__).resolve().parent
os.chdir(ROOT)
from programmable_cubes_UDP import programmable_cubes_UDP, ProgrammableCubes  # noqa: E402

for problem in ("ISS", "JWST", "Enterprise"):
    path = ROOT / "results" / "best" / f"{problem}.npy"
    if not path.exists():
        print(f"{problem:<10} no solution at {path}")
        continue
    setup = json.loads((ROOT / "problems" / f"{problem}.json").read_text())
    chromosome = np.load(path)
    udp = programmable_cubes_UDP(problem)
    fitness = float(udp.fitness(chromosome)[0])
    cubes = ProgrammableCubes(np.load(Path(setup["path"]) / "Initial_Config.npy"))
    steps = cubes.apply_chromosome(chromosome, False)
    seen, queue = {0}, deque([0])
    while queue:
        for nb in cubes.cube_neighbours[queue.popleft()]:
            if int(nb) not in seen:
                seen.add(int(nb))
                queue.append(int(nb))
    print(f"{problem:<10} fitness={fitness:.9f} commands={steps} "
          f"connected={len(seen) == setup['num_cubes']}")
