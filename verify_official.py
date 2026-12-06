import json
from collections import deque
from pathlib import Path

import numpy as np
from programmable_cubes_UDP import programmable_cubes_UDP

ROOT = Path(__file__).resolve().parent
with open(ROOT / "problems" / "Enterprise.json", encoding="utf-8") as f:
    setup = json.load(f)

chromosome = np.load(ROOT / "results" / "best_chromosome.npy")
udp = programmable_cubes_UDP("Enterprise")
negative_score = udp.fitness(chromosome)[0]
score = -float(negative_score)

# Run the official movement model to obtain the final configuration.
initial = np.load(ROOT / setup["path"] / "Initial_Config.npy")
from programmable_cubes_UDP import ProgrammableCubes
ensemble = ProgrammableCubes(initial)
steps = ensemble.apply_chromosome(chromosome, verbose=False)

# Independently verify that all cubes remain connected.
neighbours = ensemble.cube_neighbours
visited = {0}
queue = deque([0])
while queue:
    current = queue.popleft()
    for neighbour in neighbours[current]:
        neighbour = int(neighbour)
        if neighbour not in visited:
            visited.add(neighbour)
            queue.append(neighbour)

print("OFFICIAL ESA ENTERPRISE VERIFICATION")
print("Leaderboard objective (UDP fitness):", f"{-score:.12f}")
print("Normalized score:", f"{score:.12f}")
print("Commands:", steps)
print("Connected:", len(visited) == len(initial))
print("Reachable cubes:", f"{len(visited)}/{len(initial)}")
