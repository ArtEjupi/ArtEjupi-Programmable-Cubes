from collections import deque
import json
from pathlib import Path

import numpy as np
from programmable_cubes_UDP import programmable_cubes_UDP, ProgrammableCubes

ROOT = Path(__file__).resolve().parent

def main():
    with open(ROOT / "problems" / "Enterprise.json", encoding="utf-8") as f:
        setup = json.load(f)

    chromosome = np.load(ROOT / "results" / "best_chromosome.npy")
    udp = programmable_cubes_UDP("Enterprise")
    score = -float(udp.fitness(chromosome)[0])

    initial = np.load(ROOT / setup["path"] / "Initial_Config.npy")
    ensemble = ProgrammableCubes(initial)
    steps = ensemble.apply_chromosome(chromosome, verbose=False)

    visited = {0}
    queue = deque([0])
    while queue:
        current = queue.popleft()
        for neighbour in ensemble.cube_neighbours[current]:
            neighbour = int(neighbour)
            if neighbour not in visited:
                visited.add(neighbour)
                queue.append(neighbour)

    print("PROGRAMMABLE CUBES - ESA ENTERPRISE")
    print("===================================")
    print(f"Leaderboard objective (UDP fitness): {-score:.12f}")
    print(f"Normalized score: {score:.12f}")
    print(f"Cube match: {score_to_match(ensemble, setup):.4f}%")
    print(f"Commands: {steps}")
    print(f"Connected: {len(visited) == len(initial)}")
    print(f"Reachable cubes: {len(visited)}/{len(initial)}")

def score_to_match(ensemble, setup):
    target = np.load(ROOT / setup["path"] / "Target_Config.npy")
    initial_types = np.load(ROOT / setup["path"] / "Initial_Cube_Types.npy")
    target_types = np.load(ROOT / setup["path"] / "Target_Cube_Types.npy")
    matched = 0
    for cube_type in range(setup["num_cube_types"]):
        targets = target[target_types == cube_type].tolist()
        current = ensemble.cube_position[initial_types == cube_type].tolist()
        matched += sum(position in current for position in targets)
    return 100 * matched / len(ensemble.cube_position)

if __name__ == "__main__":
    main()
