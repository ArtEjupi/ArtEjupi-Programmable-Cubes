"""Continue Enterprise refinement using target-aware cube selection.

Run from the project root:
    python optimize_advanced.py --steps 180 --seed 20261231

Every new best chromosome is saved immediately. The official verifier remains
verify_official.py; no leaderboard submission is performed by this script.
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from src.esa_movement import ProgrammableCubes
from src.optimizer import GeneticOptimizer
from src.fitness import calculate_cube_fraction, fitness_function


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=180)
    parser.add_argument("--seed", type=int, default=20261231)
    parser.add_argument("--trials", type=int, default=6)
    parser.add_argument("--elite-fraction", type=float, default=0.20)
    parser.add_argument("--elite-probability", type=float, default=0.95)
    args = parser.parse_args()

    if args.steps < 1 or args.trials < 1:
        parser.error("steps and trials must be positive")
    if not 0 < args.elite_fraction <= 1:
        parser.error("elite-fraction must be in (0, 1]")
    if not 0 <= args.elite_probability <= 1:
        parser.error("elite-probability must be in [0, 1]")

    root = Path(__file__).resolve().parent
    data = root / ".." / "data" / "Enterprise"
    results = root / "results"
    settings = json.loads((root / ".." / "problems" / "Enterprise.json").read_text(encoding="utf-8"))

    initial = np.load(data / "Initial_Config.npy")
    initial_types = np.load(data / "Initial_Cube_Types.npy")
    target = np.load(data / "Target_Config.npy")
    target_types = np.load(data / "Target_Cube_Types.npy")
    target_sets = [
        {tuple(map(int, p)) for p in target[target_types == t]}
        for t in range(settings["num_cube_types"])
    ]

    helper = GeneticOptimizer(
        initial, initial_types, target, target_types,
        settings["fitness_offset"], settings["num_cube_types"],
        settings["max_cmds"], chromosome_length=100,
    )
    helper.candidate_trials = args.trials

    def fraction(system):
        return calculate_cube_fraction(
            system.cube_position, initial_types, target, target_types,
            settings["num_cube_types"],
        )

    def score(system, command_count):
        return fitness_function(
            system, command_count / settings["max_cmds"],
            settings["fitness_offset"], settings["num_cube_types"],
            initial_types, target_types, target,
        )

    best_path = results / "best_chromosome.npy"
    best_chromosome = np.load(best_path).astype(np.int64)
    system = ProgrammableCubes(initial.copy())
    system.apply_chromosome(best_chromosome)
    best_fitness = score(system, (len(best_chromosome) - 1) // 2)

    rng = np.random.default_rng(args.seed)
    start = time.time()
    print(
        f"START match={fraction(system)*100:.4f}% "
        f"fitness={best_fitness:.12f} "
        f"commands={(len(best_chromosome)-1)//2}", flush=True,
    )

    commands = best_chromosome[:-1].tolist()
    current_fraction = fraction(system)

    for step in range(args.steps):
        misplaced = []
        distances = []
        for cube_id in range(len(initial)):
            cube_type = int(initial_types[cube_id])
            if tuple(map(int, system.cube_position[cube_id])) not in target_sets[cube_type]:
                misplaced.append(cube_id)
                distances.append(helper.get_distance_to_target(cube_id, system.cube_position[cube_id]))

        if misplaced:
            elite_count = max(1, int(len(misplaced) * args.elite_fraction))
            elite = np.asarray(misplaced)[np.argsort(distances)[:elite_count]]
        else:
            elite = np.arange(len(initial))

        candidate_best = None
        move_best = None
        delta_best = -float("inf")

        for _ in range(args.trials):
            if len(elite) and rng.random() < args.elite_probability:
                cube_id = int(rng.choice(elite))
            else:
                cube_id = int(rng.integers(0, len(initial)))
            move_id = int(rng.integers(0, 6))

            old_distance = helper.get_distance_to_target(cube_id, system.cube_position[cube_id])
            trial = helper.clone_system(system)
            if trial.apply_single_update_step(cube_id, move_id) != 1:
                continue

            new_fraction = fraction(trial)
            new_distance = helper.get_distance_to_target(cube_id, trial.cube_position[cube_id])
            delta = new_fraction - current_fraction + 0.0001 * (old_distance - new_distance)
            if delta > delta_best:
                delta_best = delta
                candidate_best = trial
                move_best = (cube_id, move_id)

        if candidate_best is None:
            continue

        temperature = 0.0004 * (1 - step / args.steps) + 0.00003
        accept = delta_best >= 0 or rng.random() < np.exp(max(-50, delta_best / temperature))
        if not accept:
            continue

        system = candidate_best
        commands.extend(move_best)
        current_fraction = fraction(system)
        current_fitness = score(system, len(commands) // 2)

        if current_fitness > best_fitness + 1e-15:
            best_fitness = current_fitness
            best_chromosome = np.asarray(commands + [-1], dtype=np.int64)
            np.save(best_path, best_chromosome)
            (results / "best_fitness.txt").write_text(f"{best_fitness:.16f}\n", encoding="utf-8")
            print(
                f"NEW BEST step={step+1} match={current_fraction*100:.4f}% "
                f"fitness={best_fitness:.12f} commands={len(commands)//2} "
                f"elapsed={time.time()-start:.1f}s", flush=True,
            )

    print(
        f"FINISHED best={best_fitness:.12f} "
        f"elapsed={time.time()-start:.1f}s", flush=True,
    )
    print("Run python verify_official.py to verify the saved chromosome.", flush=True)


if __name__ == "__main__":
    main()
