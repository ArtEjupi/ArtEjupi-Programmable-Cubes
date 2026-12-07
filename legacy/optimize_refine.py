"""
Continue improving the saved Enterprise chromosome with the official cube
movement model. Run from the project root with the project's Python venv.
"""
import json
from pathlib import Path

import numpy as np

from src.esa_movement import ProgrammableCubes
from src.optimizer import GeneticOptimizer
from src.fitness import calculate_cube_fraction, fitness_function

ROOT = Path(__file__).resolve().parent
DATA = ROOT / ".." / "data" / "Enterprise"
RESULTS = ROOT / "results"
SETTINGS = json.loads((ROOT / ".." / "problems" / "Enterprise.json").read_text(encoding="utf-8"))

initial = np.load(DATA / "Initial_Config.npy")
initial_types = np.load(DATA / "Initial_Cube_Types.npy")
target = np.load(DATA / "Target_Config.npy")
target_types = np.load(DATA / "Target_Cube_Types.npy")

helper = GeneticOptimizer(
    initial, initial_types, target, target_types,
    SETTINGS["fitness_offset"], SETTINGS["num_cube_types"],
    SETTINGS["max_cmds"], chromosome_length=100
)
helper.candidate_trials = 20

def cube_fraction(system):
    return calculate_cube_fraction(
        system.cube_position, initial_types, target, target_types,
        SETTINGS["num_cube_types"]
    )

def score(system, commands):
    return fitness_function(
        system, commands / SETTINGS["max_cmds"],
        SETTINGS["fitness_offset"], SETTINGS["num_cube_types"],
        initial_types, target_types, target
    )

np.random.seed(20261205)
rounds = 5
steps_per_round = 100

for round_number in range(rounds):
    best_chromosome = np.load(RESULTS / "best_chromosome.npy").astype(np.int64)
    system = ProgrammableCubes(initial.copy())
    system.apply_chromosome(best_chromosome)
    commands = best_chromosome[:-1].tolist()
    current_fraction = cube_fraction(system)
    best_fitness = score(system, len(commands) // 2)

    print(f"\nROUND {round_number + 1}: start {current_fraction * 100:.4f}% | fitness {best_fitness:.8f}")

    for step in range(steps_per_round):
        best_candidate = None
        best_move = None
        best_delta = -float("inf")

        for _ in range(helper.candidate_trials):
            cube_id = int(np.random.randint(0, len(initial)))
            move_id = int(np.random.randint(0, 6))
            old_distance = helper.get_distance_to_target(
                cube_id, system.cube_position[cube_id]
            )
            trial = helper.clone_system(system)
            if trial.apply_single_update_step(cube_id, move_id) != 1:
                continue

            new_fraction = cube_fraction(trial)
            new_distance = helper.get_distance_to_target(
                cube_id, trial.cube_position[cube_id]
            )
            delta = (
                new_fraction - current_fraction
                + 0.0001 * (old_distance - new_distance)
            )
            if delta > best_delta:
                best_delta = delta
                best_candidate = trial
                best_move = (cube_id, move_id)

        if best_candidate is None:
            continue

        temperature = 0.00028 * (1 - step / steps_per_round) + 0.000025
        accept = best_delta >= 0
        if not accept:
            accept = np.random.random() < np.exp(max(-50, best_delta / temperature))

        if accept:
            system = best_candidate
            commands.extend(best_move)
            current_fraction = cube_fraction(system)
            current_fitness = score(system, len(commands) // 2)

            if current_fitness > best_fitness:
                best_fitness = current_fitness
                best_chromosome = np.array(commands + [-1], dtype=np.int64)
                np.save(RESULTS / "best_chromosome.npy", best_chromosome)
                (RESULTS / "best_fitness.txt").write_text(
                    f"{best_fitness:.16f}\n", encoding="utf-8"
                )
                print(
                    f"NEW BEST: {current_fraction * 100:.4f}% | "
                    f"fitness {best_fitness:.8f} | commands {len(commands) // 2}"
                )

print("\nRefinement finished. Run verify_official.py to verify the saved result.")
