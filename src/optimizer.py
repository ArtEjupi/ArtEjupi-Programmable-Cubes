
import numpy as np
from numba.typed import List

from src.esa_movement import ProgrammableCubes
from src.fitness import (
    fitness_function,
    calculate_cube_fraction
)


class GeneticOptimizer:

    def __init__(
        self,
        initial_config,
        initial_types,
        target_config,
        target_types,
        fitness_offset,
        num_cube_types,
        max_cmds,
        population_size=10,
        chromosome_length=20,
        generations=10,
        mutation_rate=0.1
    ):

        self.initial_config = np.array(initial_config)
        self.initial_types = np.array(initial_types)
        self.target_config = np.array(target_config)
        self.target_types = np.array(target_types)

        self.fitness_offset = fitness_offset
        self.num_cube_types = num_cube_types
        self.max_cmds = max_cmds

        self.population_size = population_size
        self.chromosome_length = min(
            chromosome_length,
            max_cmds
        )

        self.generations = generations
        self.mutation_rate = mutation_rate

        self.candidate_trials = 40

        self.best_chromosome = np.array(
            [-1],
            dtype=np.int64
        )

        self.best_fitness = -float("inf")

    def clone_system(self, system):

        new_system = object.__new__(ProgrammableCubes)

        new_system.moveset = system.moveset

        new_system.cube_position = (
            system.cube_position.copy()
        )

        new_system.cube_surroundings = List()

        for neighbours in system.cube_surroundings:
            new_system.cube_surroundings.append(
                neighbours.copy()
            )

        new_system.cube_neighbours = List()

        for neighbours in system.cube_neighbours:
            new_system.cube_neighbours.append(
                neighbours.copy()
            )

        return new_system

    def get_cube_fraction(self, system):

        return calculate_cube_fraction(
            system.cube_position,
            self.initial_types,
            self.target_config,
            self.target_types,
            self.num_cube_types
        )

    def get_distance_to_target(self, cube_id, position):

        cube_type = self.initial_types[cube_id]

        targets = self.target_config[
            self.target_types == cube_type
        ]

        if len(targets) == 0:
            return float("inf")

        distances = np.sum(
            np.abs(targets - position),
            axis=1
        )

        return float(np.min(distances))

    def evaluate(self, chromosome):

        system = ProgrammableCubes(
            self.initial_config.copy()
        )

        steps = system.apply_chromosome(chromosome)

        steps_fraction = steps / self.max_cmds

        return fitness_function(
            system,
            steps_fraction,
            self.fitness_offset,
            self.num_cube_types,
            self.initial_types,
            self.target_types,
            self.target_config
        )

    def optimize(self):

        system = ProgrammableCubes(
            self.initial_config.copy()
        )

        chromosome = []

        current_fraction = self.get_cube_fraction(system)

        initial_chromosome = np.array(
            [-1],
            dtype=np.int64
        )

        self.best_chromosome = initial_chromosome.copy()
        self.best_fitness = self.evaluate(initial_chromosome)

        print(
            "Perputhja fillestare:",
            round(current_fraction * 100, 4),
            "%"
        )

        for step in range(self.chromosome_length):

            best_candidate = None
            best_move = None
            best_delta = -float("inf")

            for _ in range(self.candidate_trials):

                cube_id = np.random.randint(
                    0,
                    len(self.initial_config)
                )

                move_id = np.random.randint(0, 6)

                old_distance = self.get_distance_to_target(
                    cube_id,
                    system.cube_position[cube_id]
                )

                trial_system = self.clone_system(system)

                result = trial_system.apply_single_update_step(
                    cube_id,
                    move_id
                )

                if result != 1:
                    continue

                new_fraction = self.get_cube_fraction(
                    trial_system
                )

                new_distance = self.get_distance_to_target(
                    cube_id,
                    trial_system.cube_position[cube_id]
                )

                distance_improvement = (
                    old_distance - new_distance
                )

                delta = (
                    new_fraction - current_fraction
                    + 0.0001 * distance_improvement
                )

                if delta > best_delta:

                    best_delta = delta
                    best_candidate = trial_system
                    best_move = (cube_id, move_id)

            if best_candidate is None:
                print(
                    "Nuk u gjet levizje valide ne hapin:",
                    step + 1
                )
                continue

            temperature = (
                0.0002 * (1 - step / max(
                    1,
                    self.chromosome_length
                ))
                + 0.00002
            )

            accept = best_delta >= 0

            if not accept:
                probability = np.exp(
                    best_delta / temperature
                )

                accept = np.random.random() < probability

            if accept:

                system = best_candidate

                chromosome.extend(best_move)

                current_fraction = self.get_cube_fraction(
                    system
                )

                current_chromosome = np.array(
                    chromosome + [-1],
                    dtype=np.int64
                )

                current_fitness = self.evaluate(
                    current_chromosome
                )

                if current_fitness > self.best_fitness:

                    self.best_fitness = current_fitness

                    self.best_chromosome = (
                        current_chromosome.copy()
                    )

                print(
                    "Hapi:",
                    step + 1,
                    "| Kubi:",
                    best_move[0],
                    "| Komanda:",
                    best_move[1],
                    "| Perputhja:",
                    round(current_fraction * 100, 4),
                    "%",
                    "| Fitness:",
                    round(current_fitness, 8)
                )

            else:

                print(
                    "Hapi:",
                    step + 1,
                    "| Levizja nuk u pranua."
                )

        print("\nOPTIMIZIMI PERFUNDOI")

        print(
            "Numri i komandave:",
            (len(self.best_chromosome) - 1) // 2
        )

        print(
            "Fitness me i mire:",
            self.best_fitness
        )

        return self.best_chromosome, self.best_fitness
