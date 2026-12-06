
import numpy as np
from numba import njit
from numba.typed import List

from .CubeMoveset import MoveSetRev


@njit(cache=True)
def get_distance_between_vectors(target_vector, vector_list):
    return np.sqrt(
        np.sum((target_vector - vector_list) ** 2, axis=1)
    )


@njit(cache=True)
def get_surrounding_cubes(target_cube_position, all_cube_positions):
    cube_distances = get_distance_between_vectors(
        target_cube_position,
        all_cube_positions
    )

    neighbours = np.where(cube_distances == 1)[0]
    surrounding = np.where(
        (cube_distances > 0) * (cube_distances < 3.5)
    )[0]

    return neighbours, surrounding


@njit(cache=True)
def check_connectivity_of_cubes(cube_neighbours, removed_cube_ID):
    direct_neighbours = cube_neighbours[removed_cube_ID]
    num_neighbours = len(direct_neighbours)

    if num_neighbours <= 1:
        return True

    queue = [direct_neighbours[0]]
    pointer = 0
    neighbours_found = 1

    while len(queue) > pointer:

        current = queue[pointer]

        if current == removed_cube_ID:
            pointer += 1
            continue

        new_cubes = cube_neighbours[current]

        not_visited_yet = np.array([
            x not in queue for x in new_cubes
        ])

        new_cubes = new_cubes[not_visited_yet]
        queue += list(new_cubes)

        for cube_id in new_cubes:
            if cube_id in direct_neighbours:
                neighbours_found += 1

        if num_neighbours == neighbours_found:
            return True

        pointer += 1

    return False


@njit(cache=True)
def scan_surrounding(
    cube_position,
    diff_to_env,
    surrounding_cubes_positions
):
    output = np.full((24), False)

    for i in range(len(surrounding_cubes_positions)):
        delta = (
            np.sum(
                np.fabs(
                    cube_position + diff_to_env
                    - surrounding_cubes_positions[i]
                ),
                axis=1
            ) == 0
        )

        output = np.logical_or(output, delta)

    return output


@njit(cache=True)
def check_if_move_is_valid(
    move_to_use,
    occupance,
    move_to_options,
    move_patterns_occupied,
    move_patterns_empty
):
    for i in move_to_options[move_to_use]:

        if np.all(occupance[move_patterns_occupied[i]]) == False:
            continue

        if np.all(~occupance[move_patterns_empty[i]]) == True:
            return True, i

    return False, -1


@njit(cache=True)
def update_ensemble(
    cube_to_move,
    surrounding,
    new_surrounding_cubes
):
    to_remove = surrounding[cube_to_move][
        np.array([
            x not in new_surrounding_cubes
            for x in surrounding[cube_to_move]
        ])
    ]

    to_add = new_surrounding_cubes[
        np.array([
            x not in surrounding[cube_to_move]
            for x in new_surrounding_cubes
        ])
    ]

    for cube in to_remove:
        surrounding[cube] = surrounding[cube][
            np.nonzero(surrounding[cube] != cube_to_move)
        ]

    for cube in to_add:
        surrounding[cube] = np.append(
            surrounding[cube],
            [cube_to_move]
        )

    surrounding[cube_to_move] = new_surrounding_cubes


class ProgrammableCubes:

    def __init__(self, initial_positions):

        self.cube_position = None
        self.cube_surroundings = None
        self.cube_neighbours = None

        self.moveset = MoveSetRev()

        self.reset(initial_positions)

    def reset(self, positions):

        self.cube_position = np.array(
            positions,
            dtype=np.int64
        )

        self.cube_surroundings = List()
        self.cube_neighbours = List()

        for i in range(len(self.cube_position)):

            neighbours, surroundings = get_surrounding_cubes(
                self.cube_position[i],
                self.cube_position
            )

            self.cube_surroundings.append(surroundings)
            self.cube_neighbours.append(neighbours)

    def apply_single_update_step(
        self,
        cube_to_move,
        move_to_use,
        step='',
        verbose=False
    ):

        if cube_to_move < 0 or cube_to_move >= len(self.cube_position):
            if verbose:
                print("Kubi nuk ekziston.")
            return 0

        if move_to_use < 0 or move_to_use > 5:
            if verbose:
                print("Komanda nuk eshte valide.")
            return 0

        rot_axis = int(move_to_use / 2)
        rot_dir = move_to_use % 2

        not_connecting_cube = check_connectivity_of_cubes(
            self.cube_neighbours,
            cube_to_move
        )

        if not_connecting_cube:

            surrounding_cube_positions = self.cube_position[
                self.cube_surroundings[cube_to_move]
            ]

            occupance = scan_surrounding(
                self.cube_position[cube_to_move],
                self.moveset.diffs_to_surrounding[rot_axis],
                surrounding_cube_positions
            )

            move_legal, which = check_if_move_is_valid(
                rot_dir,
                occupance,
                self.moveset.move_pattern_mapping,
                self.moveset.move_patterns_occupied,
                self.moveset.move_patterns_empty
            )

            if move_legal:

                displacement = self.moveset.displacements[
                    rot_axis * self.moveset.number_moves + which
                ]

                self.cube_position[cube_to_move] += displacement

                new_neighbouring_cubes, new_surrounding_cubes = (
                    get_surrounding_cubes(
                        self.cube_position[cube_to_move],
                        self.cube_position
                    )
                )

                update_ensemble(
                    cube_to_move,
                    self.cube_surroundings,
                    new_surrounding_cubes
                )

                update_ensemble(
                    cube_to_move,
                    self.cube_neighbours,
                    new_neighbouring_cubes
                )

                return 1

            else:
                if verbose:
                    print(
                        f"{step} -- Levizja {move_to_use} "
                        f"per kubin {cube_to_move} nuk lejohet: "
                        "perplasje me kube te tjera."
                    )

                return 0

        else:
            if verbose:
                print(
                    f"{step} -- Levizja {move_to_use} "
                    f"per kubin {cube_to_move} nuk lejohet: "
                    "kubi eshte lidhese."
                )

            return 0

    def apply_chromosome(self, chromosome, verbose=False):

        chromosome = np.asarray(chromosome)

        end_positions = np.where(chromosome == -1)[0]

        if len(end_positions) == 0:
            raise ValueError(
                "Chromosome duhet te perfundoje me -1."
            )

        end_index = end_positions[0]

        if end_index % 2 != 0:
            raise ValueError(
                "-1 duhet te jete ne pozite te cift."
            )

        chrom_end = int(end_index / 2)

        for i in range(chrom_end):

            cube_to_move = int(chromosome[2 * i])
            move_command = int(chromosome[2 * i + 1])

            self.apply_single_update_step(
                cube_to_move,
                move_command,
                step=i,
                verbose=verbose
            )

        return chrom_end
