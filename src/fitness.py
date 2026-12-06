import numpy as np


def calculate_cube_fraction(
        final_positions,
        initial_types,
        target_positions,
        target_types,
        num_cube_types
):
    num_correct_cubes = 0
    num_total_cubes = len(final_positions)

    for cube_type in range(num_cube_types):

        target_list = target_positions[
            target_types == cube_type
        ].tolist()

        final_list = final_positions[
            initial_types == cube_type
        ].tolist()

        overlap = [
            cube in final_list
            for cube in target_list
        ]

        num_correct_cubes += np.sum(overlap)

    cube_fraction = num_correct_cubes / num_total_cubes

    return cube_fraction


def fitness_function(
        cube_ensemble,
        steps_fraction,
        offset,
        num_cube_types,
        initial_types,
        target_types,
        target_positions
):

    cube_fraction = calculate_cube_fraction(
        cube_ensemble.cube_position,
        initial_types,
        target_positions,
        target_types,
        num_cube_types
    )

    alpha = 0.1
    beta = 1 - alpha

    score = (
        beta * cube_fraction
        + alpha * (1 - steps_fraction)
    )

    score = (score - offset) / (1 - offset)

    return score