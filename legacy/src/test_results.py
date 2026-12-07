
import numpy as np
from pathlib import Path

from src.esa_movement import ProgrammableCubes
from src.fitness import calculate_cube_fraction


def main():

    print("ANALIZA E DETAJUAR E KUBEVE")
    print("============================")

    project_folder = Path(__file__).parent.parent
    data_folder = project_folder / ".." / "data" / "Enterprise"
    results_folder = project_folder / "results"

    initial_config = np.load(data_folder / "Initial_Config.npy")
    initial_types = np.load(data_folder / "Initial_Cube_Types.npy")
    target_config = np.load(data_folder / "Target_Config.npy")
    target_types = np.load(data_folder / "Target_Cube_Types.npy")

    chromosome = np.load(
        results_folder / "best_chromosome.npy"
    )

    system = ProgrammableCubes(initial_config.copy())
    steps = system.apply_chromosome(chromosome)

    cube_fraction = calculate_cube_fraction(
        system.cube_position,
        initial_types,
        target_config,
        target_types,
        10
    )

    print("\nREZULTATI I PERGJITHSHEM")
    print("Komandat:", steps)
    print("Perputhja:", round(cube_fraction * 100, 4), "%")

    print("\nANALIZA SIPAS LLOJIT")
    print("============================")

    for cube_type in range(10):

        current_positions = system.cube_position[
            initial_types == cube_type
        ]

        target_positions = target_config[
            target_types == cube_type
        ]

        current_set = set(
            map(tuple, current_positions.tolist())
        )

        target_list = list(
            map(tuple, target_positions.tolist())
        )

        matched = sum(
            position in current_set
            for position in target_list
        )

        missing = [
            position
            for position in target_list
            if position not in current_set
        ]

        distances = []

        for target in missing:

            if len(current_positions) > 0:

                distance = np.abs(
                    current_positions - np.array(target)
                ).sum(axis=1)

                distances.append(int(distance.min()))

        average_distance = (
            round(float(np.mean(distances)), 2)
            if distances else 0
        )

        print("\nLloji:", cube_type)
        print("Pozita te synuara:", len(target_list))
        print("Pozita te arritura:", matched)
        print("Pozita qe mungojne:", len(missing))
        print("Distanca mesatare Manhattan:", average_distance)

        print("5 pozitat e para qe mungojne:")

        for position in missing[:5]:
            print(position)

    print("\nANALIZA PERFUNDOI!")


if __name__ == "__main__":
    main()
