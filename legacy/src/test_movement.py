
import numpy as np

from src.esa_movement import ProgrammableCubes


def main():

    positions = np.array([
        [0, 0, 0],
        [1, 0, 0],
        [2, 0, 0],
        [2, 1, 0],
        [2, 2, 0]
    ], dtype=np.int64)

    system = ProgrammableCubes(positions)

    print("TESTIMI I LEVIZJEVE")
    print("----------------------------")

    print("\nPozitat fillestare:")

    for i, position in enumerate(system.cube_position):
        print("Kubi", i, ":", position)

    print("\nTestimi i komandave:")

    for move_id in range(6):

        test_system = ProgrammableCubes(
            positions.copy()
        )

        result = test_system.apply_single_update_step(
            cube_to_move=4,
            move_to_use=move_id,
            verbose=True
        )

        print(
            "Komanda:", move_id,
            "| Rezultati:", result
        )

        print(
            "Pozita e re e kubit 4:",
            test_system.cube_position[4]
        )

    print("\nTestimi perfundoi.")


if __name__ == "__main__":
    main()
