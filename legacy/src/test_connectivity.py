
import numpy as np
from pathlib import Path

from src.esa_movement import ProgrammableCubes


def check_full_connectivity(system):

    neighbours = system.cube_neighbours
    total_cubes = len(system.cube_position)

    if total_cubes == 0:
        return False, 0

    visited = set()
    queue = [0]

    visited.add(0)

    while queue:

        current = queue.pop(0)

        for neighbour in neighbours[current]:

            neighbour = int(neighbour)

            if neighbour not in visited:
                visited.add(neighbour)
                queue.append(neighbour)

    return len(visited) == total_cubes, len(visited)


def main():

    print("TESTIMI I PLOTE I LIDHSHMERISE")
    print("================================")

    project_folder = Path(__file__).parent.parent
    data_folder = project_folder / ".." / "data" / "Enterprise"
    results_folder = project_folder / "results"

    initial_config = np.load(
        data_folder / "Initial_Config.npy"
    )

    chromosome = np.load(
        results_folder / "best_chromosome.npy"
    )

    system = ProgrammableCubes(initial_config.copy())

    steps = system.apply_chromosome(chromosome)

    connected, visited_count = check_full_connectivity(system)

    total_cubes = len(system.cube_position)

    print("\nREZULTATET")
    print("--------------------------------")

    print("Komandat e aplikuara:", steps)
    print("Numri total i kubeve:", total_cubes)
    print("Kube te arritura nga BFS:", visited_count)
    print("Kube te paarritura:", total_cubes - visited_count)

    print("\nPERFUNDIMI")

    if connected:
        print("SUCCES: E gjithe struktura eshte e lidhur!")
    else:
        print("KUJDES: Struktura nuk eshte plotesisht e lidhur!")


if __name__ == "__main__":
    main()
