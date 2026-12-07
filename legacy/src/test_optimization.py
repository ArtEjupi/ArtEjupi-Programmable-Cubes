
import numpy as np
from pathlib import Path

from src.esa_movement import ProgrammableCubes
from src.fitness import fitness_function


def main():

    print("KONTROLLIMI I REZULTATEVE TE OPTIMIZIMIT")
    print("========================================")

    project_folder = Path(__file__).parent.parent
    data_folder = project_folder / ".." / "data" / "Enterprise"
    results_folder = project_folder / "results"

    chromosome_file = results_folder / "best_chromosome.npy"
    fitness_file = results_folder / "best_fitness.txt"
    settings_file = project_folder / ".." / "problems" / "Enterprise.json"

    if not chromosome_file.exists() or not fitness_file.exists():
        print("Gabim: Mungojne fajllat e rezultateve.")
        return

    # Leximi i te dhenave
    initial_config = np.load(data_folder / "Initial_Config.npy")
    initial_types = np.load(data_folder / "Initial_Cube_Types.npy")
    target_config = np.load(data_folder / "Target_Config.npy")
    target_types = np.load(data_folder / "Target_Cube_Types.npy")

    chromosome = np.load(chromosome_file)

    with open(fitness_file, "r") as file:
        saved_fitness = float(file.read())

    with open(settings_file, "r") as file:
        import json
        settings = json.load(file)

    print("\nTESTI 1: FORMATI I KROMOZOMIT")

    valid = (
        len(chromosome) >= 1
        and chromosome[-1] == -1
        and (len(chromosome) - 1) % 2 == 0
    )

    print("Kromozomi valid:", valid)

    if not valid:
        print("Testimi u ndal.")
        return

    print("Numri i komandave:", (len(chromosome) - 1) // 2)

    # Llogaritja perseri e fitness-it
    system = ProgrammableCubes(initial_config.copy())

    steps = system.apply_chromosome(chromosome)

    calculated_fitness = fitness_function(
        system,
        steps / settings["max_cmds"],
        settings["fitness_offset"],
        settings["num_cube_types"],
        initial_types,
        target_types,
        target_config
    )

    print("\nTESTI 2: FITNESS")
    print("Fitness i ruajtur:", saved_fitness)
    print("Fitness i rillogaritur:", calculated_fitness)

    difference = abs(saved_fitness - calculated_fitness)

    print("Dallimi:", difference)

    print("\nPERFUNDIMI")

    if np.isclose(saved_fitness, calculated_fitness):
        print("SUKSES: Fitness-i eshte ruajtur sakte.")
    else:
        print("KUJDES: Fitness-i nuk perputhet.")

    print("Kontrollimi perfundoi.")


if __name__ == "__main__":
    main()
