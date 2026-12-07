
import numpy as np
import json
from pathlib import Path

from src.optimizer import GeneticOptimizer


def main():

    print("PROGRAMMABLE CUBES - ESA ENTERPRISE")
    print("===================================")

    project_folder = Path(__file__).parent
    data_folder = project_folder / ".." / "data" / "Enterprise"

    # Ngarkimi i konfigurimit fillestar
    initial_config = np.load(
        data_folder / "Initial_Config.npy"
    )

    initial_types = np.load(
        data_folder / "Initial_Cube_Types.npy"
    )

    # Ngarkimi i konfigurimit te synuar
    target_config = np.load(
        data_folder / "Target_Config.npy"
    )

    target_types = np.load(
        data_folder / "Target_Cube_Types.npy"
    )

    # Leximi i parametrave te Enterprise
    settings_path = data_folder / "Enterprise.json"

    with open(settings_path, "r") as file:
        settings = json.load(file)

    print("Numri i kubeve:", len(initial_config))
    print("Numri i llojeve:", settings["num_cube_types"])
    print("Numri maksimal i komandave:", settings["max_cmds"])

    # Krijimi i optimizuesit
    optimizer = GeneticOptimizer(
        initial_config=initial_config,
        initial_types=initial_types,
        target_config=target_config,
        target_types=target_types,
        fitness_offset=settings["fitness_offset"],
        num_cube_types=settings["num_cube_types"],
        max_cmds=settings["max_cmds"],
        population_size=30,
        chromosome_length=100,
        generations=30,
        mutation_rate=0.20
    )

    print("\nDuke filluar optimizimin...\n")

    # Ekzekutimi i optimizimit
    best_chromosome, best_fitness = optimizer.optimize()

    # Shfaqja e rezultateve
    print("\nREZULTATI")
    print("===================================")
    print("Fitness me i mire:", best_fitness)
    print("Kromozomi me i mire:", best_chromosome)
    print("Numri i komandave:", len(best_chromosome[:-1]) // 2)

    # Krijimi i folderit per rezultate
    results_folder = project_folder / "results"
    results_folder.mkdir(exist_ok=True)

    # Ruajtja e kromozomit me te mire
    np.save(
        results_folder / "best_chromosome.npy",
        best_chromosome
    )

    # Ruajtja e fitness-it
    with open(results_folder / "best_fitness.txt", "w") as file:
        file.write(str(best_fitness))

    print("\nREZULTATET U RUAJTEN ME SUKSES!")
    print("Folderi:", results_folder)


if __name__ == "__main__":
    main()
