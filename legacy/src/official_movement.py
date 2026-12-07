import numpy as np
from .CubeMoveset import MoveSetRev


class ProgrammableCubes:

    def __init__(self, cubes):
        self.cubes = cubes
        self.moveset = MoveSetRev()

        self.positions = np.array([
            [cube.x, cube.y, cube.z]
            for cube in cubes
        ], dtype=np.int64)

    def get_neighbours(self, cube_index):

        neighbours = []

        for i in range(len(self.positions)):

            if i == cube_index:
                continue

            distance = np.sum(
                np.abs(self.positions[cube_index] - self.positions[i])
            )

            if distance == 1:
                neighbours.append(i)

        return neighbours

    def check_connectivity(self, cube_index):

        neighbours = self.get_neighbours(cube_index)

        if len(neighbours) <= 1:
            return True

        visited = set()
        queue = [neighbours[0]]

        visited.add(neighbours[0])

        while queue:

            current = queue.pop(0)

            for neighbour in self.get_neighbours(current):

                if neighbour == cube_index:
                    continue

                if neighbour not in visited:
                    visited.add(neighbour)
                    queue.append(neighbour)

        return len(visited) == len(self.positions) - 1

    def is_structure_connected(self):

        if len(self.positions) == 0:
            return True

        visited = set()
        queue = [0]

        visited.add(0)

        while queue:

            current = queue.pop(0)

            for neighbour in self.get_neighbours(current):

                if neighbour not in visited:
                    visited.add(neighbour)
                    queue.append(neighbour)

        return len(visited) == len(self.positions)

    def scan_surrounding(self, cube_index, axis):

        occupancy = []

        for difference in self.moveset.diffs_to_surrounding[axis]:

            target_position = (
                self.positions[cube_index] + difference
            )

            occupied = False

            for position in self.positions:

                if np.array_equal(position, target_position):
                    occupied = True
                    break

            occupancy.append(occupied)

        return occupancy

    def check_if_move_is_valid(self, direction, occupancy):

        for pattern_index in self.moveset.move_pattern_mapping[direction]:

            occupied = self.moveset.move_patterns_occupied[pattern_index]
            empty = self.moveset.move_patterns_empty[pattern_index]

            valid = True

            for index in occupied:
                if not occupancy[index]:
                    valid = False
                    break

            if not valid:
                continue

            for index in empty:
                if occupancy[index]:
                    valid = False
                    break

            if valid:
                return pattern_index

        return None

    def apply_single_update_step(self, cube_index, move_to_use):

        if cube_index < 0 or cube_index >= len(self.cubes):
            print("Kubi nuk ekziston!")
            return False

        if move_to_use < 0 or move_to_use > 5:
            print("Komanda e levizjes nuk eshte valide!")
            return False

        # Percaktojme boshtin dhe drejtimin
        axis = move_to_use // 2
        direction = move_to_use % 2

        # Kontrollojme lidhshmerine
        if not self.check_connectivity(cube_index):
            print("Levizja nuk lejohet: struktura do te ndahej!")
            return False

        # Kontrollojme pozitat perreth kubit
        occupancy = self.scan_surrounding(cube_index, axis)

        # Kontrollojme nese ekziston nje model i lejuar
        pattern_index = self.check_if_move_is_valid(
            direction, occupancy
        )

        if pattern_index is None:
            print("Levizja nuk lejohet: modeli nuk perputhet!")
            return False

        # Marrim zhvendosjen perkatese
        displacement_index = (
            axis * self.moveset.number_moves + pattern_index
        )

        displacement = self.moveset.displacements[displacement_index]

        # Kontrollojme nese pozita e re eshte e zene
        new_position = self.positions[cube_index] + displacement

        for i in range(len(self.positions)):
            if i != cube_index and np.array_equal(self.positions[i], new_position):
                print("Levizja nuk lejohet: pozita e re eshte e zene!")
                return False

        # Ruajme poziten e vjeter
        old_position = self.positions[cube_index].copy()

        # E ndryshojme poziten e kubit
        self.positions[cube_index] = new_position

        # Kontrollojme lidhshmerine pas levizjes
        if not self.is_structure_connected():
            self.positions[cube_index] = old_position

            print("Levizja nuk lejohet: struktura do te ndahej!")
            return False

        # Perditesojme koordinatat e kubit
        self.cubes[cube_index].x = int(new_position[0])
        self.cubes[cube_index].y = int(new_position[1])
        self.cubes[cube_index].z = int(new_position[2])

        print("Levizja u krye me sukses!")
        return True
        
        print("Levizja u krye me sukses!")
        return True

if __name__ == "__main__":

    from .cubes import Cube

    cubes = [
        Cube(1, 0, 0, 0),
        Cube(2, 1, 0, 0),
        Cube(3, 2, 0, 0),
        Cube(4, 2, 1, 0),
        Cube(5, 2, 2, 0)
    ]

    system = ProgrammableCubes(cubes)

    print("POZITAT FILLESTARE:")

    for cube in cubes:
        print(cube.cube_id, cube.x, cube.y, cube.z)

    print("\nTESTIMI I LIDHSHMERISE:")

    print(system.check_connectivity(4))

    print("\nTESTIMI I LEVIZJES:")

    system.apply_single_update_step(4, 0)

    print("\nPOZITAT PAS LEVIZJES:")

    for cube in cubes:
        print(cube.cube_id, cube.x, cube.y, cube.z)

    print("\nLIDHSHMERIA PAS LEVIZJES:")
    print(system.check_connectivity(4))