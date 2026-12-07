
from collections import deque


class Cube:

    def __init__(self, cube_id, x, y, z):
        self.cube_id = cube_id
        self.x = x
        self.y = y
        self.z = z


# Kontrollon nese nje pozicion eshte i lire
def is_position_free(x, y, z, cubes):

    for cube in cubes:
        if cube.x == x and cube.y == y and cube.z == z:
            return False

    return True


# Levizja e nje kubi me kontroll te lidhshmerise
def move_cube(cubes, cube_id, new_x, new_y, new_z):

    selected_cube = None

    for cube in cubes:
        if cube.cube_id == cube_id:
            selected_cube = cube
            break

    if selected_cube is None:
        print("Kubi nuk ekziston!")
        return False

    if not is_position_free(new_x, new_y, new_z, cubes):
        print("Levizja nuk lejohet: pozicioni eshte i zene!")
        return False

    old_x = selected_cube.x
    old_y = selected_cube.y
    old_z = selected_cube.z

    selected_cube.x = new_x
    selected_cube.y = new_y
    selected_cube.z = new_z

    new_graph = build_graph(cubes)

    if is_connected(new_graph):
        print(f"Kubi {cube_id} u leviz me sukses!")
        return True

    selected_cube.x = old_x
    selected_cube.y = old_y
    selected_cube.z = old_z

    print("Levizja nuk lejohet: struktura do te ndahej!")
    return False