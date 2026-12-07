from .cubes import Cube, build_graph, is_connected

def can_move_to(cubes, new_x, new_y, new_z):
    for cube in cubes:
        if cube.x == new_x and cube.y == new_y and cube.z == new_z:
            return False

    return True

def move_cube(cubes, cube_id, new_x, new_y, new_z):

    selected_cube = None

    # Gjetja e kubit
    for cube in cubes:
        if cube.cube_id == cube_id:
            selected_cube = cube
            break

    if selected_cube is None:
        print("Kubi nuk u gjet!")
        return False

    # Kontrollimi i pozites se re
    if not can_move_to(cubes, new_x, new_y, new_z):
        print("Pozita e re eshte e zene!")
        return False

    # Ruajtja e pozites se vjeter
    old_x = selected_cube.x
    old_y = selected_cube.y
    old_z = selected_cube.z

    # Levizja e kubit
    selected_cube.x = new_x
    selected_cube.y = new_y
    selected_cube.z = new_z

    # Ndertimi i grafikut te ri
    graph = build_graph(cubes)

    # Kontrollimi me BFS
    if not is_connected(graph):

        # Rikthimi ne poziten e vjeter
        selected_cube.x = old_x
        selected_cube.y = old_y
        selected_cube.z = old_z

        print("Levizja nuk lejohet: struktura do te ndahej!")
        return False

    print("Kubi u leviz me sukses!")
    return True