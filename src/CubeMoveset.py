
# Programmable cubes challenge - Cube pivoting maneuver definition
# GECCO 2024 Space Optimisation Competition (SpOC)

from numba.typed import List
import numpy as np


# Moves are defined in x-y, y-z and x-z planes.
# For a move to be valid, certain locations must be occupied
# and certain locations must be empty.

# Surrounding positions are numbered as follows:
#
#  0  1  2  3  4
#  5  6  7  8  9
# 10 11 -- 12 13
# 14 15 16 17 18
# 19 20 21 22 23


move_patterns_occupied = [
    [7, 8], [6, 11], [15, 16], [12, 17],
    [6, 7], [11, 15], [16, 17], [8, 12],
    [16], [7], [11], [12],
    [12], [11], [16], [7]
]

move_patterns_empty = [
    [12, 16, 17], [7, 8, 12], [6, 7, 11], [11, 15, 16],
    [11, 15, 16], [12, 16, 17], [7, 8, 12], [6, 7, 11],
    [14, 15, 10, 11, 6, 7],
    [8, 9, 12, 13, 16, 17],
    [12, 6, 7, 8, 1, 2],
    [11, 15, 16, 17, 21, 22],
    [11, 6, 7, 8, 2, 3],
    [12, 15, 16, 17, 20, 21],
    [17, 18, 12, 13, 7, 8],
    [5, 6, 10, 11, 15, 16]
]


split = 8
number_moves = 16


move_pattern_mapping = List([
    np.array([0, 1, 2, 3, 8, 9, 10, 11]),
    np.array([4, 5, 6, 7, 12, 13, 14, 15])
])


diffs = [
    [1, 0], [0, 1], [-1, 0], [0, -1],
    [-1, 0], [0, -1], [1, 0], [0, 1],
    [-1, -1], [1, 1], [-1, 1], [1, -1],
    [1, 1], [-1, -1], [1, -1], [-1, 1]
]


displacements = []

for j, i in diffs:
    displacements.append([j, i, 0])

for j, i in diffs:
    displacements.append([0, j, i])

for j, i in diffs:
    displacements.append([j, 0, i])


zsurrs = []
ysurrs = []
xsurrs = []


for i in [2, 1, 0, -1, -2]:
    for j in [-2, -1, 0, 1, 2]:
        if i != 0 or j != 0:
            zsurrs.append([j, i, 0])


for i in [2, 1, 0, -1, -2]:
    for j in [-2, -1, 0, 1, 2]:
        if i != 0 or j != 0:
            xsurrs.append([0, j, i])


for i in [2, 1, 0, -1, -2]:
    for j in [-2, -1, 0, 1, 2]:
        if i != 0 or j != 0:
            ysurrs.append([j, 0, i])


diffs_to_surrounding = [
    np.array(zsurrs),
    np.array(xsurrs),
    np.array(ysurrs)
]


class MoveSetBase:

    def __init__(
        self,
        move_patterns_occupied,
        move_patterns_empty,
        move_pattern_mapping,
        displacements,
        split,
        number_moves,
        diffs_to_surrounding
    ):

        self.move_patterns_occupied = List()

        for moves in move_patterns_occupied:
            self.move_patterns_occupied.append(
                np.array(moves)
            )

        self.move_patterns_empty = List()

        for moves in move_patterns_empty:
            self.move_patterns_empty.append(
                np.array(moves)
            )

        self.move_pattern_mapping = move_pattern_mapping
        self.displacements = np.array(displacements)
        self.split = split
        self.number_moves = number_moves
        self.diffs_to_surrounding = diffs_to_surrounding


class MoveSetRev(MoveSetBase):

    def __init__(self):

        super().__init__(
            move_patterns_occupied,
            move_patterns_empty,
            move_pattern_mapping,
            displacements,
            split,
            number_moves,
            diffs_to_surrounding
        )
