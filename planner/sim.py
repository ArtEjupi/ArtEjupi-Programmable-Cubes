"""Fast grid-based simulator that reproduces the official pivot rules exactly.

The official model (programmable_cubes_UDP.ProgrammableCubes) checks, for a
command (cube, move):
  1. removing the cube does not disconnect the ensemble (non-articulation);
  2. the first matching pivot pattern (in move_pattern_mapping order) whose
     'occupied' cells are all occupied and 'empty' cells are all empty.
Here the occupancy is looked up in a dense 3D id-grid instead of distance
lists, which makes single-cube BFS path planning cheap.
"""
import sys
from pathlib import Path

import numpy as np
from numba import njit

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import CubeMoveset as CM  # noqa: E402

# ---------------------------------------------------------------- tables
OFF = np.array([15, 13, 12], dtype=np.int64)       # coordinate -> grid index
SHAPE = (64, 72, 44)
MARGIN = 3

DIFFS = np.array([np.asarray(d) for d in CM.diffs_to_surrounding], dtype=np.int64)  # (3,24,3)
OCC = np.zeros((16, 24), dtype=np.bool_)
EMP = np.zeros((16, 24), dtype=np.bool_)
for k in range(16):
    OCC[k, CM.move_patterns_occupied[k]] = True
    EMP[k, CM.move_patterns_empty[k]] = True
MAPPING = np.array([np.asarray(m) for m in CM.move_pattern_mapping], dtype=np.int64)  # (2,8)
DISP = np.array(CM.displacements, dtype=np.int64).reshape(3, 16, 3)
NB6 = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=np.int64)


@njit(cache=True)
def move_result(grid, x, y, z, m, DIFFS, OCC, EMP, MAPPING, DISP):
    """Where a cube at grid cell (x,y,z) ends after command m (cube itself must
    NOT be present in grid). Returns (ok, nx, ny, nz)."""
    axis = m // 2
    d = m % 2
    occ = np.zeros(24, dtype=np.bool_)
    for i in range(24):
        occ[i] = grid[x + DIFFS[axis, i, 0], y + DIFFS[axis, i, 1], z + DIFFS[axis, i, 2]] >= 0
    for jj in range(8):
        k = MAPPING[d, jj]
        good = True
        for i in range(24):
            if OCC[k, i] and not occ[i]:
                good = False
                break
            if EMP[k, i] and occ[i]:
                good = False
                break
        if good:
            return True, x + DISP[axis, k, 0], y + DISP[axis, k, 1], z + DISP[axis, k, 2]
    return False, x, y, z


@njit(cache=True)
def articulation_points(pos, grid, NB6):
    """Iterative Tarjan. Returns bool array is_ap[n]."""
    n = pos.shape[0]
    disc = -np.ones(n, dtype=np.int64)
    low = np.zeros(n, dtype=np.int64)
    parent = -np.ones(n, dtype=np.int64)
    is_ap = np.zeros(n, dtype=np.bool_)
    it = np.zeros(n, dtype=np.int64)
    stack = np.empty(n, dtype=np.int64)
    t = 0
    for root in range(n):
        if disc[root] >= 0:
            continue
        sp = 0
        stack[0] = root
        disc[root] = t
        low[root] = t
        t += 1
        children = 0
        while sp >= 0:
            u = stack[sp]
            if it[u] < 6:
                k = it[u]
                it[u] += 1
                v = grid[pos[u, 0] + NB6[k, 0], pos[u, 1] + NB6[k, 1], pos[u, 2] + NB6[k, 2]]
                if v < 0:
                    continue
                if disc[v] < 0:
                    parent[v] = u
                    disc[v] = t
                    low[v] = t
                    t += 1
                    if u == root:
                        children += 1
                    sp += 1
                    stack[sp] = v
                elif v != parent[u]:
                    if disc[v] < low[u]:
                        low[u] = disc[v]
            else:
                sp -= 1
                p = parent[u]
                if p >= 0:
                    if low[u] < low[p]:
                        low[p] = low[u]
                    if p != root and low[u] >= disc[p]:
                        is_ap[p] = True
        if children > 1:
            is_ap[root] = True
    return is_ap


@njit(cache=True)
def bfs(grid, sx, sy, sz, ttype, ctype, stamp, mark, dist, par, parm,
        maxdepth, DIFFS, OCC, EMP, MAPPING, DISP, queue, want_x, want_y, want_z):
    """BFS of a single cube (already removed from grid) from (sx,sy,sz).

    If want_x >= 0: search until that cell is reached, return its depth.
    Else: return (depth, cell) of best hole for type ctype: nearest empty cell
    with ttype == ctype, ties broken by number of occupied face-neighbours.
    """
    X, Y, Z = grid.shape
    qh = 0
    qt = 0
    s = (sx * Y + sy) * Z + sz
    mark[s] = stamp
    dist[s] = 0
    par[s] = -1
    queue[qt] = s
    qt += 1
    best_depth = -1
    best_cell = -1
    best_nb = -1
    while qh < qt:
        c = queue[qh]
        qh += 1
        cd = dist[c]
        if best_depth >= 0 and cd > best_depth:
            break
        cz = c % Z
        cy = (c // Z) % Y
        cx = c // (Y * Z)
        if want_x >= 0:
            if cx == want_x and cy == want_y and cz == want_z:
                return cd, c
        elif cd > 0 and ttype[cx, cy, cz] == ctype:
            nb = 0
            if grid[cx + 1, cy, cz] >= 0: nb += 1
            if grid[cx - 1, cy, cz] >= 0: nb += 1
            if grid[cx, cy + 1, cz] >= 0: nb += 1
            if grid[cx, cy - 1, cz] >= 0: nb += 1
            if grid[cx, cy, cz + 1] >= 0: nb += 1
            if grid[cx, cy, cz - 1] >= 0: nb += 1
            if nb > best_nb:
                best_nb = nb
                best_depth = cd
                best_cell = c
        if cd >= maxdepth:
            continue
        for m in range(6):
            ok, nx, ny, nz = move_result(grid, cx, cy, cz, m, DIFFS, OCC, EMP, MAPPING, DISP)
            if not ok:
                continue
            if nx < 3 or ny < 3 or nz < 3 or nx >= X - 3 or ny >= Y - 3 or nz >= Z - 3:
                continue
            nc = (nx * Y + ny) * Z + nz
            if mark[nc] == stamp:
                continue
            mark[nc] = stamp
            dist[nc] = cd + 1
            par[nc] = c
            parm[nc] = m
            queue[qt] = nc
            qt += 1
    return best_depth, best_cell


@njit(cache=True)
def bfs_all(grid, sx, sy, sz, stamp, mark, dist, par, parm, maxdepth,
            DIFFS, OCC, EMP, MAPPING, DISP, queue):
    """Full BFS; returns number of visited cells (they are in queue[:n])."""
    X, Y, Z = grid.shape
    qh = 0
    qt = 0
    s = (sx * Y + sy) * Z + sz
    mark[s] = stamp
    dist[s] = 0
    par[s] = -1
    queue[qt] = s
    qt += 1
    while qh < qt:
        c = queue[qh]
        qh += 1
        cd = dist[c]
        if cd >= maxdepth:
            continue
        cz = c % Z
        cy = (c // Z) % Y
        cx = c // (Y * Z)
        for m in range(6):
            ok, nx, ny, nz = move_result(grid, cx, cy, cz, m, DIFFS, OCC, EMP, MAPPING, DISP)
            if not ok:
                continue
            if nx < 3 or ny < 3 or nz < 3 or nx >= X - 3 or ny >= Y - 3 or nz >= Z - 3:
                continue
            nc = (nx * Y + ny) * Z + nz
            if mark[nc] == stamp:
                continue
            mark[nc] = stamp
            dist[nc] = cd + 1
            par[nc] = c
            parm[nc] = m
            queue[qt] = nc
            qt += 1
    return qt


class Grid:
    """Mutable ensemble state on a dense grid."""

    def __init__(self, positions, ctypes, target, ttypes):
        self.n = len(positions)
        self.pos = np.asarray(positions, dtype=np.int64) + OFF   # grid coords
        self.ctype = np.asarray(ctypes, dtype=np.int64)
        self.grid = -np.ones(SHAPE, dtype=np.int64)
        for i, p in enumerate(self.pos):
            self.grid[p[0], p[1], p[2]] = i
        self.ttype = -np.ones(SHAPE, dtype=np.int64)
        for p, t in zip(np.asarray(target, dtype=np.int64) + OFF, ttypes):
            self.ttype[p[0], p[1], p[2]] = t
        size = SHAPE[0] * SHAPE[1] * SHAPE[2]
        self.mark = np.zeros(size, dtype=np.int64)
        self.dist = np.zeros(size, dtype=np.int64)
        self.par = np.zeros(size, dtype=np.int64)
        self.parm = np.zeros(size, dtype=np.int64)
        self.queue = np.zeros(size, dtype=np.int64)
        self._stamp = [0]   # shared between clones (they share the BFS buffers)

    @property
    def stamp(self):
        return self._stamp[0]

    @stamp.setter
    def stamp(self, v):
        self._stamp[0] = v

    def clone(self):
        c = object.__new__(Grid)
        c.__dict__.update(self.__dict__)
        c.pos = self.pos.copy()
        c.grid = self.grid.copy()
        return c

    def correct(self, i):
        p = self.pos[i]
        return self.ttype[p[0], p[1], p[2]] == self.ctype[i]

    def n_correct(self):
        p = self.pos
        return int(np.sum(self.ttype[p[:, 0], p[:, 1], p[:, 2]] == self.ctype))

    def aps(self):
        return articulation_points(self.pos, self.grid, NB6)

    def try_move(self, i, m, check_conn=True, is_ap=None):
        """Apply official command (i, m). Returns True if legal (and applied)."""
        p = self.pos[i]
        if check_conn:
            if is_ap is None:
                is_ap = self.aps()
            if is_ap[i]:
                return False
        self.grid[p[0], p[1], p[2]] = -1
        ok, nx, ny, nz = move_result(self.grid, p[0], p[1], p[2], m, DIFFS, OCC, EMP, MAPPING, DISP)
        if ok:
            self.pos[i] = (nx, ny, nz)
        q = self.pos[i]
        self.grid[q[0], q[1], q[2]] = i
        return ok

    def path_to(self, i, cell, maxdepth=200):
        """Command list moving cube i to grid cell index `cell` (cube i must be
        a non-articulation cube). Returns list of move ids or None."""
        p = self.pos[i]
        Y, Z = SHAPE[1], SHAPE[2]
        wz = cell % Z
        wy = (cell // Z) % Y
        wx = cell // (Y * Z)
        self.grid[p[0], p[1], p[2]] = -1
        self.stamp += 1
        d, c = bfs(self.grid, p[0], p[1], p[2], self.ttype, -99, self.stamp, self.mark, self.dist,
                   self.par, self.parm, maxdepth, DIFFS, OCC, EMP, MAPPING, DISP, self.queue, wx, wy, wz)
        self.grid[p[0], p[1], p[2]] = i
        if d < 0:
            return None
        moves = []
        while self.par[c] >= 0:
            moves.append(int(self.parm[c]))
            c = self.par[c]
        return moves[::-1]

    def nearest_hole(self, i, maxdepth=200):
        p = self.pos[i]
        self.grid[p[0], p[1], p[2]] = -1
        self.stamp += 1
        d, c = bfs(self.grid, p[0], p[1], p[2], self.ttype, self.ctype[i], self.stamp, self.mark,
                   self.dist, self.par, self.parm, maxdepth, DIFFS, OCC, EMP, MAPPING, DISP,
                   self.queue, -1, -1, -1)
        self.grid[p[0], p[1], p[2]] = i
        return d, c


def official_fitness(chromosome, problem="Enterprise"):
    import os
    root = Path(__file__).resolve().parent.parent
    cwd = os.getcwd()
    os.chdir(root)
    try:
        from programmable_cubes_UDP import programmable_cubes_UDP
        udp = programmable_cubes_UDP(problem)
        return float(udp.fitness(np.asarray(chromosome, dtype=np.int64))[0])
    finally:
        os.chdir(cwd)
