"""Fill-order feasibility ("peeling") on the target shape.

A cube can only pivot into a cell h if, at that moment, h has two empty
face-neighbours in perpendicular directions (follows from every pattern in
CubeMoveset).  Filling order = reverse of a peeling order in which we remove
hole cells that satisfy this condition, with non-target cells counted as
empty.  Peelability is monotone in the set of empty cells, so a greedy peel
decides feasibility.
"""
import numpy as np
from numba import njit

DIRS = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=np.int64)


def _build_entry_tables():
    """For every (axis, pattern): offsets relative to the DESTINATION cell of
    cells that must be occupied / empty, and of the mover's start cell."""
    from planner.sim import DIFFS, OCC, EMP, DISP
    occ_off = np.zeros((48, 2, 3), dtype=np.int64)
    n_occ = np.zeros(48, dtype=np.int64)
    emp_off = np.zeros((48, 6, 3), dtype=np.int64)
    n_emp = np.zeros(48, dtype=np.int64)
    mover = np.zeros((48, 3), dtype=np.int64)
    for a in range(3):
        for k in range(16):
            r = a * 16 + k
            disp = DISP[a, k]
            mover[r] = -disp
            for i in range(24):
                rel = DIFFS[a, i] - disp
                if OCC[k, i]:
                    occ_off[r, n_occ[r]] = rel
                    n_occ[r] += 1
                if EMP[k, i] and np.any(rel != 0):
                    emp_off[r, n_emp[r]] = rel
                    n_emp[r] += 1
    return occ_off, n_occ, emp_off, n_emp, mover


ENTRY = _build_entry_tables()


@njit(cache=True)
def _cell_empty(tmask, inR, removed_grid, x, y, z, hx, hy, hz):
    if x == hx and y == hy and z == hz:
        return True
    if not tmask[x, y, z]:
        return True
    return inR[x, y, z] and removed_grid[x, y, z]


@njit(cache=True)
def enterable(tmask, inR, removed_grid, x, y, z, occ_off, n_occ, emp_off, n_emp, mover):
    """Exact local test: in the 'peel world' occupancy, is there a pivot
    pattern that ends in (x,y,z)?"""
    for r in range(48):
        mx, my, mz = x + mover[r, 0], y + mover[r, 1], z + mover[r, 2]
        if not _cell_empty(tmask, inR, removed_grid, mx, my, mz, x, y, z):
            continue
        good = True
        for j in range(n_occ[r]):
            if _cell_empty(tmask, inR, removed_grid, x + occ_off[r, j, 0], y + occ_off[r, j, 1],
                           z + occ_off[r, j, 2], x, y, z):
                good = False
                break
        if not good:
            continue
        for j in range(n_emp[r]):
            if not _cell_empty(tmask, inR, removed_grid, x + emp_off[r, j, 0], y + emp_off[r, j, 1],
                               z + emp_off[r, j, 2], x, y, z):
                good = False
                break
        if good:
            return True
    return False


@njit(cache=True)
def peel_exact(cells, tmask, inR, removed_grid, occ_off, n_occ, emp_off, n_emp, mover):
    k = cells.shape[0]
    order = -np.ones(k, dtype=np.int64)
    done = 0
    changed = True
    while changed:
        changed = False
        for i in range(k):
            if order[i] >= 0:
                continue
            x, y, z = cells[i, 0], cells[i, 1], cells[i, 2]
            if enterable(tmask, inR, removed_grid, x, y, z, occ_off, n_occ, emp_off, n_emp, mover):
                order[i] = done
                removed_grid[x, y, z] = True
                done += 1
                changed = True
    for i in range(k):
        removed_grid[cells[i, 0], cells[i, 1], cells[i, 2]] = False
    return k - done, order


@njit(cache=True)
def allowed_exact(cells, cand_idx, thr, tmask, inR, removed_grid, occ_off, n_occ, emp_off, n_emp, mover):
    out = np.zeros(cand_idx.shape[0], dtype=np.bool_)
    k = cells.shape[0]
    sub = np.empty((k - 1, 3), dtype=np.int64)
    for t in range(cand_idx.shape[0]):
        j = cand_idx[t]
        x, y, z = cells[j, 0], cells[j, 1], cells[j, 2]
        inR[x, y, z] = False
        p = 0
        for i in range(k):
            if i != j:
                sub[p, 0] = cells[i, 0]
                sub[p, 1] = cells[i, 1]
                sub[p, 2] = cells[i, 2]
                p += 1
        left, _ = peel_exact(sub, tmask, inR, removed_grid, occ_off, n_occ, emp_off, n_emp, mover)
        inR[x, y, z] = True
        out[t] = left <= thr
    return out


@njit(cache=True)
def _is_empty(tmask, inR, removed_grid, x, y, z):
    if not tmask[x, y, z]:
        return True
    return inR[x, y, z] and removed_grid[x, y, z]


@njit(cache=True)
def _peelable_cell(tmask, inR, removed_grid, x, y, z, DIRS):
    e = np.zeros(6, dtype=np.bool_)
    for k in range(6):
        e[k] = _is_empty(tmask, inR, removed_grid, x + DIRS[k, 0], y + DIRS[k, 1], z + DIRS[k, 2])
    for a in range(6):
        if not e[a]:
            continue
        for b in range(a + 1, 6):
            if e[b] and (a // 2) != (b // 2):
                return True
    return False


@njit(cache=True)
def peel(cells, tmask, inR, removed_grid, DIRS):
    """cells: (k,3) coords of R. removed_grid must be all False on entry for
    these cells; it is restored before returning. Returns number NOT peeled
    and fills out order (peel order index per cell, -1 if not peeled)."""
    k = cells.shape[0]
    order = -np.ones(k, dtype=np.int64)
    done = 0
    rank = 0
    changed = True
    while changed:
        changed = False
        for i in range(k):
            if order[i] >= 0:
                continue
            x, y, z = cells[i, 0], cells[i, 1], cells[i, 2]
            if _peelable_cell(tmask, inR, removed_grid, x, y, z, DIRS):
                order[i] = rank
                rank += 1
                removed_grid[x, y, z] = True
                done += 1
                changed = True
    for i in range(k):
        removed_grid[cells[i, 0], cells[i, 1], cells[i, 2]] = False
    return k - done, order


@njit(cache=True)
def allowed_holes(cells, cand_idx, tmask, inR, removed_grid, DIRS):
    """For each index j in cand_idx (into cells): would R\\{cells[j]} stay fully
    peelable if cells[j] were filled now?"""
    out = np.zeros(cand_idx.shape[0], dtype=np.bool_)
    k = cells.shape[0]
    sub = np.empty((k - 1, 3), dtype=np.int64)
    for t in range(cand_idx.shape[0]):
        j = cand_idx[t]
        x, y, z = cells[j, 0], cells[j, 1], cells[j, 2]
        # entering h now: all other R cells are still unfilled (empty)
        e = np.zeros(6, dtype=np.bool_)
        for kk in range(6):
            nx, ny, nz = x + DIRS[kk, 0], y + DIRS[kk, 1], z + DIRS[kk, 2]
            e[kk] = (not tmask[nx, ny, nz]) or inR[nx, ny, nz]
        ok = False
        for a in range(6):
            for b in range(a + 1, 6):
                if e[a] and e[b] and (a // 2) != (b // 2):
                    ok = True
        if not ok:
            continue
        inR[x, y, z] = False
        p = 0
        for i in range(k):
            if i != j:
                sub[p, 0] = cells[i, 0]
                sub[p, 1] = cells[i, 1]
                sub[p, 2] = cells[i, 2]
                p += 1
        left, _ = peel(sub, tmask, inR, removed_grid, DIRS)
        inR[x, y, z] = True
        out[t] = left == 0
    return out
