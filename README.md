# Programmable Cubes — ESA SpOC 3

Solutions and solver for the [ESA Optimize](https://optimize.esa.int/challenge/spoc-3-programmable-cubes/About)
challenge **SpOC 3 – Programmable Cubes** (GECCO 2024 Space Optimisation Competition).

An ensemble of cubes must be reconfigured from an initial shape into a target
shape (ISS, JWST, USS Enterprise) using only **pivot moves**. Cubes of the same
type are interchangeable, the ensemble must stay connected after every move, and
every command counts against the score.

```
score = 0.9 · (correctly placed cubes / all cubes) + 0.1 · (1 − commands / max_cmds)
fitness = −(score − offset) / (1 − offset)          # more negative is better
```

## Current results

All numbers below were produced by the **official** `programmable_cubes_UDP.fitness()`
(`python verify_all.py`). The solutions have **not** been submitted to the leaderboard yet;
"position" is where the score would land among each user's best score on the public
leaderboard (checked 2026-12-07).

| Problem    | Cubes in place  | Commands | Fitness       | Would rank | Top 3 threshold |
|------------|-----------------|---------:|---------------|:----------:|-----------------|
| ISS        | 148 / 148       | 502      | **−0.989081** | 3rd        | −0.986427       |
| JWST       | 642 / 643       | 3315     | **−0.982211** | **1st**    | −0.978552       |
| Enterprise | 1467 / 1472     | 7265     | **−0.985139** | **2nd**    | −0.979181       |

Best chromosomes: `results/best/ISS.npy`, `results/best/JWST.npy`, `results/best/Enterprise.npy`.

## How it works

Earlier versions of this project used random local search (simulated annealing on
random pivots), which plateaued at −0.31 on Enterprise. The current solver is a
constructive planner in `planner/`:

1. **Exact fast simulator** (`planner/sim.py`). A dense 3D id-grid replaces the
   official distance lists. It reproduces the official rules exactly (first matching
   pivot pattern, non-articulation check). `planner/test_sim.py` checks it against the
   official model on thousands of random commands.
2. **Single-cube path planning.** If the moving cube is not an articulation point, the rest of the
   ensemble is fixed and connected, so a BFS over that cube's legal pivots gives the
   shortest command sequence to any reachable cell.
3. **Greedy fills** (`planner/greedy2.py`). Every misplaced, movable cube searches for the
   nearest empty target cell of its own type, and the shortest (cube, hole) pair is executed.
4. **Fill-order check** (`planner/peel.py`). A cell can only be entered if one of the 48
   pivot patterns fits. Filling a hole is preferred only if it does not make other holes
   impossible to fill later (a reverse "peeling" of the target).
5. **Endgame digging** (`planner/endgame.py`). For holes that are sealed off,
   blocking cubes (even correct ones) are parked or relayed, the hole is filled, and the
   dug cell is refilled. Plans are accepted only if the number of correct cubes rises.
   Single digs first, then pairs of digs.
6. **Post-processing.** `planner/prune.py` deletes redundant commands.
   `planner/iss_search.sh` runs random restarts (`--noise`) to find shorter solutions.

## Usage

```bash
python -m pip install -r requirements.txt   # numpy, numba, matplotlib; scipy for planner/analyze.py

python verify_all.py                         # official fitness of results/best/*.npy

# full pipeline for one problem (ISS | JWST | Enterprise)
python planner/greedy2.py --problem ISS --out results/ISS_greedy.npy --verify
python planner/endgame.py --problem ISS --inp results/ISS_greedy.npy \
                          --out results/ISS_endgame.npy --pair --verify

python planner/prune.py --problem ISS --inp results/ISS_endgame.npy --out results/ISS_pruned.npy --verify
python planner/test_sim.py 3000              # simulator == official model
```

Rough run times on a 12-thread desktop: ISS takes seconds, JWST minutes, and Enterprise
~15 min for the greedy phase plus up to an hour for the endgame.

## Layout

```
programmable_cubes_UDP.py, CubeMoveset.py   official ESA evaluator and move set
problems/*.json, data/<problem>/*.npy        problem definitions (data from github.com/esa/SpOC3)
planner/                                     constructive solver (this work)
results/best/                                best chromosome per problem
results/                                     intermediate chromosomes and solver logs
verify_all.py                                official verification of results/best
main.py, verify_official.py                  Enterprise-only checks of results/best_chromosome.npy
optimize_*.py, src/                          earlier random-search optimizer (kept for reference)
```

## Next steps

- Enterprise and JWST: dig deeper (2+ blockers, longer parking paths) to place the last
  ~19 and ~44 cubes. About 9 more Enterprise cubes would already reach the Top 3.
- ISS: fewer commands with every cube still in place (≤ 445 for 2nd place, ≤ 404 for 1st).

## Submitting to ESA Optimize

```bash
python make_submissions.py      # writes submissions/{iss,jwst,enterprise}_submission.json
```

The script pads each solution to the full decision-vector length (`2·max_cmds + 1`),
checks the bounds, confirms with the official UDP that the padded vector has the same
fitness, and writes the file with ESA's `submission_helper.create_submission`. Upload the
JSON files on the problem pages at optimize.esa.int (you have to be logged in).
