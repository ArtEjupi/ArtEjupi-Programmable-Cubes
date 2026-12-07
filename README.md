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
(`python main.py`). The solutions have **not** been submitted to the leaderboard yet;
"position" is where the score would land among each user's best score on the public
leaderboard (checked 2026-12-07).

| Problem    | Cubes in place  | Commands | Fitness       | Would rank | Top 3 threshold |
|------------|-----------------|---------:|---------------|:----------:|-----------------|
| ISS        | 148 / 148       | 502      | **−0.989081** | 3rd        | −0.986427       |
| JWST       | 643 / 643       | 3467     | **−0.983487** | **1st**    | −0.978552       |
| Enterprise | 1472 / 1472     | 7625     | **−0.989022** | **1st**    | −0.979181       |

Best chromosomes: `results/best/ISS.npy`, `results/best/JWST.npy`, `results/best/Enterprise.npy`.

## How it works

Earlier versions of this project used random local search (simulated annealing on
random pivots), which plateaued at −0.31 on Enterprise. The current solver is a
constructive planner in `planner/`:

1. **Exact fast simulator** (`planner/sim.py`). A dense 3D id-grid replaces the
   official distance lists. It reproduces the official rules exactly (first matching
   pivot pattern, non-articulation check). `tests/test_sim.py` checks it against the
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
   With `--release`, misplaced cubes hanging off misplaced "bridge" cubes (articulation
   points) are moved away until the bridges themselves can move.
6. **Random restarts** (`scripts/search.sh`). `greedy2.py --noise` randomizes the choice
   between near-equal moves, so every seed reaches a different end state. Each seed then goes
   through the endgame. The best JWST (seed 1) and Enterprise (seed 409, warm-started from seed 102 with `--init`, finished by `excavate.py`) results came from
   this search, and ISS (seed 31) from the same script.
7. **Excavation** (`planner/excavate.py`). For holes that are sealed in, a set of cubes
   around the hole is grown until it can be dug out and refilled in a valid order (the
   peel order with the exact pivot test, reversed). A misplaced cube that cannot move at all
   is first freed by moving a neighbour ("unstick"). This placed the last JWST cube and the last
   Enterprise cubes.
8. **Post-processing.** `planner/prune.py` deletes redundant commands.

## Usage

```bash
python -m pip install -r requirements.txt   # numpy, numba, matplotlib, scipy

python main.py                               # official fitness of results/best/*.npy
python tests/test_sim.py 3000                # simulator == official model

# full pipeline for one problem (ISS | JWST | Enterprise)
python planner/greedy2.py --problem ISS --out results/archive/ISS_greedy.npy --verify
python planner/endgame.py --problem ISS --inp results/archive/ISS_greedy.npy \
                          --out results/archive/ISS_endgame.npy --release --pair --verify
python planner/prune.py   --problem ISS --inp results/archive/ISS_endgame.npy \
                          --out results/archive/ISS_pruned.npy --verify

# random-restart search: PROBLEM STEP START N NOISE PAIR_TIME (run several in parallel)
bash scripts/search.sh Enterprise 1 101 10 1.0 900   # -> results/runs_Enterprise/
# warm start: replay the first 3400 commands of an earlier run, randomize the rest
bash scripts/search.sh Enterprise 1 401 10 1.0 300 results/archive/ent_warm_g102.npy 3400

python scripts/make_submissions.py           # -> submissions/*.json
```

Rough run times on a 12-thread desktop: ISS takes seconds, JWST minutes, and Enterprise
~15–25 min for the greedy phase plus up to an hour for the endgame.

## One solver for all three problems

The code is identical for ISS, JWST and Enterprise: every script takes `--problem`
(required) and reads the data and limits (cube count, `max_cmds`, `fitness_offset`)
from `problems/<name>.json`. There is no problem-specific branch in `planner/`.
Only run settings (seed, noise, time limits, warm start) differ:

| Problem    | Winning run                                                                  | then                      |
|------------|------------------------------------------------------------------------------|---------------------------|
| ISS        | `RELEASE=0 DIG_TIME=30 bash scripts/search.sh ISS 1 31 1 1.5 120`            | –                         |
| JWST       | `RELEASE=0 bash scripts/search.sh JWST 1 1 1 1.5 600`                        | `excavate.py`, `prune.py` |
| Enterprise | seed 102: `RELEASE=0 bash scripts/search.sh Enterprise 1 102 1 1.0 900`, then seed 409 warm-started from its first 3400 commands: `bash scripts/search.sh Enterprise 1 409 1 1.0 300 results/runs_Enterprise/g_102.npy 3400` | `planner/excavate.py` |

The endgame steps have wall-clock limits (`--dig-time`, `--pair-time`), so on a slower or
busier machine a run can end slightly differently; the saved chromosomes in `results/best/`
are the reference results.

## Project structure

```
ProgrammableCubes/
├── main.py                    entry point: verifies results/best/*.npy with the official UDP
├── programmable_cubes_UDP.py  official ESA evaluator (unchanged)
├── CubeMoveset.py             official ESA pivot move set (unchanged)
├── submission_helper.py       official ESA submission helper (unchanged)
├── problems/                  problem settings (ISS, JWST, Enterprise .json)
├── data/{ISS,JWST,Enterprise} initial / target configurations (from github.com/esa/SpOC3)
├── planner/                   the solver
│   ├── sim.py                 fast grid simulator, identical to the official rules
│   ├── peel.py                fill-order feasibility (exact pivot-pattern entry test)
│   ├── greedy2.py             main constructive planner (shortest-path fills)
│   ├── endgame.py             digging / relays / bridge release for the last cubes
│   └── prune.py               removes redundant commands
├── scripts/                   search.sh (random restarts, all problems), make_submissions.py
├── analysis/                  diagnostics: analyze.py, diag2.py, diag_stuck.py, greedy_v1.py
├── tests/test_sim.py          simulator vs. official model on random commands
├── results/
│   ├── best/                  best chromosome per problem (the deliverable)
│   └── logs/                  solver logs of the winning runs (provenance)
├── submissions/               ESA Optimize upload files
└── legacy/                    first approach: random local search (−0.31 on Enterprise),
                               kept for reference; run from inside legacy/
```

`results/archive/` and `results/runs_*/` hold intermediate output and are not tracked in git.

## Next steps

- Enterprise (1st): all 1472 cubes in place.
- JWST (1st): all 643 cubes in place.
- ISS (3rd): fewer commands with every cube still in place (≤ 445 for 2nd place, ≤ 404 for 1st).
- Nothing has been submitted yet: upload `submissions/*.json` on optimize.esa.int.

## Submitting to ESA Optimize

```bash
python scripts/make_submissions.py   # writes submissions/{iss,jwst,enterprise}_submission.json
```

The script pads each solution to the full decision-vector length (`2·max_cmds + 1`),
checks the bounds, confirms with the official UDP that the padded vector has the same
fitness, and writes the file with ESA's `submission_helper.create_submission`. Upload the
JSON files on the problem pages at optimize.esa.int (you have to be logged in).
