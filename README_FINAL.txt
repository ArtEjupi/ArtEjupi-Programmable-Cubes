ESA Programmable Cubes - Enterprise
===================================

This project contains the Enterprise instance data, the official ESA movement
and fitness evaluator, the saved best chromosome, and local optimization code.

Run the saved solution:
    python main.py
    python verify_official.py

Run the saved-result tests:
    python -m src.test_optimization
    python -m src.test_connectivity

Continue optimization (each run saves a new best immediately):
    python optimize_advanced.py --steps 180 --seed 20261231

Optional optimizer parameters:
    --steps 180
    --seed 20261231
    --trials 6
    --elite-fraction 0.20
    --elite-probability 0.95

Dependencies:
    python -m pip install -r requirements.txt

Latest locally verified result:
- Normalized score: 0.307605446009
- Leaderboard objective / UDP fitness: -0.307605446009
- Cube match: 47.0109%
- Commands: 4011
- Connected: True (1472/1472)

The objective is minimized, so a more negative UDP fitness is better.
The local result has not been submitted to ESA Optimize. Its rank is therefore
only an estimate from inserting the local score into the public leaderboard,
not an official ranking. The current local score remains below the public
Top 6 scores and is not a Top 3 result.
