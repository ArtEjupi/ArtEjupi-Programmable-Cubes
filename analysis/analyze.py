"""Geometry analysis of the Enterprise instance (initial vs target)."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from pathlib import Path

D = Path(__file__).resolve().parent.parent / "data" / "Enterprise"
ini = np.load(D / "Initial_Config.npy")
it = np.load(D / "Initial_Cube_Types.npy")
tgt = np.load(D / "Target_Config.npy")
tt = np.load(D / "Target_Cube_Types.npy")

print("initial bbox", ini.min(0), ini.max(0))
print("target  bbox", tgt.min(0), tgt.max(0))
S_i = {tuple(p) for p in ini}
S_t = {tuple(p) for p in tgt}
print("shared positions", len(S_i & S_t), "of", len(ini))

tot = 0
for t in range(10):
    a = ini[it == t]; b = tgt[tt == t]
    C = np.abs(a[:, None, :] - b[None, :, :]).sum(-1)
    r, c = linear_sum_assignment(C)
    cost = C[r, c]
    tot += cost.sum()
    print(f"type {t}: n={len(a)} L1 assign={cost.sum()} already ok={(cost==0).sum()} max={cost.max()}")
print("total L1 assignment", tot)

# per-layer counts
for name, P in (("initial", ini), ("target", tgt)):
    for ax in range(3):
        vals, cnt = np.unique(P[:, ax], return_counts=True)
        print(name, "axis", ax, dict(zip(vals.tolist(), cnt.tolist())))
