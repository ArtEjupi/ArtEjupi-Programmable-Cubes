"""Benchmark: krahasimi i algoritmeve për ISS, JWST dhe Enterprise.

Për çdo problem krahasohen:
  1. Pa lëvizje                  (pika e nisjes, fitness 0)
  2. Kërkim i rastësishëm        (ideja e qasjes së vjetër te legacy/, me buxhet kohe)
  3. Greedy                      (planner/greedy2.py)
  4. Greedy + endgame            (planner/endgame.py)
  5. Greedy + endgame + gërmim   (planner/excavate.py)
  6. Zgjidhja më e mirë          (kërkimi me seed, results/best/)
dhe shpejtësia e simulatorit tonë kundrejt atij zyrtar të ESA-s.

Fitness-i i çdo rezultati llogaritet me vlerësuesin zyrtar programmable_cubes_UDP.

Ekzekutimi (nga dosja kryesore e projektit):
    python scripts/benchmark.py                       # ISS dhe JWST (~15-25 min)
    python scripts/benchmark.py --problems ISS        # vetëm ISS (~1 min)
    python scripts/benchmark.py --problems ISS JWST Enterprise   # me Enterprise (~1 orë e më shumë)
Rezultati: results/benchmark.md dhe results/benchmark.json
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
from planner.sim import Grid, OFF, official_fitness  # noqa: E402
from programmable_cubes_UDP import ProgrammableCubes  # noqa: E402

OUT = ROOT / "results" / "archive" / "benchmark"
LEADERBOARD = {  # rezultati më i mirë i çdo përdoruesi, leaderboard-i publik (07.12.2026)
    "ISS": [-0.991190, -0.990299, -0.986427],
    "JWST": [-0.981553, -0.981477, -0.978552],
    "Enterprise": [-0.986096, -0.984834, -0.979181],
}
RANDOM_BUDGET = {"ISS": 20, "JWST": 60, "Enterprise": 120}   # sekonda


def load(problem):
    setup = json.loads((ROOT / "problems" / f"{problem}.json").read_text())
    d = ROOT / setup["path"]
    arr = [np.load(d / f"{n}.npy") for n in ("Initial_Config", "Initial_Cube_Types",
                                              "Target_Config", "Target_Cube_Types")]
    return setup, arr


def stats(problem, chrom, arr):
    """(kube të sakta, komanda, fitness zyrtar) për një kromozom."""
    g = Grid(*arr)
    end = int(np.where(chrom == -1)[0][0]) // 2
    for k in range(end):
        g.try_move(int(chrom[2 * k]), int(chrom[2 * k + 1]))
    return g.n_correct(), end, official_fitness(chrom, problem)


def run_cmd(args):
    t0 = time.time()
    r = subprocess.run([sys.executable] + args, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{' '.join(args)} failed:\n{r.stderr[-1500:]}")
    return time.time() - t0


def random_search(problem, arr, budget, seed=0):
    """Kërkim lokal i rastësishëm: kub dhe lëvizje e rastësishme; pranohet nëse rrit
    numrin e kubeve të sakta, ose e mban të njëjtë dhe e afron kubin te një qelizë
    e synuar e tipit të vet (ideja e optimizuesit të vjetër te legacy/)."""
    rng = np.random.default_rng(seed)
    g = Grid(*arr)
    tgt = {t: np.asarray(arr[2])[np.asarray(arr[3]) == t] + OFF for t in np.unique(arr[3])}

    def dist(i):
        return int(np.min(np.abs(tgt[int(g.ctype[i])] - g.pos[i]).sum(1)))

    cmds, nc = [], g.n_correct()
    t0 = time.time()
    while time.time() - t0 < budget:
        i, m = int(rng.integers(g.n)), int(rng.integers(6))
        if g.correct(i):
            continue
        old_pos, d0 = g.pos[i].copy(), dist(i)
        if not g.try_move(i, m):
            continue
        nc1 = g.n_correct()
        if nc1 > nc or (nc1 == nc and dist(i) < d0):
            cmds.append((i, m))
            nc = nc1
        else:  # kthe lëvizjen mbrapsht (vendos kubin në pozicionin e vjetër)
            p = g.pos[i]
            g.grid[p[0], p[1], p[2]] = -1
            g.pos[i] = old_pos
            g.grid[old_pos[0], old_pos[1], old_pos[2]] = i
    chrom = np.array([v for c in cmds for v in c] + [-1], dtype=np.int64)
    return chrom, time.time() - t0


def simulator_speed(arr, n=2000, seed=1):
    """Koha për komandë: simulatori ynë kundrejt atij zyrtar (të njëjtat komanda)."""
    rng = np.random.default_rng(seed)
    cmds = [(int(rng.integers(len(arr[0]))), int(rng.integers(6))) for _ in range(n)]
    g = Grid(*arr)
    g.try_move(0, 0)                       # kompilimi i numba-s jashtë matjes
    g = Grid(*arr)
    t0 = time.time()
    for i, m in cmds:
        g.try_move(i, m)
    ours = (time.time() - t0) / n
    off = ProgrammableCubes(arr[0].copy())
    off.apply_single_update_step(0, 0)
    off = ProgrammableCubes(arr[0].copy())
    t0 = time.time()
    for i, m in cmds:
        off.apply_single_update_step(i, m)
    official = (time.time() - t0) / n
    assert np.array_equal(g.pos - OFF, off.cube_position), "simulatorët nuk përputhen"
    return ours, official


def bench(problem, args):
    setup, arr = load(problem)
    n = setup["num_cubes"]
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []

    def add(name, chrom, secs, note=""):
        c, k, f = stats(problem, chrom, arr)
        rows.append({"algoritmi": name, "kube": c, "n": n, "komanda": k, "fitness": f,
                     "koha_s": secs, "shenim": note})
        f = f + 0.0  # -0.0 -> 0.0
        rows[-1]["fitness"] = f
        tt = "      –" if secs != secs else f"{secs:6.1f}s"
        print(f"  {name:<38} {c:>5}/{n:<5} komanda={k:<6} fitness={f:.6f}  koha={tt}", flush=True)

    print(f"\n=== {problem} ===", flush=True)
    add("Pa lëvizje", np.array([-1]), 0.0)

    chrom, secs = random_search(problem, arr, RANDOM_BUDGET[problem])
    add("Kërkim i rastësishëm", chrom, secs, f"buxhet {RANDOM_BUDGET[problem]} s")

    g_out, e_out, x_out = (OUT / f"{problem}_{s}.npy" for s in ("greedy", "endgame", "excavate"))
    t = run_cmd(["planner/greedy2.py", "--problem", problem, "--out", str(g_out)])
    add("Greedy (greedy2.py)", np.load(g_out), t)

    t2 = run_cmd(["planner/endgame.py", "--problem", problem, "--inp", str(g_out), "--out", str(e_out),
                  "--release", "--pair", "--dig-time", str(args.dig_time), "--pair-time", str(args.pair_time)])
    add("Greedy + endgame", np.load(e_out), t + t2)

    t3 = run_cmd(["planner/excavate.py", "--problem", problem, "--inp", str(e_out), "--out", str(x_out),
                  "--time", str(args.excavate_time)])
    add("Greedy + endgame + gërmim", np.load(x_out), t + t2 + t3)

    add("Zgjidhja më e mirë (kërkim me seed)", np.load(ROOT / "results" / "best" / f"{problem}.npy"),
        float("nan"), "shumë seed paralelisht + gërmim + pastrim")

    ours, official = simulator_speed(arr)
    print(f"  simulatori: ynë {ours*1e6:.0f} µs/komandë, zyrtar {official*1e6:.0f} µs/komandë "
          f"-> {official/ours:.1f}x më i shpejtë", flush=True)
    return {"problem": problem, "rows": rows, "sim_ours_us": ours * 1e6, "sim_official_us": official * 1e6,
            "leaderboard_top3": LEADERBOARD[problem]}


def rank(f, top3):
    return 1 + sum(v < f for v in top3) if f <= top3[-1] else None


def write_md(results, path):
    L = ["# Benchmark: krahasimi i algoritmeve", "",
         "Gjeneruar me `python scripts/benchmark.py`. Fitness-i llogaritet me vlerësuesin zyrtar "
         "të ESA-s (sa më afër −1, aq më mirë). Koha është matur në të njëjtin kompjuter.", ""]
    for r in results:
        P = r["problem"]
        L += [f"## {P}", "",
              "| Algoritmi | Kube në vend | Komanda | Fitness | Koha | Vendi (krahasuar me top 3) |",
              "|---|---|---:|---:|---:|:---:|"]
        for x in r["rows"]:
            rk = rank(x["fitness"], r["leaderboard_top3"])
            secs = "–" if x["koha_s"] != x["koha_s"] else f"{x['koha_s']:.0f} s"
            L.append(f"| {x['algoritmi']} | {x['kube']}/{x['n']} ({100*x['kube']/x['n']:.1f}%) | {x['komanda']} | "
                     f"{x['fitness']:.6f} | {secs} | {('**' + str(rk) + '**') if rk else 'jashtë top 3'} |")
        L += ["", f"Top 3 në leaderboard: {', '.join(f'{v:.6f}' for v in r['leaderboard_top3'])}.  ",
              f"Simulatori: **{r['sim_ours_us']:.0f} µs** për komandë (ynë) kundrejt "
              f"**{r['sim_official_us']:.0f} µs** (zyrtar), pra **{r['sim_official_us']/r['sim_ours_us']:.1f}× më i shpejtë**.", ""]
    L += ["## Vërejtje", "",
          "- *Kërkim i rastësishëm* riprodhon idenë e qasjes së parë (`legacy/`) me simulatorin e shpejtë dhe një buxhet kohe fiks.",
          "- *Zgjidhja më e mirë* vjen nga kërkimi me shumë seed (`scripts/search.sh`), i cili zgjat shumë më gjatë se një ekzekutim i vetëm; prandaj koha nuk jepet.",
          "- Hapat e fazës së fundit kanë kufij kohe, prandaj në kompjuterë të tjerë rezultatet mund të ndryshojnë pak.", ""]
    path.write_text("\n".join(L), encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--problems", nargs="+", default=["ISS", "JWST"], choices=["ISS", "JWST", "Enterprise"])
    ap.add_argument("--dig-time", type=float, default=30)
    ap.add_argument("--pair-time", type=float, default=120)
    ap.add_argument("--excavate-time", type=float, default=600)
    args = ap.parse_args()
    results = []
    old = ROOT / "results" / "benchmark.json"
    if old.exists():  # ruaj problemet që nuk ekzekutohen tani
        prev = {r["problem"]: r for r in json.loads(old.read_text(encoding="utf-8"))}
    else:
        prev = {}
    for P in args.problems:
        prev[P] = bench(P, args)
    results = [prev[P] for P in ("ISS", "JWST", "Enterprise") if P in prev]
    old.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    write_md(results, ROOT / "results" / "benchmark.md")
    print("\nU ruajt: results/benchmark.md, results/benchmark.json")


if __name__ == "__main__":
    main()
