# Benchmark: krahasimi i algoritmeve

Gjeneruar me `python scripts/benchmark.py`. Fitness-i llogaritet me vlerësuesin zyrtar të ESA-s (sa më afër −1, aq më mirë). Koha është matur në të njëjtin kompjuter.

## ISS

| Algoritmi | Kube në vend | Komanda | Fitness | Koha | Vendi (krahasuar me top 3) |
|---|---|---:|---:|---:|:---:|
| Pa lëvizje | 22/148 (14.9%) | 0 | 0.000000 | 0 s | jashtë top 3 |
| Kërkim i rastësishëm | 52/148 (35.1%) | 140 | -0.235050 | 20 s | jashtë top 3 |
| Greedy (greedy2.py) | 140/148 (94.6%) | 466 | -0.926372 | 3 s | jashtë top 3 |
| Greedy + endgame | 148/148 (100.0%) | 554 | -0.987949 | 9 s | **3** |
| Greedy + endgame + gërmim | 148/148 (100.0%) | 554 | -0.987949 | 11 s | **3** |
| Zgjidhja më e mirë (kërkim me seed) | 148/148 (100.0%) | 502 | -0.989081 | – | **3** |

Top 3 në leaderboard: -0.991190, -0.990299, -0.986427.  
Simulatori: **8 µs** për komandë (ynë) kundrejt **32 µs** (zyrtar), pra **4.1× më i shpejtë**.

## Vërejtje

- *Kërkim i rastësishëm* riprodhon idenë e qasjes së parë (`legacy/`) me simulatorin e shpejtë dhe një buxhet kohe fiks.
- *Zgjidhja më e mirë* vjen nga kërkimi me shumë seed (`scripts/search.sh`), i cili zgjat shumë më gjatë se një ekzekutim i vetëm; prandaj koha nuk jepet.
- Hapat e fazës së fundit kanë kufij kohe, prandaj në kompjuterë të tjerë rezultatet mund të ndryshojnë pak.
