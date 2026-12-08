# Programmable Cubes — ESA SpOC 3

Zgjidhjet dhe zgjidhësi për sfidën **SpOC 3 – Programmable Cubes** të
[ESA Optimize](https://optimize.esa.int/challenge/spoc-3-programmable-cubes/About)
(GECCO 2024 Space Optimisation Competition).

Një grup kubesh duhet të rirregullohet nga një formë fillestare në formën e synuar
(ISS, JWST, USS Enterprise) duke përdorur **vetëm rrotullime rreth brinjëve** (*pivot*).
Kubet e të njëjtit tip janë të ndërrueshëm, grupi duhet të mbetet i lidhur pas çdo
lëvizjeje, dhe çdo komandë e ul pak rezultatin.

```
score   = 0.9 · (kube në vendin e saktë / të gjitha kubet) + 0.1 · (1 − komanda / komanda_max)
fitness = −(score − offset) / (1 − offset)          # sa më negativ, aq më mirë (më i miri: −1)
```

## Rezultatet

Të gjitha vlerat më poshtë janë llogaritur me vlerësuesin **zyrtar**
`programmable_cubes_UDP.fitness()` (`python main.py`). Zgjidhjet nuk janë ngarkuar në
ESA Optimize. Kolona "Vendi" e krahason çdo rezultat me rezultatin më të mirë të çdo
përdoruesi në leaderboard-in publik (kontrolluar më 07.12.2026).

| Problemi   | Kube në vend    | Komanda | Fitness       | Vendi     | Pragu për Top 3 |
|------------|-----------------|--------:|---------------|:---------:|-----------------|
| ISS        | 148 / 148       | 502     | **−0.989081** | 3-të      | −0.986427       |
| JWST       | 643 / 643       | 3467    | **−0.983487** | **1-rë**  | −0.978552       |
| Enterprise | 1472 / 1472     | 7625    | **−0.989022** | **1-rë**  | −0.979181       |

Kromozomet më të mira: `results/best/ISS.npy`, `results/best/JWST.npy`, `results/best/Enterprise.npy`.

## Notebook (Kaggle)

[`programmablecubes-notebook.ipynb`](programmablecubes-notebook.ipynb)
përmbledh gjithë projektin në një vend: verifikimin zyrtar të të tre zgjidhjeve, krahasimin
me leaderboard-in, figurat 3D (forma fillestare dhe rezultati), shpjegimin e metodës, një
demonstrim që e zgjidh ISS nga zero dhe testin e simulatorit. Është ekzekutuar në Kaggle
dhe në GitHub shfaqet me rezultatet e ekzekutimit.

**Në Kaggle:** *Create → New Notebook → File → Import Notebook*, zgjidh skedarin
`.ipynb`, aktivizo *Settings → Internet → On* dhe kliko *Run All*. Notebook-u e klonon
vetë këtë repository. S'ka nevojë për instalime, sepse numpy, numba, matplotlib dhe scipy
janë tashmë në Kaggle.

## Dokumentimi teknik

Raporti i plotë i projektit (në shqip), me përshkrimin e problemit, arkitekturën, algoritmet,
verifikimin dhe rezultatet: [`docs/Raport_Programmable_Cubes.docx`](docs/Raport_Programmable_Cubes.docx)
(Word) dhe [`docs/Raport_Programmable_Cubes.pdf`](docs/Raport_Programmable_Cubes.pdf) (PDF).

## Benchmark

`python scripts/benchmark.py` krahason algoritmet në të njëjtin problem: pa lëvizje, kërkim i
rastësishëm (qasja e vjetër), greedy, greedy + endgame, greedy + endgame + gërmim dhe zgjidhjen
më të mirë. Mat edhe shpejtësinë e simulatorit tonë kundrejt atij zyrtar. Rezultatet:
[`results/benchmark.md`](results/benchmark.md).

## Si funksionon

Versionet e para të projektit përdornin kërkim lokal të rastësishëm (*simulated annealing*
mbi rrotullime të rastësishme), i cili ngeci te −0.31 për Enterprise. Zgjidhësi aktual është
një planifikues konstruktiv në `planner/`:

1. **Simulator i shpejtë dhe i saktë** (`planner/sim.py`). Një rrjetë e dendur 3D zëvendëson
   listat e distancave të kodit zyrtar dhe riprodhon saktësisht rregullat zyrtare (modeli i parë
   i rrotullimit që përputhet, kontrolli i pikës së artikulimit). `tests/test_sim.py` e krahason
   me modelin zyrtar mbi mijëra komanda të rastësishme.
2. **Planifikim rruge për një kub.** Nëse kubi që lëviz nuk është pikë artikulimi, pjesa tjetër
   e grupit mbetet e palëvizur dhe e lidhur. Atëherë një BFS mbi rrotullimet e ligjshme të atij
   kubi jep vargun më të shkurtër të komandave deri te çdo qelizë e arritshme.
3. **Mbushja grabitqare** (`planner/greedy2.py`). Çdo kub i gabuar dhe i lëvizshëm kërkon
   vrimën bosh më të afërt të tipit të vet, dhe ekzekutohet çifti (kub, vrimë) me rrugën më
   të shkurtër.
4. **Kontrolli i renditjes së mbushjes** (`planner/peel.py`). Një qelizë mund të mbushet vetëm
   nëse përputhet me një nga 48 modelet e rrotullimit. Një vrimë mbushet vetëm nëse kjo nuk i
   bën vrimat e tjera të pambushshme më vonë ("qërim" i caktit në të kundërt).
5. **Faza e fundit** (`planner/endgame.py`). Për vrimat e bllokuara, kubet që pengojnë (edhe
   ato të sakta) largohen ose kalojnë në një vrimë tjetër. Pastaj mbushet vrima dhe rimbushet
   qeliza e gërmuar. Një plan pranohet vetëm nëse rritet numri i kubeve të sakta. Fillimisht
   provohet gërmimi i një kubi, pastaj i dy kubeve.
   Me `--release`, kubet e gabuara që varen nga "ura" të gabuara (pika artikulimi) largohen
   derisa vetë urat të mund të lëvizin.
6. **Kërkimi me seed të ndryshme** (`scripts/search.sh`). `greedy2.py --noise` e bën të
   rastësishme zgjedhjen midis lëvizjeve pothuajse të barabarta, kështu që çdo seed arrin në
   gjendje përfundimtare tjetër. Çdo seed kalon pastaj nëpër fazën e fundit. Rezultatet më të
   mira për JWST (seed 1) dhe Enterprise (seed 409, i nisur nga seed 102 me `--init` dhe i
   përfunduar me `excavate.py`) dolën nga ky kërkim. ISS (seed 31) doli nga i njëjti skript.
7. **Gërmimi** (`planner/excavate.py`). Për vrimat e mbyllura nga të gjitha anët, rritet një
   bashkësi kubesh rreth vrimës derisa ajo të mund të gërmohet dhe të rimbushet në renditje të
   vlefshme (renditja e qërimit me testin e saktë të rrotullimit, në të kundërt). Një kub i
   gabuar që s'mund të lëvizë fare lirohet më parë duke lëvizur një fqinj ("unstick"). Kështu u
   vendosën kubi i fundit i JWST-së dhe kubet e fundit të Enterprise-it.
8. **Pastrimi** (`planner/prune.py`). Fshihen komandat e tepërta.

## Përdorimi

```bash
python -m pip install -r requirements.txt   # numpy, numba, matplotlib, scipy

python main.py                               # fitness-i zyrtar i results/best/*.npy
python tests/test_sim.py 3000                # simulatori == modeli zyrtar

# gjithë procesi për një problem (ISS | JWST | Enterprise)
python planner/greedy2.py --problem ISS --out results/archive/ISS_greedy.npy --verify
python planner/endgame.py --problem ISS --inp results/archive/ISS_greedy.npy \
                          --out results/archive/ISS_endgame.npy --release --pair --verify
python planner/prune.py   --problem ISS --inp results/archive/ISS_endgame.npy \
                          --out results/archive/ISS_pruned.npy --verify

# kërkimi me seed: PROBLEMI HAPI FILLIMI N ZHURMA PAIR_TIME (mund të nisen disa paralelisht)
bash scripts/search.sh Enterprise 1 101 10 1.0 900   # -> results/runs_Enterprise/
# nisja nga pika e ndërmjetme: përsërit 3400 komandat e para të një ekzekutimi të mëparshëm
bash scripts/search.sh Enterprise 1 401 10 1.0 300 results/archive/ent_warm_g102.npy 3400

python scripts/make_submissions.py           # -> submissions/*.json
```

Kohëzgjatja e përafërt në një kompjuter me 12 thread-e: ISS disa sekonda, JWST disa minuta,
Enterprise ~15–25 min për fazën kryesore dhe deri në një orë për fazën e fundit.

## I njëjti zgjidhës për të tre problemet

Kodi është identik për ISS, JWST dhe Enterprise. Çdo skript kërkon `--problem`
(i detyrueshëm) dhe i lexon të dhënat dhe kufijtë (numrin e kubeve, `max_cmds`,
`fitness_offset`) nga `problems/<emri>.json`. Në `planner/` nuk ka asnjë degë të veçantë
për ndonjë problem. Ndryshojnë vetëm parametrat e ekzekutimit (seed, zhurma, kufijtë e kohës,
nisja nga pika e ndërmjetme):

| Problemi   | Ekzekutimi fitues                                                            | pastaj                    |
|------------|------------------------------------------------------------------------------|---------------------------|
| ISS        | `RELEASE=0 DIG_TIME=30 bash scripts/search.sh ISS 1 31 1 1.5 120`            | –                         |
| JWST       | `RELEASE=0 bash scripts/search.sh JWST 1 1 1 1.5 600`                        | `excavate.py`, `prune.py` |
| Enterprise | seed 102: `RELEASE=0 bash scripts/search.sh Enterprise 1 102 1 1.0 900`, pastaj seed 409 i nisur nga 3400 komandat e tij të para: `bash scripts/search.sh Enterprise 1 409 1 1.0 300 results/runs_Enterprise/g_102.npy 3400` | `planner/excavate.py` |

Hapat e fazës së fundit kanë kufij kohe (`--dig-time`, `--pair-time`). Prandaj në një
kompjuter më të ngadaltë ose më të ngarkuar, një ekzekutim mund të përfundojë pak ndryshe.
Kromozomet e ruajtura te `results/best/` janë rezultatet referuese.

## Struktura e projektit

```
ProgrammableCubes/
├── main.py                    pika hyrëse: verifikon results/best/*.npy me UDP-në zyrtare
├── programmablecubes-notebook.ipynb  notebook-u i ekzekutuar në Kaggle
├── docs/                      raporti teknik (Word dhe PDF)
├── programmable_cubes_UDP.py  vlerësuesi zyrtar i ESA-s (i pandryshuar)
├── CubeMoveset.py             grupi zyrtar i lëvizjeve të ESA-s (i pandryshuar)
├── submission_helper.py       ndihmësi zyrtar i ESA-s për dorëzim (i pandryshuar)
├── problems/                  cilësimet e problemeve (ISS, JWST, Enterprise .json)
├── data/{ISS,JWST,Enterprise} konfigurimet fillestare / të synuara (nga github.com/esa/SpOC3)
├── planner/                   zgjidhësi
│   ├── sim.py                 simulator i shpejtë me rrjetë, identik me rregullat zyrtare
│   ├── peel.py                renditja e mbushjes (testi i saktë i hyrjes me modelet e rrotullimit)
│   ├── greedy2.py             planifikuesi kryesor konstruktiv (mbushje me rrugën më të shkurtër)
│   ├── endgame.py             gërmim / zhvendosje / lirim i urave për kubet e fundit
│   ├── excavate.py            gërmimi i vrimave të mbyllura dhe lirimi i kubeve të ngecura
│   └── prune.py               heq komandat e tepërta
├── scripts/                   search.sh (kërkimi me seed), benchmark.py, make_submissions.py
├── analysis/                  diagnostikim: analyze.py, diag2.py, diag_stuck.py, greedy_v1.py
├── tests/test_sim.py          simulatori kundrejt modelit zyrtar mbi komanda të rastësishme
├── results/
│   ├── best/                  kromozomi më i mirë për çdo problem (zgjidhja përfundimtare)
│   └── logs/                  log-et e ekzekutimeve fituese (prejardhja e rezultateve)
├── submissions/               zgjidhjet në formatin e ngarkimit të ESA Optimize
└── legacy/                    qasja e parë: kërkim lokal i rastësishëm (−0.31 te Enterprise),
                               e ruajtur për krahasim; ekzekutohet nga brenda legacy/
```

`results/archive/` dhe `results/runs_*/` përmbajnë rezultate të ndërmjetme dhe nuk ruhen në git.

## Hapat e mundshëm të mëtejshëm

- Enterprise (1-rë): të 1472 kubet janë në vend.
- JWST (1-rë): të 643 kubet janë në vend.
- ISS (3-të): më pak komanda, me të gjitha kubet ende në vend (≤ 445 për vendin e 2-të, ≤ 404 për të 1-rin).

## Formati i dorëzimit në ESA Optimize

```bash
python scripts/make_submissions.py   # krijon submissions/{iss,jwst,enterprise}_submission.json
```

Skripti e plotëson çdo zgjidhje deri në gjatësinë e plotë të vektorit të vendimit
(`2·max_cmds + 1`), kontrollon kufijtë, konfirmon me UDP-në zyrtare që vektori i plotësuar ka
të njëjtin fitness, dhe e shkruan skedarin me `submission_helper.create_submission` të ESA-s.
Skedarët janë në formatin që pranon platforma, por nuk janë ngarkuar.
