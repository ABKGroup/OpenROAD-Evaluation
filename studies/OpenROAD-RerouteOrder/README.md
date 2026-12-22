# Seeded reroute ordering in detailed routing

The detailed router reroute list can include randomized swaps through the existing OR_K setting. OR_SEED is fixed at 17 and K is selected by design. In June, 192-thread Nangate45 SweRV wrapper runs at K=0.05 showed 22.72% lower detailed route time. Six selected comparisons had a median reduction of 10.21%.

A later ASAP7 JPEG run at 12 threads and K=0.10 had a median time decrease from 562.551 to 558.804 seconds, or 0.67%, with zero final route violations. Wirelength fell by 2 micrometres, and vias fell from 396,828 to 396,775. The routing was not identical. The designs, parameter values, and hardware differ, and these results provide no estimate across seeds.

## Verification

Python 3.11 · POSIX shell · repository root

```sh
python3 -B verify.py
python3 -B exercise.py
```

## Evidence

| Item | Path |
| --- | --- |
| Implementation | [source/src/drt/src/dr/FlexDR_maze.cpp](source/src/drt/src/dr/FlexDR_maze.cpp) |
| Diagnostic | [data/routes.csv](data/routes.csv) |
| June thresholds | [data/gates.csv](data/gates.csv) |
| Versions and archive digest | [experiment.json](experiment.json) |
| June measurements | [data/june.csv](data/june.csv) |
| Later comparisons | [data/repeats.csv](data/repeats.csv) |
| File and origin digests | [provenance.csv](provenance.csv) |
| Attribution | [NOTICE](NOTICE) |
| Project license | [LICENSE](LICENSE) |

## Scope

| Item | Definition |
| --- | --- |
| Setting or calls | `OR_SEED=17; OR_K by design` |
| Exercise dependency | C++17 (c++) |
| Exercise scope | Isolated logic with synthetic inputs; no chip implementation or timing benchmark. |
| ORFS base | `e0e80885a2c807020b44958ae2457171a2a3d864` |
| OpenROAD base | `88b868cd4ef34011a86290a6afe7bbcf26c070b1` |
| Replay dependency | OpenSTA `16ac05c87a2a` in both arms; original `22bdf982842a` unavailable. |
| Savings | 100 × (1 − treatment/control); range floor uses slowest treatment versus fastest control, not a confidence bound. |
| Scope | Source excerpts and recorded evidence. Full physical runs require external toolchains, libraries and design inputs. |
