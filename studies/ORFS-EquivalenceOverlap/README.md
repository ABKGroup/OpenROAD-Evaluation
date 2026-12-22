# Overlapping equivalence checking with physical implementation

The setting is the asynchronous equivalence-checking mode already present in ORFS, not a new solver. It starts the check at clock-tree synthesis and overlaps it with later physical work, while the clock waits for the proof before stopping.

On the June Nangate45 AES case at 48 threads, selected clock-tree through global routing targets saved 32.82%. In the later 12 CPU AES test, with proof join included and two runs per arm, time fell from 42.371 to 26.570 s, a 37.29% saving, and EQY and Kepler passed. A separate four-CPU reporting probe with EQY saved 5.91% on AES and 3.19% on SHA, even with median final waits of 26.04 and 51.13 s; Ibex was censored and no result is inferred.

## Verification

Python 3.11 · POSIX shell · repository root

```sh
python3 -B verify.py
python3 -B exercise.py
```

## Evidence

| Item | Path |
| --- | --- |
| Implementation | [source/flow/scripts/load.tcl](source/flow/scripts/load.tcl) |
| Diagnostic | [data/transfer.csv](data/transfer.csv) |
| Proof and reporting trials | [data/eqy-trials.csv](data/eqy-trials.csv) |
| Versions and archive digest | [experiment.json](experiment.json) |
| June measurements | [data/june.csv](data/june.csv) |
| Later comparisons | [data/repeats.csv](data/repeats.csv) |
| File and origin digests | [provenance.csv](provenance.csv) |
| Attribution | [NOTICE](NOTICE) |
| Project license | [LICENSE](LICENSE) |

## Scope

| Item | Definition |
| --- | --- |
| Setting or calls | `EQUIVALENCE_CHECK_ASYNC=0 / 1` |
| Exercise dependency | Tcl 8.6 (tclsh) |
| Exercise scope | Isolated logic with synthetic inputs; no chip implementation or timing benchmark. |
| ORFS base | `e0e80885a2c807020b44958ae2457171a2a3d864` |
| OpenROAD base | `88b868cd4ef34011a86290a6afe7bbcf26c070b1` |
| Replay dependency | OpenSTA `16ac05c87a2a` in both arms; original `22bdf982842a` unavailable. |
| Savings | 100 × (1 − treatment/control); range floor uses slowest treatment versus fastest control, not a confidence bound. |
| Scope | Source excerpts and recorded evidence. Full physical runs require external toolchains, libraries and design inputs. |
