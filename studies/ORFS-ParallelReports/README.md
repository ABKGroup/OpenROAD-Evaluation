# Parallel final reports under a fixed CPU allocation

Final timing, power, and power-grid reports can be split across concurrent workers in ORFS without changing the circuit. The method only parallelizes the report stage, so these numbers are report-stage timings, not whole-flow speedups.

In June, the best observed result was 28.53% less final report time for the ASAP7 SweRV wrapper on 96 threads, with a 9.61% median reduction across five included comparisons. A later controlled transfer with three repeats per arm found that four CPUs saved 4.21% to 4.65% across four designs. With forced extra grid parallelism, 12 CPUs saved 12.69% on Ibex and 14.29% on JPEG. With one CPU, report time increased by 29.58% to 59.24% in three comparisons. Final report and JSON outputs matched, but this does not claim identical parasitic files.

## Verification

Python 3.11 and Git · POSIX shell · repository root

```sh
python3 -B verify.py
python3 -B exercise.py
```

## Evidence

| Item | Path |
| --- | --- |
| Implementation | [source/after/flow/scripts/final_report.tcl](source/after/flow/scripts/final_report.tcl) |
| Diagnostic | [data/transfer.csv](data/transfer.csv) |
| Patch | [source/change.patch](source/change.patch) |
| Before | [source/before/](source/before/) |
| After | [source/after/](source/after/) |
| June repeat and margin record | [data/checks.csv](data/checks.csv) |
| Report trials | [data/report-trials.csv](data/report-trials.csv) |
| Versions and archive digest | [experiment.json](experiment.json) |
| June measurements | [data/june.csv](data/june.csv) |
| Later comparisons | [data/repeats.csv](data/repeats.csv) |
| File and origin digests | [provenance.csv](provenance.csv) |
| Attribution | [NOTICE](NOTICE) |
| Project license | [LICENSE](LICENSE) |

## Scope

| Item | Definition |
| --- | --- |
| Setting or calls | `REPORT_CHECKS_PARALLEL` |
| Exercise dependency | Tcl 8.6 (tclsh) |
| Exercise scope | Isolated logic with synthetic inputs; no chip implementation or timing benchmark. |
| Patch scope | The historical patch includes additional configuration edits. Only report-worker measurements are attributed here. |
| Inputs | Use an empty, run-specific working directory. Waiting for 6_final.spef checks existence, not generation. A previous run's file may satisfy the wait before extraction finishes. |
| Schedule test | Archived parent, child and merge Tcl excerpts with mock tools. CPU defaults: automatic checks at 48 cores, 10 MB (Nangate45) or 20 MB (ASAP7); power worker removes the old file from 60 MB. MB = 1,000,000 bytes of 6_1_fill.odb. |
| Observed | An early timing worker used the previous file when the power worker was off. Five fragments in order, but different from a serial check on current input. Clean and power-cleanup runs agreed. Missing fragments and worker errors rejected. No evidence of stale reads in June. |
| ORFS base | `e0e80885a2c807020b44958ae2457171a2a3d864` |
| OpenROAD base | `88b868cd4ef34011a86290a6afe7bbcf26c070b1` |
| Replay dependency | OpenSTA `16ac05c87a2a` in both arms; original `22bdf982842a` unavailable. |
| Savings | 100 × (1 − treatment/control); range floor uses slowest treatment versus fastest control, not a confidence bound. |
| Scope | Source excerpts and recorded evidence. Full physical runs require external toolchains, libraries and design inputs. |
