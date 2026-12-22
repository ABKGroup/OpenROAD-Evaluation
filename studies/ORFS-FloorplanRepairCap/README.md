# Bounding setup repair during floorplanning

The patch limits iterations of setup repair during floorplanning only. The repair sequence and the settings of later stages are unchanged. The limit is unset by default and was set to 20 iterations in the test.

In June, on the SweRV wrapper (8 cores), the ratio of default time to capped time for floorplan repair was 1.2306 on Nangate45 and 1.2263 on ASAP7. The June record reports matching ODB and SDC outputs. These are local repair-stage ratios, not whole-flow speedups. Longer-interval ratios were 1.0015 and 1.0029, showing no demonstrated gain for the flow; only historical aggregate evidence is available.

## Verification

Python 3.11 and Git · POSIX shell · repository root

```sh
python3 -B verify.py
python3 -B exercise.py
```

## Evidence

| Item | Path |
| --- | --- |
| Implementation | [source/after/flow/scripts/floorplan.tcl](source/after/flow/scripts/floorplan.tcl) |
| Diagnostic | [data/context.json](data/context.json) |
| Patch | [source/change.patch](source/change.patch) |
| Before | [source/before/](source/before/) |
| After | [source/after/](source/after/) |
| Versions and archive digest | [experiment.json](experiment.json) |
| June measurements | [data/june.csv](data/june.csv) |
| File and origin digests | [provenance.csv](provenance.csv) |
| Attribution | [NOTICE](NOTICE) |
| Project license | [LICENSE](LICENSE) |

## Scope

| Item | Definition |
| --- | --- |
| Setting or calls | `FLOORPLAN_REPAIR_MAX_ITERATIONS=20` |
| Exercise dependency | Tcl 8.6 (tclsh) |
| Exercise scope | Isolated logic with synthetic inputs; no chip implementation or timing benchmark. |
| Scope | Separate floorplan-only study, outside the eleven selected module comparisons. |
| ORFS base | `e0e80885a2c807020b44958ae2457171a2a3d864` |
| OpenROAD base | `88b868cd4ef34011a86290a6afe7bbcf26c070b1` |
| Scope | Source excerpts and recorded evidence. Full physical runs require external toolchains, libraries and design inputs. |
