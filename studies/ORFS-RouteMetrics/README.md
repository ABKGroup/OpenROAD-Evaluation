# Timing metrics before the global routing database is closed

A consumer needs four global-routing numbers: setup and hold worst slack and total negative slack (TNS). This method writes those values before the process exits, so the database does not need to be loaded again just to report them. The routing algorithm is unchanged. In June, ASAP7 JPEG with 64 threads used 4.31% less time at this reporting boundary.

A later check on ASAP7 JPEG with 12 threads showed a 7.80% saving when no separate report was required. The output databases matched, but setup TNS was -11,616.7 ps in memory versus -11,370.2 ps after reload. This is a reporting-boundary saving, not faster routing. On Nangate45, the AES design saved 35.89% on the four-field path, while keeping the full report cost 1.32% extra.

## Verification

Python 3.11 and Git · POSIX shell · repository root

```sh
python3 -B verify.py
python3 -B exercise.py
```

## Evidence

| Item | Path |
| --- | --- |
| Implementation | [source/after/flow/scripts/global_route_export.tcl](source/after/flow/scripts/global_route_export.tcl) |
| Diagnostic | [data/details.csv](data/details.csv) |
| Patch | [source/change.patch](source/change.patch) |
| Before | [source/before/](source/before/) |
| After | [source/after/](source/after/) |
| Four-field trials | [data/grt-trials.csv](data/grt-trials.csv) |
| Full report trials | [data/metrics-trials.csv](data/metrics-trials.csv) |
| Versions and archive digest | [experiment.json](experiment.json) |
| June measurements | [data/june.csv](data/june.csv) |
| Later comparisons | [data/repeats.csv](data/repeats.csv) |
| File and origin digests | [provenance.csv](provenance.csv) |
| Attribution | [NOTICE](NOTICE) |
| Project license | [LICENSE](LICENSE) |

## Scope

| Item | Definition |
| --- | --- |
| Setting or calls | `report_worst_slack_metric / report_tns_metric` |
| Exercise dependency | Tcl 8.6 (tclsh) |
| Exercise scope | Isolated logic with synthetic inputs; no chip implementation or timing benchmark. |
| Transfer clocks | Reload process elapsed vs. in-memory calls; full report alone vs. full report plus measured incremental calls. Both are cost models. |
| ORFS base | `e0e80885a2c807020b44958ae2457171a2a3d864` |
| OpenROAD base | `88b868cd4ef34011a86290a6afe7bbcf26c070b1` |
| Replay dependency | OpenSTA `16ac05c87a2a` in both arms; original `22bdf982842a` unavailable. |
| Savings | 100 × (1 − treatment/control); range floor uses slowest treatment versus fastest control, not a confidence bound. |
| Scope | Source excerpts and recorded evidence. Full physical runs require external toolchains, libraries and design inputs. |
