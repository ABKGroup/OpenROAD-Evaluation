# When can design repair be skipped?

The guard skips ordinary design repair when the maximum slew, capacitance and fanout checks show no actionable negative slack; if these checks fail, it falls back to repair. This guard depends on electrical checks, not timing slack.

In June, the best reported time reduction was 35.25% over 21 scopes with 16 threads; that is an aggregate. A later check on one different input set, ASAP7 JPEG at 12 threads, gave 39.62% less time and matching outputs, but it does not verify the aggregate.

Skipping was allowed on two of ten inputs. On Pico130 with a 20% capacitance margin, repair added nine buffers that the check skipped. At zero capacitance margin, the DEF matched, independent of a 0% or 15% slew margin. The check can miss the margin used by proactive repair.

## Verification

Python 3.11 and Git · POSIX shell · repository root

```sh
python3 -B verify.py
python3 -B dec18.py
python3 -B exercise.py
```

## Evidence

| Item | Path |
| --- | --- |
| Earlier port study | [data/dec18/](data/dec18/) |
| Implementation | [source/after/flow/scripts/resize.tcl](source/after/flow/scripts/resize.tcl) |
| Diagnostic | [data/margins.csv](data/margins.csv) |
| Patch | [source/change.patch](source/change.patch) |
| Before | [source/before/](source/before/) |
| After | [source/after/](source/after/) |
| Versions and archive digest | [experiment.json](experiment.json) |
| June measurements | [data/june.csv](data/june.csv) |
| Later comparisons | [data/repeats.csv](data/repeats.csv) |
| File and origin digests | [provenance.csv](provenance.csv) |
| Attribution | [NOTICE](NOTICE) |
| Project license | [LICENSE](LICENSE) |

## Scope

| Item | Definition |
| --- | --- |
| Earlier port | December 18, OpenROAD 26Q3-42-g85706b80fd. Overlapping checkpoint labels; separate timing boundary. |
| Earlier guard | 11 proposed skips in the primary probe plus three in a supplemental check. Repair changed seven and three DEFs, respectively. |
| Setting or calls | `ORFS_RESIZE_FAST_PATH=no_actionable_drv_skip` |
| Exercise dependency | Tcl 8.6 (tclsh) |
| Exercise scope | Isolated logic with synthetic inputs; no chip implementation or timing benchmark. |
| ORFS base | `e0e80885a2c807020b44958ae2457171a2a3d864` |
| OpenROAD base | `88b868cd4ef34011a86290a6afe7bbcf26c070b1` |
| Replay dependency | OpenSTA `16ac05c87a2a` in both arms; original `22bdf982842a` unavailable. |
| Savings | 100 × (1 − treatment/control); range floor uses slowest treatment versus fastest control, not a confidence bound. |
| Scope | Source excerpts and recorded evidence. Full physical runs require external toolchains, libraries and design inputs. |
