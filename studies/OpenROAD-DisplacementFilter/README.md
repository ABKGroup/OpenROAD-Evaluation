# An early displacement test for detailed placement

The patch skips scanning segments of a target row when that row's rounded bottom coordinate differs from the cell's original bottom by more than the vertical displacement limit. The cell's Y is not altered. The check is inside the random move and swap generator and uses the existing Y rounding and unchanged legal displacement limit. It is opt-in.

In June, Nangate45 JPEG at 64 threads showed 38.30% less detailed placement time, the best of the four included cases. A later 12-thread Nangate45 JPEG check used two runs per arm. Medians moved from 20.252 to 12.121 s, a 40.15% saving. Twelve transfer cases matched DEF and ODB hashes.

If the whole stage scaled like the measured local work, the estimated median reduction in whole-job time is 0.99%. This estimate is not an end-to-end measurement.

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
| Original move and swap checks | [source/manager/src/dpl/src/optimization/detailed_manager.cxx](source/manager/src/dpl/src/optimization/detailed_manager.cxx) |
| Implementation | [source/after/src/dpl/src/optimization/detailed_random.cxx](source/after/src/dpl/src/optimization/detailed_random.cxx) |
| Diagnostic | [data/projection.csv](data/projection.csv) |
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
| Necessary condition | Single-row cells in their assigned rows and segments. Swap uses the partner's bottom, not the proposed coordinate. Isolated vertical predicates with integer stand-ins and zero horizontal displacement; synthetic misalignment as negative control. No proof of identical later search. |
| Earlier timing | One thread. Four trials per arm. Geometry only. Mean time for legalization, improvement, mirroring and checks; separate process timer. |
| Setting or calls | `DPL_FAST_DISPLACEMENT_PREFILTER=1` |
| Exercise dependency | C++17 (c++) |
| Exercise scope | Isolated logic with synthetic inputs; no chip implementation or timing benchmark. |
| ORFS base | `e0e80885a2c807020b44958ae2457171a2a3d864` |
| OpenROAD base | `88b868cd4ef34011a86290a6afe7bbcf26c070b1` |
| Replay dependency | OpenSTA `16ac05c87a2a` in both arms; original `22bdf982842a` unavailable. |
| Savings | 100 × (1 − treatment/control); range floor uses slowest treatment versus fastest control, not a confidence bound. |
| Scope | Source excerpts and recorded evidence. Full physical runs require external toolchains, libraries and design inputs. |
