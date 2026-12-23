# Linear programming for local standard-cell placement

The method optimizes local standard-cell positions with a linear program, rounds the result to rows and sites, and applies it before incremental detailed placement. In June, the measured GCD interval fell from 18.770 to 15.685 s, a 16.44% reduction against a separately collected baseline; this was flow metadata, not detailed placement, and used prepared locations with plan generation uncharged.

A later GCD check found all 570 regenerated commands identical, and the saved script reduced RTL-to-report time by 8.08%. For Nangate45 JPEG, detailed placement saved 7.570 s, but global routing added 3.990 s and detailed routing added 8.135 s. Placement through final report took 797.067 s for control and 801.652 s with the change, despite 1,388 micrometers less wire.

## Verification

Python 3.11 · POSIX shell · repository root

```sh
python3 -B verify.py
python3 -B solver_times.py

python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
PYTHONPATH=bridge .venv/bin/python -B -m pytest -q -p no:cacheprovider bridge/tests
.venv/bin/python -B rounding.py --orders
```

## Evidence

| Item | Path |
| --- | --- |
| Extraction | [bridge/orfs/extract_dpl.py](bridge/orfs/extract_dpl.py) |
| Optimization | [bridge/solvers/lp.py](bridge/solvers/lp.py) |
| Realization | [bridge/orfs/apply_dpl.py](bridge/orfs/apply_dpl.py) |
| Recorded actions | [actions/](actions/) |
| Diagnostic | [data/deltas.csv](data/deltas.csv) |
| Transfer runs | [data/flows.csv](data/flows.csv) |
| Solver timings | [data/solvers.csv](data/solvers.csv) |
| Historical variation | [data/noise.csv](data/noise.csv) |
| Preparation steps | [data/preparation.csv](data/preparation.csv) |
| June solver inputs and observations | [data/solver-june/](data/solver-june/) |
| Solver summaries | [solver_times.py](solver_times.py) |
| Rebuilt GCD coefficients and saved solution | [data/rounding/](data/rounding/) |
| Rounding and column permutations | [rounding.py](rounding.py) |
| Later CPU sensitivity | [data/rounding/orders.csv](data/rounding/orders.csv) |
| Versions and archive digest | [experiment.json](experiment.json) |
| June measurements | [data/june.csv](data/june.csv) |
| Later comparisons | [data/repeats.csv](data/repeats.csv) |
| File and origin digests | [provenance.csv](provenance.csv) |
| Attribution | [NOTICE](NOTICE) |
| Project license | [LICENSE](LICENSE) |

## Scope

| Item | Definition |
| --- | --- |
| Clock | June metadata, rebuilt RTL-to-report and transfer intervals are distinct. Prepared plans exclude generation time. |
| Actions | June Tcl paths adapted; instance and master names depend on the input checkpoint. Not portable scripts for arbitrary designs. |
| Units | Transfer deltas = treatment minus control. Seconds, ps, mW, micrometers, square micrometers. |
| Solver scope | CPU tests only. Original GPU runs require compatible GPU hardware and a separate solver installation. |
| GCD rounding | Reconstruct the 34,200-variable LP from the projected placement maps. Replay the saved solution and compare every selected index, coordinate and command. Alternating row orientations and zero padding are specific to this fixture. |
| Order sensitivity | Reorder solver columns only; undo the permutation before rounding. SciPy 1.13.1, HiGHS, 1e-9 tolerance. First five solves: original twice, reversed, segment order, target site order. Next 20: NumPy 1.26.4 default_rng(20261221). |
| Interpretation | Different ties on another machine may change recovered plans. 13 distinct command sets in the 20 permutations here. No timing or routing inference. |
| Fingerprints | SHA-256 of column indices as little-endian int64. SHA-256 of sorted place_inst lines joined by a newline without a trailing newline. |
| June solver comparison | One warm-up, five timed solves for HiGHS, cuOpt and cuPDLPx per matrix. OR-Tools PDLP not recorded on SweRV; JPEG and BlackParrot warm-ups timed out. |
| Extraction model | (E + m C) / (E + m G) for extraction E and m repeated solves at median CPU and GPU solve times C and G. No rounding, legalization or routing. |
| ORFS base | `748bb11ed77281d4bbd915b7f218b78e9d97ff26` |
| OpenROAD base | `49bd051a10f0dd5bb89eba9acf668e8362b883d8` |
| Bridge | Matrix `3f4d5d7b9a88`; included source from final export `eb536721dbcd`. |
| Savings | 100 × (1 − treatment/control); range floor uses slowest treatment versus fastest control, not a confidence bound. |
| Scope | Source excerpts and recorded evidence. Full physical runs require external toolchains, libraries and design inputs. |
