# Pin assignment by linear programming

The method solves a linear assignment for I/O pin slots, rounds the result to distinct positions, and applies it after I/O placement. In June, on GCD with a prepared current-slot plan, elapsed time fell from 29 to 27 s.

In a later check, GCD was run in two separate batches against contemporaneous controls, with plan generation excluded. Replaying the saved 54-command plan reduced elapsed time from RTL to report by 3.74%, power by 4.05%, and area by 3.16%. Regenerating the plan matched 52 commands and changed two; elapsed time fell 1.38%, but power rose 4.36% and area rose 2.89%. Those two changes cannot be identified as the sole cause of the differences.

Replaying a saved plan verifies that one plan; regenerating a plan measures the procedure that produces plans.

## Verification

Python 3.11 · POSIX shell · repository root

```sh
python3 -B verify.py

python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
PYTHONPATH=bridge .venv/bin/python -B -m pytest -q -p no:cacheprovider bridge/tests
.venv/bin/python -B assignments.py
.venv/bin/python -B recount_pins.py
```

## Evidence

| Item | Path |
| --- | --- |
| Extraction | [bridge/orfs/extract_ppl.py](bridge/orfs/extract_ppl.py) |
| Optimization | [bridge/solvers/ppl_lp.py](bridge/solvers/ppl_lp.py) |
| Realization | [bridge/orfs/apply_ppl.py](bridge/orfs/apply_ppl.py) |
| Recorded actions | [actions/](actions/) |
| Diagnostic | [data/deltas.csv](data/deltas.csv) |
| Transfer runs | [data/flows.csv](data/flows.csv) |
| Solver timings | [data/solvers.csv](data/solvers.csv) |
| Historical variation | [data/noise.csv](data/noise.csv) |
| Preparation steps | [data/preparation.csv](data/preparation.csv) |
| Pin matrices and five recorded assignments | [data/pins/](data/pins/) |
| LP, command and tie verification | [assignments.py](assignments.py) |
| Independent count | [recount_pins.py](recount_pins.py) |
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
| Units | Transfer deltas = treatment minus control. Seconds, ps, mW, micrometres, square micrometres. |
| Solver scope | CPU tests only. Original GPU runs require compatible GPU hardware and a separate solver installation. |
| Inputs | All slots used once, no mirrored pin constraints. Row i belongs to the original pin at slot i. Integer costs are per-pin half-perimeter estimates in database units (2,000 per micrometre). |
| Recorded plans | Saved assignments checked against the cost matrix. For June and rebuilt GCD, the bridge restores all 54 Tcl commands from each saved assignment. A new optimum need not restore those commands. |
| Ties | GCD: 8 optimal integral assignments for the same cost matrix. Ibex transfer: 43 to 187 changed pins at identical minimum cost, 159 recorded. Counts do not predict routed timing or legality. |
| Method | Exact integer reduced costs and zero-cost cycles. Count matchings in each component by enumeration or nested slot sets. Recount from the recorded or stock optimum using path closure and recursive matching. No chip implementation. |
| ORFS base | `748bb11ed77281d4bbd915b7f218b78e9d97ff26` |
| OpenROAD base | `49bd051a10f0dd5bb89eba9acf668e8362b883d8` |
| Bridge | Matrix `3f4d5d7b9a88`; included source from final export `eb536721dbcd`. |
| Savings | 100 × (1 − treatment/control); range floor uses slowest treatment versus fastest control, not a confidence bound. |
| Scope | Source excerpts and recorded evidence. Full physical runs require external toolchains, libraries and design inputs. |
