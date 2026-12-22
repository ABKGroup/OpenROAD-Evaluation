# Realizing useful clock skew with legal buffers

A linear program assigns arrival times on reported timing paths, but only positive delays that are realizable with allowed clock buffers can be implemented. In two path sets, each with 35 modeled registers, the first input allowed one buffer and the modified input allowed none. On the GCD design, June flow time fell from 28.5 s to 26.5 s with one buffer, excluding preparation.

In a later check using the same saved plan (four runs for each alternative), the median time from RTL through the last report fell 3.54%. The observed ranges overlapped. Power rose 3.25% and setup worst slack deteriorated by 8.032 ps.

## Verification

Python 3.11 · POSIX shell · repository root

```sh
python3 -B verify.py

python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
PYTHONPATH=bridge .venv/bin/python -B -m pytest -q -p no:cacheprovider bridge/tests
.venv/bin/python -B window.py --check
```

## Evidence

| Item | Path |
| --- | --- |
| Extraction | [bridge/orfs/extract_rsz.py](bridge/orfs/extract_rsz.py) |
| Optimization | [bridge/solvers/skew_lp.py](bridge/solvers/skew_lp.py) |
| Realization | [bridge/orfs/apply_skew.py](bridge/orfs/apply_skew.py) |
| Recorded actions | [actions/](actions/) |
| Diagnostic | [data/actions.csv](data/actions.csv) |
| Transfer runs | [data/flows.csv](data/flows.csv) |
| Solver timings | [data/solvers.csv](data/solvers.csv) |
| Historical variation | [data/noise.csv](data/noise.csv) |
| Preparation steps | [data/preparation.csv](data/preparation.csv) |
| Report length experiment | [window.py](window.py) |
| Timing fields | [paths/](paths/) |
| Reference results | [window.csv](window.csv) |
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
| Path projection | 500 setup and 500 hold entries per snapshot, original order. Only fields read by the LP builder retained. Digests of the projections and upstream uncompressed records are separate. |
| Sensitivity | GCD setup prefixes 463 and 464 selected after inspecting the report. One additional eligible check changes the plan from zero buffers to one. No statement of frequency or post-route timing. |
| ORFS base | `748bb11ed77281d4bbd915b7f218b78e9d97ff26` |
| OpenROAD base | `49bd051a10f0dd5bb89eba9acf668e8362b883d8` |
| Bridge | Matrix `3f4d5d7b9a88`; included source from final export `eb536721dbcd`. |
| Savings | 100 × (1 − treatment/control); range floor uses slowest treatment versus fastest control, not a confidence bound. |
| Scope | Source excerpts and recorded evidence. Full physical runs require external toolchains, libraries and design inputs. |
