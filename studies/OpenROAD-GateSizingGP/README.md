# From geometric programming to two discrete gate swaps

Geometric programming sizes gates by solving the continuous delay and load problem, then recovering discrete cell swaps while checking timing. In June on Sky130 HD Ibex, that produced two swaps, with recorded time moving from 1,211.5 to 1,052.5 s. The first detailed routing pass saved 181 s on average; later passes gave back 22 s. Preparation stayed outside timing.

In a later check with a common placed input, six threads per arm, and two runs each, the median from clock-tree synthesis through final report fell from 1,722.660 to 1,485.735 s, 13.75% less time. Final setup worst slack worsened by 62.463 ps. Each arm matched its own June physical metrics across all eleven measures, with a real difference between arms, not between runs of one arm. The speed gain is specific to these swaps and quality trade, not proof that a GPU accelerated the flow.

## Verification

Python 3.11 · POSIX shell · repository root

```sh
python3 -B verify.py

python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
PYTHONPATH=bridge .venv/bin/python -B -m pytest -q -p no:cacheprovider bridge/tests
.venv/bin/python -B sizing.py
```

## Evidence

| Item | Path |
| --- | --- |
| Extraction | [bridge/orfs/extract_rsz.py](bridge/orfs/extract_rsz.py) |
| Optimization | [bridge/solvers/rsz_gp.py](bridge/solvers/rsz_gp.py) |
| Realization | [bridge/solvers/rsz_recover.py](bridge/solvers/rsz_recover.py) |
| Recorded actions | [actions/](actions/) |
| Diagnostic | [data/intervals.csv](data/intervals.csv) |
| Transfer runs | [data/flows.csv](data/flows.csv) |
| Solver timings | [data/solvers.csv](data/solvers.csv) |
| Historical variation | [data/noise.csv](data/noise.csv) |
| Preparation steps | [data/preparation.csv](data/preparation.csv) |
| Sky130 HD runs | [data/ibex.csv](data/ibex.csv) |
| Pass traces | [data/passes.csv](data/passes.csv) |
| Candidate selection checks | [sizing.py](sizing.py) |
| Projected records and conic problem | [data/selection/](data/selection/) |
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
| Sky130 HD Ibex | June application record. Ten candidates remaining after selection; three fit the span budget, one replacement failed, two applied. Replay uses recorded screening outcomes, not the full June solution or new static timing. |
| Timing | The local gate limits degradation. No absolute setup floor: both before and after have negative setup slack. The recorded final routing results are separate. |
| Rebuilt Nangate45 GCD | 312-variable conic solve and action recovery. One candidate proposed, failed the local timing gate. Not the saved script used for the GCD timing comparison. |
| ORFS base | `748bb11ed77281d4bbd915b7f218b78e9d97ff26` |
| OpenROAD base | `49bd051a10f0dd5bb89eba9acf668e8362b883d8` |
| Bridge | Matrix `3f4d5d7b9a88`; included source from final export `eb536721dbcd`. |
| Savings | 100 × (1 − treatment/control); range floor uses slowest treatment versus fastest control, not a confidence bound. |
| Scope | Source excerpts and recorded evidence. Full physical runs require external toolchains, libraries and design inputs. |
