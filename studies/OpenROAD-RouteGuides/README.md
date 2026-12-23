# From a multicommodity flow solution to routing guides

The method computes global routing guides for OpenROAD. A linear program assigns fractional flows to candidate routes on a Hanan grid. The program takes capacity estimates from logs. A bridge rounds the fractional solution into guides that later detailed routing can use.

In June, the GCD flow took 29 s without a prepared guide and 27 s with one. That difference was within observed timing variation, and the historical guide is unavailable. A later check with a regenerated guide measured a saving of 0.39% on rebuilt GCD.

On JPEG, a different design, only one of 63,207 nets received a different guide. The CPU and GPU implementations generated identical guide files. Both treatments required an extra routing iteration. Median time from routing through extraction rose from 622.824 s for the control to 644.330 s and 644.342 s, even as wirelength fell by 84 micrometers.

## Verification

Python 3.11 · POSIX shell · repository root

```sh
python3 -B verify.py

python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
PYTHONPATH=bridge .venv/bin/python -B -m pytest -q -p no:cacheprovider bridge/tests
.venv/bin/python -B guides.py
```

## Evidence

| Item | Path |
| --- | --- |
| Extraction | [bridge/orfs/extract_grt.py](bridge/orfs/extract_grt.py) |
| Optimization | [bridge/solvers/lp.py](bridge/solvers/lp.py) |
| Realization | [bridge/orfs/apply_grt.py](bridge/orfs/apply_grt.py) |
| Recorded actions | [actions/](actions/) |
| Diagnostic | [data/guide-change.json](data/guide-change.json) |
| Transfer runs | [data/flows.csv](data/flows.csv) |
| Solver timings | [data/solvers.csv](data/solvers.csv) |
| Historical variation | [data/noise.csv](data/noise.csv) |
| Preparation steps | [data/preparation.csv](data/preparation.csv) |
| Guide writer replay | [guides.py](guides.py) |
| Solver selections | [data/choices/](data/choices/) |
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
| GCD | Original guide unavailable. Regenerated guides under actions/rebuilt/. Optional capacity-export patches under optional/. |
| Later checks | GCD: four byte-exact guide replays from stored solution vectors. Ibex and JPEG: filters and costs only. These are not the single-net transfer policy. |
| Confidence | Highest candidate weight at least 0.999. Ibex and JPEG then admit only candidates labeled guide-file. Other nets receive stock fallback guides. |
| Cost terms | Sum of per-net minima, plus minimum costs times deviations from unit mass on each net, plus the weighted cost above the per-net minima. No overflow slack in these vectors. Residuals can have either sign. |
| Ties | Count distinct minimum-length candidate selections on the two GCD inputs only, after checking all combinations against the estimated edge capacities. No guarantee of detailed routing feasibility. |
| ORFS base | `748bb11ed77281d4bbd915b7f218b78e9d97ff26` |
| OpenROAD base | `49bd051a10f0dd5bb89eba9acf668e8362b883d8` |
| Bridge | Matrix `3f4d5d7b9a88`; included source from final export `eb536721dbcd`. |
| Savings | 100 × (1 − treatment/control); range floor uses slowest treatment versus fastest control, not a confidence bound. |
| Scope | Source excerpts and recorded evidence. Full physical runs require external toolchains, libraries and design inputs. |
