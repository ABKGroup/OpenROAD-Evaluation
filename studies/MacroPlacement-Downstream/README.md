# Macro placement from proxy scores to routed results

On seventeen IBM benchmarks, where a lower proxy score is preferred, retrospective selection for each case averaged 0.942083, a fixed search procedure 0.984388, and model-assisted policy selection 0.987239. Complete paired placement tensors are unavailable, so these are portfolio comparisons, not matched placement evidence.

On Nangate45 Ariane136, a fresh run of the reconstructed June 11 recipe returned a fallback. Against the exploratory Hier-RTLMP control on the same mapped input with 16 micrometre spacing, effective clock period was 8.74% shorter and routed wirelength 8.48% lower, but hold slack was -9.81 ps. A saved placement reduced period 36.99% against stock, but changed netlist, memory geometry, and floorplan. Nine routed endpoints were studied; none was electrically clean.

## Verification

Python 3.11 · POSIX shell · repository root

```sh
python3 -B verify.py

python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -B exercise.py
.venv/bin/python -B exercise.py --early
.venv/bin/python -B place.py demo demo-results.json --seeds 7 19
```

## Evidence

| Item | Path |
| --- | --- |
| Reduced CPU placement | [place.py](place.py) |
| Two-macro fixture | [demo/](demo/) |
| Analytical and annealing engine | [submission/engine.py](submission/engine.py) |
| Downstream selector | [track_downstream/ppa_aware_portfolio_adapter.py](track_downstream/ppa_aware_portfolio_adapter.py) |
| Fixed portfolio | [track_b/runtime_public_portfolio_adapter.py](track_b/runtime_public_portfolio_adapter.py) |
| Offline policy selection | [track_c/llm_assisted_placer.py](track_c/llm_assisted_placer.py) |
| Earlier source overlay | [june11/](june11/) |
| Policy attempts | [data/policy_matrix.csv](data/policy_matrix.csv) |
| IBM proxy scores | [data/ibm_aggregates.csv](data/ibm_aggregates.csv) |
| Physical records | [data/physical.csv](data/physical.csv) |
| Placement comparisons | [data/pairs.csv](data/pairs.csv) |
| Unmatched baselines | [data/whole_flow.csv](data/whole_flow.csv) |
| Post-placement coordinates | [layouts/](layouts/) |
| Final metric files | [metrics/](metrics/) |
| Wire measurement code | [tools/def_wire.py](tools/def_wire.py) |
| Versions and archive digest | [experiment.json](experiment.json) |
| File and origin digests | [provenance.csv](provenance.csv) |
| Attribution | [NOTICE](NOTICE) |
| Project license | [LICENSE](LICENSE) |

## Scope

| Item | Definition |
| --- | --- |
| Exercise scope | Both versions: policy validation, interval and stripe counts, gap push, synthetic netlist parsing, proxy and downstream scoring. |
| Mapped Ariane136 geometry | verify.py: 9,180 pairs per layout; lower-left positions in integer nanometres. Gap = max(abs(dx) - width, abs(dy) - height), not Euclidean distance. |
| Spacing diagnostic | Plain Hier-RTLMP: 404 pairs below 16 micrometres. 33 groups of four plus two pairs, each internally conflicting; at most one position per group can stay. A compatible subset of 35 attains this bound before replacing the other 101. |
| Modified reference | All 136 moved; no orientation changes. Same 16 micrometre rule as fresh search, chosen afterward. The bound concerns original positions only, not feasibility of a full placement or power grid. |
| Expected synthetic results | Two macros, one net. Near 0.3707, far 0.6707. Reject overlap, invalid coordinates, fixed-macro motion and mismatched connectivity. Same-seed replay of reduced search. |
| Small CPU search | `.venv/bin/python -B place.py BENCHMARK_DIR NEW.json --seeds 7 19`; optionally `--early`. Trusted small inputs only: netlist.pb.txt, initial.plc. |
| Search limits | One CPU thread. 10 iterations per analytical phase and up to 60 annealing steps. Independent test of the engine and selector, not the historical portfolio or physical routing. |
| Output | JSON trials by seed, validation status, eligible flag, macro centers in micrometres, selected seed. No eligible candidate: null selection and nonzero exit. |
| Selection vs. legality | Validation: placement checks. Eligibility: portfolio screen including rank or distance from the best proxy among the supplied seeds. Neither certifies routing. |
| Pair vs. singleton | Repeat the demo with `--seeds 7` alone and a new output name. Compare centers, proxy, rank and screen. The same legal placement can change eligibility. |
| Optional search dependencies | Not required by exercises. Some vendor paths use Numba, threadpoolctl or Triton and a compatible GPU. |
| Earlier recipe | Six replacement files in june11/ overlay the current tree; reconstruction, not an original process image. |
| Geometry | Layouts: lower-left coordinates in micrometres, Tcl escaping retained in names. No historical benchmark netlists. |
| Area | Repeated instance-area key in the raw finish JSON. First includes fill; last used as occupied area. |
| Clock period | 1e9 / fmax in Hz gives ns. Search time separate from physical execution. |
| Time/scope | Fallback != eligible selection; resumed run != timeout; matched input != stock input. |
| Optional scoring | public_score.py; trusted BENCHMARK_DIR with netlist.pb.txt and initial.plc, PYTHONPATH=challenge:. |
| Dependencies excluded | Commercial or separately attributed refinements, optional launchers, historical tensors, OpenROAD builds and design databases. |
| Model access | Network client removed; local policy validation and fallback only. No model keys needed. |
