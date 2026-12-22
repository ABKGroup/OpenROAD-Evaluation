# Do improvements to OpenROAD compose?

On Ibex, combining placement with sizing saved 11.48 to 13.165 s against the base in five blocks. Adding guide control to the same pair still beat the base in the corresponding four cases, but took 0.430 to 7.510 s more than the pair; each arm had two repeats.

Across the June logs, 455 runs were recorded and 439 had all 19 timers. We found 84 repeated treatment/control comparisons with matching tools within each comparison. The stage-timer sum excludes preparing plans. 67 were faster and 60 also saved CPU, but only 9 also met clean setup, hold and final route criteria on both arms without worse mean setup, power or occupied area. All nine were Nangate45 Ibex. Many baselines had already failed, so nonqualification need not mean regression.

## Verification

Python 3.11 · POSIX shell · repository root

```sh
python3 -B verify.py

python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
PYTHONPATH=bridge .venv/bin/python -B -m pytest -q -p no:cacheprovider bridge/tests
```

## Evidence

| Item | Path |
| --- | --- |
| Measurement code | [bridge/bench/l2_measure.py](bridge/bench/l2_measure.py) |
| Combined hook | [bridge/orfs/emit_combined_post_cts_hook.py](bridge/orfs/emit_combined_post_cts_hook.py) |
| Inputs | [data/runs.csv](data/runs.csv) |
| Stage clocks | [data/timers.csv](data/timers.csv) |
| Comparison roster | [data/pairs.csv](data/pairs.csv) |
| Make and metadata timer crosswalk | [data/clock_sources.csv](data/clock_sources.csv) |
| Clock and build sensitivity | [results/clock_effects.csv](results/clock_effects.csv) |
| Cost of seven preparation steps | [data/preparation.csv](data/preparation.csv) |
| Post-CTS work and timers | [data/hook.csv](data/hook.csv) |
| Retained comparisons | [results/contrasts.csv](results/contrasts.csv) |
| Marginal effects | [results/incremental.csv](results/incremental.csv) |
| Preparation sensitivity | [data/break-even.csv](data/break-even.csv) |
| Two-patch experiment | [data/aes.csv](data/aes.csv) |
| File and origin digests | [provenance.csv](provenance.csv) |
| Attribution | [NOTICE](NOTICE) |
| Project license | [LICENSE](LICENSE) |

## Scope

| Item | Definition |
| --- | --- |
| Unit | One treatment and its control inside an experiment. Shared controls and repeated designs. |
| Clock | 19 elapsed timers per complete run; CPU = user + system. Prepared-action cost excluded. |
| Indexes | One-based row in timers.csv counts only complete records; row in clock_sources.csv counts all records of runs.csv. |
| Sensitivity | 11 metadata fields vs. 19 Make intervals: 23 sign changes in 84. With detailed routing added to the 11 fields: zero. Historical noise snapshot: 48 matching contrasts on 11 or 12 fields. |
| Dirty | At least one bridge work tree with uncommitted changes. Excluding these 11 comparisons leaves 7 of 9 joint successes. |
| Noise | Three sample standard deviations from 20 no-intervention observations on each matching design, applied separately to full Make elapsed and CPU clocks. Sensitivity only, not a confidence interval. |
| Qualification | Elapsed and CPU lower; in both arms every setup and hold slack nonnegative, final route errors zero; mean setup, power and occupied area no worse. |
| Electrical sensitivity | 35/84 controls meet timing and routing, 22 both arms. Add zero reported max-capacitance, slew and fanout violations: 0/35 controls. Of the 22 matched passes, 12 treatments have zero counts, including all nine joint successes. |
| Capacitance | max_cap_limit = worst check slack divided by limit, not an absolute capacitance. OpenROAD ffd1fb8e3044 src/Metrics.tcl; OpenSTA 14751996b198 search/Search.tcl, search/CheckCapacitances.cc and util/Fuzzy.cc. A tolerant count of zero need not imply a nonnegative ratio. |
| 28 Ibex records | For the five qualifying experiments only: manifest UTC, route errors by iteration from 0, final wire length and vias, per-hook report hashes, two archived Tcl script hashes, commands applied (not cells moved), cell changes, overlay nets and guide lines. Blank = not projected or absent. Each block: two controls first, two placement/size runs next, then two guide runs where present. |
| Selection | Of 19 June 16 elapsed gains, one clears the later joint test. Eight further joint results were inside the historical threshold on an 11-term timer without detailed routing. |
| Timing units | Seconds for timers. Raw slack and slack deltas: ps on ASAP7, ns on Nangate45 and Sky130 HD (slack_unit from platform time metadata). Fields ending in _ps always use ps. |
| Other units | W for power, square micrometres for instance area. Deltas = treatment minus control. |
| Limits | Recorded runs and counters, not original make logs or a randomized test of model assistance. |
