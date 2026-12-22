# OpenROAD evaluation: module timings, composition and evidence

When an OpenROAD program change saves time in placement, the designer wants to know whether routed chips can be produced sooner under the same constraints. We investigated how to answer that question for changes developed with the aid of large language models. One intervention rejected impossible moves before evaluating them, preserving detailed placement. A second study changed cell locations and sizes in Ibex and found much of the time saving in detailed routing.

This repository links the 16 studies and supplies a common analysis of module and flow timings.

## Offline reproduction

Python 3.10+ (standard library).

```sh
python3 -B -m unittest -v
python3 -B evaluate.py
python3 -B evaluate.py --details
python3 -B evaluate.py --allow-pct 0.5
```

| Comparison | Observation |
|:--|:--|
| Module screen | 35 eligible observations; 11 interventions |
| Repeated transfer, all required cases | Displacement filter: 29.83% minimum local saving |
| Composition | 328 executions in 80 blocks; 84 paired comparisons |
| Elapsed sign: 11 vs. 19 stage timers | 23 reversals; none after adding detailed routing to the 11 |
| Both sides meet setup, hold and route criteria | 22 of 84 |
| Joint gains | 9 comparisons, 5 blocks, 1 design (Ibex); controls ran first |
| Joint gains allowing 0.5% each on area and power | 11 comparisons, still only Ibex |
| Joint gains also requiring hold slack not to decrease | 0: hold slack fell but remained nonnegative in all 9 |

## Linked software and studies

### OpenROAD and flow scripts

| Study | Repository at tested revision |
|:--|:--|
| An early displacement test for detailed placement | [OpenROAD-DisplacementFilter](https://github.com/ABKGroup/OpenROAD-DisplacementFilter/tree/61e950377fe224be4dd8a9a7abf02b2f874cf887) |
| Bounding setup repair during floorplanning | [ORFS-FloorplanRepairCap](https://github.com/ABKGroup/ORFS-FloorplanRepairCap/tree/e10774b011b4151c43cb13504fb85d90aedd9531) |
| When can design repair be skipped? | [ORFS-RepairMargins](https://github.com/ABKGroup/ORFS-RepairMargins/tree/853ea4cfd6786e0ccb7135e97d7aefe7014a5ef0) |
| Overlapping equivalence checking with physical implementation | [ORFS-EquivalenceOverlap](https://github.com/ABKGroup/ORFS-EquivalenceOverlap/tree/87f8b303a40efff5ec2ca084d42420fe30e5f1ec) |
| Timing metrics before the global routing database is closed | [ORFS-RouteMetrics](https://github.com/ABKGroup/ORFS-RouteMetrics/tree/a078a3d17730ea5c09fd7f6fd8a9489b393b51e9) |
| Parallel final reports under a fixed CPU allocation | [ORFS-ParallelReports](https://github.com/ABKGroup/ORFS-ParallelReports/tree/0578b39184f667c8a7f2bf92b85fefef1ee20019) |
| Seeded reroute ordering in detailed routing | [OpenROAD-RerouteOrder](https://github.com/ABKGroup/OpenROAD-RerouteOrder/tree/f0e2c9a91688d724b74d4f5d10fe218b632b3e21) |

### Optimization and composition

| Study | Repository at tested revision |
|:--|:--|
| Linear programming for local standard-cell placement | [OpenROAD-LPPlacement](https://github.com/ABKGroup/OpenROAD-LPPlacement/tree/bf5c9576548248df0fdb754110ef4b6fa450c55a) |
| From a multicommodity flow solution to routing guides | [OpenROAD-RouteGuides](https://github.com/ABKGroup/OpenROAD-RouteGuides/tree/1bcd5dfc2ddf4a57cea1fd83597b38c1fb69c6cf) |
| From geometric programming to two discrete gate swaps | [OpenROAD-GateSizingGP](https://github.com/ABKGroup/OpenROAD-GateSizingGP/tree/79aed0fb92b2b91e958f68e99aaf7de2c128a147) |
| Realizing useful clock skew with legal buffers | [OpenROAD-UsefulSkew](https://github.com/ABKGroup/OpenROAD-UsefulSkew/tree/6955b78d1a416f698aa62ccdc19ad571998dc6ad) |
| Pin assignment by linear programming | [OpenROAD-PinAssignmentLP](https://github.com/ABKGroup/OpenROAD-PinAssignmentLP/tree/0cf527901b78fa89d04124c0924387bc8b456dc3) |
| Do improvements to OpenROAD compose? | [ORFS-Composition](https://github.com/ABKGroup/ORFS-Composition/tree/201a95d37639920d36c1d9a46d26fbfa275c8181) |

### Macro placement, training data and program repair

| Study | Repository at tested revision |
|:--|:--|
| Macro placement from proxy scores to routed results | [MacroPlacement-Downstream](https://github.com/ABKGroup/MacroPlacement-Downstream/tree/aeaed5131bcec96ffe82221d0d7a7853a01e4d7b) |
| An audit of EDA pretraining and supervised data | [EDA-CorpusAudit](https://github.com/ABKGroup/EDA-CorpusAudit/tree/8f7804df737a8bcbb2f1c42d3ceb4d40f1c68016) |
| When does counterexample feedback improve RTL repair? | [RTL-RepairFeedback](https://github.com/ABKGroup/RTL-RepairFeedback/tree/49e3b28609d47a22ef1960172e7c6406c7283353) |

## Module comparisons

For a module change, initial results use the best eligible reduction in runtime to flag candidates worth keeping, with the median case as a control for sensitivity to selection. Follow-up experiments test reuse more strictly: the slowest changed run must beat the fastest original run on every required input, with preparation time charged and output checks satisfied. We treat overlapping times, unmeasured costs, and measured slowdowns as different outcomes, and we treat this as an engineering check rather than a statistical test.

| File | Interpretation |
|:--|:--|
| `data/initial.csv` | Inclusion flags, circuit names, local percentage reductions; one 21-scope aggregate omitted only for name-based summaries |
| `data/transfer.csv` | Control A and treatment B time ranges; role test, prepared plan or model; full-report variant only for O-GRT |
| `data/skip.csv`, `data/actions.csv`, `data/quality.csv` | Required output, implemented action and quality checks; 2% power and area allowances on solver tests |
| `modules.py` | Checks and counts per intervention. `credit` = 0 when the evidence does not support a positive all-case lower envelope, including incomplete evidence |
| `effect_sums_pct_points` | Sum of percentage-point effects over unlike clocks; sensitivity to choice of statistic, **not** a flow speedup or a count of publications |

## Paired implementations

We count a joint gain only when both sides satisfy the same joint screen: nonnegative worst setup and hold slacks, and zero detailed routing errors. For qualifying runs, we compare means in elapsed and CPU times, worst setup slack, power and cell area. We look for lower elapsed and CPU times, no decrease in worst setup slack, and no increases in power or cell area. Hold slack may shrink.

We define saved time as the sum of the 19 measured stage times for the reference minus the corresponding sum for the variant, averaged over repetitions; it is not total project time.

| Scope | Definition |
|:--|:--|
| Time | 19 measured Make stages; no offline plan generation or time outside these intervals |
| Closure | Setup, hold and detailed routing as above, not signoff; electrical violation counts reported separately |
| Range | Strict separation of observed durations on each arm; equality counts as overlap |
| Direction | Time difference = treatment minus control. Savings = 100 times one minus treatment divided by control |
| Sensitivity | `--allow-pct` changes only the two mean power and area bounds in the paired flow analysis |
| Legacy labels | Original classifications where recorded. Blank means unclassified |
| Dependence | Contrasts sharing a control are correlated; the counts are descriptive, not independent trials |

### New measurements

```sh
python3 -B evaluate.py --runs data/runs.csv --pairs data/contrasts.csv --details
```

CSV schema (headers and examples: [runs](data/runs.csv), [comparisons](data/contrasts.csv)).
Upstream matching requirements: completed executions; same target, input design, constraints, technology, reference toolchain, host resources and time boundaries within a comparison. These prerequisites are not inferred by the evaluator.

| Run columns | Contract |
|:--|:--|
| `section,experiment` | Block key; unique `ordinal` execution order per block |
| `variant` | Arm name, matched to `control` or `treatment` in the comparisons CSV, keyed by block; at least two runs per arm |
| `tech,design,threads,log_sha256` | Platform, circuit, thread count, unique run log identifier |
| `wall_s,cpu_s,prefix_s,eleven_s,drt_s` | Positive seconds: full measured elapsed sum, CPU sum, elapsed through global route, 11-field sum, detailed route |
| `bridge_dirty` | Local changes in the integration code at run time: True or False |
| `setup_ps,hold_ps,drc` | Worst slacks in ps and detailed routing error count |
| `power,area` | Positive values in common units per comparison |
| `cap,slew,fanout` | Nonnegative counts of maximum capacitance, transition and fanout violations |

## Published comparisons

Our review concerns the principal comparisons that appear in the title-selected set of DAC and ICCAD 2024 papers on conventional single-die physical design. We ask how often a reader can apply the same checks to the published tables.

Because the evidence is the text we located, we restrict our conclusions to it. In particular, timing spread on the same inputs is not the same as dispersion over designs, and an explicit mention of some preparation work need not account for its full cost. We could not establish from these comparisons how the methods would fare on our joint tests.

[Annotations](data/papers.csv): one row per title match; DOI, disposition, table locators and full-text fingerprint where scored. Search: whole-word placement, placer, floorplan, floorplanning, detailed/global routing or router, gate sizing, clock tree (spaces or hyphens). Experimental physical implementation methods only. 2023 and 2025: sensitivity samples. `stage`: local clock. `flow`: implementation clock. `secondary`: no primary comparative time. `route`: final routing evidence. `repeat` and `spread`: repeat protocol and dispersion on fixed inputs found in the principal comparison. `prep`: preparation discussed. `link`: code link found. `abstract=number`: numerical speed claim. `alternate_2024`: alternate text or version. A zero records evidence not found under these definitions, not a failed test.

## Optional upstream reconstruction

```sh
python3 -B project.py --clone study-sources rebuilt
```

Git and network required for `--clone` (12 pinned component repositories). For local source trees, omit `--clone`. Byte checks cover the software projections in [data](data), including [source digests](data/inputs.csv). Literature coding is independent of the software tables.

## Attribution

UC San Diego, *Trustworthy and Secure Cloud-Native Agentic OpenROAD*. NSF NAIRR Pilot Deep Discovery, Microsoft Azure. [License](LICENSE) and [notices](NOTICE).
