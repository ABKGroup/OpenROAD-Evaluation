# OpenROAD evaluation: module timings, composition and evidence

This repository reports a UC San Diego study of whether LLM-assisted improvements to individual OpenROAD modules combine into a faster routed implementation that meets its design constraints. It contains sixteen study directories and one shared analysis program, organized around seven research questions. Four source patches, two choices of settings, and five external solver methods had positive initial results on selected inputs.

## Offline reproduction

Python 3.11, Git and a POSIX shell. Standard library only for these checks.

```sh
python3 -B check_studies.py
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

## Research questions and study directories

### 1. Placement and repair

Which placement searches and repairs can be skipped?

| Study | Source and verification |
|:--|:--|
| An early displacement test for detailed placement | [OpenROAD-DisplacementFilter](studies/OpenROAD-DisplacementFilter/README.md) |
| When can design repair be skipped? | [ORFS-RepairMargins](studies/ORFS-RepairMargins/README.md) |
| Bounding setup repair during floorplanning | [ORFS-FloorplanRepairCap](studies/ORFS-FloorplanRepairCap/README.md) |

### 2. Concurrent verification and reporting

When does overlapping checks or avoiding a reload save time?

| Study | Source and verification |
|:--|:--|
| Overlapping equivalence checking with physical implementation | [ORFS-EquivalenceOverlap](studies/ORFS-EquivalenceOverlap/README.md) |
| Timing metrics before the global routing database is closed | [ORFS-RouteMetrics](studies/ORFS-RouteMetrics/README.md) |
| Parallel final reports under a fixed CPU allocation | [ORFS-ParallelReports](studies/ORFS-ParallelReports/README.md) |

### 3. Placement and routing

How do discrete cell, pin and routing choices affect the result of optimization?

| Study | Source and verification |
|:--|:--|
| Linear programming for local standard-cell placement | [OpenROAD-LPPlacement](studies/OpenROAD-LPPlacement/README.md) |
| Pin assignment by linear programming | [OpenROAD-PinAssignmentLP](studies/OpenROAD-PinAssignmentLP/README.md) |
| From a multicommodity flow solution to routing guides | [OpenROAD-RouteGuides](studies/OpenROAD-RouteGuides/README.md) |
| Seeded reroute ordering in detailed routing | [OpenROAD-RerouteOrder](studies/OpenROAD-RerouteOrder/README.md) |

### 4. Sizing and clock skew

Which numerical solutions can be implemented with real library cells?

| Study | Source and verification |
|:--|:--|
| From geometric programming to two discrete gate swaps | [OpenROAD-GateSizingGP](studies/OpenROAD-GateSizingGP/README.md) |
| Realizing useful clock skew with legal buffers | [OpenROAD-UsefulSkew](studies/OpenROAD-UsefulSkew/README.md) |

### 5. Composition and evaluation

Does adding an intervention improve the completed design flow?

| Study | Source and verification |
|:--|:--|
| Do improvements to OpenROAD compose? | [ORFS-Composition](studies/ORFS-Composition/README.md) |
| Module and flow comparison | [evaluate.py](evaluate.py) / [tests](test_evaluation.py) |

### 6. Macro placement

Do better search scores or model choices lead to better routed layouts?

| Study | Source and verification |
|:--|:--|
| Macro placement from proxy scores to routed results | [MacroPlacement-Downstream](studies/MacroPlacement-Downstream/README.md) |

### 7. Learning from design records

Do examples preserve enough evidence to select or repair an action?

| Study | Source and verification |
|:--|:--|
| An audit of EDA pretraining and supervised data | [EDA-CorpusAudit](studies/EDA-CorpusAudit/README.md) |
| When does counterexample feedback improve RTL repair? | [RTL-RepairFeedback](studies/RTL-RepairFeedback/README.md) |

Each study in this release has a README that states the approach, the finding, the limitations, the verification steps, and the license notices that apply to that study. The standard checks read the included measurements and need no network access, EDA installation, model inference, or design runs. Physical design runs require compatible designs, technology libraries, and tool builds. The corpus study distributes analyses, aggregates, and synthetic examples rather than the original conversations or CI records.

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

## Rebuilding the analysis tables

```sh
python3 -B project.py rebuilt
```

[Study directory, original revision and Git tree](studies.json) | [Input checksums](data/inputs.csv)

## Attribution

UC San Diego, *Trustworthy and Secure Cloud-Native Agentic OpenROAD*. NSF NAIRR Pilot Deep Discovery, Microsoft Azure. [License](LICENSE) and [notices](NOTICE). Each study directory includes its own LICENSE and NOTICE.
