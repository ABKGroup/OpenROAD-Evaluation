# An audit of EDA pretraining and supervised data

This repository contains EDA corpus selection and audit code with aggregate results and synthetic examples. It does not include original texts or training rows. The June archive was not available at the raw-store level. A later check followed June direct stage inputs with hashes into later delivery. It retained 99.89% of distinct hashes. But the failure label survived at only 47.16% of originally failing sites, counted separately by build/design/platform/stage rather than only among hashed inputs.

A mixed release drawing from several sources, including holdouts, comprised 3,251,358,736 tokens. Excluding formal equivalence and adjacent CI raised the mean coverage of 302 benchmark diagnostic beginnings from 116.7 to 183.6 across twelve paired draws of two million tokens. This measures vocabulary exposure, not improved model performance. Of 671 supervised RTL test prompts, 630 had both input texts available in the pretraining collection's training split. Input overlap is not evidence of answer leakage or actual training.

## Verification

Python 3.11 · POSIX shell · repository root

```sh
python3 -B verify.py

python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -B exercise.py
.venv/bin/python -B lexical.py
```

## Evidence

| Item | Path |
| --- | --- |
| Historical renderers and admission rules | [render.py](render.py) |
| Supervised review selector | [select_sft.py](select_sft.py) |
| Stage content tests | [features.py](features.py) |
| Diagnostic phrase matcher | [diagnostics.py](diagnostics.py) |
| Paired sampler | [sampler.py](sampler.py) |
| Proposed lineage split | [family_split.py](family_split.py) |
| Processing stages | [data/grade.csv](data/grade.csv) |
| Release totals | [data/releases.csv](data/releases.csv) |
| Source retention | [data/retention.csv](data/retention.csv) |
| Equal-budget repetitions | [data/draws.csv](data/draws.csv) |
| Archive classes | [data/containers.json](data/containers.json) |
| Console excerpt statistics | [data/console.json](data/console.json) |
| Token prediction | [language.cpp](language.cpp) |
| Exact token overlap | [passage.cpp](passage.cpp) |
| Lexical fit, paired draws | [data/lexical.csv](data/lexical.csv) |
| Cross-check | [lexical.py](lexical.py) |
| Test-split overlap | [data/test_overlap.json](data/test_overlap.json) |
| Source and supervised experiments | [data/source_pilot.json](data/source_pilot.json) |
| Family tests | [data/sft_pilot.json](data/sft_pilot.json) |
| Script outcomes | [data/runtime.json](data/runtime.json) |
| Subset derivation | [data/sft.csv](data/sft.csv) |
| Pretraining overlap with RTL prompts | [data/rtl.csv](data/rtl.csv) |
| Shared-input join | [parent_link.py](parent_link.py) |
| Cross-task split counts | [data/parents.json](data/parents.json) |
| Source document removals by passage length | [data/withhold-code.json](data/withhold-code.json) |
| Parent, locator and paired RTL removals | [data/withhold-ci.json](data/withhold-ci.json) |
| File and origin digests | [provenance.csv](provenance.csv) |
| Attribution | [NOTICE](NOTICE) |
| Project license | [LICENSE](LICENSE) |

## Scope

| Item | Definition |
| --- | --- |
| Token count | Ordinary o200k_base tokens per payload, including holdouts. Message content per turn, excluding chat template. |
| Lexical check | C++17 compiler c++, NumPy. Predictor compared with a Python calculation; exact windows checked across document boundaries. |
| Lexical scores | Bits per scored token after masking exact 50-token overlap. One- to five-token predictor, not transformer performance. |
| Targets | bench and pc: two log sets; tcl: tool scripts; rtl_umi: RTL subset; patch_plus: added source lines. |
| Pilot checks | Qwen2.5-0.5B-Instruct LoRA experiments. Two-seed NLL contrasts, not accuracy. Bootstrap limits recorded, not refitted. |
| Runtime | OpenROAD 26Q3-318-g6b9d7fb806 with Python 3.10.12. Failure categories before and after a candidate syntax fix; no check of intended outputs. |
| Exercise scope | Synthetic summaries, paired sampling and family partitions. With zstd installed, also checks the SFT selector on synthetic shards. |
| Selection | Domain screen, excluding candidate tier. Verification labels inherited, not revalidated. |
| Parent test | Review split vs retained pretraining train. Same parent ID and URI via v1 document key. A shared input need not contain the answer. |
| Withholding | Counterfactual: set aside each matching training document. Code: exact contiguous token match to test code, no window across document boundaries. No records removed here. |
| Anchor | Numeric implementation measure or failure with a diagnostic code. No correctness guarantee. |
| Site | Build, design, platform and stage together. A content digest may occur at multiple sites. |
| Probe | Identifier plus first four alphabetic words. Shared permutation; final document clipped at the token budget. |
| Scope | Aggregates only, no original CI or chat text. A license field is not clearance to redistribute material. |
| Optional CLI | python3 select_sft.py INPUT_DIR NEW_DIR (authorized v1 shards only; zstd required) |
| Limits | No reconstruction of unavailable raw storage. family_split.py is an example for future evaluations, not the historical split. |
