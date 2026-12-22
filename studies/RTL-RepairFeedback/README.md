# When does counterexample feedback improve RTL repair?

In the same repair procedure, k caps how many failing examples are shown to GPT-4.1 at each revision. The study asks whether one counterexample, instead of none, changes acceptance; these are verifier acceptances in repeated trials, not correctness proofs for unseen tasks. On five finite Python tasks, accepted solutions rose from 152 to 184 of 250. On five SMT bit-vector tasks, they moved from 189 to 188 of 250. On three RTL tasks, they fell from 122 to 115 of 150; the net loss of 7 hides an ALU gain of 10, a packed decimal addition loss of 1, and a CRC loss of 16, each out of 50 per procedure.

A separate check with different policies gave 130 of 150 for self-revision and 148 of 150 for fresh independent retries.

## Verification

Python 3.11 · POSIX shell · repository root

```sh
python3 -B verify.py
python3 -B exercise.py
```

## Evidence

| Item | Path |
| --- | --- |
| Vector, testbench and reference functions | [oracles.py](oracles.py) |
| Trial settings and counters | [data/trials.csv](data/trials.csv) |
| Contemporaneous task summary | [data/per_task.csv](data/per_task.csv) |
| Numerical checks | [verify.py](verify.py) |
| Offline fixtures | [exercise.py](exercise.py) |
| File and origin digests | [provenance.csv](provenance.csv) |
| Attribution | [NOTICE](NOTICE) |
| Project license | [LICENSE](LICENSE) |

## Scope

| Item | Definition |
| --- | --- |
| Model | GPT-4.1, main suite archived by June 2026, no model calls in this package. |
| Units | One trial per domain, task, policy and trial index. Each accepted trial counts once. Token counts are reported by the harness. |
| Settings | Zero initialization, stateless patch prompts. Iteration limits 4 for Python and 8 for RTL and bit vectors. |
| Policies | best_of_n: fresh attempts; self_refine: revise after failure; other arms show at most k counterexamples, k in {0, 1, 3, 5}. noaccum drops the older cases. |
| Verification | Exhaustive Python, Z3 bit vectors, Icarus RTL. 16-bit inputs exhaustively enumerated; 19-bit ALU uses two 4,096-vector search rounds and a separate sampled check. |
| Exercise | Python only. Optional Icarus Verilog (iverilog and vvp) runs two fixed CRC implementations, including one deliberately faulty variant. |
| Scope | No model outputs, prompts, cloud clients, training corpus or untrusted RTL. The trial projections reproduce reported counts, not the model responses. |
