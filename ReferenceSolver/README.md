# Reference Solver

This module reads the verifier-facing spec from `Formalizer/problem_spec.json` and produces deterministic reference steps.

For the current Nancy coffee example:

```powershell
python .\Formalizer\build_problem_graph.py --parser semantic --dry-run --graph-view display
python .\ReferenceSolver\reference_solver.py
```

Outputs:

```text
ReferenceSolver/reference_steps.json
ReferenceSolver/reference_steps.yaml
```

The solver is intentionally narrow right now: it supports repeated money-cost problems with multiple price inputs and one time-period input. It should be extended by adding more solver patterns, not by letting the LLM directly compute the gold answer.
