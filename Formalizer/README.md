# Formalizer - OOP Problem Graph to Neo4j

Script `build_problem_graph.py` reads text from `Input/problem.txt`, encodes the problem as OOP-style classes/objects/relationships, converts that into cleaner display/reasoning graphs, and optionally writes the graph into Neo4j.
The recommended flow is: `raw problem -> compact expression + OOP JSON -> display/reasoning graph -> debug JSON -> Neo4j graph`.

## 1) Install dependencies

```bash
python3 -m pip install -r requirements.txt
```

The semantic fallback parser is rule-based and does not require a spaCy model.

## 2) Configure once

Edit this file:

`local_config.json`

Default values are set for Neo4j Desktop local instance:
- `uri`: `neo4j://127.0.0.1:7687`
- `database`: `formalizer` or your Neo4j database name
- `clear`: `true` (rebuild graph each run)
- `parser`: `hybrid_oop` (try OpenRouter OOP JSON first, fallback to semantic rules)
- `graph_view`: `display` (cleanest Neo4j visualization), `reasoning` (verifier facts), or `full` (raw OOP graph)

If `password` is left empty, script will prompt password at runtime.

### OpenRouter settings (optional but recommended)

In `local_config.json`:
- `parser`: `llm_oop` or `hybrid_oop`
- `openrouter_model`: e.g. `openai/gpt-4o-mini`
- `openrouter_api_key`: your key (or leave empty and use env var)
- `oop_out`: where raw OOP classes/objects JSON is saved
- `compact_out`: where the short human-readable expression is saved
- `debug_out`: where parsed graph debug JSON is saved after every run
- `problem_spec_out`: where the verifier-facing problem variables are saved
- `problem_spec_yaml_out`: same problem spec in a YAML-like readable form

Or set env var:

```bash
export OPENROUTER_API_KEY=your_key
export OPENROUTER_MODEL=openai/gpt-4o-mini
```

## 3) Run extraction only (no Neo4j write)

```bash
python3 Formalizer/build_problem_graph.py --dry-run
```

## 4) Write graph to Neo4j

```bash
python3 Formalizer/build_problem_graph.py \
  --input Input/problem.txt \
  --uri neo4j://localhost:7687 \
  --user neo4j \
  --password your_password \
  --database neo4j \
  --clear
```

Force LLM OOP mode:

```bash
python3 Formalizer/build_problem_graph.py --parser llm_oop
```

Hybrid OOP mode (recommended):

```bash
python3 Formalizer/build_problem_graph.py --parser hybrid_oop
```

Clean display graph for Neo4j visualization:

```bash
python3 Formalizer/build_problem_graph.py --parser hybrid_oop --graph-view display
```

Reasoning graph for future answer checking:

```bash
python3 Formalizer/build_problem_graph.py --parser hybrid_oop --graph-view reasoning
```

Raw full OOP graph, including `Class`, `INSTANCE_OF`, and `CONTAINS_OBJECT` edges:

```bash
python3 Formalizer/build_problem_graph.py --parser hybrid_oop --graph-view full
```

Legacy relation JSON mode, kept only for comparison:

```bash
python3 Formalizer/build_problem_graph.py --parser llm_json
```

Legacy constructed-text mode, kept only for comparison:

```bash
python3 Formalizer/build_problem_graph.py --parser hybrid_text
```

### Debug outputs

After each run, open:

```text
Formalizer/graph_debug.json
Formalizer/problem_spec.json
Formalizer/problem_spec.yaml
```

This file shows the parsed `classes`, `objects`, `relationships`, backend used, and any LLM fallback error.
`problem_spec.json` / `problem_spec.yaml` is the compact input to the reference solver. For the coffee example it contains variables such as `morning_coffee_price`, `afternoon_coffee_price`, `days`, and `target`.

When the LLM OOP parser succeeds, open:

```text
Formalizer/compact_model.txt
Formalizer/oop_model.json
```

`compact_model.txt` is the short view for humans, for example:

```text
target:20day(1day(Nancy(double_espresso($3),iced_coffee($2.5))))
```

`oop_model.json` is the machine-readable class/object model returned by OpenRouter before it is converted into Neo4j graph nodes.

## Parser files

The file layout is intentionally split by responsibility:

```text
Formalizer/
  build_problem_graph.py      # main runner/orchestrator
  graph_model.py              # Node, Edge, Neo4j write, debug JSON
  problem_spec.py             # graph facts -> canonical verifier spec
  llm_openrouter.py           # OpenRouter calls and prompts
  parsers/
    oop_parser.py             # main parser: OOP JSON -> graph
    reasoning_graph.py        # clean math-fact graph for visualization/verifying
    semantic_parser.py        # rule-based fallback
    legacy_json_parser.py     # old JSON parser for comparison
    legacy_text_parser.py     # old DSL parser for comparison
```

## Reference solver

The runtime verifier should require only the problem and the student answer. A benchmark can still keep an official answer/official response for evaluation.

For the current coffee example:

```bash
python3 Formalizer/build_problem_graph.py --parser semantic --dry-run --graph-view display
python3 ReferenceSolver/reference_solver.py
```

This produces:

```text
ReferenceSolver/reference_steps.json
ReferenceSolver/reference_steps.yaml
```

The reference solver reads `Formalizer/problem_spec.json` and computes the reference steps deterministically. Do not use the official benchmark response as the main source of truth in the verifier pipeline; use it to evaluate whether the generated reference agrees with the dataset.

### Legacy constructed text DSL

`llm_text` / `hybrid_text` asks OpenRouter to output lines like:

```text
ENTITY|Person|An
ENTITY|Person|Binh
ENTITY|Item|Keo
FACT|HAS_QUANTITY|Person:An|Item:Keo|50|keo|-
FACT|LESS_THAN_BY|Person:Binh|Person:An|3|keo|-
QUESTION|ASKS_FOR|Person:Binh|Item:Keo|-|-|-
```

This text is saved to `Formalizer/constructed_summary.txt` (or path from `constructed_out`) and then parsed into graph.

You can also use environment variables:

```bash
export NEO4J_URI=neo4j://localhost:7687
export NEO4J_USER=neo4j
export NEO4J_PASSWORD=your_password
export NEO4J_DATABASE=neo4j
python3 Formalizer/build_problem_graph.py --clear
```

## 5) One-click Run in VS Code

This repo includes `.vscode/launch.json` with 3 profiles:
- `Formalizer: Dry Run`
- `Formalizer: Import to Neo4j`
- `Formalizer: Import via OpenRouter`

Open **Run and Debug** in VS Code, choose one profile, then press **Run**.

## 6) Visualize in Neo4j Browser

Run this Cypher query:

```cypher
MATCH (n)-[r]->(m) RETURN n, r, m
```

## Graph model

Full OOP mode creates:
- `(:Class)` nodes for class definitions
- one node per problem object, labeled by its class name, e.g. `(:Person)`, `(:Item)`, `(:Quantity)`
- `(:Problem)-[:CONTAINS_OBJECT]->(:Object)`
- `(:Object)-[:INSTANCE_OF]->(:Class)`
- relationships returned by the LLM, e.g. `HAS_QUANTITY`, `HAS_PRICE`, `OCCURS_EVERY`, `ASKS_FOR`

Display view removes technical class/object edges, formula fan-out edges, activity helper nodes, and auto-expanded quantity helper nodes.
It is intended for the clearest Neo4j visualization.

Reasoning view removes technical class/object edges and keeps math facts such as `STARTS_WITH`, `SPENDS`, `FRACTION_OF`, `MULTIPLE_OF`, `HAS_RATE`, `HAS_TARGET_PERIOD`, and `ASKS_FOR`.
This view is intended for the later student-solution verifier.

The OOP prompt is intentionally a formalizer only. It asks the LLM not to compute final answers. It may encode stated dependencies such as fractions and multiplicative references because those are facts needed for verification.
