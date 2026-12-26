# agentic-cad-verifier

Parametric mechanical CAD generator (ISO 10303-21 STEP AP214 + `build123d` codegen), deterministic geometry & DFM verifier with dense RLVR/GRPO programmatic rewards, 24-task iterative-repair benchmark, and zero-dependency stdio JSON-RPC 2.0 MCP server.

## Why this repository exists

Evaluating or training agentic CAD models requires deterministic, machine-checkable verifiers rather than subjective visual inspection:
1. **Parametric CAD kernel & STEP AP214 output (`src/agentic_cad/cad_kernel.py`, `src/agentic_cad/step_ap214.py`):** 5 synthetic mechanical part families (`flanged_plate`, `l_bracket`, `stepped_shaft`, `clevis_lug`, `ribbed_housing`) with exact analytical bounding box, volume, wall-thickness, and hole edge-clearance calculations, pure-stdlib ISO 10303-21 STEP AP214 serialization, and runnable `build123d` (OpenCASCADE) Python script generation.
2. **Deterministic verifier & RLVR reward (`src/agentic_cad/verifier.py`):** parses STEP AP214 entities (`CARTESIAN_POINT`, `PLANE`, `CYLINDRICAL_SURFACE`, `MANIFOLD_SOLID_BREP`) and scores candidates on 5 binary checks (`schema_valid`, `bbox_match`, `volume_match`, `hole_match`, `dfm_clearance_ok`) aggregated into a `[0.0, 1.0]` reward with structured diagnostics.
3. **24-task agentic repair benchmark (`src/agentic_cad/eval_suite.py`):** deterministic 4-tier suite (`nominal`, `tight_tolerance`, `dfm_violation_repair`, `multi_constraint`) reproducing `results/eval_receipt.json` on CPU in under 1 second.
4. **Stdio MCP server (`src/agentic_cad/mcp_server.py`):** zero-dependency JSON-RPC 2.0 Model Context Protocol (`2024-11-05`) server exposing `list_part_families`, `generate_part_step`, and `verify_step_candidate`.

## Measured benchmark results (`results/eval_receipt.json`)

Reproduced deterministically on CPU (`python -m agentic_cad.eval_suite`):

| Repair budget | Tasks passed | Pass rate | Mean RLVR reward |
|---|---:|---:|---:|
| Zero-shot (`budget_0`) | 6 / 24 | 25.0% | 0.6417 |
| 1 verifier-guided repair (`budget_1`) | 18 / 24 | 75.0% | 0.8667 |
| Up to 3 repairs (`budget_3`) | 24 / 24 | 100.0% | 1.0000 |

Zero-shot failure taxonomy across the 24 synthetic tasks: `bbox_match` (12), `dfm_clearance_ok` (12), `volume_match` (10), `hole_match` (6).

## Scope & limitations

- All parts and tasks are synthetic (`PART-001`..`PART-024`); no proprietary drawings or external datasets are used.
- The default STEP exporter runs in pure Python stdlib so CI and verifier tests require no native OpenCASCADE binary; full B-Rep boolean execution is provided via generated `build123d` scripts when the optional `[cad]` extra is installed.
- The benchmark evaluates deterministic verifier-guided repair over scripted initial drafts; it does not claim end-to-end LLM benchmark scores.

## Quickstart

```bash
python -m pip install -e ".[dev]"
pytest -q
python -m agentic_cad.eval_suite --out results/eval_receipt.json
echo '{"jsonrpc":"2.0","id":1,"method":"tools/list"}' | python -m agentic_cad.mcp_server
```
