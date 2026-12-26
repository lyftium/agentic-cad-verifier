# agentic-cad-verifier

## Try it in 30 seconds

```bash
git clone https://github.com/lyftium/agentic-cad-verifier.git
cd agentic-cad-verifier
PYTHONPATH=src python -m agentic_cad.studio --port 8765
# open http://127.0.0.1:8765/
```

No dependencies, no build step, no network access: the studio is a Python standard-library HTTP server plus one self-contained HTML page. It binds to `127.0.0.1` only unless you pass `--host`.

**CAD Repair Studio** is an interactive front end for this repository's parametric CAD kernel, deterministic verifier and repair loop:

1. **Design & export** - pick one of the 5 part families, move sliders for length, width, height, wall thickness and fillet, edit holes, and watch a live 2D orthographic drawing (front + top views, holes, overall dimensions, edge-clearance violations in red) rendered server-side from the kernel's analytic geometry. Download the STEP AP214 file, the generated `build123d` script, or a JSON review report.
2. **Verify** - choose a benchmark task (`PART-001`..`PART-024`) or use your design as the target, then run the existing verifier to see the 5 checks (`schema_valid`, `bbox_match`, `volume_match`, `hole_match`, `dfm_clearance_ok`), the `[0, 1]` reward and the diagnostics, with the target overlaid as dashed green outlines.
3. **Repair loop** - replay the verifier-guided repair loop of the eval suite one iteration at a time, with the drawing, checks and a reward-over-iterations chart for each step. The loop calls the same `repair_step_once` function as the benchmark, so its outcomes match `results/eval_receipt.json`.
4. **Upload STEP + spec** - upload or paste your own STEP AP214 text and a JSON spec and verify them. Malformed input gets a clear error message, requests are limited to 2 MB, and uploaded content is only parsed as text, never executed or written to disk.

### Studio JSON API

| Method | Endpoint | Body / query | Returns |
|---|---|---|---|
| GET | `/` | - | The studio page |
| GET | `/api/health` | - | `{"status": "ok"}` |
| GET | `/api/families` | - | Part families, check names and reward weights, body size limit |
| GET | `/api/tasks` | - | The 24 benchmark tasks with target and initial draft specs |
| POST | `/api/render` | `{"spec": {...}, "target"?: {...}}` | Analytic properties and the SVG drawing |
| POST | `/api/generate` | `{"spec": {...}}` | Properties, SVG, STEP AP214 text and `build123d` script |
| POST | `/api/verify` | `{"target": {...}}` or `{"task_id": "PART-007"}`, plus `"step_text"` or `"candidate": {...}`; optional `bbox_tol_mm`, `volume_rel_tol` | Checks, reward, diagnostics, parsed STEP facts, warnings, SVG and review report |
| POST | `/api/repair` | `{"task_id": "PART-004"}` or `{"target": {...}, "candidate": {...}}`; optional `max_repairs` (0..10, default 3) | Every iteration of the repair loop: candidate, checks, reward, diagnostics, SVG, repair action |
| POST | `/api/report` | Same as `/api/verify` | JSON review report |
| POST | `/api/download` | `{"kind": "step" \| "script" \| "report", "spec": {...}, "target"?: {...}}` | File download (`Content-Disposition: attachment`) |
| GET | `/api/download` | `?kind=step&spec=<URL-encoded JSON>` | Same as above, for plain links |

A spec is a JSON object with `family`, `length_mm`, `width_mm`, `height_mm`, and optionally `part_id`, `wall_thickness_mm`, `fillet_radius_mm` and `holes` (list of `{x_mm, y_mm, diameter_mm}`). Errors return a non-2xx status and `{"error": "<message>"}` (400 for invalid input, 404 for unknown tasks or endpoints, 413 above 2 MB).

```bash
curl -s http://127.0.0.1:8765/api/repair -H 'Content-Type: application/json' -d '{"task_id": "PART-004"}'
curl -s http://127.0.0.1:8765/api/verify -H 'Content-Type: application/json' \
  -d '{"step_text": "ISO-10303-21;\nHEADER;\nDATA;\nENDSEC;\nEND-ISO-10303-21;", "target": {"family": "flanged_plate", "length_mm": 100, "width_mm": 60, "height_mm": 10}}'
```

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
- CAD Repair Studio is a viewer and driver for the same deterministic code; the drawings are schematic 2D orthographic views of the analytic family geometry, not rendered B-Rep solids. The verifier reads volume and wall thickness from metadata comments written by this generator, so STEP files from other CAD systems will typically fail those checks. The studio has no authentication and is meant for local use on the loopback interface.

## Quickstart

```bash
python -m pip install -e ".[dev]"
pytest -q
python -m agentic_cad.eval_suite --out results/eval_receipt.json
echo '{"jsonrpc":"2.0","id":1,"method":"tools/list"}' | python -m agentic_cad.mcp_server
```
