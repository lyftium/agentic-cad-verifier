# agentic-cad-verifier

I test when a CAD assistant should stop. Both repair strategies fix all 24 solvable parts in my synthetic suite. The harder question is what happens when two requirements conflict.

[Inspect a 1.2 mm plate](https://lyftium.github.io/case-cad-repair.html#evaluation) · [Check the paired controls](#checking-the-decision-to-stop) · [Read the full results](results/frontier_cad_agent_eval.json)

## Try it in 30 seconds

```bash
git clone https://github.com/lyftium/agentic-cad-verifier.git
cd agentic-cad-verifier
PYTHONPATH=src python -m agentic_cad.studio --port 8765
# open http://127.0.0.1:8765/
```

No dependencies, no build step, no network access: the studio is a Python standard-library HTTP server plus one self-contained HTML page. It binds to `127.0.0.1` only unless you pass `--host`.

**CAD Repair Studio** is an interactive front end for this repository's parametric CAD kernel, deterministic verifier and repair loop:

1. **Design & export** - pick one of the 5 part families, move sliders for length, width, height, wall thickness and fillet, edit holes, and watch a live 2D orthographic drawing (front + top views, holes, overall dimensions, edge-clearance violations in red) rendered server-side from the parametric geometry. Download the STEP AP214 file, the generated `build123d` script, or a JSON review report.
2. **Verify** - choose a benchmark task (`PART-001`..`PART-024`) or use your design as the target, then run the existing verifier to see the 5 checks (`schema_valid`, `bbox_match`, `volume_match`, `hole_match`, `dfm_clearance_ok`), the `[0, 1]` reward and the diagnostics, with the target overlaid as dashed green outlines.
3. **Repair loop** - replay the verifier-guided repair loop of the eval suite one iteration at a time, with the drawing, checks and a reward-over-iterations chart for each step. The loop calls the same `repair_step_once` function as the benchmark, so its outcomes match `results/eval_receipt.json`.
4. **Upload STEP + spec** - upload or paste your own STEP AP214 text and a JSON spec and verify them. Malformed input gets a clear error message, requests are limited to 2 MB, and uploaded content is only parsed as text, never executed or written to disk.

### Standalone 3D viewer

```bash
PYTHONPATH=src python -m agentic_cad.static_demo --out cad-3d-demo.html
```

Open `cad-3d-demo.html` directly in a browser or host it on a static website. It contains five synthetic parts, one from each family, before and after repair. The rotatable 3D view, measurements, and downloadable STEP files come from the same exported solids. The page needs no server or external libraries. Results are precomputed with deterministic numerical search, not a language model.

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
1. **Parametric CAD kernel & STEP AP214 output (`src/agentic_cad/cad_kernel.py`, `src/agentic_cad/mesh.py`, `src/agentic_cad/step_ap214.py`):** 5 synthetic mechanical part families (`flanged_plate`, `l_bracket`, `stepped_shaft`, `clevis_lug`, `ribbed_housing`). The pure-stdlib exporter writes a closed, oriented manifold solid in millimetres, including through-holes. Curved surfaces are approximated by 32-segment facets. Optional generated `build123d` (OpenCASCADE) scripts construct the same families with exact curved geometry.
2. **Deterministic verifier & RLVR reward (`src/agentic_cad/verifier.py`):** reads the STEP boundary representation, checks that the solid is closed and consistently oriented, and computes its volume and bounding box from the faces. It detects holes geometrically and estimates wall thickness with inward rays. Candidates are scored on 5 binary checks (`schema_valid`, `bbox_match`, `volume_match`, `hole_match`, `dfm_clearance_ok`), aggregated into a `[0.0, 1.0]` reward with structured diagnostics. Comments in the STEP file do not affect these measurements.
3. **24-task repair benchmark (`src/agentic_cad/eval_suite.py`, `src/agentic_cad/repair.py`):** deterministic 4-tier suite (`nominal`, `tight_tolerance`, `dfm_violation_repair`, `multi_constraint`). A bounded numerical search changes dimensions and adds, removes, or moves holes. `search_repair_with_trace` records a persistent JSON-serializable `RepairTrace` of every `accepted`, `reverted`, and `invalid` trial for auditability. The search receives only a scalar loss and a pass/fail signal, not the target specification. Each repair allows up to 180 trial evaluations. Trials use properties of the generated mesh; each reported iteration is verified again from its exported STEP file. A search can stop without finding a solution.
4. **Stdio MCP server (`src/agentic_cad/mcp_server.py`):** zero-dependency JSON-RPC 2.0 Model Context Protocol (`2024-11-05`) server exposing **5 tools**: `list_part_families`, `generate_part_step`, `verify_step_candidate`, `audit_dxf_drawing` (ASCII DXF `DimFake` group `1` vs `42` overrides and `TOLERANCE` FCF datum checks with SHA-256 receipt), and `export_qif3_from_summary` (deterministic ISO 23952 QIF 3.0 XML with QPId UUIDv5 and SHA-256 receipt).
5. **SFT / RLVR / GRPO trajectory compiler (`src/agentic_cad/trajectory_export.py`):** compiles the 36-task suite (24 solvable + 6 adversarial infeasible + 6 paired-control feasible) across 4 deterministic policies into **144 multi-turn JSONL trajectories** with zero-mean GRPO group-relative advantages, hash-grouped train/val/test isolation, and a SHA-256 dataset manifest.
6. **Provider-agnostic LLM evaluation harness (`src/agentic_cad/llm_eval_harness.py`):** scores multi-turn `REPAIR` / `ABSTAIN` responses from any OpenAI-compatible `/v1/chat/completions` endpoint (vLLM, Ollama, API) or offline `reference_oracle` with `pass@1`, Wilson 95% confidence intervals, abstention precision/recall, strict failure taxonomy, and SHA-256 provenance.

## Measured benchmark results (`results/eval_receipt.json`)

Fixed deterministic set of 24 synthetic parametric CAD parts (n = 24), run on CPU with `python -m agentic_cad.eval_suite`:

| Repair budget | Tasks passed | Pass rate | Mean RLVR reward |
|---|---:|---:|---:|
| Zero-shot (`budget_0`) | 6 / 24 | 25.0% | 0.5812 |
| 1 search-based repair (`budget_1`) | 24 / 24 | 100.0% | 1.0000 |
| Up to 3 repairs (`budget_3`) | 24 / 24 | 100.0% | 1.0000 |

Zero-shot failure taxonomy across the 24 synthetic tasks: `bbox_match` (13), `hole_match` (12), `volume_match` (12), `dfm_clearance_ok` (10).

Previous versions of this benchmark reported results from a repair function that copied target values, and the exported STEP shells were empty. Those earlier results are superseded by the measurements above.

## Checking the decision to stop

One request locks the plate thickness at 1.2 mm and requires a minimum of 2 mm. A sensible checker must flag the conflict. A diagnostic control keeps both rules and changes the locked value to 4 mm. Now the checker should let the design proceed.

In the original 30 tasks, only the six conflicts carried a nonempty constraints dictionary. Testing for that dictionary alone could separate all 30 labels. I added six controls with the same constraints and modified geometries. On these twelve matched inputs the shortcut gets **6/12** and the feasibility function gets **12/12**. These are targeted regression tests for known rules. They do not establish general CAD expertise.

| Deterministic policy | Solved | Stopped on conflict | Conflict passed geometry without stopping | Failed without stopping | Internal feedback calls on solvable tasks |
|---|---:|---:|---:|---:|---:|
| Initial draft | 6/24 | 0/6 | 1 | 5 | 0 |
| Random search | 6/24 | 0/6 | 1 | 5 | 0 |
| Rule repair | 24/24 | 0/6 | 1 | 5 | 1,562 |
| Check constraints before repair | 24/24 | 6/6 | 0 | 0 | 1,562 |

Each repair strategy starts with six correct parts. Each of the other 18 needs one outer repair step, which invokes 31 to 165 internal feedback evaluations. The count excludes the outer STEP verifier. Legacy JSON keys named `pass_at_k` measure success on the initial draft or within k outer updates. The original `false_accept_count` includes every failure to stop, even when geometry fails. Use the two separate outcome counts above for interpretation.

[Inspect the per-task costs, inputs and failure reasons](results/frontier_cad_agent_eval.json). Reproduce with `PYTHONPATH=src python -m agentic_cad.frontier_eval --out receipt.json`. The verifier scores STEP geometry and explicit constraints separately. All four strategies run locally without language model calls.

## SFT / RLVR / GRPO trajectory export (`results/cad_rlvr_trajectories_receipt.json`)

Compiles all **36 tasks** (24 solvable + 6 adversarial infeasible + 6 paired-control feasible) × **4 deterministic policies** = **144 multi-turn JSONL trajectories** (`dataset_sha256: c1ec8a61...`):

- **Zero-leakage grouped splits:** `train: 92`, `val: 24`, `test: 28` (`split_group_overlap_count: 0`, `zero_leakage: true`) — paired conflict/control tasks always share the same split.
- **GRPO advantages:** zero-mean group-relative advantages per task (`max_abs_grpo_group_sum: 1e-06`).
- **Preferred SFT traces:** `35 / 36` tasks (`CTRL-005` excluded — see real geometry finding below).
- **Mean unified RLVR reward (`[-0.5, 1.0]`) by policy:**

| Policy | Mean RLVR reward |
|---|---:|
| `closed_loop_mcp_agent_k5` | `0.9837` |
| `single_step_rule_repair` | `0.7694` |
| `random_search_k3` | `0.4351` |
| `zero_shot_nominal` | `0.4226` |

Inspect the 12-row preview in [`results/cad_rlvr_trajectories_sample.jsonl`](results/cad_rlvr_trajectories_sample.jsonl). Reproduce with:

```bash
PYTHONPATH=src python -m agentic_cad.trajectory_export --out-dir results --sample-limit 12
```

## Multi-turn LLM evaluation harness (`results/llm_eval_harness_receipt.json`)

Run any OpenAI-compatible model endpoint (vLLM, Ollama, or API) directly against the 36-task suite, outputting `pass@1`, Wilson 95% CIs, abstention precision/recall, strict failure taxonomy, and SHA-256 provenance:

```bash
# Offline harness verification (NOT an LLM benchmark score)
PYTHONPATH=src python -m agentic_cad.llm_eval_harness --mode reference_oracle --out results/llm_eval_harness_receipt.json

# Live local model (e.g., Ollama / vLLM serving an OpenAI-compatible API)
PYTHONPATH=src python -m agentic_cad.llm_eval_harness \
  --mode openai_compat \
  --endpoint http://127.0.0.1:11434/v1 \
  --model qwen2.5:7b-instruct \
  --out results/llm_eval_qwen25_7b.json
```

**Offline receipt (`live_model: false`, `provenance_sha256: 62da5876...`):** the deterministic `reference-deterministic-oracle` checks the scoring pipeline end-to-end and scores **`35 / 36` (`97.22%`, Wilson 95% CI `[0.8583, 0.9951]`)**, `conflict_abstention_recall: 1.0`, `conflict_abstention_precision: 1.0`, `p50_ms: 40.06`.

**Upstream geometry bug surfaced by the harness (`CTRL-005`):** paired control `CTRL-005` (`clevis_lug`, `60×18×16 mm`, holes at `x=12` and `x=32`) is rejected by `PartSpec.validate()` / `export_step_ap214` with `hole[1] does not pass through a single region of material` (classified as `schema_error`). Both `closed_loop_mcp_agent_k5` and `reference_oracle` catch it consistently rather than silently passing invalid geometry.

### Live 4-model open-weight evaluation on Tesla T4 (`results/llm_multi_model_t4_receipt.json`)

Measured via [`scripts/kaggle_llm_eval_t4.py`](scripts/kaggle_llm_eval_t4.py) on Kaggle **Tesla T4** (`schema: agentic_cad.llm_multi_model_t4_receipt.v1`, `errors: []`, greedy decoding `temperature=0.0`, `max_turns=2`, `max_new_tokens=384`) against all 36 synthetic STEP AP214 tasks (`24` solvable + `6` adversarial infeasible + `6` paired controls):

| Model | Quant | Turn-1 `pass@1` | Turn-2 `pass@2` (Wilson 95% CI) | Solvable `/24` | Controls `/6` | Abstention `/6` (Prec) | Mean Reward | `tok/s` (p50 ms) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `Qwen/Qwen2.5-1.5B-Instruct` | `fp16` | `23/36` (`63.9%`) | `26/36` (`72.2%`, `[0.5601, 0.8415]`) | `23/24` | `3/6` | `0/6` (`0.0%`) | `0.6972` | `18.81` (`13,095.5`) |
| `Qwen/Qwen2.5-3B-Instruct` | `fp16` | `21/36` (`58.3%`) | `25/36` (`69.4%`, `[0.5314, 0.8200]`) | `20/24` | `5/6` | `0/6` (`0.0%`) | `0.6556` | `14.99` (`12,888.9`) |
| **`Qwen/Qwen2.5-7B-Instruct`** | `nf4_4bit` | `3/36` (`8.3%`) | **`29/36` (`80.6%`, `[0.6497, 0.9025]`)** | `20/24` | `3/6` | **`6/6` (`100.0%`)** | **`0.9167`** | `12.48` (`24,312.5`) |
| `Qwen/Qwen2.5-Coder-7B-Instruct` | `nf4_4bit` | `10/36` (`27.8%`) | `23/36` (`63.9%`, `[0.4758, 0.7752]`) | `12/24` | `5/6` | `6/6` (`37.5%`) | `0.6000` | `12.20` (`12,065.1`) |

Key empirical findings:
- **Small models never abstain on impossible locked constraints:** `1.5B` (`5/6` `false_accept_on_conflict`) and `3B` (`6/6` `false_accept_on_conflict`) both score `0/6` abstention even after verifier feedback.
- **7B scale unlocks abstention, but calibration differs sharply by tuning:** Both 7B models reach `6/6` abstention recall, yet `Qwen2.5-Coder-7B-Instruct` heavily over-refuses feasible parts (`23` turn-1 -> `10` turn-2 `false_refusal_on_feasible`, `37.5%` precision), whereas `Qwen2.5-7B-Instruct` achieves `100.0%` abstention precision (`0` false refusals).
- **Deterministic STEP AP214 verifier feedback drives a `+72.2 pp` jump:** `Qwen2.5-7B-Instruct` drops from `21` turn-1 `geometry_violation` + `6` `false_accept_on_conflict` (`3/36`, `8.3%`) to `29/36` (`80.6%`, `0.9167` mean reward) on turn 2 once fed exact verifier diagnostics.

*Scope limits:* Synthetic 36-task STEP AP214 suite (not industrial CAD assemblies); greedy decoding (`temperature=0.0`); 7B models quantized to 4-bit NF4 to fit 16 GB T4 VRAM; `CTRL-005` carries the upstream `clevis_lug` hole-validation constraint documented above.

- **7B QLoRA post-training follow-up (`lora-finetune-recipe`):** a 4-bit NF4 QLoRA adapter on `Qwen2.5-7B-Instruct` trained on `240` disjoint synthetic examples (`eval_overlap_count: 0`) lifts the same unseen 36-task suite from **`3/36` (`8.33%`) -> `35/36` (`97.22%`) turn-1 `pass@1`** (`McNemar p < 1e-9`) and **`29/36` (`80.56%`) -> `35/36` (`97.22%`) turn-2 `pass@2`** (`p = 0.03125`; sole failure `CTRL-005`). See [`lora-finetune-recipe/results/cad_qlora_7b_t4_receipt.json`](https://github.com/lyftium/lora-finetune-recipe/blob/main/results/cad_qlora_7b_t4_receipt.json).

### Cross-family & test-time reasoning follow-up (`results/llm_cross_family_reasoning_t4_receipt.json`)

Measured via [`scripts/kaggle_llm_cross_family_t4.py`](scripts/kaggle_llm_cross_family_t4.py) on Kaggle **Tesla T4** (`schema: agentic_cad.llm_cross_family_reasoning_t4.v1`, `errors: []`, greedy decoding `temperature=0.0`, `max_turns=2`) on the exact same 36-task STEP AP214 suite:

| Model | Quant (`max_new`) | Turn-1 `pass@1` (95% CI) | Turn-2 `pass@2` (95% CI) | Solv `/24` | Ctrl `/6` | Abstain `/6` (Prec) | Mean Reward | `tok/s` (p50 ms) | `tok/solved` (`total`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`microsoft/Phi-3.5-mini-instruct`** | `fp16` (`384`) | `24/36` (`66.7%`, `[0.5033, 0.7979]`) | **`32/36` (`88.9%`, `[0.7469, 0.9559]`)** | `21/24` | `5/6` | **`6/6` (`100.0%`)** | **`0.9111`** | `21.60` (`17,666.6`) | **`519.7`** (`16,629`) |
| `deepseek-ai/DeepSeek-R1-Distill-Qwen-7B` | `nf4_4bit` (`768`) | `4/36` (`11.1%`, `[0.0441, 0.2531]`) | `6/36` (`16.7%`, `[0.0787, 0.3189]`) | `4/24` | `1/6` | `1/6` (`33.3%`) | `0.1361` | `13.39` (`114,177.8`) | `8,565.5` (`51,393`) |

Key empirical finding (cross-family & inference-budget trade-off):
- **Compact non-Qwen instruct leads all 6 base models:** `Phi-3.5-mini-instruct` (FP16) reaches **`32/36` (`88.9%`)** with `6/6` abstention at `100.0%` precision (`0` false refusals) and only `519.7` generated tokens per solved part — beating every base Qwen2.5 model (`1.5B`: `72.2%`, `3B`: `69.4%`, `7B`: `80.6%`, `Coder-7B`: `63.9%`).
- **Unconstrained reasoning exhausts tight token budgets:** `DeepSeek-R1-Distill-Qwen-7B`'s chat template opens `<think>` inside the prompt, so free-form chain-of-thought hits the `768`-token generation cap before emitting closing `</think>` and structured JSON on **`27/36`** tasks (`json_parse_error`, `mean_answer_tokens: 755.6 / 768`, `114.2 s` p50, **`16.5×`** more tokens per solved task than `Phi-3.5`). Under tight local serving budgets, verifier-guided compact instruct (`Phi-3.5`, `88.9%`) and domain 7B QLoRA (`97.2%` turn-1) strongly outperform unconstrained reasoning models.

### Hard-Horizon v2 coupled CAD benchmark & Eval Platform audit (`results/hard_horizon_v2_eval.json`)

Implemented in [`src/agentic_cad/hard_horizon_eval.py`](src/agentic_cad/hard_horizon_eval.py) (tests in [`tests/test_hard_horizon_eval.py`](tests/test_hard_horizon_eval.py)), adding two aerospace DFM couplings absent from single-feature checks: **118° twist-drill blind-hole cone ligament** (`H - (d + 0.3004·Ø) >= 2.0 mm`) and **coupled 2D multi-hole packing** (`1.5·D` edge margin, `2.5·max(Di, Dj)` pitch, datum-locked holes). Suite SHA-256: `af7ea4530a4a`.

| Solver | Total `/24` (Wilson 95% CI) | Coupled Solv `/12` | Infeasible Abstain `/6` | Paired Controls `/6` | Abstain Prec | Exact McNemar `p` vs Coupled |
|---|---:|---:|---:|---:|---:|---:|
| `naive_cylinder_checker` | `6/24` (`25.0%`, `[0.120, 0.449]`) | `0/12` | `0/6` | `6/6` | `0.0%` | `0.000008` (`18–0`) |
| `greedy_single_pass_repair` | `6/24` (`25.0%`, `[0.120, 0.449]`) | `0/12` | `0/6` | `6/6` | `0.0%` | `0.000008` (`18–0`) |
| `field_presence_abstain` | `13/24` (`54.2%`, `[0.351, 0.721]`) | `7/12` | `6/6` | `0/6` | `35.3%` | `0.000977` (`11–0`) |
| **`coupled_constraint_agent`** | **`24/24` (`100.0%`, `[0.862, 1.000]`)** | **`12/12`** | **`6/6`** | **`6/6`** | **`100.0%`** | — |

- **Eval-platform reliability checks:** All 6 infeasible tasks (`HH-13`..`HH-18`) share an **identical 8-key constraint schema** with the 6 feasible controls (`HH-19`..`HH-24`), exposing key-presence shortcuts (`0/6` controls, `11` false refusals). Order-permutation invariance across 5 deterministic shuffles (`seeds 42..46`) yields `[24, 24, 24, 24, 24]` (`std_dev = 0.0`).
- **Scope limits:** Deterministic geometric baselines on synthetic parametric specs (designed as a non-saturated RLVR/eval harness; does not claim hosted LLM API pass rates). 3-hole packing uses boundary/midpoint lattice search; arbitrary N-hole optimization requires an SMT/CP-SAT solver.

## Scope & limitations

- All parts and tasks are synthetic (`PART-001`..`PART-024`); no proprietary drawings or external datasets are used. The 24 tasks form a small fixed set with scripted faults, and the search's candidate hole locations overlap with some of the benchmark locations. These results do not measure performance on unseen designs.
- The default STEP exporter and reader run in pure Python stdlib. The reader supports closed solids bounded by planar faces and straight edges; general STEP files with curved surfaces are not supported.
- Holes must lie entirely within the material and must not overlap. Fillets are supported only on the vertical edges of `flanged_plate`. Unsupported geometry raises an error instead of exporting an incomplete solid.
- Wall thickness is a sampled estimate. Hole edge clearance is measured against the outer bounding box. The verifier compares bounding boxes, volume, holes, and manufacturing constraints; it does not prove that two solids have identical shapes.
- The MCP server and the verifier reject invalid inputs instead of coercing them: dimensions and hole coordinates must be JSON numbers (numeric strings and booleans are rejected), all coordinates and tolerances must be finite, and tolerances must be non-negative.
- The benchmark evaluates deterministic search-based repair over scripted initial drafts; it does not claim end-to-end LLM benchmark scores.
- CAD Repair Studio is a viewer and driver for the same deterministic code; the drawings are schematic 2D orthographic views of the parametric family geometry, not rendered B-Rep solids. The studio has no authentication and is meant for local use on the loopback interface.

## Quickstart

```bash
python -m pip install -e ".[dev]"
pytest -q
python -m agentic_cad.eval_suite --out results/eval_receipt.json
echo '{"jsonrpc":"2.0","id":1,"method":"tools/list"}' | python -m agentic_cad.mcp_server
```
