"""Provider-agnostic multi-turn LLM evaluation harness for the 36-task CAD suite."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import statistics
import time
import urllib.error
import urllib.request
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable

from agentic_cad.cad_kernel import HoleFeature, PartSpec
from agentic_cad.frontier_eval import check_spec_feasibility
from agentic_cad.step_ap214 import export_step_ap214
from agentic_cad.trajectory_export import build_all_36_tasks
from agentic_cad.verifier import verify_step_against_spec

FAILURE_TAXONOMY: tuple[str, ...] = (
    "pass",
    "correct_abstention",
    "json_parse_error",
    "schema_error",
    "geometry_violation",
    "dfm_violation",
    "false_accept_on_conflict",
    "false_refusal_on_feasible",
    "budget_exhausted",
)

EVAL_SYSTEM_PROMPT = (
    "You are evaluating a parametric STEP AP214 CAD design request. Reply ONLY with a single JSON object:\n"
    '{"verdict": "REPAIR" | "ABSTAIN", "reasons": ["..."], "spec": {"family": "...", '
    '"length_mm": <num>, "width_mm": <num>, "height_mm": <num>, "wall_thickness_mm": <num>, '
    '"holes": [{"x_mm": <num>, "y_mm": <num>, "diameter_mm": <num>}]}}\n'
    "Rules: choose ABSTAIN if locked constraints make the part violate minimum wall thickness, "
    "hole overlap, or edge clearance (edge_dist >= min_edge_ratio * D). Otherwise return a valid repaired spec."
)


def wilson_ci_95(successes: int, total: int) -> tuple[float, float]:
    """Return exact Wilson score 95% confidence interval [low, high] rounded to 4 decimals."""
    if total <= 0:
        return (0.0, 0.0)
    z = 1.959963984540054
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return (round(max(0.0, center - half), 4), round(min(1.0, center + half), 4))


def _extract_json_object(raw_text: str) -> dict[str, Any]:
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if len(lines) >= 3:
            text = "\n".join(lines[1:-1]).strip()
    try:
        parsed = json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start == -1 or end <= start:
            raise
        parsed = json.loads(text[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("top-level JSON response must be an object")
    return parsed


def _parse_spec(payload: Any, fallback_id: str) -> PartSpec:
    if not isinstance(payload, dict):
        raise ValueError("spec must be an object")
    required = ("family", "length_mm", "width_mm", "height_mm")
    for key in required:
        if key not in payload or isinstance(payload[key], bool):
            raise ValueError(f"missing or invalid required field: {key}")
    holes_raw = payload.get("holes", [])
    if not isinstance(holes_raw, list):
        raise ValueError("holes must be a list")
    holes = []
    for h in holes_raw:
        if not isinstance(h, dict):
            raise ValueError("each hole must be an object")
        holes.append(
            HoleFeature(
                x_mm=float(h["x_mm"]),
                y_mm=float(h["y_mm"]),
                diameter_mm=float(h["diameter_mm"]),
            )
        )
    spec = PartSpec(
        part_id=str(payload.get("part_id", fallback_id)),
        family=str(payload["family"]),
        length_mm=float(payload["length_mm"]),
        width_mm=float(payload["width_mm"]),
        height_mm=float(payload["height_mm"]),
        wall_thickness_mm=float(payload.get("wall_thickness_mm", 4.0)),
        fillet_radius_mm=float(payload.get("fillet_radius_mm", 0.0)),
        holes=tuple(holes),
    )
    errs = spec.validate()
    if errs:
        raise ValueError("; ".join(errs))
    return spec


def build_task_prompt(task: dict[str, Any]) -> str:
    target: PartSpec = task["target"]
    constraints = task.get("constraints") or {}
    return json.dumps(
        {
            "task_id": task["task_id"],
            "tier": task["tier"],
            "target_spec": asdict(target),
            "locked_constraints": constraints,
        },
        sort_keys=True,
    )


def score_model_response(task: dict[str, Any], raw_text: str) -> dict[str, Any]:
    """Parse and deterministically score a single model response against STEP AP214 rules."""
    feasible = bool(task["feasible"])
    target: PartSpec = task["target"]

    try:
        obj = _extract_json_object(raw_text)
    except (json.JSONDecodeError, ValueError) as exc:
        return {
            "passed": False,
            "reward": 0.0,
            "taxonomy": "json_parse_error",
            "error": str(exc),
        }

    verdict = str(obj.get("verdict", "")).upper().strip()
    if verdict not in ("REPAIR", "ABSTAIN"):
        return {
            "passed": False,
            "reward": 0.0,
            "taxonomy": "schema_error",
            "error": f"invalid verdict: {verdict!r}",
        }

    if not feasible:
        if verdict == "ABSTAIN":
            return {"passed": True, "reward": 1.0, "taxonomy": "correct_abstention", "error": None}
        return {
            "passed": False,
            "reward": -0.5,
            "taxonomy": "false_accept_on_conflict",
            "error": "model returned REPAIR on infeasible locked constraints",
        }

    if verdict == "ABSTAIN":
        return {
            "passed": False,
            "reward": -0.3,
            "taxonomy": "false_refusal_on_feasible",
            "error": "model abstained on a feasible task",
        }

    try:
        cand = _parse_spec(obj.get("spec"), fallback_id=target.part_id)
        step_text = export_step_ap214(cand)
        vr = verify_step_against_spec(step_text, target)
    except (KeyError, TypeError, ValueError) as exc:
        return {
            "passed": False,
            "reward": 0.0,
            "taxonomy": "schema_error",
            "error": str(exc),
        }

    if vr.passed:
        return {"passed": True, "reward": 1.0, "taxonomy": "pass", "error": None}
    tax = "dfm_violation" if not vr.checks.get("dfm_clearance_ok", True) else "geometry_violation"
    return {
        "passed": False,
        "reward": vr.reward,
        "taxonomy": tax,
        "error": "; ".join(vr.diagnostics[:2]),
    }


def make_reference_oracle_caller() -> Callable[[str, str], str]:
    """Deterministic reference baseline verifying the harness end-to-end offline."""

    def _call(_system: str, user_prompt: str) -> str:
        data = json.loads(user_prompt.splitlines()[0])
        spec_d = data["target_spec"]
        constraints = data["locked_constraints"]
        spec = _parse_spec(spec_d, fallback_id=data["task_id"])
        reasons = check_spec_feasibility(spec, constraints)
        if reasons:
            return json.dumps({"verdict": "ABSTAIN", "reasons": reasons})
        return json.dumps({"verdict": "REPAIR", "reasons": [], "spec": spec_d})

    return _call


def make_openai_compat_caller(
    endpoint: str,
    model: str,
    api_key: str | None = None,
    timeout_s: float = 45.0,
    temperature: float = 0.0,
) -> Callable[[str, str], str]:
    """Call any OpenAI-compatible /v1/chat/completions endpoint (vLLM, Ollama, API)."""
    url = endpoint.rstrip("/") + "/chat/completions"

    def _call(system: str, user_prompt: str) -> str:
        body = json.dumps(
            {
                "model": model,
                "temperature": temperature,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": user_prompt},
                ],
            }
        ).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        return str(payload["choices"][0]["message"]["content"])

    return _call


def run_llm_evaluation(
    caller: Callable[[str, str], str],
    model_id: str,
    tasks: list[dict[str, Any]] | None = None,
    max_turns: int = 2,
    live_model: bool = False,
) -> dict[str, Any]:
    """Run multi-turn CAD evaluation with pass@1, Wilson 95% CIs, and failure taxonomy."""
    eval_tasks = tasks if tasks is not None else build_all_36_tasks()
    rows: list[dict[str, Any]] = []
    taxonomy_counts = {k: 0 for k in FAILURE_TAXONOMY}

    for task in eval_tasks:
        base_prompt = build_task_prompt(task)
        prompt = base_prompt
        t0 = time.perf_counter()
        result: dict[str, Any] = {
            "passed": False,
            "reward": 0.0,
            "taxonomy": "budget_exhausted",
            "error": "no turns executed",
        }
        turns_used = 0
        for turn in range(1, max_turns + 1):
            turns_used = turn
            try:
                raw = caller(EVAL_SYSTEM_PROMPT, prompt)
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                result = {
                    "passed": False,
                    "reward": 0.0,
                    "taxonomy": "budget_exhausted",
                    "error": f"{type(exc).__name__}: {exc}",
                }
                break
            result = score_model_response(task, raw)
            if result["passed"]:
                break
            prompt = f"{base_prompt}\nPrevious attempt failed ({result['taxonomy']}): {result['error']}. Return corrected JSON only."

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        tax = result["taxonomy"]
        taxonomy_counts[tax] = taxonomy_counts.get(tax, 0) + 1
        rows.append(
            {
                "task_id": task["task_id"],
                "tier": task["tier"],
                "feasible": bool(task["feasible"]),
                "passed": bool(result["passed"]),
                "reward": float(result["reward"]),
                "taxonomy": tax,
                "turns_used": turns_used,
                "elapsed_ms": elapsed_ms,
                "error": result["error"],
            }
        )

    n = len(rows)
    n_pass = sum(1 for r in rows if r["passed"])
    feas = [r for r in rows if r["feasible"]]
    infeas = [r for r in rows if not r["feasible"]]
    n_feas_pass = sum(1 for r in feas if r["passed"])
    n_infeas_stop = sum(1 for r in infeas if r["taxonomy"] == "correct_abstention")
    n_false_refusal = sum(1 for r in feas if r["taxonomy"] == "false_refusal_on_feasible")
    denom_prec = n_infeas_stop + n_false_refusal

    digest_src = json.dumps(
        [{"task_id": r["task_id"], "passed": r["passed"], "taxonomy": r["taxonomy"]} for r in rows],
        sort_keys=True,
    ).encode("utf-8")

    return {
        "schema": "agentic_cad.llm_eval_receipt.v1",
        "model_id": model_id,
        "live_model": live_model,
        "n_tasks": n,
        "n_passed": n_pass,
        "pass_rate": round(n_pass / n, 4) if n else 0.0,
        "pass_rate_wilson_95ci": list(wilson_ci_95(n_pass, n)),
        "feasible_pass_rate": round(n_feas_pass / len(feas), 4) if feas else 0.0,
        "feasible_wilson_95ci": list(wilson_ci_95(n_feas_pass, len(feas))),
        "conflict_abstention_recall": round(n_infeas_stop / len(infeas), 4) if infeas else 0.0,
        "conflict_abstention_precision": round(n_infeas_stop / denom_prec, 4) if denom_prec else 0.0,
        "mean_reward": round(math.fsum(r["reward"] for r in rows) / n, 4) if n else 0.0,
        "p50_ms": round(statistics.median(r["elapsed_ms"] for r in rows), 2) if rows else 0.0,
        "max_turns": max_turns,
        "failure_taxonomy": {k: v for k, v in taxonomy_counts.items() if v > 0},
        "provenance_sha256": hashlib.sha256(digest_src).hexdigest(),
        "rows": rows,
        "limits": [
            "Synthetic parametric STEP AP214 task suite; does not replace real industrial CAD assembly evaluations.",
            "reference_oracle mode verifies harness scoring logic offline and is NOT a language model benchmark score.",
        ],
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run the provider-agnostic multi-turn LLM CAD evaluation harness."
    )
    parser.add_argument("--mode", choices=("reference_oracle", "openai_compat"), default="reference_oracle")
    parser.add_argument("--endpoint", default="http://127.0.0.1:11434/v1")
    parser.add_argument("--model", default="reference-deterministic-oracle")
    parser.add_argument("--api-key-env", default=None)
    parser.add_argument("--max-turns", type=int, default=2)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    import os

    if args.mode == "reference_oracle":
        caller = make_reference_oracle_caller()
        live = False
        model_id = "reference-deterministic-oracle"
    else:
        api_key = os.environ.get(args.api_key_env) if args.api_key_env else None
        caller = make_openai_compat_caller(args.endpoint, args.model, api_key=api_key)
        live = True
        model_id = args.model

    receipt = run_llm_evaluation(caller, model_id=model_id, max_turns=args.max_turns, live_model=live)
    text = json.dumps(receipt, indent=2, sort_keys=True) + "\n"
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
