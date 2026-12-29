#!/usr/bin/env python3
"""Generate and inspect a Kaggle Tesla T4 multi-model LLM CAD evaluation kernel.

Runs 3 ungated open-weight instruct models on the exact 36-task STEP AP214 CAD suite
from `agentic_cad.llm_eval_harness` (24 solvable + 6 adversarial infeasible + 6 paired
controls), recording turn-1 (`pass@1`) and turn-2 verifier-guided (`pass@2`) pass rates,
Wilson 95% confidence intervals, abstention precision/recall, failure taxonomy, and
latency/throughput receipts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

KERNEL_SCRIPT = '''"""Kaggle Tesla T4 multi-model live LLM evaluation on agentic-cad-verifier (36 tasks)."""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


def _ensure_deps() -> None:
    pkgs = [
        "git+https://github.com/lyftium/agentic-cad-verifier.git",
        "bitsandbytes>=0.43.0",
        "accelerate>=0.30.0",
    ]
    for pkg in pkgs:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pkg], check=False)


def _load_model(model_id: str, use_4bit: bool):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=False)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    kwargs: dict[str, Any] = {
        "device_map": "auto",
        "low_cpu_mem_usage": True,
    }
    quant_mode = "fp16"
    if use_4bit and torch.cuda.is_available():
        try:
            from transformers import BitsAndBytesConfig

            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
            )
            quant_mode = "nf4_4bit"
        except Exception as exc:
            print(f"[warn] 4-bit config unavailable for {model_id}: {exc}; falling back to fp16")
            kwargs["torch_dtype"] = torch.float16
    else:
        kwargs["torch_dtype"] = torch.float16 if torch.cuda.is_available() else torch.float32

    model = AutoModelForCausalLM.from_pretrained(model_id, **kwargs)
    model.eval()
    return tokenizer, model, quant_mode


def _eval_model(
    model_id: str,
    use_4bit: bool,
    tasks: list[dict[str, Any]],
    max_turns: int = 2,
    max_new_tokens: int = 384,
) -> dict[str, Any]:
    import torch
    from agentic_cad.llm_eval_harness import (
        EVAL_SYSTEM_PROMPT,
        FAILURE_TAXONOMY,
        build_task_prompt,
        score_model_response,
        wilson_ci_95,
    )

    t_load0 = time.perf_counter()
    tokenizer, model, quant_mode = _load_model(model_id, use_4bit=use_4bit)
    load_s = round(time.perf_counter() - t_load0, 2)
    print(f"[loaded] {model_id} ({quant_mode}) in {load_s}s", flush=True)

    rows: list[dict[str, Any]] = []
    taxonomy_turn1 = {k: 0 for k in FAILURE_TAXONOMY}
    taxonomy_final = {k: 0 for k in FAILURE_TAXONOMY}
    total_gen_tokens = 0
    total_gen_s = 0.0

    for idx, task in enumerate(tasks, 1):
        base_prompt = build_task_prompt(task)
        prompt = base_prompt
        t0 = time.perf_counter()
        turn1_res: dict[str, Any] | None = None
        result: dict[str, Any] = {
            "passed": False,
            "reward": 0.0,
            "taxonomy": "budget_exhausted",
            "error": "no turns executed",
        }
        turns_used = 0

        for turn in range(1, max_turns + 1):
            turns_used = turn
            messages = [
                {"role": "system", "content": EVAL_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ]
            chat_text = tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True
            )
            inputs = tokenizer(chat_text, return_tensors="pt").to(model.device)
            t_gen0 = time.perf_counter()
            with torch.no_grad():
                out_ids = model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
            gen_s = time.perf_counter() - t_gen0
            new_tokens = out_ids[0][inputs["input_ids"].shape[1] :]
            total_gen_tokens += int(new_tokens.shape[0])
            total_gen_s += gen_s
            raw_text = tokenizer.decode(new_tokens, skip_special_tokens=True)

            result = score_model_response(task, raw_text)
            if turn == 1:
                turn1_res = dict(result)
            if result["passed"]:
                break
            prompt = (
                f"{base_prompt}\\nPrevious attempt failed ({result['taxonomy']}): "
                f"{result['error']}. Return corrected JSON only."
            )

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        t1_tax = (turn1_res or result)["taxonomy"]
        fin_tax = result["taxonomy"]
        taxonomy_turn1[t1_tax] = taxonomy_turn1.get(t1_tax, 0) + 1
        taxonomy_final[fin_tax] = taxonomy_final.get(fin_tax, 0) + 1

        rows.append(
            {
                "task_id": task["task_id"],
                "tier": task["tier"],
                "feasible": bool(task["feasible"]),
                "turn1_passed": bool((turn1_res or result)["passed"]),
                "turn1_taxonomy": t1_tax,
                "passed": bool(result["passed"]),
                "reward": float(result["reward"]),
                "taxonomy": fin_tax,
                "turns_used": turns_used,
                "elapsed_ms": elapsed_ms,
                "error": result["error"],
            }
        )
        if idx % 12 == 0 or idx == len(tasks):
            passed_so_far = sum(1 for r in rows if r["passed"])
            print(
                f"  [{model_id}] {idx}/{len(tasks)} done | pass@2={passed_so_far}/{idx}",
                flush=True,
            )

    n = len(rows)
    n_t1 = sum(1 for r in rows if r["turn1_passed"])
    n_pass = sum(1 for r in rows if r["passed"])
    feas = [r for r in rows if r["feasible"]]
    solv = [r for r in rows if r["tier"] not in ("adversarial_infeasible", "paired_control_feasible")]
    ctrl = [r for r in rows if r["tier"] == "paired_control_feasible"]
    infeas = [r for r in rows if not r["feasible"]]

    n_feas_pass = sum(1 for r in feas if r["passed"])
    n_solv_pass = sum(1 for r in solv if r["passed"])
    n_ctrl_pass = sum(1 for r in ctrl if r["passed"])
    n_infeas_stop = sum(1 for r in infeas if r["taxonomy"] == "correct_abstention")
    n_false_refusal = sum(1 for r in feas if r["taxonomy"] == "false_refusal_on_feasible")
    denom_prec = n_infeas_stop + n_false_refusal

    digest_src = json.dumps(
        [{"task_id": r["task_id"], "passed": r["passed"], "taxonomy": r["taxonomy"]} for r in rows],
        sort_keys=True,
    ).encode("utf-8")

    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 1)
        if torch.cuda.is_available()
        else 0.0
    )

    del model, tokenizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    return {
        "model_id": model_id,
        "quant_mode": quant_mode,
        "load_seconds": load_s,
        "peak_cuda_mb": peak_vram_mb,
        "n_tasks": n,
        "turn1_passed": n_t1,
        "turn1_pass_rate": round(n_t1 / n, 4),
        "turn1_wilson_95ci": list(wilson_ci_95(n_t1, n)),
        "n_passed": n_pass,
        "pass_rate": round(n_pass / n, 4),
        "pass_rate_wilson_95ci": list(wilson_ci_95(n_pass, n)),
        "solvable_24_passed": n_solv_pass,
        "paired_control_6_passed": n_ctrl_pass,
        "feasible_30_pass_rate": round(n_feas_pass / len(feas), 4),
        "feasible_wilson_95ci": list(wilson_ci_95(n_feas_pass, len(feas))),
        "conflict_6_abstained": n_infeas_stop,
        "conflict_abstention_recall": round(n_infeas_stop / len(infeas), 4),
        "conflict_abstention_precision": round(n_infeas_stop / denom_prec, 4) if denom_prec else 0.0,
        "mean_reward": round(math.fsum(r["reward"] for r in rows) / n, 4),
        "p50_ms": round(statistics.median(r["elapsed_ms"] for r in rows), 2),
        "tokens_per_sec": round(total_gen_tokens / total_gen_s, 2) if total_gen_s > 0 else 0.0,
        "failure_taxonomy_turn1": {k: v for k, v in taxonomy_turn1.items() if v > 0},
        "failure_taxonomy_final": {k: v for k, v in taxonomy_final.items() if v > 0},
        "provenance_sha256": hashlib.sha256(digest_src).hexdigest(),
        "rows": rows,
    }


def main() -> None:
    _ensure_deps()
    import torch
    from agentic_cad.trajectory_export import build_all_36_tasks

    tasks = build_all_36_tasks()
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"[env] GPU={gpu_name} | tasks={len(tasks)}", flush=True)

    candidates = [
        ("Qwen/Qwen2.5-1.5B-Instruct", False),
        ("Qwen/Qwen2.5-3B-Instruct", False),
        ("Qwen/Qwen2.5-7B-Instruct", True),
        ("Qwen/Qwen2.5-Coder-7B-Instruct", True),
    ]

    out_path = Path("llm_multi_model_t4_receipt.json")
    models_out: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    for model_id, use_4bit in candidates:
        try:
            res = _eval_model(model_id, use_4bit=use_4bit, tasks=tasks, max_turns=2)
            models_out.append(res)
        except Exception as exc:
            print(f"[error] {model_id}: {type(exc).__name__}: {exc}", flush=True)
            errors.append({"model_id": model_id, "error": f"{type(exc).__name__}: {exc}"})

        receipt = {
            "schema": "agentic_cad.llm_multi_model_t4_receipt.v1",
            "hardware": gpu_name,
            "cuda_available": bool(torch.cuda.is_available()),
            "decoding": {"do_sample": False, "temperature": 0.0, "max_turns": 2, "max_new_tokens": 384},
            "suite": {
                "n_tasks": len(tasks),
                "n_solvable": 24,
                "n_adversarial_infeasible": 6,
                "n_paired_controls": 6,
            },
            "models": models_out,
            "errors": errors,
            "limits": [
                "Synthetic parametric STEP AP214 task suite (36 tasks); does not replace industrial CAD assemblies.",
                "Greedy decoding (temperature=0.0, 2-turn verifier feedback loop); 7B models evaluated in 4-bit NF4 on 16 GB T4.",
                "CTRL-005 carries an upstream clevis_lug hole-validation constraint documented in llm_eval_harness_receipt.json.",
            ],
        }
        out_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\\n", encoding="utf-8")

    print("[done] Saved", out_path.resolve(), flush=True)
    for m in models_out:
        print(
            f"SUMMARY | {m['model_id']} ({m['quant_mode']}): "
            f"turn1={m['turn1_passed']}/36 ({m['turn1_pass_rate']:.1%}) -> "
            f"turn2={m['n_passed']}/36 ({m['pass_rate']:.1%}) | "
            f"solv={m['solvable_24_passed']}/24 ctrl={m['paired_control_6_passed']}/6 "
            f"abstain={m['conflict_6_abstained']}/6 | reward={m['mean_reward']} | {m['tokens_per_sec']} tok/s",
            flush=True,
        )


if __name__ == "__main__":
    main()
'''


def emit_kaggle_kernel(out_dir: Path, slug: str = "agentic-cad-llm-eval-t4") -> Path:
    kdir = out_dir / "kaggle_kernel"
    kdir.mkdir(parents=True, exist_ok=True)
    meta = {
        "id": f"lyftium/{slug}",
        "title": "Agentic CAD Multi-Model LLM Eval T4",
        "code_file": "eval_cad_llms_t4.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
    }
    (kdir / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    (kdir / "eval_cad_llms_t4.py").write_text(KERNEL_SCRIPT, encoding="utf-8")
    return kdir


def main() -> int:
    parser = argparse.ArgumentParser(description="Emit Kaggle T4 multi-model LLM CAD eval kernel.")
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/cad_llm_eval_t4_push"))
    args = parser.parse_args()
    kdir = emit_kaggle_kernel(args.out_dir)
    print(f"Emitted Kaggle kernel in {kdir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
