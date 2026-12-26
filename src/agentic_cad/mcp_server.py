"""Minimal zero-dependency stdio JSON-RPC 2.0 MCP server exposing CAD verification tools."""

from __future__ import annotations

import json
import sys
from typing import Any, Mapping

from agentic_cad.cad_kernel import (
    PART_FAMILIES,
    HoleFeature,
    PartSpec,
    analytical_properties,
    generate_build123d_script,
)
from agentic_cad.step_ap214 import export_step_ap214
from agentic_cad.verifier import verify_step_against_spec

PROTOCOL_VERSION = "2024-11-05"
SERVER_INFO = {"name": "agentic-cad-verifier", "version": "0.1.0"}

TOOLS: list[dict[str, Any]] = [
    {
        "name": "list_part_families",
        "description": "List supported parametric mechanical part families.",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "generate_part_step",
        "description": "Generate an ISO 10303-21 STEP AP214 part, analytical properties, and build123d script.",
        "inputSchema": {
            "type": "object",
            "required": ["part_id", "family", "length_mm", "width_mm", "height_mm"],
            "properties": {
                "part_id": {"type": "string"},
                "family": {"type": "string", "enum": list(PART_FAMILIES)},
                "length_mm": {"type": "number"},
                "width_mm": {"type": "number"},
                "height_mm": {"type": "number"},
                "wall_thickness_mm": {"type": "number"},
                "holes": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "required": ["x_mm", "y_mm", "diameter_mm"],
                        "properties": {
                            "x_mm": {"type": "number"},
                            "y_mm": {"type": "number"},
                            "diameter_mm": {"type": "number"},
                        },
                    },
                },
            },
        },
    },
    {
        "name": "verify_step_candidate",
        "description": "Verify a STEP AP214 text against a target PartSpec and return checks + RLVR reward.",
        "inputSchema": {
            "type": "object",
            "required": ["step_text", "target_spec"],
            "properties": {
                "step_text": {"type": "string"},
                "target_spec": {"type": "object"},
                "bbox_tol_mm": {"type": "number"},
                "volume_rel_tol": {"type": "number"},
            },
        },
    },
]


def _spec_from_dict(raw: Mapping[str, Any]) -> PartSpec:
    holes = tuple(
        HoleFeature(
            x_mm=float(h["x_mm"]),
            y_mm=float(h["y_mm"]),
            diameter_mm=float(h["diameter_mm"]),
        )
        for h in raw.get("holes") or ()
    )
    return PartSpec(
        part_id=str(raw["part_id"]),
        family=str(raw["family"]),
        length_mm=float(raw["length_mm"]),
        width_mm=float(raw["width_mm"]),
        height_mm=float(raw["height_mm"]),
        wall_thickness_mm=float(raw.get("wall_thickness_mm", 4.0)),
        fillet_radius_mm=float(raw.get("fillet_radius_mm", 0.0)),
        holes=holes,
    )


def handle_jsonrpc_request(request: Mapping[str, Any]) -> dict[str, Any] | None:
    """Process one JSON-RPC 2.0 MCP message and return the response dict (or None for notifications)."""
    req_id = request.get("id")
    method = str(request.get("method") or "")
    params = request.get("params") or {}

    if method == "notifications/initialized":
        return None

    if method == "initialize":
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {}},
                "serverInfo": SERVER_INFO,
            },
        }

    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": req_id, "result": {"tools": TOOLS}}

    if method == "tools/call":
        name = str(params.get("name") or "")
        args = params.get("arguments") or {}
        try:
            if name == "list_part_families":
                payload: Any = {"families": list(PART_FAMILIES)}
            elif name == "generate_part_step":
                spec = _spec_from_dict(args)
                errs = spec.validate()
                if errs:
                    raise ValueError("; ".join(errs))
                payload = {
                    "properties": analytical_properties(spec),
                    "step_ap214": export_step_ap214(spec),
                    "build123d_script": generate_build123d_script(spec),
                }
            elif name == "verify_step_candidate":
                spec = _spec_from_dict(args["target_spec"])
                res = verify_step_against_spec(
                    str(args["step_text"]),
                    spec,
                    bbox_tol_mm=float(args.get("bbox_tol_mm", 0.25)),
                    volume_rel_tol=float(args.get("volume_rel_tol", 0.02)),
                )
                payload = {
                    "passed": res.passed,
                    "reward": res.reward,
                    "checks": res.checks,
                    "diagnostics": res.diagnostics,
                }
            else:
                return {
                    "jsonrpc": "2.0",
                    "id": req_id,
                    "error": {"code": -32601, "message": f"Unknown tool: {name}"},
                }
        except (KeyError, TypeError, ValueError) as exc:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32602, "message": str(exc)},
            }

        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "result": {
                "content": [{"type": "text", "text": json.dumps(payload, sort_keys=True)}],
                "isError": False,
            },
        }

    return {
        "jsonrpc": "2.0",
        "id": req_id,
        "error": {"code": -32601, "message": f"Method not found: {method}"},
    }


def main() -> int:
    """Run newline-delimited JSON-RPC 2.0 MCP server on stdin/stdout."""
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        req = json.loads(line)
        resp = handle_jsonrpc_request(req)
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
