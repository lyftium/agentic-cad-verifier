"""Minimal zero-dependency stdio JSON-RPC 2.0 MCP server exposing CAD verification tools."""

from __future__ import annotations

import hashlib
import json
import math
import re
import sys
import uuid
import xml.etree.ElementTree as ET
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
    {
        "name": "audit_dxf_drawing",
        "description": "Audit ASCII DXF DIMENSION overrides (DimFake group 1 vs 42) and TOLERANCE FCF frames with SHA-256 receipt.",
        "inputSchema": {
            "type": "object",
            "required": ["dxf_text"],
            "properties": {
                "dxf_text": {"type": "string"},
                "declared_datums": {"type": "array", "items": {"type": "string"}},
            },
        },
    },
    {
        "name": "export_qif3_from_summary",
        "description": "Generate deterministic ISO 23952 QIF 3.0 XML (QPId UUIDv5) from datums and tolerances with SHA-256 receipt.",
        "inputSchema": {
            "type": "object",
            "required": ["part_name", "revision", "datums", "tolerances"],
            "properties": {
                "part_name": {"type": "string"},
                "revision": {"type": "string"},
                "unit": {"type": "string"},
                "datums": {"type": "array", "items": {"type": "string"}},
                "tolerances": {"type": "array", "items": {"type": "object"}},
            },
        },
    },
]

_DXF_GDT_MAP = {
    "j": "⌖", "c": "⏥", "b": "⊥", "f": "∥", "r": "◎", "d": "⌒", "e": "⌭",
    "u": "⏢", "h": "↗", "t": "⌰", "n": "Ø", "m": "(M)", "l": "(L)", "p": "(P)",
}
_FGDT_RE = re.compile(r"\{\\F[^;]*;([A-Za-z])\}", re.IGNORECASE)
_NUM_RE = re.compile(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)")
_DATUM_TEXT_RE = re.compile(r"\bDATUM\s+([A-Z])\b", re.IGNORECASE)
_DATUM_TOK_RE = re.compile(r"^([A-Z])(?:\(([MLP])\))?$", re.IGNORECASE)
_QIF3_NS = "http://qifstandards.org/xsd/qif3"


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _audit_dxf_drawing(dxf_text: str, declared_datums: list[str] | None = None) -> dict[str, Any]:
    lines = [ln.rstrip("\r") for ln in dxf_text.splitlines()]
    pairs: list[tuple[int, str]] = []
    for i in range(0, len(lines) - 1, 2):
        try:
            pairs.append((int(lines[i].strip()), lines[i + 1].strip()))
        except ValueError:
            continue
    in_ent = False
    cur_t: str | None = None
    cur_f: dict[int, list[str]] = {}
    ents: list[tuple[str, dict[int, list[str]]]] = []
    i = 0
    while i < len(pairs):
        c, v = pairs[i]
        if c == 0 and v.upper() == "SECTION" and i + 1 < len(pairs) and pairs[i + 1][0] == 2:
            in_ent = pairs[i + 1][1].upper() == "ENTITIES"
            i += 2
            continue
        if in_ent and c == 0:
            if cur_t is not None:
                ents.append((cur_t, cur_f))
            if v.upper() == "ENDSEC":
                in_ent = False
                cur_t, cur_f = None, {}
            else:
                cur_t, cur_f = v.upper(), {}
        elif in_ent and cur_t is not None:
            cur_f.setdefault(c, []).append(v)
        i += 1
    if cur_t is not None:
        ents.append((cur_t, cur_f))

    if declared_datums is not None:
        datums = [str(d).strip().upper() for d in declared_datums if str(d).strip()]
    else:
        datums = []
        for et, ef in ents:
            if et in {"TEXT", "MTEXT"}:
                for m in _DATUM_TEXT_RE.finditer(" ".join(ef.get(1, []))):
                    ltr = m.group(1).upper()
                    if ltr not in datums:
                        datums.append(ltr)
    datum_set = set(datums)
    findings: list[dict[str, str]] = []
    n_dims = n_tols = n_fake = n_gdt = 0
    for idx, (et, ef) in enumerate(ents):
        handle = (ef.get(5) or [f"E{idx}"])[0]
        if et == "DIMENSION":
            n_dims += 1
            ov = (ef.get(1) or [""])[0].strip()
            raw42 = (ef.get(42) or [""])[0].strip()
            if ov and "<>" not in ov and raw42:
                try:
                    actual = float(raw42)
                    nm = _NUM_RE.search(ov.replace(",", "."))
                    if nm and abs(float(nm.group(0)) - actual) > 1e-3:
                        n_fake += 1
                        findings.append(
                            {
                                "code": "DXF_FAKE_DIM",
                                "entity": handle,
                                "message": f"Overrides measured {actual:g} with '{ov}'.",
                            }
                        )
                except ValueError:
                    pass
        elif et == "TOLERANCE":
            n_tols += 1
            raw = " ".join(ef.get(1, []))
            dec = _FGDT_RE.sub(lambda m: _DXF_GDT_MAP.get(m.group(1).lower(), m.group(1)), raw)
            dec = dec.replace("{", "").replace("}", "").replace("%%v", "|").replace("%%V", "|")
            parts = [p.strip() for p in dec.split("|") if p.strip()]
            for ref in parts[2:]:
                dm = _DATUM_TOK_RE.match(ref)
                if dm and datum_set and dm.group(1).upper() not in datum_set:
                    n_gdt += 1
                    findings.append(
                        {
                            "code": "DXF_GDT_ISSUE",
                            "entity": handle,
                            "message": f"Undeclared datum '{dm.group(1).upper()}'.",
                        }
                    )
    return {
        "schema": "agentic_cad.dxf_audit.v1",
        "declared_datums": datums,
        "n_dimensions": n_dims,
        "n_tolerances": n_tols,
        "n_fake_dims": n_fake,
        "n_gdt_issues": n_gdt,
        "findings": findings,
        "sha256": _sha256_text(dxf_text),
        "human_verified": False,
    }


def _export_qif3_from_summary(
    part_name: str,
    revision: str,
    datums: list[str],
    tolerances: list[dict[str, Any]],
    unit: str = "mm",
) -> dict[str, Any]:
    ET.register_namespace("", _QIF3_NS)
    ns = lambda t: f"{{{_QIF3_NS}}}{t}"  # noqa: E731
    doc_key = f"{part_name}:{revision}:{unit}"
    root = ET.Element(ns("QIFDocument"), {"versionQIF": "3.0.0", "idMax": "1"})
    qpid = str(uuid.uuid5(uuid.NAMESPACE_URL, f"agentic-cad:qif3:{doc_key}"))
    ET.SubElement(root, ns("QPId")).text = qpid
    hdr = ET.SubElement(root, ns("Header"))
    app = ET.SubElement(hdr, ns("Application"))
    ET.SubElement(app, ns("Name")).text = "agentic-cad-verifier"
    ET.SubElement(hdr, ns("Description")).text = f"QIF 3.0 export for {part_name} Rev {revision}"
    next_id = 1

    def alloc() -> str:
        nonlocal next_id
        s = str(next_id)
        next_id += 1
        return s

    d_defs = ET.SubElement(root, ns("DatumDefinitions"))
    for d in datums:
        el = ET.SubElement(d_defs, ns("DatumDefinition"), {"id": alloc()})
        ET.SubElement(el, ns("DatumLabel")).text = str(d).strip().upper()

    chars = ET.SubElement(root, ns("Characteristics"))
    c_defs = ET.SubElement(chars, ns("CharacteristicDefinitions"))
    c_items = ET.SubElement(chars, ns("CharacteristicItems"))
    for idx, tol in enumerate(tolerances, start=1):
        did, iid = alloc(), alloc()
        name = str(tol.get("name") or f"tol_{idx}")
        cdef = ET.SubElement(c_defs, ns("GeometricCharacteristicDefinition"), {"id": did})
        ET.SubElement(cdef, ns("Name")).text = name
        if "magnitude" in tol and tol["magnitude"] is not None:
            ET.SubElement(cdef, ns("ToleranceValue")).text = str(tol["magnitude"])
        citem = ET.SubElement(c_items, ns("CharacteristicItem"), {"id": iid})
        ET.SubElement(citem, ns("Name")).text = name
        ET.SubElement(citem, ns("QPId")).text = str(uuid.uuid5(uuid.NAMESPACE_URL, f"agentic-cad:qif3:{doc_key}:{idx}"))
        ET.SubElement(citem, ns("CharacteristicDefinitionId")).text = did
        des = ET.SubElement(citem, ns("CharacteristicDesignator"))
        ET.SubElement(des, ns("Designator")).text = str(idx)
    root.set("idMax", str(max(1, next_id - 1)))
    ET.indent(root, space="  ")
    xml_out = '<?xml version="1.0" encoding="UTF-8"?>\n' + ET.tostring(root, encoding="unicode") + "\n"
    return {
        "schema": "qif.3.0",
        "qpid": qpid,
        "n_datums": len(datums),
        "n_characteristics": len(tolerances),
        "qif_xml": xml_out,
        "sha256": _sha256_text(xml_out),
        "human_verified": False,
    }


def _number(value: Any, name: str) -> float:
    """Accept only finite JSON numbers; reject booleans, numeric strings and NaN/inf."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite")
    return val


def _tolerance(args: Mapping[str, Any], name: str, default: float) -> float:
    if args.get(name) is None:
        return default
    val = _number(args[name], name)
    if val < 0.0:
        raise ValueError(f"{name} must be >= 0")
    return val


def _spec_from_dict(raw: Mapping[str, Any]) -> PartSpec:
    if not isinstance(raw, Mapping):
        raise ValueError("spec must be a JSON object")
    holes_raw = raw.get("holes") or ()
    if not isinstance(holes_raw, (list, tuple)):
        raise ValueError("holes must be a list")
    holes = []
    for idx, h in enumerate(holes_raw):
        if not isinstance(h, Mapping):
            raise ValueError(f"holes[{idx}] must be an object")
        holes.append(
            HoleFeature(
                x_mm=_number(h["x_mm"], f"holes[{idx}].x_mm"),
                y_mm=_number(h["y_mm"], f"holes[{idx}].y_mm"),
                diameter_mm=_number(h["diameter_mm"], f"holes[{idx}].diameter_mm"),
            )
        )
    return PartSpec(
        part_id=str(raw["part_id"]),
        family=str(raw["family"]),
        length_mm=_number(raw["length_mm"], "length_mm"),
        width_mm=_number(raw["width_mm"], "width_mm"),
        height_mm=_number(raw["height_mm"], "height_mm"),
        wall_thickness_mm=_number(raw.get("wall_thickness_mm", 4.0), "wall_thickness_mm"),
        fillet_radius_mm=_number(raw.get("fillet_radius_mm", 0.0), "fillet_radius_mm"),
        holes=tuple(holes),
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
                errs = spec.validate()
                if errs:
                    raise ValueError("invalid target_spec: " + "; ".join(errs))
                res = verify_step_against_spec(
                    str(args["step_text"]),
                    spec,
                    bbox_tol_mm=_tolerance(args, "bbox_tol_mm", 0.25),
                    volume_rel_tol=_tolerance(args, "volume_rel_tol", 0.02),
                )
                payload = {
                    "passed": res.passed,
                    "reward": res.reward,
                    "checks": res.checks,
                    "diagnostics": res.diagnostics,
                }
            elif name == "audit_dxf_drawing":
                dxf_text = args["dxf_text"]
                if not isinstance(dxf_text, str) or not dxf_text.strip():
                    raise ValueError("dxf_text must be a non-empty string")
                dec = args.get("declared_datums")
                payload = _audit_dxf_drawing(dxf_text, dec if isinstance(dec, list) else None)
            elif name == "export_qif3_from_summary":
                payload = _export_qif3_from_summary(
                    part_name=str(args["part_name"]),
                    revision=str(args["revision"]),
                    datums=list(args["datums"]),
                    tolerances=list(args["tolerances"]),
                    unit=str(args.get("unit") or "mm"),
                )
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
