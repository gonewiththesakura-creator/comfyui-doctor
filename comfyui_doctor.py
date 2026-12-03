#!/usr/bin/env python3
"""ComfyUI-Doctor: Workflow validator, Wan 2.2 FPS/frame checker, 12G VRAM OOM detector, and HTML reporter."""

from __future__ import annotations

import argparse
import copy
from dataclasses import asdict, dataclass
import html
import json
from pathlib import Path
import sys
from typing import Any


VIDEO_NODE_HINTS = (
    "wan",
    "vhs_",
    "video",
    "animate",
    "hunyuan",
    "ltx",
    "cogvideo",
    "mochi",
)
MODEL_LOADER_FIELDS = ("ckpt_name", "unet_name", "vae_name", "clip_name", "lora_name")
WAN_FRAME_HINTS = ("wan", "hunyuan", "ltx", "animate")


@dataclass
class Finding:
    """Structured diagnostic issue found in a ComfyUI workflow."""

    severity: str  # "error" | "warning" | "info"
    node_id: str
    node_type: str
    code: str
    message: str
    suggestion: str


def detect_format(data: Any) -> str:
    """Identify whether parsed JSON is ComfyUI 'ui' workflow or 'api' prompt format."""
    if not isinstance(data, dict):
        raise ValueError("Workflow JSON root must be an object.")
    if isinstance(data.get("nodes"), list):
        return "ui"
    if data and all(
        isinstance(v, dict) and "class_type" in v and isinstance(v.get("inputs", {}), dict)
        for v in data.values()
    ):
        return "api"
    raise ValueError("Unrecognized ComfyUI JSON format (expected UI 'nodes'/'links' or API prompt dict).")


def _is_video_node(node_type: str) -> bool:
    low = node_type.lower()
    return any(h in low for h in VIDEO_NODE_HINTS)


def _is_wan_frame_node(node_type: str) -> bool:
    low = node_type.lower()
    return any(h in low for h in WAN_FRAME_HINTS)


def _align_4k_plus_1_down(frames: int) -> int:
    """Align frame count > 1 down to nearest 4k+1 (minimum 5)."""
    if frames <= 1:
        return frames
    if frames < 5:
        return 5
    return ((frames - 1) // 4) * 4 + 1


def _extract_node_fields_ui(node: dict[str, Any]) -> dict[str, Any]:
    """Extract normalized named parameters from UI node widgets_values (dict or known list layouts)."""
    node_type = str(node.get("type", ""))
    low = node_type.lower()
    wv = node.get("widgets_values")
    fields: dict[str, Any] = {}

    if isinstance(wv, dict):
        for k, v in wv.items():
            if k != "videopreview":
                fields[k] = v
        return fields

    if not isinstance(wv, list):
        return fields

    if "unetloader" in low and len(wv) >= 2:
        fields["unet_name"] = wv[0]
        fields["weight_dtype"] = wv[1]
    elif "checkpointloader" in low and len(wv) >= 1:
        fields["ckpt_name"] = wv[0]
    elif "vaeloader" in low and len(wv) >= 1:
        fields["vae_name"] = wv[0]
    elif "cliploader" in low and len(wv) >= 1:
        fields["clip_name"] = wv[0]
    elif "loraloader" in low and len(wv) >= 1:
        fields["lora_name"] = wv[0]
    elif "ksampler" in low and len(wv) >= 3:
        # Standard KSampler: [seed, control, steps, cfg, sampler_name, scheduler, denoise]
        if isinstance(wv[2], (int, float)):
            fields["steps"] = wv[2]
    elif "emptylatentimage" in low and len(wv) >= 3:
        fields["width"], fields["height"], fields["batch_size"] = wv[0], wv[1], wv[2]
    elif any(k in low for k in ("wanimagetovideo", "wananimatetovideo", "emptyhunyuanlatentvideo", "emptywanlatentvideo")):
        if len(wv) >= 4:
            fields["width"], fields["height"], fields["length"], fields["batch_size"] = wv[0], wv[1], wv[2], wv[3]
    return fields


def _has_linked_input(node: dict[str, Any], input_name: str) -> bool:
    for inp in node.get("inputs") or []:
        if isinstance(inp, dict) and inp.get("name") == input_name and inp.get("link") is not None:
            return True
    return False


def _collect_loader_fps_ui(nodes: list[dict[str, Any]]) -> list[tuple[str, float]]:
    fps_list: list[tuple[str, float]] = []
    for n in nodes:
        t = str(n.get("type", ""))
        nid = str(n.get("id", "?"))
        if "loadvideo" in t.lower():
            fields = _extract_node_fields_ui(n)
            fr = fields.get("force_rate")
            if isinstance(fr, (int, float)) and fr > 0:
                fps_list.append((nid, float(fr)))
    return fps_list


def _collect_loader_fps_api(data: dict[str, Any]) -> list[tuple[str, float]]:
    fps_list: list[tuple[str, float]] = []
    for nid, n in data.items():
        t = str(n.get("class_type", ""))
        if "loadvideo" in t.lower():
            fr = (n.get("inputs") or {}).get("force_rate")
            if isinstance(fr, (int, float)) and fr > 0:
                fps_list.append((str(nid), float(fr)))
    return fps_list


def _check_common_fields(
    node_id: str,
    node_type: str,
    fields: dict[str, Any],
    findings: list[Finding],
    linked_inputs: set[str] | None = None,
) -> None:
    linked = linked_inputs or set()
    low = node_type.lower()

    for mf in MODEL_LOADER_FIELDS:
        if mf in fields and mf not in linked:
            val = fields[mf]
            if val is None or (isinstance(val, str) and not val.strip()):
                findings.append(
                    Finding(
                        severity="error",
                        node_id=node_id,
                        node_type=node_type,
                        code="EMPTY_MODEL_INPUT",
                        message=f"Model field '{mf}' is empty or unset.",
                        suggestion=f"Select a valid model checkpoint/file for '{mf}'.",
                    )
                )

    # Wan / video 4k+1 frame alignment check
    if _is_wan_frame_node(node_type):
        for fk in ("length", "num_frames", "frames"):
            if fk in fields and fk not in linked:
                fv = fields[fk]
                if isinstance(fv, (int, float)) and not isinstance(fv, bool) and int(fv) > 1:
                    iv = int(fv)
                    if (iv - 1) % 4 != 0:
                        target = _align_4k_plus_1_down(iv)
                        findings.append(
                            Finding(
                                severity="warning",
                                node_id=node_id,
                                node_type=node_type,
                                code="WAN_FRAME_NOT_4K_PLUS_1",
                                message=f"'{fk}' is {iv}, which does not satisfy Wan 4k+1 frame rule.",
                                suggestion=f"Adjust '{fk}' to {target} (or {target + 4}) to avoid tail truncation or shape mismatch.",
                            )
                        )

    # 12G VRAM OOM checks
    w = fields.get("width")
    h = fields.get("height")
    if (
        isinstance(w, (int, float))
        and isinstance(h, (int, float))
        and "width" not in linked
        and "height" not in linked
    ):
        area = int(w) * int(h)
        is_vid = _is_video_node(node_type)
        limit = 720 * 1280 if is_vid else 1024 * 1024
        if area > limit:
            findings.append(
                Finding(
                    severity="warning",
                    node_id=node_id,
                    node_type=node_type,
                    code="VRAM_12G_HIGH_RESOLUTION",
                    message=f"Resolution {int(w)}x{int(h)} ({area:,} px) risks OOM on 12G VRAM ({'video' if is_vid else 'image'} limit {limit:,} px).",
                    suggestion="Lower resolution (e.g. 480x832 for Wan video or <=1024x1024 for images) or run tiled/cloud.",
                )
            )

    bs = fields.get("batch_size")
    if isinstance(bs, (int, float)) and not isinstance(bs, bool) and int(bs) > 1 and "batch_size" not in linked:
        findings.append(
            Finding(
                severity="warning",
                node_id=node_id,
                node_type=node_type,
                code="VRAM_12G_BATCH_SIZE",
                message=f"batch_size={int(bs)} multiplies peak VRAM usage on 12G GPUs.",
                suggestion="Set batch_size to 1 on 12G cards (or use --fix-12g).",
            )
        )

    wd = fields.get("weight_dtype")
    if isinstance(wd, str) and wd.lower() == "fp32" and "weight_dtype" not in linked:
        findings.append(
            Finding(
                severity="warning",
                node_id=node_id,
                node_type=node_type,
                code="VRAM_12G_FP32_WEIGHTS",
                message="weight_dtype='fp32' doubles VRAM footprint vs fp8/fp16.",
                suggestion="Switch weight_dtype to 'fp8_e4m3fn' (or 'fp8_e4m3fn_fast') for 12G VRAM.",
            )
        )

    steps = fields.get("steps")
    if (
        "sampler" in low
        and isinstance(steps, (int, float))
        and not isinstance(steps, bool)
        and int(steps) > 40
        and "steps" not in linked
    ):
        findings.append(
            Finding(
                severity="info",
                node_id=node_id,
                node_type=node_type,
                code="HIGH_SAMPLER_STEPS",
                message=f"Sampler steps={int(steps)} (>40) may significantly slow generation.",
                suggestion="Consider 20-35 steps (or 4-8 steps if using LightX2V/distill LoRAs).",
            )
        )


def diagnose_workflow(data: dict[str, Any]) -> tuple[str, int, list[Finding]]:
    """Run all ComfyUI-Doctor checks and return (format_name, node_count, findings)."""
    fmt = detect_format(data)
    findings: list[Finding] = []

    if fmt == "ui":
        nodes = data.get("nodes", [])
        links = data.get("links", [])
        node_map: dict[int, dict[str, Any]] = {}
        for n in nodes:
            if isinstance(n, dict) and "id" in n:
                node_map[int(n["id"])] = n

        link_ids: set[int] = set()
        connected_nodes: set[int] = set()
        for lk in links:
            if not isinstance(lk, list) or len(lk) < 5:
                findings.append(
                    Finding("error", "?", "links", "MALFORMED_LINK", f"Malformed link entry: {lk!r}", "Remove or repair malformed link.")
                )
                continue
            lid, src_id, _, dst_id, _ = int(lk[0]), int(lk[1]), lk[2], int(lk[3]), lk[4]
            link_ids.add(lid)
            if src_id not in node_map:
                findings.append(
                    Finding("error", str(src_id), "link", "BROKEN_LINK_SOURCE", f"Link #{lid} references missing source node {src_id}.", "Reconnect or delete dangling link.")
                )
            else:
                connected_nodes.add(src_id)
            if dst_id not in node_map:
                findings.append(
                    Finding("error", str(dst_id), "link", "BROKEN_LINK_TARGET", f"Link #{lid} references missing target node {dst_id}.", "Reconnect or delete dangling link.")
                )
            else:
                connected_nodes.add(dst_id)

        loader_fps = _collect_loader_fps_ui(nodes)

        for n in nodes:
            nid_int = int(n.get("id", -1))
            nid = str(nid_int)
            ntype = str(n.get("type", "Unknown"))

            # Verify node input/output link refs exist in links table
            linked_inputs: set[str] = set()
            for inp in n.get("inputs") or []:
                if isinstance(inp, dict) and inp.get("link") is not None:
                    lid = int(inp["link"])
                    linked_inputs.add(str(inp.get("name", "")))
                    if lid not in link_ids:
                        findings.append(
                            Finding("error", nid, ntype, "MISSING_INPUT_LINK", f"Input '{inp.get('name')}' references missing link #{lid}.", "Re-wire the missing input connection.")
                        )
            for out in n.get("outputs") or []:
                if isinstance(out, dict):
                    for lid in out.get("links") or []:
                        if int(lid) not in link_ids:
                            findings.append(
                                Finding("error", nid, ntype, "MISSING_OUTPUT_LINK", f"Output '{out.get('name')}' references missing link #{lid}.", "Re-wire or clean stale output link ID.")
                            )

            if len(nodes) > 1 and nid_int not in connected_nodes and ntype not in ("Note", "MarkdownNote", "Reroute"):
                findings.append(
                    Finding("info", nid, ntype, "ORPHAN_NODE", "Node has no incoming or outgoing links.", "Connect this node to the graph or remove it to keep the workflow clean.")
                )

            fields = _extract_node_fields_ui(n)
            _check_common_fields(nid, ntype, fields, findings, linked_inputs)

            # VHS_VideoCombine FPS mismatch check
            if "videocombine" in ntype.lower() and "frame_rate" not in linked_inputs:
                fr = fields.get("frame_rate")
                if isinstance(fr, (int, float)) and loader_fps:
                    for src_nid, src_fps in loader_fps:
                        if abs(float(fr) - src_fps) > 0.01:
                            findings.append(
                                Finding(
                                    "warning",
                                    nid,
                                    ntype,
                                    "FPS_MISMATCH",
                                    f"VHS_VideoCombine frame_rate={fr} differs from VHS_LoadVideo (node {src_nid}) force_rate={src_fps}.",
                                    f"Sync frame_rate to {src_fps:g} (or wire frame_rate dynamically) to prevent speed/audio drift.",
                                )
                            )
                            break

        return fmt, len(nodes), findings

    # API prompt dict format
    node_ids = set(data.keys())
    referenced: set[str] = set()
    loader_fps = _collect_loader_fps_api(data)

    for nid, node in data.items():
        ntype = str(node.get("class_type", "Unknown"))
        inputs = node.get("inputs") or {}
        linked_inputs = set()

        for k, v in inputs.items():
            if isinstance(v, list) and len(v) == 2 and isinstance(v[1], int):
                src = str(v[0])
                linked_inputs.add(k)
                if src not in node_ids:
                    findings.append(
                        Finding("error", str(nid), ntype, "BROKEN_API_LINK", f"Input '{k}' references missing node '{src}'.", "Fix or replace the missing upstream node ID.")
                    )
                else:
                    referenced.add(src)
                    referenced.add(str(nid))

        _check_common_fields(str(nid), ntype, inputs, findings, linked_inputs)

        if "videocombine" in ntype.lower() and "frame_rate" not in linked_inputs:
            fr = inputs.get("frame_rate")
            if isinstance(fr, (int, float)) and loader_fps:
                for src_nid, src_fps in loader_fps:
                    if abs(float(fr) - src_fps) > 0.01:
                        findings.append(
                            Finding(
                                "warning",
                                str(nid),
                                ntype,
                                "FPS_MISMATCH",
                                f"VHS_VideoCombine frame_rate={fr} differs from VHS_LoadVideo (node {src_nid}) force_rate={src_fps}.",
                                f"Sync frame_rate to {src_fps:g} to prevent video/audio duration mismatch.",
                            )
                        )
                        break

    if len(data) > 1:
        for nid, node in data.items():
            if str(nid) not in referenced:
                findings.append(
                    Finding("info", str(nid), str(node.get("class_type", "Unknown")), "ORPHAN_NODE", "Node is disconnected from all other nodes.", "Connect or remove unused node.")
                )

    return fmt, len(data), findings


def apply_fix_12g(data: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Return a safely patched copy of the workflow for 12G VRAM + FPS/Wan frame alignment."""
    fmt = detect_format(data)
    patched = copy.deepcopy(data)
    edits: list[str] = []

    if fmt == "ui":
        nodes = patched.get("nodes", [])
        loader_fps = _collect_loader_fps_ui(nodes)
        target_fps = loader_fps[0][1] if loader_fps else None

        for n in nodes:
            nid = n.get("id", "?")
            ntype = str(n.get("type", ""))
            low = ntype.lower()
            wv = n.get("widgets_values")

            if isinstance(wv, dict):
                if "batch_size" in wv and isinstance(wv["batch_size"], (int, float)) and int(wv["batch_size"]) > 1 and not _has_linked_input(n, "batch_size"):
                    old = wv["batch_size"]
                    wv["batch_size"] = 1
                    edits.append(f"Node {nid} ({ntype}): batch_size {old} -> 1")
                if wv.get("weight_dtype") == "fp32" and not _has_linked_input(n, "weight_dtype"):
                    wv["weight_dtype"] = "fp8_e4m3fn"
                    edits.append(f"Node {nid} ({ntype}): weight_dtype fp32 -> fp8_e4m3fn")
                if _is_wan_frame_node(ntype):
                    for fk in ("length", "num_frames", "frames"):
                        if fk in wv and isinstance(wv[fk], (int, float)) and int(wv[fk]) > 1 and not _has_linked_input(n, fk):
                            old = int(wv[fk])
                            new = _align_4k_plus_1_down(old)
                            if new != old:
                                wv[fk] = new
                                edits.append(f"Node {nid} ({ntype}): {fk} {old} -> {new} (4k+1)")
                if "videocombine" in low and target_fps is not None and not _has_linked_input(n, "frame_rate"):
                    cur = wv.get("frame_rate")
                    if isinstance(cur, (int, float)) and abs(float(cur) - target_fps) > 0.01:
                        wv["frame_rate"] = int(target_fps) if target_fps.is_integer() else target_fps
                        edits.append(f"Node {nid} ({ntype}): frame_rate {cur} -> {wv['frame_rate']}")
            elif isinstance(wv, list):
                if "unetloader" in low and len(wv) >= 2 and wv[1] == "fp32":
                    wv[1] = "fp8_e4m3fn"
                    edits.append(f"Node {nid} ({ntype}): weight_dtype fp32 -> fp8_e4m3fn")
                elif "emptylatentimage" in low and len(wv) >= 3 and isinstance(wv[2], (int, float)) and int(wv[2]) > 1 and not _has_linked_input(n, "batch_size"):
                    old = wv[2]
                    wv[2] = 1
                    edits.append(f"Node {nid} ({ntype}): batch_size {old} -> 1")
                elif any(k in low for k in ("wanimagetovideo", "wananimatetovideo", "emptyhunyuanlatentvideo", "emptywanlatentvideo")):
                    if len(wv) >= 3 and isinstance(wv[2], (int, float)) and int(wv[2]) > 1 and not _has_linked_input(n, "length"):
                        old = int(wv[2])
                        new = _align_4k_plus_1_down(old)
                        if new != old:
                            wv[2] = new
                            edits.append(f"Node {nid} ({ntype}): length {old} -> {new} (4k+1)")
                    if len(wv) >= 4 and isinstance(wv[3], (int, float)) and int(wv[3]) > 1 and not _has_linked_input(n, "batch_size"):
                        old = wv[3]
                        wv[3] = 1
                        edits.append(f"Node {nid} ({ntype}): batch_size {old} -> 1")
        return patched, edits

    # API format
    loader_fps = _collect_loader_fps_api(patched)
    target_fps = loader_fps[0][1] if loader_fps else None
    for nid, node in patched.items():
        ntype = str(node.get("class_type", ""))
        low = ntype.lower()
        inputs = node.get("inputs") or {}

        if isinstance(inputs.get("batch_size"), (int, float)) and not isinstance(inputs.get("batch_size"), bool) and int(inputs["batch_size"]) > 1:
            old = inputs["batch_size"]
            inputs["batch_size"] = 1
            edits.append(f"Node {nid} ({ntype}): batch_size {old} -> 1")
        if inputs.get("weight_dtype") == "fp32":
            inputs["weight_dtype"] = "fp8_e4m3fn"
            edits.append(f"Node {nid} ({ntype}): weight_dtype fp32 -> fp8_e4m3fn")
        if _is_wan_frame_node(ntype):
            for fk in ("length", "num_frames", "frames"):
                val = inputs.get(fk)
                if isinstance(val, (int, float)) and not isinstance(val, bool) and int(val) > 1:
                    old = int(val)
                    new = _align_4k_plus_1_down(old)
                    if new != old:
                        inputs[fk] = new
                        edits.append(f"Node {nid} ({ntype}): {fk} {old} -> {new} (4k+1)")
        if "videocombine" in low and target_fps is not None and isinstance(inputs.get("frame_rate"), (int, float)):
            cur = inputs["frame_rate"]
            if abs(float(cur) - target_fps) > 0.01:
                inputs["frame_rate"] = int(target_fps) if target_fps.is_integer() else target_fps
                edits.append(f"Node {nid} ({ntype}): frame_rate {cur} -> {inputs['frame_rate']}")

    return patched, edits


def render_html_report(workflow_name: str, fmt: str, node_count: int, findings: list[Finding]) -> str:
    """Render a self-contained dark-mode HTML diagnostic report."""
    err_c = sum(1 for f in findings if f.severity == "error")
    warn_c = sum(1 for f in findings if f.severity == "warning")
    info_c = sum(1 for f in findings if f.severity == "info")

    rows = "\n".join(
        f"<tr>"
        f"<td><span class='badge {html.escape(f.severity)}'>{html.escape(f.severity.upper())}</span></td>"
        f"<td><code>{html.escape(f.node_id)}</code></td>"
        f"<td>{html.escape(f.node_type)}</td>"
        f"<td><code>{html.escape(f.code)}</code></td>"
        f"<td>{html.escape(f.message)}</td>"
        f"<td>{html.escape(f.suggestion)}</td>"
        f"</tr>"
        for f in findings
    )
    if not rows:
        rows = "<tr><td colspan='6' style='color:#34d399;text-align:center;padding:22px'>All checks passed — no issues detected!</td></tr>"

    return f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>ComfyUI-Doctor Report — {html.escape(workflow_name)}</title>
<style>
:root{{--bg:#0b0f17;--card:#121826;--border:#243047;--text:#eef2f9;--muted:#94a3b8}}
*{{box-sizing:border-box}}body{{margin:0;background:var(--bg);color:var(--text);font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;padding:28px;line-height:1.55}}
.wrap{{max-width:1180px;margin:0 auto}}h1{{margin:0 0 6px;font-size:1.65rem}}.sub{{color:var(--muted);margin:0 0 22px;font-size:.92rem}}
.kpis{{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:14px;margin-bottom:22px}}
.kpi{{background:var(--card);border:1px solid var(--border);border-radius:12px;padding:14px 18px}}
.kpi .lbl{{color:var(--muted);font-size:.8rem}}.kpi .val{{font-size:1.5rem;font-weight:700;margin-top:4px}}
.panel{{background:var(--card);border:1px solid var(--border);border-radius:12px;padding:18px;overflow-x:auto}}
table{{width:100%;border-collapse:collapse;font-size:.9rem}}th,td{{text-align:left;padding:10px;border-bottom:1px solid var(--border);vertical-align:top}}
th{{color:var(--muted);font-size:.82rem}}tr:last-child td{{border-bottom:none}}
.badge{{display:inline-block;padding:2px 8px;border-radius:999px;font-size:.75rem;font-weight:700}}
.badge.error{{background:rgba(248,113,113,.16);color:#f87171}}
.badge.warning{{background:rgba(251,191,36,.16);color:#fbbf24}}
.badge.info{{background:rgba(96,165,250,.16);color:#60a5fa}}
code{{background:#1e293b;padding:2px 6px;border-radius:5px;font-size:.84rem}}
</style>
</head>
<body>
<div class="wrap">
  <h1>ComfyUI-Doctor Diagnostic Report</h1>
  <p class="sub">File: <code>{html.escape(workflow_name)}</code> · Format: <code>{html.escape(fmt.upper())}</code> · Nodes: {node_count}</p>
  <div class="kpis">
    <div class="kpi"><div class="lbl">Errors</div><div class="val" style="color:#f87171">{err_c}</div></div>
    <div class="kpi"><div class="lbl">Warnings</div><div class="val" style="color:#fbbf24">{warn_c}</div></div>
    <div class="kpi"><div class="lbl">Info</div><div class="val" style="color:#60a5fa">{info_c}</div></div>
    <div class="kpi"><div class="lbl">Nodes Scanned</div><div class="val" style="color:#34d399">{node_count}</div></div>
  </div>
  <div class="panel">
    <table>
      <thead><tr><th>Severity</th><th>Node</th><th>Type</th><th>Code</th><th>Issue</th><th>Suggestion</th></tr></thead>
      <tbody>{rows}</tbody>
    </table>
  </div>
</div>
</body>
</html>"""


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Diagnose ComfyUI workflow JSONs for graph errors, Wan 2.2 FPS/frames, and 12G VRAM OOM risks.")
    parser.add_argument("workflow", help="Path to ComfyUI workflow (.json)")
    parser.add_argument("--html", metavar="PATH", help="Write self-contained HTML report to PATH")
    parser.add_argument("--json", action="store_true", help="Print diagnostic output as JSON")
    parser.add_argument("--fix-12g", metavar="OUT_JSON", help="Write a safely patched 12G-friendly workflow JSON")
    args = parser.parse_args(argv)

    wf_path = Path(args.workflow)
    try:
        raw = json.loads(wf_path.read_text(encoding="utf-8"))
        fmt, node_count, findings = diagnose_workflow(raw)
    except Exception as exc:
        print(f"[ERROR] Failed to parse '{wf_path}': {exc}", file=sys.stderr)
        return 1

    edits: list[str] = []
    if args.fix_12g:
        patched, edits = apply_fix_12g(raw)
        Path(args.fix_12g).write_text(json.dumps(patched, indent=2, ensure_ascii=False), encoding="utf-8")

    if args.html:
        Path(args.html).write_text(render_html_report(wf_path.name, fmt, node_count, findings), encoding="utf-8")

    err_count = sum(1 for f in findings if f.severity == "error")

    if args.json:
        payload = {
            "workflow": str(wf_path),
            "format": fmt,
            "node_count": node_count,
            "error_count": err_count,
            "findings": [asdict(f) for f in findings],
            "fix_12g_edits": edits,
        }
        print(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        print(f"ComfyUI-Doctor :: {wf_path.name} ({fmt.upper()} format, {node_count} nodes)")
        print(f"Summary: {err_count} error(s), {sum(1 for f in findings if f.severity == 'warning')} warning(s), {sum(1 for f in findings if f.severity == 'info')} info")
        for f in findings:
            print(f"  [{f.severity.upper()}] node {f.node_id} ({f.node_type}) {f.code}: {f.message}")
            print(f"           -> {f.suggestion}")
        if args.fix_12g:
            print(f"\n--fix-12g wrote '{args.fix_12g}' ({len(edits)} edit(s)):")
            for e in edits:
                print(f"  * {e}")

    return 2 if err_count > 0 else 0


if __name__ == "__main__":
    raise SystemExit(main())
