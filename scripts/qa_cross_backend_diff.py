#!/usr/bin/env python3
"""Cross-backend MCP QA swarm & composition/lighting diff harness for ooo-engine.

Portable Python 3 stdlib-only CLI (zero external dependencies, zero hardcoded local paths).
Supports:
  - capture: Run headless MCP (`ooovio mcp --headless`) at 1280x720, execute
    `qa_run_autonomous_playtest_swarm`, `scene_analyze_composition_and_lighting`,
    and `render_frame_and_capture`, saving portable JSON + PNG artifacts.
  - diff: Compare two backend JSON/PNG captures (e.g., Metal 3 vs Vulkan 1.3 vs DX12),
    computing pure-Python BT.601 PNG SSIM and checking composition/lighting & QA swarm
    determinism regressions. Exits non-zero on any regression.
"""

from __future__ import annotations

import argparse
import json
import math
import struct
import subprocess
import sys
import zlib
from pathlib import Path
from typing import Any


def discover_ooovio_binary(explicit: str | None) -> Path:
    if explicit:
        p = Path(explicit)
        if p.is_file():
            return p
        raise FileNotFoundError(f"Specified ooovio binary not found: {explicit}")

    repo_root = Path(__file__).resolve().parent.parent
    candidates = [
        Path("build_cmake/ooo"),
        Path("build_cmake/Release/ooo.exe"),
        Path("build_dx12/Release/ooo.exe"),
        Path("build_dx12_cuda/Release/ooo.exe"),
        Path("build/ooo"),
        repo_root / "build_cmake" / "ooo",
        repo_root / "build_cmake" / "Release" / "ooo.exe",
        repo_root / "build_dx12" / "Release" / "ooo.exe",
        repo_root / "build_dx12_cuda" / "Release" / "ooo.exe",
        repo_root / "build" / "ooo",
        Path("build_cmake/ooovio"),
        Path("build_cmake/Release/ooovio.exe"),
        Path("build/ooovio"),
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        "Could not locate ooo CLI binary in build_cmake/ or build/; pass --ooovio <path>"
    )


def decode_png_rgb_or_rgba(png_path: Path) -> tuple[int, int, bytes]:
    """Decode an 8-bit non-interlaced RGB or RGBA PNG using only Python stdlib."""
    raw = png_path.read_bytes()
    if len(raw) < 8 or raw[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"Not a valid PNG file: {png_path.name}")

    pos = 8
    width = height = bit_depth = color_type = interlace = 0
    idat_chunks: list[bytes] = []

    while pos + 8 <= len(raw):
        chunk_len, chunk_type = struct.unpack(">I4s", raw[pos : pos + 8])
        pos += 8
        chunk_data = raw[pos : pos + chunk_len]
        pos += chunk_len + 4  # skip CRC
        if chunk_type == b"IHDR":
            width, height, bit_depth, color_type, _comp, _filt, interlace = struct.unpack(
                ">IIBBBBB", chunk_data
            )
        elif chunk_type == b"IDAT":
            idat_chunks.append(chunk_data)
        elif chunk_type == b"IEND":
            break

    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid PNG dimensions in {png_path.name}")
    if bit_depth != 8 or color_type not in (2, 6) or interlace != 0:
        raise ValueError(
            f"Unsupported PNG format in {png_path.name}: bit_depth={bit_depth}, "
            f"color_type={color_type}, interlace={interlace}"
        )

    bpp = 4 if color_type == 6 else 3
    stride = width * bpp
    decomp = zlib.decompress(b"".join(idat_chunks))
    expected_len = height * (stride + 1)
    if len(decomp) < expected_len:
        raise ValueError(f"Truncated PNG IDAT data in {png_path.name}")

    def paeth(a: int, b: int, c: int) -> int:
        p = a + b - c
        pa = abs(p - a)
        pb = abs(p - b)
        pc = abs(p - c)
        if pa <= pb and pa <= pc:
            return a
        return b if pb <= pc else c

    rgba = bytearray(width * height * 4)
    prev_row = bytearray(stride)
    cur_row = bytearray(stride)

    src_off = 0
    dst_off = 0
    for _y in range(height):
        filt = decomp[src_off]
        src_off += 1
        row_in = decomp[src_off : src_off + stride]
        src_off += stride

        if filt == 0:  # None
            cur_row[:] = row_in
        elif filt == 1:  # Sub
            for i in range(stride):
                left = cur_row[i - bpp] if i >= bpp else 0
                cur_row[i] = (row_in[i] + left) & 0xFF
        elif filt == 2:  # Up
            for i in range(stride):
                cur_row[i] = (row_in[i] + prev_row[i]) & 0xFF
        elif filt == 3:  # Average
            for i in range(stride):
                left = cur_row[i - bpp] if i >= bpp else 0
                cur_row[i] = (row_in[i] + ((left + prev_row[i]) >> 1)) & 0xFF
        elif filt == 4:  # Paeth
            for i in range(stride):
                left = cur_row[i - bpp] if i >= bpp else 0
                up = prev_row[i]
                up_left = prev_row[i - bpp] if i >= bpp else 0
                cur_row[i] = (row_in[i] + paeth(left, up, up_left)) & 0xFF
        else:
            raise ValueError(f"Unknown PNG scanline filter {filt} in {png_path.name}")

        if bpp == 4:
            rgba[dst_off : dst_off + stride] = cur_row
            dst_off += stride
        else:
            for x in range(width):
                si = x * 3
                rgba[dst_off] = cur_row[si]
                rgba[dst_off + 1] = cur_row[si + 1]
                rgba[dst_off + 2] = cur_row[si + 2]
                rgba[dst_off + 3] = 255
                dst_off += 4

        prev_row, cur_row = cur_row, prev_row

    return width, height, bytes(rgba)


def compute_rgba_ssim(rgba_a: bytes, rgba_b: bytes, width: int, height: int) -> float:
    n = width * height
    if n <= 0 or len(rgba_a) < n * 4 or len(rgba_b) < n * 4:
        return 0.0

    # Fast exact BT.601 global SSIM matching VioQaParity::ComputeRgbaSsim
    sum_a = 0.0
    sum_b = 0.0
    sum_a2 = 0.0
    sum_b2 = 0.0
    sum_ab = 0.0

    for i in range(0, n * 4, 4):
        la = 0.299 * rgba_a[i] + 0.587 * rgba_a[i + 1] + 0.114 * rgba_a[i + 2]
        lb = 0.299 * rgba_b[i] + 0.587 * rgba_b[i + 1] + 0.114 * rgba_b[i + 2]
        sum_a += la
        sum_b += lb
        sum_a2 += la * la
        sum_b2 += lb * lb
        sum_ab += la * lb

    inv_n = 1.0 / float(n)
    mu_a = sum_a * inv_n
    mu_b = sum_b * inv_n
    va = max(0.0, sum_a2 * inv_n - mu_a * mu_a)
    vb = max(0.0, sum_b2 * inv_n - mu_b * mu_b)
    cov = sum_ab * inv_n - mu_a * mu_b

    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    denom = (mu_a * mu_a + mu_b * mu_b + c1) * (va + vb + c2)
    if denom <= 1e-12:
        return 1.0
    return ((2.0 * mu_a * mu_b + c1) * (2.0 * cov + c2)) / denom


def extract_tool_payload(responses_by_id: dict[int, dict[str, Any]], req_id: int) -> dict[str, Any]:
    resp = responses_by_id.get(req_id)
    if not resp:
        raise RuntimeError(f"Missing MCP response for request id {req_id}")
    if "error" in resp:
        raise RuntimeError(f"MCP error for request id {req_id}: {resp['error']}")
    content = resp.get("result", {}).get("content", [])
    if not content:
        raise RuntimeError(f"Empty MCP tool content for request id {req_id}")
    text = content[0].get("text", "")
    return json.loads(text)


def cmd_capture(args: argparse.Namespace) -> int:
    ooovio_bin = discover_ooovio_binary(args.ooovio)
    out_json = Path(args.out_json)
    out_png = Path(args.out_png)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_png.parent.mkdir(parents=True, exist_ok=True)

    reqs: list[dict[str, Any]] = [
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "qa-cross-backend-diff", "version": "1.0"},
            },
        }
    ]
    next_id = 2

    if args.uproject:
        load_args: dict[str, Any] = {"uproject_path": args.uproject}
        if args.map:
            load_args["map"] = args.map
        reqs.append(
            {
                "jsonrpc": "2.0",
                "id": next_id,
                "method": "tools/call",
                "params": {"name": "project_load", "arguments": load_args},
            }
        )
        next_id += 1
    else:
        # Deterministic procedural showcase scene (works identically with zero external sample assets)
        scene_actors = [
            {
                "kind": "static_mesh",
                "shape": "plane",
                "size_cm": 1600,
                "location": [0, 0, 0],
                "color": [0.34, 0.56, 0.28, 1.0],
                "roughness": 0.78,
            },
            {
                "kind": "static_mesh",
                "shape": "box",
                "size_cm": 140,
                "location": [240, 0, 70],
                "color": [0.82, 0.42, 0.22, 1.0],
                "roughness": 0.45,
            },
            {
                "kind": "static_mesh",
                "shape": "box",
                "size_cm": 95,
                "location": [320, 210, 48],
                "color": [0.22, 0.58, 0.30, 1.0],
                "roughness": 0.65,
            },
            {
                "kind": "static_mesh",
                "shape": "box",
                "size_cm": 85,
                "location": [180, -220, 42],
                "color": [0.54, 0.56, 0.60, 1.0],
                "roughness": 0.55,
            },
        ]
        for actor_args in scene_actors:
            reqs.append(
                {
                    "jsonrpc": "2.0",
                    "id": next_id,
                    "method": "tools/call",
                    "params": {"name": "actor_spawn", "arguments": actor_args},
                }
            )
            next_id += 1
        reqs.append(
            {
                "jsonrpc": "2.0",
                "id": next_id,
                "method": "tools/call",
                "params": {
                    "name": "camera_set_transform",
                    "arguments": {"location": [-460, 0, 240], "rotation": [-20, 0, 0]},
                },
            }
        )
        next_id += 1

    reqs.append(
        {
            "jsonrpc": "2.0",
            "id": next_id,
            "method": "tools/call",
            "params": {"name": "world_tick", "arguments": {"steps": 12, "dt": 1.0 / 60.0}},
        }
    )
    next_id += 1

    swarm_id = next_id
    reqs.append(
        {
            "jsonrpc": "2.0",
            "id": swarm_id,
            "method": "tools/call",
            "params": {
                "name": "qa_run_autonomous_playtest_swarm",
                "arguments": {
                    "world_count": args.world_count,
                    "steps_per_world": args.steps_per_world,
                    "seed": args.seed,
                },
            },
        }
    )
    next_id += 1

    comp_id = next_id
    reqs.append(
        {
            "jsonrpc": "2.0",
            "id": comp_id,
            "method": "tools/call",
            "params": {
                "name": "scene_analyze_composition_and_lighting",
                "arguments": {"render_first": True},
            },
        }
    )
    next_id += 1

    cap_id = next_id
    reqs.append(
        {
            "jsonrpc": "2.0",
            "id": cap_id,
            "method": "tools/call",
            "params": {
                "name": "render_frame_and_capture",
                "arguments": {"output_path": str(out_png)},
            },
        }
    )

    cmd = [
        str(ooovio_bin),
        "mcp",
        "--headless",
        "--width",
        str(args.width),
        "--height",
        str(args.height),
    ]
    payload_in = "\n".join(json.dumps(r, separators=(",", ":")) for r in reqs) + "\n"
    proc = subprocess.run(cmd, input=payload_in, text=True, capture_output=True)
    if proc.returncode != 0:
        sys.stderr.write(f"ooovio mcp exited with code {proc.returncode}\n{proc.stderr}\n")
        return 1

    responses_by_id: dict[int, dict[str, Any]] = {}
    for line in proc.stdout.splitlines():
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj.get("id"), int):
            responses_by_id[obj["id"]] = obj

    swarm_res = extract_tool_payload(responses_by_id, swarm_id)
    comp_res = extract_tool_payload(responses_by_id, comp_id)
    cap_res = extract_tool_payload(responses_by_id, cap_id)

    if not out_png.is_file() or out_png.stat().st_size == 0:
        raise RuntimeError(f"Expected captured PNG was not created: {out_png.name}")

    backend_label = args.backend_label or comp_res.get("backend") or swarm_res.get("backend") or "unknown"
    report = {
        "schema_version": 1,
        "backend": backend_label,
        "width": args.width,
        "height": args.height,
        "png_filename": out_png.name,
        "composition_and_lighting": comp_res,
        "qa_swarm": swarm_res,
        "capture_ok": bool(cap_res.get("ok", True)),
    }
    out_json.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        f"Captured {backend_label} ({args.width}x{args.height}): "
        f"luma={comp_res.get('mean_luminance', 0.0):.4f}, "
        f"swarm={swarm_res.get('passed', 0)}/{swarm_res.get('worlds_run', 0)} "
        f"hash={str(swarm_res.get('swarm_hash', ''))[:12]}"
    )
    return 0


def cmd_diff(args: argparse.Namespace) -> int:
    base = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
    cand = json.loads(Path(args.candidate).read_text(encoding="utf-8"))

    b_comp = base.get("composition_and_lighting", {})
    c_comp = cand.get("composition_and_lighting", {})
    b_swarm = base.get("qa_swarm", {})
    c_swarm = cand.get("qa_swarm", {})

    regressions: list[str] = []

    bw, bh = int(b_comp.get("width", 0)), int(b_comp.get("height", 0))
    cw, ch = int(c_comp.get("width", 0)), int(c_comp.get("height", 0))
    if bw > 0 and cw > 0 and (bw != cw or bh != ch):
        regressions.append(f"resolution_mismatch: baseline={bw}x{bh} candidate={cw}x{ch}")

    image_ssim = -1.0
    if args.baseline_png and args.candidate_png:
        pw1, ph1, rgba1 = decode_png_rgb_or_rgba(Path(args.baseline_png))
        pw2, ph2, rgba2 = decode_png_rgb_or_rgba(Path(args.candidate_png))
        if pw1 != pw2 or ph1 != ph2:
            regressions.append(f"png_resolution_mismatch: baseline={pw1}x{ph1} candidate={pw2}x{ph2}")
            image_ssim = 0.0
        else:
            image_ssim = compute_rgba_ssim(rgba1, rgba2, pw1, ph1)
            if image_ssim < args.min_ssim:
                regressions.append(f"ssim_regression: actual={image_ssim:.4f} < min={args.min_ssim:.4f}")

    luma_delta = abs(float(c_comp.get("mean_luminance", 0.0)) - float(b_comp.get("mean_luminance", 0.0)))
    if luma_delta > args.max_luma_delta:
        regressions.append(f"mean_luminance_drift: delta={luma_delta:.4f} > max={args.max_luma_delta:.4f}")

    stddev_delta = abs(float(c_comp.get("luma_stddev", 0.0)) - float(b_comp.get("luma_stddev", 0.0)))
    if stddev_delta > args.max_stddev_delta:
        regressions.append(f"luma_stddev_drift: delta={stddev_delta:.4f} > max={args.max_stddev_delta:.4f}")

    contrast_delta = abs(float(c_comp.get("michelson_contrast", 0.0)) - float(b_comp.get("michelson_contrast", 0.0)))
    if contrast_delta > args.max_contrast_delta:
        regressions.append(f"michelson_contrast_drift: delta={contrast_delta:.4f} > max={args.max_contrast_delta:.4f}")

    b_hist = b_comp.get("exposure_histogram", {})
    c_hist = c_comp.get("exposure_histogram", {})
    hist_deltas = [
        abs(float(c_hist.get(k, 0.0)) - float(b_hist.get(k, 0.0)))
        for k in ("underexposed_pct", "midtone_pct", "highlight_clipped_pct")
    ]
    max_hist_delta = max(hist_deltas) if hist_deltas else 0.0
    if max_hist_delta > args.max_histogram_delta:
        regressions.append(
            f"exposure_histogram_drift: max_delta_pct={max_hist_delta:.2f} > max={args.max_histogram_delta:.2f}"
        )

    vis_delta = abs(int(c_comp.get("visible_actors_framed", 0)) - int(b_comp.get("visible_actors_framed", 0)))
    if vis_delta > args.max_visible_actor_delta:
        regressions.append(f"visible_actor_framing_drift: delta={vis_delta} > max={args.max_visible_actor_delta}")

    c_failed = int(c_swarm.get("failed", 0))
    if c_failed > 0:
        regressions.append(f"qa_swarm_failures: failed={c_failed} reason={c_swarm.get('failure_reason', '')}")

    b_hash = str(b_swarm.get("swarm_hash", ""))
    c_hash = str(c_swarm.get("swarm_hash", ""))
    swarm_hash_matched = (b_hash == c_hash) if (b_hash and c_hash) else True
    if not args.allow_swarm_hash_diff and b_hash and c_hash and not swarm_hash_matched:
        regressions.append("qa_swarm_determinism_mismatch: swarm_hash diverged across backends")

    passed = len(regressions) == 0
    summary = {
        "passed": passed,
        "baseline_backend": base.get("backend", "unknown"),
        "candidate_backend": cand.get("backend", "unknown"),
        "image_ssim": image_ssim,
        "luma_delta": luma_delta,
        "stddev_delta": stddev_delta,
        "contrast_delta": contrast_delta,
        "max_histogram_delta": max_hist_delta,
        "visible_actor_delta": vis_delta,
        "swarm_hash_matched": swarm_hash_matched,
        "regressions": regressions,
    }

    if args.json_out:
        out_p = Path(args.json_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    status_tag = "PASS" if passed else "FAIL"
    ssim_str = f"{image_ssim:.4f}" if image_ssim >= 0.0 else "n/a"
    print(
        f"[{status_tag}] {summary['baseline_backend']} vs {summary['candidate_backend']} | "
        f"SSIM={ssim_str} luma_d={luma_delta:.4f} std_d={stddev_delta:.4f} "
        f"contrast_d={contrast_delta:.4f} hist_d={max_hist_delta:.2f}% "
        f"swarm_hash_match={swarm_hash_matched}"
    )
    for reg in regressions:
        print(f"  REGRESSION: {reg}")
    return 0 if passed else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="Cross-backend MCP QA swarm & SSIM diff tool")
    sub = parser.add_subparsers(dest="command", required=True)

    cap = sub.add_parser("capture", help="Capture headless MCP QA swarm, lighting metrics, and PNG")
    cap.add_argument("--ooovio", default=None, help="Path to ooovio CLI binary")
    cap.add_argument("--out-json", required=True, help="Output JSON report path")
    cap.add_argument("--out-png", required=True, help="Output PNG frame path")
    cap.add_argument("--width", type=int, default=1280)
    cap.add_argument("--height", type=int, default=720)
    cap.add_argument("--uproject", default=None, help="Optional .uproject path to load")
    cap.add_argument("--map", default=None, help="Optional virtual map path (e.g., /Game/Village)")
    cap.add_argument("--world-count", type=int, default=8)
    cap.add_argument("--steps-per-world", type=int, default=20)
    cap.add_argument("--seed", type=int, default=1337)
    cap.add_argument("--backend-label", default=None)
    cap.set_defaults(func=cmd_capture)

    dif = sub.add_parser("diff", help="Diff two captured backend JSON/PNG reports")
    dif.add_argument("--baseline", required=True)
    dif.add_argument("--candidate", required=True)
    dif.add_argument("--baseline-png", default=None)
    dif.add_argument("--candidate-png", default=None)
    dif.add_argument("--min-ssim", type=float, default=0.92)
    dif.add_argument("--max-luma-delta", type=float, default=0.08)
    dif.add_argument("--max-stddev-delta", type=float, default=0.08)
    dif.add_argument("--max-contrast-delta", type=float, default=0.12)
    dif.add_argument("--max-histogram-delta", type=float, default=8.0)
    dif.add_argument("--max-visible-actor-delta", type=int, default=2)
    dif.add_argument("--allow-swarm-hash-diff", action="store_true")
    dif.add_argument("--json-out", default=None)
    dif.set_defaults(func=cmd_diff)

    args = parser.parse_args()
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
