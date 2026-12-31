#!/usr/bin/env python3
"""Cross-OS deterministic rollback and CI visual/perf regression telemetry tool.

Stdlib-only Python 3 CLI (zero hardcoded paths, pure-Python PNG SSIM).
Subcommands:
  capture  Run Issue17 deterministic rollback stress + headless MCP telemetry
           (profile_gpu_passes / LastPassTimings, profile_memory_breakdown,
           scene_analyze_composition_and_lighting, qa_run_autonomous_playtest_swarm)
           and write a portable JSON artifact.
  compare  Compare one or more candidate telemetry JSON files against a baseline
           enforcing bit-identical BLAKE3 rollback world-state hashes across
           architectures (macOS ARM64 <-> Linux x64 <-> Windows x64), perf/memory
           regression budgets, and optional PNG SSIM visual parity.
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import platform
import struct
import subprocess
import sys
import tempfile
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# Pure-Python PNG Decoder & Luminance SSIM (stdlib-only)
# ---------------------------------------------------------------------------

def _paeth(a: int, b: int, c: int) -> int:
    p = a + b - c
    pa = abs(p - a)
    pb = abs(p - b)
    pc = abs(p - c)
    if pa <= pb and pa <= pc:
        return a
    if pb <= pc:
        return b
    return c


def decode_png_luma(path: Path) -> Tuple[int, int, List[float]]:
    raw = path.read_bytes()
    if len(raw) < 8 or raw[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"Invalid PNG signature: {path}")
    pos = 8
    width = height = bit_depth = color_type = 0
    idat = bytearray()
    while pos + 8 <= len(raw):
        length, ctype = struct.unpack(">I4s", raw[pos : pos + 8])
        data = raw[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            width, height, bit_depth, color_type, _, _, _ = struct.unpack(">IIBBBBB", data)
        elif ctype == b"IDAT":
            idat.extend(data)
        elif ctype == b"IEND":
            break
    if bit_depth != 8 or color_type not in (2, 6):
        raise ValueError(f"Unsupported PNG format (bit_depth={bit_depth}, color_type={color_type})")
    bpp = 3 if color_type == 2 else 4
    stride = width * bpp
    decompressed = zlib.decompress(bytes(idat))
    recon = bytearray(height * stride)
    src = 0
    for y in range(height):
        flt = decompressed[src]
        src += 1
        row_start = y * stride
        for x in range(stride):
            val = decompressed[src]
            src += 1
            a = recon[row_start + x - bpp] if x >= bpp else 0
            b = recon[row_start - stride + x] if y > 0 else 0
            c = recon[row_start - stride + x - bpp] if (x >= bpp and y > 0) else 0
            if flt == 0:
                out = val
            elif flt == 1:
                out = (val + a) & 0xFF
            elif flt == 2:
                out = (val + b) & 0xFF
            elif flt == 3:
                out = (val + ((a + b) >> 1)) & 0xFF
            elif flt == 4:
                out = (val + _paeth(a, b, c)) & 0xFF
            else:
                raise ValueError(f"Unsupported PNG filter {flt}")
            recon[row_start + x] = out
    luma: List[float] = []
    luma_append = luma.append
    for i in range(0, len(recon), bpp):
        r = recon[i]
        g = recon[i + 1]
        b = recon[i + 2]
        luma_append(0.2126 * r + 0.7152 * g + 0.0722 * b)
    return width, height, luma


def write_test_png(path: Path, width: int, height: int, pixels_rgb: bytes) -> None:
    def chunk(ctype: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(ctype + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + ctype + data + struct.pack(">I", crc)

    raw_rows = bytearray()
    stride = width * 3
    for y in range(height):
        raw_rows.append(0)
        raw_rows.extend(pixels_rgb[y * stride : (y + 1) * stride])
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(bytes(raw_rows))) + chunk(b"IEND", b"")
    path.write_bytes(png)


def compute_png_ssim(path_a: Path, path_b: Path) -> float:
    wa, ha, la = decode_png_luma(path_a)
    wb, hb, lb = decode_png_luma(path_b)
    if (wa, ha) != (wb, hb):
        raise ValueError(f"PNG dimension mismatch: {(wa, ha)} vs {(wb, hb)}")
    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2
    block = 8
    ssim_sum = 0.0
    blocks = 0
    for by in range(0, ha, block):
        bh = min(block, ha - by)
        for bx in range(0, wa, block):
            bw = min(block, wa - bx)
            n = bw * bh
            if n == 0:
                continue
            sa = sb = 0.0
            for y in range(by, by + bh):
                row = y * wa + bx
                for x in range(bw):
                    sa += la[row + x]
                    sb += lb[row + x]
            ma = sa / n
            mb = sb / n
            va = vb = cov = 0.0
            for y in range(by, by + bh):
                row = y * wa + bx
                for x in range(bw):
                    da = la[row + x] - ma
                    db = lb[row + x] - mb
                    va += da * da
                    vb += db * db
                    cov += da * db
            va /= n
            vb /= n
            cov /= n
            num = (2.0 * ma * mb + c1) * (2.0 * cov + c2)
            den = (ma * ma + mb * mb + c1) * (va + vb + c2)
            ssim_sum += num / den if den > 0.0 else 1.0
            blocks += 1
    return ssim_sum / max(1, blocks)


# ---------------------------------------------------------------------------
# MCP Headless Telemetry Capture
# ---------------------------------------------------------------------------

def _mcp_frame(obj: Dict[str, Any]) -> bytes:
    body = json.dumps(obj).encode("utf-8")
    return f"Content-Length: {len(body)}\r\n\r\n".encode("utf-8") + body


def _parse_mcp_responses(raw: bytes) -> Dict[int, Dict[str, Any]]:
    responses: Dict[int, Dict[str, Any]] = {}
    # Normalize Windows text-mode CRLF translation (\r\n -> \r\r\n) on stdout frames.
    norm_raw = raw.replace(b"\r\r\n", b"\r\n")
    parts = norm_raw.split(b"Content-Length:")
    for part in parts[1:]:
        if b"\r\n\r\n" not in part:
            continue
        hdr, rest = part.split(b"\r\n\r\n", 1)
        length = int(hdr.strip())
        body = rest[:length]
        msg = json.loads(body.decode("utf-8"))
        if "id" in msg:
            responses[int(msg["id"])] = msg
    return responses


def _extract_mcp_tool_json(resp: Dict[str, Any]) -> Dict[str, Any]:
    res = resp.get("result", {})
    content = res.get("content", [])
    if content and isinstance(content, list) and "text" in content[0]:
        try:
            return json.loads(content[0]["text"])
        except Exception:
            return {"raw_text": content[0]["text"]}
    return res


def capture_mcp_telemetry(cli_bin: str, save_png_path: Optional[str]) -> Dict[str, Any]:
    reqs = [
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}},
        {"jsonrpc": "2.0", "id": 3, "method": "tools/call", "params": {"name": "profile_gpu_passes", "arguments": {"render_fresh_frame": True}}},
        {"jsonrpc": "2.0", "id": 4, "method": "tools/call", "params": {"name": "profile_memory_breakdown", "arguments": {}}},
        {"jsonrpc": "2.0", "id": 5, "method": "tools/call", "params": {"name": "scene_analyze_composition_and_lighting", "arguments": {"render_fresh_frame": True}}},
        {"jsonrpc": "2.0", "id": 6, "method": "tools/call", "params": {"name": "qa_run_autonomous_playtest_swarm", "arguments": {"world_count": 4, "steps_per_world": 12, "seed": 17001}}},
    ]
    if save_png_path:
        reqs.append(
            {
                "jsonrpc": "2.0",
                "id": 7,
                "method": "tools/call",
                "params": {
                    "name": "render_frame_and_capture",
                    "arguments": {
                        "output_path": save_png_path,
                        "width": 320,
                        "height": 180,
                        "return_base64": False,
                    },
                },
            }
        )
    payload = b"".join(_mcp_frame(r) for r in reqs)
    proc = subprocess.Popen(
        [cli_bin, "mcp", "--headless"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    out, err = proc.communicate(payload, timeout=60)
    if proc.returncode != 0:
        raise RuntimeError(f"MCP telemetry capture failed rc={proc.returncode}: {err.decode('utf-8', 'replace')[:300]}")
    resps = _parse_mcp_responses(out)
    tool_count = len(resps.get(2, {}).get("result", {}).get("tools", []))
    gpu_passes = _extract_mcp_tool_json(resps.get(3, {}))
    mem = _extract_mcp_tool_json(resps.get(4, {}))
    comp = _extract_mcp_tool_json(resps.get(5, {}))
    swarm = _extract_mcp_tool_json(resps.get(6, {}))
    return {
        "tool_count": tool_count,
        "gpu_passes": gpu_passes,
        "memory": mem,
        "composition": comp,
        "qa_swarm": swarm,
        "png_path": save_png_path if (save_png_path and Path(save_png_path).is_file()) else "",
    }


def capture_rollback_telemetry(test_bin: str) -> Dict[str, Any]:
    with tempfile.NamedTemporaryFile(prefix="ooovio_rb_", suffix=".json", delete=False) as tf:
        tmp_path = Path(tf.name)
    try:
        env = dict(os.environ)
        env["OOOVIO_ROLLBACK_TELEMETRY_OUT"] = str(tmp_path)
        proc = subprocess.run(
            [test_bin, "Issue17_CanonicalRollbackStressBitExactHash"],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            timeout=120,
        )
        if proc.returncode != 0:
            raise RuntimeError(
                f"Rollback stress test failed rc={proc.returncode}: "
                f"{proc.stdout.decode('utf-8', 'replace')} {proc.stderr.decode('utf-8', 'replace')}"
            )
        return json.loads(tmp_path.read_text(encoding="utf-8"))
    finally:
        tmp_path.unlink(missing_ok=True)


# ---------------------------------------------------------------------------
# Comparison & Regression Evaluation
# ---------------------------------------------------------------------------

def _extract_frame_ms(doc: Dict[str, Any]) -> float:
    gp = doc.get("mcp", {}).get("gpu_passes", {})
    for key in ("frame_gpu_ms", "total_cpu_ms", "frame_time_ms"):
        val = gp.get(key)
        if isinstance(val, (int, float)) and val > 0.0:
            return float(val)
    passes = gp.get("passes", [])
    if isinstance(passes, list) and passes:
        return sum(float(p.get("cpu_ms", 0.0)) for p in passes if isinstance(p, dict))
    return 0.0


def _extract_rss_mb(doc: Dict[str, Any]) -> float:
    mem = doc.get("mcp", {}).get("memory", {})
    for key in ("rss_mb", "process_rss_mb"):
        val = mem.get(key)
        if isinstance(val, (int, float)) and val > 0.0:
            return float(val)
    return 0.0


def compare_telemetry(
    baseline: Dict[str, Any],
    candidates: Sequence[Tuple[str, Dict[str, Any]]],
    *,
    max_frame_time_regression_pct: float = 25.0,
    max_rss_regression_pct: float = 25.0,
    min_ssim: float = 0.95,
) -> Tuple[bool, List[str], List[str]]:
    errors: List[str] = []
    md_lines: List[str] = [
        "# Cross-OS Rollback Determinism & CI Regression Telemetry",
        "",
        "| Target | Arch / OS | Rollback Hash Match | Rollbacks | Frame ms | RSS MB | Visual SSIM | Status |",
        "| :--- | :--- | :---: | ---: | ---: | ---: | :---: | :---: |",
    ]

    base_rb = baseline.get("rollback", {})
    base_hash = str(base_rb.get("final_world_hash", ""))
    base_ckpts = base_rb.get("checkpoint_hashes", {})
    base_ms = _extract_frame_ms(baseline)
    base_rss = _extract_rss_mb(baseline)
    base_png = str(baseline.get("mcp", {}).get("png_path", ""))

    if not base_hash:
        errors.append("Baseline missing rollback.final_world_hash")

    md_lines.append(
        f"| baseline | `{base_rb.get('arch', '?')}/{base_rb.get('os', '?')}` | `{base_hash[:16]}` | "
        f"{base_rb.get('rollback_count', 0)} | {base_ms:.2f} | {base_rss:.1f} | ref | BASE |"
    )

    for label, cand in candidates:
        cand_rb = cand.get("rollback", {})
        cand_hash = str(cand_rb.get("final_world_hash", ""))
        cand_ckpts = cand_rb.get("checkpoint_hashes", {})
        cand_ms = _extract_frame_ms(cand)
        cand_rss = _extract_rss_mb(cand)
        cand_png = str(cand.get("mcp", {}).get("png_path", ""))

        cand_errors: List[str] = []
        hash_ok = bool(base_hash) and (cand_hash == base_hash)
        if not hash_ok:
            cand_errors.append(
                f"[{label}] Cross-OS rollback hash mismatch: baseline={base_hash} vs candidate={cand_hash}"
            )
        for frame_key, exp_hash in sorted(base_ckpts.items(), key=lambda kv: int(kv[0])):
            got_hash = cand_ckpts.get(str(frame_key))
            if got_hash != exp_hash:
                hash_ok = False
                cand_errors.append(
                    f"[{label}] Checkpoint frame {frame_key} hash mismatch: expected={exp_hash} got={got_hash}"
                )

        if not cand_rb.get("converged", False):
            cand_errors.append(f"[{label}] Candidate rollback did not converge")

        if base_ms > 0.0 and cand_ms > 0.0:
            pct = ((cand_ms - base_ms) / base_ms) * 100.0
            if pct > max_frame_time_regression_pct:
                cand_errors.append(
                    f"[{label}] Frame time regressed by +{pct:.1f}% ({base_ms:.2f}ms -> {cand_ms:.2f}ms, limit +{max_frame_time_regression_pct:.1f}%)"
                )

        if base_rss > 0.0 and cand_rss > 0.0:
            pct = ((cand_rss - base_rss) / base_rss) * 100.0
            if pct > max_rss_regression_pct:
                cand_errors.append(
                    f"[{label}] RSS memory regressed by +{pct:.1f}% ({base_rss:.1f}MB -> {cand_rss:.1f}MB, limit +{max_rss_regression_pct:.1f}%)"
                )

        ssim_str = "n/a"
        if base_png and cand_png and Path(base_png).is_file() and Path(cand_png).is_file():
            ssim = compute_png_ssim(Path(base_png), Path(cand_png))
            ssim_str = f"{ssim:.4f}"
            if ssim < min_ssim:
                cand_errors.append(
                    f"[{label}] Visual SSIM {ssim:.4f} below threshold {min_ssim:.4f}"
                )

        status = "PASS" if not cand_errors else "FAIL"
        errors.extend(cand_errors)
        md_lines.append(
            f"| {label} | `{cand_rb.get('arch', '?')}/{cand_rb.get('os', '?')}` | "
            f"{'MATCH' if hash_ok else 'MISMATCH'} (`{cand_hash[:16]}`) | "
            f"{cand_rb.get('rollback_count', 0)} | {cand_ms:.2f} | {cand_rss:.1f} | {ssim_str} | {status} |"
        )

    md_lines.append("")
    return len(errors) == 0, md_lines, errors


def run_self_test() -> int:
    with tempfile.TemporaryDirectory(prefix="ooovio_tele_selftest_") as td:
        p1 = Path(td) / "a.png"
        p2 = Path(td) / "b.png"
        p3 = Path(td) / "c.png"
        w, h = 16, 16
        img_a = bytes([(x * 16) % 256 for y in range(h) for x in range(w) for _ in range(3)])
        img_bad = bytes([((255 - x * 16) if (x + y) % 2 == 0 else 0) for y in range(h) for x in range(w) for _ in range(3)])
        write_test_png(p1, w, h, img_a)
        write_test_png(p2, w, h, img_a)
        write_test_png(p3, w, h, img_bad)

        base = {
            "rollback": {
                "arch": "arm64",
                "os": "macos",
                "converged": True,
                "rollback_count": 42,
                "final_world_hash": "deadbeef" * 8,
                "checkpoint_hashes": {"30": "11" * 32, "240": "deadbeef" * 8},
            },
            "mcp": {
                "gpu_passes": {"frame_gpu_ms": 10.0},
                "memory": {"rss_mb": 100.0},
                "png_path": str(p1),
            },
        }
        good_x64 = {
            "rollback": {
                "arch": "x86_64",
                "os": "linux",
                "converged": True,
                "rollback_count": 42,
                "final_world_hash": "deadbeef" * 8,
                "checkpoint_hashes": {"30": "11" * 32, "240": "deadbeef" * 8},
            },
            "mcp": {
                "gpu_passes": {"frame_gpu_ms": 11.0},
                "memory": {"rss_mb": 110.0},
                "png_path": str(p2),
            },
        }
        ok, _, errs = compare_telemetry(base, [("linux-x64", good_x64)])
        assert ok, f"Expected cross-OS match PASS, got {errs}"

        bad_hash = json.loads(json.dumps(good_x64))
        bad_hash["rollback"]["final_world_hash"] = "00" * 32
        ok_h, _, _ = compare_telemetry(base, [("bad-hash", bad_hash)])
        assert not ok_h, "Expected hash mismatch to fail"

        bad_perf = json.loads(json.dumps(good_x64))
        bad_perf["mcp"]["gpu_passes"]["frame_gpu_ms"] = 20.0
        ok_p, _, _ = compare_telemetry(base, [("bad-perf", bad_perf)], max_frame_time_regression_pct=25.0)
        assert not ok_p, "Expected frame time regression to fail"

        bad_mem = json.loads(json.dumps(good_x64))
        bad_mem["mcp"]["memory"]["rss_mb"] = 180.0
        ok_m, _, _ = compare_telemetry(base, [("bad-mem", bad_mem)], max_rss_regression_pct=25.0)
        assert not ok_m, "Expected RSS regression to fail"

        bad_vis = json.loads(json.dumps(good_x64))
        bad_vis["mcp"]["png_path"] = str(p3)
        ok_v, _, _ = compare_telemetry(base, [("bad-vis", bad_vis)], min_ssim=0.95)
        assert not ok_v, "Expected visual SSIM regression to fail"

        win_body = b'{"jsonrpc":"2.0","id":2,"result":{"tools":[{"name":"t1"}]}}'
        win_frame = f"Content-Length: {len(win_body)}\r\r\n\r\r\n".encode("utf-8") + win_body
        parsed_win = _parse_mcp_responses(win_frame)
        assert 2 in parsed_win and len(parsed_win[2]["result"]["tools"]) == 1, "Expected Windows CRLF MCP frame to parse"

    print("ci_regression_telemetry.py self-test: PASS (6/6 scenarios verified)")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Cross-OS rollback & CI visual/perf regression telemetry.")
    parser.add_argument("--run-self-test", action="store_true", help="Run built-in self-tests and exit")
    sub = parser.add_subparsers(dest="cmd")

    p_cap = sub.add_parser("capture", help="Capture rollback determinism and MCP perf/visual telemetry")
    p_cap.add_argument("--test-bin", required=True, help="Path to ooovio-tests binary")
    p_cap.add_argument("--cli-bin", required=True, help="Path to ooovio CLI binary")
    p_cap.add_argument("--out", required=True, help="Output JSON telemetry file")
    p_cap.add_argument("--save-png", default="", help="Optional PNG output path for visual SSIM tracking")

    p_cmp = sub.add_parser("compare", help="Compare candidate telemetry JSON(s) against a baseline")
    p_cmp.add_argument("--baseline", required=True, help="Baseline telemetry JSON")
    p_cmp.add_argument("--candidate", action="append", required=True, help="Candidate telemetry JSON (repeatable)")
    p_cmp.add_argument("--max-frame-time-regression-pct", type=float, default=25.0)
    p_cmp.add_argument("--max-rss-regression-pct", type=float, default=25.0)
    p_cmp.add_argument("--min-ssim", type=float, default=0.95)
    p_cmp.add_argument("--out-md", default="", help="Optional Markdown summary output file")

    args = parser.parse_args(argv)
    if args.run_self_test:
        return run_self_test()

    if args.cmd == "capture":
        rb = capture_rollback_telemetry(args.test_bin)
        mcp = capture_mcp_telemetry(args.cli_bin, args.save_png or None)
        bundle = {
            "schema_version": 1,
            "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "host": {
                "system": platform.system(),
                "release": platform.release(),
                "machine": platform.machine(),
            },
            "rollback": rb,
            "mcp": mcp,
        }
        Path(args.out).write_text(json.dumps(bundle, indent=2) + "\n", encoding="utf-8")
        print(
            f"TELEMETRY_CAPTURE_OK arch={rb.get('arch')} os={rb.get('os')} "
            f"hash={rb.get('final_world_hash', '')[:16]} tools={mcp.get('tool_count')}"
        )
        return 0

    if args.cmd == "compare":
        base = json.loads(Path(args.baseline).read_text(encoding="utf-8"))
        cands = [(Path(c).stem, json.loads(Path(c).read_text(encoding="utf-8"))) for c in args.candidate]
        ok, md_lines, errors = compare_telemetry(
            base,
            cands,
            max_frame_time_regression_pct=args.max_frame_time_regression_pct,
            max_rss_regression_pct=args.max_rss_regression_pct,
            min_ssim=args.min_ssim,
        )
        md_text = "\n".join(md_lines)
        print(md_text)
        if args.out_md:
            Path(args.out_md).write_text(md_text, encoding="utf-8")
        if not ok:
            for e in errors:
                print(f"ERROR: {e}", file=sys.stderr)
            return 1
        print("TELEMETRY_COMPARE_OK")
        return 0

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
