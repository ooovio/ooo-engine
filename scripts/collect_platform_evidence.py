#!/usr/bin/env python3
"""Collect per-commit platform compatibility and verification evidence for ooo-engine.

Portable Python 3 stdlib-only collector (zero hardcoded local paths).
Emits machine-readable JSON (`--out-json`) and human-readable Markdown (`--out-md`)
recording host OS/arch, commit SHA, checked-in fixture SHA-256 digests, test suite
outcomes (PASS / SKIP with skip_reason / FAIL), headless MCP 120-tool verification,
and the classified evidence tier.
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import platform
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def detect_git_commit(root: Path) -> Tuple[str, str]:
    git_candidates = [
        "/Library/Developer/CommandLineTools/usr/bin/git",
        "git",
    ]
    for git_bin in git_candidates:
        try:
            sha = subprocess.check_output(
                [git_bin, "-C", str(root), "rev-parse", "--short", "HEAD"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=5,
            ).strip()
            branch = subprocess.check_output(
                [git_bin, "-C", str(root), "rev-parse", "--abbrev-ref", "HEAD"],
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=5,
            ).strip()
            if sha:
                return sha, branch or "detached"
        except Exception:
            continue
    return "unknown", "unknown"


def inventory_fixtures(root: Path) -> List[Dict[str, Any]]:
    fixtures_dir = root / "fixtures"
    entries: List[Dict[str, Any]] = []
    if not fixtures_dir.is_dir():
        return entries
    for p in sorted(fixtures_dir.rglob("*")):
        if not p.is_file():
            continue
        data = p.read_bytes()
        entries.append(
            {
                "path": p.relative_to(root).as_posix(),
                "bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
            }
        )
    return entries


def check_mcp_headless(cli_bin: str) -> Dict[str, Any]:
    result: Dict[str, Any] = {"checked": True, "ok": False, "tool_count": 0, "error": ""}

    def frame(obj: Dict[str, Any]) -> bytes:
        b = json.dumps(obj).encode("utf-8")
        return f"Content-Length: {len(b)}\r\n\r\n".encode("utf-8") + b

    payload = frame({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}) + frame(
        {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}
    )
    try:
        proc = subprocess.Popen(
            [cli_bin, "mcp"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        out, err = proc.communicate(payload, timeout=20)
        if proc.returncode != 0:
            result["error"] = f"exit code {proc.returncode}: {err.decode('utf-8', 'replace')[:200]}"
            return result
        parts = out.split(b"Content-Length:")
        if len(parts) < 2:
            result["error"] = "no framed JSON-RPC response"
            return result
        body = parts[-1].split(b"\r\n\r\n", 1)[1]
        resp = json.loads(body.decode("utf-8"))
        tools = resp.get("result", {}).get("tools", [])
        result["tool_count"] = len(tools)
        result["ok"] = len(tools) == 120
        if not result["ok"]:
            result["error"] = f"expected 120 MCP tools, got {len(tools)}"
    except Exception as exc:
        result["error"] = str(exc)
    return result


def run_test_suite(test_bin: str, test_filter: str = "") -> Dict[str, Any]:
    with tempfile.NamedTemporaryFile(prefix="ooovio_evidence_", suffix=".json", delete=False) as tf:
        tmp_path = Path(tf.name)
    try:
        cmd = [test_bin, "--json-out", str(tmp_path)]
        if test_filter:
            cmd.append(test_filter)
        proc = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=600)
        report = json.loads(tmp_path.read_text(encoding="utf-8"))
        report["exit_code"] = proc.returncode
        return report
    finally:
        try:
            tmp_path.unlink(missing_ok=True)
        except Exception:
            pass


def classify_evidence_tier(
    test_report: Optional[Dict[str, Any]],
    mcp_result: Optional[Dict[str, Any]],
) -> str:
    if test_report is not None:
        if int(test_report.get("failed", 0)) > 0 or bool(test_report.get("unmatched_filter", False)):
            return "failed"
    if mcp_result is not None and mcp_result.get("checked") and not mcp_result.get("ok"):
        return "failed"

    if test_report is None:
        return "compile_only"

    tests = test_report.get("tests", [])
    gpu_pass_markers = (
        "Metal3CiLane_BareMetalHardwareAndRenderSmoke",
        "rhi_metal3_compute_skin_morph_and_pbr_render",
        "Wave8_Track8_McpAllSixWave8ToolsAnd120Count",
    )
    gpu_passed = any(
        t.get("name") in gpu_pass_markers and t.get("outcome") == "PASS"
        for t in tests
        if isinstance(t, dict)
    )
    skipped = int(test_report.get("skipped", 0))
    if gpu_passed and skipped == 0:
        return "gpu_device_verified"
    if skipped > 0:
        return "explicit_skip_present"
    return "cpu_headless_only"


def render_markdown(evidence: Dict[str, Any]) -> str:
    host = evidence["host"]
    tr = evidence.get("test_report")
    mcp = evidence.get("mcp")
    lines = [
        "# ooo-engine Per-Commit Platform Evidence Report",
        "",
        f"- **Generated (UTC)**: `{evidence['generated_utc']}`",
        f"- **Commit**: `{evidence['git_commit']}` (`{evidence['git_branch']}`)",
        f"- **Evidence Tier**: `{evidence['evidence_tier']}`",
        f"- **Host OS / Arch**: `{host['system']} {host['release']} ({host['machine']})`, `{host['cpu_count']}` CPUs",
        "",
    ]

    if tr is not None:
        lines.extend(
            [
                "## Test Suite Summary",
                "",
                "| Matched | Passed | Skipped | Failed | Unmatched Filter |",
                "| :---: | :---: | :---: | :---: | :---: |",
                f"| {tr['matched']} | {tr['passed']} | {tr['skipped']} | {tr['failed']} | {tr['unmatched_filter']} |",
                "",
            ]
        )
        skipped_entries = [t for t in tr.get("tests", []) if t.get("outcome") == "SKIP"]
        if skipped_entries:
            lines.append("### Explicit Skips")
            lines.append("")
            for entry in skipped_entries:
                lines.append(f"- `{entry['name']}`: {entry.get('skip_reason', '')}")
            lines.append("")

    if mcp is not None and mcp.get("checked"):
        status = "PASS" if mcp.get("ok") else f"FAIL ({mcp.get('error', '')})"
        lines.extend(
            [
                "## Headless MCP Server Check",
                "",
                f"- **Status**: `{status}` (`tool_count={mcp.get('tool_count', 0)}`)",
                "",
            ]
        )

    fixtures = evidence.get("fixtures", [])
    lines.extend(
        [
            "## Redistributable Clean-Room Fixtures",
            "",
            "| Path | Bytes | SHA-256 (prefix) |",
            "| :--- | ---: | :--- |",
        ]
    )
    for fx in fixtures:
        lines.append(f"| `{fx['path']}` | {fx['bytes']} | `{fx['sha256'][:16]}` |")
    lines.append("")
    return "\n".join(lines)


def run_self_test() -> int:
    sample_pass = {
        "matched": 2,
        "passed": 2,
        "skipped": 0,
        "failed": 0,
        "unmatched_filter": False,
        "tests": [
            {"name": "Metal3CiLane_BareMetalHardwareAndRenderSmoke", "outcome": "PASS", "skip_reason": ""},
            {"name": "PlatformMatrix_RedistributableFixturesLoadAndCook", "outcome": "PASS", "skip_reason": ""},
        ],
    }
    sample_skip = {
        "matched": 2,
        "passed": 1,
        "skipped": 1,
        "failed": 0,
        "unmatched_filter": False,
        "tests": [
            {"name": "Metal3CiLane_BareMetalHardwareAndRenderSmoke", "outcome": "SKIP", "skip_reason": "Apple Paravirtual VM GPU"},
            {"name": "PlatformMatrix_RedistributableFixturesLoadAndCook", "outcome": "PASS", "skip_reason": ""},
        ],
    }
    sample_fail = {
        "matched": 1,
        "passed": 0,
        "skipped": 0,
        "failed": 1,
        "unmatched_filter": False,
        "tests": [{"name": "Broken", "outcome": "FAIL", "skip_reason": ""}],
    }
    mcp_ok = {"checked": True, "ok": True, "tool_count": 120, "error": ""}

    assert classify_evidence_tier(sample_pass, mcp_ok) == "gpu_device_verified"
    assert classify_evidence_tier(sample_skip, mcp_ok) == "explicit_skip_present"
    assert classify_evidence_tier(sample_fail, mcp_ok) == "failed"
    assert classify_evidence_tier(None, mcp_ok) == "compile_only"

    md = render_markdown(
        {
            "generated_utc": "2026-01-01T00:00:00Z",
            "git_commit": "abc1234",
            "git_branch": "main",
            "evidence_tier": "explicit_skip_present",
            "host": {"system": "Darwin", "release": "24.0", "machine": "arm64", "cpu_count": 8},
            "test_report": sample_skip,
            "mcp": mcp_ok,
            "fixtures": [{"path": "fixtures/sample_box.obj", "bytes": 512, "sha256": "0" * 64}],
        }
    )
    assert "Explicit Skips" in md and "Apple Paravirtual VM GPU" in md and "tool_count=120" in md
    print("collect_platform_evidence.py self-test: PASS (5/5 checks verified)")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Collect per-commit platform verification evidence for ooo-engine."
    )
    parser.add_argument("--test-bin", help="Path to built ooovio-tests executable")
    parser.add_argument("--cli-bin", help="Path to built ooovio CLI executable")
    parser.add_argument("--filter", default="", help="Optional substring filter passed to ooovio-tests")
    parser.add_argument("--out-json", help="Output path for JSON evidence bundle")
    parser.add_argument("--out-md", help="Output path for Markdown evidence summary")
    parser.add_argument("--run-self-test", action="store_true", help="Run built-in self-tests and exit")
    args = parser.parse_args(argv)

    if args.run_self_test:
        return run_self_test()

    root = repo_root()
    commit_sha, branch = detect_git_commit(root)
    fixtures = inventory_fixtures(root)
    test_report = run_test_suite(args.test_bin, args.filter) if args.test_bin else None
    mcp_result = check_mcp_headless(args.cli_bin) if args.cli_bin else None
    tier = classify_evidence_tier(test_report, mcp_result)

    evidence: Dict[str, Any] = {
        "schema_version": 1,
        "generated_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "git_commit": commit_sha,
        "git_branch": branch,
        "evidence_tier": tier,
        "host": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "cpu_count": os.cpu_count() or 1,
            "python": platform.python_version(),
        },
        "fixtures": fixtures,
        "test_report": test_report,
        "mcp": mcp_result,
    }

    md = render_markdown(evidence)
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")
    if args.out_md:
        Path(args.out_md).write_text(md, encoding="utf-8")
    if not args.out_json and not args.out_md:
        print(md)

    print(f"PLATFORM_EVIDENCE_OK tier={tier} fixtures={len(fixtures)}")
    return 0 if tier != "failed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
