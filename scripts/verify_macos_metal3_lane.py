#!/usr/bin/env python3
"""Verify macOS Metal 3 CI test reports (bare-metal PASS vs paravirtual SKIP).

Parses the JSON output produced by `ooovio-tests --json-out <file>` and enforces:
  - Zero failed tests and no unmatched test filter.
  - Under `--require-baremetal-metal3`: required Metal 3 GPU tests MUST have
    executed with outcome `PASS` (never missing, `SKIP`, or `FAIL`).
  - Under `--allow-paravirtual-skip`: skipped tests are permitted, provided
    every `SKIP` entry carries a non-empty `skip_reason` (explicit reporting
    rather than silent `PASS`).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

DEFAULT_REQUIRED_METAL3_TESTS: Tuple[str, ...] = (
    "Metal3CiLane_BareMetalHardwareAndRenderSmoke",
    "rhi_metal3_compute_skin_morph_and_pbr_render",
    "Wave8_Track8_McpAllSixWave8ToolsAnd120Count",
)


def validate_report(
    report: Dict[str, Any],
    *,
    require_baremetal_metal3: bool = False,
    allow_paravirtual_skip: bool = False,
    required_pass: Sequence[str] = (),
) -> Tuple[bool, List[str], List[str]]:
    """Return (ok, info_lines, error_lines) for a parsed ooovio-tests JSON report."""
    errors: List[str] = []
    info: List[str] = []

    required_keys = ("matched", "passed", "skipped", "failed", "unmatched_filter", "tests")
    for key in required_keys:
        if key not in report:
            errors.append(f"Missing required JSON field: '{key}'")
    if errors:
        return False, info, errors

    matched = int(report["matched"])
    passed = int(report["passed"])
    skipped = int(report["skipped"])
    failed = int(report["failed"])
    unmatched = bool(report["unmatched_filter"])
    tests = report["tests"]

    if not isinstance(tests, list):
        errors.append("Field 'tests' must be a JSON array")
        return False, info, errors

    info.append(
        f"Summary: matched={matched} passed={passed} skipped={skipped} failed={failed}"
    )

    if unmatched:
        errors.append("Test filter matched zero tests (unmatched_filter=true)")
    if matched <= 0 or len(tests) == 0:
        errors.append("Report contains zero executed tests")
    if failed != 0:
        errors.append(f"Non-zero test failures: failed={failed}")

    by_name: Dict[str, Dict[str, Any]] = {}
    for entry in tests:
        if not isinstance(entry, dict):
            errors.append("Malformed test entry (expected object)")
            continue
        name = str(entry.get("name", ""))
        outcome = str(entry.get("outcome", ""))
        skip_reason = str(entry.get("skip_reason", "")).strip()
        by_name[name] = entry

        if outcome == "FAIL":
            errors.append(
                f"Test FAILED: {name} (failed_checks={entry.get('failed_checks', '?')})"
            )
        elif outcome == "SKIP":
            info.append(f"  [SKIP] {name}: {skip_reason or '<missing skip_reason>'}")
            if not skip_reason:
                errors.append(
                    f"Skipped test '{name}' is missing a non-empty skip_reason"
                )
        elif outcome != "PASS":
            errors.append(f"Test '{name}' has unexpected outcome '{outcome}'")

    if require_baremetal_metal3:
        must_pass = list(required_pass) if required_pass else list(DEFAULT_REQUIRED_METAL3_TESTS)
        for req_name in must_pass:
            entry = by_name.get(req_name)
            if entry is None:
                errors.append(
                    f"Required bare-metal Metal 3 test missing from report: '{req_name}'"
                )
            elif entry.get("outcome") != "PASS":
                errors.append(
                    f"Required bare-metal Metal 3 test did not PASS: '{req_name}' "
                    f"(outcome={entry.get('outcome')}, skip_reason='{entry.get('skip_reason', '')}')"
                )
            else:
                info.append(f"  [REQUIRED METAL3 PASS] {req_name}")
    elif not allow_paravirtual_skip and skipped > 0:
        info.append(
            f"Note: {skipped} test(s) reported SKIP; pass --require-baremetal-metal3 "
            "or --allow-paravirtual-skip to enforce a specific lane policy."
        )

    return len(errors) == 0, info, errors


def run_self_test() -> int:
    """Exercise synthetic bare-metal PASS, bare-metal SKIP rejection, and paravirtual SKIP."""
    baremetal_pass_report = {
        "matched": 3,
        "passed": 3,
        "skipped": 0,
        "failed": 0,
        "unmatched_filter": False,
        "tests": [
            {"name": "Metal3CiLane_BareMetalHardwareAndRenderSmoke", "suite": "unit", "outcome": "PASS", "failed_checks": 0, "skip_reason": ""},
            {"name": "rhi_metal3_compute_skin_morph_and_pbr_render", "suite": "unit", "outcome": "PASS", "failed_checks": 0, "skip_reason": ""},
            {"name": "Wave8_Track8_McpAllSixWave8ToolsAnd120Count", "suite": "unit", "outcome": "PASS", "failed_checks": 0, "skip_reason": ""},
        ],
    }
    ok, _, errs = validate_report(baremetal_pass_report, require_baremetal_metal3=True)
    if not ok:
        print(f"SELF-TEST FAIL: bare-metal pass rejected: {errs}", file=sys.stderr)
        return 1

    paravirtual_skip_report = {
        "matched": 3,
        "passed": 2,
        "skipped": 1,
        "failed": 0,
        "unmatched_filter": False,
        "tests": [
            {"name": "Metal3CiLane_BareMetalHardwareAndRenderSmoke", "suite": "unit", "outcome": "SKIP", "failed_checks": 0, "skip_reason": "Apple Paravirtual VM GPU detected"},
            {"name": "rhi_metal3_compute_skin_morph_and_pbr_render", "suite": "unit", "outcome": "PASS", "failed_checks": 0, "skip_reason": ""},
            {"name": "Wave8_Track8_McpAllSixWave8ToolsAnd120Count", "suite": "unit", "outcome": "PASS", "failed_checks": 0, "skip_reason": ""},
        ],
    }
    ok_strict, _, _ = validate_report(paravirtual_skip_report, require_baremetal_metal3=True)
    if ok_strict:
        print("SELF-TEST FAIL: bare-metal policy accepted a skipped Metal 3 test", file=sys.stderr)
        return 1

    ok_pv, _, errs_pv = validate_report(paravirtual_skip_report, allow_paravirtual_skip=True)
    if not ok_pv:
        print(f"SELF-TEST FAIL: paravirtual skip policy rejected valid skip: {errs_pv}", file=sys.stderr)
        return 1

    empty_reason_skip = {
        "matched": 1,
        "passed": 0,
        "skipped": 1,
        "failed": 0,
        "unmatched_filter": False,
        "tests": [
            {"name": "Metal3CiLane_BareMetalHardwareAndRenderSmoke", "suite": "unit", "outcome": "SKIP", "failed_checks": 0, "skip_reason": ""},
        ],
    }
    ok_empty, _, _ = validate_report(empty_reason_skip, allow_paravirtual_skip=True)
    if ok_empty:
        print("SELF-TEST FAIL: accepted SKIP entry without skip_reason", file=sys.stderr)
        return 1

    print("verify_macos_metal3_lane.py self-test: PASS (4/4 scenarios verified)")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify ooovio-tests JSON output for macOS Metal 3 CI lanes."
    )
    parser.add_argument("--json", dest="json_path", help="Path to ooovio-tests --json-out file")
    parser.add_argument(
        "--require-baremetal-metal3",
        action="store_true",
        help="Fail if required bare-metal Metal 3 GPU tests are missing, SKIP, or FAIL",
    )
    parser.add_argument(
        "--allow-paravirtual-skip",
        action="store_true",
        help="Allow GPU tests to report SKIP on virtualized runners if skip_reason is present",
    )
    parser.add_argument(
        "--required-pass",
        action="append",
        default=[],
        help="Test name required to PASS under --require-baremetal-metal3 (repeatable)",
    )
    parser.add_argument(
        "--run-self-test",
        action="store_true",
        help="Run built-in verification self-tests and exit",
    )
    args = parser.parse_args(argv)

    if args.run_self_test:
        return run_self_test()

    if not args.json_path:
        parser.error("--json is required unless --run-self-test is set")

    report_path = Path(args.json_path)
    if not report_path.is_file():
        print(f"ERROR: report file not found: {report_path}", file=sys.stderr)
        return 1

    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"ERROR: failed to parse JSON report '{report_path}': {exc}", file=sys.stderr)
        return 1

    ok, info, errors = validate_report(
        report,
        require_baremetal_metal3=args.require_baremetal_metal3,
        allow_paravirtual_skip=args.allow_paravirtual_skip,
        required_pass=args.required_pass,
    )
    for line in info:
        print(line)
    if not ok:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1

    print("METAL3_CI_LANE_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
