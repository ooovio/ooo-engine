#!/usr/bin/env python3
"""Verify Linux Vulkan 1.3 CI test reports (hardware Vulkan PASS vs headless SKIP).

Portable Python 3 stdlib-only verifier (zero hardcoded paths).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

DEFAULT_REQUIRED_VULKAN_TESTS: Tuple[str, ...] = (
    "Issue15_LinuxVulkanWaylandAndXlibSurfaceDispatch",
    "Issue15_AudioBackendEnumerationAndPipeWireMixContract",
    "Issue15_VulkanShaderParityAndDeviceInfoContract",
)


def validate_report(
    report: Dict[str, Any],
    *,
    require_hardware_vulkan: bool = False,
    allow_headless_skip: bool = False,
    required_pass: Sequence[str] = (),
) -> Tuple[bool, List[str], List[str]]:
    errors: List[str] = []
    info: List[str] = []

    for key in ("matched", "passed", "skipped", "failed", "unmatched_filter", "tests"):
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

    info.append(f"Summary: matched={matched} passed={passed} skipped={skipped} failed={failed}")
    if unmatched:
        errors.append("Test filter matched zero tests (unmatched_filter=true)")
    if matched <= 0 or len(tests) == 0:
        errors.append("Report contains zero executed tests")
    if failed != 0:
        errors.append(f"Non-zero test failures: failed={failed}")

    by_name: Dict[str, Dict[str, Any]] = {}
    for entry in tests:
        if not isinstance(entry, dict):
            errors.append("Malformed test entry")
            continue
        name = str(entry.get("name", ""))
        outcome = str(entry.get("outcome", ""))
        skip_reason = str(entry.get("skip_reason", "")).strip()
        by_name[name] = entry
        if outcome == "FAIL":
            errors.append(f"Test FAILED: {name}")
        elif outcome == "SKIP":
            info.append(f"  [SKIP] {name}: {skip_reason or '<missing skip_reason>'}")
            if not skip_reason:
                errors.append(f"Skipped test '{name}' is missing skip_reason")
        elif outcome != "PASS":
            errors.append(f"Test '{name}' has unexpected outcome '{outcome}'")

    if require_hardware_vulkan:
        must_pass = list(required_pass) if required_pass else list(DEFAULT_REQUIRED_VULKAN_TESTS)
        for req in must_pass:
            entry = by_name.get(req)
            if entry is None:
                errors.append(f"Required Linux Vulkan test missing from report: '{req}'")
            elif entry.get("outcome") != "PASS":
                errors.append(
                    f"Required Linux Vulkan test did not PASS: '{req}' "
                    f"(outcome={entry.get('outcome')}, skip_reason='{entry.get('skip_reason', '')}')"
                )
            else:
                info.append(f"  [REQUIRED VULKAN PASS] {req}")
    elif not allow_headless_skip and skipped > 0:
        info.append(
            f"Note: {skipped} test(s) reported SKIP; specify --require-hardware-vulkan or --allow-headless-skip."
        )

    return len(errors) == 0, info, errors


def run_self_test() -> int:
    hw_pass = {
        "matched": 3,
        "passed": 3,
        "skipped": 0,
        "failed": 0,
        "unmatched_filter": False,
        "tests": [
            {"name": n, "suite": "unit", "outcome": "PASS", "failed_checks": 0, "skip_reason": ""}
            for n in DEFAULT_REQUIRED_VULKAN_TESTS
        ],
    }
    ok, _, errs = validate_report(hw_pass, require_hardware_vulkan=True)
    assert ok, f"Expected hardware pass: {errs}"

    headless_skip = {
        "matched": 3,
        "passed": 2,
        "skipped": 1,
        "failed": 0,
        "unmatched_filter": False,
        "tests": [
            {"name": DEFAULT_REQUIRED_VULKAN_TESTS[0], "suite": "unit", "outcome": "PASS", "failed_checks": 0, "skip_reason": ""},
            {"name": DEFAULT_REQUIRED_VULKAN_TESTS[1], "suite": "unit", "outcome": "PASS", "failed_checks": 0, "skip_reason": ""},
            {"name": DEFAULT_REQUIRED_VULKAN_TESTS[2], "suite": "unit", "outcome": "SKIP", "failed_checks": 0, "skip_reason": "No Vulkan ICD installed"},
        ],
    }
    ok_strict, _, _ = validate_report(headless_skip, require_hardware_vulkan=True)
    assert not ok_strict, "Expected strict hardware policy to reject SKIP"

    ok_hl, _, errs_hl = validate_report(headless_skip, allow_headless_skip=True)
    assert ok_hl, f"Expected headless policy to allow explicit SKIP: {errs_hl}"

    bad_skip = {
        "matched": 1,
        "passed": 0,
        "skipped": 1,
        "failed": 0,
        "unmatched_filter": False,
        "tests": [
            {"name": DEFAULT_REQUIRED_VULKAN_TESTS[2], "suite": "unit", "outcome": "SKIP", "failed_checks": 0, "skip_reason": ""},
        ],
    }
    ok_bad, _, _ = validate_report(bad_skip, allow_headless_skip=True)
    assert not ok_bad, "Expected empty skip_reason to fail"

    print("verify_linux_vulkan_lane.py self-test: PASS (4/4 scenarios verified)")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify ooovio-tests JSON report for Linux Vulkan 1.3 CI.")
    parser.add_argument("--json", dest="json_path", help="Path to ooovio-tests --json-out file")
    parser.add_argument("--require-hardware-vulkan", action="store_true")
    parser.add_argument("--allow-headless-skip", action="store_true")
    parser.add_argument("--required-pass", action="append", default=[])
    parser.add_argument("--run-self-test", action="store_true")
    args = parser.parse_args(argv)

    if args.run_self_test:
        return run_self_test()
    if not args.json_path:
        parser.error("--json is required unless --run-self-test is set")

    report = json.loads(Path(args.json_path).read_text(encoding="utf-8"))
    ok, info, errors = validate_report(
        report,
        require_hardware_vulkan=args.require_hardware_vulkan,
        allow_headless_skip=args.allow_headless_skip,
        required_pass=args.required_pass,
    )
    for line in info:
        print(line)
    if not ok:
        for e in errors:
            print(f"ERROR: {e}", file=sys.stderr)
        return 1
    print("LINUX_VULKAN_CI_LANE_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
