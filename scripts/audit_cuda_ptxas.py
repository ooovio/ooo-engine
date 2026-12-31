#!/usr/bin/env python3
"""Audit `nvcc --ptxas-options=-v` output for register usage and local-memory spills.

Portable Python 3 stdlib-only CLI (zero hardcoded paths).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

RE_ENTRY = re.compile(r"Compiling entry function '([^']+)' for '(sm_\d+)'")
RE_REGS = re.compile(r"Used\s+(\d+)\s+registers")
RE_SPILL = re.compile(r"(\d+)\s+bytes spill stores,\s+(\d+)\s+bytes spill loads")
RE_SMEM = re.compile(r"(\d+)\s+bytes smem")
RE_CMEM = re.compile(r"(\d+)\s+bytes cmem\[0\]")


def parse_ptxas_log(text: str) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    current: Dict[str, Any] | None = None

    for raw_line in text.splitlines():
        line = raw_line.strip()
        m_entry = RE_ENTRY.search(line)
        if m_entry:
            if current is not None:
                records.append(current)
            current = {
                "kernel": m_entry.group(1),
                "arch": m_entry.group(2),
                "registers": 0,
                "spill_stores": 0,
                "spill_loads": 0,
                "smem_bytes": 0,
                "cmem0_bytes": 0,
            }
            continue

        if current is None:
            continue

        m_spill = RE_SPILL.search(line)
        if m_spill:
            current["spill_stores"] = int(m_spill.group(1))
            current["spill_loads"] = int(m_spill.group(2))

        m_regs = RE_REGS.search(line)
        if m_regs:
            current["registers"] = int(m_regs.group(1))
            m_smem = RE_SMEM.search(line)
            if m_smem:
                current["smem_bytes"] = int(m_smem.group(1))
            m_cmem = RE_CMEM.search(line)
            if m_cmem:
                current["cmem0_bytes"] = int(m_cmem.group(1))

    if current is not None:
        records.append(current)
    return records


def audit_records(
    records: Sequence[Dict[str, Any]],
    *,
    require_zero_spills: bool = True,
    max_registers: int = 128,
    required_archs: Sequence[str] = (),
) -> Tuple[bool, List[str]]:
    errors: List[str] = []
    if not records:
        errors.append("No ptxas kernel compilation entries found in log")
        return False, errors

    seen_archs = {str(r["arch"]) for r in records}
    for req_arch in required_archs:
        if req_arch not in seen_archs:
            errors.append(f"Required CUDA architecture missing from ptxas log: '{req_arch}'")

    for rec in records:
        k = rec["kernel"]
        arch = rec["arch"]
        if require_zero_spills and (rec["spill_stores"] > 0 or rec["spill_loads"] > 0):
            errors.append(
                f"Register spill detected in {k} ({arch}): "
                f"{rec['spill_stores']}B stores, {rec['spill_loads']}B loads"
            )
        if max_registers > 0 and rec["registers"] > max_registers:
            errors.append(
                f"Register count {rec['registers']} exceeds cap {max_registers} in {k} ({arch})"
            )

    return len(errors) == 0, errors


def run_self_test() -> int:
    clean_log = """
ptxas info    : Compiling entry function 'skin_and_morph_kernel' for 'sm_86'
ptxas info    : Function properties for skin_and_morph_kernel
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 42 registers, 408 bytes cmem[0]
ptxas info    : Compiling entry function 'skin_and_morph_kernel' for 'sm_89'
ptxas info    : Function properties for skin_and_morph_kernel
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 40 registers, 408 bytes cmem[0]
ptxas info    : Compiling entry function 'skin_and_morph_kernel' for 'sm_90'
ptxas info    : Function properties for skin_and_morph_kernel
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 40 registers, 1024 bytes smem, 408 bytes cmem[0]
ptxas info    : Compiling entry function 'skin_and_morph_kernel' for 'sm_100'
ptxas info    : Function properties for skin_and_morph_kernel
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 38 registers, 408 bytes cmem[0]
"""
    recs = parse_ptxas_log(clean_log)
    assert len(recs) == 4, f"expected 4 records, got {len(recs)}"
    ok, errs = audit_records(
        recs,
        require_zero_spills=True,
        required_archs=("sm_86", "sm_89", "sm_90", "sm_100"),
    )
    assert ok, f"Expected clean 4-arch audit PASS, got {errs}"

    spill_log = clean_log.replace("0 bytes spill stores, 0 bytes spill loads", "32 bytes spill stores, 16 bytes spill loads", 1)
    ok_spill, _ = audit_records(parse_ptxas_log(spill_log), require_zero_spills=True)
    assert not ok_spill, "Expected register spill to fail audit"

    ok_missing, _ = audit_records(recs[:2], required_archs=("sm_86", "sm_89", "sm_90", "sm_100"))
    assert not ok_missing, "Expected missing sm_90/sm_100 to fail audit"

    print("audit_cuda_ptxas.py self-test: PASS (3/3 scenarios verified)")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Audit nvcc --ptxas-options=-v output.")
    parser.add_argument("--log", help="Path to nvcc build output log containing ptxas info lines")
    parser.add_argument("--require-zero-spills", action="store_true")
    parser.add_argument("--max-registers", type=int, default=128)
    parser.add_argument("--required-archs", default="", help="Comma-separated required SM archs (e.g. sm_86,sm_89,sm_90,sm_100)")
    parser.add_argument("--out-json", default="", help="Optional JSON summary output path")
    parser.add_argument("--run-self-test", action="store_true")
    args = parser.parse_args(argv)

    if args.run_self_test:
        return run_self_test()
    if not args.log:
        parser.error("--log is required unless --run-self-test is set")

    text = Path(args.log).read_text(encoding="utf-8", errors="replace")
    records = parse_ptxas_log(text)
    req_archs = [a.strip() for a in args.required_archs.split(",") if a.strip()]
    ok, errors = audit_records(
        records,
        require_zero_spills=args.require_zero_spills,
        max_registers=args.max_registers,
        required_archs=req_archs,
    )

    print(f"Parsed {len(records)} CUDA kernel compilation records:")
    for r in records:
        print(
            f"  {r['arch']:6s} {r['kernel']}: regs={r['registers']} "
            f"smem={r['smem_bytes']}B cmem0={r['cmem0_bytes']}B "
            f"spills={r['spill_stores']}B/{r['spill_loads']}B"
        )

    if args.out_json:
        Path(args.out_json).write_text(json.dumps({"ok": ok, "records": records, "errors": errors}, indent=2) + "\n", encoding="utf-8")

    if not ok:
        for e in errors:
            print(f"ERROR: {e}", file=sys.stderr)
        return 1

    print("PTXAS_AUDIT_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
