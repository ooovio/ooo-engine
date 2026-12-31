#!/usr/bin/env python3
"""Public-repository hygiene scanner for source trees and compiled binaries (Issue #32).

Verifies:
  1. Zero hardcoded local/user paths (/Users/, /home/, C:\\Users, C:/Users, antigravity-cli)
     or baked compile-time workspace macros (OOOVIO_SOURCE_DIR) across tracked source,
     test, build, script, benchmark, doc, and workflow files.
  2. Zero prohibited third-party trademark terms across native engine files.
  3. Zero baked local host paths embedded inside compiled executables or shared libraries
     (--scan-binary <path>).
"""

from __future__ import annotations

import argparse
import re
import sys
import tempfile
from pathlib import Path
from typing import Iterable, List, Sequence, Tuple

# Split literals at runtime so this scanner script does not self-match its own patterns
HOST_PATH_PATTERNS: Tuple[Tuple[str, re.Pattern[str]], ...] = (
    ("macos-user-path", re.compile("/" + "Users/")),
    ("linux-home-path", re.compile("/" + "home/")),
    ("win-user-path-bs", re.compile(r"C:\\" + "Users\\\\", re.IGNORECASE)),
    ("win-user-path-fs", re.compile("C:/" + "Users/", re.IGNORECASE)),
    ("agent-cli-dir", re.compile("antigravity" + "-cli")),
)

BAKED_MACRO_PATTERN = re.compile(r"\bOOOVIO_" + r"SOURCE_DIR\b")

TRADEMARK_PATTERN = re.compile(
    r"\b(?:"
    + "|".join(
        [
            "Nan" + "ite",
            "Lum" + "en",
            "Cha" + "os",
            "Meta" + "Human",
            "World" + "Partition",
            "World " + "Partition",
            "Unreal " + "Engine",
            "Epic " + "Games",
            "Vox" + "Zoo",
            "vox" + "zoo",
        ]
    )
    + r")\b"
)

BINARY_HOST_PATH_NEEDLES: Tuple[bytes, ...] = (
    b"/" + b"Users/",
    b"/" + b"home/",
    b"C:\\" + b"Users\\",
    b"C:/" + b"Users/",
    b"antigravity" + b"-cli",
)

TEXT_EXTS = {
    ".h", ".hpp", ".c", ".cc", ".cpp", ".m", ".mm", ".cu", ".cuh", ".inl",
    ".metal", ".glsl", ".hlsl", ".py", ".sh", ".ps1", ".md", ".yml", ".yaml",
    ".json", ".ini", ".txt", ".cmake", ".usda", ".obj",
}

SKIP_DIRS = {".git", "build", "build_cmake", "build_cuda", "build_dx12", "build_metal3", "build_vk", "third_party"}


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def iter_repo_files(root: Path, rel_targets: Sequence[str]) -> Iterable[Path]:
    for target in rel_targets:
        p = root / target
        if p.is_file():
            yield p
        elif p.is_dir():
            for child in sorted(p.rglob("*")):
                if any(part in SKIP_DIRS for part in child.parts):
                    continue
                if child.is_file() and (child.suffix.lower() in TEXT_EXTS or child.name in ("Makefile", "CMakeLists.txt", "Dockerfile.linux")):
                    yield child


def scan_text_file(path: Path, rel_posix: str, *, check_trademarks: bool, check_baked_macro: bool) -> List[str]:
    findings: List[str] = []
    if rel_posix == "scripts/check_public_hygiene.py":
        return findings
    # Compile-time guard test intentionally checks `#if defined(OOOVIO_SOURCE_DIR)`
    allow_macro_guard = (rel_posix == "tests/test_engine_paths_and_hygiene.cpp")

    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except Exception as exc:
        return [f"{rel_posix}: failed to read ({exc})"]

    for lineno, line in enumerate(text.splitlines(), 1):
        for label, pat in HOST_PATH_PATTERNS:
            if pat.search(line):
                findings.append(f"{rel_posix}:{lineno}: explicit host path ({label})")
        if check_baked_macro and not allow_macro_guard and BAKED_MACRO_PATTERN.search(line):
            findings.append(f"{rel_posix}:{lineno}: baked workspace macro found")
        if check_trademarks and TRADEMARK_PATTERN.search(line):
            findings.append(f"{rel_posix}:{lineno}: prohibited third-party trademark term")
    return findings


def scan_repo(root: Path) -> List[str]:
    findings: List[str] = []
    # Path + baked-macro scan covers entire public repo including benchmarks/ and .github/
    path_targets = (
        "include", "src", "tests", "docs", "scripts", "benchmarks", "fixtures",
        ".github", "Makefile", "CMakeLists.txt", "Dockerfile.linux", "README.md", "CONTRIBUTING.md",
    )
    trademark_roots = (
        "include/ooovio/", "src/", "tests/", "docs/", "scripts/", "fixtures/",
        "README.md", "CONTRIBUTING.md", "CMakeLists.txt", "Dockerfile.linux",
    )
    for fpath in iter_repo_files(root, path_targets):
        rel = fpath.relative_to(root).as_posix()
        check_tm = any(rel == t or rel.startswith(t) for t in trademark_roots)
        check_macro = not rel.startswith("docs/")
        findings.extend(scan_text_file(fpath, rel, check_trademarks=check_tm, check_baked_macro=check_macro))
    return findings


def scan_binary(path: Path) -> List[str]:
    findings: List[str] = []
    if not path.is_file():
        return [f"{path}: binary file not found"]
    data = path.read_bytes()
    for needle in BINARY_HOST_PATH_NEEDLES:
        idx = data.find(needle)
        if idx != -1:
            end = min(len(data), idx + 64)
            snippet = data[idx:end].split(b"\x00", 1)[0].decode("ascii", "replace")
            findings.append(f"{path}: baked host path string in binary at byte {idx}: '{snippet}'")
    return findings


def run_self_test() -> int:
    with tempfile.TemporaryDirectory(prefix="ooovio_hygiene_test_") as td:
        tdir = Path(td)
        clean_f = tdir / "clean.cpp"
        clean_f.write_text("int ok = 42;\n", encoding="utf-8")
        assert not scan_text_file(clean_f, "src/clean.cpp", check_trademarks=True, check_baked_macro=True)

        bad_f = tdir / "bad.cpp"
        bad_f.write_text('const char* p = "' + '/' + 'Users/dev/project";\n', encoding="utf-8")
        assert len(scan_text_file(bad_f, "src/bad.cpp", check_trademarks=True, check_baked_macro=True)) == 1

        clean_bin = tdir / "clean.bin"
        clean_bin.write_bytes(b"\x7fELF\x00@executable_path\x00src/rhi/metal/shaders/ooovio_metal.metal\x00")
        assert not scan_binary(clean_bin)

        bad_bin = tdir / "bad.bin"
        bad_bin.write_bytes(b"\x7fELF\x00" + b"/" + b"Users/dev/ooo-engine/build\x00")
        assert len(scan_binary(bad_bin)) == 1

    print("check_public_hygiene.py self-test: PASS (4/4 scenarios verified)")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify public-repo path and trademark hygiene.")
    parser.add_argument("--scan-repo", action="store_true", help="Scan tracked repository text files")
    parser.add_argument("--scan-binary", action="append", default=[], help="Scan compiled binary for baked host paths (repeatable)")
    parser.add_argument("--run-self-test", action="store_true", help="Run built-in self-tests and exit")
    args = parser.parse_args(argv)

    if args.run_self_test:
        return run_self_test()

    findings: List[str] = []
    if args.scan_repo:
        findings.extend(scan_repo(repo_root()))
    for b in args.scan_binary:
        findings.extend(scan_binary(Path(b)))

    if findings:
        for item in findings[:50]:
            print(f"HYGIENE_ERROR: {item}", file=sys.stderr)
        if len(findings) > 50:
            print(f"... and {len(findings) - 50} more findings.", file=sys.stderr)
        return 1

    print("PUBLIC_HYGIENE_OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
