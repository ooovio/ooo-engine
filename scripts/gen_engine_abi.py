#!/usr/bin/env python3
"""
Deterministic build-time engine ABI signature generator for ooo-engine.

Computes the exact same BLAKE3 ("ooo-abi-v1\\n") digest as ComputeEngineAbiSignature()
in src/tools/ooo_build.cpp over:
  - include/ue/**/*.{h,hpp}
  - include/ooo/rhi.h
  - include/ooo/uuid7.h
  - include/ooo/material_compiler.h
  - src/tools/ooo_uht.cpp

Pure Python 3 standard library only (zero third-party dependencies).
Only rewrites --out when content changes to preserve incremental build timestamps.
"""

from __future__ import annotations

import argparse
import pathlib
import struct
import sys
from typing import List, Tuple

# Official BLAKE3 constants
_IV = (
    0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A,
    0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19,
)
_MSG_PERMUTATION = (2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8)
_CHUNK_START = 1 << 0
_CHUNK_END = 1 << 1
_PARENT = 1 << 2
_ROOT = 1 << 3
_BLOCK_LEN = 64
_CHUNK_LEN = 1024
_MASK32 = 0xFFFFFFFF


def _rotr32(x: int, n: int) -> int:
    return ((x >> n) | ((x << (32 - n)) & _MASK32)) & _MASK32


def _g(state: List[int], a: int, b: int, c: int, d: int, mx: int, my: int) -> None:
    state[a] = (state[a] + state[b] + mx) & _MASK32
    state[d] = _rotr32(state[d] ^ state[a], 16)
    state[c] = (state[c] + state[d]) & _MASK32
    state[b] = _rotr32(state[b] ^ state[c], 12)
    state[a] = (state[a] + state[b] + my) & _MASK32
    state[d] = _rotr32(state[d] ^ state[a], 8)
    state[c] = (state[c] + state[d]) & _MASK32
    state[b] = _rotr32(state[b] ^ state[c], 7)


def _round(state: List[int], m: List[int]) -> None:
    _g(state, 0, 4, 8, 12, m[0], m[1])
    _g(state, 1, 5, 9, 13, m[2], m[3])
    _g(state, 2, 6, 10, 14, m[4], m[5])
    _g(state, 3, 7, 11, 15, m[6], m[7])
    _g(state, 0, 5, 10, 15, m[8], m[9])
    _g(state, 1, 6, 11, 12, m[10], m[11])
    _g(state, 2, 7, 8, 13, m[12], m[13])
    _g(state, 3, 4, 9, 14, m[14], m[15])


def _compress(
    cv: Tuple[int, ...],
    block_words: List[int],
    counter: int,
    block_len: int,
    flags: int,
) -> List[int]:
    state = [
        cv[0], cv[1], cv[2], cv[3],
        cv[4], cv[5], cv[6], cv[7],
        _IV[0], _IV[1], _IV[2], _IV[3],
        counter & _MASK32,
        (counter >> 32) & _MASK32,
        block_len,
        flags,
    ]
    m = list(block_words)
    for r in range(7):
        _round(state, m)
        if r < 6:
            m = [m[i] for i in _MSG_PERMUTATION]
    for i in range(8):
        state[i] ^= state[i + 8]
        state[i + 8] ^= cv[i]
    return state


def _words_from_le_bytes(b: bytes) -> List[int]:
    return list(struct.unpack("<16I", b))


class _Output:
    __slots__ = ("input_cv", "block_words", "counter", "block_len", "flags")

    def __init__(
        self,
        input_cv: Tuple[int, ...],
        block_words: List[int],
        counter: int,
        block_len: int,
        flags: int,
    ) -> None:
        self.input_cv = input_cv
        self.block_words = block_words
        self.counter = counter
        self.block_len = block_len
        self.flags = flags

    def chaining_value(self) -> Tuple[int, ...]:
        return tuple(_compress(self.input_cv, self.block_words, self.counter, self.block_len, self.flags)[:8])

    def root_bytes(self, out_len: int = 32) -> bytes:
        out = bytearray()
        block_counter = 0
        while len(out) < out_len:
            words = _compress(
                self.input_cv,
                self.block_words,
                block_counter,
                self.block_len,
                self.flags | _ROOT,
            )
            out.extend(struct.pack("<16I", *words))
            block_counter += 1
        return bytes(out[:out_len])


def _parent_output(left_cv: Tuple[int, ...], right_cv: Tuple[int, ...]) -> _Output:
    block_words = list(left_cv) + list(right_cv)
    return _Output(_IV, block_words, 0, _BLOCK_LEN, _PARENT)


class Blake3Hasher:
    def __init__(self) -> None:
        self._chunk_cv: Tuple[int, ...] = _IV
        self._chunk_counter: int = 0
        self._block = bytearray()
        self._blocks_compressed: int = 0
        self._cv_stack: List[Tuple[int, ...]] = []

    def _chunk_len(self) -> int:
        return self._blocks_compressed * _BLOCK_LEN + len(self._block)

    def _chunk_start_flag(self) -> int:
        return _CHUNK_START if self._blocks_compressed == 0 else 0

    def _chunk_output(self) -> _Output:
        padded = bytes(self._block) + b"\x00" * (_BLOCK_LEN - len(self._block))
        return _Output(
            self._chunk_cv,
            _words_from_le_bytes(padded),
            self._chunk_counter,
            len(self._block),
            self._chunk_start_flag() | _CHUNK_END,
        )

    def _add_chunk_cv(self, new_cv: Tuple[int, ...], total_chunks: int) -> None:
        while (total_chunks & 1) == 0:
            new_cv = _parent_output(self._cv_stack.pop(), new_cv).chaining_value()
            total_chunks >>= 1
        self._cv_stack.append(new_cv)

    def update(self, data: bytes) -> None:
        mv = memoryview(data)
        pos = 0
        n = len(mv)
        while pos < n:
            if self._chunk_len() == _CHUNK_LEN:
                chunk_cv = self._chunk_output().chaining_value()
                total_chunks = self._chunk_counter + 1
                self._add_chunk_cv(chunk_cv, total_chunks)
                self._chunk_cv = _IV
                self._chunk_counter = total_chunks
                self._block.clear()
                self._blocks_compressed = 0

            want_chunk = _CHUNK_LEN - self._chunk_len()
            take_chunk = min(want_chunk, n - pos)
            end_chunk = pos + take_chunk
            while pos < end_chunk:
                if len(self._block) == _BLOCK_LEN:
                    words = _words_from_le_bytes(bytes(self._block))
                    self._chunk_cv = tuple(
                        _compress(
                            self._chunk_cv,
                            words,
                            self._chunk_counter,
                            _BLOCK_LEN,
                            self._chunk_start_flag(),
                        )[:8]
                    )
                    self._blocks_compressed += 1
                    self._block.clear()
                want_blk = _BLOCK_LEN - len(self._block)
                take_blk = min(want_blk, end_chunk - pos)
                self._block.extend(mv[pos : pos + take_blk])
                pos += take_blk

    def hexdigest(self, out_len: int = 32) -> str:
        output = self._chunk_output()
        for parent_cv in reversed(self._cv_stack):
            output = _parent_output(parent_cv, output.chaining_value())
        return output.root_bytes(out_len).hex()


def blake3_hex(data: bytes) -> str:
    h = Blake3Hasher()
    h.update(data)
    return h.hexdigest()


def collect_abi_inputs(root: pathlib.Path) -> List[Tuple[str, pathlib.Path]]:
    entries: List[Tuple[str, pathlib.Path]] = []
    ue_inc = root / "include" / "ue"
    if ue_inc.is_dir():
        for p in ue_inc.rglob("*"):
            if p.is_file() and p.suffix in (".h", ".hpp"):
                rel = p.relative_to(root).as_posix()
                entries.append((rel, p))
    for rel in (
        "include/ooo/rhi.h",
        "include/ooo/uuid7.h",
        "include/ooo/material_compiler.h",
        "src/tools/ooo_uht.cpp",
    ):
        p = root / rel
        if p.is_file():
            entries.append((rel, p))
    entries.sort(key=lambda item: item[0])
    return entries


def compute_engine_abi_signature(root: pathlib.Path) -> str:
    entries = collect_abi_inputs(root)
    if not entries:
        raise RuntimeError(f"No engine ABI input files found under {root}")
    h = Blake3Hasher()
    h.update(b"ooo-abi-v1\n")
    for rel, path in entries:
        h.update(rel.encode("utf-8"))
        h.update(b"\x00")
        h.update(path.read_bytes())
    return h.hexdigest()


def run_self_test() -> None:
    # Official BLAKE3 reference test vectors (input[i] = i % 251)
    def seq(length: int) -> bytes:
        return bytes(i % 251 for i in range(length))

    vectors = [
        (0, "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"),
        (3, "e1be4d7a8ab5560aa4199eea339849ba8e293d55ca0a81006726d184519e647f"),
        (64, "4eed7141ea4a5cd4b788606bd23f46e212af9cacebacdc7d1f4c6dc7f2511b98"),
        (65, "de1e5fa0be70df6d2be8fffd0e99ceaa8eb6e8c93a63f2d8d1c30ecb6b263dee"),
        (1024, "42214739f095a406f3fc83deb889744ac00df831c10daa55189b5d121c855af7"),
        (1025, "d00278ae47eb27b34faecf67b4fe263f82d5412916c1ffd97c8cb7fb814b8444"),
        (2048, "e776b6028c7cd22a4d0ba182a8bf62205d2ef576467e838ed6f2529b85fba24a"),
        (2049, "5f4d72f40d7a5f82b15ca2b2e44b1de3c2ef86c426c95c1af0b6879522563030"),
        (4096, "015094013f57a5277b59d8475c0501042c0b642e531b0a1c8f58d2163229e969"),
        (65536, "68d647e619a930e7b1082f74f334b0c65a315725569bdc123f0ee11881717bfe"),
    ]
    for length, expected in vectors:
        got = blake3_hex(seq(length))
        if got != expected:
            raise AssertionError(f"BLAKE3 vector len={length}: got {got}, expected {expected}")
    print("GEN_ENGINE_ABI_SELF_TEST_OK")


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate build-time ooo_engine_abi.h header")
    ap.add_argument("--root", type=pathlib.Path, default=pathlib.Path("."))
    ap.add_argument("--out", type=pathlib.Path, default=None)
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.self_test:
        run_self_test()
        if args.out is None:
            return 0

    if args.out is None:
        ap.error("--out is required unless --self-test is used alone")

    sig = compute_engine_abi_signature(args.root.resolve())
    content = (
        "#pragma once\n"
        "// Auto-generated at build time by scripts/gen_engine_abi.py\n"
        f"#define OOO_COMPILED_ENGINE_ABI_SIGNATURE \"{sig}\"\n"
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.is_file() and args.out.read_text(encoding="utf-8") == content:
        return 0
    args.out.write_text(content, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
