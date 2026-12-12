#!/usr/bin/env python3
"""Deterministic, zero-dependency WebAssembly SIMD128 generator for FsusBlogV3 frontend hot paths.

Emits web/contracts/aeds-crc.generated.ts with a one-page incremental SIMD128 AEDS checksum kernel.
Emits web/contracts/wasm-accel.generated.ts containing an embedded, verified Wasm module with:
  - crc16_modbus(ptr, len) -> i32           (Slice-by-8 table in linear memory)
  - fnv1a_64(ptr, len) -> i64               (Native 64-bit FNV-1a without JS BigInt allocs)
  - murmur3_32(ptr, len) -> i32             (Native i32.rotl MurmurHash3-32)
  - sha256_once(ptr, len, out_ptr) -> void  (FIPS 180-4 SHA-256 for arbitrary buffers)
  - sha256_pow_batch(prefix_len, suffix_len, start_nonce, count, difficulty) -> i32
      (Batched SHA-256 PoW solver with hardware i32.clz leading-zero check)
  - fspk_score_page(shard_ptr, shard_len, hashes_ptr, hash_count, scores_ptr,
                    out_rows_ptr, phrase_slots_ptr, phrase_width, spans_ptr) -> i32
      (Single-pass FSPK v4 binary search + varint decode + exact IEEE-754 f64 BM25 scorer)
  - fspk_extract_postings(shard_ptr, shard_len, hashes_ptr, hash_count,
                          out_table_ptr, out_cand_rows_ptr, seen_ptr) -> i32
      (Flat-table FSPK v4 posting extractor for global multi-page concept scoring)
  - fspk_accumulate_df(shard_ptr, shard_len, hashes_ptr, hash_count,
                       out_dfs_ptr, out_total_len_ptr) -> i32
      (Pass-1 FSPK v4 doc-length summation + batched binary-search DF accumulator)
  - fspk_ascii_prefix(padded_ptr, len, first, second_or_zero) -> i32
      (Metadata prefix count, or -1 for non-ASCII input)
  - fspk_ascii_prefix_table(padded_ptr, len, first_ptr, pairs_ptr, count, out_ptr) -> i32
      (Up to 64 metadata prefix counts in one pass, 0 on success or -1 for fallback)
  - fspk_mixed_prefix and fspk_mixed_prefix_table
      (Same signatures as the ASCII entries, with an internal check for non-ASCII separators)

Linear memory map (initial 2 pages = 128 KiB, growable via memory.grow):
  0x0000..0x0FFF (4096 B) : Slice-by-8 CRC-16/MODBUS lookup table (8 * 256 u16 LE)
  0x1000..0x10FF ( 256 B) : Reserved
  0x1100..0x11FF ( 256 B) : Reserved
  0x1200..0x127F ( 128 B) : PoW prefix scratch (e.g. "<salt>:")
  0x1280..0x12FF ( 128 B) : PoW suffix scratch (e.g. ":<clientNonce>")
  0x1300..0x137F ( 128 B) : SHA-256 padded 2-block scratch
  0x1380..0x138F (  16 B) : Decimal ASCII reverse buffer for nonce formatting
  0x1400..0x141F (  32 B) : SHA-256 digest state H[0..7] (u32 LE)
  0x1420..0x143F (  32 B) : FSPK v4 quantized TF lookup table (18 u8 entries)
  0x1480..0x1B9F          : SHA-256 SIMD scratch
  0x1BA0..0x1F9F (1024 B) : Small hash input
  0x2000..0x280F (2064 B) : One padded FSPK metadata field
  0x2810..0x2DB2 (1443 B) : FSPK prefix first[37] i16 LE, pairs[1369] u8
  0x2E00..0x2FFF ( 512 B) : FSPK prefix output and per-field counters
  0x3000..                : General input/output payload buffer (DATA_OFFSET = 12288)
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import pathlib
import struct
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
OUT_FILE = REPO_ROOT / "web" / "contracts" / "wasm-accel.generated.ts"
CRC_FILE = OUT_FILE.with_name("aeds-crc.generated.ts")
AEDS_SLICES = 16

# WebAssembly value types
I32 = 0x7F
I64 = 0x7E
F32 = 0x7D
F64 = 0x7C
V128 = 0x7B
VOID = 0x40

# Memory layout constants
CRC_TABLE_ADDR = 0x0000
SHA256_K_ADDR = 0x1000
SHA256_PRE4_ADDR = 0x1100      # 8 * 16 B = 128 B (Shared post-skip_rounds intra-block midstate)
SHA256_BASE4_ADDR = 0x1180     # 8 * 16 B = 128 B (Shared base H[0..7] for 1-block/block-0 accumulate)
POW_PREFIX_ADDR = 0x1200
POW_SUFFIX_ADDR = 0x1280
SHA256_BLK_ADDR = 0x1300
POW_DIGITS_ADDR = 0x1380
SHA256_H_ADDR = 0x1400
FSPK_TF_ADDR = 0x1420
# 16-byte aligned Wasm SIMD128 4-way & 8-way SHA-256 PoW scratch buffers (0x1480..0x1B9F, before PREFIX_OFFSET=0x2000)
SHA256_H4_ADDR = 0x1480        # 8 * 16 B = 128 B (Chain A H[0..7] across lanes 0..3)
SHA256_W4_BLK0_ADDR = 0x1500   # 16 * 16 B = 256 B (Chain A block 0 BE words across lanes 0..3)
SHA256_W4_BLK1_ADDR = 0x1600   # 16 * 16 B = 256 B (Chain A block 1 BE words; contiguous with BLK0!)
POW_BLK4_ADDR = 0x1700         # 4 * 128 B = 512 B (4-slot padded byte scratch)
SHA256_H4B_ADDR = 0x1900       # 8 * 16 B = 128 B (Chain B H[0..7] across lanes 4..7)
SHA256_W4B_BLK0_ADDR = 0x1980  # 16 * 16 B = 256 B (Chain B block 0 BE words across lanes 4..7)
SHA256_W4B_BLK1_ADDR = 0x1A80  # 16 * 16 B = 256 B (Chain B block 1 BE words; contiguous with BLK0!)
SHA256_MID_ADDR = 0x1B80       # 8 * 4 B = 32 B (Saved block-0 midstate for scalar check helper)
SMALL_SCRATCH_OFFSET = 0x1BA0  # 1024 B (Disjoint small-input scratch for crc16/fnv1a/murmur3/sha256)
SMALL_SCRATCH_CAP = 1024
PREFIX_OFFSET = 0x2000
DATA_OFFSET = 0x3000

FSPK_TF_TABLE = bytes([0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20, 30, 50, 100, 140])

SHA256_IV = [
    0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A,
    0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19,
]

SHA256_K = [
    0x428A2F98, 0x71374491, 0xB5C0FBCF, 0xE9B5DBA5, 0x3956C25B, 0x59F111F1, 0x923F82A4, 0xAB1C5ED5,
    0xD807AA98, 0x12835B01, 0x243185BE, 0x550C7DC3, 0x72BE5D74, 0x80DEB1FE, 0x9BDC06A7, 0xC19BF174,
    0xE49B69C1, 0xEFBE4786, 0x0FC19DC6, 0x240CA1CC, 0x2DE92C6F, 0x4A7484AA, 0x5CB0A9DC, 0x76F988DA,
    0x983E5152, 0xA831C66D, 0xB00327C8, 0xBF597FC7, 0xC6E00BF3, 0xD5A79147, 0x06CA6351, 0x14292967,
    0x27B70A85, 0x2E1B2138, 0x4D2C6DFC, 0x53380D13, 0x650A7354, 0x766A0ABB, 0x81C2C92E, 0x92722C85,
    0xA2BFE8A1, 0xA81A664B, 0xC24B8B70, 0xC76C51A3, 0xD192E819, 0xD6990624, 0xF40E3585, 0x106AA070,
    0x19A4C116, 0x1E376C08, 0x2748774C, 0x34B0BCB5, 0x391C0CB3, 0x4ED8AA4A, 0x5B9CCA4F, 0x682E6FF3,
    0x748F82EE, 0x78A5636F, 0x84C87814, 0x8CC70208, 0x90BEFFFA, 0xA4506CEB, 0xBEF9A3F7, 0xC67178F2,
]


def uleb(n: int) -> bytes:
    assert n >= 0
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def sleb(n: int, bits: int = 32) -> bytes:
    # Wrap unsigned bit patterns >= 2^(bits-1) to signed representation
    mask = (1 << bits) - 1
    n &= mask
    if n >= (1 << (bits - 1)):
        n -= 1 << bits
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if (n == 0 and (b & 0x40) == 0) or (n == -1 and (b & 0x40) != 0):
            out.append(b)
            return bytes(out)
        out.append(b | 0x80)


def vec(items: list[bytes]) -> bytes:
    return uleb(len(items)) + b"".join(items)


def section(sec_id: int, payload: bytes) -> bytes:
    return bytes([sec_id]) + uleb(len(payload)) + payload


def encode_str(s: str) -> bytes:
    raw = s.encode("utf-8")
    return uleb(len(raw)) + raw


class WasmFunc:
    """Minimal structured WebAssembly MVP bytecode emitter."""

    def __init__(self, params: list[int], results: list[int]) -> None:
        self.params = params
        self.results = results
        self.locals: list[int] = []
        self.code = bytearray()

    def alloc_local(self, vtype: int) -> int:
        idx = len(self.params) + len(self.locals)
        self.locals.append(vtype)
        return idx

    def op(self, *bs: int) -> None:
        self.code.extend(bs)

    def raw(self, data: bytes) -> None:
        self.code.extend(data)

    def block(self) -> None:
        self.op(0x02, VOID)

    def loop(self) -> None:
        self.op(0x03, VOID)

    def if_(self) -> None:
        self.op(0x04, VOID)

    def else_(self) -> None:
        self.op(0x05)

    def end(self) -> None:
        self.op(0x0B)

    def br(self, depth: int) -> None:
        self.op(0x0C)
        self.raw(uleb(depth))

    def br_if(self, depth: int) -> None:
        self.op(0x0D)
        self.raw(uleb(depth))

    def ret(self) -> None:
        self.op(0x0F)

    def call(self, fn_idx: int) -> None:
        self.op(0x10)
        self.raw(uleb(fn_idx))

    def drop(self) -> None:
        self.op(0x1A)

    def select(self) -> None:
        self.op(0x1B)

    def get(self, idx: int) -> None:
        self.op(0x20)
        self.raw(uleb(idx))

    def set(self, idx: int) -> None:
        self.op(0x21)
        self.raw(uleb(idx))

    def tee(self, idx: int) -> None:
        self.op(0x22)
        self.raw(uleb(idx))

    def i32_const(self, v: int) -> None:
        self.op(0x41)
        self.raw(sleb(v, 32))

    def i64_const(self, v: int) -> None:
        self.op(0x42)
        self.raw(sleb(v, 64))

    def f64_const(self, v: float) -> None:
        self.op(0x44)
        self.raw(struct.pack("<d", v))

    def i32_load(self, offset: int = 0, align: int = 2) -> None:
        self.op(0x28)
        self.raw(uleb(align) + uleb(offset))

    def f32_load(self, offset: int = 0, align: int = 2) -> None:
        self.op(0x2A)
        self.raw(uleb(align) + uleb(offset))

    def f64_load(self, offset: int = 0, align: int = 3) -> None:
        self.op(0x2B)
        self.raw(uleb(align) + uleb(offset))

    def i32_load8_u(self, offset: int = 0) -> None:
        self.op(0x2D)
        self.raw(uleb(0) + uleb(offset))

    def i32_load16_u(self, offset: int = 0, align: int = 1) -> None:
        self.op(0x2F)
        self.raw(uleb(align) + uleb(offset))

    def i64_load8_u(self, offset: int = 0) -> None:
        self.op(0x31)
        self.raw(uleb(0) + uleb(offset))

    def i32_store(self, offset: int = 0, align: int = 2) -> None:
        self.op(0x36)
        self.raw(uleb(align) + uleb(offset))

    def f64_store(self, offset: int = 0, align: int = 3) -> None:
        self.op(0x39)
        self.raw(uleb(align) + uleb(offset))

    def i32_store8(self, offset: int = 0) -> None:
        self.op(0x3A)
        self.raw(uleb(0) + uleb(offset))

    # Bulk memory operations (0xFC prefix)
    def memory_fill(self) -> None:
        self.op(0xFC, 0x0B, 0x00)

    # i32 comparisons & ALU
    def i32_eqz(self) -> None: self.op(0x45)
    def i32_eq(self) -> None: self.op(0x46)
    def i32_ne(self) -> None: self.op(0x47)
    def i32_lt_s(self) -> None: self.op(0x48)
    def i32_lt_u(self) -> None: self.op(0x49)
    def i32_gt_s(self) -> None: self.op(0x4A)
    def i32_gt_u(self) -> None: self.op(0x4B)
    def i32_le_s(self) -> None: self.op(0x4C)
    def i32_le_u(self) -> None: self.op(0x4D)
    def i32_ge_s(self) -> None: self.op(0x4E)
    def i32_ge_u(self) -> None: self.op(0x4F)
    def i32_clz(self) -> None: self.op(0x67)
    def i32_ctz(self) -> None: self.op(0x68)
    def i32_popcnt(self) -> None: self.op(0x69)
    def i32_add(self) -> None: self.op(0x6A)
    def i32_sub(self) -> None: self.op(0x6B)
    def i32_mul(self) -> None: self.op(0x6C)
    def i32_div_u(self) -> None: self.op(0x6E)
    def i32_rem_u(self) -> None: self.op(0x70)
    def i32_and(self) -> None: self.op(0x71)
    def i32_or(self) -> None: self.op(0x72)
    def i32_xor(self) -> None: self.op(0x73)
    def i32_shl(self) -> None: self.op(0x74)
    def i32_shr_u(self) -> None: self.op(0x76)
    def i32_rotl(self) -> None: self.op(0x77)
    def i32_rotr(self) -> None: self.op(0x78)

    # i64 ALU
    def i64_mul(self) -> None: self.op(0x7E)
    def i64_xor(self) -> None: self.op(0x85)

    # f64 comparisons, ALU, and conversions
    def f64_eq(self) -> None: self.op(0x61)
    def f64_add(self) -> None: self.op(0xA0)
    def f64_sub(self) -> None: self.op(0xA1)
    def f64_mul(self) -> None: self.op(0xA2)
    def f64_div(self) -> None: self.op(0xA3)
    def f64_convert_i32_u(self) -> None: self.op(0xB8)
    def f64_promote_f32(self) -> None: self.op(0xBB)

    # WebAssembly SIMD128 (0xFD prefix)
    def simd_op(self, subop: int) -> None:
        self.op(0xFD)
        self.raw(uleb(subop))

    def v128_load(self, offset: int = 0, align: int = 4) -> None:
        self.simd_op(0x00)
        self.raw(uleb(align) + uleb(offset))

    def v128_load32_splat(self, offset: int = 0, align: int = 2) -> None:
        self.simd_op(0x09)
        self.raw(uleb(align) + uleb(offset))

    def v128_store(self, offset: int = 0, align: int = 4) -> None:
        self.simd_op(0x0B)
        self.raw(uleb(align) + uleb(offset))

    def v128_const_i32x4(self, a: int, b: int, c: int, d: int) -> None:
        self.simd_op(0x0C)
        self.raw(struct.pack("<4I", a & 0xFFFFFFFF, b & 0xFFFFFFFF, c & 0xFFFFFFFF, d & 0xFFFFFFFF))

    def i32x4_splat(self) -> None: self.simd_op(0x11)
    def i8x16_splat(self) -> None: self.simd_op(0x0F)
    def i8x16_eq(self) -> None: self.simd_op(0x23)
    def i8x16_lt_s(self) -> None: self.simd_op(0x25)
    def i8x16_bitmask(self) -> None: self.simd_op(0x64)
    def i8x16_sub(self) -> None: self.simd_op(0x71)
    def i32x4_extract_lane(self, lane: int) -> None:
        self.simd_op(0x1B)
        self.op(lane)

    def i32x4_replace_lane(self, lane: int) -> None:
        self.simd_op(0x1C)
        self.op(lane)

    def i32x4_eq(self) -> None: self.simd_op(0x37)
    def i32x4_lt_u(self) -> None: self.simd_op(0x3A)
    def v128_and(self) -> None: self.simd_op(0x4E)
    def v128_or(self) -> None: self.simd_op(0x50)
    def v128_xor(self) -> None: self.simd_op(0x51)
    def v128_bitselect(self) -> None: self.simd_op(0x52)
    def v128_any_true(self) -> None: self.simd_op(0x53)
    def i32x4_shl(self) -> None: self.simd_op(0xAB)
    def i32x4_shr_u(self) -> None: self.simd_op(0xAD)
    def i32x4_add(self) -> None: self.simd_op(0xAE)

    def encode_body(self) -> bytes:
        # Group consecutive locals of identical type
        groups: list[bytes] = []
        i = 0
        while i < len(self.locals):
            t = self.locals[i]
            cnt = 1
            while i + cnt < len(self.locals) and self.locals[i + cnt] == t:
                cnt += 1
            groups.append(uleb(cnt) + bytes([t]))
            i += cnt
        body = vec(groups) + bytes(self.code) + bytes([0x0B])
        return uleb(len(body)) + body


def build_crc16_table_bytes() -> bytes:
    """Slice-by-8 CRC-16/MODBUS table (poly 0xA001, 8 * 256 u16 LE = 4096 bytes)."""
    table = [0] * (8 * 256)
    for byte in range(256):
        crc = byte
        for _ in range(8):
            crc = (crc >> 1) ^ (0xA001 if (crc & 1) else 0)
        table[byte] = crc
    for i in range(256, 8 * 256):
        prev = table[i - 256]
        table[i] = (prev >> 8) ^ table[prev & 0xFF]
    return struct.pack("<" + "H" * len(table), *table)


def build_sha256_k_bytes() -> bytes:
    return struct.pack("<" + "I" * len(SHA256_K), *SHA256_K)


def crc_fold_tables(width: int) -> list[bytes]:
    """Generate two sets of four nibble maps for a 32-byte CRC-16 fold."""
    def advance(crc: int, count: int) -> int:
        for _ in range(count * 8):
            crc = (crc >> 1) ^ (0xA001 if crc & 1 else 0)
        return crc

    # T advances the reflected MODBUS remainder by a zero byte. Two bytes a
    # and b, 16 positions apart, contribute T^16(a) XOR b before their common
    # suffix. The upper octet determines a uniquely, so the pair can encode any
    # remainder. Advance this contribution by one whole block, then invert it
    # to obtain bytes to XOR into the same positions of the next block.
    basis = [advance(i, 16) for i in range(256)]
    inverse = {v >> 8: i for i, v in enumerate(basis)}
    assert len(inverse) == 256

    def fold(pair: int) -> int:
        c = advance(basis[pair & 255] ^ (pair >> 8), width)
        a = inverse[c >> 8]
        b = c ^ basis[a]
        return a | (b << 8)

    # The map is linear over GF(2). Four 16-entry maps per output byte
    # suffice, and i8x16.swizzle can evaluate 16 lanes in parallel.
    return [bytes((fold(i << shift) >> out) & 255 for i in range(16))
            for out in (0, 8) for shift in (0, 4, 8, 12)]


def emit_crc_fold(f: WasmFunc, ptr: int, length: int, end_ptr: int, crc: int, width: int) -> None:
    """Fold consecutive full blocks into the last one in the private scratch page."""
    assert width % 32 == 0
    state = [f.alloc_local(V128) for _ in range(width // 16)]
    nibbles = [f.alloc_local(V128) for _ in range(4)]
    mask = f.alloc_local(V128)
    maps = crc_fold_tables(width)
    # A 128-byte stride has two all-zero maps and two identical maps.
    constants = {table: f.alloc_local(V128) for table in dict.fromkeys(maps) if any(table)}
    last = f.alloc_local(I32)

    f.get(length)
    f.i32_const(2 * width)
    f.i32_ge_u()
    f.if_()
    f.get(end_ptr)
    f.i32_const(2 * width)
    f.i32_sub()
    f.set(last)
    f.v128_const_i32x4(0x0F0F0F0F, 0x0F0F0F0F, 0x0F0F0F0F, 0x0F0F0F0F)
    f.set(mask)
    for table, local in constants.items():
        f.simd_op(0x0C)
        f.raw(table)
        f.set(local)

    # The seed enters once as a little-endian XOR with the first two bytes.
    for i, local in enumerate(state):
        f.get(ptr)
        f.v128_load(i * 16, align=0)
        if i == 0:
            f.v128_const_i32x4(0, 0, 0, 0)
            f.get(crc)
            f.i32x4_replace_lane(0)
            f.v128_xor()
        f.set(local)
    f.i32_const(0)
    f.set(crc)
    f.loop()
    f.get(ptr)
    f.i32_const(width)
    f.i32_add()
    f.set(ptr)
    for start in range(0, len(state), 2):
        for i in range(4):
            f.get(state[start + i // 2])
            if i & 1:
                f.i32_const(4)
                f.i32x4_shr_u()
            f.get(mask)
            f.v128_and()
            f.set(nibbles[i])
        for i in range(2):
            f.get(ptr)
            f.v128_load((start + i) * 16, align=0)
            for j in range(4):
                table = maps[i * 4 + j]
                if not any(table):
                    continue
                f.get(constants[table])
                f.get(nibbles[j])
                f.simd_op(0x0E)  # i8x16.swizzle
                f.v128_xor()
            f.set(state[start + i])
    f.get(ptr)
    f.get(last)
    f.i32_le_u()
    f.br_if(0)
    f.end()
    # Only the standalone AEDS instance owns mutable, wiped scratch. Leave
    # the partial suffix in place for the ordinary slice loop below.
    for i, local in enumerate(state):
        f.get(ptr)
        f.get(local)
        f.v128_store(i * 16, align=0)
    f.get(end_ptr)
    f.get(ptr)
    f.i32_sub()
    f.set(length)
    f.end()


def build_fn_crc16_modbus(slices: int = 8, *, incremental: bool = False) -> WasmFunc:
    """CRC(ptr, length[, prior CRC]). Table slice j advances by j additional bytes."""
    assert slices >= 4 and slices % 4 == 0
    f = WasmFunc([I32] * (3 if incremental else 2), [I32])
    ptr, length = 0, 1
    crc = 2 if incremental else f.alloc_local(I32)
    end_ptr = f.alloc_local(I32)
    last_full = f.alloc_local(I32)
    words = [f.alloc_local(I32) for _ in range(slices // 4)]

    if not incremental:
        f.i32_const(0xFFFF)
        f.set(crc)
    f.get(ptr)
    f.get(length)
    f.i32_add()
    f.set(end_ptr)
    if incremental:
        emit_crc_fold(f, ptr, length, end_ptr, crc, 128)

    f.get(length)
    f.i32_const(slices)
    f.i32_ge_u()
    f.if_()
    f.get(end_ptr)
    f.i32_const(slices)
    f.i32_sub()
    f.set(last_full)
    f.loop()
    for i, word in enumerate(words):
        f.get(ptr)
        f.i32_load(i * 4, align=0)
        if i == 0:
            f.get(crc)
            f.i32_xor()
        f.set(word)

    def load_slice(word_loc: int, byte_pos: int, slice_idx: int) -> None:
        f.get(word_loc)
        if byte_pos == 0:
            f.i32_const(0xFF)
            f.i32_and()
            f.i32_const(1)
            f.i32_shl()
        else:
            f.i32_const(byte_pos * 8 - 1)
            f.i32_shr_u()
            f.i32_const(0x1FE)
            f.i32_and()
        f.i32_load16_u(CRC_TABLE_ADDR + slice_idx * 512, align=1)

    # A balanced XOR tree allows independent table reads to execute in parallel.
    def reduce_slices(lo: int, hi: int) -> None:
        if hi - lo == 1:
            load_slice(words[lo // 4], lo % 4, slices - 1 - lo)
            return
        mid = (lo + hi) // 2
        reduce_slices(lo, mid)
        reduce_slices(mid, hi)
        f.i32_xor()

    reduce_slices(0, slices)
    f.set(crc)
    f.get(ptr)
    f.i32_const(slices)
    f.i32_add()
    f.tee(ptr)
    f.get(last_full)
    f.i32_le_u()
    f.br_if(0)
    f.end()  # loop
    f.end()  # if

    # Tail byte-by-byte loop
    f.block()
    f.loop()
    f.get(ptr)
    f.get(end_ptr)
    f.i32_ge_u()
    f.br_if(1)
    # crc = (crc >>> 8) ^ T0[(crc ^ mem[ptr]) & 0xFF]
    f.get(crc)
    f.i32_const(8)
    f.i32_shr_u()
    f.get(crc)
    f.get(ptr)
    f.i32_load8_u(0)
    f.i32_xor()
    f.i32_const(0xFF)
    f.i32_and()
    f.i32_const(1)
    f.i32_shl()
    f.i32_load16_u(CRC_TABLE_ADDR, align=1)
    f.i32_xor()
    f.set(crc)
    f.get(ptr)
    f.i32_const(1)
    f.i32_add()
    f.set(ptr)
    f.br(0)
    f.end()  # loop
    f.end()  # block

    f.get(crc)
    return f


def build_fn_fnv1a_64() -> WasmFunc:
    # fn(ptr: i32, len: i32) -> i64
    f = WasmFunc([I32, I32], [I64])
    ptr, length = 0, 1
    end_ptr = f.alloc_local(I32)
    h = f.alloc_local(I64)

    f.i64_const(0xCBF29CE484222325)
    f.set(h)
    f.get(ptr)
    f.get(length)
    f.i32_add()
    f.set(end_ptr)

    f.block()
    f.loop()
    f.get(ptr)
    f.get(end_ptr)
    f.i32_ge_u()
    f.br_if(1)
    f.get(h)
    f.get(ptr)
    f.i64_load8_u(0)
    f.i64_xor()
    f.i64_const(0x100000001B3)
    f.i64_mul()
    f.set(h)
    f.get(ptr)
    f.i32_const(1)
    f.i32_add()
    f.set(ptr)
    f.br(0)
    f.end()
    f.end()

    f.get(h)
    return f


def build_fn_murmur3_32() -> WasmFunc:
    # fn(ptr: i32, len: i32) -> i32 (exact parity with web/contracts/search-analyzer.ts)
    f = WasmFunc([I32, I32], [I32])
    ptr, length = 0, 1
    h = f.alloc_local(I32)
    at = f.alloc_local(I32)
    tail = f.alloc_local(I32)
    shift = f.alloc_local(I32)

    # 4-byte block loop: while at + 4 <= length (checked via length >= 4 && at <= length - 4)
    f.get(length)
    f.i32_const(4)
    f.i32_ge_u()
    f.if_()
    f.loop()
    # k = rotl(load32_le(ptr + at) * 0xcc9e2d51, 15) * 0x1b873593
    f.get(h)
    f.get(ptr)
    f.get(at)
    f.i32_add()
    f.i32_load(0, align=0)
    f.i32_const(0xCC9E2D51)
    f.i32_mul()
    f.i32_const(15)
    f.i32_rotl()
    f.i32_const(0x1B873593)
    f.i32_mul()
    f.i32_xor()
    f.i32_const(13)
    f.i32_rotl()
    f.i32_const(5)
    f.i32_mul()
    f.i32_const(0xE6546B64)
    f.i32_add()
    f.set(h)

    f.get(at)
    f.i32_const(4)
    f.i32_add()
    f.tee(at)
    f.get(length)
    f.i32_const(4)
    f.i32_sub()
    f.i32_le_u()
    f.br_if(0)
    f.end()
    f.end()

    # Tail bytes
    f.block()
    f.loop()
    f.get(at)
    f.get(length)
    f.i32_ge_u()
    f.br_if(1)
    f.get(tail)
    f.get(ptr)
    f.get(at)
    f.i32_add()
    f.i32_load8_u(0)
    f.get(shift)
    f.i32_shl()
    f.i32_or()
    f.set(tail)
    f.get(shift)
    f.i32_const(8)
    f.i32_add()
    f.set(shift)
    f.get(at)
    f.i32_const(1)
    f.i32_add()
    f.set(at)
    f.br(0)
    f.end()
    f.end()

    # h ^= mix(tail) ^ length
    f.get(h)
    f.get(tail)
    f.i32_const(0xCC9E2D51)
    f.i32_mul()
    f.i32_const(15)
    f.i32_rotl()
    f.i32_const(0x1B873593)
    f.i32_mul()
    f.i32_xor()
    f.get(length)
    f.i32_xor()
    f.tee(h)

    # Finalize avalanche
    f.get(h)
    f.i32_const(16)
    f.i32_shr_u()
    f.i32_xor()
    f.i32_const(0x85EBCA6B)
    f.i32_mul()
    f.tee(h)
    f.get(h)
    f.i32_const(13)
    f.i32_shr_u()
    f.i32_xor()
    f.i32_const(0xC2B2AE35)
    f.i32_mul()
    f.tee(h)
    f.get(h)
    f.i32_const(16)
    f.i32_shr_u()
    f.i32_xor()
    return f


def build_fn_sha256_compress() -> WasmFunc:
    """Fully-unrolled register-resident FIPS 180-4 SHA-256 compression fn(block_ptr: i32) -> void.

    Uses 16 local W[0..15] sliding-window registers, immediate K[t] constants, symbolic (a..h)
    rotation (zero register shuffles), and single-load bswap32 word reads (zero W/K memory traffic).
    """
    f = WasmFunc([I32], [])
    blk = 0
    w = [f.alloc_local(I32) for _ in range(16)]
    st = [f.alloc_local(I32) for _ in range(8)]  # a, b, c, d, e, fl, g, h
    t1 = f.alloc_local(I32)
    t2 = f.alloc_local(I32)
    tmp = f.alloc_local(I32)

    # 1. Load 16 big-endian words from blk via 16 i32.load(align=0) + bswap32 into locals w[0..15]
    for idx in range(16):
        f.get(blk)
        f.i32_load(idx * 4, align=0)
        f.tee(tmp)
        f.i32_const(8); f.i32_rotr()
        f.i32_const(0xFF00FF00); f.i32_and()
        f.get(tmp)
        f.i32_const(8); f.i32_rotl()
        f.i32_const(0x00FF00FF); f.i32_and()
        f.i32_or()
        f.set(w[idx])

    # 2. Load H[0..7] into locals st[0..7]
    for idx in range(8):
        f.i32_const(SHA256_H_ADDR + idx * 4)
        f.i32_load(0, align=2)
        f.set(st[idx])

    # 3. 64 fully-unrolled rounds with sliding-window W[r & 15] and symbolic state rotation
    a, b, c, d, e, fl, g, h = st
    for r in range(64):
        wr = w[r & 15]
        if r >= 16:
            w_m15 = w[(r - 15) & 15]
            w_m7 = w[(r - 7) & 15]
            w_m2 = w[(r - 2) & 15]
            # w[r & 15] += s0(w_m15) + w_m7 + s1(w_m2)
            f.get(wr)
            f.get(w_m15); f.i32_const(7); f.i32_rotr()
            f.get(w_m15); f.i32_const(18); f.i32_rotr(); f.i32_xor()
            f.get(w_m15); f.i32_const(3); f.i32_shr_u(); f.i32_xor()
            f.i32_add()
            f.get(w_m7); f.i32_add()
            f.get(w_m2); f.i32_const(17); f.i32_rotr()
            f.get(w_m2); f.i32_const(19); f.i32_rotr(); f.i32_xor()
            f.get(w_m2); f.i32_const(10); f.i32_shr_u(); f.i32_xor()
            f.i32_add()
            f.set(wr)

        # t1 = h + S1(e) + ch(e, fl, g) + K[r] + wr
        # ch(e, fl, g) = g ^ (e & (fl ^ g)) (saves 1 op vs (e & fl) ^ (~e & g))
        f.get(h)
        f.get(e); f.i32_const(6); f.i32_rotr()
        f.get(e); f.i32_const(11); f.i32_rotr(); f.i32_xor()
        f.get(e); f.i32_const(25); f.i32_rotr(); f.i32_xor()
        f.i32_add()
        f.get(g)
        f.get(e); f.get(fl); f.get(g); f.i32_xor(); f.i32_and()
        f.i32_xor()
        f.i32_add()
        f.i32_const(SHA256_K[r]); f.i32_add()
        f.get(wr); f.i32_add()
        f.set(t1)

        # t2 = S0(a) + maj(a, b, c)
        # maj(a, b, c) = (a & b) | (c & (a | b))
        f.get(a); f.i32_const(2); f.i32_rotr()
        f.get(a); f.i32_const(13); f.i32_rotr(); f.i32_xor()
        f.get(a); f.i32_const(22); f.i32_rotr(); f.i32_xor()
        f.get(a); f.get(b); f.i32_and()
        f.get(c); f.get(a); f.get(b); f.i32_or(); f.i32_and()
        f.i32_or()
        f.i32_add()
        f.set(t2)

        # d += t1; h = t1 + t2; then rotate names symbolically (zero copies!)
        f.get(d); f.get(t1); f.i32_add(); f.set(d)
        f.get(t1); f.get(t2); f.i32_add(); f.set(h)
        a, b, c, d, e, fl, g, h = h, a, b, c, d, e, fl, g

    # 4. Accumulate into SHA256_H_ADDR[0..7] (after 64 = 8*8 rotations, (a..h) == st[0..7]!)
    for idx, loc in enumerate([a, b, c, d, e, fl, g, h]):
        addr = SHA256_H_ADDR + idx * 4
        f.i32_const(addr)
        f.i32_const(addr)
        f.i32_load(0, align=2)
        f.get(loc)
        f.i32_add()
        f.i32_store(0, align=2)

    return f


def build_fn_sha256_compress_x4() -> WasmFunc:
    """Compact 16-round-unrolled 4-way Wasm SIMD128 (i32x4) FIPS 180-4 SHA-256 compression.

    Compresses 4 independent SHA-256 lanes simultaneously from 16 pre-transposed big-endian v128
    message words at w_ptr[0..15] against 8 v128 state words at SHA256_H4_ADDR[0..7]. Uses
    v128.load32_splat from SHA256_K_ADDR, single-instruction v128.bitselect Ch, 2-instruction
    bitselect Maj, and 16-round unrolling (0 register shuffles, half the code size for L1i fit).
    """
    f = WasmFunc([I32], [])
    w_ptr = 0
    w = [f.alloc_local(V128) for _ in range(16)]
    st = [f.alloc_local(V128) for _ in range(8)]  # a, b, c, d, e, fl, g, h
    t1 = f.alloc_local(V128)
    t2 = f.alloc_local(V128)
    k_ptr = f.alloc_local(I32)

    def emit_rotr_v(loc: int, shift: int) -> None:
        f.get(loc); f.i32_const(shift); f.i32x4_shr_u()
        f.get(loc); f.i32_const(32 - shift); f.i32x4_shl()
        f.v128_or()

    # 1. Load 16 pre-transposed big-endian v128 message words into registers w[0..15]
    for idx in range(16):
        f.get(w_ptr)
        f.v128_load(idx * 16, align=4)
        f.set(w[idx])

    # 2. Load 8 v128 state words from SHA256_H4_ADDR into registers st[0..7]
    for idx in range(8):
        f.i32_const(SHA256_H4_ADDR + idx * 16)
        f.v128_load(0, align=4)
        f.set(st[idx])

    def emit_round_body(a, b, c, d, e, fl, g, h, wr, k_load_fn):
        # Break the e -> t1 -> e critical path!
        # (h + K + wr) has zero dependency on e; Ch(e, fl, g) takes 1 cycle while S1(e) takes 4 cycles,
        # so ((h + K + wr) + Ch) completes in parallel with S1(e), leaving only 1 final add on S1(e)!
        f.get(h)
        k_load_fn()
        f.i32x4_add()
        f.get(wr); f.i32x4_add()
        f.get(fl); f.get(g); f.get(e); f.v128_bitselect()
        f.i32x4_add()
        emit_rotr_v(e, 6)
        emit_rotr_v(e, 11); f.v128_xor()
        emit_rotr_v(e, 25); f.v128_xor()
        f.i32x4_add()
        f.set(t1)

        # t2 = S0(a) + bitselect(c, b, a ^ b)
        emit_rotr_v(a, 2)
        emit_rotr_v(a, 13); f.v128_xor()
        emit_rotr_v(a, 22); f.v128_xor()
        f.get(c); f.get(b); f.get(a); f.get(b); f.v128_xor(); f.v128_bitselect()
        f.i32x4_add()
        f.set(t2)

        f.get(d); f.get(t1); f.i32x4_add(); f.set(d)
        f.get(t1); f.get(t2); f.i32x4_add(); f.set(h)

    # 3a. Rounds 0..15 (no message schedule expansion)
    a, b, c, d, e, fl, g, h = st
    for r in range(16):
        emit_round_body(
            a, b, c, d, e, fl, g, h, w[r],
            lambda r=r: (f.i32_const(0), f.v128_load32_splat(SHA256_K_ADDR + r * 4, align=2)),
        )
        a, b, c, d, e, fl, g, h = h, a, b, c, d, e, fl, g

    # 3b. Rounds 16..63: 3 iterations x 16 unrolled rounds (16 % 8 == 0 => zero register copies!)
    f.i32_const(SHA256_K_ADDR + 64); f.set(k_ptr)
    f.loop()
    for r in range(16):
        wr = w[r]
        w_m15 = w[(r + 1) & 15]
        w_m7 = w[(r + 9) & 15]
        w_m2 = w[(r + 14) & 15]
        f.get(wr)
        emit_rotr_v(w_m15, 7)
        emit_rotr_v(w_m15, 18); f.v128_xor()
        f.get(w_m15); f.i32_const(3); f.i32x4_shr_u(); f.v128_xor()
        f.i32x4_add()
        f.get(w_m7); f.i32x4_add()
        emit_rotr_v(w_m2, 17)
        emit_rotr_v(w_m2, 19); f.v128_xor()
        f.get(w_m2); f.i32_const(10); f.i32x4_shr_u(); f.v128_xor()
        f.i32x4_add()
        f.set(wr)

        emit_round_body(
            a, b, c, d, e, fl, g, h, wr,
            lambda r=r: (f.get(k_ptr), f.v128_load32_splat(r * 4, align=2)),
        )
        a, b, c, d, e, fl, g, h = h, a, b, c, d, e, fl, g

    f.get(k_ptr); f.i32_const(64); f.i32_add(); f.tee(k_ptr)
    f.i32_const(SHA256_K_ADDR + 256); f.i32_lt_u()
    f.br_if(0)
    f.end()

    # 4. Accumulate back into SHA256_H4_ADDR[0..7]
    for idx, loc in enumerate([a, b, c, d, e, fl, g, h]):
        addr = SHA256_H4_ADDR + idx * 4 * 4
        f.i32_const(addr)
        f.i32_const(addr)
        f.v128_load(0, align=4)
        f.get(loc)
        f.i32x4_add()
        f.v128_store(0, align=4)

    return f


def build_fn_sha256_precompute_intra() -> WasmFunc:
    """Scalar intra-block midstate precomputer fn(blk_ptr: i32, skip_rounds: i32) -> void.

    Reads base state H[0..7] from SHA256_H_ADDR, splats it into SHA256_BASE4_ADDR[0..7],
    executes the first `skip_rounds` (0, 4, 8, or 12) invariant rounds over blk_ptr, and
    stores the splatted rotated state into SHA256_PRE4_ADDR[0..7] aligned to the symbolic
    rotation of sha256_compress_x8 at round `skip_rounds`.
    """
    f = WasmFunc([I32, I32], [])
    blk_ptr, skip_rounds = 0, 1
    a, b, c, d, e, fl, g, h = [f.alloc_local(I32) for _ in range(8)]
    r = f.alloc_local(I32)
    w = f.alloc_local(I32)
    t1 = f.alloc_local(I32)
    t2 = f.alloc_local(I32)
    tmp = f.alloc_local(I32)

    for idx, loc in enumerate([a, b, c, d, e, fl, g, h]):
        f.i32_const(SHA256_H_ADDR + idx * 4)
        f.i32_load(0, align=2)
        f.set(loc)
        f.i32_const(SHA256_BASE4_ADDR + idx * 16)
        f.get(loc); f.i32x4_splat()
        f.v128_store(0, align=4)

    f.i32_const(0); f.set(r)
    f.block()
    f.loop()
    f.get(r); f.get(skip_rounds); f.i32_ge_u(); f.br_if(1)
    # w = bswap32(load32(blk_ptr + r * 4))
    f.get(blk_ptr); f.get(r); f.i32_const(2); f.i32_shl(); f.i32_add()
    f.i32_load(0, align=0); f.tee(tmp)
    f.i32_const(8); f.i32_rotr(); f.i32_const(0xFF00FF00); f.i32_and()
    f.get(tmp); f.i32_const(8); f.i32_rotl(); f.i32_const(0x00FF00FF); f.i32_and()
    f.i32_or(); f.set(w)
    # t1 = h + S1(e) + Ch(e, fl, g) + K[r] + w
    f.get(h)
    f.get(e); f.i32_const(6); f.i32_rotr()
    f.get(e); f.i32_const(11); f.i32_rotr(); f.i32_xor()
    f.get(e); f.i32_const(25); f.i32_rotr(); f.i32_xor()
    f.i32_add()
    f.get(g); f.get(e); f.get(fl); f.get(g); f.i32_xor(); f.i32_and(); f.i32_xor()
    f.i32_add()
    f.get(r); f.i32_const(2); f.i32_shl(); f.i32_load(SHA256_K_ADDR, align=2)
    f.i32_add()
    f.get(w); f.i32_add(); f.set(t1)
    # t2 = S0(a) + Maj(a, b, c)
    f.get(a); f.i32_const(2); f.i32_rotr()
    f.get(a); f.i32_const(13); f.i32_rotr(); f.i32_xor()
    f.get(a); f.i32_const(22); f.i32_rotr(); f.i32_xor()
    f.get(a); f.get(b); f.i32_and()
    f.get(c); f.get(a); f.get(b); f.i32_or(); f.i32_and()
    f.i32_or(); f.i32_add(); f.set(t2)
    # Rotate scalar working variables
    f.get(g); f.set(h)
    f.get(fl); f.set(g)
    f.get(e); f.set(fl)
    f.get(d); f.get(t1); f.i32_add(); f.set(e)
    f.get(c); f.set(d)
    f.get(b); f.set(c)
    f.get(a); f.set(b)
    f.get(t1); f.get(t2); f.i32_add(); f.set(a)
    f.get(r); f.i32_const(1); f.i32_add(); f.set(r)
    f.br(0)
    f.end()
    f.end()

    f.get(skip_rounds); f.i32_const(4); f.i32_and()
    f.if_()
    for idx, loc in enumerate([e, fl, g, h, a, b, c, d]):
        f.i32_const(SHA256_PRE4_ADDR + idx * 16)
        f.get(loc); f.i32x4_splat()
        f.v128_store(0, align=4)
    f.else_()
    for idx, loc in enumerate([a, b, c, d, e, fl, g, h]):
        f.i32_const(SHA256_PRE4_ADDR + idx * 16)
        f.get(loc); f.i32x4_splat()
        f.v128_store(0, align=4)
    f.end()
    return f


def build_fn_sha256_compress_x8() -> WasmFunc:
    """Interleaved 8-way (2x v128 i32x4) Wasm SIMD128 FIPS 180-4 SHA-256 compression.

    fn(wa_ptr, wb_ptr, shared_init, skip_rounds, h0_only) -> void.
    Supports intra-block midstate skipping (skip_rounds in {0, 4, 8, 12}), shared-base
    zero-setup loading from SHA256_PRE4_ADDR/SHA256_BASE4_ADDR, and h0_only dead H[1..7] pruning.
    """
    f = WasmFunc([I32, I32, I32, I32, I32], [])
    wa_ptr, wb_ptr, shared_init, skip_rounds, h0_only = 0, 1, 2, 3, 4
    wa = [f.alloc_local(V128) for _ in range(16)]
    wb = [f.alloc_local(V128) for _ in range(16)]
    stA = [f.alloc_local(V128) for _ in range(8)]
    stB = [f.alloc_local(V128) for _ in range(8)]
    t1A = f.alloc_local(V128)
    t2A = f.alloc_local(V128)
    t1B = f.alloc_local(V128)
    t2B = f.alloc_local(V128)
    kv = f.alloc_local(V128)
    k_ptr = f.alloc_local(I32)

    def emit_rotr_v(loc: int, shift: int) -> None:
        f.get(loc); f.i32_const(shift); f.i32x4_shr_u()
        f.get(loc); f.i32_const(32 - shift); f.i32x4_shl()
        f.v128_or()

    for idx in range(16):
        f.get(wa_ptr); f.v128_load(idx * 16, align=4); f.set(wa[idx])
        f.get(wb_ptr); f.v128_load(idx * 16, align=4); f.set(wb[idx])

    f.get(shared_init)
    f.if_()
    for idx in range(8):
        f.i32_const(SHA256_PRE4_ADDR + idx * 16); f.v128_load(0, align=4)
        f.tee(stA[idx]); f.set(stB[idx])
    f.else_()
    for idx in range(8):
        f.i32_const(SHA256_H4_ADDR + idx * 16); f.v128_load(0, align=4); f.set(stA[idx])
        f.i32_const(SHA256_H4B_ADDR + idx * 16); f.v128_load(0, align=4); f.set(stB[idx])
    f.end()

    def emit_round_pair(
        a0, b0, c0, d0, e0, f0, g0, h0, w0,
        a1, b1, c1, d1, e1, f1, g1, h1, w1,
        k_load_fn,
    ):
        k_load_fn()
        f.set(kv)

        # Chain A: t1A = (((h0 + K) + w0) + Ch(e0,f0,g0)) + S1(e0)
        f.get(h0); f.get(kv); f.i32x4_add(); f.get(w0); f.i32x4_add()
        f.get(f0); f.get(g0); f.get(e0); f.v128_bitselect(); f.i32x4_add()
        emit_rotr_v(e0, 6)
        emit_rotr_v(e0, 11); f.v128_xor()
        emit_rotr_v(e0, 25); f.v128_xor()
        f.i32x4_add(); f.set(t1A)

        # Chain B: t1B = (((h1 + K) + w1) + Ch(e1,f1,g1)) + S1(e1)
        f.get(h1); f.get(kv); f.i32x4_add(); f.get(w1); f.i32x4_add()
        f.get(f1); f.get(g1); f.get(e1); f.v128_bitselect(); f.i32x4_add()
        emit_rotr_v(e1, 6)
        emit_rotr_v(e1, 11); f.v128_xor()
        emit_rotr_v(e1, 25); f.v128_xor()
        f.i32x4_add(); f.set(t1B)

        # Chain A: t2A = S0(a0) + Maj(a0,b0,c0)
        emit_rotr_v(a0, 2)
        emit_rotr_v(a0, 13); f.v128_xor()
        emit_rotr_v(a0, 22); f.v128_xor()
        f.get(c0); f.get(b0); f.get(a0); f.get(b0); f.v128_xor(); f.v128_bitselect()
        f.i32x4_add(); f.set(t2A)

        # Chain B: t2B = S0(a1) + Maj(a1,b1,c1)
        emit_rotr_v(a1, 2)
        emit_rotr_v(a1, 13); f.v128_xor()
        emit_rotr_v(a1, 22); f.v128_xor()
        f.get(c1); f.get(b1); f.get(a1); f.get(b1); f.v128_xor(); f.v128_bitselect()
        f.i32x4_add(); f.set(t2B)

        f.get(d0); f.get(t1A); f.i32x4_add(); f.set(d0)
        f.get(d1); f.get(t1B); f.i32x4_add(); f.set(d1)
        f.get(t1A); f.get(t2A); f.i32x4_add(); f.set(h0)
        f.get(t1B); f.get(t2B); f.i32x4_add(); f.set(h1)

    def emit_msg_upd(warr: list[int], r: int) -> None:
        wr = warr[r]
        w_m15 = warr[(r + 1) & 15]
        w_m7 = warr[(r + 9) & 15]
        w_m2 = warr[(r + 14) & 15]
        f.get(wr)
        emit_rotr_v(w_m15, 7)
        emit_rotr_v(w_m15, 18); f.v128_xor()
        f.get(w_m15); f.i32_const(3); f.i32x4_shr_u(); f.v128_xor()
        f.i32x4_add()
        f.get(w_m7); f.i32x4_add()
        emit_rotr_v(w_m2, 17)
        emit_rotr_v(w_m2, 19); f.v128_xor()
        f.get(w_m2); f.i32_const(10); f.i32x4_shr_u(); f.v128_xor()
        f.i32x4_add()
        f.set(wr)

    a0, b0, c0, d0, e0, f0, g0, h0 = stA
    a1, b1, c1, d1, e1, f1, g1, h1 = stB
    for group_start in (0, 4, 8, 12):
        if group_start < 12:
            f.get(skip_rounds); f.i32_const(group_start); f.i32_le_u()
            f.if_()
        for r in range(group_start, group_start + 4):
            emit_round_pair(
                a0, b0, c0, d0, e0, f0, g0, h0, wa[r],
                a1, b1, c1, d1, e1, f1, g1, h1, wb[r],
                lambda r=r: (f.i32_const(0), f.v128_load32_splat(SHA256_K_ADDR + r * 4, align=2)),
            )
            a0, b0, c0, d0, e0, f0, g0, h0 = h0, a0, b0, c0, d0, e0, f0, g0
            a1, b1, c1, d1, e1, f1, g1, h1 = h1, a1, b1, c1, d1, e1, f1, g1
        if group_start < 12:
            f.end()

    f.i32_const(SHA256_K_ADDR + 64); f.set(k_ptr)
    f.loop()
    for r in range(16):
        emit_msg_upd(wa, r)
        emit_msg_upd(wb, r)
        emit_round_pair(
            a0, b0, c0, d0, e0, f0, g0, h0, wa[r],
            a1, b1, c1, d1, e1, f1, g1, h1, wb[r],
            lambda r=r: (f.get(k_ptr), f.v128_load32_splat(r * 4, align=2)),
        )
        a0, b0, c0, d0, e0, f0, g0, h0 = h0, a0, b0, c0, d0, e0, f0, g0
        a1, b1, c1, d1, e1, f1, g1, h1 = h1, a1, b1, c1, d1, e1, f1, g1

    f.get(k_ptr); f.i32_const(64); f.i32_add(); f.tee(k_ptr)
    f.i32_const(SHA256_K_ADDR + 256); f.i32_lt_u()
    f.br_if(0)
    f.end()

    # Accumulate H[0] (always needed) and H[1..7] (skipped when h0_only != 0!)
    f.get(shared_init)
    f.if_()
    f.i32_const(SHA256_BASE4_ADDR); f.v128_load(0, align=4); f.set(kv)
    f.i32_const(SHA256_H4_ADDR); f.get(kv); f.get(a0); f.i32x4_add(); f.v128_store(0, align=4)
    f.i32_const(SHA256_H4B_ADDR); f.get(kv); f.get(a1); f.i32x4_add(); f.v128_store(0, align=4)
    f.get(h0_only); f.i32_eqz()
    f.if_()
    for idx, (loc0, loc1) in enumerate(zip([b0, c0, d0, e0, f0, g0, h0], [b1, c1, d1, e1, f1, g1, h1]), start=1):
        f.i32_const(SHA256_BASE4_ADDR + idx * 16); f.v128_load(0, align=4); f.set(kv)
        f.i32_const(SHA256_H4_ADDR + idx * 16); f.get(kv); f.get(loc0); f.i32x4_add(); f.v128_store(0, align=4)
        f.i32_const(SHA256_H4B_ADDR + idx * 16); f.get(kv); f.get(loc1); f.i32x4_add(); f.v128_store(0, align=4)
    f.end()
    f.else_()
    f.i32_const(SHA256_H4_ADDR); f.i32_const(SHA256_H4_ADDR); f.v128_load(0, align=4)
    f.get(a0); f.i32x4_add(); f.v128_store(0, align=4)
    f.i32_const(SHA256_H4B_ADDR); f.i32_const(SHA256_H4B_ADDR); f.v128_load(0, align=4)
    f.get(a1); f.i32x4_add(); f.v128_store(0, align=4)
    f.get(h0_only); f.i32_eqz()
    f.if_()
    for idx, loc in enumerate([b0, c0, d0, e0, f0, g0, h0], start=1):
        addr = SHA256_H4_ADDR + idx * 16
        f.i32_const(addr); f.i32_const(addr); f.v128_load(0, align=4)
        f.get(loc); f.i32x4_add(); f.v128_store(0, align=4)
    for idx, loc in enumerate([b1, c1, d1, e1, f1, g1, h1], start=1):
        addr = SHA256_H4B_ADDR + idx * 16
        f.i32_const(addr); f.i32_const(addr); f.v128_load(0, align=4)
        f.get(loc); f.i32x4_add(); f.v128_store(0, align=4)
    f.end()
    f.end()

    return f


def build_fn_sha256_pow_check_one(compress_idx: int) -> WasmFunc:
    """Internal helper fn(prefix_len, suffix_len, dlen, nonce, difficulty, has_midstate) -> i32 (1 if match else 0).

    Expects SHA256_BLK_ADDR[0..prefix_len) to already contain the static prefix and
    SHA256_MID_ADDR[0..31] to contain the precomputed block-0 midstate when has_midstate != 0.
    """
    f = WasmFunc([I32, I32, I32, I32, I32, I32], [I32])
    prefix_len, suffix_len, dlen, nonce, difficulty, has_midstate = 0, 1, 2, 3, 4, 5
    v = f.alloc_local(I32)
    j = f.alloc_local(I32)
    pos = f.alloc_local(I32)
    i = f.alloc_local(I32)
    padded_len = f.alloc_local(I32)
    bit_len = f.alloc_local(I32)
    h0 = f.alloc_local(I32)

    # Format fixed dlen decimal ASCII digits at SHA256_BLK_ADDR + prefix_len
    f.get(nonce); f.set(v)
    f.get(dlen); f.set(j)
    f.loop()
    f.get(j); f.i32_const(1); f.i32_sub(); f.tee(j)
    f.get(prefix_len); f.i32_add(); f.i32_const(SHA256_BLK_ADDR); f.i32_add()
    f.get(v); f.i32_const(10); f.i32_rem_u(); f.i32_const(48); f.i32_add()
    f.i32_store8(0)
    f.get(v); f.i32_const(10); f.i32_div_u(); f.set(v)
    f.get(j); f.br_if(0)
    f.end()

    f.get(prefix_len); f.get(dlen); f.i32_add(); f.set(pos)
    # Append suffix[0..suffix_len)
    f.i32_const(0); f.set(i)
    f.block()
    f.loop()
    f.get(i); f.get(suffix_len); f.i32_ge_u(); f.br_if(1)
    f.get(pos); f.i32_const(SHA256_BLK_ADDR); f.i32_add()
    f.get(i); f.i32_load8_u(POW_SUFFIX_ADDR)
    f.i32_store8(0)
    f.get(pos); f.i32_const(1); f.i32_add(); f.set(pos)
    f.get(i); f.i32_const(1); f.i32_add(); f.set(i)
    f.br(0)
    f.end()
    f.end()

    # SHA-256 padding on SHA256_BLK_ADDR[0..pos)
    f.get(pos); f.i32_const(SHA256_BLK_ADDR); f.i32_add()
    f.i32_const(0x80); f.i32_store8(0)
    f.get(pos); f.i32_const(55); f.i32_le_u()
    f.if_()
    f.i32_const(64); f.set(padded_len)
    f.else_()
    f.i32_const(128); f.set(padded_len)
    f.end()

    # Bulk zero pos+1 .. padded_len-4
    f.get(pos); f.i32_const(SHA256_BLK_ADDR + 1); f.i32_add()
    f.i32_const(0)
    f.get(padded_len); f.i32_const(5); f.i32_sub(); f.get(pos); f.i32_sub()
    f.memory_fill()

    f.get(pos); f.i32_const(3); f.i32_shl(); f.set(bit_len)
    for bidx, sh in enumerate([24, 16, 8, 0]):
        f.get(padded_len); f.i32_const(SHA256_BLK_ADDR - 4 + bidx); f.i32_add()
        f.get(bit_len)
        if sh:
            f.i32_const(sh); f.i32_shr_u()
        f.i32_store8(0)

    f.get(has_midstate)
    f.if_()
    for idx in range(8):
        f.i32_const(SHA256_H_ADDR + idx * 4)
        f.i32_const(SHA256_MID_ADDR + idx * 4); f.i32_load(0, align=2)
        f.i32_store(0, align=2)
    f.i32_const(SHA256_BLK_ADDR + 64)
    f.call(compress_idx)
    f.else_()
    emit_sha256_init_iv(f)
    f.i32_const(SHA256_BLK_ADDR)
    f.call(compress_idx)
    f.get(padded_len); f.i32_const(128); f.i32_eq()
    f.if_()
    f.i32_const(SHA256_BLK_ADDR + 64)
    f.call(compress_idx)
    f.end()
    f.end()

    f.i32_const(SHA256_H_ADDR); f.i32_load(0, align=2); f.set(h0)
    f.get(difficulty); f.i32_const(32); f.i32_le_u()
    f.if_()
    f.get(h0); f.i32_clz(); f.get(difficulty); f.i32_ge_u()
    f.if_()
    f.i32_const(1); f.ret()
    f.end()
    f.else_()
    f.get(h0); f.i32_eqz()
    f.if_()
    f.i32_const(SHA256_H_ADDR + 4); f.i32_load(0, align=2); f.i32_clz()
    f.get(difficulty); f.i32_const(32); f.i32_sub()
    f.i32_ge_u()
    f.if_()
    f.i32_const(1); f.ret()
    f.end()
    f.end()
    f.end()

    f.i32_const(0)
    return f


def emit_sha256_init_iv(f: WasmFunc) -> None:
    for idx, iv in enumerate(SHA256_IV):
        f.i32_const(SHA256_H_ADDR + idx * 4)
        f.i32_const(iv)
        f.i32_store(0, align=2)


def build_fn_sha256_once(compress_idx: int) -> WasmFunc:
    """fn(ptr: i32, len: i32, out_ptr: i32) -> void."""
    f = WasmFunc([I32, I32, I32], [])
    ptr, length, out_ptr = 0, 1, 2
    rem = f.alloc_local(I32)
    i = f.alloc_local(I32)
    padded_len = f.alloc_local(I32)
    val = f.alloc_local(I32)

    emit_sha256_init_iv(f)
    f.get(length)
    f.set(rem)

    # Full 64-byte blocks
    f.block()
    f.loop()
    f.get(rem)
    f.i32_const(64)
    f.i32_lt_u()
    f.br_if(1)
    f.get(ptr)
    f.call(compress_idx)
    f.get(ptr); f.i32_const(64); f.i32_add(); f.set(ptr)
    f.get(rem); f.i32_const(64); f.i32_sub(); f.set(rem)
    f.br(0)
    f.end()
    f.end()

    # Copy remaining rem bytes (< 64) to SHA256_BLK_ADDR
    f.i32_const(0)
    f.set(i)
    f.block()
    f.loop()
    f.get(i)
    f.get(rem)
    f.i32_ge_u()
    f.br_if(1)
    f.get(i); f.i32_const(SHA256_BLK_ADDR); f.i32_add()
    f.get(ptr); f.get(i); f.i32_add(); f.i32_load8_u(0)
    f.i32_store8(0)
    f.get(i); f.i32_const(1); f.i32_add(); f.set(i)
    f.br(0)
    f.end()
    f.end()

    # Append 0x80
    f.get(rem); f.i32_const(SHA256_BLK_ADDR); f.i32_add()
    f.i32_const(0x80)
    f.i32_store8(0)

    # padded_len = (rem <= 55) ? 64 : 128
    f.get(rem)
    f.i32_const(55)
    f.i32_le_u()
    f.if_()
    f.i32_const(64)
    f.set(padded_len)
    f.else_()
    f.i32_const(128)
    f.set(padded_len)
    f.end()

    # Zero bytes from rem + 1 up to padded_len - 8
    f.get(rem); f.i32_const(1); f.i32_add(); f.set(i)
    f.block()
    f.loop()
    f.get(i)
    f.get(padded_len); f.i32_const(8); f.i32_sub()
    f.i32_ge_u()
    f.br_if(1)
    f.get(i); f.i32_const(SHA256_BLK_ADDR); f.i32_add()
    f.i32_const(0)
    f.i32_store8(0)
    f.get(i); f.i32_const(1); f.i32_add(); f.set(i)
    f.br(0)
    f.end()
    f.end()

    # Write 64-bit big-endian bit length: hi = len >>> 29, lo = len << 3
    def store_be32(base_expr_loc: int, extra_off: int, val_loc: int) -> None:
        for bidx, sh in enumerate([24, 16, 8, 0]):
            f.get(base_expr_loc)
            f.i32_const(SHA256_BLK_ADDR + extra_off + bidx)
            f.i32_add()
            f.get(val_loc)
            if sh:
                f.i32_const(sh)
                f.i32_shr_u()
            f.i32_store8(0)

    f.get(length); f.i32_const(29); f.i32_shr_u(); f.set(val)
    store_be32(padded_len, -8, val)
    f.get(length); f.i32_const(3); f.i32_shl(); f.set(val)
    store_be32(padded_len, -4, val)

    f.i32_const(SHA256_BLK_ADDR)
    f.call(compress_idx)
    f.get(padded_len)
    f.i32_const(128)
    f.i32_eq()
    f.if_()
    f.i32_const(SHA256_BLK_ADDR + 64)
    f.call(compress_idx)
    f.end()

    # Serialize H[0..7] as big-endian 32 bytes to out_ptr
    for idx in range(8):
        f.i32_const(SHA256_H_ADDR + idx * 4)
        f.i32_load(0, align=2)
        f.set(val)
        for bidx, sh in enumerate([24, 16, 8, 0]):
            f.get(out_ptr)
            f.get(val)
            if sh:
                f.i32_const(sh)
                f.i32_shr_u()
            f.i32_store8(idx * 4 + bidx)

    return f


def build_fn_sha256_pow_batch(
    compress_idx: int,
    compress_x4_idx: int,
    compress_x8_idx: int,
    check_one_idx: int,
    precompute_intra_idx: int,
) -> WasmFunc:
    """fn(prefix_len, suffix_len, start_nonce, count, difficulty) -> i32 (-1 if none found).

    Processes 8 consecutive/decade-paired nonces simultaneously using 2x v128 interleaved Wasm
    SIMD128 sha256_compress_x8 (40 nonces per 5 calls, 100% lane utilization, zero decimal carries
    and zero divisions inside the inner loop), with 4-way SIMD128 + scalar tail fallback,
    precomputed block-0 midstate when prefix_len >= 64, and exact lowest-nonce parity across all
    difficulties and power-of-10 boundaries.
    """
    f = WasmFunc([I32, I32, I32, I32, I32], [I32])
    prefix_len, suffix_len, start_nonce, count, difficulty = 0, 1, 2, 3, 4
    nonce = f.alloc_local(I32)
    end_nonce = f.alloc_local(I32)
    pos = f.alloc_local(I32)
    i = f.alloc_local(I32)
    v = f.alloc_local(I32)
    dlen = f.alloc_local(I32)
    padded_len = f.alloc_local(I32)
    bit_len = f.alloc_local(I32)
    h0 = f.alloc_local(I32)
    has_midstate = f.alloc_local(I32)
    mid = [f.alloc_local(I32) for _ in range(8)]

    # SIMD128 locals
    next_pow10 = f.alloc_local(I32)
    seg_end = f.alloc_local(I32)
    w_start = f.alloc_local(I32)
    w_end = f.alloc_local(I32)
    last_word = f.alloc_local(I32)
    last_shift = f.alloc_local(I32)
    w_idx = f.alloc_local(I32)
    j = f.alloc_local(I32)
    tmp = f.alloc_local(I32)
    lane_base = f.alloc_local(I32)
    is_le31 = f.alloc_local(I32)
    is_le32 = f.alloc_local(I32)
    skip_r = f.alloc_local(I32)
    units = f.alloc_local(I32)
    carry = f.alloc_local(I32)

    mid_v = [f.alloc_local(V128) for _ in range(8)]
    iv_v = [f.alloc_local(V128) for _ in range(8)]
    thresh_v = f.alloc_local(V128)
    zero_v = f.alloc_local(V128)
    delta_v = f.alloc_local(V128)
    delta_4567_v = f.alloc_local(V128)
    delta_8989_v = f.alloc_local(V128)
    h0_v = f.alloc_local(V128)
    h0b_v = f.alloc_local(V128)
    vec_tmp = f.alloc_local(V128)
    vec_tmp2 = f.alloc_local(V128)

    def emit_load_be32_from(addr_emitter) -> None:
        addr_emitter()
        f.i32_load(0, align=0)
        f.tee(tmp)
        f.i32_const(8); f.i32_rotr()
        f.i32_const(0xFF00FF00); f.i32_and()
        f.get(tmp)
        f.i32_const(8); f.i32_rotl()
        f.i32_const(0x00FF00FF); f.i32_and()
        f.i32_or()

    def emit_format_fixed_dlen(val_emitter, dst_base_const: int) -> None:
        # Formats val as exactly dlen ASCII decimal digits at dst_base_const + prefix_len
        val_emitter()
        f.set(v)
        f.get(dlen); f.set(j)
        f.loop()
        f.get(j); f.i32_const(1); f.i32_sub(); f.tee(j)
        f.get(prefix_len); f.i32_add(); f.i32_const(dst_base_const); f.i32_add()
        f.get(v); f.i32_const(10); f.i32_rem_u(); f.i32_const(48); f.i32_add()
        f.i32_store8(0)
        f.get(v); f.i32_const(10); f.i32_div_u(); f.set(v)
        f.get(j)
        f.br_if(0)
        f.end()

    # Guard: prefix_len + 10 + suffix_len <= 119
    f.get(prefix_len); f.get(suffix_len); f.i32_add()
    f.i32_const(109)
    f.i32_gt_u()
    f.if_()
    f.i32_const(-1)
    f.ret()
    f.end()

    # Copy static prefix[0..prefix_len) to SHA256_BLK_ADDR ONCE outside the nonce loop
    f.i32_const(0); f.set(i)
    f.block()
    f.loop()
    f.get(i); f.get(prefix_len); f.i32_ge_u(); f.br_if(1)
    f.get(i); f.i32_const(SHA256_BLK_ADDR); f.i32_add()
    f.get(i); f.i32_load8_u(POW_PREFIX_ADDR)
    f.i32_store8(0)
    f.get(i); f.i32_const(1); f.i32_add(); f.set(i)
    f.br(0)
    f.end()
    f.end()

    # Precompute block-0 SHA-256 midstate once when prefix covers all 64 bytes of block 0
    f.get(prefix_len); f.i32_const(64); f.i32_ge_u(); f.tee(has_midstate)
    f.if_()
    emit_sha256_init_iv(f)
    f.i32_const(SHA256_BLK_ADDR)
    f.call(compress_idx)
    for idx in range(8):
        f.i32_const(SHA256_H_ADDR + idx * 4)
        f.i32_load(0, align=2)
        f.tee(mid[idx])
        f.i32x4_splat()
        f.set(mid_v[idx])
        f.i32_const(SHA256_MID_ADDR + idx * 4)
        f.get(mid[idx])
        f.i32_store(0, align=2)
    f.else_()
    for idx, iv in enumerate(SHA256_IV):
        f.i32_const(iv); f.i32x4_splat(); f.set(iv_v[idx])
    f.end()

    # Precompute SIMD difficulty screen vectors
    f.i32_const(0); f.i32x4_splat(); f.set(zero_v)
    f.get(difficulty); f.i32_const(32); f.i32_le_u(); f.set(is_le32)
    f.get(difficulty); f.i32_const(31); f.i32_le_u(); f.tee(is_le31)
    f.if_()
    f.i32_const(1)
    f.i32_const(32); f.get(difficulty); f.i32_sub()
    f.i32_shl()
    f.i32x4_splat()
    f.set(thresh_v)
    f.end()

    f.get(start_nonce); f.set(nonce)
    f.get(start_nonce); f.get(count); f.i32_add(); f.set(end_nonce)

    # Outer loop over constant-digit-length segments
    f.block()
    f.loop()
    f.get(nonce); f.get(end_nonce); f.i32_ge_u(); f.br_if(1)

    # Compute dlen and next_pow10 for current nonce (overflow-safe across full u32 range)
    f.get(nonce); f.i32_const(1_000_000_000); f.i32_ge_u()
    f.if_()
    f.i32_const(10); f.set(dlen)
    f.i32_const(-1); f.set(next_pow10)  # 0xFFFFFFFF
    f.else_()
    f.i32_const(1); f.set(dlen)
    f.i32_const(10); f.set(next_pow10)
    f.block()
    f.loop()
    f.get(nonce); f.get(next_pow10); f.i32_lt_u(); f.br_if(1)
    f.get(next_pow10); f.i32_const(10); f.i32_mul(); f.set(next_pow10)
    f.get(dlen); f.i32_const(1); f.i32_add(); f.set(dlen)
    f.br(0)
    f.end()
    f.end()
    f.end()

    # seg_end = min_u(end_nonce, next_pow10)
    f.get(end_nonce); f.get(next_pow10); f.i32_lt_u()
    f.if_()
    f.get(end_nonce); f.set(seg_end)
    f.else_()
    f.get(next_pow10); f.set(seg_end)
    f.end()

    # If at least 4 nonces remain in this constant-dlen segment, run 4-way SIMD128 loop!
    f.get(seg_end); f.get(nonce); f.i32_sub(); f.i32_const(4); f.i32_ge_u()
    f.if_()
    # One-time segment setup: build template padded block at SHA256_BLK_ADDR
    f.get(prefix_len); f.get(dlen); f.i32_add(); f.set(pos)
    # Write placeholder '0' digits at [prefix_len..pos)
    f.get(prefix_len); f.set(i)
    f.block()
    f.loop()
    f.get(i); f.get(pos); f.i32_ge_u(); f.br_if(1)
    f.get(i); f.i32_const(SHA256_BLK_ADDR); f.i32_add()
    f.i32_const(48); f.i32_store8(0)
    f.get(i); f.i32_const(1); f.i32_add(); f.set(i)
    f.br(0)
    f.end()
    f.end()
    # Append suffix[0..suffix_len)
    f.i32_const(0); f.set(i)
    f.block()
    f.loop()
    f.get(i); f.get(suffix_len); f.i32_ge_u(); f.br_if(1)
    f.get(pos); f.i32_const(SHA256_BLK_ADDR); f.i32_add()
    f.get(i); f.i32_load8_u(POW_SUFFIX_ADDR)
    f.i32_store8(0)
    f.get(pos); f.i32_const(1); f.i32_add(); f.set(pos)
    f.get(i); f.i32_const(1); f.i32_add(); f.set(i)
    f.br(0)
    f.end()
    f.end()
    # Append 0x80 + zeros + BE32 bit_len
    f.get(pos); f.i32_const(SHA256_BLK_ADDR); f.i32_add()
    f.i32_const(0x80); f.i32_store8(0)
    f.get(pos); f.i32_const(55); f.i32_le_u()
    f.if_()
    f.i32_const(64); f.set(padded_len)
    f.else_()
    f.i32_const(128); f.set(padded_len)
    f.end()
    f.get(pos); f.i32_const(1); f.i32_add(); f.set(i)
    f.block()
    f.loop()
    f.get(i); f.get(padded_len); f.i32_const(4); f.i32_sub(); f.i32_ge_u(); f.br_if(1)
    f.get(i); f.i32_const(SHA256_BLK_ADDR); f.i32_add()
    f.i32_const(0); f.i32_store8(0)
    f.get(i); f.i32_const(1); f.i32_add(); f.set(i)
    f.br(0)
    f.end()
    f.end()
    f.get(pos); f.i32_const(3); f.i32_shl(); f.set(bit_len)
    for bidx, sh in enumerate([24, 16, 8, 0]):
        f.get(padded_len); f.i32_const(SHA256_BLK_ADDR - 4 + bidx); f.i32_add()
        f.get(bit_len)
        if sh:
            f.i32_const(sh); f.i32_shr_u()
        f.i32_store8(0)

    # Copy template block to all 4 lane buffers POW_BLK4_ADDR + lane*128 (using 16B v128 copies)
    f.i32_const(0); f.set(i)
    f.block()
    f.loop()
    f.get(i); f.get(padded_len); f.i32_ge_u(); f.br_if(1)
    f.get(i); f.i32_const(SHA256_BLK_ADDR); f.i32_add(); f.v128_load(0, align=4); f.set(vec_tmp)
    for lane in range(4):
        f.get(i); f.i32_const(POW_BLK4_ADDR + lane * 128); f.i32_add()
        f.get(vec_tmp); f.v128_store(0, align=4)
    f.get(i); f.i32_const(16); f.i32_add(); f.set(i)
    f.br(0)
    f.end()
    f.end()

    # Splat all constant template big-endian words into SHA256_W4_BLK0/BLK1 AND W4B_BLK0/BLK1 once for this dlen
    # (BLK1 starts at BLK0 + 256 so word index w_idx in [0..31] maps to BLK0 + (w_idx << 4))
    f.get(has_midstate)
    f.if_()
    f.i32_const(16); f.set(w_idx)
    f.else_()
    f.i32_const(0); f.set(w_idx)
    f.end()
    f.block()
    f.loop()
    f.get(w_idx); f.get(padded_len); f.i32_const(2); f.i32_shr_u(); f.i32_ge_u(); f.br_if(1)
    emit_load_be32_from(lambda: (f.get(w_idx), f.i32_const(2), f.i32_shl(), f.i32_const(SHA256_BLK_ADDR), f.i32_add()))
    f.i32x4_splat()
    f.set(vec_tmp)
    f.get(w_idx); f.i32_const(4); f.i32_shl(); f.i32_const(SHA256_W4_BLK0_ADDR); f.i32_add()
    f.get(vec_tmp); f.v128_store(0, align=4)
    f.get(w_idx); f.i32_const(4); f.i32_shl(); f.i32_const(SHA256_W4B_BLK0_ADDR); f.i32_add()
    f.get(vec_tmp); f.v128_store(0, align=4)
    f.get(w_idx); f.i32_const(1); f.i32_add(); f.set(w_idx)
    f.br(0)
    f.end()
    f.end()

    # Precompute word range [w_start..w_end] touched by the dlen nonce digits and fast-path delta vectors
    f.get(prefix_len); f.i32_const(2); f.i32_shr_u(); f.set(w_start)
    f.get(prefix_len); f.get(dlen); f.i32_add(); f.i32_const(1); f.i32_sub(); f.tee(tmp)
    f.i32_const(2); f.i32_shr_u(); f.tee(w_end); f.set(last_word)
    f.i32_const(3); f.get(tmp); f.i32_const(3); f.i32_and(); f.i32_sub()
    f.i32_const(3); f.i32_shl(); f.set(last_shift)
    f.v128_const_i32x4(0, 1, 2, 3)
    f.get(last_shift); f.i32x4_shl()
    f.set(delta_v)
    f.v128_const_i32x4(4, 5, 6, 7)
    f.get(last_shift); f.i32x4_shl()
    f.set(delta_4567_v)
    f.v128_const_i32x4(8, 9, 8, 9)
    f.get(last_shift); f.i32x4_shl()
    f.set(delta_8989_v)

    def emit_call_check_one(nonce_emitter) -> None:
        f.get(prefix_len); f.get(suffix_len); f.get(dlen)
        nonce_emitter()
        f.get(difficulty); f.get(has_midstate)
        f.call(check_one_idx)

    def emit_copy_inc_tens(src_base: int, dst_base: int) -> None:
        # Copies dlen>=2 ASCII digits from src_base+prefix_len to dst_base+prefix_len adding +10 (units stays '0')
        f.get(prefix_len); f.get(dlen); f.i32_add(); f.i32_const(1); f.i32_sub()
        f.i32_const(48); f.i32_store8(dst_base)
        f.get(dlen); f.i32_const(1); f.i32_sub(); f.set(j)
        f.i32_const(1); f.set(carry)
        f.loop()
        f.get(j); f.i32_const(1); f.i32_sub(); f.tee(j)
        f.get(prefix_len); f.i32_add(); f.tee(tmp)
        f.i32_load8_u(src_base)
        f.get(carry); f.i32_add(); f.tee(v)
        f.i32_const(57); f.i32_gt_u()
        f.if_()
        f.get(v); f.i32_const(10); f.i32_sub(); f.set(v)
        f.i32_const(1); f.set(carry)
        f.else_()
        f.i32_const(0); f.set(carry)
        f.end()
        f.get(tmp); f.get(v); f.i32_store8(dst_base)
        f.get(j)
        f.br_if(0)
        f.end()

    def emit_run_compress_x8_and_screen() -> None:
        f.get(has_midstate)
        f.if_()
        f.i32_const(SHA256_W4_BLK1_ADDR); f.i32_const(SHA256_W4B_BLK1_ADDR)
        f.i32_const(1); f.get(skip_r); f.get(is_le32)
        f.call(compress_x8_idx)
        f.else_()
        f.get(padded_len); f.i32_const(128); f.i32_eq()
        f.if_()
        f.i32_const(SHA256_W4_BLK0_ADDR); f.i32_const(SHA256_W4B_BLK0_ADDR)
        f.i32_const(1); f.get(skip_r); f.i32_const(0)
        f.call(compress_x8_idx)
        f.i32_const(SHA256_W4_BLK1_ADDR); f.i32_const(SHA256_W4B_BLK1_ADDR)
        f.i32_const(0); f.i32_const(0); f.get(is_le32)
        f.call(compress_x8_idx)
        f.else_()
        f.i32_const(SHA256_W4_BLK0_ADDR); f.i32_const(SHA256_W4B_BLK0_ADDR)
        f.i32_const(1); f.get(skip_r); f.get(is_le32)
        f.call(compress_x8_idx)
        f.end()
        f.end()
        # 8-lane SIMD screen on H0 of Chain A and Chain B -> pushes i32 (any_true)
        f.i32_const(SHA256_H4_ADDR); f.v128_load(0, align=4); f.set(h0_v)
        f.i32_const(SHA256_H4B_ADDR); f.v128_load(0, align=4); f.set(h0b_v)
        f.get(is_le31)
        f.if_()
        f.get(h0_v); f.get(thresh_v); f.i32x4_lt_u()
        f.get(h0b_v); f.get(thresh_v); f.i32x4_lt_u()
        f.v128_or(); f.set(vec_tmp)
        f.else_()
        f.get(h0_v); f.get(zero_v); f.i32x4_eq()
        f.get(h0b_v); f.get(zero_v); f.i32x4_eq()
        f.v128_or(); f.set(vec_tmp)
        f.end()
        f.get(vec_tmp); f.v128_any_true()

    def emit_verify_x8_lanes(offsets_a: tuple[int, int, int, int], offsets_b: tuple[int, int, int, int]) -> None:
        for h_vec, h_addr, offsets in (
            (h0_v, SHA256_H4_ADDR, offsets_a),
            (h0b_v, SHA256_H4B_ADDR, offsets_b),
        ):
            for lane, off in enumerate(offsets):
                f.get(h_vec); f.i32x4_extract_lane(lane); f.set(h0)
                f.get(difficulty); f.i32_const(32); f.i32_le_u()
                f.if_()
                f.get(h0); f.i32_clz(); f.get(difficulty); f.i32_ge_u()
                f.if_()
                f.get(nonce)
                if off:
                    f.i32_const(off); f.i32_add()
                f.ret()
                f.end()
                f.else_()
                f.get(h0); f.i32_eqz()
                f.if_()
                f.i32_const(h_addr + 16 + lane * 4); f.i32_load(0, align=2); f.i32_clz()
                f.get(difficulty); f.i32_const(32); f.i32_sub()
                f.i32_ge_u()
                f.if_()
                f.get(nonce)
                if off:
                    f.i32_const(off); f.i32_add()
                f.ret()
                f.end()
                f.end()
                f.end()

    # 8-way (2x v128) decade-paired fast path: 40 nonces per 5 compress_x8 calls (100% SIMD utilization!)
    f.get(seg_end); f.get(nonce); f.i32_sub(); f.i32_const(49); f.i32_ge_u()
    f.if_()
    # Precompute intra-block midstate across invariant prefix words ONCE for this segment!
    f.get(has_midstate)
    f.if_()
    for idx in range(8):
        f.i32_const(SHA256_H_ADDR + idx * 4); f.get(mid[idx]); f.i32_store(0, align=2)
    f.get(w_start); f.i32_const(16); f.i32_sub(); f.i32_const(-4); f.i32_and(); f.tee(skip_r)
    f.i32_const(12); f.i32_gt_u()
    f.if_()
    f.i32_const(12); f.set(skip_r)
    f.end()
    f.i32_const(SHA256_BLK_ADDR + 64); f.get(skip_r)
    f.call(precompute_intra_idx)
    f.else_()
    emit_sha256_init_iv(f)
    f.get(w_start); f.i32_const(-4); f.i32_and(); f.tee(skip_r)
    f.i32_const(12); f.i32_gt_u()
    f.if_()
    f.i32_const(12); f.set(skip_r)
    f.end()
    f.i32_const(SHA256_BLK_ADDR); f.get(skip_r)
    f.call(precompute_intra_idx)
    f.end()
    # Align nonce to multiple of 10 (at most 9 scalar checks once per power-of-10 segment)
    f.block()
    f.loop()
    f.get(nonce); f.i32_const(10); f.i32_rem_u(); f.i32_eqz(); f.br_if(1)
    emit_call_check_one(lambda: f.get(nonce))
    f.if_()
    f.get(nonce); f.ret()
    f.end()
    f.get(nonce); f.i32_const(1); f.i32_add(); f.set(nonce)
    f.br(0)
    f.end()
    f.end()

    # Format initial aligned base (nonce % 10 == 0, dlen >= 2) into POW_BLK4_ADDR slot 0
    emit_format_fixed_dlen(lambda: f.get(nonce), POW_BLK4_ADDR)

    f.block()
    f.loop()
    f.get(seg_end); f.get(nonce); f.i32_sub(); f.i32_const(40); f.i32_lt_u(); f.br_if(1)

    # Populate slots 1, 2, 3 with base+10, base+20, base+30 (zero divisions!)
    emit_copy_inc_tens(POW_BLK4_ADDR + 0 * 128, POW_BLK4_ADDR + 1 * 128)
    emit_copy_inc_tens(POW_BLK4_ADDR + 1 * 128, POW_BLK4_ADDR + 2 * 128)
    emit_copy_inc_tens(POW_BLK4_ADDR + 2 * 128, POW_BLK4_ADDR + 3 * 128)

    # Steps 1..4: For each decade d in 0..3, run 8-way on [base+d*10+0..3] (A) & [base+d*10+4..7] (B)
    for dec in range(4):
        slot_base = POW_BLK4_ADDR + dec * 128
        f.get(w_start); f.set(w_idx)
        f.block()
        f.loop()
        f.get(w_idx); f.get(w_end); f.i32_gt_u(); f.br_if(1)
        emit_load_be32_from(lambda sb=slot_base: (f.get(w_idx), f.i32_const(2), f.i32_shl(), f.i32_const(sb), f.i32_add()))
        f.i32x4_splat()
        f.tee(vec_tmp)
        f.set(vec_tmp2)
        f.get(w_idx); f.get(last_word); f.i32_eq()
        f.if_()
        f.get(vec_tmp); f.get(delta_v); f.i32x4_add(); f.set(vec_tmp)
        f.get(vec_tmp2); f.get(delta_4567_v); f.i32x4_add(); f.set(vec_tmp2)
        f.end()
        f.get(w_idx); f.i32_const(4); f.i32_shl(); f.i32_const(SHA256_W4_BLK0_ADDR); f.i32_add()
        f.get(vec_tmp); f.v128_store(0, align=4)
        f.get(w_idx); f.i32_const(4); f.i32_shl(); f.i32_const(SHA256_W4B_BLK0_ADDR); f.i32_add()
        f.get(vec_tmp2); f.v128_store(0, align=4)
        f.get(w_idx); f.i32_const(1); f.i32_add(); f.set(w_idx)
        f.br(0)
        f.end()
        f.end()

        emit_run_compress_x8_and_screen()
        f.if_()
        # Rare match: check any earlier untested decade tails (+8,+9) in strict ascending order first!
        for prev_dec in range(dec):
            for tail_off in (prev_dec * 10 + 8, prev_dec * 10 + 9):
                emit_call_check_one(lambda toff=tail_off: (f.get(nonce), f.i32_const(toff), f.i32_add()))
                f.if_()
                f.get(nonce); f.i32_const(tail_off); f.i32_add(); f.ret()
                f.end()
        base_off = dec * 10
        emit_verify_x8_lanes(
            (base_off + 0, base_off + 1, base_off + 2, base_off + 3),
            (base_off + 4, base_off + 5, base_off + 6, base_off + 7),
        )
        f.end()

    # Step 5: Test all 8 decade tails simultaneously: A=[+8,+9,+18,+19], B=[+28,+29,+38,+39]
    f.get(w_start); f.set(w_idx)
    f.block()
    f.loop()
    f.get(w_idx); f.get(w_end); f.i32_gt_u(); f.br_if(1)
    f.get(w_idx); f.i32_const(2); f.i32_shl(); f.set(lane_base)
    # Build Chain A = [w(slot0), w(slot0), w(slot1), w(slot1)]
    emit_load_be32_from(lambda: (f.get(lane_base), f.i32_const(POW_BLK4_ADDR + 0 * 128), f.i32_add()))
    f.i32x4_splat()
    emit_load_be32_from(lambda: (f.get(lane_base), f.i32_const(POW_BLK4_ADDR + 1 * 128), f.i32_add()))
    f.tee(tmp)
    f.i32x4_replace_lane(2)
    f.get(tmp)
    f.i32x4_replace_lane(3)
    f.set(vec_tmp)
    # Build Chain B = [w(slot2), w(slot2), w(slot3), w(slot3)]
    emit_load_be32_from(lambda: (f.get(lane_base), f.i32_const(POW_BLK4_ADDR + 2 * 128), f.i32_add()))
    f.i32x4_splat()
    emit_load_be32_from(lambda: (f.get(lane_base), f.i32_const(POW_BLK4_ADDR + 3 * 128), f.i32_add()))
    f.tee(tmp)
    f.i32x4_replace_lane(2)
    f.get(tmp)
    f.i32x4_replace_lane(3)
    f.set(vec_tmp2)

    f.get(w_idx); f.get(last_word); f.i32_eq()
    f.if_()
    f.get(vec_tmp); f.get(delta_8989_v); f.i32x4_add(); f.set(vec_tmp)
    f.get(vec_tmp2); f.get(delta_8989_v); f.i32x4_add(); f.set(vec_tmp2)
    f.end()

    f.get(w_idx); f.i32_const(4); f.i32_shl(); f.i32_const(SHA256_W4_BLK0_ADDR); f.i32_add()
    f.get(vec_tmp); f.v128_store(0, align=4)
    f.get(w_idx); f.i32_const(4); f.i32_shl(); f.i32_const(SHA256_W4B_BLK0_ADDR); f.i32_add()
    f.get(vec_tmp2); f.v128_store(0, align=4)
    f.get(w_idx); f.i32_const(1); f.i32_add(); f.set(w_idx)
    f.br(0)
    f.end()
    f.end()

    emit_run_compress_x8_and_screen()
    f.if_()
    # All +0..7, +10..17, +20..27, +30..37 already proved non-matching; check tails in strict ascending order!
    emit_verify_x8_lanes((8, 9, 18, 19), (28, 29, 38, 39))
    f.end()

    f.get(nonce); f.i32_const(40); f.i32_add(); f.set(nonce)
    f.get(seg_end); f.get(nonce); f.i32_sub(); f.i32_const(40); f.i32_ge_u()
    f.if_()
    emit_copy_inc_tens(POW_BLK4_ADDR + 3 * 128, POW_BLK4_ADDR + 0 * 128)
    f.end()
    f.br(0)
    f.end()  # 40-nonce 8-way loop
    f.end()  # 40-nonce 8-way block
    f.end()  # if seg_rem >= 49

    # Format initial lane-0 decimal digits ONCE before 4-way SIMD loop (handles 4..48 remaining nonces!)
    f.get(seg_end); f.get(nonce); f.i32_sub(); f.i32_const(4); f.i32_ge_u()
    f.if_()
    emit_format_fixed_dlen(lambda: f.get(nonce), POW_BLK4_ADDR)
    f.get(nonce); f.i32_const(10); f.i32_rem_u(); f.set(units)

    def emit_copy_inc1_digits(src_base: int, dst_base: int) -> None:
        # Copies dlen ASCII digits from src_base+prefix_len to dst_base+prefix_len while adding +1 (0 divisions!)
        f.get(dlen); f.set(j)
        f.i32_const(1); f.set(carry)
        f.loop()
        f.get(j); f.i32_const(1); f.i32_sub(); f.tee(j)
        f.get(prefix_len); f.i32_add(); f.tee(tmp)
        f.i32_load8_u(src_base)
        f.get(carry); f.i32_add(); f.tee(v)
        f.i32_const(57); f.i32_gt_u()
        f.if_()
        f.get(v); f.i32_const(10); f.i32_sub(); f.set(v)
        f.i32_const(1); f.set(carry)
        f.else_()
        f.i32_const(0); f.set(carry)
        f.end()
        f.get(tmp); f.get(v); f.i32_store8(dst_base)
        f.get(j)
        f.br_if(0)
        f.end()

    # Inner 4-way SIMD PoW loop while (seg_end - nonce) >= 4
    f.block()
    f.loop()
    f.get(seg_end); f.get(nonce); f.i32_sub(); f.i32_const(4); f.i32_lt_u(); f.br_if(1)

    f.get(units); f.i32_const(6); f.i32_le_u()
    f.if_()
    # Fast path (70% of batches): lane 0 already has exact digits; only units digit differs by (+0,+1,+2,+3)!
    f.get(w_start); f.set(w_idx)
    f.block()
    f.loop()
    f.get(w_idx); f.get(w_end); f.i32_gt_u(); f.br_if(1)
    f.get(w_idx); f.i32_const(4); f.i32_shl(); f.i32_const(SHA256_W4_BLK0_ADDR); f.i32_add()
    emit_load_be32_from(lambda: (f.get(w_idx), f.i32_const(2), f.i32_shl(), f.i32_const(POW_BLK4_ADDR), f.i32_add()))
    f.i32x4_splat()
    f.set(vec_tmp)
    f.get(w_idx); f.get(last_word); f.i32_eq()
    f.if_()
    f.get(vec_tmp); f.get(delta_v); f.i32x4_add(); f.set(vec_tmp)
    f.end()
    f.get(vec_tmp)
    f.v128_store(0, align=4)
    f.get(w_idx); f.i32_const(1); f.i32_add(); f.set(w_idx)
    f.br(0)
    f.end()
    f.end()
    f.else_()
    # Carry path (30% of batches): ripple +1 BCD digits lane0->lane1->lane2->lane3 (zero divisions!)
    emit_copy_inc1_digits(POW_BLK4_ADDR + 0 * 128, POW_BLK4_ADDR + 1 * 128)
    emit_copy_inc1_digits(POW_BLK4_ADDR + 1 * 128, POW_BLK4_ADDR + 2 * 128)
    emit_copy_inc1_digits(POW_BLK4_ADDR + 2 * 128, POW_BLK4_ADDR + 3 * 128)
    f.get(w_start); f.set(w_idx)
    f.block()
    f.loop()
    f.get(w_idx); f.get(w_end); f.i32_gt_u(); f.br_if(1)
    f.get(w_idx); f.i32_const(2); f.i32_shl(); f.set(lane_base)
    emit_load_be32_from(lambda: (f.get(lane_base), f.i32_const(POW_BLK4_ADDR), f.i32_add()))
    f.i32x4_splat()
    for lane in (1, 2, 3):
        emit_load_be32_from(lambda l=lane: (f.get(lane_base), f.i32_const(POW_BLK4_ADDR + l * 128), f.i32_add()))
        f.i32x4_replace_lane(lane)
    f.set(vec_tmp)
    f.get(w_idx); f.i32_const(4); f.i32_shl(); f.i32_const(SHA256_W4_BLK0_ADDR); f.i32_add()
    f.get(vec_tmp); f.v128_store(0, align=4)
    f.get(w_idx); f.i32_const(1); f.i32_add(); f.set(w_idx)
    f.br(0)
    f.end()
    f.end()
    f.end()

    # Compress 4 lanes simultaneously (from precomputed midstate or IV)
    f.get(has_midstate)
    f.if_()
    for idx in range(8):
        f.i32_const(SHA256_H4_ADDR + idx * 16)
        f.get(mid_v[idx])
        f.v128_store(0, align=4)
    f.i32_const(SHA256_W4_BLK1_ADDR)
    f.call(compress_x4_idx)
    f.else_()
    for idx in range(8):
        f.i32_const(SHA256_H4_ADDR + idx * 16)
        f.get(iv_v[idx])
        f.v128_store(0, align=4)
    f.i32_const(SHA256_W4_BLK0_ADDR)
    f.call(compress_x4_idx)
    f.get(padded_len); f.i32_const(128); f.i32_eq()
    f.if_()
    f.i32_const(SHA256_W4_BLK1_ADDR)
    f.call(compress_x4_idx)
    f.end()
    f.end()

    # 2-instruction SIMD screen across all 4 lanes on H[0]
    f.i32_const(SHA256_H4_ADDR); f.v128_load(0, align=4); f.set(h0_v)
    f.get(is_le31)
    f.if_()
    f.get(h0_v); f.get(thresh_v); f.i32x4_lt_u(); f.set(vec_tmp)
    f.else_()
    f.get(h0_v); f.get(zero_v); f.i32x4_eq(); f.set(vec_tmp)
    f.end()
    f.get(vec_tmp); f.v128_any_true()
    f.if_()
    # Rare match: verify lanes 0, 1, 2, 3 in strict ascending order
    for lane in range(4):
        f.get(h0_v); f.i32x4_extract_lane(lane); f.set(h0)
        f.get(difficulty); f.i32_const(32); f.i32_le_u()
        f.if_()
        f.get(h0); f.i32_clz(); f.get(difficulty); f.i32_ge_u()
        f.if_()
        f.get(nonce)
        if lane:
            f.i32_const(lane); f.i32_add()
        f.ret()
        f.end()
        f.else_()
        f.get(h0); f.i32_eqz()
        f.if_()
        f.i32_const(SHA256_H4_ADDR + 16 + lane * 4); f.i32_load(0, align=2); f.i32_clz()
        f.get(difficulty); f.i32_const(32); f.i32_sub()
        f.i32_ge_u()
        f.if_()
        f.get(nonce)
        if lane:
            f.i32_const(lane); f.i32_add()
        f.ret()
        f.end()
        f.end()
        f.end()
    f.end()  # if any_true

    # Advance nonce += 4 and ripple BCD +4 in-place on POW_BLK4_ADDR lane 0 (zero divisions!)
    f.get(nonce); f.i32_const(4); f.i32_add(); f.set(nonce)
    f.get(units); f.i32_const(4); f.i32_add(); f.tee(units)
    f.i32_const(10); f.i32_lt_u()
    f.if_()
    # Fast case (60%): no carry out of units digit!
    f.get(prefix_len); f.get(dlen); f.i32_add(); f.i32_const(1); f.i32_sub(); f.tee(tmp)
    f.get(tmp); f.i32_load8_u(POW_BLK4_ADDR); f.i32_const(4); f.i32_add()
    f.i32_store8(POW_BLK4_ADDR)
    f.else_()
    # Carry out of units digit: units -= 10, store new units byte, propagate +1 leftward
    f.get(units); f.i32_const(10); f.i32_sub(); f.set(units)
    f.get(dlen); f.i32_const(1); f.i32_sub(); f.set(j)
    f.get(prefix_len); f.get(j); f.i32_add()
    f.get(units); f.i32_const(48); f.i32_add()
    f.i32_store8(POW_BLK4_ADDR)
    f.block()
    f.loop()
    f.get(j); f.i32_eqz(); f.br_if(1)
    f.get(j); f.i32_const(1); f.i32_sub(); f.tee(j)
    f.get(prefix_len); f.i32_add(); f.tee(tmp)
    f.i32_load8_u(POW_BLK4_ADDR); f.i32_const(1); f.i32_add(); f.tee(v)
    f.i32_const(57); f.i32_le_u()
    f.if_()
    f.get(tmp); f.get(v); f.i32_store8(POW_BLK4_ADDR)
    f.br(2)  # carry absorbed; exit loop+block!
    f.end()
    f.get(tmp); f.i32_const(48); f.i32_store8(POW_BLK4_ADDR)
    f.br(0)
    f.end()
    f.end()
    f.end()
    f.br(0)
    f.end()  # inner SIMD loop
    f.end()  # inner SIMD block
    f.end()  # if >= 4 remaining before 4-way loop
    f.end()  # if >= 4 in segment

    # Scalar tail for remaining 0..3 nonces in [nonce, seg_end)
    f.block()
    f.loop()
    f.get(nonce); f.get(seg_end); f.i32_ge_u(); f.br_if(1)

    # Format decimal ASCII nonce at SHA256_BLK_ADDR + prefix_len
    emit_format_fixed_dlen(lambda: f.get(nonce), SHA256_BLK_ADDR)
    f.get(prefix_len); f.get(dlen); f.i32_add(); f.set(pos)

    # Append suffix[0..suffix_len)
    f.i32_const(0); f.set(i)
    f.block()
    f.loop()
    f.get(i); f.get(suffix_len); f.i32_ge_u(); f.br_if(1)
    f.get(pos); f.i32_const(SHA256_BLK_ADDR); f.i32_add()
    f.get(i); f.i32_load8_u(POW_SUFFIX_ADDR)
    f.i32_store8(0)
    f.get(pos); f.i32_const(1); f.i32_add(); f.set(pos)
    f.get(i); f.i32_const(1); f.i32_add(); f.set(i)
    f.br(0)
    f.end()
    f.end()

    # SHA-256 padding on SHA256_BLK_ADDR[0..pos) (pos <= 119 guaranteed)
    f.get(pos); f.i32_const(SHA256_BLK_ADDR); f.i32_add()
    f.i32_const(0x80)
    f.i32_store8(0)

    f.get(pos); f.i32_const(55); f.i32_le_u()
    f.if_()
    f.i32_const(64); f.set(padded_len)
    f.else_()
    f.i32_const(128); f.set(padded_len)
    f.end()

    # Zero pos+1 .. padded_len-4
    f.get(pos); f.i32_const(1); f.i32_add(); f.set(i)
    f.block()
    f.loop()
    f.get(i); f.get(padded_len); f.i32_const(4); f.i32_sub(); f.i32_ge_u(); f.br_if(1)
    f.get(i); f.i32_const(SHA256_BLK_ADDR); f.i32_add()
    f.i32_const(0)
    f.i32_store8(0)
    f.get(i); f.i32_const(1); f.i32_add(); f.set(i)
    f.br(0)
    f.end()
    f.end()

    # Write big-endian low 32 bits of bit_len = pos << 3 at padded_len - 4..padded_len - 1
    f.get(pos); f.i32_const(3); f.i32_shl(); f.set(bit_len)
    for bidx, sh in enumerate([24, 16, 8, 0]):
        f.get(padded_len); f.i32_const(SHA256_BLK_ADDR - 4 + bidx); f.i32_add()
        f.get(bit_len)
        if sh:
            f.i32_const(sh); f.i32_shr_u()
        f.i32_store8(0)

    # Compress block 1 from precomputed midstate (when prefix_len >= 64) or full block 0 (+ block 1)
    f.get(has_midstate)
    f.if_()
    for idx in range(8):
        f.i32_const(SHA256_H_ADDR + idx * 4)
        f.get(mid[idx])
        f.i32_store(0, align=2)
    f.i32_const(SHA256_BLK_ADDR + 64)
    f.call(compress_idx)
    f.else_()
    emit_sha256_init_iv(f)
    f.i32_const(SHA256_BLK_ADDR)
    f.call(compress_idx)
    f.get(padded_len); f.i32_const(128); f.i32_eq()
    f.if_()
    f.i32_const(SHA256_BLK_ADDR + 64)
    f.call(compress_idx)
    f.end()
    f.end()

    # Fast hardware clz leading-zero-bits check on H[0] (and H[1] if difficulty > 32)
    f.i32_const(SHA256_H_ADDR); f.i32_load(0, align=2); f.set(h0)
    f.get(difficulty); f.i32_const(32); f.i32_le_u()
    f.if_()
    f.get(h0); f.i32_clz(); f.get(difficulty); f.i32_ge_u()
    f.if_()
    f.get(nonce); f.ret()
    f.end()
    f.else_()
    f.get(h0); f.i32_eqz()
    f.if_()
    f.i32_const(SHA256_H_ADDR + 4); f.i32_load(0, align=2); f.i32_clz()
    f.get(difficulty); f.i32_const(32); f.i32_sub()
    f.i32_ge_u()
    f.if_()
    f.get(nonce); f.ret()
    f.end()
    f.end()
    f.end()

    f.get(nonce); f.i32_const(1); f.i32_add(); f.set(nonce)
    f.br(0)
    f.end()  # scalar tail loop
    f.end()  # scalar tail block

    f.br(0)
    f.end()  # outer segment loop
    f.end()  # outer segment block

    f.i32_const(-1)
    return f


def build_fn_fspk_bsearch_u32() -> WasmFunc:
    """Internal helper fn(base: i32, count: i32, stride: i32, target: i32, low: i32) -> i32.
    Uses L1-cache-local exponential galloping when low > 0 (monotonic sorted posting lookups),
    falling back to classic binary search over the narrowed bracket or full table when low == 0."""
    f = WasmFunc([I32, I32, I32, I32, I32], [I32])
    base, count, stride, target, low = 0, 1, 2, 3, 4
    high = f.alloc_local(I32)
    mid = f.alloc_local(I32)
    val = f.alloc_local(I32)
    step = f.alloc_local(I32)
    probe = f.alloc_local(I32)

    f.get(count); f.i32_const(1); f.i32_sub(); f.set(high)

    # Exponential galloping fast path for monotonic posting lookups (low > 0)
    f.get(low); f.i32_const(0); f.i32_gt_s()
    f.get(low); f.get(high); f.i32_le_s()
    f.i32_and()
    f.if_()
    f.get(base); f.get(low); f.get(stride); f.i32_mul(); f.i32_add(); f.i32_load(0, align=0); f.set(val)
    f.get(val); f.get(target); f.i32_eq()
    f.if_()
    f.get(low); f.ret()
    f.end()
    f.get(val); f.get(target); f.i32_gt_u()
    f.if_()
    f.i32_const(-1); f.ret()
    f.end()
    f.i32_const(1); f.set(step)
    f.block()
    f.loop()
    f.get(low); f.get(step); f.i32_add(); f.tee(probe)
    f.get(high); f.i32_gt_s()
    f.if_()
    f.get(low); f.i32_const(1); f.i32_add(); f.set(low)
    f.br(2)
    f.end()
    f.get(base); f.get(probe); f.get(stride); f.i32_mul(); f.i32_add(); f.i32_load(0, align=0); f.set(val)
    f.get(val); f.get(target); f.i32_eq()
    f.if_()
    f.get(probe); f.ret()
    f.end()
    f.get(val); f.get(target); f.i32_lt_u()
    f.if_()
    f.get(probe); f.set(low)
    f.get(step); f.i32_const(1); f.i32_shl(); f.set(step)
    f.br(1)
    f.else_()
    f.get(low); f.i32_const(1); f.i32_add(); f.set(low)
    f.get(probe); f.i32_const(1); f.i32_sub(); f.set(high)
    f.br(2)
    f.end()
    f.end()
    f.end()
    f.end()

    f.block()
    f.loop()
    f.get(low); f.get(high); f.i32_gt_s(); f.br_if(1)
    f.get(low); f.get(high); f.i32_add(); f.i32_const(1); f.i32_shr_u(); f.set(mid)
    f.get(base); f.get(mid); f.get(stride); f.i32_mul(); f.i32_add(); f.i32_load(0, align=0); f.set(val)
    f.get(val); f.get(target); f.i32_eq()
    f.if_()
    f.get(mid); f.ret()
    f.end()
    f.get(val); f.get(target); f.i32_lt_u()
    f.if_()
    f.get(mid); f.i32_const(1); f.i32_add(); f.set(low)
    f.else_()
    f.get(mid); f.i32_const(1); f.i32_sub(); f.set(high)
    f.end()
    f.br(0)
    f.end()
    f.end()

    f.i32_const(-1)
    return f


def emit_read_vint(
    f: WasmFunc,
    pos: int,
    end: int,
    out: int,
    tmp_b: int,
    tmp_i: int,
    tmp_shift: int,
) -> None:
    """Inline canonical LEB128 u32 varint decoder with 1-byte fast path; returns -1 on error."""
    f.get(pos); f.get(end); f.i32_ge_u()
    f.if_()
    f.i32_const(-1); f.ret()
    f.end()
    f.get(pos); f.i32_load8_u(0); f.set(tmp_b)
    f.get(pos); f.i32_const(1); f.i32_add(); f.set(pos)
    f.get(tmp_b); f.i32_const(128); f.i32_lt_u()
    f.if_()
    f.get(tmp_b); f.set(out)
    f.else_()
    f.get(tmp_b); f.i32_const(127); f.i32_and(); f.set(out)
    f.i32_const(1); f.set(tmp_i)
    f.i32_const(7); f.set(tmp_shift)
    f.block()
    f.loop()
    f.get(pos); f.get(end); f.i32_ge_u()
    f.if_()
    f.i32_const(-1); f.ret()
    f.end()
    f.get(pos); f.i32_load8_u(0); f.set(tmp_b)
    f.get(pos); f.i32_const(1); f.i32_add(); f.set(pos)
    f.get(tmp_i); f.i32_const(4); f.i32_eq()
    f.if_()
    f.get(tmp_b); f.i32_const(16); f.i32_ge_u()
    f.if_()
    f.i32_const(-1); f.ret()
    f.end()
    f.end()
    f.get(out)
    f.get(tmp_b); f.i32_const(127); f.i32_and(); f.get(tmp_shift); f.i32_shl()
    f.i32_or(); f.set(out)
    f.get(tmp_b); f.i32_const(128); f.i32_lt_u()
    f.if_()
    f.get(tmp_b); f.i32_eqz()
    f.if_()
    f.i32_const(-1); f.ret()
    f.end()
    f.br(2)  # exit block (0=if, 1=loop, 2=block)
    f.end()
    f.get(tmp_i); f.i32_const(1); f.i32_add(); f.tee(tmp_i)
    f.i32_const(5); f.i32_ge_u()
    f.if_()
    f.i32_const(-1); f.ret()
    f.end()
    f.get(tmp_shift); f.i32_const(7); f.i32_add(); f.set(tmp_shift)
    f.br(0)
    f.end()  # loop
    f.end()  # block
    f.end()  # else


def emit_skip_vints(f: WasmFunc, pos: int, end: int, count: int, tmp_b: int, tmp_i: int) -> None:
    """Inline canonical LEB128 u32 varint skipper with 1-byte fast path; returns -1 on error."""
    f.block()
    f.loop()
    f.get(count); f.i32_eqz(); f.br_if(1)
    f.get(pos); f.get(end); f.i32_ge_u()
    f.if_()
    f.i32_const(-1); f.ret()
    f.end()
    f.get(pos); f.i32_load8_u(0); f.set(tmp_b)
    f.get(pos); f.i32_const(1); f.i32_add(); f.set(pos)
    f.get(tmp_b); f.i32_const(128); f.i32_ge_u()
    f.if_()
    f.i32_const(1); f.set(tmp_i)
    f.block()
    f.loop()
    f.get(pos); f.get(end); f.i32_ge_u()
    f.if_()
    f.i32_const(-1); f.ret()
    f.end()
    f.get(pos); f.i32_load8_u(0); f.set(tmp_b)
    f.get(pos); f.i32_const(1); f.i32_add(); f.set(pos)
    f.get(tmp_i); f.i32_const(4); f.i32_eq()
    f.if_()
    f.get(tmp_b); f.i32_const(16); f.i32_ge_u()
    f.if_()
    f.i32_const(-1); f.ret()
    f.end()
    f.end()
    f.get(tmp_b); f.i32_const(128); f.i32_lt_u()
    f.if_()
    f.get(tmp_b); f.i32_eqz()
    f.if_()
    f.i32_const(-1); f.ret()
    f.end()
    f.br(2)  # exit mb block
    f.end()
    f.get(tmp_i); f.i32_const(1); f.i32_add(); f.tee(tmp_i)
    f.i32_const(5); f.i32_ge_u()
    f.if_()
    f.i32_const(-1); f.ret()
    f.end()
    f.br(0)
    f.end()  # mb loop
    f.end()  # mb block
    f.end()  # if >= 128
    f.get(count); f.i32_const(1); f.i32_sub(); f.set(count)
    f.br(0)
    f.end()  # skip loop
    f.end()  # skip block


def emit_fspk_header_load(
    f: WasmFunc,
    shard_ptr: int,
    shard_len: int,
    term_count: int,
    doc_count: int,
    term_at: int,
    doc_at: int,
    posting_at: int,
    posting_len: int,
) -> None:
    """Read and bounds-check FSPK v4 shard header; returns -1 on invalid layout."""
    f.get(shard_len); f.i32_const(72); f.i32_lt_u()
    f.if_()
    f.i32_const(-1); f.ret()
    f.end()
    f.get(shard_ptr); f.i32_load(16, align=2); f.set(term_count)
    f.get(shard_ptr); f.i32_load(20, align=2); f.set(doc_count)
    f.get(shard_ptr); f.i32_load(36, align=2); f.set(term_at)
    f.get(shard_ptr); f.i32_load(40, align=2); f.set(doc_at)
    f.get(shard_ptr); f.i32_load(60, align=2); f.set(posting_at)
    f.get(shard_ptr); f.i32_load(64, align=2); f.set(posting_len)

    # Overflow-safe bounds checks
    f.get(doc_count); f.i32_const(65536); f.i32_gt_u()
    f.get(term_count); f.i32_const(0x01000000); f.i32_gt_u()
    f.i32_or()
    f.get(posting_at); f.get(shard_len); f.i32_gt_u()
    f.i32_or()
    f.get(term_at); f.get(shard_len); f.i32_gt_u()
    f.i32_or()
    f.get(doc_at); f.get(shard_len); f.i32_gt_u()
    f.i32_or()
    f.if_()
    f.i32_const(-1); f.ret()
    f.end()

    f.get(posting_len); f.get(shard_len); f.get(posting_at); f.i32_sub(); f.i32_gt_u()
    f.get(term_count); f.i32_const(24); f.i32_mul(); f.get(shard_len); f.get(term_at); f.i32_sub(); f.i32_gt_u()
    f.i32_or()
    f.get(doc_count); f.i32_const(76); f.i32_mul(); f.get(shard_len); f.get(doc_at); f.i32_sub(); f.i32_gt_u()
    f.i32_or()
    f.if_()
    f.i32_const(-1); f.ret()
    f.end()


def build_fn_fspk_score_page(bsearch_idx: int) -> WasmFunc:
    """fn(shard_ptr, shard_len, hashes_ptr, hash_count, scores_ptr, out_rows_ptr,
          phrase_slots_ptr, phrase_width, spans_ptr) -> i32 (matched_count or -1)."""
    f = WasmFunc([I32, I32, I32, I32, I32, I32, I32, I32, I32], [I32])
    shard_ptr, shard_len, hashes_ptr, hash_count = 0, 1, 2, 3
    scores_ptr, out_rows_ptr, phrase_slots_ptr, phrase_width, spans_ptr = 4, 5, 6, 7, 8

    term_count = f.alloc_local(I32)
    doc_count = f.alloc_local(I32)
    term_at = f.alloc_local(I32)
    doc_at = f.alloc_local(I32)
    posting_at = f.alloc_local(I32)
    posting_len = f.alloc_local(I32)
    i = f.alloc_local(I32)
    h_idx = f.alloc_local(I32)
    t_idx = f.alloc_local(I32)
    t_addr = f.alloc_local(I32)
    rel_off = f.alloc_local(I32)
    t_len = f.alloc_local(I32)
    slot = f.alloc_local(I32)
    pos = f.alloc_local(I32)
    p_end = f.alloc_local(I32)
    p_count = f.alloc_local(I32)
    doc_id = f.alloc_local(I32)
    row_hint = f.alloc_local(I32)
    row = f.alloc_local(I32)
    t_b = f.alloc_local(I32)
    m_b = f.alloc_local(I32)
    b_b = f.alloc_local(I32)
    positions = f.alloc_local(I32)
    pos_start = f.alloc_local(I32)
    skip_cnt = f.alloc_local(I32)
    matched_count = f.alloc_local(I32)
    score_addr = f.alloc_local(I32)
    span_addr = f.alloc_local(I32)
    tmp_b = f.alloc_local(I32)
    tmp_i = f.alloc_local(I32)
    tmp_shift = f.alloc_local(I32)
    delta = f.alloc_local(I32)

    inv_avg_09 = f.alloc_local(F64)
    idf_22 = f.alloc_local(F64)
    prev_score = f.alloc_local(F64)
    freq = f.alloc_local(F64)

    emit_fspk_header_load(f, shard_ptr, shard_len, term_count, doc_count, term_at, doc_at, posting_at, posting_len)

    f.get(doc_count); f.i32_eqz()
    f.get(term_count); f.i32_eqz(); f.i32_or()
    f.get(hash_count); f.i32_eqz(); f.i32_or()
    f.if_()
    f.i32_const(0); f.ret()
    f.end()

    # Hoist 0.9 / avg out of the inner posting loop (eliminates 1 f64.div + 2 f64.mul per posting!)
    f.f64_const(0.9)
    f.get(shard_ptr); f.f32_load(68, align=2); f.f64_promote_f32()
    f.f64_div(); f.set(inv_avg_09)

    # Zero scores[0..doc_count-1] via bulk memory.fill
    f.get(scores_ptr)
    f.i32_const(0)
    f.get(doc_count); f.i32_const(3); f.i32_shl()
    f.memory_fill()

    # Zero phrase spans if phrase_width > 0 via bulk memory.fill
    f.get(phrase_width); f.i32_const(0); f.i32_gt_s()
    f.if_()
    f.get(spans_ptr)
    f.i32_const(0)
    f.get(doc_count); f.get(phrase_width); f.i32_mul(); f.i32_const(3); f.i32_shl()
    f.memory_fill()
    f.end()

    # Main term loop
    f.i32_const(0); f.set(h_idx)
    f.block()
    f.loop()
    f.get(h_idx); f.get(hash_count); f.i32_ge_u(); f.br_if(1)

    f.get(shard_ptr); f.get(term_at); f.i32_add()
    f.get(term_count)
    f.i32_const(24)
    f.get(hashes_ptr); f.get(h_idx); f.i32_const(2); f.i32_shl(); f.i32_add(); f.i32_load(0, align=2)
    f.i32_const(0)
    f.call(bsearch_idx)
    f.tee(t_idx)
    f.i32_const(0); f.i32_ge_s()
    f.if_()
    f.get(shard_ptr); f.get(term_at); f.i32_add()
    f.get(t_idx); f.i32_const(24); f.i32_mul(); f.i32_add(); f.set(t_addr)

    f.get(t_addr); f.f32_load(4, align=2); f.f64_promote_f32(); f.f64_const(2.2); f.f64_mul(); f.set(idf_22)
    f.get(t_addr); f.i32_load(8, align=2); f.set(rel_off)
    f.get(t_addr); f.i32_load(12, align=2); f.set(t_len)

    # Bounds check rel_off and t_len within posting_len
    f.get(rel_off); f.get(posting_len); f.i32_gt_u()
    f.if_()
    f.i32_const(-1); f.ret()
    f.end()
    f.get(t_len); f.get(posting_len); f.get(rel_off); f.i32_sub(); f.i32_gt_u()
    f.if_()
    f.i32_const(-1); f.ret()
    f.end()

    # Phrase slot if phrase_width > 0 and positionFlag == 1
    f.i32_const(-1); f.set(slot)
    f.get(phrase_width); f.i32_const(0); f.i32_gt_s()
    f.get(t_addr); f.i32_load(16, align=2); f.i32_const(1); f.i32_eq()
    f.i32_and()
    f.if_()
    f.get(phrase_slots_ptr); f.get(h_idx); f.i32_const(2); f.i32_shl(); f.i32_add(); f.i32_load(0, align=2); f.set(slot)
    f.end()

    f.get(shard_ptr); f.get(posting_at); f.i32_add(); f.get(rel_off); f.i32_add(); f.set(pos)
    f.get(pos); f.get(t_len); f.i32_add(); f.set(p_end)

    emit_read_vint(f, pos, p_end, p_count, tmp_b, tmp_i, tmp_shift)

    f.i32_const(0); f.set(doc_id)
    f.i32_const(0); f.set(row_hint)
    f.i32_const(0); f.set(i)
    f.block()
    f.loop()
    f.get(i); f.get(p_count); f.i32_ge_u(); f.br_if(1)

    emit_read_vint(f, pos, p_end, delta, tmp_b, tmp_i, tmp_shift)
    f.get(doc_id); f.get(delta); f.i32_add(); f.set(doc_id)

    f.get(shard_ptr); f.get(doc_at); f.i32_add()
    f.get(doc_count)
    f.i32_const(76)
    f.get(doc_id)
    f.get(row_hint)
    f.call(bsearch_idx)
    f.tee(row)
    f.i32_const(0); f.i32_lt_s()
    f.if_()
    f.i32_const(-1); f.ret()
    f.end()
    f.get(row); f.i32_const(1); f.i32_add(); f.set(row_hint)

    # Read 3 quantized TF bytes
    f.get(p_end); f.get(pos); f.i32_sub(); f.i32_const(3); f.i32_lt_u()
    f.if_()
    f.i32_const(-1); f.ret()
    f.end()
    f.get(pos); f.i32_load8_u(0); f.set(t_b)
    f.get(pos); f.i32_load8_u(1); f.set(m_b)
    f.get(pos); f.i32_load8_u(2); f.set(b_b)
    f.get(pos); f.i32_const(3); f.i32_add(); f.set(pos)

    f.get(t_b); f.i32_const(18); f.i32_ge_u()
    f.get(m_b); f.i32_const(18); f.i32_ge_u(); f.i32_or()
    f.get(b_b); f.i32_const(18); f.i32_ge_u(); f.i32_or()
    f.if_()
    f.i32_const(-1); f.ret()
    f.end()

    emit_read_vint(f, pos, p_end, positions, tmp_b, tmp_i, tmp_shift)
    f.get(pos); f.get(shard_ptr); f.i32_sub(); f.set(pos_start)

    f.get(positions); f.i32_const(0); f.i32_gt_u()
    f.if_()
    f.get(positions); f.i32_const(0x10000000); f.i32_gt_u()
    f.if_()
    f.i32_const(-1); f.ret()
    f.end()
    f.get(positions); f.i32_const(3); f.i32_mul(); f.tee(skip_cnt)
    f.get(p_end); f.get(pos); f.i32_sub(); f.i32_gt_u()
    f.if_()
    f.i32_const(-1); f.ret()
    f.end()
    emit_skip_vints(f, pos, p_end, skip_cnt, tmp_b, tmp_i)
    f.get(slot); f.i32_const(0); f.i32_ge_s()
    f.if_()
    # span_addr = spans_ptr + ((row * phrase_width + slot) * 2) * 4
    f.get(spans_ptr)
    f.get(row); f.get(phrase_width); f.i32_mul(); f.get(slot); f.i32_add()
    f.i32_const(3); f.i32_shl()
    f.i32_add(); f.set(span_addr)
    f.get(span_addr); f.get(pos_start); f.i32_store(0, align=2)
    f.get(span_addr); f.get(pos); f.get(shard_ptr); f.i32_sub(); f.i32_store(4, align=2)
    f.end()
    f.end()

    # score_addr = scores_ptr + row * 8
    f.get(scores_ptr); f.get(row); f.i32_const(3); f.i32_shl(); f.i32_add(); f.set(score_addr)
    f.get(score_addr); f.f64_load(0, align=3); f.tee(prev_score)
    f.f64_const(0.0); f.f64_eq()
    f.if_()
    f.get(out_rows_ptr); f.get(matched_count); f.i32_const(2); f.i32_shl(); f.i32_add()
    f.get(row); f.i32_store(0, align=2)
    f.get(matched_count); f.i32_const(1); f.i32_add(); f.set(matched_count)
    f.end()

    # freq = tf[t_b] * 2.5 + tf[m_b] * 0.9 + tf[b_b]
    f.get(t_b); f.i32_load8_u(FSPK_TF_ADDR); f.f64_convert_i32_u(); f.f64_const(2.5); f.f64_mul()
    f.get(m_b); f.i32_load8_u(FSPK_TF_ADDR); f.f64_convert_i32_u(); f.f64_const(0.9); f.f64_mul()
    f.f64_add()
    f.get(b_b); f.i32_load8_u(FSPK_TF_ADDR); f.f64_convert_i32_u()
    f.f64_add()
    f.set(freq)

    # scores[row] = prev_score + (idf_22 * freq) / (freq + 0.3 + docLength * inv_avg_09)
    f.get(score_addr)
    f.get(prev_score)
    f.get(idf_22)
    f.get(freq)
    f.f64_mul()
    f.get(freq)
    f.f64_const(0.3)
    f.f64_add()
    f.get(shard_ptr); f.get(doc_at); f.i32_add()
    f.get(row); f.i32_const(76); f.i32_mul(); f.i32_add()
    f.i32_load(20, align=2); f.f64_convert_i32_u()
    f.get(inv_avg_09)
    f.f64_mul()
    f.f64_add()
    f.f64_div()
    f.f64_add()
    f.f64_store(0, align=3)

    f.get(i); f.i32_const(1); f.i32_add(); f.set(i)
    f.br(0)
    f.end()  # posting loop
    f.end()  # posting block
    f.end()  # if term found

    f.get(h_idx); f.i32_const(1); f.i32_add(); f.set(h_idx)
    f.br(0)
    f.end()  # term loop
    f.end()  # term block

    f.get(matched_count)
    return f


def build_fn_fspk_extract_postings(bsearch_idx: int) -> WasmFunc:
    """fn(shard_ptr, shard_len, hashes_ptr, hash_count, out_table_ptr, out_cand_rows_ptr, seen_ptr) -> i32."""
    f = WasmFunc([I32, I32, I32, I32, I32, I32, I32], [I32])
    shard_ptr, shard_len, hashes_ptr, hash_count = 0, 1, 2, 3
    out_table_ptr, out_cand_rows_ptr, seen_ptr = 4, 5, 6

    term_count = f.alloc_local(I32)
    doc_count = f.alloc_local(I32)
    term_at = f.alloc_local(I32)
    doc_at = f.alloc_local(I32)
    posting_at = f.alloc_local(I32)
    posting_len = f.alloc_local(I32)
    i = f.alloc_local(I32)
    h_idx = f.alloc_local(I32)
    t_idx = f.alloc_local(I32)
    t_addr = f.alloc_local(I32)
    rel_off = f.alloc_local(I32)
    t_len = f.alloc_local(I32)
    pos = f.alloc_local(I32)
    p_end = f.alloc_local(I32)
    p_count = f.alloc_local(I32)
    doc_id = f.alloc_local(I32)
    row_hint = f.alloc_local(I32)
    row = f.alloc_local(I32)
    t_b = f.alloc_local(I32)
    m_b = f.alloc_local(I32)
    b_b = f.alloc_local(I32)
    positions = f.alloc_local(I32)
    pos_start = f.alloc_local(I32)
    skip_cnt = f.alloc_local(I32)
    cand_count = f.alloc_local(I32)
    row_table_base = f.alloc_local(I32)
    entry_addr = f.alloc_local(I32)
    tmp_b = f.alloc_local(I32)
    tmp_i = f.alloc_local(I32)
    tmp_shift = f.alloc_local(I32)
    delta = f.alloc_local(I32)

    emit_fspk_header_load(f, shard_ptr, shard_len, term_count, doc_count, term_at, doc_at, posting_at, posting_len)

    f.get(doc_count); f.i32_eqz()
    f.get(hash_count); f.i32_eqz(); f.i32_or()
    f.if_()
    f.i32_const(0); f.ret()
    f.end()

    # Zero seen[0..doc_count-1] via bulk memory.fill
    f.get(seen_ptr)
    f.i32_const(0)
    f.get(doc_count)
    f.memory_fill()

    # Zero out_table_ptr[0..hash_count*doc_count*12) via bulk memory.fill
    f.get(out_table_ptr)
    f.i32_const(0)
    f.get(hash_count); f.get(doc_count); f.i32_mul(); f.i32_const(12); f.i32_mul()
    f.memory_fill()

    # A shard with no terms still exposes a clean presence table to the caller.
    f.get(term_count); f.i32_eqz()
    f.if_()
    f.i32_const(0); f.ret()
    f.end()

    # Main term loop
    f.i32_const(0); f.set(h_idx)
    f.block()
    f.loop()
    f.get(h_idx); f.get(hash_count); f.i32_ge_u(); f.br_if(1)

    f.get(shard_ptr); f.get(term_at); f.i32_add()
    f.get(term_count)
    f.i32_const(24)
    f.get(hashes_ptr); f.get(h_idx); f.i32_const(2); f.i32_shl(); f.i32_add(); f.i32_load(0, align=2)
    f.i32_const(0)
    f.call(bsearch_idx)
    f.tee(t_idx)
    f.i32_const(0); f.i32_ge_s()
    f.if_()
    f.get(shard_ptr); f.get(term_at); f.i32_add()
    f.get(t_idx); f.i32_const(24); f.i32_mul(); f.i32_add(); f.set(t_addr)

    f.get(t_addr); f.i32_load(8, align=2); f.set(rel_off)
    f.get(t_addr); f.i32_load(12, align=2); f.set(t_len)

    f.get(rel_off); f.get(posting_len); f.i32_gt_u()
    f.if_()
    f.i32_const(-1); f.ret()
    f.end()
    f.get(t_len); f.get(posting_len); f.get(rel_off); f.i32_sub(); f.i32_gt_u()
    f.if_()
    f.i32_const(-1); f.ret()
    f.end()

    f.get(shard_ptr); f.get(posting_at); f.i32_add(); f.get(rel_off); f.i32_add(); f.set(pos)
    f.get(pos); f.get(t_len); f.i32_add(); f.set(p_end)

    emit_read_vint(f, pos, p_end, p_count, tmp_b, tmp_i, tmp_shift)

    # row_table_base = out_table_ptr + h_idx * doc_count * 12
    f.get(out_table_ptr)
    f.get(h_idx); f.get(doc_count); f.i32_mul(); f.i32_const(12); f.i32_mul()
    f.i32_add(); f.set(row_table_base)

    f.i32_const(0); f.set(doc_id)
    f.i32_const(0); f.set(row_hint)
    f.i32_const(0); f.set(i)
    f.block()
    f.loop()
    f.get(i); f.get(p_count); f.i32_ge_u(); f.br_if(1)

    emit_read_vint(f, pos, p_end, delta, tmp_b, tmp_i, tmp_shift)
    f.get(doc_id); f.get(delta); f.i32_add(); f.set(doc_id)

    f.get(shard_ptr); f.get(doc_at); f.i32_add()
    f.get(doc_count)
    f.i32_const(76)
    f.get(doc_id)
    f.get(row_hint)
    f.call(bsearch_idx)
    f.tee(row)
    f.i32_const(0); f.i32_lt_s()
    f.if_()
    f.i32_const(-1); f.ret()
    f.end()
    f.get(row); f.i32_const(1); f.i32_add(); f.set(row_hint)

    f.get(p_end); f.get(pos); f.i32_sub(); f.i32_const(3); f.i32_lt_u()
    f.if_()
    f.i32_const(-1); f.ret()
    f.end()
    f.get(pos); f.i32_load8_u(0); f.set(t_b)
    f.get(pos); f.i32_load8_u(1); f.set(m_b)
    f.get(pos); f.i32_load8_u(2); f.set(b_b)
    f.get(pos); f.i32_const(3); f.i32_add(); f.set(pos)

    f.get(t_b); f.i32_const(18); f.i32_ge_u()
    f.get(m_b); f.i32_const(18); f.i32_ge_u(); f.i32_or()
    f.get(b_b); f.i32_const(18); f.i32_ge_u(); f.i32_or()
    f.if_()
    f.i32_const(-1); f.ret()
    f.end()

    emit_read_vint(f, pos, p_end, positions, tmp_b, tmp_i, tmp_shift)
    f.get(pos); f.get(shard_ptr); f.i32_sub(); f.set(pos_start)

    f.get(positions); f.i32_const(0); f.i32_gt_u()
    f.if_()
    f.get(positions); f.i32_const(0x10000000); f.i32_gt_u()
    f.if_()
    f.i32_const(-1); f.ret()
    f.end()
    f.get(positions); f.i32_const(3); f.i32_mul(); f.tee(skip_cnt)
    f.get(p_end); f.get(pos); f.i32_sub(); f.i32_gt_u()
    f.if_()
    f.i32_const(-1); f.ret()
    f.end()
    emit_skip_vints(f, pos, p_end, skip_cnt, tmp_b, tmp_i)
    f.end()

    # entry_addr = row_table_base + row * 12
    f.get(row_table_base); f.get(row); f.i32_const(12); f.i32_mul(); f.i32_add(); f.set(entry_addr)
    # packed = tf[t_b] | (tf[m_b] << 8) | (tf[b_b] << 16) | 0x01000000
    f.get(entry_addr)
    f.get(t_b); f.i32_load8_u(FSPK_TF_ADDR)
    f.get(m_b); f.i32_load8_u(FSPK_TF_ADDR); f.i32_const(8); f.i32_shl(); f.i32_or()
    f.get(b_b); f.i32_load8_u(FSPK_TF_ADDR); f.i32_const(16); f.i32_shl(); f.i32_or()
    f.i32_const(0x01000000); f.i32_or()
    f.i32_store(0, align=2)
    f.get(entry_addr); f.get(pos_start); f.i32_store(4, align=2)
    f.get(entry_addr); f.get(pos); f.get(shard_ptr); f.i32_sub(); f.i32_store(8, align=2)

    # Record deduplicated candidate row
    f.get(seen_ptr); f.get(row); f.i32_add(); f.i32_load8_u(0); f.i32_eqz()
    f.if_()
    f.get(seen_ptr); f.get(row); f.i32_add(); f.i32_const(1); f.i32_store8(0)
    f.get(out_cand_rows_ptr); f.get(cand_count); f.i32_const(2); f.i32_shl(); f.i32_add()
    f.get(row); f.i32_store(0, align=2)
    f.get(cand_count); f.i32_const(1); f.i32_add(); f.set(cand_count)
    f.end()

    f.get(i); f.i32_const(1); f.i32_add(); f.set(i)
    f.br(0)
    f.end()  # posting loop
    f.end()  # posting block
    f.end()  # if term found

    f.get(h_idx); f.i32_const(1); f.i32_add(); f.set(h_idx)
    f.br(0)
    f.end()  # term loop
    f.end()  # term block

    f.get(cand_count)
    return f


def build_fn_fspk_accumulate_df(bsearch_idx: int) -> WasmFunc:
    """fn(shard_ptr, shard_len, hashes_ptr, hash_count, out_dfs_ptr, out_total_len_ptr) -> i32 (doc_count or -1)."""
    f = WasmFunc([I32, I32, I32, I32, I32, I32], [I32])
    shard_ptr, shard_len, hashes_ptr, hash_count, out_dfs_ptr, out_total_len_ptr = 0, 1, 2, 3, 4, 5

    term_count = f.alloc_local(I32)
    doc_count = f.alloc_local(I32)
    term_at = f.alloc_local(I32)
    doc_at = f.alloc_local(I32)
    posting_at = f.alloc_local(I32)
    posting_len = f.alloc_local(I32)
    i = f.alloc_local(I32)
    doc_ptr = f.alloc_local(I32)
    h_idx = f.alloc_local(I32)
    t_idx = f.alloc_local(I32)
    t_addr = f.alloc_local(I32)
    rel_off = f.alloc_local(I32)
    t_len = f.alloc_local(I32)
    pos = f.alloc_local(I32)
    p_end = f.alloc_local(I32)
    df = f.alloc_local(I32)
    tmp_b = f.alloc_local(I32)
    tmp_i = f.alloc_local(I32)
    tmp_shift = f.alloc_local(I32)
    total_len = f.alloc_local(F64)

    emit_fspk_header_load(f, shard_ptr, shard_len, term_count, doc_count, term_at, doc_at, posting_at, posting_len)

    # Sum docLength across all doc_count rows using f64 (exact up to 2^53)
    f.f64_const(0.0); f.set(total_len)
    f.get(shard_ptr); f.get(doc_at); f.i32_add(); f.i32_const(20); f.i32_add(); f.set(doc_ptr)
    f.i32_const(0); f.set(i)
    f.block()
    f.loop()
    f.get(i); f.get(doc_count); f.i32_ge_u(); f.br_if(1)
    f.get(total_len)
    f.get(doc_ptr); f.i32_load(0, align=2); f.f64_convert_i32_u()
    f.f64_add(); f.set(total_len)
    f.get(doc_ptr); f.i32_const(76); f.i32_add(); f.set(doc_ptr)
    f.get(i); f.i32_const(1); f.i32_add(); f.set(i)
    f.br(0)
    f.end()
    f.end()

    f.get(out_total_len_ptr); f.get(total_len); f.f64_store(0, align=3)

    # For each query hash, binary-search term table and read leading posting vint (exact DF)
    f.i32_const(0); f.set(h_idx)
    f.block()
    f.loop()
    f.get(h_idx); f.get(hash_count); f.i32_ge_u(); f.br_if(1)
    f.i32_const(0); f.set(df)

    f.get(term_count); f.i32_const(0); f.i32_gt_u()
    f.if_()
    f.get(shard_ptr); f.get(term_at); f.i32_add()
    f.get(term_count)
    f.i32_const(24)
    f.get(hashes_ptr); f.get(h_idx); f.i32_const(2); f.i32_shl(); f.i32_add(); f.i32_load(0, align=2)
    f.i32_const(0)
    f.call(bsearch_idx)
    f.tee(t_idx)
    f.i32_const(0); f.i32_ge_s()
    f.if_()
    f.get(shard_ptr); f.get(term_at); f.i32_add()
    f.get(t_idx); f.i32_const(24); f.i32_mul(); f.i32_add(); f.set(t_addr)

    f.get(t_addr); f.i32_load(8, align=2); f.set(rel_off)
    f.get(t_addr); f.i32_load(12, align=2); f.set(t_len)

    f.get(rel_off); f.get(posting_len); f.i32_gt_u()
    f.if_()
    f.i32_const(-1); f.ret()
    f.end()
    f.get(t_len); f.get(posting_len); f.get(rel_off); f.i32_sub(); f.i32_gt_u()
    f.if_()
    f.i32_const(-1); f.ret()
    f.end()

    f.get(shard_ptr); f.get(posting_at); f.i32_add(); f.get(rel_off); f.i32_add(); f.set(pos)
    f.get(pos); f.get(t_len); f.i32_add(); f.set(p_end)
    emit_read_vint(f, pos, p_end, df, tmp_b, tmp_i, tmp_shift)
    f.end()  # if term found
    f.end()  # if term_count > 0

    f.get(out_dfs_ptr); f.get(h_idx); f.i32_const(2); f.i32_shl(); f.i32_add()
    f.get(df); f.i32_store(0, align=2)

    f.get(h_idx); f.i32_const(1); f.i32_add(); f.set(h_idx)
    f.br(0)
    f.end()
    f.end()

    f.get(doc_count)
    return f


def emit_fspk_byte_mask(f: WasmFunc, raw: int, lo: int, hi: int) -> None:
    """Emit one bit per byte in the inclusive range, for ASCII and UTF-8 classifiers."""
    assert 0 <= lo <= hi <= 255 and hi - lo < 255
    f.get(raw)
    if lo == hi:
        f.i32_const(lo); f.i8x16_splat(); f.i8x16_eq()
    else:
        # Subtract modulo 256 to map [lo, hi] to the bottom of the signed
        # byte range. Continuation bytes (0x80..0xBF) need no subtraction.
        if lo != 128:
            f.i32_const(lo - 128); f.i8x16_splat(); f.i8x16_sub()
        f.i32_const(hi - lo + 1 - 128); f.i8x16_splat(); f.i8x16_lt_s()
    f.i8x16_bitmask()


def emit_fspk_word_masks(f: WasmFunc, raw: int, lower: int, upper: int, digit: int, word: int, boundary: int) -> None:
    def previous(mask: int) -> None:
        f.get(mask); f.i32_const(1); f.i32_shl()

    emit_fspk_byte_mask(f, raw, ord('a'), ord('z')); f.set(lower)
    emit_fspk_byte_mask(f, raw, ord('A'), ord('Z')); f.set(upper)
    emit_fspk_byte_mask(f, raw, ord('0'), ord('9')); f.set(digit)
    f.get(upper); f.get(lower); f.i32_or(); f.get(digit); f.i32_or(); f.set(word)

    # Subword transitions: digit change, lower-to-upper, or the last capital before lowercase.
    f.get(digit); previous(digit); f.i32_xor()
    previous(lower); previous(upper); f.get(lower); f.i32_const(1); f.i32_shr_u(); f.i32_and()
    f.i32_or(); f.get(upper); f.i32_and(); f.i32_or(); f.set(boundary)


def build_fn_fspk_separator_subset() -> WasmFunc:
    """Accept only ASCII and UTF-8 sequences for a subset of characters that remain separators after NFKC.

    Validate 14 bytes per iteration with two lookahead lanes. The field
    has one leading and 15 trailing zeroes. Return -1 on rejection or the
    length of the suffix to search, possibly zero for a separator-only field.
    """
    f = WasmFunc([I32, I32], [I32])
    ptr, length = range(2)
    raw = f.alloc_local(V128)
    tail = f.alloc_local(I32)
    short = f.alloc_local(I32)
    end, high, lead, cont, carry, expected, rare = (f.alloc_local(I32) for _ in range(7))

    def reject_if() -> None:
        f.if_(); f.i32_const(-1); f.ret(); f.end()

    def mask(lo: int, hi: int) -> None:
        emit_fspk_byte_mask(f, raw, lo, hi)

    def pair(first: int, lo: int, hi: int) -> None:
        mask(first, first); mask(lo, hi); f.i32_const(1); f.i32_shr_u(); f.i32_and()

    def triple(first: int, second: int, *last: tuple[int, int]) -> None:
        pair(first, second, second)
        for i, (lo, hi) in enumerate(last):
            mask(lo, hi)
            if i:
                f.i32_or()
        f.i32_const(2); f.i32_shr_u(); f.i32_and()

    def remove_triples() -> None:
        # The top of the stack is the mask of recognized starts.
        f.i32_const(-1); f.i32_xor(); f.get(rare); f.i32_and(); f.set(rare)

    def remove_pairs() -> None:
        # Only starts in the current 14 lanes can cancel a second
        # continuation. The two lookahead lanes belong to the next block.
        f.get(rare); f.i32_and(); f.tee(short); f.get(lead); f.i32_xor(); f.set(lead)
        f.get(short); f.get(rare); f.i32_xor(); f.set(rare)

    def done_if_classified() -> None:
        f.get(rare); f.i32_eqz(); f.br_if(0)

    f.get(length); f.i32_const(2048); f.i32_gt_u(); reject_if()
    f.get(ptr); f.get(length); f.i32_add(); f.set(end)
    f.block(); f.loop()
    f.get(ptr); f.get(end); f.i32_ge_u(); f.br_if(1)
    f.get(ptr); f.v128_load(offset=1, align=0); f.tee(raw); f.i8x16_bitmask()
    f.i32_const(0x3fff); f.i32_and(); f.tee(high); f.get(carry); f.i32_or(); f.if_()

    # Every lead requires one continuation. Remove validated two-byte starts
    # from lead before adding its second obligation. Only the validated F0
    # group contributes a third. Carry all remaining obligations across blocks.
    mask(0x80, 0xbf); f.i32_const(0x3fff); f.i32_and(); f.tee(cont); f.get(high); f.i32_xor(); f.tee(lead)
    f.i32_const(1); f.i32_shl(); f.set(expected)

    # Classify every lead. Early exits from this block still check the
    # continuation mask below, including obligations from the previous block.
    f.block()
    # U+4E00..U+9FFF is E4 B8..BF xx or E5..E9 xx xx.
    f.get(lead); mask(0xe5, 0xe9); pair(0xe4, 0xb8, 0xbf); f.i32_or()
    f.i32_const(-1); f.i32_xor(); f.i32_and(); f.set(rare)
    done_if_classified()

    # U+00C0..U+00FF and U+0400..U+047F use all 64 continuations.
    mask(0xc3, 0xc3); mask(0xd0, 0xd1); f.i32_or()
    remove_pairs()
    done_if_classified()

    # CJK and fullwidth punctuation.
    triple(0xe3, 0x80, (0x80, 0x9f))
    triple(0xef, 0xbc, (0x81, 0x8f), (0x9a, 0xa0), (0xbb, 0xbf)); f.i32_or()
    remove_triples()
    done_if_classified()

    # Hiragana and Katakana without combining marks or expansions.
    mask(0xe3, 0xe3); f.get(rare); f.i32_and(); f.if_()
    triple(0xe3, 0x81, (0x81, 0xbf))
    triple(0xe3, 0x82, (0x80, 0x96), (0x9d, 0x9e), (0xa0, 0xbf)); f.i32_or()
    triple(0xe3, 0x83, (0x80, 0xbe)); f.i32_or()
    remove_triples()
    f.end()

    # Precomposed Hangul, U+AC00..U+D7A3.
    mask(0xea, 0xed); f.get(rare); f.i32_and(); f.if_()
    pair(0xea, 0xb0, 0xbf)
    mask(0xeb, 0xec); f.i32_or()
    pair(0xed, 0x80, 0x9d); f.i32_or()
    triple(0xed, 0x9e, (0x80, 0xa3)); f.i32_or()
    remove_triples()
    f.end()
    done_if_classified()

    # Selected dashes, quotation marks, ellipsis, narrow no-break space
    # and the rest of fullwidth ASCII punctuation.
    triple(0xe2, 0x80, (0x92, 0x95), (0x98, 0xa2), (0xa6, 0xa6), (0xaf, 0xaf))
    triple(0xef, 0xbd, (0x80, 0x80), (0x9b, 0x9e)); f.i32_or()
    remove_triples()
    done_if_classified()

    # U+00A0, U+00AB, U+00BB and U+0152..U+0153.
    mask(0xc2, 0xc2)
    mask(0xa0, 0xa0); mask(0xab, 0xab); f.i32_or(); mask(0xbb, 0xbb); f.i32_or()
    f.i32_const(1); f.i32_shr_u(); f.i32_and()
    pair(0xc5, 0x92, 0x93); f.i32_or()
    remove_pairs()

    # Only U+1F600..U+1F6BF remains. The third byte is in this vector
    # even at lane 13. The fourth must be a continuation in any block.
    triple(0xf0, 0x9f, (0x98, 0x9a))
    f.i32_const(-1); f.i32_xor(); f.get(rare); f.i32_and(); reject_if()
    f.get(rare); f.i32_const(3); f.i32_shl(); f.get(expected); f.i32_or(); f.set(expected)
    f.end()

    # Even a block of nothing but Han characters must satisfy this exact
    # continuation mask. Any carry beyond the final block is truncation.
    f.get(lead); f.i32_const(2); f.i32_shl(); f.get(expected); f.i32_or()
    f.get(carry); f.i32_or(); f.tee(expected); f.i32_const(0x3fff); f.i32_and(); f.get(cont); f.i32_ne(); reject_if()
    f.get(expected); f.i32_const(14); f.i32_shr_u(); f.set(carry)
    f.else_()
    # This block has no outstanding continuation and all fourteen bytes
    # are ASCII. Once the counter's start is known, check longer ASCII runs.
    ascii_run = 48
    f.get(tail); f.if_()
    f.get(end); f.get(ptr); f.i32_sub(); f.i32_const(14 + ascii_run); f.i32_ge_u(); f.if_()
    f.get(ptr); f.v128_load(offset=15, align=0)
    for delta in range(16, ascii_run, 16):
        f.get(ptr); f.v128_load(offset=15 + delta, align=0); f.v128_or()
    f.i8x16_bitmask(); f.i32_eqz(); f.if_()
    f.get(ptr); f.i32_const(ascii_run); f.i32_add(); f.set(ptr)
    f.end(); f.end(); f.end()
    f.end()  # high bytes or pending continuations

    # No ASCII word can start before the first block containing '0'..'z'.
    # The two lookahead bytes are part of the field or its zero padding.
    f.get(tail); f.i32_eqz(); f.if_()
    mask(0x30, 0x7a); f.if_()
    f.get(end); f.get(ptr); f.i32_sub(); f.set(tail)
    f.end(); f.end()
    f.get(ptr); f.i32_const(14); f.i32_add(); f.set(ptr)
    f.br(0); f.end(); f.end()
    f.get(carry); reject_if()
    f.get(tail)
    return f


def build_fn_fspk_prefix_entry(arity: int, kernel: int, verify: int | None = None) -> WasmFunc:
    """Only a successful internal check can disable the core's high-byte rejection."""
    f = WasmFunc([I32] * arity, [I32])
    if verify is not None:
        tail = f.alloc_local(I32)
        f.get(0); f.get(1); f.call(verify); f.tee(tail); f.i32_const(0); f.i32_lt_s()
        f.if_(); f.i32_const(-1); f.ret(); f.end()
        # The previous byte is a separator or the original zero pad.
        # Run even an empty suffix to initialize every counter.
        f.get(0); f.get(1); f.i32_add(); f.get(tail); f.i32_sub(); f.set(0)
        f.get(tail); f.set(1)
    for i in range(arity):
        f.get(i)
    f.i32_const(-1 if verify is None else 0); f.call(kernel)
    return f


def build_fn_fspk_ascii_prefix() -> WasmFunc:
    """Count words matching a 1-2 byte lowercase ASCII prefix. Input has 1 leading and 15 trailing zeroes."""
    f = WasmFunc([I32] * 5, [I32])
    ptr, length, first, second, reject_high = range(5)
    raw, folded, p0, p1 = (f.alloc_local(V128) for _ in range(4))
    end, width, lower, upper, digit, word, boundary, hits, carry, total, summed = (f.alloc_local(I32) for _ in range(11))

    def match(prefix_lane: int) -> None:
        f.get(folded); f.get(prefix_lane); f.i8x16_eq(); f.i8x16_bitmask()

    def current_block(mask: int) -> None:
        f.get(mask); f.i32_const(1); f.i32_shr_u(); f.i32_const(0xfff); f.i32_and(); f.set(mask)

    f.get(length); f.i32_const(2048); f.i32_gt_u()
    f.if_(); f.i32_const(-1); f.ret(); f.end()
    f.get(ptr); f.get(length); f.i32_add(); f.set(end)
    f.get(first); f.i8x16_splat(); f.set(p0)
    f.get(second); f.i8x16_splat(); f.set(p1)
    f.i32_const(2); f.get(second); f.i32_eqz(); f.i32_sub(); f.set(width)
    f.block(); f.loop()
    f.get(ptr); f.get(end); f.i32_ge_u(); f.br_if(1)
    # Twelve start positions with one byte of history and three of lookahead.
    f.get(ptr); f.v128_load(align=0); f.tee(raw); f.i8x16_bitmask()
    f.get(reject_high); f.i32_and()
    f.if_(); f.i32_const(-1); f.ret(); f.end()
    f.get(raw); f.i32_const(32); f.i8x16_splat(); f.v128_or(); f.set(folded)
    match(p0); f.set(hits)
    f.get(second); f.if_()
    f.get(hits); match(p1); f.i32_const(1); f.i32_shr_u(); f.i32_and(); f.set(hits)
    f.end()
    # An empty block needs only the high-bit check unless a preceding word is still live.
    f.get(hits); f.i32_const(0x1ffe); f.i32_and(); f.get(carry); f.i32_or(); f.if_()
    emit_fspk_word_masks(f, raw, lower, upper, digit, word, boundary)
    # Explicit word masks exclude ASCII controls that OR 32 maps to digits.
    f.get(hits); f.get(word); f.i32_and()
    f.get(word); f.i32_const(1); f.i32_shr_u(); f.i32_and()
    # Every prefix needs one more word character. Interior matches must remain
    # in their subword through that character. Word starts can cross boundaries.
    f.get(word); f.get(width); f.i32_shr_u(); f.i32_and()
    f.get(word); f.i32_const(1); f.i32_shl(); f.i32_const(-1); f.i32_xor()
    f.get(boundary); f.i32_const(1); f.i32_shr_u()
    f.get(boundary); f.get(width); f.i32_shr_u(); f.i32_or(); f.i32_const(-1); f.i32_xor()
    f.get(boundary); f.i32_and(); f.i32_or(); f.i32_and(); f.set(hits)

    # Hits are a subset of word bits. Adding them sets a carry at each hit,
    # propagates it through the word, and clears it at a separator. A hit bit
    # with zero sum bit had no incoming carry, so it is the first in that word.
    current_block(word); current_block(hits)
    f.get(word); f.get(hits); f.i32_add(); f.get(carry); f.i32_add(); f.tee(summed)
    f.i32_const(12); f.i32_shr_u(); f.set(carry)
    f.get(total); f.get(hits); f.get(summed); f.i32_const(-1); f.i32_xor()
    f.i32_and(); f.i32_popcnt(); f.i32_add(); f.set(total)
    f.end()
    f.get(ptr); f.i32_const(12); f.i32_add(); f.set(ptr)
    f.br(0); f.end(); f.end()
    f.get(total)
    return f


def build_fn_fspk_ascii_prefix_table() -> WasmFunc:
    """Same padding as fspk_ascii_prefix. Disjoint first[37] i16, pairs[37*37] u8 and 512 B output.

    Tables use 1-based IDs or zero for absent. A first entry of -1 permits pairs only.
    The output contains count u32 values followed by private scratch at byte offset 256.
    """
    f = WasmFunc([I32] * 7, [I32])
    ptr, length, first, pairs, count, out, reject_high = range(7)
    raw = f.alloc_local(V128)
    end, size, lower, upper, digit, word, boundary, head, pending, longer = (f.alloc_local(I32) for _ in range(10))
    separators, base, lane, bit, at, code, idx, stamp, addr, old = (f.alloc_local(I32) for _ in range(10))

    def reject_if() -> None:
        f.if_(); f.i32_const(-1); f.ret(); f.end()

    def prefix_code(offset: int) -> None:
        # Both lanes are known word characters. Digits map to 1..10 and letters to 11..36.
        f.get(at); f.i32_load8_u(offset); f.i32_const(32); f.i32_or()
        f.i32_const(ord('0') - 1); f.i32_const(ord('a') - 11)
        f.get(digit); f.get(bit)
        if offset:
            f.i32_const(1); f.i32_shl()
        f.i32_and(); f.select(); f.i32_sub()

    def record_hit() -> None:
        # Scratch packs a 16-bit word stamp above a 16-bit count. Both fit for <=2048 bytes.
        f.get(idx); f.get(count); f.i32_gt_u(); reject_if()
        f.get(out); f.get(idx); f.i32_const(2); f.i32_shl(); f.i32_add(); f.tee(addr)
        f.i32_load(offset=256 - 4); f.tee(old); f.i32_const(16); f.i32_shr_u(); f.get(stamp); f.i32_ne(); f.if_()
        f.get(addr); f.get(stamp); f.i32_const(16); f.i32_shl()
        f.get(old); f.i32_const(0xffff); f.i32_and(); f.i32_const(1); f.i32_add(); f.i32_or()
        f.i32_store(offset=256 - 4); f.end()

    f.get(length); f.i32_const(2048); f.i32_gt_u(); reject_if()
    f.get(count); f.i32_const(1); f.i32_sub(); f.i32_const(64); f.i32_ge_u(); reject_if()
    f.get(out); f.i32_const(256); f.i32_add(); f.i32_const(0)
    f.get(count); f.i32_const(2); f.i32_shl(); f.tee(size); f.memory_fill()
    f.get(ptr); f.get(length); f.i32_add(); f.set(end)
    f.i32_const(1); f.set(base)
    f.block(); f.loop()
    f.get(ptr); f.get(end); f.i32_ge_u(); f.br_if(1)
    f.get(ptr); f.v128_load(align=0); f.tee(raw); f.i8x16_bitmask(); f.get(reject_high); f.i32_and(); reject_if()
    emit_fspk_word_masks(f, raw, lower, upper, digit, word, boundary)

    # For starts in lanes 1..12, require one more word byte and no intervening
    # subword transition, unless starting at the beginning of a full word.
    f.get(word); f.i32_const(1); f.i32_shl(); f.i32_const(-1); f.i32_xor(); f.tee(head)
    f.get(boundary); f.get(boundary); f.i32_const(1); f.i32_shr_u(); f.i32_const(-1); f.i32_xor()
    f.i32_and(); f.i32_or(); f.get(word); f.i32_and()
    f.get(word); f.i32_const(1); f.i32_shr_u(); f.i32_and(); f.i32_const(0x1ffe); f.i32_and(); f.set(pending)
    # Two-letter starts are a subset. Check the second lookahead as well.
    f.get(head); f.get(boundary); f.i32_const(2); f.i32_shr_u(); f.i32_const(-1); f.i32_xor(); f.i32_or()
    f.get(word); f.i32_const(2); f.i32_shr_u(); f.i32_and(); f.set(longer)
    f.get(word); f.i32_const(-1); f.i32_xor(); f.i32_const(0x1ffe); f.i32_and(); f.set(separators)

    f.get(pending); f.if_(); f.loop()
    f.get(ptr); f.get(pending); f.i32_ctz(); f.tee(lane); f.i32_add(); f.set(at)
    f.i32_const(1); f.get(lane); f.i32_shl(); f.set(bit)
    f.get(first); prefix_code(0); f.tee(code); f.i32_const(1); f.i32_shl(); f.i32_add()
    f.i32_load16_u(); f.tee(idx); f.if_()
    # A word's stamp is one plus the number of preceding separators, even across blocks.
    f.get(base); f.get(separators); f.get(bit); f.i32_const(1); f.i32_sub()
    f.i32_and(); f.i32_popcnt(); f.i32_add(); f.set(stamp)
    f.get(idx); f.i32_const(0xffff); f.i32_ne(); f.if_()
    record_hit()
    f.end()
    f.get(longer); f.get(bit); f.i32_and(); f.if_()
    f.get(pairs); f.get(code); f.i32_const(37); f.i32_mul(); f.i32_add(); prefix_code(1); f.i32_add()
    f.i32_load8_u(); f.tee(idx); f.if_()
    record_hit()
    f.end(); f.end(); f.end()
    f.get(pending); f.get(pending); f.i32_const(1); f.i32_sub(); f.i32_and(); f.tee(pending); f.br_if(0)
    f.end(); f.end()
    f.get(base); f.get(separators); f.i32_popcnt(); f.i32_add(); f.set(base)
    f.get(ptr); f.i32_const(12); f.i32_add(); f.set(ptr)
    f.br(0); f.end(); f.end()

    # Publish only after accepting the entire field.
    f.loop()
    f.get(size); f.i32_const(4); f.i32_sub(); f.tee(size); f.get(out); f.i32_add(); f.tee(addr)
    f.get(addr); f.i32_load16_u(offset=256); f.i32_store()
    f.get(size); f.br_if(0); f.end()
    f.i32_const(0)
    return f


def assemble_wasm_module() -> bytes:
    # Function indices:
    #   0: sha256_compress (internal)
    #   1: crc16_modbus
    #   2: fnv1a_64
    #   3: murmur3_32
    #   4: sha256_once
    #   5: sha256_pow_batch
    #   6: fspk_bsearch_u32 (internal)
    #   7: fspk_score_page
    #   8: fspk_extract_postings
    #   9: fspk_accumulate_df
    #  10: sha256_compress_x4 (internal, Wasm SIMD128 4-way)
    #  11: sha256_compress_x8 (internal, Wasm SIMD128 8-way 2x v128 interleaved)
    #  12: sha256_pow_check_one (internal, scalar single-nonce verifier)
    #  13: sha256_precompute_intra (internal, scalar intra-block midstate precomputer)
    #  14: fspk_prefix core (internal)
    #  15: fspk_prefix_table core (internal)
    #  16: fspk_separator_subset (internal)
    #  17..20: ASCII and checked mixed-field prefix entry points
    funcs: list[tuple[str | None, WasmFunc]] = [
        (None, build_fn_sha256_compress()),
        ("crc16_modbus", build_fn_crc16_modbus()),
        ("fnv1a_64", build_fn_fnv1a_64()),
        ("murmur3_32", build_fn_murmur3_32()),
        ("sha256_once", build_fn_sha256_once(0)),
        ("sha256_pow_batch", build_fn_sha256_pow_batch(0, 10, 11, 12, 13)),
        (None, build_fn_fspk_bsearch_u32()),
        ("fspk_score_page", build_fn_fspk_score_page(6)),
        ("fspk_extract_postings", build_fn_fspk_extract_postings(6)),
        ("fspk_accumulate_df", build_fn_fspk_accumulate_df(6)),
        (None, build_fn_sha256_compress_x4()),
        (None, build_fn_sha256_compress_x8()),
        (None, build_fn_sha256_pow_check_one(0)),
        (None, build_fn_sha256_precompute_intra()),
        (None, build_fn_fspk_ascii_prefix()),
        (None, build_fn_fspk_ascii_prefix_table()),
        (None, build_fn_fspk_separator_subset()),
        ("fspk_ascii_prefix", build_fn_fspk_prefix_entry(4, 14)),
        ("fspk_ascii_prefix_table", build_fn_fspk_prefix_entry(6, 15)),
        ("fspk_mixed_prefix", build_fn_fspk_prefix_entry(4, 14, 16)),
        ("fspk_mixed_prefix_table", build_fn_fspk_prefix_entry(6, 15, 16)),
    ]

    crc_bytes = build_crc16_table_bytes()
    sha256_k_bytes = build_sha256_k_bytes()
    data_entries = [
        bytes([0x00, 0x41]) + sleb(CRC_TABLE_ADDR, 32) + bytes([0x0B]) + uleb(len(crc_bytes)) + crc_bytes,
        bytes([0x00, 0x41]) + sleb(SHA256_K_ADDR, 32) + bytes([0x0B]) + uleb(len(sha256_k_bytes)) + sha256_k_bytes,
        bytes([0x00, 0x41]) + sleb(FSPK_TF_ADDR, 32) + bytes([0x0B]) + uleb(len(FSPK_TF_TABLE)) + FSPK_TF_TABLE,
    ]

    return encode_module(funcs, bytes([0, 2]), data_entries)


def assemble_aeds_crc() -> bytes:
    # One fixed 64 KiB page. TypeScript fills the table on first use so the
    # public entry point does not ship another 8 KiB of lookup constants.
    fn = build_fn_crc16_modbus(AEDS_SLICES, incremental=True)
    return encode_module([("update", fn)], bytes([1, 1, 1]), [])


def encode_module(funcs: list[tuple[str | None, WasmFunc]], memory_limits: bytes,
                  data_entries: list[bytes]) -> bytes:
    # Deduplicate function signatures
    types: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    fn_type_indices: list[int] = []
    for _, fn in funcs:
        sig = (tuple(fn.params), tuple(fn.results))
        if sig not in types:
            types.append(sig)
        fn_type_indices.append(types.index(sig))

    type_entries = [
        bytes([0x60]) + vec([bytes([p]) for p in params]) + vec([bytes([r]) for r in results])
        for params, results in types
    ]
    func_entries = [uleb(ti) for ti in fn_type_indices]
    mem_entries = [memory_limits]

    export_entries = [encode_str("memory") + bytes([0x02]) + uleb(0)]
    for idx, (name, _) in enumerate(funcs):
        if name is not None:
            export_entries.append(encode_str(name) + bytes([0x00]) + uleb(idx))

    code_entries = [fn.encode_body() for _, fn in funcs]

    wasm = bytearray(b"\x00asm\x01\x00\x00\x00")
    wasm.extend(section(1, vec(type_entries)))
    wasm.extend(section(3, vec(func_entries)))
    wasm.extend(section(5, vec(mem_entries)))
    wasm.extend(section(7, vec(export_entries)))
    wasm.extend(section(10, vec(code_entries)))
    if data_entries:
        wasm.extend(section(11, vec(data_entries)))
    return bytes(wasm)


def render_ts(wasm: bytes, *, crc_only: bool = False) -> str:
    b64 = base64.b64encode(wasm).decode("ascii")
    digest = hashlib.sha256(wasm).hexdigest()
    chunks = [b64[i:i + 96] for i in range(0, len(b64), 96)]
    joined = " +\n  ".join(f"'{c}'" for c in chunks)
    if crc_only:
        return (
            "// Generated by tools/generate_web_wasm.py. DO NOT EDIT.\n"
            f"// AEDS CRC-16/MODBUS SIMD128: {len(wasm)} bytes, sha256={digest}\n"
            f"export const AEDS_CRC_SLICES = {AEDS_SLICES};\n"
            "export const AEDS_CRC_BASE64 =\n"
            f"  {joined};\n"
        )
    return (
        "// Generated by tools/generate_web_wasm.py. DO NOT EDIT.\n"
        f"// WebAssembly SIMD128 module: {len(wasm)} bytes, sha256={digest}\n"
        "\n"
        f"export const WASM_ACCEL_PREFIX_OFFSET = {PREFIX_OFFSET};\n"
        f"export const WASM_ACCEL_DATA_OFFSET = {DATA_OFFSET};\n"
        f"export const WASM_ACCEL_SMALL_SCRATCH_OFFSET = {SMALL_SCRATCH_OFFSET};\n"
        f"export const WASM_ACCEL_SMALL_SCRATCH_CAP = {SMALL_SCRATCH_CAP};\n"
        f"export const WASM_ACCEL_POW_PREFIX_OFFSET = {POW_PREFIX_ADDR};\n"
        f"export const WASM_ACCEL_POW_SUFFIX_OFFSET = {POW_SUFFIX_ADDR};\n"
        f"export const WASM_ACCEL_BYTES_LEN = {len(wasm)};\n"
        "export const WASM_ACCEL_BASE64 =\n"
        f"  {joined};\n"
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true", help="Verify generated output matches current file")
    args = ap.parse_args()

    for path, wasm in [(OUT_FILE, assemble_wasm_module()), (CRC_FILE, assemble_aeds_crc())]:
        rendered = render_ts(wasm, crc_only=path == CRC_FILE)
        if args.check:
            if not path.is_file() or path.read_text(encoding="utf-8") != rendered:
                sys.stderr.write(f"Regenerate {path} with python3 tools/generate_web_wasm.py\n")
                return 1
            print(f"Web Wasm check passed: {path.relative_to(REPO_ROOT)} ({len(wasm)} bytes) is up to date.")
        else:
            path.write_text(rendered, encoding="utf-8")
            print(f"Generated {path.relative_to(REPO_ROOT)} ({len(wasm)} bytes).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
