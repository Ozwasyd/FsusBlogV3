# AEDS v2 Binary Wire Protocol

> **Role**: Protocol contract and technical reference
> **Audience**: Backend/frontend engineers and protocol implementers
> **Authority**: Authoritative schema is `contracts/wire.schema.json`, generated into `src/wire/wire_generated.cppm` by `tools/generate_wire.py` (with TypeScript counterpart `web/contracts/wire.generated.ts`); runtime framing and validation live in `src/wire/aeds.cpp{,m}`, `src/wire/wire_records_validate.cpp`, `src/contracts/wire_custom.cpp`, and `web/contracts/v3-transport.ts`.

Runtime business endpoints in FsusBlogV3 communicate using **AEDS v2** (`application/octet-stream`) binary frames. V2 endpoints carry strictly typed binary payloads with zero JSON fallbacks; V1-Fusion endpoints carry strict UTF-8 JSON payloads wrapped inside AEDS v2 `FrameType::EmptySuccess` envelopes (see Section 5).

## 1. Frame Header Format (`16` Bytes, Little-Endian)

Defined in `contracts/wire.schema.json` (`header`) and enforced statically via `static_assert(sizeof(FrameHeader) == 16)`:

| Byte Offset | Size | Field | Constant / Constraint |
| --- | --- | --- | --- |
| `0..3` | 4 B | `magic` | `0x53444541` (`"AEDS"` little-endian) |
| `4` | 1 B | `version` | `2` (`VersionOffset = 4`) |
| `5` | 1 B | `size` | `16` (`LengthOffset = 5`) |
| `6..7` | 2 B | `flags` | `0` (`FlagsOffset = 6`; nonzero flags fail closed) |
| `8..9` | 2 B | `type` | `uint16_t FrameType` (`TypeOffset = 8`); checked in O(1) against compile-time 65,536-bit `KnownFrameBits` covering all **248** known IDs |
| `10..13` | 4 B | `payloadLength` | `uint32_t` (`PayloadLengthOffset = 10`); max `limits::MaxPayloadBytes = 4,194,304` (4 MiB) |
| `14..15` | 2 B | `payloadCrc` | `uint16_t` (`CrcOffset = 14`), **CRC-16/MODBUS over payload bytes only** |

### CRC-16/MODBUS & Zero-Copy Framing

- **Polynomial**: Reflected `0xA001` with initial state `0xFFFF` (`CrcInitial = 0xFFFF`, `CrcPolynomial = 0xA001`).
- **Native CRC**: On Clang, payloads from 16 bytes use carry-less multiplication on little-endian ARM64 with Crypto Extensions (PMULL) or x86_64 with PCLMULQDQ. On x86_64 short inputs use 128-bit loads. At 192 bytes or more, builds targeting VPCLMULQDQ with AVX2 or AVX-512F can use 256-bit or 512-bit vectors respectively. Four independent accumulators handle long inputs. SSSE3 folds the final 1–15 bytes using a load that ends at the payload boundary. Short inputs and targets without these instructions use the 64-byte-aligned `8 × 256` slice-by-8 table (`Crc16Table`).
- **Browser CRC**: The browser keeps a 4 KiB slice-by-8 JavaScript table for small inputs and fallback. After asynchronous initialization, inputs of at least 256 bytes use a WebAssembly SIMD128 fold across 128-byte blocks, followed by slice-by-16 and byte tails. Both paths accept unaligned views and the prior remainder. Chunk boundaries do not change the checksum.
- **Browser stream validation**: The V2 and V3 clients validate the fixed header and declared payload limit as soon as the first 16 bytes arrive. They accept the requested frame type or an API error. A single complete payload retains its input view. For fragmented payloads, each 16 KiB receive window permits up to 64 KiB of capacity, capped at the declared length. Working backwards from that length selects at most four payload buffers in succession for a 4 MiB frame. Each previous capacity is less than a quarter of the next, so rebuilding the prefix copies less than a third of the frame in total. The reader rejects truncation, trailing bytes and CRC mismatches before dispatch. V3 JSON additionally requires valid UTF-8. CRC detects corruption. The TLS record authentication and application authorization checks remain mandatory where configured.
- **Single-Instruction Prefix Validation**: Bytes `0..7` (`Magic`, `Version`, `HeaderSize`, zero `Flags`) are validated and written as a single 64-bit little-endian integer (`FixedHeaderPrefixLe`).
- **In-Place Sealing**: `Writer::for_aeds_frame()` reserves 16 header bytes in addition to the 512-byte inline payload buffer. `Aeds::seal_writer()` writes the header in the final allocation for small frames and transfers a spilled frame's allocation after sealing it. Large byte fields that trigger growth append directly into new storage. `Aeds::encode()` accepts one source span or a separate prefix and tail. Both forms validate the combined length before allocating. Field-based responses transfer the completed writer. The paginated private media list uses the two-span form for the final row count and the separately collected rows.

## 2. Standard Control & Error Frames

### 2.1 Empty Success (`FrameType::EmptySuccess = 240`)

`Aeds::encode_empty_success()` emits a prebaked static **20-byte** frame: 16-byte header + 4-byte payload (`layouts::SuccessBytes = 4`, bytes `[1, 0, 0, 0]`). Also used as the WebSocket wake frame for `InboxStreamHub`.

### 2.2 API Error (`FrameType::ApiError = 251`)

`Aeds::encode_error(status, message, details, trace_id)` emits a fixed **600-byte** frame (`16 B` header + `layouts::ErrorBytes = 584 B` payload):

| Payload Offset | Size | Field | Encoding / Rules |
| --- | --- | --- | --- |
| `0` | 1 B | `category` | Derived from HTTP status: `400/422 -> 1`, `401 -> 4`, `403/423/428 -> 5`, `404 -> 2`, `409 -> 3`, other `400..599 -> 6` |
| `1` | 1 B | `code` | Derived from HTTP status: `400/422 -> 1`, `401 -> 2`, `403/423/428 -> 3`, `404 -> 4`, `409 -> 5`, other -> `13` |
| `2..3` | 2 B | reserved | `0x00, 0x00` |
| `4..7` | 4 B | `status` | Little-endian `int32` HTTP status (`400..599`) |
| `8..263` | 256 B | `message` | UTF-8 text truncated on a valid UTF-8 codepoint boundary, NUL-terminated, zero-padded |
| `264..519` | 256 B | `details` | UTF-8 error code/details, UTF-8-safe truncated, zero-padded |
| `520..583` | 64 B | `trace_id` | UTF-8 `X-Fsus-Trace-Id` value, zero-padded |

## 3. Schema-Driven Code Generation & Symmetric Validation

`contracts/wire.schema.json` currently defines:
- **248** `frameTypes`, **278** `routes`, **50** `headers` (`X-Fsus-*`), **231** `limits`, **175** `layouts`
- **5** `enums` (`AdminSignInState`, `ArticleTrashPurgeDisposition`, `PublicSearchTotalRelation`, `PublicSearchMatchTier`, `PublicSearchSnippetField`)
- **5** `embeddedRecords`, **23** `fieldGroups`, and **90** top-level `records`

Running `python3 tools/generate_wire.py` generates `src/wire/wire_generated.cppm` using C++23 compile-time descriptors (`FieldDesc<&Struct::member, Limit, MinBytes>`), `DescribedWireRecord` concepts, and `WireEnumTraits`—eliminating hand-written boilerplate while enforcing exact primitive encodings:

| Schema Type | C++ Type | Binary Encoding |
| --- | --- | --- |
| `i32` / `i64` | `std::int32_t` / `std::int64_t` | 4 B / 8 B little-endian |
| `bool` | `bool` | 1 B strict `0` or `1` (any other byte throws `ProtocolError`) |
| `uuid` | `Uuid` | 16 B raw UUID |
| `text` | `std::string` | 4 B `uint32` length (checked against `Limit`) + valid UTF-8 bytes |
| `i32s` | `std::vector<std::int32_t>` | 4 B `uint32` count (checked against `Limit`) + `count × 4 B` |
| `enum` | `enum class : std::uint8_t` | 1 B checked against `WireEnumTraits<E>::Values` |
| `record` / `list` | nested struct / `std::vector<Elem>` | Inline fields / 4 B count (pre-checked against `Limit` and `MinBytes`) + elements |

### Symmetric Semantic Validation (`src/wire/wire_records_validate.cpp`)

Both `encode_record()` and `decode_record()` invoke `validate_record(value)` and enforce `r.finish()` (zero trailing bytes):
- Valid UTF-8 with no embedded NUL characters (`check_no_nul`).
- Positive/non-negative IDs, coordinates, and valid `unix_ms` timestamps; 96-char lowercase SHA-384 hex digests; exact base64url token lengths (e.g., 43-char claim tokens, HMAC-SHA384 signed cursors, 64-char base64url PoW signatures, `SitePasskeyReferenceBytes = 48`).
- Admin handles matching `^[a-z][a-z0-9_.-]{0,63}$`, lowercase `[a-z]` site page slugs, `regionMode` in `{"global", "mainland-cn"}`, copyright year `0..9999`.
- UTF-16 code-unit highlight span bounds that never split surrogate pairs (`validate_snippet_highlights_utf16` on `PublicSearchResult`) and exact vs. lower-bound tier sum reconciliation.

## 4. Custom High-Throughput POD Codecs (`src/contracts/wire_custom.cpp`)

Performance-critical and fixed-layout binary frames use hand-tuned zero-allocation codecs in `fsus.contracts`:

- **Public Reading**: `ArticleList` (magic `0x41535046` `"FPSA"` v2, optional HMAC cursor, text blob + 100 B records + 12 B tag refs), `ArticleDetail` (magic `0x41524435` `"5DRA"` v5, 44 B header + 116 B record + tags + 112 B rights block + blob), `ArticleHot`, `ArticleRelatedReading`.
- **Taxonomy & Site Metadata**: `CategoryList`, `TagList`, `TaxonomyExactMetadata`, `SeoConfig` (5,000 B POD + description blob), `SiteComplianceConfig` (1,709 B POD + copyright blob), `PageContent` / `PageContentUpdateRequest` (128 B slug + markdown blob up to 600 KiB / 200,000 UTF-16 units).
- **Auth, Passkey, MFA & PoW**: `AuthLoginFlow` (168 B POD), `PasskeyLoginBegin`/`PasskeyRegisterBegin` (43 B state token + descriptors + COSE algs), `PasskeyRegisterCompleteRequest`/`PasskeyLoginCompleteRequest` (max 32 KiB, contiguous slices, zeroed reserved bytes), `SitePasskeys*`, `Mfa*`, `PowChallenge` (204 B POD), and `decode_pow_proof_header()` (`FPOW` v1 base64 header, max 416 chars, canonical round-trip check).
- **Comments & Inbox**: `CommentTreeRootCursor`, `CommentChildCursor`, `CommentPermalinkContext`, `CommentThreadReplyCursor` (`author_mode`: `1=LegacyPseudonymous`, `3=Public`, `4=ZkAnonymous`), `Conversation*` (optional cursor magic `0x4D534743` `"CSGM"` v1), and `InboxReplay` (v1, max 512 events).
- **Search**: `ArticleSearch` (`FAS4`, magic `0x34534146` v4, 420 B item POD), `FSPK` v4 / `FHS2` v4 local shards, `FSPT` v4 delta patches, and `PublicSearchWideManifest` (`FrameType = 33004`).

The wide search manifest digest hashes the 30 ASCII bytes of `public-search-fspk-manifest-v1`, then the 16 bytes of little-endian totals at payload offsets 12 through 27, then the ordered page descriptors starting at payload offset 60. The generation is checked separately as a visibility pin.

## 5. V1-Fusion JSON-in-AEDS Envelope Convention

All five V1-Fusion domain files under `src/server_domains/v1_*.cpp` and their TypeScript clients (`web/contracts/v3-transport.ts`) transport structured JSON payloads over AEDS v2 frames:

- **Responses (`aeds_json_resp`)**: Serializes strict UTF-8 JSON into an AEDS v2 frame with `FrameType::EmptySuccess (240)`, `Content-Type: application/octet-stream`, and `Cache-Control: no-store` (exceptions: immutable raw revocation accumulator bytes, `/internal/public-aot/{manifest,health,render}`, ZIP/Markdown export streams, and `204` CSP reports).
- **Requests**:
  - **Strict AEDS-JSON (`decode_aeds_json_body`, max 256 KiB)**: Used by ZK Anonymous Comments, Moderation/Filter, and WAF/Challenge/Audit endpoints. Requires `Content-Type: application/octet-stream` (`415` otherwise), validates AEDS frame header & CRC-16, and parses strict RFC 8259 JSON object (`reject_duplicate_keys = true`).
  - **Dual AEDS-JSON or JSON (`decode_json_or_aeds_body`, max 512 KiB)**: Used by Cluster/Ops/Telemetry and Plugins/Themes/Vault/Templates/Pins/Preview/Locale endpoints. Parses directly if body starts with `'{'`, otherwise decodes AEDS-JSON.

## 6. Verification Entry Points

- Regenerate C++23 wire module: `python3 tools/generate_wire.py`
- Native AEDS framing, CRC-16 parity against a bitwise reference, and record validation tests: `python3 tools/test.py native --filter 'aeds.*'` (`aeds.wire_records`, `aeds.crc16_fold_boundaries`).
- TypeScript contract typecheck: `pnpm --dir web typecheck`.
