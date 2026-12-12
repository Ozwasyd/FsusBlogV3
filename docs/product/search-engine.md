# Three-Mode Public Search and Author Full-Text Search

> **Role**: Functional contract
> **Audience**: Search/backend/frontend engineers and operators
> **Authority**: Implemented in `src/contracts/search_engine.cpp`, `src/http_public/public_and_media_endpoints.cpp`, `src/server_domains/authoring_extended_endpoints.cpp`, `data/CaseFolding.txt`, and `contracts/search-sc-tc-map.json`.

## 1. Scope & Boundaries

Covers both **zero-database-query public search** (built inside `PublicSnapshot` with server BM25+WAND, local FSPK v4 shards + FSPT v4 deltas, and disk-spooled wide corpus) and **PostgreSQL-backed author full-text & property search** across private drafts and revisions.

## 2. Prerequisites & Configuration

| Variable / Asset | Default | Behavior |
| --- | --- | --- |
| `FSUSBLOG_PUBLIC_SEARCH_MODE` | `"server"` | `"server" \| "auto" \| "local"` (fail-closed on any other non-empty string) |
| `FSUSBLOG_LOCAL_SEARCH_CORPUS` | `1` | Builds local FSPK v4 shards (`<= 128` pages, `<= 64 MiB` total) |
| `FSUSBLOG_WIDE_SEARCH_CORPUS` | `1` | Builds wide corpus (`<= 512` pages, `<= 256 MiB` total; disk-spooled above `32 MiB`) |
| `FSUSBLOG_SNAPSHOT_SEARCH_WORKERS` | `0` (auto) | Parallel changed-document analyzer threads (`0..16`; `1` forces serial; empty string throws) |
| `TMPDIR` | `"/tmp"` | Directory for unlinked `0600` wide-corpus spool files (`FileFd::create_unlinked_temp`) |
| `data/CaseFolding.txt` & `contracts/search-sc-tc-map.json` | Embedded | Compiled into 65,536-entry BMP `AnalyzerTables` (Unicode 17 `C`+`F` folding + Traditional->Simplified Chinese) |

> **Factual note on `contracts/search-lexicon.json`**: Although embedded into `fsus.resources`, `src/contracts/search_engine.cpp` does not invoke lexicon segmentation. Tokenization uses a 15-word stopword set (`the, and, for, with, that, this, from, are, was, were, 的, 了, 和, 是, 在`) and CJK unigram+bigram extraction.

## 3. Behavior Contract

### 3.1 Text Normalization & Tokenization (`AnalyzerTables`)

- **Pure-ASCII SWAR Fast Path**: 8-byte `0x8080808080808080` scan bypasses the 256 KiB BMP table via a 128-entry `AsciiWordFoldLut`.
- **Unicode & CJK**: Folds fullwidth ASCII (`FF01..FF5E`), Unicode 17 case folding (`C` and `F`), and Traditional-to-Simplified Chinese. Non-CJK tokens include ASCII alphanumerics + Latin Extended + Greek/Cyrillic (`<= 128 B/token`, `<= 32,768` tokens). CJK runs emit unigrams for length 1, and **unigrams (index time only; skipped at query time) + overlapping bigrams** (both index and query time) for length >= 2. Terms are hashed with Murmur3-32 (`seed = 0`).

### 3.2 Server-Side LSM BM25 + Block-Max WAND (`FAS4` & `PublicSearchV2`)

- **Field Weights**: `title = 4.5`, `category = 3.0`, `tags = 3.0`, `headings = 2.5`, `summary = 2.2`, `code = 1.4`, `body = 1.0`. BM25 parameters: `k1 = 1.2`, `b = 0.75`.
- **Block-Max WAND**: Each immutable `SearchSegment` stores 64-document skip blocks (`BlockMeta{max_doc, max_tf_norm}`). Enabled when `!sort_latest && total_df_work > 512 && top_k <= 256`; switches `PublicSearchTotalRelation` from `Exact` (`0`) to `LowerBound` (`1`) whenever a block is pruned. Match tiers rank `Primary` (`0`, all query terms matched) strictly above `Relaxed` (`1`, partial match).
- **Snippets & Highlights**: For each returned hit, the engine checks the summary, body, then title. It takes a 320-byte window starting up to 80 bytes before the first match, aligned to UTF-8 boundaries, and returns up to 16 highlights in UTF-16 code units. In pure ASCII fields, the first match bounds the remaining token scan to that window. A token crossing the right edge is excluded from the highlights.
- **Incremental LSM Rebuilds**: Diffs documents against the prior snapshot, analyzes only changed documents in parallel, carries forward immutable segments with 64-bit tombstone bitsets, appends a delta segment, and compacts into one clean segment when `segments > 6`, tombstones `> 25%`, or `avgdl` drifts `> 20%`.
- **Caching**: `BoundedSearchFrameCache` coalesces V2 result encoding with SingleFlight and caps retained raw and gzip buffers at 512 entries and `8 MiB` per engine (`512 KiB` per shard). A gzip-capable GET can retain its level-1 gzip representation or the decision to serve identity when the compressed frame would save fewer than 65 bytes.
- **Routes**:
  - `GET /api/binary/article/search/query.aeds` — legacy FAS4 (`FrameType::ArticleSearch = 4`, magic `"FAS4"`, `q <= 128`, `sort=relevance|latest`, header `X-Fsus-Search-Total`).
  - `GET /api/v2/public/search.aeds` — `PublicSearchResult` (`FrameType = 33081`, profile `3` / `"bm25f-concept-v3"`, `size` `1..100`, HMAC-signed `SearchCursor`).
  - `GET /api/v2/public/index.aeds` — paginated index (`200` items/page, max `200` pages, headers `X-Fsus-Search-Index-Pages`, `X-Fsus-Search-Index-Generation`).

### 3.3 Local FSPK v4 Shards, FSPT v4 Deltas & Disk-Spooled Wide Corpus

- **FSPK v4 / FHS2 v4 (`GET|HEAD /api/v2/public/search-corpus`)**: Published articles sorted ascending by `article.id`, partitioned at `200` docs or `8 MiB - 512 B` per page (caps: `128` pages / `64 MiB` local). Quantizes `[title_tf, meta_tf, body_tf]` (`0..17`) and up to 256 delta-encoded positions. Unchanged pages are reused O(1) across snapshot generations by `(article_id, fingerprint)`.
- **FSPT v4 Delta Patches** (emitted only when patch `<= 50%` of target):
  - **Page-0 Delta (V3)**: 24 B `FSPT` v4 header (`<= 512 KiB`), triggered by client `X-Fsus-Search-Corpus-Delta-From` -> response `X-Fsus-Search-Corpus-Delta: fspt-v4`.
  - **Continuation Page Patch (V2, `page >= 2`)**: 108 B `FSPT` v4 header (`<= 64 KiB` patch on `<= 512 KiB` page), negotiated via `Accept: application/vnd.fsus.search-patch` + `baseGeneration` + `If-None-Match` (`X-Fsus-Search-Corpus-Target-Digest`).
- **Wide Corpus (`GET|HEAD /api/v2/public/search-corpus/wide/v1/manifest.aeds` & `pages/{page}`)**: Caps `512` pages / `256 MiB`. Shares RAM buffers with the local corpus up to `32 MiB`. Above that size, unchanged shards can reuse immutable regions of an unlinked `0600` base file, with remaining shards packed into one delta file. The builder consolidates when fewer than half of the logical bytes can stay in the base or when retained files would exceed `256 MiB` or the logical size plus `32 MiB`. The manifest keeps contiguous logical offsets. The server reads each shard's physical slice with positional `pread_exact`.
- Each browser scan reads one IndexedDB window at a time and verifies the missing pages of that window concurrently. It pairs bytes with the original list of missing pages before updating the cache. For packed storage only the range from the first to the last requested missing page is materialized. Selected rows are decoded in storage order and written into their ranked positions in the result.
- The browser can retain a complete IndexedDB window after verifying each page digest. Its shared buffer counts once toward the `32 MiB` per-search cache. When only part of a window fits, each retained page has its own buffer.
- Above `32 MiB`, the browser still counts every document and its length. On first admission to packed storage it collects the active query’s statistics from verified pages during download. Scoring waits for the generation recheck and the storage seal. Cancelling a query stops its statistics work without cancelling admission. The second pass visits pages with at least one posting for a query hash or a matching short prefix. It applies the same phrase, tier and sorting rules to those rows. A page skipped on this pass is checked again on its next read.
- For larger corpora the browser estimates the space needed for exact document frequencies from verified pages. It reserves up to a quarter of the 32 MiB cache for them and uses any remaining slack. A summary stores sorted term hashes and one-byte document frequencies in a single backing, plus the document count and exact total length. Summaries can supply first-pass statistics for subsequent queries against the same sealed owner and manifest. Short prefixes still need the original metadata. Scoring and result decoding always use verified pages.
- Short ASCII prefix scoring reads titles, summaries and the referenced taxonomy names from admitted FSPK pages. A metadata scan computes a dictionary entry's counts once per page. Each prefix counts at most once per ASCII word. The word or the matching interior subword must be longer than the prefix. Word starts can span subword boundaries. Interior matches respect digits, camel case and acronyms. The browser can look up multiple one- and two-character prefixes in a single pass.
- For longer fields the optional Wasm SIMD counters work directly on the bounded UTF-8 bytes. They accept ASCII and selected characters that remain separators after NFKC normalization. These include U+00A0, U+00AB, U+00BB, U+00C0–00FF, U+0152–0153, U+0400–047F, U+2012–2015, U+2018–2022, U+2026, U+202F, U+3000–301F, U+3041–3096, U+309D–309E, U+30A0–30FE, U+4E00–9FFF, U+AC00–D7A3, U+1F600–1F6BF and fullwidth ASCII punctuation. While validating the entire field, the mixed counter marks the first block that might contain an ASCII letter or digit. It scans for words from that block onward and returns zero counts if there is no such block. Other fields use strict UTF-8 decoding and the TypeScript matcher, which normalizes non-ASCII text with NFKC. This includes fullwidth letters and digits. Malformed text remains an error. The counters use 4 KiB of private scratch outside the staged page and never run while the caller holds a borrowed posting view.
- For wide queries with one short prefix, each reader saves first-pass weights by manifest page number, including during admission. Above 32 MiB it saves weights only for candidate pages. Each two-byte entry stores six bits for title hits and ten for other metadata hits. The all-ones value marks a hit that requires recomputing the page for scoring, including any count that does not fit. Scoring still uses the original double-precision expression. Verified pages and frequency summaries take priority within the shared 32 MiB budget. The reader drops whole weight buffers to make room, recomputes missing weights during scoring and releases all remaining weights at the end of that query. Result hydration decodes article cards for the selected rows.

### 3.4 Author Full-Text & Property Search

- **Endpoint**: `POST /api/v2/authoring/full-text/search.aeds` (admin auth, owner-scoped) dispatches all **11** V2 query-to-page `FrameType`s (`AuthorTextSearchQuery`, `Ranked`, `Faceted`, `Qualified`, `Summary`, `Heading`, `PropertyFacet`, `PropertySort`, `PropertyText`, `PropertyTextQualified`, `PropertyTextMixed`).
- **Background Indexing**: `run_author_text_rebuild_tick` runs every `4 s` in `BackgroundWorkers` (8 dirty articles + 4 property rebuild jobs/tick), storing postings with both UTF-8 and UTF-16 token offsets in `author_text_document`, `author_text_posting`, `author_text_property_document`, `author_text_property_posting`, and `author_text_rebuild_job`.

## 4. Security & Privacy Boundaries

- Public search indexes exclusively published, non-deleted articles from `PublicSnapshot`—never private drafts, deleted articles, or author-only properties.
- Search cursors are HMAC-SHA256-authenticated against `(generation, offset, SHA256(sort|query))`; stale or tampered cursors fail closed cleanly so clients restart from page 1.
- Wide-corpus spool files are created unlinked with mode `0600` inside `TMPDIR`. File regions remain immutable and readable until their last owning snapshot is retired. The OS reclaims the files when the last descriptor closes.

## 5. Verification Entry Points

- `python3 tools/test.py native --tier full --filter 'search.*'` (`search.wand_lsm_fspt_wide`, `search.disk_spool_over_cap`) and `python3 tools/test.py bench --suite micro --search-compare`
- `python3 tools/test.py e2e --tier full --filter test_02_public_content --filter test_09_concurrency_faults` (covers LSM incremental corpus rebuild and multi-batch author/property posting index rebuilds)
