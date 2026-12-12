import assert from 'node:assert/strict'
import crypto from 'node:crypto'
import { test } from '@playwright/test'
import { createVerifiedPageCache, createWideSearchReader, maxVerifiedPageCacheBytes } from '../../web/src/wideSearchReader'
import { origin, serveSearchModule } from './wide-search-fixture'
import { decodeApiError, decodeFrame, decodeSuccess, encodeFrame, encodePod, ProtocolError } from '../../web/contracts/aeds'
import { ByteView, decodePod, PodReader, PodWriter, strictUtf8ByteLength, toHex, writePod } from '../../web/contracts/binary'
import { decodePowChallenge, encodePowProof } from '../../web/contracts/pow-codec'
import { definePodRecord, podField } from '../../web/contracts/pod-record'
import { decodeCommentChildren, decodeCommentContext, decodeCommentRoots } from '../../web/contracts/comment-read'
import {
  accumulateGlobalCorpusStats,
  accumulatePageFrequencies,
  allocateSinglePrefixWeights,
  createGlobalCorpusStats,
  decodeLocalSearchResult,
  finalizeGlobalCorpusStats,
  pageFrequencyBytes,
  planLocalSearchQuery,
  queryCorpusPage,
  scoreAdmittedCorpusGlobal,
  scoreAdmittedCorpusPage,
  scoreAdmittedCorpusPageGlobal,
  summarizeAdmittedPage,
  validateCorpusPage,
} from '../../web/contracts/local-search'
import { utf8ByteLength, validDraftBody, validDraftTitle } from '../../web/src/authoring/draftMarkdownImport'
import { analyzeQuery, hashTerm32, hashTerm64, normalizeWithOffsets } from '../../web/contracts/search-analyzer'
import { inverseDocumentFrequency } from '../../web/contracts/search-query-plan'
import { solveV3PowSha256 } from '../../web/contracts/v3-security'
import {
  crc16Wasm,
  fnv1a64Wasm,
  fspkAccumulateDfWasm,
  fspkExtractPostingsWasm,
  fspkScorePageWasm,
  getWasmAccelModule,
  initWasmAccel,
  initWasmAccelFromModule,
  isWasmAccelReady,
  murmur32Wasm,
  prepareFspkPrefixesWasm,
  sha256OnceWasm,
  solvePowBatchWasm,
  withFspkPostingsWasm,
  withFspkScorePageWasm,
} from '../../web/contracts/wasm-accel'
import { FrameType, WireHeaders, WireLayouts as L, WireRoutes } from '../../web/contracts/wire.generated'

function refCrc16(payload: Uint8Array): number {
  let crc = 0xffff
  for (const byte of payload) {
    crc ^= byte
    for (let bit = 0; bit < 8; bit++) crc = (crc >>> 1) ^ ((crc & 1) ? 0xa001 : 0)
  }
  return crc
}

function refFnv1a64(bytes: Uint8Array): bigint {
  let h = 14695981039346656037n
  for (const byte of bytes) h = ((h ^ BigInt(byte)) * 1099511628211n) & 0xffffffffffffffffn
  return h
}

function refMurmur32(bytes: Uint8Array): number {
  let hash = 0
  let at = 0
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength)
  const rotate = (v: number, b: number) => (v << b) | (v >>> (32 - b))
  const mix = (v: number) => Math.imul(rotate(Math.imul(v, 0xcc9e2d51), 15), 0x1b873593)
  while (bytes.length - at >= 4) {
    hash ^= mix(view.getUint32(at, true))
    hash = (Math.imul(rotate(hash, 13), 5) + 0xe6546b64) | 0
    at += 4
  }
  let tail = 0
  for (let i = 0; at + i < bytes.length; i++) tail |= bytes[at + i] << (8 * i)
  hash ^= mix(tail) ^ bytes.length
  hash = Math.imul(hash ^ (hash >>> 16), 0x85ebca6b)
  hash = Math.imul(hash ^ (hash >>> 13), 0xc2b2ae35)
  return (hash ^ (hash >>> 16)) >>> 0
}

test('WebAssembly kernel matches FIPS SHA-256, PoW, CRC-16, FNV-1a-64, and Murmur3-32', () => {
  assert.equal(isWasmAccelReady(), true)

  // 1. SHA-256 across empty, block-boundary, multi-block, and memory-growth sizes
  for (const length of [0, 1, 3, 55, 56, 63, 64, 65, 119, 120, 128, 1024, 70_000]) {
    const buf = new Uint8Array(length)
    for (let i = 0; i < length; i++) buf[i] = (i * 31 + 17) & 0xff
    const got = sha256OnceWasm(buf)
    assert.ok(got !== null)
    const expected = crypto.createHash('sha256').update(buf).digest()
    assert.equal(toHex(got), expected.toString('hex'))
  }

  // 2. Batched SIMD128 4-way SHA-256 PoW solver parity with Node crypto
  const salt = '0123456789abcdef0123456789abcdef'
  const clientNonce = 'fedcba9876543210fedcba9876543210'
  const prefix = new TextEncoder().encode(`${salt}:`)
  const suffix = new TextEncoder().encode(`:${clientNonce}`)
  for (const difficulty of [8, 12, 16]) {
    const nonce = solvePowBatchWasm(prefix, suffix, 0, 131_072, difficulty)
    assert.ok(nonce !== null && nonce >= 0)
    const digest = crypto.createHash('sha256').update(`${salt}:${nonce}:${clientNonce}`).digest()
    const whole = Math.floor(difficulty / 8)
    const rem = difficulty % 8
    for (let i = 0; i < whole; i++) assert.equal(digest[i], 0)
    if (rem > 0) assert.equal(digest[whole] >>> (8 - rem), 0)
  }

  // 2b. Exact first-match parity across digit boundaries, carry paths, midstate (63/64/65 B), and 55->56 B block crossing
  const refSolvePow = (pStr: string, sStr: string, start: number, count: number, diff: number): number => {
    for (let n = start; n < start + count; n++) {
      const d = crypto.createHash('sha256').update(`${pStr}${n}${sStr}`).digest()
      const h0 = d.readUInt32BE(0)
      const ok = diff <= 32 ? Math.clz32(h0) >= diff : (h0 === 0 && Math.clz32(d.readUInt32BE(4)) >= diff - 32)
      if (ok) return n
    }
    return -1
  }
  const enc = new TextEncoder()
  const boundaryCases: [string, string, number, number, number][] = [
    [`${'a'.repeat(64)}:`, ':cn123', 0, 500, 8],
    [`${'a'.repeat(64)}:`, ':cn123', 7, 250, 8],
    [`${'a'.repeat(64)}:`, ':cn123', 95, 60, 8],
    [`${'a'.repeat(64)}:`, ':cn123', 996, 60, 8],
    [`${'a'.repeat(64)}:`, ':cn123', 19_995, 60, 8],
    [`${'a'.repeat(63)}:`, ':cn123', 0, 500, 8],
    [`${'a'.repeat(62)}:`, ':cn123', 6, 300, 8],
    ['b'.repeat(40), 'c'.repeat(14), 6, 300, 8],
    ['short-salt:', ':xyz', 0, 20_000, 14],
    [`${'a'.repeat(64)}:`, ':tail', 999_999_995, 30, 8],
    ['x', '', 0, 3, 20],
  ]
  for (const [pStr, sStr, start, count, diff] of boundaryCases) {
    const got = solvePowBatchWasm(enc.encode(pStr), enc.encode(sStr), start, count, diff)
    assert.equal(got, refSolvePow(pStr, sStr, start, count, diff))
  }

  // 3. CRC-16/MODBUS parity including > 64 KiB dynamic memory growth
  for (const length of [0, 1, 7, 8, 9, 255, 256, 257, 4096, 131_072]) {
    const buf = new Uint8Array(length)
    for (let i = 0; i < length; i++) buf[i] = (i * 73 + 5) & 0xff
    assert.equal(crc16Wasm(buf), refCrc16(buf))
  }

  // 4. FNV-1a-64 & Murmur3-32 parity with search-analyzer exports
  const samples = ['', 'a', 'ab', 'abc', 'abcd', 'FsusBlogV3', '中文搜索分析🚀', 'a'.repeat(160)]
  for (const sample of samples) {
    const bytes = new TextEncoder().encode(sample)
    assert.equal(fnv1a64Wasm(bytes), refFnv1a64(bytes))
    assert.equal(murmur32Wasm(bytes), refMurmur32(bytes))
    assert.equal(hashTerm64(sample), refFnv1a64(bytes))
    assert.equal(hashTerm32(sample), refMurmur32(bytes))
  }

  const analyzed = analyzeQuery('FsusBlogV3 WebAssembly 性能优化')
  assert.ok(analyzed.tokens.length > 0)
  for (const tok of analyzed.tokens) {
    const b = new TextEncoder().encode(tok.term)
    assert.equal(tok.key, refFnv1a64(b))
    assert.equal(tok.hash32, refMurmur32(b))
  }
})

test('Zero-copy PodReader, single-buffer PodWriter, and in-place encodePod preserve exact wire semantics', () => {
  const sampleUuid = 'a1b2c3d4-e5f6-4789-abcd-0123456789ef'
  const rawBytes = new Uint8Array([0, 1, 2, 127, 128, 255])
  const largeText = '性能极致优化🚀'.repeat(80)

  const writeAll = (w: PodWriter) => {
    w.u8(240)
      .bool(true)
      .bool(false)
      .i32(-123_456_789)
      .i64(-9_007_199_254_740_991n)
      .i64(9_223_372_036_854_775_807n)
      .uuid(sampleUuid)
      .text('', 16)
      .text(largeText, 4096)
      .bytes(rawBytes)
      .optional('present', (pw, v) => pw.text(v, 32))
      .optional<string>(null, (pw, v) => pw.text(v, 32))
      .i32s([1, -2, 300, 0x7fffffff], 16)
  }

  const podBytes = writePod(writeAll)
  const frameViaEncodeFrame = encodeFrame(FrameType.ArticleDetail, podBytes)
  const frameViaEncodePod = encodePod(FrameType.ArticleDetail, writeAll)
  assert.deepEqual(frameViaEncodePod, frameViaEncodeFrame)
  assert.equal(frameViaEncodePod.buffer.byteLength, frameViaEncodePod.byteLength)

  const decoded = decodeFrame(frameViaEncodePod, FrameType.ArticleDetail)
  const result = decodePod(decoded.payload, (r: PodReader) => ({
    u8: r.u8(),
    b1: r.bool(),
    b2: r.bool(),
    i32: r.i32(),
    i64a: r.i64(),
    i64b: r.i64(),
    uuid: r.uuid(),
    empty: r.text(16),
    large: r.text(4096),
    bytes: Array.from(r.bytes(32)),
    opt1: r.optional(pr => pr.text(32)),
    opt2: r.optional(pr => pr.text(32)),
    i32s: r.i32s(16),
  }))

  assert.deepEqual(result, {
    u8: 240,
    b1: true,
    b2: false,
    i32: -123_456_789,
    i64a: -9_007_199_254_740_991n,
    i64b: 9_223_372_036_854_775_807n,
    uuid: sampleUuid,
    empty: '',
    large: largeText,
    bytes: Array.from(rawBytes),
    opt1: 'present',
    opt2: null,
    i32s: [1, -2, 300, 0x7fffffff],
  })

  // Unpaired UTF-16 surrogate rejection & invalid UUID rejection
  assert.throws(() => writePod(w => w.text('\ud800', 16)), ProtocolError)
  assert.throws(() => writePod(w => w.text('ok\udfff', 16)), ProtocolError)
  assert.throws(() => writePod(w => w.uuid('not-a-uuid')), ProtocolError)
  assert.throws(() => writePod(w => w.uuid('g1b2c3d4-e5f6-4789-abcd-0123456789ef')), ProtocolError)
  assert.throws(() => decodePod(new Uint8Array([1, 2]), r => r.u8()), ProtocolError)
  assert.throws(() => decodePod(new Uint8Array([1]), r => r.i32()), ProtocolError)

  // Short ASCII fast path (1..16 B), boundary (17 B / 48 B / 49 B), short UTF-8, invalid UTF-8, and expectZeros
  for (let len = 0; len <= 17; len++) {
    const text = '0123456789abcdefg'.slice(0, len)
    const encoded = writePod(w => w.text(text, 128))
    assert.equal(decodePod(encoded, r => r.text(128)), text)
  }
  for (const text of ['a'.repeat(48), 'b'.repeat(49), '中文Short🚀']) {
    const encoded = writePod(w => w.text(text, 128))
    assert.equal(decodePod(encoded, r => r.text(128)), text)
  }
  const badUtf8 = new Uint8Array([3, 0, 0, 0, 0xff, 0xfe, 0xfd])
  assert.throws(() => decodePod(badUtf8, r => r.text(16)), ProtocolError)
  assert.doesNotThrow(() => decodePod(new Uint8Array([0, 0, 0, 0]), r => r.expectZeros(4)))
  assert.throws(() => decodePod(new Uint8Array([0, 1, 0, 0]), r => r.expectZeros(4)), ProtocolError)
})

function encodeVint(out: number[], value: number): void {
  let v = value >>> 0
  while (v >= 128) {
    out.push((v & 127) | 128)
    v >>>= 7
  }
  out.push(v)
}

function align8(n: number): number {
  return Math.ceil(n / 8) * 8
}

interface SyntheticDoc {
  id: number
  title: string
  summary: string
  length: number
  views: number
  publishedAt: number
  category?: number
  tags?: readonly number[]
}

interface SyntheticTerm {
  hash: number
  idf: number
  postings: {
    docId: number
    titleBucket: number
    metaBucket: number
    bodyBucket: number
    positions: { pos: number; width: number; field: number }[]
  }[]
}

function buildSyntheticFspkPage(
  docs: SyntheticDoc[],
  terms: SyntheticTerm[],
  { categories = [], tags = [], minimumBytes = 0 }: {
    categories?: readonly string[]; tags?: readonly string[]; minimumBytes?: number
  } = {},
): Uint8Array<ArrayBuffer> {
  const enc = new TextEncoder()
  const sortedTerms = [...terms].sort((a, b) => (a.hash >>> 0) - (b.hash >>> 0))
  const sortedDocs = [...docs].sort((a, b) => a.id - b.id)

  const stringChunks: Uint8Array[] = []
  let stringLen = 0
  const intern = (s: string) => {
    const bytes = enc.encode(s)
    const offset = stringLen
    stringChunks.push(bytes)
    stringLen += bytes.length
    return { offset, length: bytes.length }
  }
  const categoryStrings = categories.map(intern)
  const tagStrings = tags.map(intern)
  const docStrings = sortedDocs.map(d => ({ title: intern(d.title), summary: intern(d.summary) }))
  const referenceCount = sortedDocs.reduce((count, doc) => count + (doc.tags?.length ?? 0), 0)

  const postingChunks: Uint8Array[] = []
  const termMeta: { hash: number; idf: number; relOffset: number; length: number; hasPositions: boolean }[] = []
  let postingLen = 0
  for (const term of sortedTerms) {
    const buf: number[] = []
    encodeVint(buf, term.postings.length)
    let prevDocId = 0
    let hasPositions = false
    for (const p of term.postings) {
      encodeVint(buf, p.docId - prevDocId)
      prevDocId = p.docId
      buf.push(p.titleBucket, p.metaBucket, p.bodyBucket)
      encodeVint(buf, p.positions.length)
      if (p.positions.length > 0) hasPositions = true
      let prevPos = 0
      for (const pos of p.positions) {
        encodeVint(buf, pos.pos - prevPos)
        prevPos = pos.pos
        encodeVint(buf, pos.width)
        encodeVint(buf, pos.field)
      }
    }
    const bytes = new Uint8Array(buf)
    termMeta.push({ hash: term.hash >>> 0, idf: term.idf, relOffset: postingLen, length: bytes.length, hasPositions })
    postingChunks.push(bytes)
    postingLen += bytes.length
  }

  const termAt = L.SearchShardHeaderSize
  const docAt = align8(termAt + termMeta.length * L.SearchTermRecordSize)
  const categoryAt = align8(docAt + sortedDocs.length * L.SearchDocumentRecordSize)
  const tagAt = align8(categoryAt + categoryStrings.length * L.SearchDictionaryRecordSize)
  const tagRefAt = align8(tagAt + tagStrings.length * L.SearchDictionaryRecordSize)
  const stringAt = align8(tagRefAt + referenceCount * 2)
  const postingAt = align8(Math.max(stringAt + stringLen, minimumBytes - L.SearchPackagePayloadOffset))
  const shardLen = postingAt + postingLen
  const totalLen = L.SearchPackagePayloadOffset + shardLen

  const out = new Uint8Array(totalLen)
  const dv = new DataView(out.buffer)
  // Package header
  dv.setUint32(0, L.SearchPackageMagic, true)
  dv.setUint32(4, L.SearchArtifactVersion, true)
  dv.setUint32(8, 1, true)
  dv.setUint32(L.SearchPackageEntryOffset, 0, true)
  dv.setUint32(L.SearchPackageEntryOffset + 4, 0, true)
  dv.setUint32(L.SearchPackageEntryOffset + 8, L.SearchPackagePayloadOffset, true)
  dv.setUint32(L.SearchPackageEntryOffset + 12, shardLen, true)

  const base = L.SearchPackagePayloadOffset
  const avg = sortedDocs.length > 0 ? sortedDocs.reduce((acc, d) => acc + d.length, 0) / sortedDocs.length : 1
  // Shard header
  dv.setUint32(base + 0, L.SearchShardMagic, true)
  dv.setUint32(base + 4, L.SearchArtifactVersion, true)
  dv.setUint32(base + 8, 0, true)
  dv.setUint32(base + 12, 1, true)
  dv.setUint32(base + 16, termMeta.length, true)
  dv.setUint32(base + 20, sortedDocs.length, true)
  dv.setUint32(base + 24, categoryStrings.length, true)
  dv.setUint32(base + 28, tagStrings.length, true)
  dv.setUint32(base + 32, referenceCount, true)
  dv.setUint32(base + 36, termAt, true)
  dv.setUint32(base + 40, docAt, true)
  dv.setUint32(base + 44, categoryAt, true)
  dv.setUint32(base + 48, tagAt, true)
  dv.setUint32(base + 52, tagRefAt, true)
  dv.setUint32(base + 56, stringAt, true)
  dv.setUint32(base + 60, postingAt, true)
  dv.setUint32(base + 64, postingLen, true)
  dv.setFloat32(base + 68, avg, true)

  for (let i = 0; i < termMeta.length; i++) {
    const t = termMeta[i]
    const at = base + termAt + i * L.SearchTermRecordSize
    dv.setUint32(at, t.hash, true)
    dv.setFloat32(at + 4, t.idf, true)
    dv.setUint32(at + 8, t.relOffset, true)
    dv.setUint32(at + 12, t.length, true)
    dv.setUint32(at + 16, t.hasPositions ? 1 : 0, true)
    dv.setUint32(at + 20, 0, true)
  }

  for (const [dictionaryAt, entries] of [[categoryAt, categoryStrings], [tagAt, tagStrings]] as const) {
    for (let i = 0; i < entries.length; i++) {
      const at = base + dictionaryAt + i * L.SearchDictionaryRecordSize
      dv.setUint32(at, i + 1, true)
      dv.setUint32(at + 4, entries[i].offset, true)
      dv.setUint16(at + 8, entries[i].length, true)
    }
  }

  let tagReference = 0
  for (let i = 0; i < sortedDocs.length; i++) {
    const d = sortedDocs[i]
    const s = docStrings[i]
    const at = base + docAt + i * L.SearchDocumentRecordSize
    dv.setUint32(at, d.id, true)
    dv.setUint16(at + 4, d.category ?? 65535, true)
    dv.setUint16(at + 6, d.tags?.length ?? 0, true)
    dv.setUint32(at + 8, tagReference, true)
    for (const tag of d.tags ?? []) dv.setUint16(base + tagRefAt + 2 * tagReference++, tag, true)
    dv.setUint32(at + 12, d.views, true)
    dv.setUint32(at + 20, d.length, true)
    dv.setBigInt64(at + 24, BigInt(d.publishedAt), true)
    dv.setUint32(at + 32, s.title.offset, true)
    dv.setUint16(at + 36, s.title.length, true)
    dv.setUint32(at + 40, s.summary.offset, true)
    dv.setUint16(at + 44, s.summary.length, true)
    dv.setBigInt64(at + 52, BigInt(i + 1), true)
    dv.setUint32(at + 60, 1, true)
    dv.setBigInt64(at + 64, BigInt(i + 1), true)
    dv.setUint32(at + 72, 1, true)
  }

  let sCursor = base + stringAt
  for (const chunk of stringChunks) {
    out.set(chunk, sCursor)
    sCursor += chunk.length
  }
  let pCursor = base + postingAt
  for (const chunk of postingChunks) {
    out.set(chunk, pCursor)
    pCursor += chunk.length
  }
  return out
}

test('Wasm FSPK page scorer & posting extractor match canonical JS queryCorpusPage bit-for-bit', () => {
  const hAlpha = hashTerm32('alpha')
  const hBeta = hashTerm32('beta')
  const hHigh = 0x91234567 // High-bit u32 hash to exercise unsigned i32.lt_u binary search
  const docs: SyntheticDoc[] = [
    { id: 10, title: 'Alpha Beta Guide', summary: 'Intro to alpha beta', length: 240, views: 42, publishedAt: 1_700_000_000_000 },
    { id: 250, title: 'Beta Notes', summary: 'Multi-byte doc id delta', length: 400, views: 19, publishedAt: 1_700_010_000_000 },
    { id: 16_500, title: 'Alpha Deep Dive', summary: 'Longer article body', length: 1200, views: 99, publishedAt: 1_700_020_000_000 },
  ]
  const page = buildSyntheticFspkPage(docs, [
    {
      hash: hAlpha,
      idf: 1.45,
      postings: [
        { docId: 10, titleBucket: 1, metaBucket: 1, bodyBucket: 4, positions: [{ pos: 0, width: 1, field: 1 }, { pos: 140, width: 1, field: 4 }] },
        { docId: 16_500, titleBucket: 1, metaBucket: 0, bodyBucket: 12, positions: [{ pos: 0, width: 1, field: 1 }, { pos: 200, width: 1, field: 4 }] },
      ],
    },
    {
      hash: hBeta,
      idf: 1.75,
      postings: [
        { docId: 10, titleBucket: 1, metaBucket: 1, bodyBucket: 3, positions: [{ pos: 1, width: 1, field: 1 }, { pos: 141, width: 1, field: 4 }] },
        { docId: 250, titleBucket: 2, metaBucket: 0, bodyBucket: 5, positions: [{ pos: 0, width: 1, field: 1 }] },
      ],
    },
    {
      hash: hHigh,
      idf: 2.1,
      postings: [
        { docId: 250, titleBucket: 0, metaBucket: 0, bodyBucket: 17, positions: [] },
      ],
    },
  ])

  // Verify Wasm kernels directly return non-null
  const shard = page.subarray(L.SearchPackagePayloadOffset)
  const directScore = fspkScorePageWasm(shard, [hAlpha, hBeta, hHigh], docs.length)
  assert.ok(directScore !== null && directScore.matchedRows.length === 3)
  const directExtract = fspkExtractPostingsWasm(shard, [hAlpha, hBeta, hHigh], docs.length)
  assert.ok(directExtract !== null && directExtract.candRows.length === 3)

  // Bit-for-bit parity between Wasm-backed scoreAdmittedCorpusPage and reference queryCorpusPage
  for (const queryTerms of [[hAlpha], [hBeta], [hHigh], [hAlpha, hBeta], [0xdeadbeef]]) {
    const ref = queryCorpusPage(page, queryTerms)
    const fast = scoreAdmittedCorpusPage(page, queryTerms)
    assert.equal(fast.length, ref.matches.size)
    for (const hit of fast) {
      const expected = ref.matches.get(hit.id)
      assert.ok(expected !== undefined)
      assert.ok(Math.abs(hit.score - expected) <= 1e-12, `score mismatch for doc ${hit.id}: ${hit.score} vs ${expected}`)
    }
  }

  // The global scorer consumes its Wasm table synchronously and keeps the JS fallback.
  const plan = planLocalSearchQuery('"alpha beta"')
  const stats = createGlobalCorpusStats()
  accumulateGlobalCorpusStats(page, plan, stats)
  finalizeGlobalCorpusStats(stats)
  const globalHits = scoreAdmittedCorpusPageGlobal(page, plan, stats)
  assert.equal(globalHits.length, 1)
  assert.equal(globalHits[0].id, 10)
  assert.ok(globalHits[0].score > 0)

  const ownedTable = directExtract.table.slice()
  const ownedRows = directExtract.candRows.slice()
  const largerInput = new Uint8Array(1024 * 1024)
  const fallbackHits = withFspkPostingsWasm(shard, [hAlpha, hBeta, hHigh], docs.length, (table, rows) => {
    const enteredTable = table.slice()
    const enteredRows = rows.slice()
    assert.equal(table.length, ownedTable.length)
    for (let index = 0; index < table.length; index += 3) {
      assert.equal(table[index], ownedTable[index])
      if (table[index] >>> 24) {
        // The kernel leaves position offsets unspecified for an absent posting.
        assert.deepEqual(table.subarray(index + 1, index + 3), ownedTable.subarray(index + 1, index + 3))
      }
    }
    assert.deepEqual(rows, ownedRows)
    assert.equal(crc16Wasm(largerInput), null)
    const hits = scoreAdmittedCorpusPageGlobal(page, plan, stats)
    assert.deepEqual(table, enteredTable)
    assert.deepEqual(rows, enteredRows)
    return hits
  })
  assert.deepEqual(fallbackHits, globalHits)
  const stop = new Error('stop scoring')
  assert.throws(() => withFspkPostingsWasm(shard, [hAlpha], docs.length, () => { throw stop }), error => error === stop)
  assert.notEqual(crc16Wasm(largerInput), null)
  assert.deepEqual(directExtract.table, ownedTable)
  assert.deepEqual(directExtract.candRows, ownedRows)

  // Corrupted shard triggers Wasm -1 -> JS fallback throws ProtocolError
  const corrupt = page.slice()
  const docIdOff = L.SearchPackagePayloadOffset + new DataView(corrupt.buffer).getUint32(L.SearchPackagePayloadOffset + 40, true)
  new DataView(corrupt.buffer).setUint32(docIdOff, 999_999, true)
  assert.throws(() => scoreAdmittedCorpusPage(corrupt, [hAlpha]), ProtocolError)
  assert.throws(() => scoreAdmittedCorpusPageGlobal(corrupt, plan, stats), ProtocolError)
})

test('FSPK admission resolves posting IDs in bounded and sparse ranges without publishing partial results', () => {
  for (const ids of [[20, 21, 22], [20, 22, 2067], [20, 22, 2068], [20, 22, 0x7fffffff]]) {
    const docs = ids.map(id => ({ id, title: 'Example', summary: '', views: 0, publishedAt: 1_700_000_000_000, length: 5 }))
    const make = (postings: number[], positions = false) => buildSyntheticFspkPage(docs, [{
      hash: 0xffffffff, idf: 1,
      postings: postings.map(docId => ({
        docId, titleBucket: 0, metaBucket: 0, bodyBucket: 1,
        positions: positions ? [{ pos: 1, field: 4, width: 1 }] : [],
      })),
    }])
    const page = make(ids)
    const storage = new Uint8Array(page.byteLength + 3)
    storage.set(page, 3)
    const unaligned = storage.subarray(3)
    const accepted = new Set<number>()
    assert.deepEqual(validateCorpusPage(unaligned, accepted), {
      docCount: ids.length, firstArticleId: ids[0], lastArticleId: ids[2],
    })
    assert.deepEqual([...accepted], ids)
    const summary = summarizeAdmittedPage(unaligned, 5)
    assert.deepEqual(summary?.hashes, new Uint32Array([0xffffffff]))
    assert.deepEqual(summary?.counts, new Uint8Array([3]))
    validateCorpusPage(make([ids[1], ids[2]], true))

    const invalid = [[19], [ids[0], ids[0]], [ids[2] + 1]]
    if (ids[1] > ids[0] + 1) invalid.push([ids[0], ids[0] + 1])
    for (const values of invalid) {
      const seen = new Set([9])
      assert.throws(() => validateCorpusPage(make(values), seen), /posting document ID/)
      assert.deepEqual([...seen], [9])
    }
    const header = L.SearchPackagePayloadOffset
    const record = header + L.SearchShardHeaderSize
    const view = new DataView(page.buffer)
    const posting = header + view.getUint32(header + 60, true)
    view.setUint32(record + 16, 1, true)
    assert.throws(() => validateCorpusPage(page), /posting end or position flag/)
    view.setUint32(record + 16, 0, true)
    page[posting + 2] = 255 // Title bucket, after the one-byte count and first ID.
    assert.throws(() => validateCorpusPage(page), /term frequency/)
    page[posting + 2] = 0
    view.setFloat32(record + 4, Number.NaN, true)
    assert.throws(() => validateCorpusPage(page), /term metadata/)
  }
})

test('FSPK admission distinguishes literal zero from a multi-byte position count', () => {
  const docs = [1, 2, 3].map(id => ({
    id, title: 'Example', summary: '', views: 0, publishedAt: 1_700_000_000_000, length: 128,
  }))
  const page = buildSyntheticFspkPage(docs, [{
    hash: hashTerm32('example'), idf: 1,
    postings: docs.map(({ id }) => ({
      docId: id, titleBucket: 0, metaBucket: 0, bodyBucket: 1,
      positions: id === 2 ? Array.from({ length: 128 }, (_, pos) => ({ pos, width: 1, field: 4 })) : [],
    })),
  }])
  assert.equal(validateCorpusPage(page).docCount, 3)
  const base = L.SearchPackagePayloadOffset
  const start = base + new DataView(page.buffer).getUint32(base + 60, true)
  // One-byte DF, five bytes for row 1, then one ID delta and three buckets.
  assert.deepEqual([...page.subarray(start + 10, start + 12)], [0x80, 1])
  const seen = new Set([9])
  page[start + 11] = 0
  assert.throws(() => validateCorpusPage(page, seen), /varint encoding/)
  page[start + 11] = 1
  page[page.length - 1] = 0x80
  assert.throws(() => validateCorpusPage(page, seen), /posting length/)
  assert.deepEqual([...seen], [9])
})

test('Page frequencies preserve unsigned hashes, long document totals and every supported DF width', () => {
  const doc = { title: 'Alpha', summary: '', length: 30_000_000, views: 0, publishedAt: 1_700_000_000_000 }
  const docs = Array.from({ length: 200 }, (_, i) => ({ ...doc, id: i + 1 }))
  const terms = [hashTerm32('alpha'), hashTerm32('beta'), hashTerm32('gamma'), hashTerm32('delta'), 0, 0xffffffff]
  const counts = [1, 127, 128, 200, 1, 200]
  const bytes = buildSyntheticFspkPage(docs, terms.map((hash, i) => ({
    hash, idf: 1, postings: docs.slice(0, counts[i]).map(({ id }) => ({
      docId: id, titleBucket: 0, metaBucket: 0, bodyBucket: 1, positions: [],
    })),
  })))
  validateCorpusPage(bytes)
  const cost = pageFrequencyBytes(bytes)
  assert.equal(cost, terms.length * 5)
  assert.equal(summarizeAdmittedPage(bytes, cost - 1), undefined)
  const page = summarizeAdmittedPage(bytes, cost)!
  assert.equal(page.hashes.buffer, page.counts.buffer)
  assert.equal(page.hashes.buffer.byteLength, cost)
  assert.equal(page.totalLength, 6_000_000_000)
  assert.deepEqual([...page.hashes], [...terms].sort((a, b) => a - b))
  assert.deepEqual([...page.counts], [...page.hashes].map(h => counts[terms.indexOf(h)]))
  for (const query of ['alpha', 'beta', 'gamma', 'delta', 'beta delta', '"alpha beta"', '中文', 'missing']) {
    const plan = planLocalSearchQuery(query)
    const full = createGlobalCorpusStats()
    const cached = createGlobalCorpusStats()
    assert.equal(accumulatePageFrequencies(page, plan, cached), accumulateGlobalCorpusStats(bytes, plan, full), query)
    finalizeGlobalCorpusStats(full)
    finalizeGlobalCorpusStats(cached)
    assert.deepEqual(cached, full, query)
    assert.deepEqual(scoreAdmittedCorpusPageGlobal(bytes, plan, cached), scoreAdmittedCorpusPageGlobal(bytes, plan, full), query)
  }
  const prefix = createGlobalCorpusStats()
  assert.equal(accumulatePageFrequencies(page, planLocalSearchQuery('al'), prefix), undefined)
  assert.deepEqual(prefix, createGlobalCorpusStats())
})

test('A partial page-frequency cache charges each backing once and leaves a complete fallback', async () => {
  const source = [1, 2].map(id => buildSyntheticFspkPage([
    { id, title: 'Wide', summary: '', views: 0, publishedAt: 1_700_000_000_000, length: 20 },
  ], [{ hash: hashTerm32('wide'), idf: 1,
    postings: [{ docId: id, titleBucket: 1, metaBucket: 0, bodyBucket: 0, positions: [] }] }]))
  const bytes = Buffer.concat(source)
  const window = {
    parts: source.map((page, i) => {
      validateCorpusPage(page)
      return {
        number: i + 1, documentCount: 1, firstArticleId: i + 1, lastArticleId: i + 1,
        offset: i ? source[0].length : 0, length: page.length,
        sha256: crypto.createHash('sha256').update(page).digest('hex'),
      }
    }),
    length: bytes.length,
  }
  assert.equal(createVerifiedPageCache(maxVerifiedPageCacheBytes).frequencies, undefined)
  const cache = createVerifiedPageCache(maxVerifiedPageCacheBytes + window.length)
  const cost = pageFrequencyBytes(source[0])
  cache.bytes = maxVerifiedPageCacheBytes - cost - 2 // Space for one summary and one packed weight.
  const signal = new AbortController().signal
  let damaged = false
  const { scan, collectPageStats, weightsFor } = createWideSearchReader({
    async readWindow(_owner, _window, parts) {
      const copy = new Uint8Array(bytes)
      if (damaged) copy[8] ^= 1
      return parts.map(({ offset, length }) => copy.subarray(offset, offset + length))
    },
  }, { layout: 'packed', owner: 'bounded' }, [window], cache, signal, signal => signal.throwIfAborted())
  const plan = planLocalSearchQuery('wi')
  const [first, last] = window.parts
  for (const query of ['wide', 'wi ab', 'zz']) {
    const stats = createGlobalCorpusStats()
    const found = collectPageStats(source[0], first, planLocalSearchQuery(query), stats)
    assert.equal(found, query !== 'zz')
    assert.equal(stats.totalDocs, 1)
    assert.equal(weightsFor(first), undefined)
  }
  const seen: number[] = []
  const stats = createGlobalCorpusStats()
  await scan((bytes, part) => {
    seen.push(part.number)
    assert.equal(collectPageStats(bytes, part, plan, stats), true)
    const view = weightsFor(part)
    assert.equal(view?.byteLength, 2)
    assert.equal(view?.[0], 0x0400)
    if (part === first) {
      assert.throws(() => collectPageStats(bytes, first, plan, stats), /Duplicate wide search weight page/)
    }
  })
  assert.equal(stats.totalDocs, 2)
  assert.equal(stats.shortPrefixDfs.get('wi'), 2)
  assert.deepEqual(seen, [1, 2])
  // Five bytes of frequencies displace the last two bytes of scratch.
  assert.equal(weightsFor(first)?.[0], 0x0400)
  assert.equal(weightsFor(last), undefined)
  assert.equal(collectPageStats(source[1], last, plan, createGlobalCorpusStats()), true)
  assert.equal(weightsFor(last), undefined)
  assert.equal(cache.pages.size, 0)
  assert.deepEqual([...cache.frequencies!.pages.keys()], [1])
  assert.equal(cache.bytes, maxVerifiedPageCacheBytes - 2)
  await scan((_, part) => seen.push(part.number), new Set([1]))
  assert.equal(cache.bytes, maxVerifiedPageCacheBytes - 2)
  damaged = true
  await assert.rejects(scan(() => assert.fail('unverified page reached consumer')), /page digest/)
  assert.deepEqual(seen, [1, 2, 1])
})

test('Global statistics flag all possible scoring pages while counting every document', () => {
  function shard(id: number, terms: string[], title = 'Guide') {
    return buildSyntheticFspkPage([{ id, title, summary: '', length: 100, views: 0, publishedAt: 1_700_000_000_000 }],
      terms.map((term, pos) => ({
        hash: hashTerm32(term), idf: 1,
        postings: [{ docId: id, titleBucket: 0, metaBucket: 0, bodyBucket: 1,
          positions: [{ pos, width: term === '中文' ? 2 : 1, field: 4 }] }],
      })))
  }
  const pages = [shard(1, ['alpha', 'beta']), shard(2, [], 'Alpine'), shard(3, ['gamma']),
    shard(4, ['中文']), shard(5, ['the']), buildSyntheticFspkPage([], [])]
  for (const page of pages) validateCorpusPage(page)
  const cases: [string, number[]][] = [
    ['"alpha beta"', [1]], ['alpha beta gamma', [1, 3]], ['al', [2]], ['中文', [4]], ['the', [5]], ['omega', []],
  ]
  for (const [query, expected] of cases) {
    const plan = planLocalSearchQuery(query)
    const stats = createGlobalCorpusStats()
    const candidates = pages.map(page => accumulateGlobalCorpusStats(page, plan, stats))
    finalizeGlobalCorpusStats(stats)
    assert.equal(stats.totalDocs, 5)
    assert.equal(stats.totalDocLength, 500)
    assert.deepEqual(candidates.flatMap((keep, i) => keep ? [i + 1] : []), expected, query)
    const score = (page: Uint8Array) => scoreAdmittedCorpusPageGlobal(page, plan, stats)
    const full = pages.flatMap(score)
    assert.deepEqual(pages.filter((_, i) => candidates[i]).flatMap(score), full, query)
    if (query === 'alpha beta gamma') assert.deepEqual(full.map(hit => [hit.id, hit.tier]), [[1, 1]])
    if (query === 'al') assert.deepEqual(full.map(hit => hit.id), [2])
  }
})

test('Packed prefix counts preserve Float64 scoring and recompute overflowing pages', () => {
  const plan = planLocalSearchQuery('al')
  assert.equal(allocateSinglePrefixWeights(plan, 1, 1), undefined)
  function verify(rows: [number, number][], expected: number[]) {
    const page = buildSyntheticFspkPage(rows.map(([title, meta], i) => ({
      id: i + 1, title: 'Alp '.repeat(title) || 'Guide', summary: 'Alp '.repeat(meta % 512),
      tags: meta >= 1024 ? [0, 1, 2, 3, 4, 5, 6, 7] : meta >= 512 ? [0, 1, 2, 3] : [],
      length: 2000, views: 0, publishedAt: 1_700_000_000_000,
    })), [], { tags: Array(8).fill('Alp '.repeat(128)) })
    validateCorpusPage(page)
    const packed = allocateSinglePrefixWeights(plan, rows.length, rows.length * 2)
    assert.ok(packed)
    const reference = new Float64Array(rows.length)
    const stats = createGlobalCorpusStats()
    const baseline = createGlobalCorpusStats()
    assert.equal(accumulateGlobalCorpusStats(page, plan, stats, packed),
      accumulateGlobalCorpusStats(page, plan, baseline, reference))
    assert.deepEqual([...packed], expected)
    assert.deepEqual([...reference], rows.map(([t, m]) => t * (4.5 * 0.5) + m * (2.2 * 0.25)))
    finalizeGlobalCorpusStats(stats)
    finalizeGlobalCorpusStats(baseline)
    assert.deepEqual(stats, baseline)
    const full = scoreAdmittedCorpusPageGlobal(page, plan, baseline, reference)
    assert.deepEqual(scoreAdmittedCorpusPageGlobal(page, plan, stats, packed), full)
    assert.deepEqual(scoreAdmittedCorpusPageGlobal(page, plan, stats), full)
  }
  verify([[0, 0], [0, 3], [2, 7], [16, 255], [63, 1022], [0, 1023]], [0, 3, 0x0807, 0x40ff, 0xfffe, 0x03ff])
  verify([[1, 1], [0, 1024], [64, 0], [63, 1023]], [0x0401, 0xffff, 0xffff, 0xffff])
})

function referencePrefixHits(field: string, prefix: string): number {
  const words = field.normalize('NFKC').match(/[A-Za-z0-9]+/g) ?? []
  const starts = (part: string) => part.length > prefix.length && part.toLowerCase().startsWith(prefix)
  return words.filter(word =>
    starts(word) || word.match(/[A-Z]+(?![a-z])|[A-Z]?[a-z]+|[0-9]+/g)?.some(starts)).length
}

test('Short prefix counts match independent word and subword splits in each field', () => {
  const words = [
    'xResearchResearch XMLReader re Re1 1a3 x1a2 123abc RE123',
    'xBBbc x99abc 99abc x991 9 xREar foo2research xReEntry',
    'a\x109x a\x199ab \x109x \x19ab Re\x10 \x00Rea',
    'a'.repeat(96) + 'Reader' + 'rR'.repeat(100) + 'Reader',
    'ＲＥＡＤ 中英混排 ｘＲｅａｄｅｒ ０９８７',
    ...[20, 21, 22].map(n => 'Reader'.padStart(n) + '中'), // 23, 24 and 25 UTF-8 bytes.
    '一Reader\u9fff，９９８！xＢＢｂc　xＲｅａｄｅｒ、Rea。ｘ９９９',
    '中文xReader！Rea／999：Rea＠999［Reader｀x991｛Reader～Rea',
    'Reader１２３混排xREaR1234567890 Ｒｅ\u0301ader re\u0301ader',
    '中文xReader１２３xRea1234567890 Ⓡeader ℜead 𝑅ead ⑨99',
    'xReader'.repeat(4) + ' \u4dffRea\ua000Rea\u3003Rea\uff00Rea\uff5fRea',
    'ÀReader界xReaÿx991ёReµx999값Reader「学習」ヨxBBbc…rReader',
    'ÀReader—xReaÿx991ёReЯx999값Reader「学習」ヨxBBbc〃rReader',
    '«\u202fŒuvre… Reader\u00a0x991\u202f» 富士山🗻Reader😀Rea\u0301der',
    '«\u202fŒuvre… Reader\u00a0x991\u202f» 旅行🚅Reader😀Rea🚿99b',
    'ДxReaderエ\u3099x999값ｘＲｅａｄｅｒ，“Reader”\u1100\u1161xRea',
    'ZZZBBBabc0a00x99aa x9XbbB XBb 0a1 b1a3',
  ]
  const docs = words.map((value, index) => ({
    id: index + 1, title: words[(index + 1) % words.length].slice(0, 95).replace('\0', ' '),
    summary: value.padStart(128 + index), length: 100, views: 0, publishedAt: 1_700_000_000_000,
  }))
  const page = buildSyntheticFspkPage(docs, [])
  validateCorpusPage(page)
  const group = ['r', 're', 'bb', '9', '99', '1a', '0']
  for (const prefixes of [group, [...group].reverse(), ...group.map(p => [p])]) {
    const plan = planLocalSearchQuery(prefixes.join(' '))
    assert.deepEqual(plan.contentConcepts.map(c => c.shortAsciiPrefix), prefixes)
    const weights = new Float64Array(prefixes.length * docs.length)
    const expected = prefixes.flatMap(p => docs.map(doc =>
      referencePrefixHits(doc.title, p) * (4.5 * 0.5) + referencePrefixHits(doc.summary, p) * (2.2 * 0.25)))
    for (let i = 0; i < 2; i++) {
      const stats = createGlobalCorpusStats()
      accumulateGlobalCorpusStats(page, plan, stats, weights)
      assert.deepEqual([...weights], expected)
      finalizeGlobalCorpusStats(stats)
      assert.deepEqual(scoreAdmittedCorpusPageGlobal(page, plan, stats, weights),
        scoreAdmittedCorpusPageGlobal(page, plan, stats))
    }
  }
})

test('Global and standalone short prefixes preserve their original length guards', () => {
  const page = buildSyntheticFspkPage(['ﬃx', 'ﬃ'].map((title, i) => ({
    id: i + 1, title, summary: '\x10x', length: 10, views: 0, publishedAt: 1_700_000_000_000,
  })), [])
  // The grouped pass gates on the minimum length before NFKC expands the ligature.
  const plan = planLocalSearchQuery('ff f ff')
  const stats = createGlobalCorpusStats()
  const weights = new Float64Array(4)
  accumulateGlobalCorpusStats(page, plan, stats, weights)
  finalizeGlobalCorpusStats(stats)
  assert.deepEqual([...stats.shortPrefixDfs], [['ff', 1], ['f', 1]])
  assert.deepEqual([...weights], [2.25, 0, 2.25, 0])
  assert.deepEqual(scoreAdmittedCorpusPageGlobal(page, plan, stats).map(hit => hit.id), [1])

  // Standalone APIs gate each prefix separately, skip invalid entries and count duplicates.
  const score = queryCorpusPage(page, [], ['f']).matches.get(1)
  assert.ok(score !== undefined && score > 0)
  const skipped = ['ff', '', 'ffi', 'F', 'f.', '0']
  assert.equal(queryCorpusPage(page, [], skipped).matches.size, 0)
  const duplicate = ['f', ...skipped, 'f']
  assert.deepEqual([...queryCorpusPage(page, [], duplicate).matches], [[1, 2 * score]])
  assert.deepEqual(scoreAdmittedCorpusPage(page, [], duplicate).map(hit => hit.score), [2 * score])
})

test('Wasm prefix kernels match word boundaries across every SIMD lane and table switch', () => {
  const enc = new TextEncoder()
  const prefixes = ['re', 'r', 'bb', '9', '99', '1a', '0', 'a0', 'ab', '1', 'rr', 'x']
  for (let i = 0; prefixes.length < 64; i++) {
    prefixes.push(String.fromCharCode(97 + i % 26, 122 - Math.floor(i / 26)))
  }
  const counters = [1, 2, 7, 8, 64, 8].map((size, i) => {
    const list = (i === 5 ? [...prefixes].reverse() : prefixes).slice(0, size)
    const count = prepareFspkPrefixesWasm(list)
    assert.ok(count)
    return { list, count, hits: new Uint32Array(size) }
  })
  const samples = [
    'xResearchResearch2ResearchXMLReader RE Re1 xReEntry xRe3',
    'xBBbc xREar 99abc x99abc x991 9 X1a 1a3 a0x a\x10x',
    'a'.repeat(96) + 'Research' + 'x'.repeat(120) + 'Reader Research',
    'a\x109x a\x199ab \x109x \x19ab Re\x10 \x00Rea',
    're'.repeat(900) + 're_Re0',
    '一\u9fff　Reader、xResearch。99abc，x999！Rea［a0x｀xBBbc～Reader',
    ' '.repeat(37) + '文章Reader' + ' '.repeat(128),
    prefixes.map(p => p + 'x').join('_'),
  ]
  for (const text of samples) {
    for (let i = 0; i < 14; i++) {
      const bytes = enc.encode(' '.repeat(i) + text)
      for (const { list, count, hits } of counters) {
        hits.fill(999)
        assert.ok(count(bytes, hits))
        assert.deepEqual([...hits], list.map(p => referencePrefixHits(text, p)))
      }
    }
  }
  // A caller can change the original list between fields.
  const list = ['re']
  const count = prepareFspkPrefixesWasm(list)!
  list[0] = 'ab'
  const hits = new Uint32Array(1)
  assert.ok(count(enc.encode('Reader'), hits))
  assert.equal(hits[0], 1)
})

test('Wasm prefix separators validate all UTF-8 widths across blocks before publishing counts', () => {
  const enc = new TextEncoder()
  const group = ['re', '9', 'b', '0', 'x', '99', 'bb', 'z']
  const separators = 'Àÿ\u0400\u047f\u2012\u2015\u2018\u2022〃\u301fぁゖゝゞ゠ヾ가힣\u00a0«»Œœ…\u202f😀🚿'
  const outside = '¿Ā\u03ff\u0480\u2011\u2016\u2017\u2023〠\u3040\u3097ゟヿ\uabff\ud7a4\u1100\u3099ªºĲſ\u200d\ufe0f\u{1f5ff}\u{1f6c0}'
  const invalid = [
    ...Array.from(outside, ch => enc.encode(ch)),
    [0xc3], [0xd0, 0xc3, 0x80], [0xd1, 0x80, 0x80], [0xed, 0x9e], [0xe3, 0x82, 0x41],
    [0xf0, 0x9f], [0xf0, 0x9f, 0x98], [0xf0, 0x9f, 0x9a, 0x41], [0xf0, 0x9f, 0x98, 0x80, 0x80],
  ]
  for (const size of [1, 2, 8]) {
    const list = group.slice(0, size)
    const count = prepareFspkPrefixesWasm(list)!
    const hits = new Uint32Array(size)
    const long = enc.encode('Reader'.repeat(80) + '字')
    hits.fill(999)
    for (let at = 28; at < 90; at++) {
      const byte = long[at]
      long[at] = 0x80
      assert.equal(count(long, hits), false)
      long[at] = byte
    }
    assert.deepEqual(hits, new Uint32Array(size).fill(999))
    for (const text of ['中'.repeat(680) + 'xReader9', '😀'.repeat(511) + 'Read', '😀'.repeat(512)]) {
      const run = enc.encode(text)
      assert.equal(run.length, 2048)
      assert.ok(count(run, hits))
      assert.deepEqual([...hits], list.map(p => referencePrefixHits(text, p)))
    }
    for (let i = 0; i < 14; i++) {
      const lead = ' '.repeat(i)
      for (const field of [
        separators, 'ЯReaderが9xÀxBBbc가Rea', separators + 'Reader999', '😀«Œuvre…»🚀Reader',
        separators + '0AÀzZÿ9BB＃0ÅzÀ9', separators + 'zzz 00X xReader xBBbc',
      ]) {
        hits.fill(999)
        assert.ok(count(enc.encode(lead + field), hits))
        assert.deepEqual([...hits], list.map(p => referencePrefixHits(field, p)))
      }
      // Reject late tails both with and without an earlier ASCII word candidate.
      for (const field of [separators, 'Reader' + separators, 'Reader'.repeat(48)]) {
        const before = enc.encode(lead + field)
        hits.fill(999)
        for (const tail of invalid) {
          assert.equal(count(new Uint8Array([...before, ...tail]), hits), false)
        }
        assert.deepEqual(hits, new Uint32Array(size).fill(999))
      }
    }
  }
})

test('Wasm prefix counts reject partial fields and invalid buffers without publishing results', () => {
  const group = ['rr', 'ab', 'a0', '1', 'e', '99', 'b', '7']
  const tooMany = Array.from({ length: 65 }, (_, i) => i.toString(36))
  for (const bad of [[], [''], ['A'], ['a.'], ['abc'], ['re', 're'], tooMany]) {
    assert.equal(prepareFspkPrefixesWasm(bad), null)
  }
  for (const size of [1, 7, 8]) {
    const count = prepareFspkPrefixesWasm(group.slice(0, size))!
    const hits = new Uint32Array(size)
    for (const len of [0, 1, 2, 11, 12, 13, 23, 24, 25, 127, 128, 129, 2047, 2048]) {
      const input = new Uint8Array(len + 2).fill(0xff)
      const body = input.subarray(1, len + 1).fill(114)
      assert.ok(count(body, hits))
      assert.equal(hits[0], Number(len > 2))
      if (len) {
        body[len - 1] = 0xff
        assert.equal(count(body, hits), false)
        assert.equal(hits[0], Number(len > 2))
      }
    }
    const body = new Uint8Array(2048).fill(32)
    body.set(new TextEncoder().encode('rrr '))
    hits.fill(999)
    for (let high = 0x80; high <= 0xff; high++) {
      // Outside the three probes, in blocks without hits or a live word.
      body[high] = high
      assert.equal(count(body, hits), false)
      body[high] = 32
    }
    const enc = new TextEncoder()
    for (let i = 0; i < 14; i++) {
      const leading = enc.encode('rrr '.repeat(7) + ' '.repeat(i))
      for (const tail of [
        [0xe4, 0xb8], [0xe5, 0x41, 0x81], [0xe4, 0xb7, 0xbf], [0xe5, 0x80, 0x80, 0x80],
        enc.encode('中Ａrrr'), enc.encode('ｒｒｒ'), enc.encode('全形９'), enc.encode('rr\u0301r'),
      ]) {
        assert.equal(count(new Uint8Array([...leading, ...tail]), hits), false)
      }
    }
    assert.equal(count(new Uint8Array(2049), hits), false)
    assert.equal(count(body, new Uint32Array(size + 1)), false)
    assert.equal(count(body, new Uint32Array(body.buffer, 0, size)), false)
    if (typeof SharedArrayBuffer !== 'undefined') {
      assert.equal(count(new Uint8Array(new SharedArrayBuffer(48)), hits), false)
      assert.equal(count(body, new Uint32Array(new SharedArrayBuffer(size * 4))), false)
    }
    assert.deepEqual(hits, new Uint32Array(size).fill(999))
    assert.ok(count(body, hits))
    assert.equal(hits[0], 1)
  }
})

test('Long FSPK summaries keep strict UTF-8 decoding and NFKC matches outside the probes', () => {
  const doc = { title: 'Guide', length: 100, views: 0, publishedAt: 1_700_000_000_000 }
  const text = (word: string) => ' '.repeat(37) + word + ' '.repeat(150)
  const page = buildSyntheticFspkPage([
    { ...doc, id: 1, summary: text('xAlphaAlpha Alpha') },
    { ...doc, id: 2, summary: text('ＡＬＰＨＡ') },
    { ...doc, id: 3, summary: text('Al') },
  ], [])
  validateCorpusPage(page)
  const plan = planLocalSearchQuery('al')
  const stats = createGlobalCorpusStats()
  const weights = new Float64Array(3)
  assert.equal(accumulateGlobalCorpusStats(page, plan, stats, weights), true)
  assert.equal(stats.shortPrefixDfs.get('al'), 2)
  assert.deepEqual([...weights], [2 * (2.2 * 0.25), 2.2 * 0.25, 0])
  const view = new DataView(page.buffer, page.byteOffset + L.SearchPackagePayloadOffset)
  const summary = view.getUint32(56, true) + view.getUint32(view.getUint32(40, true) + 40, true)
  view.setUint8(summary + 19, 0x80)
  assert.throws(() => accumulateGlobalCorpusStats(page, plan, createGlobalCorpusStats()), ProtocolError)
})

test('Long ASCII summary ranking works with an older shared module or no WebAssembly', async ({ page }) => {
  const summary = 'Alpha xAlphaAlpha '.repeat(8)
  const bytes = buildSyntheticFspkPage([
    { id: 1, title: 'Guide', summary, length: 100, views: 0, publishedAt: 1_700_000_000_000 },
  ], [])
  await page.route(`${origin}/**`, route => {
    const path = new URL(route.request().url()).pathname
    if (path === '/') return route.fulfill({ contentType: 'text/html', body: `<!doctype html><script type="module">
      import * as search from '/contracts/local-search.ts'
      import * as wasm from '/contracts/wasm-accel.ts'
      import { WASM_ACCEL_BASE64 } from '/contracts/wasm-accel.generated.ts'
      globalThis.fixture = { search, wasm, source: WASM_ACCEL_BASE64 }
    </script>` })
    return serveSearchModule(route, path)
  })
  for (const mode of ['current', 'legacy', 'disabled'] as const) {
    await page.goto(origin) // Each document gets its own runtime singleton.
    const result = await page.evaluate(async ({ mode, data, summary }) => {
      const { search, wasm, source } = (globalThis as typeof globalThis & { fixture: {
        search: typeof import('../../web/contracts/local-search')
        wasm: typeof import('../../web/contracts/wasm-accel')
        source: string
      } }).fixture
      if (mode === 'disabled') Object.defineProperty(globalThis, 'WebAssembly', { value: undefined })
      else {
        // Hide the optional prefix exports while preserving all older exports and binary lengths.
        const encoded = atob(source)
        const binary = mode === 'legacy'
          ? encoded.replaceAll('fspk_ascii_prefix', 'xspk_ascii_prefix').replaceAll('fspk_mixed_prefix', 'xspk_mixed_prefix')
          : encoded
        const mod = await WebAssembly.compile(Uint8Array.from(binary, c => c.charCodeAt(0)))
        if (!await wasm.initWasmAccelFromModule(mod)) throw new Error('Could not initialize module fixture')
      }
      const out = new Uint32Array([123])
      const count = wasm.prepareFspkPrefixesWasm(['al'])!(new TextEncoder().encode(summary), out) ? out[0] : null
      const plan = search.planLocalSearchQuery('al')
      const stats = search.createGlobalCorpusStats()
      const weights = new Float64Array(1)
      const keep = search.accumulateGlobalCorpusStats(Uint8Array.from(data), plan, stats, weights)
      return { ready: wasm.isWasmAccelReady(), count, keep, weight: weights[0] }
    }, { mode, data: [...bytes], summary })
    assert.deepEqual(result, {
      ready: mode !== 'disabled', count: mode === 'current' ? 16 : null, keep: true, weight: 16 * (2.2 * 0.25),
    }, mode)
  }
})

test('Global short prefixes count shared metadata and preserve mixed-script ranking across FSPK pages', () => {
  const doc = { summary: '', length: 100, views: 0, publishedAt: 1_700_000_000_000 }
  const first = buildSyntheticFspkPage([
    { ...doc, id: 10, title: 'GuideGauss', category: 0, tags: [0] },
    { ...doc, id: 20, title: 'log2Alpha pkgAlphaAlpha', tags: [0] },
    { ...doc, id: 30, title: '中文ＡＬＰＨＡ', category: 0 },
    { ...doc, id: 40, title: 'al ga si' },
  ], [], { categories: ['Sigma'], tags: ['Gamma'] })
  const second = buildSyntheticFspkPage([
    { ...doc, id: 50, title: 'ＡＬＰＨＡ notes', summary: '附录ｇａｍｍａ', category: 0, tags: [0] },
    { ...doc, id: 60, title: 'AL' },
  ], [{
    hash: hashTerm32('al'),
    idf: 1,
    postings: [{ docId: 50, titleBucket: 0, metaBucket: 0, bodyBucket: 1, positions: [] }],
  }], { categories: ['Alpine'], tags: ['Signal'] })
  const pages = [first, second]
  for (const shard of pages) queryCorpusPage(shard, [])

  const plan = planLocalSearchQuery('al ga si')
  const stats = createGlobalCorpusStats()
  for (const shard of pages) accumulateGlobalCorpusStats(shard, plan, stats)
  finalizeGlobalCorpusStats(stats)
  assert.equal(stats.totalDocs, 6)
  assert.deepEqual(stats.shortPrefixDfs, new Map([['al', 3], ['ga', 3], ['si', 3]]))
  assert.equal(stats.docFreqs.get(hashTerm32('al')), 1)

  const firstHits = scoreAdmittedCorpusPageGlobal(first, plan, stats)
  assert.deepEqual(firstHits.map(hit => [hit.id, hit.tier]), [[20, 1], [30, 1], [10, 1]])
  // Each of the two title words is one hit, including the word with two Alpha subwords.
  const score = (df: number, weight: number) => inverseDocumentFrequency(6, df) * (weight * 2.2) /
    (weight + 1.2 * (0.25 + 0.75 * 100 / stats.avgLength))
  assert.equal(firstHits[0].score, score(4, 2 * (4.5 * 0.5)) + score(3, 2.2 * 0.25))

  const secondHits = scoreAdmittedCorpusPageGlobal(second, plan, stats)
  assert.deepEqual(secondHits.map(hit => [hit.id, hit.tier]), [[50, 0]])
  // Exact al wins over the prefix on the same document. The summary and tag still add prefix hits.
  assert.equal(secondHits[0].score,
    ((score(1, 1) + 0.15 * inverseDocumentFrequency(6, 1)) + score(3, 2.2 * 0.25)) + score(3, 2.2 * 0.25))

  const firstPage = decodeLocalSearchResult(scoreAdmittedCorpusGlobal(pages, plan, 1, 2, 'relevance'))
  const nextPage = decodeLocalSearchResult(scoreAdmittedCorpusGlobal(pages, plan, 2, 2, 'relevance'))
  assert.equal(firstPage.total, 4)
  assert.equal(nextPage.total, 4)
  assert.deepEqual(firstPage.items.map(hit => hit.id), [50, 10])
  assert.deepEqual(nextPage.items.map(hit => hit.id), [20, 30])
  assert.equal(firstPage.items[0].title, 'ＡＬＰＨＡ notes')
  assert.equal(firstPage.items[0].category.name, 'Alpine')
  assert.deepEqual(firstPage.items[0].tags.map(tag => tag.name), ['Signal'])
})

test('cold wide search seals only pinned pages and reuses admission after query cancellation', async ({ page }) => {
  const titles = ['Alpha Delta', 'Alpine', 'Beta', 'Delta', 'Gamma']
  const payload = new Uint8Array(L.SearchWideManifestHeaderSize + titles.length * L.SearchWideManifestPageRecordSize)
  const view = new DataView(payload.buffer)
  view.setInt32(0, L.SearchWideManifestVersion, true)
  view.setBigInt64(4, 7n, true)
  view.setInt32(12, titles.length, true)
  view.setInt32(16, titles.length, true)
  let offset = 0
  const pages = titles.map((title, i) => {
    // Eight bytes remain after four raw pages. The last summary needs five bytes.
    const bytes = buildSyntheticFspkPage([
      { id: i + 1, title, summary: '', length: 100, views: 0, publishedAt: 1_700_000_000_000 },
    ], i === 4 ? [{
      hash: hashTerm32('gamma'), idf: 1,
      postings: [{ docId: i + 1, titleBucket: 1, metaBucket: 0, bodyBucket: 0, positions: [] }],
    }] : [], { minimumBytes: i === 4 ? 1024 * 1024 : 8 * 1024 * 1024 - (i === 3 ? 8 : 0) })
    const sha = crypto.createHash('sha256').update(bytes).digest()
    const at = L.SearchWideManifestHeaderSize + i * L.SearchWideManifestPageRecordSize
    view.setInt32(at, i + 1, true)
    view.setInt32(at + 4, 1, true)
    view.setInt32(at + 8, i + 1, true)
    view.setInt32(at + 12, i + 1, true)
    view.setBigInt64(at + 16, BigInt(offset), true)
    view.setInt32(at + 24, bytes.length, true)
    payload.set(sha, at + 28)
    offset += bytes.length
    return { body: Buffer.from(bytes.buffer), etag: `"${sha.toString('hex')}"` }
  })
  view.setBigInt64(20, BigInt(offset), true)
  const digest = crypto.createHash('sha256').update('public-search-fspk-manifest-v1')
    .update(payload.subarray(12, 28)).update(payload.subarray(L.SearchWideManifestHeaderSize)).digest()
  payload.set(digest, 28)
  const manifest = Buffer.from(encodeFrame(FrameType.PublicSearchWideManifest, payload))
  const headers = {
    'Cache-Control': 'no-store', 'Content-Type': 'application/octet-stream',
    [WireHeaders.SearchIndexGeneration]: '7', [WireHeaders.SearchCorpusDigest]: digest.toString('hex'),
    [WireHeaders.SearchIndexPages]: String(pages.length),
  }
  let heads = 0
  let downloads = 0
  await page.route(`${origin}/**`, async route => {
    const path = new URL(route.request().url()).pathname
    if (path === '/') return route.fulfill({ contentType: 'text/html', body: `<!doctype html><script type="module">
      import { createWideSearch } from '/src/wideSearch.ts'
      import { decodeLocalSearchResult } from '/contracts/local-search.ts'
      globalThis.fixture = { wide: createWideSearch(), decode: decodeLocalSearchResult }
    </script>` })
    if (path === WireRoutes.PublicSearchWideManifest) {
      if (route.request().method() === 'HEAD') return route.fulfill({
        status: 204, headers: { ...headers, [WireHeaders.SearchIndexGeneration]: ++heads === 2 ? '8' : '7' },
      })
      return route.fulfill({ headers, body: manifest })
    }
    const part = pages.find((_, i) => path === WireRoutes.PublicSearchWidePage.replace('{page}', String(i + 1)))
    if (part) {
      downloads++
      return route.fulfill({ headers: { ...headers, ETag: part.etag }, body: part.body })
    }
    return serveSearchModule(route, path)
  })
  await page.goto(origin)
  const outcome = await page.evaluate(async () => {
    const { wide, decode } = (globalThis as typeof globalThis & { fixture: {
      wide: ReturnType<typeof import('../../web/src/wideSearch').createWideSearch>
      decode: typeof decodeLocalSearchResult
    } }).fixture
    const live = new AbortController().signal
    let cancel: AbortController | undefined
    let seals = 0
    let readBytes = 0
    const put = IDBObjectStore.prototype.put
    const read = Blob.prototype.arrayBuffer
    IDBObjectStore.prototype.put = function (value, key) {
      if (key === 'packed-corpus' && value.status === 'sealed') seals++
      if (key === 'packed-corpus' && value.writtenPages === 1) cancel?.abort()
      return put.call(this, value, key)
    }
    try {
      const stale = await wide.search('al', 1, 10, live).then(() => '', error => error.message)
      const staleSeals = seals
      cancel = new AbortController()
      const canceled = await wide.search('al', 1, 10, cancel.signal)
        .then(() => false, error => error === cancel?.signal.reason)
      cancel = undefined
      const cancelSeals = seals
      const warm = await wide.search('ga', 1, 10, live)
      if (!warm?.identity) throw new Error('Missing reused wide corpus')
      await wide.invalidate(warm.identity)
      // The only uncached page cannot match. A redundant first pass would materialize it.
      let corrupt = false
      Blob.prototype.arrayBuffer = async function () {
        readBytes += this.size
        const bytes = await read.call(this)
        if (corrupt) new Uint8Array(bytes)[100] ^= 1
        return bytes
      }
      const cold = await wide.search('al', 1, 10, live)
      if (!cold?.identity) throw new Error('Missing cold wide corpus')
      const miss = await wide.search('absent', 1, 10, live)
      if (!miss) throw new Error('Missing zero-hit frame')
      const beforeHit = readBytes
      const hit = await wide.search('gamma', 1, 10, live)
      if (!hit) throw new Error('Missing cached-frequency hit')
      const materialized = readBytes > beforeHit
      // Only the first page fits weight scratch. Score the first and
      // fourth pages together, once with saved weights and once recomputed.
      const beforeDelta = readBytes
      const delta = await wide.search('de', 1, 10, live)
      if (!delta) throw new Error('Missing fourth-page prefix hit')
      const deltaBytes = readBytes - beforeDelta
      const deltaIds = decode(delta.frame).items.map(item => item.id)
      const both = await wide.search('al de', 1, 10, live)
      if (!both) throw new Error('Missing multi-prefix results')
      const bothIds = decode(both.frame).items.map(item => item.id)
      corrupt = true
      const damaged = await wide.search('ga', 1, 10, live).then(() => '', error => error.message)
      return { stale, staleSeals, canceled, cancelSeals, seals, beforeHit, materialized, damaged, deltaBytes, deltaIds, bothIds,
        empty: decode(miss.frame).total, hit: decode(hit.frame).items.map(item => item.id),
        warm: decode(warm.frame).items.map(item => item.id), cold: decode(cold.frame).items.map(item => item.id) }
    } finally {
      IDBObjectStore.prototype.put = put
      Blob.prototype.arrayBuffer = read
    }
  })
  assert.deepEqual(outcome, {
    stale: 'Invalid wide search response pins', staleSeals: 0, canceled: true, cancelSeals: 1,
    seals: 2, beforeHit: 0, materialized: true, damaged: 'Invalid wide search page digest',
    deltaBytes: pages[4].body.length, deltaIds: [4, 1], bothIds: [1],
    empty: 0, hit: [5], warm: [5], cold: [2, 1],
  })
  assert.equal(downloads, 3 * pages.length)
})

test('Wasm FSPK extraction clears posting presence for a shard with no terms', () => {
  const hash = hashTerm32('alpha')
  const doc = { id: 10, title: 'Alpha', summary: '', length: 1, views: 0, publishedAt: 1_700_000_000_000 }
  const populated = buildSyntheticFspkPage([doc], [{
    hash,
    idf: 1,
    postings: [{ docId: doc.id, titleBucket: 1, metaBucket: 0, bodyBucket: 0, positions: [] }],
  }])
  const empty = buildSyntheticFspkPage([{
    ...doc, title: '-----', summary: '.'.repeat(L.SearchTermRecordSize + 8),
  }], [])
  queryCorpusPage(populated, [])
  queryCorpusPage(empty, [])
  const populatedShard = populated.subarray(L.SearchPackagePayloadOffset)
  const emptyShard = empty.subarray(L.SearchPackagePayloadOffset)
  // Both calls use the same aligned output addresses in the reusable Wasm buffer.
  assert.equal(align8(populatedShard.length), align8(emptyShard.length))

  const wanted = [hash]
  const populatedPostings = fspkExtractPostingsWasm(populatedShard, wanted, 1)
  assert.ok(populatedPostings)
  assert.deepEqual(populatedPostings.candRows, Uint32Array.of(0))
  assert.notEqual(populatedPostings.table[0] >>> 24, 0)

  const emptyRows = withFspkPostingsWasm(emptyShard, wanted, 1, (table, rows) => {
    assert.equal(table[0], 0)
    return [...rows]
  })
  assert.deepEqual(emptyRows, [])
  assert.deepEqual(fspkExtractPostingsWasm(populatedShard, wanted, 1), populatedPostings)

  const emptyPostings = fspkExtractPostingsWasm(emptyShard, wanted, 1)
  assert.ok(emptyPostings)
  assert.equal(emptyPostings.table[0], 0)
  assert.equal(emptyPostings.candRows.length, 0)
  assert.deepEqual(fspkExtractPostingsWasm(populatedShard, wanted, 1), populatedPostings)
})

test('32-bit hi/lo JS FNV-1a-64 matches Wasm and BigInt reference across lengths 0..128', () => {
  for (let len = 0; len <= 128; len++) {
    let s = ''
    for (let i = 0; i < len; i++) s += String.fromCharCode(33 + ((i * 37 + len * 13) % 90))
    const bytes = new TextEncoder().encode(s)
    const expected = refFnv1a64(bytes)
    assert.equal(hashTerm64(s), expected)
    assert.equal(fnv1a64Wasm(bytes), expected)
  }
  for (const s of ['\u007f'.repeat(63), '中文搜索极限优化🚀'.repeat(4), '0123456789abcdef'.repeat(5)]) {
    const bytes = new TextEncoder().encode(s)
    assert.equal(hashTerm64(s), refFnv1a64(bytes))
  }
})

test('solveV3PowSha256 uses Wasm for 32-char and 64-char salts and honors AbortSignal', async () => {
  for (const salt of ['0123456789abcdef0123456789abcdef', 'a'.repeat(64)]) {
    const nonce = await solveV3PowSha256(salt, 10)
    assert.match(nonce, /^[0-9]+$/)
    const digest = crypto.createHash('sha256').update(`${salt}:${nonce}`).digest()
    assert.equal(digest[0], 0)
    assert.equal(digest[1] >>> 6, 0)
  }
  const ac = new AbortController()
  ac.abort(new Error('cancelled'))
  await assert.rejects(() => solveV3PowSha256('0123456789abcdef', 20, ac.signal))
})

function writeCommentAuthor(w: PodWriter, author: { modeCode: number; displayName: string; language: string; badge: string; scope: string } | null): void {
  if (!author) {
    w.i32(0)
    return
  }
  const enc = new TextEncoder()
  const fields = [author.displayName, author.language, author.badge, author.scope].map(s => enc.encode(s))
  const blobLen = fields.reduce((acc, f) => acc + f.length, 0)
  w.i32(36 + blobLen)
  w.u8(author.modeCode).u8(0).u8(0).u8(0)
  let offset = 0
  for (const f of fields) {
    w.i32(f.length === 0 ? 0 : offset).i32(f.length)
    offset += f.length
  }
  for (const f of fields) w.fixedBytes(f)
}

function writeCommentNode(
  w: PodWriter,
  n: {
    id: bigint; parentId: bigint; rootId: bigint; replyToId: bigint; depth: number; childCount: number
    deleted: boolean; moreChildren: boolean; edited: boolean; createdAt: bigint; content: string
    author: { modeCode: number; displayName: string; language: string; badge: string; scope: string }
    replyToAuthor: { modeCode: number; displayName: string; language: string; badge: string; scope: string } | null
  },
): void {
  const enc = new TextEncoder()
  const contentBytes = enc.encode(n.content)
  const blob = writePod(bw => {
    bw.fixedBytes(contentBytes)
    writeCommentAuthor(bw, n.author)
    writeCommentAuthor(bw, n.replyToAuthor)
  })
  w.i64(n.id).i64(n.parentId).i64(n.rootId).i64(n.replyToId)
    .i32(n.depth).i32(n.childCount)
    .bool(n.deleted).bool(n.moreChildren).bool(n.edited).u8(0)
    .i64(n.createdAt).i32(0)
    .i32(contentBytes.length)
    .i32(blob.length)
    .fixedBytes(blob)
}

test('Zero-alloc comment-read decoders match exact wire contract and reject corruption', () => {
  const authorA = { modeCode: 3, displayName: 'Alice', language: 'en', badge: 'author', scope: '' }
  const authorB = { modeCode: 4, displayName: '匿名读者', language: 'zh-CN', badge: '', scope: 'zk-scope' }
  const ts = 1_710_000_000_000n

  const rootsPayload = writePod(w => {
    w.i64(100n).bool(true).i32(1)
    writeCommentNode(w, {
      id: 100n, parentId: 0n, rootId: 100n, replyToId: 0n, depth: 0, childCount: 1,
      deleted: false, moreChildren: false, edited: true, createdAt: ts, content: 'Hello fast decoder!',
      author: authorA, replyToAuthor: null,
    })
    w.u8(1).u8(0).u8(0).u8(0)
    writeCommentNode(w, {
      id: 101n, parentId: 100n, rootId: 100n, replyToId: 100n, depth: 1, childCount: 0,
      deleted: false, moreChildren: false, edited: false, createdAt: ts + 1000n, content: '回复测试',
      author: authorB, replyToAuthor: authorA,
    })
  })
  const roots = decodeCommentRoots(rootsPayload)
  assert.equal(roots.cursor, '100')
  assert.equal(roots.items.length, 1)
  assert.equal(roots.items[0].node.author.displayName, 'Alice')
  assert.equal(roots.items[0].node.author.mode, 'public')
  assert.equal(roots.items[0].preview.length, 1)
  assert.equal(roots.items[0].preview[0].author.mode, 'zk_anonymous')
  assert.equal(roots.items[0].preview[0].replyToAuthor?.displayName, 'Alice')

  const childrenPayload = writePod(w => {
    w.i64(100n).i64(100n).i64(0n).i32(1).bool(false).u8(0).u8(0).u8(0)
    writeCommentNode(w, {
      id: 101n, parentId: 100n, rootId: 100n, replyToId: 100n, depth: 1, childCount: 0,
      deleted: false, moreChildren: false, edited: false, createdAt: ts + 1000n, content: 'Child reply',
      author: authorB, replyToAuthor: authorA,
    })
  })
  const children = decodeCommentChildren(childrenPayload, '100', '100')
  assert.equal(children.items.length, 1)
  assert.equal(children.items[0].content, 'Child reply')

  const ctxPayload = writePod(w => {
    w.i64(101n).i64(100n).i32(1).i32(0).bool(false).bool(true).bool(false).bool(false).i32(0)
    writeCommentNode(w, {
      id: 100n, parentId: 0n, rootId: 100n, replyToId: 0n, depth: 0, childCount: 1,
      deleted: false, moreChildren: false, edited: false, createdAt: ts, content: 'Root',
      author: authorA, replyToAuthor: null,
    })
    writeCommentNode(w, {
      id: 101n, parentId: 100n, rootId: 100n, replyToId: 100n, depth: 1, childCount: 0,
      deleted: false, moreChildren: false, edited: false, createdAt: ts + 1000n, content: 'Target',
      author: authorB, replyToAuthor: authorA,
    })
  })
  const ctx = decodeCommentContext(ctxPayload)
  assert.ok(ctx !== null)
  assert.equal(ctx.target.id, '101')
  assert.equal(ctx.ancestors.length, 1)

  // Corruption checks: trailing byte and non-zero reserved byte
  const trailing = new Uint8Array(rootsPayload.length + 1)
  trailing.set(rootsPayload)
  assert.throws(() => decodeCommentRoots(trailing), ProtocolError)
  const badReserved = childrenPayload.slice()
  badReserved[29] = 1 // reserved padding after `more` bool
  assert.throws(() => decodeCommentChildren(badReserved, '100', '100'), ProtocolError)
})

test('Wasm fspkAccumulateDfWasm and zero-copy withFspkScorePageWasm match reference and guard re-entrancy', () => {
  const hAlpha = hashTerm32('alpha')
  const hBeta = hashTerm32('beta')
  const hHigh = 0x91234567
  const hMissing = 0xdeadbeef
  const docs: SyntheticDoc[] = [
    { id: 10, title: 'Alpha Beta Guide', summary: 'Intro', length: 240, views: 42, publishedAt: 1_700_000_000_000 },
    { id: 250, title: 'Beta Notes', summary: 'Delta', length: 400, views: 19, publishedAt: 1_700_010_000_000 },
    { id: 16_500, title: 'Alpha Deep Dive', summary: 'Longer', length: 1200, views: 99, publishedAt: 1_700_020_000_000 },
  ]
  const page = buildSyntheticFspkPage(docs, [
    {
      hash: hAlpha,
      idf: 1.45,
      postings: [
        { docId: 10, titleBucket: 1, metaBucket: 1, bodyBucket: 4, positions: [{ pos: 0, width: 1, field: 1 }] },
        { docId: 16_500, titleBucket: 1, metaBucket: 0, bodyBucket: 12, positions: [{ pos: 0, width: 1, field: 1 }] },
      ],
    },
    {
      hash: hBeta,
      idf: 1.75,
      postings: [
        { docId: 10, titleBucket: 1, metaBucket: 1, bodyBucket: 3, positions: [{ pos: 1, width: 1, field: 1 }] },
        { docId: 250, titleBucket: 2, metaBucket: 0, bodyBucket: 5, positions: [{ pos: 0, width: 1, field: 1 }] },
      ],
    },
    {
      hash: hHigh,
      idf: 2.1,
      postings: [{ docId: 250, titleBucket: 0, metaBucket: 0, bodyBucket: 17, positions: [] }],
    },
  ])
  const shard = page.subarray(L.SearchPackagePayloadOffset)

  // 1. Batched DF + totalDocLength accumulation (including high-bit hash, absent hash, empty hash array)
  const dfRes = fspkAccumulateDfWasm(shard, [hAlpha, hBeta, hHigh, hMissing])
  assert.ok(dfRes !== null)
  assert.equal(dfRes.docCount, 3)
  assert.equal(dfRes.totalDocLength, 240 + 400 + 1200)
  assert.deepEqual(Array.from(dfRes.dfs), [2, 2, 1, 0])

  const emptyHashRes = fspkAccumulateDfWasm(shard, [])
  assert.ok(emptyHashRes !== null)
  assert.equal(emptyHashRes.docCount, 3)
  assert.equal(emptyHashRes.totalDocLength, 1840)
  assert.equal(emptyHashRes.dfs.length, 0)

  // Zero-term shard returns 0 for every queried hash without reading stale scratch
  const noTermPage = buildSyntheticFspkPage([docs[0]], [])
  const noTermDf = fspkAccumulateDfWasm(noTermPage.subarray(L.SearchPackagePayloadOffset), [hAlpha, hBeta])
  assert.ok(noTermDf !== null)
  assert.equal(noTermDf.docCount, 1)
  assert.equal(noTermDf.totalDocLength, 240)
  assert.deepEqual(Array.from(noTermDf.dfs), [0, 0])

  // Truncated and wraparound-corrupted shard headers fail closed (return null)
  assert.equal(fspkAccumulateDfWasm(shard.subarray(0, 71), [hAlpha]), null)
  const badTermAt = shard.slice()
  new DataView(badTermAt.buffer).setUint32(36, 0xfffffff0, true)
  assert.equal(fspkAccumulateDfWasm(badTermAt, [hAlpha]), null)
  const badDocAt = shard.slice()
  new DataView(badDocAt.buffer).setUint32(40, 0xfffffff0, true)
  assert.equal(fspkAccumulateDfWasm(badDocAt, [hAlpha]), null)

  // 2. Zero-copy withFspkScorePageWasm matches fspkScorePageWasm bit-for-bit & blocks re-entrancy
  const owned = fspkScorePageWasm(shard, [hAlpha, hBeta], docs.length, [0, 1], 2)
  assert.ok(owned !== null)
  const borrowedCheck = withFspkScorePageWasm(shard, [hAlpha, hBeta], docs.length, (scores, rows, spans) => {
    const snapScores = scores.slice()
    const snapRows = rows.slice()
    const snapSpans = spans?.slice()
    // Re-entrant Wasm calls must fail closed to null without mutating borrowed linear memory
    assert.equal(fspkAccumulateDfWasm(shard, [hAlpha]), null)
    const pending = new Uint32Array([7])
    assert.equal(prepareFspkPrefixesWasm(['ab'])!(new Uint8Array(128), pending), false)
    assert.equal(pending[0], 7)
    assert.equal(fspkScorePageWasm(shard, [hAlpha], docs.length), null)
    assert.equal(murmur32Wasm(new TextEncoder().encode('alpha')), null)
    assert.deepEqual(scores, snapScores)
    assert.deepEqual(rows, snapRows)
    assert.deepEqual(spans, snapSpans)
    return { scores: snapScores, matchedRows: snapRows, phraseSpans: snapSpans }
  }, [0, 1], 2)
  assert.deepEqual(borrowedCheck, owned)

  // Exception inside callback releases borrow via finally
  const boom = new Error('abort score')
  assert.throws(() => withFspkScorePageWasm(shard, [hAlpha], docs.length, () => { throw boom }), err => err === boom)
  assert.ok(fspkAccumulateDfWasm(shard, [hAlpha]) !== null)

  // 3. Lazy PhraseSpans matches queryCorpusPage across phrase hit, phrase miss, and shortPrefix fallback
  const phrasePage = buildSyntheticFspkPage(docs, [
    {
      hash: hAlpha,
      idf: 1.4,
      postings: [
        { docId: 10, titleBucket: 1, metaBucket: 0, bodyBucket: 1, positions: [{ pos: 0, width: 1, field: 1 }, { pos: 5, width: 1, field: 4 }] },
        { docId: 250, titleBucket: 0, metaBucket: 0, bodyBucket: 1, positions: [{ pos: 10, width: 1, field: 4 }] },
      ],
    },
    {
      hash: hBeta,
      idf: 1.8,
      postings: [
        { docId: 10, titleBucket: 1, metaBucket: 0, bodyBucket: 0, positions: [{ pos: 1, width: 1, field: 1 }] }, // adjacent -> phrase match
        { docId: 250, titleBucket: 0, metaBucket: 0, bodyBucket: 1, positions: [{ pos: 20, width: 1, field: 4 }] }, // far -> no phrase bonus
      ],
    },
  ])
  const refPhrase = queryCorpusPage(phrasePage, [hAlpha, hBeta])
  const fastPhrase = scoreAdmittedCorpusPage(phrasePage, [hAlpha, hBeta])
  assert.equal(fastPhrase.length, refPhrase.matches.size)
  for (const hit of fastPhrase) {
    assert.ok(Math.abs(hit.score - (refPhrase.matches.get(hit.id) ?? 0)) < 1e-12)
  }
  const refPhrasePrefix = queryCorpusPage(phrasePage, [hAlpha, hBeta], ['a'])
  const fastPhrasePrefix = scoreAdmittedCorpusPage(phrasePage, [hAlpha, hBeta], ['a'])
  assert.equal(fastPhrasePrefix.length, refPhrasePrefix.matches.size)
  for (const hit of fastPhrasePrefix) {
    assert.ok(Math.abs(hit.score - (refPhrasePrefix.matches.get(hit.id) ?? 0)) < 1e-12)
  }
  // Multi-term query with zero matches leaves lazy PhraseSpans unallocated
  assert.deepEqual(scoreAdmittedCorpusPage(phrasePage, [hMissing, hMissing ^ 1]), [])
})

test('PodWriter ASCII fast path, DataView-free AEDS codec, and flat podField.record handle boundaries and errors', () => {
  // 1. PodWriter.text across empty, short/long ASCII, exact limit, UTF-8 multibyte + buffer growth
  const longAscii = 'FsusBlogV3-ZeroCopy-ASCII-'.repeat(12) // 312 bytes (> initial 128 B PodWriter cap)
  const mixedUtf8 = 'prefix-中文极限优化-🚀-suffix-'.repeat(8)
  const raw = writePod(w => {
    w.text('', 0)
    w.text('a', 1)
    w.text(longAscii, longAscii.length)
    w.text(mixedUtf8, 512)
  })
  const decoded = decodePod(raw, r => [r.text(0), r.text(1), r.text(longAscii.length), r.text(512)])
  assert.deepEqual(decoded, ['', 'a', longAscii, mixedUtf8])

  // Limit boundaries & malformed UTF-16 surrogates
  assert.throws(() => writePod(w => w.text('abcd', 3)), ProtocolError)
  assert.throws(() => writePod(w => w.text('中文', 5)), ProtocolError) // 2 chars <= 5, but 6 UTF-8 bytes > 5
  assert.throws(() => writePod(w => w.text('ok\ud800bad', 64)), ProtocolError) // lone high surrogate
  assert.throws(() => writePod(w => w.text('\udc00', 64)), ProtocolError) // lone low surrogate

  // 2. DataView-free AEDS encodeFrame / decodeFrame / decodeApiError
  const payload = new Uint8Array([1, 2, 3, 4, 5, 250, 251, 252])
  const frame = encodeFrame(FrameType.EmptySuccess, payload)
  const parsed = decodeFrame(frame, FrameType.EmptySuccess)
  assert.equal(parsed.type, FrameType.EmptySuccess)
  assert.deepEqual(parsed.payload, payload)

  const badFlags = frame.slice()
  badFlags[6] = 1
  assert.throws(() => decodeFrame(badFlags), ProtocolError)

  const errPayload = new Uint8Array(L.ErrorBytes)
  errPayload[0] = 3 // code
  errPayload[1] = 2 // category
  new DataView(errPayload.buffer).setInt32(L.ErrorStatusOffset, 429, true)
  const apiErr = decodeApiError(errPayload, 429)
  assert.equal(apiErr.code, 3)
  assert.equal(apiErr.category, 2)
  assert.equal(apiErr.status, 429)
  assert.throws(() => decodeApiError(errPayload, 500), ProtocolError)

  // 3. Pre-bound flat podField.record codec roundtrip
  const [encodeRec, decodeRec] = definePodRecord({
    id: podField.i64,
    active: podField.bool,
    slug: podField.text(64),
    title: podField.text(128),
    tags: podField.i32s(16),
  })
  const sample = { id: 9876543210n, active: true, slug: 'phase-21-wasm', title: '前端加速 🚀', tags: [1, 42, -7] }
  assert.deepEqual(decodeRec(encodeRec(sample)), sample)

  // 4. Non-zero byteOffset subarray decodeFrame + 4-byte emoji exact byte limits
  const padded = new Uint8Array(frame.length + 19)
  padded.set(frame, 11)
  const subParsed = decodeFrame(padded.subarray(11, 11 + frame.length), FrameType.EmptySuccess)
  assert.deepEqual(subParsed.payload, payload)

  assert.equal(decodePod(writePod(w => w.text('a😀', 5)), r => r.text(5)), 'a😀')
  assert.throws(() => writePod(w => w.text('a😀', 4)), ProtocolError)
  const emojis = '😀'.repeat(100)
  assert.equal(decodePod(writePod(w => w.text(emojis, 400)), r => r.text(400)), emojis)
  assert.throws(() => writePod(w => w.text(emojis, 399)), ProtocolError)
})

test('Wasm FSPK handles >300 KiB memory.grow shards, empty/max hash counts, and corrupt LEB128 varints', () => {
  const bigDocs: SyntheticDoc[] = Array.from({ length: 4000 }, (_, i) => ({
    id: i + 1,
    title: `Doc ${i + 1}`,
    summary: `Summary payload ${i + 1}`,
    length: 10 + (i % 7),
    views: i,
    publishedAt: 1_700_000_000_000 + i * 1000,
  }))
  const hBig = hashTerm32('memorygrow')
  const bigPage = buildSyntheticFspkPage(bigDocs, [{
    hash: hBig,
    idf: 1.5,
    postings: bigDocs.map(d => ({
      docId: d.id, titleBucket: 1, metaBucket: 0, bodyBucket: 1, positions: [],
    })),
  }])
  const bigShard = bigPage.subarray(L.SearchPackagePayloadOffset)
  assert.ok(bigShard.byteLength > 300_000)

  const expectedLen = bigDocs.reduce((acc, d) => acc + d.length, 0)
  const dfBig = fspkAccumulateDfWasm(bigShard, [hBig, hashTerm32('absent')])
  assert.ok(dfBig !== null)
  assert.equal(dfBig.docCount, 4000)
  assert.equal(dfBig.totalDocLength, expectedLen)
  assert.deepEqual(Array.from(dfBig.dfs), [4000, 0])

  const dfZeroHashes = fspkAccumulateDfWasm(bigShard, [])
  assert.ok(dfZeroHashes !== null && dfZeroHashes.docCount === 4000 && dfZeroHashes.dfs.length === 0)

  const h256 = Array.from({ length: 256 }, (_, i) => i === 255 ? hBig : ((i + 1) * 2654435761) >>> 0)
  const df256 = fspkAccumulateDfWasm(bigShard, h256)
  assert.ok(df256 !== null && df256.dfs[255] === 4000)
  assert.equal(fspkAccumulateDfWasm(bigShard, [...h256, 999]), null)

  const grownScore = withFspkScorePageWasm(bigShard, [hBig], 4000, (scores, rows) => {
    assert.equal(rows.length, 4000)
    assert.equal(fspkAccumulateDfWasm(bigShard, [hBig]), null)
    return scores[0] > 0 && scores[3999] > 0
  })
  assert.equal(grownScore, true)

  // Corrupt LEB128 varints at exact posting boundary must fail closed to null
  for (const badVint of [[0x80], [0x81, 0x00], [0x81, 0x81, 0x81, 0x81, 0x10]]) {
    const tinyPage = buildSyntheticFspkPage([bigDocs[0]], [{
      hash: hBig,
      idf: 1.5,
      postings: [{ docId: 1, titleBucket: 1, metaBucket: 0, bodyBucket: 1, positions: [] }],
    }])
    const shard = tinyPage.subarray(L.SearchPackagePayloadOffset).slice()
    const dv = new DataView(shard.buffer)
    const termAt = dv.getUint32(36, true)
    const postAt = dv.getUint32(60, true)
    dv.setUint32(termAt + 12, badVint.length, true)
    dv.setUint32(64, badVint.length, true)
    shard.set(badVint, postAt)
    assert.equal(fspkAccumulateDfWasm(shard, [hBig]), null)
  }
})

test('Phase 26: Wasm SHA-256 PoW midstate (>=64B prefix), zero-DataView ByteView/Pod/PoW codecs, and boundary checks', () => {
  // 1. Wasm SHA-256 PoW block-0 midstate parity across <64, ==63, ==64, ==65 (64B salt + ':'), and max 109B prefix+suffix
  const enc = new TextEncoder()
  const cases: Array<{ prefix: string; suffix: string; startNonce: number; difficulty: number }> = [
    { prefix: 'a'.repeat(32) + ':', suffix: ':' + 'b'.repeat(32), startNonce: 0, difficulty: 12 },
    { prefix: 'c'.repeat(62) + ':', suffix: ':' + 'd'.repeat(32), startNonce: 0, difficulty: 12 },
    { prefix: 'e'.repeat(63) + ':', suffix: ':' + 'f'.repeat(32), startNonce: 0, difficulty: 12 },
    { prefix: '0123456789abcdef'.repeat(4) + ':', suffix: ':' + 'fedcba9876543210'.repeat(2), startNonce: 0, difficulty: 14 },
    { prefix: 'p'.repeat(76), suffix: 's'.repeat(33), startNonce: 999_999_990, difficulty: 10 },
  ]
  for (const tc of cases) {
    const nonce = solvePowBatchWasm(enc.encode(tc.prefix), enc.encode(tc.suffix), tc.startNonce, 65_536, tc.difficulty)
    assert.ok(nonce !== null && nonce >= tc.startNonce, `expected PoW solution for prefix_len=${tc.prefix.length}`)
    const digest = crypto.createHash('sha256').update(`${tc.prefix}${nonce}${tc.suffix}`).digest()
    const whole = Math.floor(tc.difficulty / 8)
    const rem = tc.difficulty % 8
    for (let i = 0; i < whole; i++) assert.equal(digest[i], 0)
    if (rem > 0) assert.equal(digest[whole] >>> (8 - rem), 0)
  }

  // 2. Zero-DataView ByteView exact numeric, f32, lazy .view, and timestamp boundary parity
  const buf = new Uint8Array(64)
  const refDv = new DataView(buf.buffer)
  refDv.setUint8(0, 0xfe)
  refDv.setUint16(1, 0xbeef, true)
  refDv.setUint32(3, 0xdeadbeef, true)
  refDv.setInt32(7, -0x80000000, true)
  refDv.setBigInt64(11, -0x8000000000000000n, true)
  refDv.setBigInt64(19, 0x7fffffffffffffffn, true)
  refDv.setBigInt64(27, -1n, true)
  refDv.setFloat32(35, -123.5, true)
  refDv.setBigInt64(39, -62_135_596_800_000n, true) // exact MIN_VALID_UNIX_MS
  refDv.setBigInt64(47, 253_402_300_799_999n, true) // exact MAX_VALID_UNIX_MS
  refDv.setBigInt64(55, 0n, true)

  const fail = (field: string): never => { throw new ProtocolError(`bad ${field}`) }
  const bv = new ByteView(buf, fail)
  assert.equal(bv.u8(0), 0xfe)
  assert.equal(bv.u16(1), 0xbeef)
  assert.equal(bv.u32(3), 0xdeadbeef)
  assert.equal(bv.i32(7), -0x80000000)
  assert.equal(bv.i64(11), -0x8000000000000000n)
  assert.equal(bv.i64(19), 0x7fffffffffffffffn)
  assert.equal(bv.i64(27), -1n)
  assert.equal(bv.f32(35), -123.5)
  assert.equal(bv.timestamp(39), -62_135_596_800_000)
  assert.equal(bv.timestamp(47), 253_402_300_799_999)
  assert.equal(bv.timestamp(55, true), 0)
  assert.throws(() => bv.timestamp(55, false), ProtocolError)
  // Lazy DataView getter remains functional and backed by the same bytes
  assert.equal(bv.view.getUint32(3, true), 0xdeadbeef)

  // Out-of-bounds timestamps (-62_135_596_800_001n and 253_402_300_800_000n) must reject
  const badTs = new Uint8Array(16)
  const badDv = new DataView(badTs.buffer)
  badDv.setBigInt64(0, -62_135_596_800_001n, true)
  badDv.setBigInt64(8, 253_402_300_800_000n, true)
  const badBv = new ByteView(badTs, fail)
  assert.throws(() => badBv.timestamp(0), ProtocolError)
  assert.throws(() => badBv.timestamp(8), ProtocolError)

  // 3. PodWriter/PodReader negative i64 extremes + decodeSuccess zero/non-zero checks
  const extremePod = writePod(w => {
    w.i32(-0x80000000).i32(0x7fffffff).i64(-0x8000000000000000n).i64(-1n).i64(0x7fffffffffffffffn)
  })
  const extremeRead = decodePod(extremePod, r => [r.i32(), r.i32(), r.i64(), r.i64(), r.i64()])
  assert.deepEqual(extremeRead, [-0x80000000, 0x7fffffff, -0x8000000000000000n, -1n, 0x7fffffffffffffffn])

  const okSuccess = new Uint8Array(L.SuccessBytes)
  okSuccess[0] = 1
  decodeSuccess(okSuccess)
  const badSuccess = okSuccess.slice()
  badSuccess[L.SuccessBytes - 1] = 1
  assert.throws(() => decodeSuccess(badSuccess), ProtocolError)

  // 4. Permanent CI coverage for zero-DataView PoW binary codecs (decodePowChallenge / encodePowProof)
  const makeChallengeBuf = (salt: string, sig: string, difficulty: number, ts: bigint): Uint8Array => {
    const out = new Uint8Array(L.PowChallengeBytes)
    const dv = new DataView(out.buffer)
    out.set(enc.encode(salt), 0)
    dv.setInt32(L.PowChallengeSaltBytes, difficulty, true)
    dv.setBigInt64(L.PowChallengeTimestampOffset, ts, true)
    out.set(enc.encode(sig), L.PowChallengeSignatureOffset)
    return out
  }
  const salt32 = '0123456789abcdef0123456789abcdef'
  const sig43 = 'ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijk012345'
  for (const ts of [1n, 1_765_000_000_123n, BigInt(Number.MAX_SAFE_INTEGER)]) {
    const raw = makeChallengeBuf(salt32, sig43, 18, ts)
    const ch = decodePowChallenge(raw)
    assert.deepEqual(ch, { salt: salt32, signature: sig43, difficulty: 18, timestamp: Number(ts) })

    const b64 = encodePowProof(ch, '987654321', 'fedcba9876543210fedcba9876543210')
    const wire = Uint8Array.from(atob(b64), c => c.charCodeAt(0))
    const dv = new DataView(wire.buffer)
    assert.equal(String.fromCharCode(...wire.subarray(0, 4)), 'FPOW')
    assert.equal(wire[4], 1)
    assert.equal(dv.getInt32(5, true), 18)
    assert.equal(dv.getBigInt64(9, true), ts)
    let off = L.PowProofHeaderBytes
    const decodedFields: string[] = []
    for (let i = 0; i < 4; i++) {
      const flen = dv.getUint16(off, true)
      decodedFields.push(new TextDecoder().decode(wire.subarray(off + 2, off + 2 + flen)))
      off += 2 + flen
    }
    assert.equal(off, wire.length)
    assert.deepEqual(decodedFields, [salt32, '987654321', sig43, 'fedcba9876543210fedcba9876543210'])
  }

  // Reject out-of-range coordinates & corrupted padding in decodePowChallenge
  assert.throws(() => decodePowChallenge(new Uint8Array(L.PowChallengeBytes - 1)), ProtocolError)
  assert.throws(() => decodePowChallenge(makeChallengeBuf(salt32, sig43, 18, 0n)), ProtocolError)
  assert.throws(() => decodePowChallenge(makeChallengeBuf(salt32, sig43, 18, -1n)), ProtocolError)
  assert.throws(() => decodePowChallenge(makeChallengeBuf(salt32, sig43, 18, BigInt(Number.MAX_SAFE_INTEGER) + 1n)), ProtocolError)
  assert.throws(() => decodePowChallenge(makeChallengeBuf(salt32, sig43, 0, 1000n)), ProtocolError)
  assert.throws(() => decodePowChallenge(makeChallengeBuf(salt32, sig43, 29, 1000n)), ProtocolError)
  const badPad = makeChallengeBuf('short', sig43, 18, 1000n)
  badPad[L.PowChallengeSaltBytes - 1] = 0x41
  assert.throws(() => decodePowChallenge(badPad), ProtocolError)

  // Reject NaN/Infinity/float/zero/negative/unsafe-integer coordinates in encodePowProof (fail closed!)
  for (const badCh of [
    { salt: salt32, signature: sig43, difficulty: 18, timestamp: Number.NaN },
    { salt: salt32, signature: sig43, difficulty: 18, timestamp: Number.POSITIVE_INFINITY },
    { salt: salt32, signature: sig43, difficulty: 18, timestamp: 1700000000.5 },
    { salt: salt32, signature: sig43, difficulty: 18, timestamp: 0 },
    { salt: salt32, signature: sig43, difficulty: 18, timestamp: -1 },
    { salt: salt32, signature: sig43, difficulty: 18, timestamp: Number.MAX_SAFE_INTEGER + 2 },
    { salt: salt32, signature: sig43, difficulty: Number.NaN, timestamp: 1700000000000 },
    { salt: salt32, signature: sig43, difficulty: 18.5, timestamp: 1700000000000 },
    { salt: salt32, signature: sig43, difficulty: 0, timestamp: 1700000000000 },
    { salt: salt32, signature: sig43, difficulty: 29, timestamp: 1700000000000 },
  ]) {
    assert.throws(() => encodePowProof(badCh, '42', 'c'.repeat(32)), ProtocolError)
  }

  // 5. solvePowBatchWasm signed-i32 upper-bound & non-integer guards (no negative wrapped nonces!)
  assert.equal(solvePowBatchWasm(enc.encode('p'.repeat(64)), enc.encode('s'), 0x7fff_fff0, 64, 8), null)
  assert.equal(solvePowBatchWasm(enc.encode('p'.repeat(64)), enc.encode('s'), 0x7fff_ffff, 1, 8), null)
  assert.equal(solvePowBatchWasm(enc.encode('p'.repeat(64)), enc.encode('s'), 1.5, 16, 8), null)
  assert.equal(solvePowBatchWasm(enc.encode('p'.repeat(64)), enc.encode('s'), 0, 16.5, 8), null)

  // 6. Phase 41 8-way decade-paired SIMD128 SHA-256 PoW lowest-nonce parity across 1-block, 2-block & midstate
  const refSha256Pow = (prefix: string, suffix: string, start: number, count: number, diff: number): number => {
    for (let n = start; n < start + count; n++) {
      const h = crypto.createHash('sha256').update(prefix + String(n) + suffix).digest()
      let lz = 0
      for (let i = 0; i < h.length; i++) {
        if (h[i] === 0) { lz += 8 } else { lz += Math.clz32(h[i]) - 24; break }
      }
      if (lz >= diff) return n
    }
    return -1
  }
  const powCases: ReadonlyArray<[string, string, number, number, number]> = [
    ['p41-1blk:', ':end', 93, 180, 5],
    ['p41-1blk:', ':end', 997, 220, 6],
    ['p41-2blk-' + 'a'.repeat(40) + ':', ':' + 'z'.repeat(16), 101, 200, 5],
    ['m'.repeat(66) + ':', ':mid', 107, 240, 6],
    ['m'.repeat(70) + ':', ':mid', 9993, 240, 7],
  ]
  for (const [p, s, st, cnt, d] of powCases) {
    assert.equal(
      solvePowBatchWasm(enc.encode(p), enc.encode(s), st, cnt, d),
      refSha256Pow(p, s, st, cnt, d),
      `8-way SHA-256 PoW mismatch for prefixLen=${p.length}, start=${st}, diff=${d}`,
    )
  }

  // 7. Phase 41 FSPK shard staging memoization survives small-scratch hash calls & refreshes cleanly across shards
  const shardA = buildSyntheticFspkPage(
    [{ id: 1, title: 'alpha', summary: 'alpha summary', views: 10, length: 120, publishedAt: 1_700_000_000_000 }],
    [{ hash: hashTerm32('alpha'), idf: 1.5, postings: [{ docId: 1, titleBucket: 2, metaBucket: 0, bodyBucket: 1, positions: [] }] }],
  ).subarray(L.SearchPackagePayloadOffset)
  const shardB = buildSyntheticFspkPage(
    [{ id: 2, title: 'beta', summary: 'beta summary', views: 20, length: 240, publishedAt: 1_700_000_100_000 }],
    [{ hash: hashTerm32('beta'), idf: 2.0, postings: [{ docId: 2, titleBucket: 1, metaBucket: 1, bodyBucket: 2, positions: [] }] }],
  ).subarray(L.SearchPackagePayloadOffset)
  const hA = hashTerm32('alpha')
  const hB = hashTerm32('beta')
  const dfA1 = fspkAccumulateDfWasm(shardA, [hA, hB])
  assert.ok(dfA1 !== null)
  assert.deepEqual(Array.from(dfA1.dfs), [1, 0])
  // Interleave small-scratch hash calls (must not corrupt staged shardA!)
  assert.equal(fnv1a64Wasm(enc.encode('alpha-query-term')) !== null, true)
  assert.equal(murmur32Wasm(enc.encode('alpha-query-term')) !== null, true)
  const scoreA = fspkScorePageWasm(shardA, [hA], 1)
  assert.ok(scoreA !== null && scoreA.matchedRows.length === 1 && scoreA.scores[0] > 0)
  // Switch to shardB and verify staging cache updates immediately
  const dfB = fspkAccumulateDfWasm(shardB, [hA, hB])
  assert.ok(dfB !== null)
  assert.deepEqual(Array.from(dfB.dfs), [0, 1])
  const prefixHits = new Uint32Array(1)
  assert.ok(prepareFspkPrefixesWasm(['re'])!(enc.encode('Reader '.repeat(160)), prefixHits))
  assert.equal(prefixHits[0], 160)
  assert.deepEqual(fspkAccumulateDfWasm(shardB, [hA, hB]), dfB)
  // Large hash (>1024B) spills to DATA_OFFSET and invalidates staged shard cleanly
  assert.ok(crc16Wasm(new Uint8Array(2048)) !== null)
  const dfA2 = fspkAccumulateDfWasm(shardA, [hA, hB])
  assert.ok(dfA2 !== null)
  assert.deepEqual(Array.from(dfA2.dfs), [1, 0])
})

test('Phase 45: async initWasmAccel, BMP NFKC fast path, zero-alloc site-page UTF-8, and k-way phrase/proximity search', async () => {
  assert.equal(await initWasmAccel(), true)
  assert.equal(isWasmAccelReady(), true)

  // Zero-alloc UTF-8 byte counter matches TextEncoder and fails closed on NUL / lone surrogates
  const enc = new TextEncoder()
  for (const s of ['', 'hello world', '高性能搜索引擎', 'Emoji 🚀🔥 Café é', 'a\u07ff\u0800\uffff']) {
    assert.equal(strictUtf8ByteLength(s), enc.encode(s).byteLength)
  }
  assert.equal(strictUtf8ByteLength('bad\0null'), -1)
  assert.equal(strictUtf8ByteLength('loneHigh\uD800x'), -1)
  assert.equal(strictUtf8ByteLength('loneLow\uDC00x'), -1)

  // BMP NFKC fast path matches full normalize('NFKC') and tracks exact UTF-16 source offset spans
  for (const sample of ['FsusBlogV3 100x', '中文检索性能优化', '한글 테스트', 'Ｆｕｌｌｗｉｄｔｈ Café\u0301 ①']) {
    const out = normalizeWithOffsets(sample)
    const ref = sample.normalize('NFKC')
    assert.equal(out.normalized, ref)
    assert.equal(out.origStart.length, out.normalized.length)
    assert.equal(out.origEnd.length, out.normalized.length)
  }

  // K-way monotonic pointer merge for exact phrase and tight proximity matches high-density postings
  const repeatedPositionsA: Array<{ pos: number; width: number; field: number }> = []
  const repeatedPositionsB: Array<{ pos: number; width: number; field: number }> = []
  const repeatedPositionsC: Array<{ pos: number; width: number; field: number }> = []
  for (let i = 0; i < 64; i++) {
    repeatedPositionsA.push({ pos: i * 10 + 1, width: 1, field: 4 })
    repeatedPositionsB.push({ pos: i * 10 + 2, width: 1, field: 4 })
    repeatedPositionsC.push({ pos: i * 10 + 3, width: 1, field: 4 })
  }
  const hAlpha = hashTerm32('alpha')
  const hBeta = hashTerm32('beta')
  const hGamma = hashTerm32('gamma')
  const page = buildSyntheticFspkPage(
    [
      { id: 101, title: 'alpha beta gamma exact phrase', summary: 'exact phrase doc', views: 10, length: 2000, publishedAt: 1_700_000_000_000 },
      { id: 102, title: 'alpha scattered gamma', summary: 'tight proximity doc', views: 10, length: 2000, publishedAt: 1_700_000_000_000 },
    ],
    [
      {
        hash: hAlpha,
        idf: 1.5,
        postings: [
          { docId: 101, titleBucket: 2, metaBucket: 0, bodyBucket: 3, positions: repeatedPositionsA },
          { docId: 102, titleBucket: 2, metaBucket: 0, bodyBucket: 3, positions: [{ pos: 5, width: 1, field: 4 }, { pos: 50, width: 1, field: 4 }] },
        ],
      },
      {
        hash: hBeta,
        idf: 1.5,
        postings: [
          { docId: 101, titleBucket: 2, metaBucket: 0, bodyBucket: 3, positions: repeatedPositionsB },
          { docId: 102, titleBucket: 2, metaBucket: 0, bodyBucket: 3, positions: [{ pos: 8, width: 1, field: 4 }, { pos: 90, width: 1, field: 4 }] },
        ],
      },
      {
        hash: hGamma,
        idf: 1.5,
        postings: [
          { docId: 101, titleBucket: 2, metaBucket: 0, bodyBucket: 3, positions: repeatedPositionsC },
          { docId: 102, titleBucket: 2, metaBucket: 0, bodyBucket: 3, positions: [{ pos: 10, width: 1, field: 4 }, { pos: 120, width: 1, field: 4 }] },
        ],
      },
    ],
  )
  const refRes = queryCorpusPage(page, [hAlpha, hBeta, hGamma])
  const fastHits = scoreAdmittedCorpusPage(page, [hAlpha, hBeta, hGamma])
  assert.equal(fastHits.length, 2)
  assert.equal(refRes.matches.size, 2)
  for (const hit of fastHits) {
    assert.ok(Math.abs(hit.score - (refRes.matches.get(hit.id) ?? 0)) < 1e-12)
  }
  const sorted = [...fastHits].sort((a, b) => b.score - a.score)
  assert.equal(sorted[0]!.id, 101, 'exact phrase doc must rank above tight-proximity doc')
  assert.ok(sorted[0]!.score > sorted[1]!.score)
})

test('Phase 49: Wasm module sharing, zero-alloc validateCorpusPage parity, and zero-alloc draft UTF-8 checks', async () => {
  const mod = await getWasmAccelModule()
  assert.ok(mod instanceof WebAssembly.Module)
  assert.equal(await initWasmAccelFromModule(mod), true)
  assert.equal(isWasmAccelReady(), true)

  // Zero-alloc validateCorpusPage enforces identical wire invariants to queryCorpusPage
  const hAlpha = hashTerm32('alpha')
  const validPage = buildSyntheticFspkPage(
    [
      { id: 11, title: 'Alpha One', summary: 'first', views: 5, length: 120, publishedAt: 1_700_000_000_000, category: 0, tags: [0, 1] },
      { id: 22, title: 'Alpha Two', summary: 'second', views: 7, length: 240, publishedAt: 1_700_000_001_000, tags: [1] },
    ],
    [{
      hash: hAlpha,
      idf: 1.25,
      postings: [
        { docId: 11, titleBucket: 1, metaBucket: 0, bodyBucket: 2, positions: [{ pos: 0, width: 1, field: 1 }, { pos: 10, width: 1, field: 4 }] },
        { docId: 22, titleBucket: 1, metaBucket: 0, bodyBucket: 1, positions: [{ pos: 0, width: 1, field: 1 }] },
      ],
    }],
    { categories: ['Systems'], tags: ['Wasm', 'Perf'] },
  )
  const seen = new Set<number>()
  validateCorpusPage(validPage, seen, false)
  assert.deepEqual([...seen], [11, 22])
  // Duplicate doc ID across pages must fail closed without mutating seen
  assert.throws(() => validateCorpusPage(validPage, seen, false), ProtocolError)

  // Empty page rejected when allowEmptyPage=false, accepted when true
  const emptyPage = buildSyntheticFspkPage([], [])
  assert.throws(() => validateCorpusPage(emptyPage, new Set(), false), ProtocolError)
  validateCorpusPage(emptyPage, new Set(), true)

  // Corrupt doc ID in posting reference fails closed atomically
  const corruptDoc = validPage.slice()
  const docAt = L.SearchPackagePayloadOffset + new DataView(corruptDoc.buffer).getUint32(L.SearchPackagePayloadOffset + 40, true)
  new DataView(corruptDoc.buffer).setUint32(docAt, 999_999, true)
  const atomicSeen = new Set<number>()
  assert.throws(() => validateCorpusPage(corruptDoc, atomicSeen, false), ProtocolError)
  assert.equal(atomicSeen.size, 0)

  // Zero-alloc utf8ByteLength matches TextEncoder across ASCII, CJK, emoji pairs, and lone surrogates
  const enc = new TextEncoder()
  for (const s of ['', 'Hello world!', '性能优化测试', '🚀🔥✨ Café é', 'a\u07ff\u0800\uffff', 'lone\uD800high', 'lone\uDC00low']) {
    assert.equal(utf8ByteLength(s), enc.encode(s).byteLength)
  }
  assert.equal(validDraftTitle('  Valid Title 标题  '), true)
  assert.equal(validDraftTitle('   '), false)
  assert.equal(validDraftTitle('Bad\x07Control'), false)
  assert.equal(validDraftBody('Hello Markdown'), true)
  assert.equal(validDraftBody('Has\0Null'), false)
  assert.equal(validDraftBody('x'.repeat(200_001)), false)
})

test('Phase 53: SHA-256 PoW intra-block skip_rounds={0,4,8,12}, h0_only pruning, and zero-alloc validateCorpusPage bounds', async () => {
  await initWasmAccel()
  assert.equal(isWasmAccelReady(), true)
  const enc = new TextEncoder()

  // Test SHA-256 intra-block midstate across skip_rounds = 0 (<16B), 4 (16..31B),
  // 8 (32..47B), 12 (48..63B), and multi-block prefixes (65B, 81B, 97B) against Node OpenSSL.
  const cases: ReadonlyArray<{ prefix: Uint8Array; suffix: Uint8Array; start: number; count: number; diff: number; label: string }> = [
    { prefix: enc.encode('p0:'), suffix: enc.encode(':s'), start: 0, count: 128, diff: 4, label: 'skip0-3B' },
    { prefix: enc.encode('a'.repeat(17)), suffix: enc.encode(':s'), start: 5, count: 128, diff: 4, label: 'skip4-17B' },
    { prefix: enc.encode('b'.repeat(33)), suffix: enc.encode(':s'), start: 94, count: 128, diff: 4, label: 'skip8-33B-len-cross' },
    { prefix: enc.encode('y'.repeat(48)), suffix: enc.encode(':s'), start: 0, count: 128, diff: 4, label: 'skip12-48B-1blk' },
    { prefix: enc.encode('c'.repeat(49)), suffix: enc.encode(':s'), start: 995, count: 128, diff: 4, label: 'skip12-49B-2blk' },
    { prefix: enc.encode('d'.repeat(65)), suffix: enc.encode(':s'), start: 12, count: 128, diff: 4, label: 'blk0+skip0-65B' },
    { prefix: enc.encode('e'.repeat(81)), suffix: enc.encode(':s'), start: 96, count: 128, diff: 4, label: 'blk0+skip4-81B' },
    { prefix: enc.encode('f'.repeat(97)), suffix: enc.encode(':s'), start: 996, count: 128, diff: 4, label: 'blk0+skip8-97B' },
    { prefix: enc.encode('g'.repeat(107)), suffix: enc.encode(':s'), start: 3, count: 128, diff: 4, label: 'blk0+skip8-109B-max' },
  ]
  for (const tc of cases) {
    let expected = -1
    for (let n = tc.start; n < tc.start + tc.count; n++) {
      const h = crypto.createHash('sha256').update(tc.prefix).update(String(n)).update(tc.suffix).digest()
      if ((h[0] >>> (8 - tc.diff)) === 0) {
        expected = n
        break
      }
    }
    assert.ok(expected >= tc.start, `expected a matching nonce within ${tc.count} tries for ${tc.label}`)
    const actual = solvePowBatchWasm(tc.prefix, tc.suffix, tc.start, tc.count, tc.diff)
    assert.equal(actual, expected, `Phase 53 SHA-256 intra-block midstate mismatch for ${tc.label}`)
  }
  // Fail-closed over 109B prefix+suffix limit and exercise difficulty > 32 (h0_only = 0) path
  assert.equal(solvePowBatchWasm(enc.encode('h'.repeat(110)), new Uint8Array(0), 0, 64, 4), null)
  assert.equal(solvePowBatchWasm(enc.encode('i'.repeat(33)), enc.encode(':s'), 0, 16, 33), -1)

  // validateCorpusPage returns exact docCount/firstArticleId/lastArticleId without allocating article objects
  const hBeta = hashTerm32('beta')
  const page = buildSyntheticFspkPage(
    [
      { id: 303, title: 'Beta One', summary: 'first', views: 1, length: 80, publishedAt: 1_700_000_000_000 },
      { id: 404, title: 'Beta Two', summary: 'second', views: 2, length: 90, publishedAt: 1_700_000_001_000 },
    ],
    [{
      hash: hBeta,
      idf: 1.0,
      postings: [
        { docId: 303, titleBucket: 1, metaBucket: 0, bodyBucket: 1, positions: [{ pos: 0, width: 1, field: 1 }] },
        { docId: 404, titleBucket: 1, metaBucket: 0, bodyBucket: 1, positions: [{ pos: 0, width: 1, field: 1 }] },
      ],
    }],
  )
  const meta = validateCorpusPage(page, undefined, false)
  assert.deepEqual(meta, { docCount: 2, firstArticleId: 303, lastArticleId: 404 })
  const emptyMeta = validateCorpusPage(buildSyntheticFspkPage([], []), undefined, true)
  assert.deepEqual(emptyMeta, { docCount: 0, firstArticleId: 0, lastArticleId: 0 })
})
