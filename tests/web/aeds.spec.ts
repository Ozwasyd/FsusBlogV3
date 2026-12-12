import assert from 'node:assert/strict'
import { createHash } from 'node:crypto'
import { test } from '@playwright/test'
import { decodeApiError, decodeFrame, encodeFrame, ProtocolError, readFrame } from '../../web/contracts/aeds'
import { crc16, prepareAedsCrc } from '../../web/contracts/aeds-crc'
import { AEDS_CRC_SLICES } from '../../web/contracts/aeds-crc.generated'
import { v3Request } from '../../web/contracts/v3-transport'
import { decodeBase64Bytes } from '../../web/contracts/wasm-bytes'
import { PodWriter } from '../../web/contracts/binary'
import {
  buildSiteTrafficCsv, decodeAdminSiteTraffic, decodeAdminSiteTrafficArticleDetail,
} from '../../web/contracts/admin-site-traffic'
import { FrameType, WireHeader, WireHeaders, WireLayouts, WireLimits, WireRoutes } from '../../web/contracts/wire.generated'
import { fetchWideSearchManifest } from '../../web/src/wideSearchWire'

function referenceCrc16(payload: Uint8Array, crc = 0xffff): number {
  for (const byte of payload) {
    crc ^= byte
    for (let bit = 0; bit < 8; bit++) crc = (crc >>> 1) ^ ((crc & 1) ? 0xa001 : 0)
  }
  return crc
}

test('Wasm byte decoder preserves every octet with zero, one or two padding characters', () => {
  const source = Buffer.from(Array.from({ length: 258 }, (_, i) => i & 255))
  for (const length of [256, 257, 258]) {
    const input = source.subarray(0, length)
    assert.deepEqual(decodeBase64Bytes(input.toString('base64')), new Uint8Array(input))
  }
})

test('AEDS frame CRC covers unaligned slices and every trailing byte', () => {
  const storage = new Uint8Array(4104)
  let seed = 1
  for (let i = 0; i < storage.length; i++) {
    seed = (Math.imul(seed, 1664525) + 1013904223) >>> 0
    storage[i] = seed >>> 24
  }
  for (const length of [...Array.from({ length: 33 }, (_, n) => n), 255, 256, 257, 1479, 4096]) {
    for (let offset = 0; offset < 8; offset++) {
      const payload = storage.subarray(offset, offset + length)
      const frame = encodeFrame(FrameType.ArticleDetail, payload)
      assert.equal(new DataView(frame.buffer).getUint16(WireHeader.CrcOffset, true), referenceCrc16(payload))
      const carrier = new Uint8Array(frame.length + 7)
      carrier.set(frame, offset)
      const view = carrier.subarray(offset, offset + frame.length)
      assert.deepEqual(decodeFrame(view, FrameType.ArticleDetail).payload, payload)
      if (length > 0) {
        view[view.length - 1] ^= 1
        assert.throws(() => decodeFrame(view, FrameType.ArticleDetail), ProtocolError)
      }
    }
  }
})

test('AEDS CRC matches independent MODBUS for unaligned views, scratch boundaries and incremental updates', async () => {
  assert.equal(await prepareAedsCrc(), true)
  const scratch = 65536 - AEDS_CRC_SLICES * 512
  const storage = new Uint8Array(3 * scratch + 68)
  for (let i = 0; i < storage.length; i++) storage[i] = (i * 41 + (i >>> 7)) & 255
  const original = storage.slice()
  for (let n = 255; n <= 512; n++) {
    const offset = n % 64
    const input = storage.subarray(offset, offset + n)
    const seed = (n * 197) & 0xffff
    assert.equal(crc16(input, seed), referenceCrc16(input, seed))
  }
  for (const n of [
    8191, 8192, 8193, 8223, 8224, 49151, 49152, 49153, 98304, 147459,
    scratch - 1, scratch, scratch + 1, 2 * scratch, 3 * scratch + 1,
  ]) {
    const input = storage.subarray(3, 3 + n)
    const expected = referenceCrc16(input)
    assert.equal(crc16(input), expected)
    let state = 0xffff
    for (let i = 0; i < n; i += 16381) state = crc16(input.subarray(i, i + 16381), state)
    assert.equal(state, expected)
  }
  assert.deepEqual(storage, original)
})

function streamOf(...chunks: Uint8Array<ArrayBuffer>[]) {
  let i = 0
  return new ReadableStream<Uint8Array<ArrayBuffer>>({
    pull(controller) {
      if (i < chunks.length) controller.enqueue(chunks[i++])
      else controller.close()
    },
  })
}

test('AEDS reader keeps a single view and validates all header splits, empty chunks and EOF', async () => {
  const data = Uint8Array.from({ length: 251 }, (_, i) => i)
  const frame = encodeFrame(FrameType.ArticleDetail, data)
  const view = new Uint8Array(frame.length + 7)
  view.set(frame, 3)
  const single = await readFrame(streamOf(view.subarray(3, 3 + frame.length)))
  assert.equal(single.payload.buffer, view.buffer)
  assert.equal(single.payload.byteOffset, 3 + WireHeader.HeaderSize)
  for (let split = 0; split <= WireHeader.HeaderSize + 1; split++) {
    const body = streamOf(frame.subarray(0, split), new Uint8Array(), frame.subarray(split, 25), frame.subarray(25))
    const parsed = await readFrame(body)
    assert.equal(parsed.type, FrameType.ArticleDetail)
    assert.deepEqual(parsed.payload, data)
    assert.equal(body.locked, false)
  }
  const bytes = Array.from(frame, (_, i) => frame.subarray(i, i + 1))
  assert.deepEqual((await readFrame(streamOf(...bytes))).payload, data)
  const empty = encodeFrame(FrameType.EmptySuccess, new Uint8Array())
  assert.equal((await readFrame(streamOf(empty))).payload.length, 0)
  for (const input of [streamOf(), streamOf(frame.subarray(0, 15)), streamOf(frame.subarray(0, -1)),
    streamOf(frame, new Uint8Array([0])), streamOf(frame, frame)]) {
    await assert.rejects(readFrame(input), ProtocolError)
    assert.equal(input.locked, false)
  }
  frame[frame.length - 1] ^= 1
  await assert.rejects(readFrame(streamOf(frame.subarray(0, 33), frame.subarray(33))), ProtocolError)
})

async function expectEarlyRejection(...chunks: Uint8Array<ArrayBuffer>[]) {
  let canceled = false
  let calls = 0
  const stream = new ReadableStream<Uint8Array<ArrayBuffer>>({
    pull(controller) {
      if (calls < chunks.length) controller.enqueue(chunks[calls++])
      else controller.error(new Error('Unexpected read after invalid frame'))
    },
    cancel() { canceled = true; throw new Error('Transport already closed') },
  }, { highWaterMark: 0 })
  await assert.rejects(readFrame(stream), ProtocolError)
  assert.equal(calls, chunks.length)
  assert.equal(canceled, true)
  assert.equal(stream.locked, false)
}

test('AEDS rejects an invalid prefix without waiting for the body or losing the validation error', async () => {
  for (const offset of [0, WireHeader.VersionOffset, WireHeader.LengthOffset, WireHeader.FlagsOffset,
    WireHeader.TypeOffset, WireHeader.PayloadLengthOffset]) {
    const first = encodeFrame(FrameType.ArticleDetail, new Uint8Array())
    const view = new DataView(first.buffer)
    if (offset === WireHeader.PayloadLengthOffset) view.setUint32(offset, WireLimits.MaxPayloadBytes + 1, true)
    else if (offset === WireHeader.TypeOffset) view.setUint16(offset, 65535, true)
    else first[offset] ^= 1
    await expectEarlyRejection(first)
  }
  for (const size of [WireLayouts.ErrorBytes - 1, WireLayouts.ErrorBytes + 1, WireLimits.MaxPayloadBytes]) {
    const first = encodeFrame(FrameType.ApiError, new Uint8Array())
    new DataView(first.buffer).setUint32(WireHeader.PayloadLengthOffset, size, true)
    await expectEarlyRejection(first.subarray(0, 7), first.subarray(7))
  }
})

test('AEDS cancels a complete bad checksum before reading EOF', async () => {
  for (const size of [0, 23, 65536, 65539]) {
    const bytes = encodeFrame(FrameType.ArticleDetail, new Uint8Array(size))
    bytes[WireHeader.CrcOffset] ^= 1
    await expectEarlyRejection(bytes)
    if (size >= 65536) {
      const split = WireHeader.HeaderSize + 32768
      await expectEarlyRejection(bytes.subarray(0, split), bytes.subarray(split))
    }
  }
})

test('AEDS growth handles partial final windows and keeps checking EOF', async () => {
  const data = new Uint8Array(262145)
  for (let i = 0; i < data.length; i++) data[i] = (i * 17 + (i >>> 6)) & 255
  for (const length of [65535, 65536, 65537, 262143, 262144, 262145]) {
    const payload = data.subarray(0, length)
    const bytes = encodeFrame(FrameType.ArticleDetail, payload)
    const parts = [bytes.subarray(0, 17)]
    for (let at = 17; at < bytes.length; at += 16384) parts.push(bytes.subarray(at, at + 16384))
    const result = await readFrame(streamOf(...parts))
    assert.deepEqual(result.payload, payload)
    assert.equal(result.payload.byteLength, payload.byteLength)
    await assert.rejects(readFrame(streamOf(...parts.slice(0, -1))), ProtocolError)
    await expectEarlyRejection(...parts, new Uint8Array(1))
  }
})

test('AEDS reader accepts exactly 4 MiB and checks every partial checksum window', async () => {
  const data = new Uint8Array(WireLimits.MaxPayloadBytes)
  for (let i = 0; i < data.length; i++) data[i] = (i * 37 + (i >>> 8)) & 255
  const bytes = encodeFrame(FrameType.ArticleDetail, data)
  const pieces = [bytes.subarray(0, 7), bytes.subarray(7, 17)]
  for (let i = 17; i < bytes.length; i += 31997) pieces.push(bytes.subarray(i, i + 31997))
  const result = await readFrame(streamOf(...pieces))
  assert.deepEqual(result.payload, data)
  assert.equal(result.payload.byteLength, data.length)
  bytes[65530] ^= 1
  await assert.rejects(readFrame(streamOf(...pieces)), ProtocolError)
})

test('AEDS enforces the expected response type at the header and allows framed API errors', async () => {
  const mismatch = encodeFrame(FrameType.ArticleList, new Uint8Array(8))
  const payload = new Uint8Array(WireLayouts.ErrorBytes)
  payload.set([2, 4])
  new DataView(payload.buffer).setUint32(WireLayouts.ErrorStatusOffset, 404, true)
  const error = encodeFrame(FrameType.ApiError, payload)
  await assert.rejects(readFrame(streamOf(mismatch), FrameType.ArticleDetail), ProtocolError)
  const parsed = await readFrame(streamOf(error), FrameType.ArticleDetail)
  assert.equal(parsed.type, FrameType.ApiError)
  assert.equal(decodeApiError(parsed.payload, 404).status, 404)
})

test('V3 transport requires well-formed UTF-8 inside a verified frame', async () => {
  const saved = globalThis.fetch
  try {
    let response = encodeFrame(FrameType.EmptySuccess, new TextEncoder().encode('{"value":"网页"}'))
    globalThis.fetch = async () => new Response(streamOf(response.subarray(0, 5), response.subarray(5)), {
      headers: { 'Content-Type': 'application/octet-stream' },
    })
    assert.deepEqual(await v3Request('GET', '/test'), { value: '网页' })
    response = encodeFrame(FrameType.EmptySuccess, Uint8Array.of(34, 0xff, 34))
    await assert.rejects(v3Request('GET', '/test'), TypeError)
  } finally {
    globalThis.fetch = saved
  }
})

test('Wide search manifests verify the native digest domain', async () => {
  const entry = WireLayouts.SearchWideManifestHeaderSize
  const payload = new Uint8Array(entry + WireLayouts.SearchWideManifestPageRecordSize)
  const view = new DataView(payload.buffer)
  const pageLength = WireLayouts.SearchPackagePayloadOffset + WireLayouts.SearchShardHeaderSize +
    WireLayouts.SearchDocumentRecordSize
  view.setInt32(0, WireLayouts.SearchWideManifestVersion, true)
  view.setBigInt64(4, 7n, true)
  view.setInt32(12, 1, true)
  view.setInt32(16, 1, true)
  view.setBigInt64(20, BigInt(pageLength), true)
  view.setInt32(entry, 1, true)
  view.setInt32(entry + 4, 1, true)
  view.setInt32(entry + 8, 5, true)
  view.setInt32(entry + 12, 5, true)
  view.setInt32(entry + 24, pageLength, true)
  payload.fill(0x5a, entry + 28)

  const digestFor = (domain: string) => createHash('sha256')
    .update(domain, 'ascii')
    .update(payload.subarray(12, 28))
    .update(payload.subarray(entry))
    .digest()
  const domain = 'public-search-fspk-manifest-v1'
  const nativeDigest = digestFor(domain)
  let digest = nativeDigest
  const originalFetch = globalThis.fetch
  globalThis.fetch = async url => {
    assert.equal(url, WireRoutes.PublicSearchWideManifest)
    payload.set(digest, 28)
    return new Response(encodeFrame(FrameType.PublicSearchWideManifest, payload), {
      headers: {
        'Cache-Control': 'no-store',
        'Content-Type': 'application/octet-stream',
        [WireHeaders.SearchIndexGeneration]: '7',
        [WireHeaders.SearchCorpusDigest]: digest.toString('hex'),
        [WireHeaders.SearchIndexPages]: '1',
      },
    })
  }
  try {
    const manifest = await fetchWideSearchManifest()
    assert.equal(manifest.digest, nativeDigest.toString('hex'))
    assert.equal(manifest.pages[0].firstArticleId, 5)
    // The alternative digest matches the header and the frame CRC, but changes the preimage.
    digest = digestFor(domain + '\0')
    await assert.rejects(fetchWideSearchManifest(), error =>
      error instanceof ProtocolError && error.message === 'Invalid wide search manifest digest')
  } finally {
    globalThis.fetch = originalFetch
  }
})

test('Site traffic analytics POD decoders and CSV export neutralize formulas and enforce bounds', () => {
  const w = new PodWriter()
  w.bool(true).bool(true).i32(1).bool(false).i32(180).i32(14)
  // 11 KPIs
  w.i64(120n).i64(100n).i64(64n).i64(50n).i64(9n).i64(33n).i64(25n).i64(18n).i64(14n).i64(7n).i64(5n)
  // 1 series point
  w.i32(1).text('2026-12-07', 20).i64(120n).i64(64n).i64(100n).i64(33n)
  // 1 region
  w.i32(1).text('CN-SH', 7).i64(90n)
  // 1 path with formula-like article title to test CSV sanitization
  w.i32(1).text('/article/1', 128).i32(1).text('=HYPERLINK("bad")', 256).i64(60n).i64(33n)
  // 1 channel
  w.i32(1).i32(1).i64(40n)
  // 1 referrer
  w.i32(1).i32(1).text('google.com', 128).i64(40n)
  // 1 device
  w.i32(1).i32(0).i64(80n)
  // 2 browsers (human + bot)
  w.i32(2).i32(1).bool(false).i64(80n).i32(5).bool(true).i64(18n)
  // 4 dwell buckets
  w.i64(5n).i64(10n).i64(12n).i64(6n)

  const snap = decodeAdminSiteTraffic(w.finish())
  assert.equal(snap.window, '7d')
  assert.equal(snap.totalViews, 120)
  assert.equal(snap.totalUniqueVisitors, 64)
  assert.equal(snap.topPaths[0]?.title, '=HYPERLINK("bad")')
  assert.equal(snap.dwell.from60To180s, 12)

  const csv = buildSiteTrafficCsv(snap)
  assert.ok(csv.startsWith('\uFEFFsection,key,label,value,secondary,tertiary\r\n'))
  assert.ok(csv.includes("'=HYPERLINK("))

  // Article drill-down decoder (including verbatim per-article regions)
  const aw = new PodWriter()
  aw.i32(1).text('Test Article', 256).i32(0).i64(128n).i64(60n).i64(33n)
  aw.i64(5n).i64(10n).i64(12n).i64(6n)
  aw.i32(1).text('2026-12-07T12:00Z', 20).i64(8n)
  for (let h = 0; h < 24; h++) aw.i64(BigInt(h === 12 ? 8 : 0))
  aw.bool(true).i32(2).text('CN-SH', 7).i64(14n).text('SG', 7).i64(1n)
  const detail = decodeAdminSiteTrafficArticleDetail(aw.finish())
  assert.equal(detail.articleId, 1)
  assert.equal(detail.window, '24h')
  assert.equal(detail.points[0]?.reads, 8)
  assert.equal(detail.hourOfDay[12], 8)
  assert.equal(detail.regionsConfigured, true)
  assert.deepEqual(detail.regions, [
    { region: 'CN-SH', views: 14 },
    { region: 'SG', views: 1 },
  ])

  const badAw = new PodWriter()
  badAw.i32(1).text('Test Article', 256).i32(0).i64(0n).i64(0n).i64(0n)
  badAw.i64(0n).i64(0n).i64(0n).i64(0n)
  badAw.i32(0)
  for (let h = 0; h < 24; h++) badAw.i64(0n)
  badAw.bool(false).i32(1).text('US', 7).i64(1n)
  assert.throws(() => decodeAdminSiteTrafficArticleDetail(badAw.finish()), ProtocolError)
})
