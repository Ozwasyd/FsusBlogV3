import { ProtocolError } from '../contracts/aeds.ts'
import {
  accumulateGlobalCorpusStats, allocateSinglePrefixWeights, pageFrequencyBytes, summarizeAdmittedPage,
  type GlobalCorpusStats, type PageFrequencies,
} from '../contracts/local-search.ts'
import type { SearchQueryPlan } from '../contracts/search-query-plan.ts'
import type { WideSearchStorage, WideSearchStorageOwner } from './wideSearchStorage.ts'
import { verifyWideSearchPageBytes, type WideSearchPage } from './wideSearchWire.ts'

export const maxVerifiedPageCacheBytes = 32 * 1024 * 1024
export type CorpusWindow = Readonly<{ parts: readonly WideSearchPage[]; length: number }>
type FrequencyCache = {
  pages: Map<number, PageFrequencies>
  excess: number
  sampledBytes: number
  sampledCost: number
  rawLimit: number
}

export type VerifiedPageCache = {
  pages: Map<number, Uint8Array<ArrayBuffer>>
  bytes: number
  frequencies?: FrequencyCache
}

export function createVerifiedPageCache(total: number): VerifiedPageCache {
  const cache: VerifiedPageCache = { pages: new Map(), bytes: 0 }
  if (total > maxVerifiedPageCacheBytes) {
    cache.frequencies = {
      pages: new Map(), excess: total - maxVerifiedPageCacheBytes,
      sampledBytes: 0, sampledCost: 0, rawLimit: maxVerifiedPageCacheBytes,
    }
  }
  return cache
}

// Estimate how much of the raw cache to leave for the uncached tail. A summary
// trades its size in cache bytes for (page size - summary size) bytes of coverage.
// Limit displacement to one quarter. A poor estimate only costs extra reads.
function sampleFrequencies(cache: FrequencyCache, pages: readonly Uint8Array[]) {
  if (cache.pages.size) return
  for (const page of pages) {
    cache.sampledBytes += page.byteLength
    cache.sampledCost += pageFrequencyBytes(page)
  }
  const saving = cache.sampledBytes - cache.sampledCost
  const reserve = saving > 0 ? Math.ceil(cache.excess * cache.sampledCost / saving) : 0
  cache.rawLimit = maxVerifiedPageCacheBytes - Math.min(maxVerifiedPageCacheBytes / 4, reserve)
}

export type ScanPages = (
  visit: (bytes: Uint8Array<ArrayBuffer>, page: WideSearchPage) => void,
  wanted?: ReadonlyMap<number, unknown> | ReadonlySet<number>,
) => Promise<void>

export function createWideSearchReader(
  storage: Pick<WideSearchStorage, 'readWindow'>,
  owner: WideSearchStorageOwner,
  windows: readonly CorpusWindow[],
  cache: VerifiedPageCache,
  signal: AbortSignal,
  check: (signal: AbortSignal) => void,
) {
  // The reader belongs to one query. Page-sized allocations let any new
  // verified backing reclaim space without evicting other pages or summaries.
  const weights: (Uint16Array<ArrayBuffer> | undefined)[] = []
  let scratchBytes = 0
  function collectPageStats(
    bytes: Uint8Array<ArrayBuffer>, page: WideSearchPage, plan: SearchQueryPlan, stats: GlobalCorpusStats,
  ) {
    if (weights[page.number - 1]) throw new ProtocolError('Duplicate wide search weight page')
    const available = maxVerifiedPageCacheBytes - cache.bytes - scratchBytes
    const view = allocateSinglePrefixWeights(plan, page.documentCount, available)
    const matches = accumulateGlobalCorpusStats(bytes, plan, stats, view)
    // Large corpora score only candidate pages. Leave room for later matches.
    if (view && (matches || !cache.frequencies)) {
      weights[page.number - 1] = view
      scratchBytes += view.byteLength
    }
    return matches
  }

  function weightsFor(page: WideSearchPage) {
    return weights[page.number - 1]
  }

  function makeRoom(size: number) {
    const available = maxVerifiedPageCacheBytes - cache.bytes - size
    while (weights.length && scratchBytes > available) {
      scratchBytes -= weights.pop()?.byteLength ?? 0
    }
  }

  // Admission and storage reads both reach this point after checking every supplied page.
  function rememberVerifiedWindow(
    window: CorpusWindow, parts: readonly WideSearchPage[], loaded: readonly Uint8Array<ArrayBuffer>[],
  ) {
    if (cache.bytes >= maxVerifiedPageCacheBytes) return
    const index = cache.frequencies
    if (index) sampleFrequencies(index, loaded)
    const rawLimit = index?.rawLimit ?? maxVerifiedPageCacheBytes
    const backing = loaded[0].buffer
    if (owner.layout === 'packed' && parts.length > 1 && parts.length === window.parts.length &&
        !index?.pages.size && backing.byteLength === window.length && cache.bytes + backing.byteLength <= rawLimit &&
        loaded.every(bytes => bytes.buffer === backing)) {
      // Retain a shared backing only after every page in it has been verified.
      makeRoom(backing.byteLength)
      for (let i = 0; i < parts.length; i++) cache.pages.set(parts[i].number, loaded[i])
      cache.bytes += backing.byteLength
      return
    }
    for (let i = 0; i < parts.length; i++) {
      const { number } = parts[i]
      if (index?.pages.has(number)) continue
      const bytes = loaded[i]
      if (cache.bytes + bytes.byteLength <= rawLimit) {
        makeRoom(bytes.byteLength)
        // A single page must not pin a larger backing buffer.
        const page = bytes.byteLength === bytes.buffer.byteLength ? bytes : bytes.slice()
        cache.pages.set(number, page)
        cache.bytes += page.buffer.byteLength
      } else if (index) {
        const remaining = maxVerifiedPageCacheBytes - cache.bytes
        if (scratchBytes) {
          const size = pageFrequencyBytes(bytes)
          if (size > remaining) continue
          makeRoom(size)
        }
        const page = summarizeAdmittedPage(bytes, remaining)
        if (!page) continue
        index.pages.set(number, page)
        cache.bytes += page.hashes.buffer.byteLength
      }
    }
  }

  const scan: ScanPages = async (visit, wanted) => {
    // Storage permits one operation at a time. Only the digests within one window run in parallel.
    for (const window of windows) {
      check(signal)
      const parts = wanted ? window.parts.filter(part => wanted.has(part.number)) : window.parts
      if (!parts.length) continue
      const missing = parts.filter(part => !cache.pages.has(part.number))
      const loaded = missing.length ? await storage.readWindow(owner, window, missing, signal) : []
      if (loaded.length !== missing.length) throw new ProtocolError('Missing wide search page')
      if (missing.length === 1) {
        await verifyWideSearchPageBytes(missing[0], loaded[0], signal)
      } else if (missing.length > 1) {
        await Promise.all(missing.map((part, i) => verifyWideSearchPageBytes(part, loaded[i], signal)))
      }

      // Consume the original miss list before updating the cache, even when only some pages fit.
      let offset = 0
      for (const part of parts) {
        check(signal)
        const bytes = missing[offset] === part ? loaded[offset++] : cache.pages.get(part.number)
        if (!bytes) throw new ProtocolError('Missing wide search page')
        visit(bytes, part)
      }
      if (!missing.length || cache.bytes >= maxVerifiedPageCacheBytes) continue
      check(signal)
      rememberVerifiedWindow(window, missing, loaded)
    }
  }
  return { scan, rememberVerifiedWindow, collectPageStats, weightsFor }
}
