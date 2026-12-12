import { ApiError, ProtocolError } from '../contracts/aeds.ts'
import {
  accumulateGlobalCorpusStats, accumulatePageFrequencies, allocateSinglePrefixWeights, createGlobalCorpusStats,
  decodeCorpusDocuments, encodeLocalSearchResult, finalizeGlobalCorpusStats, planLocalSearchQuery, scoreAdmittedCorpusPageGlobal,
  selectGlobalTieredHits, validateCorpusPage, type GlobalCorpusStats, type PageFrequencies, type PublicSearchSort,
} from '../contracts/local-search.ts'
import type { SearchQueryPlan } from '../contracts/search-query-plan.ts'
import type { ArticleCard } from '../contracts/public-articles.ts'
import {
  createVerifiedPageCache, createWideSearchReader, maxVerifiedPageCacheBytes,
  type CorpusWindow, type ScanPages, type VerifiedPageCache,
} from './wideSearchReader.ts'
import {
  wideSearchReadWindowBytes, wideSearchReadWindowPages, withWideSearchStorage, type WideSearchStorage,
  type WideSearchStorageOwner,
} from './wideSearchStorage.ts'
import {
  fetchWideSearchManifest, fetchWideSearchPage, verifyWideSearchGeneration, wideSearchAttemptMs,
  type WideSearchIdentity, type WideSearchManifest, type WideSearchPage,
} from './wideSearchWire.ts'

type Result = { frame: Uint8Array<ArrayBuffer>; identity: WideSearchIdentity | null }
type CachedCorpus = WideSearchStorageOwner & { manifest: WideSearchManifest }
type AdmissionStats = { stats: GlobalCorpusStats; candidates: Set<number> }
type CachedRanking = {
  corpus: CachedCorpus
  normalizedQuery: string
  sort: PublicSearchSort
  positions: Uint32Array
}

const rowsPerSlot = 256 // Each FSPK page contains at most 200 articles.
const widePrefetchConcurrency = 4

function sameIdentity(left: WideSearchIdentity, right: WideSearchIdentity) {
  return left.generation === right.generation && left.digest === right.digest && left.pageCount === right.pageCount
}

function sameOwner(left: WideSearchStorageOwner | undefined, right: WideSearchStorageOwner) {
  return left !== undefined && left.owner === right.owner && left.layout === right.layout
}

function corpusWindows(pages: readonly WideSearchPage[]): CorpusWindow[] {
  const windows: CorpusWindow[] = []
  for (let start = 0; start < pages.length;) {
    let end = start + 1
    let length = pages[start].length
    // A single valid page may exceed the window budget.
    while (end < pages.length && end - start < wideSearchReadWindowPages &&
        length + pages[end].length <= wideSearchReadWindowBytes) {
      length += pages[end].length
      end++
    }
    windows.push({ parts: pages.slice(start, end), length })
    start = end
  }
  return windows
}

function validatePage(bytes: Uint8Array, page: WideSearchPage) {
  const summary = validateCorpusPage(bytes, undefined, true)
  if (summary.docCount !== page.documentCount ||
      summary.firstArticleId !== page.firstArticleId || summary.lastArticleId !== page.lastArticleId) {
    throw new ProtocolError('Invalid wide search corpus article range')
  }
}

async function rankPages(
  plan: SearchQueryPlan,
  sort: PublicSearchSort,
  manifest: WideSearchManifest,
  scan: ScanPages,
  admission?: AdmissionStats,
  frequencies?: ReadonlyMap<number, PageFrequencies>,
) {
  // Reserve scratch from the bytes left after retaining the entire pinned corpus.
  const prefixWeights = allocateSinglePrefixWeights(plan, manifest.documentCount,
    maxVerifiedPageCacheBytes - manifest.byteCount)
  let pageIndex = 0
  let rowOffset = 0
  function weightsFor(page: WideSearchPage) {
    if (!prefixWeights) return undefined
    if (manifest.pages[pageIndex] !== page) throw new ProtocolError('Invalid wide search ranking page order')
    pageIndex++
    const start = rowOffset
    rowOffset += page.documentCount
    return prefixWeights.subarray(start, rowOffset)
  }

  // Pass 1: exact corpus-wide statistics across all pages so ranking is invariant to partitioning
  const stats = admission?.stats ?? createGlobalCorpusStats()
  // Only filter when the corpus exceeds the verified cache. Smaller corpora can reuse
  // both cached pages and the single-prefix scratch in the original manifest order.
  const candidates = admission?.candidates ??
    (manifest.byteCount > maxVerifiedPageCacheBytes ? new Set<number>() : undefined)
  if (!admission) {
    let pending: Set<number> | undefined
    if (frequencies?.size && candidates) {
      pending = new Set()
      for (const page of manifest.pages) {
        const saved = frequencies.get(page.number)
        const matches = saved && accumulatePageFrequencies(saved, plan, stats)
        if (matches === undefined) pending.add(page.number)
        else if (matches) candidates.add(page.number)
      }
    }
    await scan((bytes, page) => {
      const hasRows = accumulateGlobalCorpusStats(bytes, plan, stats, weightsFor(page))
      if (hasRows) candidates?.add(page.number)
    }, pending?.size === manifest.pages.length ? undefined : pending)
  }
  finalizeGlobalCorpusStats(stats)

  // Pass 2: concept-aware scoring using global statistics
  pageIndex = 0
  rowOffset = 0
  const hits: { position: number; id: number; publishedAt: number; score: number; tier: 0 | 1 }[] = []
  await scan((bytes, page) => {
    for (const hit of scoreAdmittedCorpusPageGlobal(bytes, plan, stats, weightsFor(page))) {
      hits.push({
        position: (page.number - 1) * rowsPerSlot + hit.row,
        id: hit.id,
        publishedAt: hit.publishedAt,
        score: hit.score,
        tier: hit.tier ?? 0,
      })
    }
  }, candidates?.size === manifest.pages.length ? undefined : candidates)
  const ordered = selectGlobalTieredHits(hits, plan, sort)
  const positions = new Uint32Array(ordered.length)
  for (let i = 0; i < ordered.length; i++) positions[i] = ordered[i].position
  return positions
}

async function readResults(positions: Uint32Array, page: number, size: number, scan: ScanPages) {
  const start = (page - 1) * size
  const selected = positions.subarray(start, start + size)
  const items = new Array<ArticleCard>(selected.length)
  if (!selected.length) return encodeLocalSearchResult(items, positions.length)
  const needed = new Map<number, { row: number; result: number }[]>()
  for (const [result, position] of selected.entries()) {
    const number = Math.floor(position / rowsPerSlot) + 1
    const selection = needed.get(number) ?? []
    selection.push({ row: position % rowsPerSlot, result })
    needed.set(number, selection)
  }
  // Read in storage order, then restore the ranking order in the result frame.
  let hydrated = 0
  await scan((bytes, part) => {
    const selection = needed.get(part.number)!
    const decoded = decodeCorpusDocuments(bytes, selection.map(entry => entry.row))
    for (let i = 0; i < selection.length; i++) items[selection[i].result] = decoded[i]
    hydrated += decoded.length
  }, needed)
  if (hydrated !== selected.length) throw new ProtocolError('Missing wide search result page')
  return encodeLocalSearchResult(items, positions.length)
}

export function createWideSearch() {
  let preferred = false
  let retained: CachedCorpus | undefined
  let ranking: CachedRanking | undefined
  // Retain up to 32 MiB of already-verified pages across consecutive searches of the same
  // generation+digest+owner (strictly consulted only after live verifyWideSearchGeneration succeeds!).
  let retainedVerified: { corpus: CachedCorpus; cache: VerifiedPageCache } | undefined

  async function forget(storage: WideSearchStorage, corpus: CachedCorpus) {
    if (sameOwner(retained, corpus)) retained = undefined
    if (sameOwner(ranking?.corpus, corpus)) ranking = undefined
    if (sameOwner(retainedVerified?.corpus, corpus)) retainedVerified = undefined
    await storage.discard(corpus)
  }

  async function invalidate(identity: WideSearchIdentity) {
    const corpus = retained
    if (!corpus || !sameIdentity(corpus.manifest, identity)) return
    retained = undefined
    ranking = undefined
    retainedVerified = undefined
    await discardOwned(corpus)
  }

  function discardOwned(corpus: CachedCorpus) {
    return withWideSearchStorage(AbortSignal.timeout(5_000), storage => forget(storage, corpus))
  }

  async function search(
    query: string,
    page: number,
    size: number,
    request: AbortSignal,
    sort: PublicSearchSort = 'relevance',
    onWideAdmission?: () => void,
  ): Promise<Result | undefined> {
    if (!Number.isInteger(page) || page < 1 || page > 10000 || !Number.isInteger(size) || size < 1 || size > 100) {
      throw new ProtocolError('Invalid local search query page')
    }
    const plan = planLocalSearchQuery(query)
    request.throwIfAborted()
    if (plan.isEmpty || plan.isOverlongExactIdentifier) return { frame: encodeLocalSearchResult([], 0), identity: null }

    // Changing the query only cancels scoring and display. The active route owns admission.
    const deadline = Date.now() + wideSearchAttemptMs
    const attempt = AbortSignal.timeout(wideSearchAttemptMs)
    const scoring = AbortSignal.any([request, attempt])
    function check(signal: AbortSignal) {
      signal.throwIfAborted()
      if (Date.now() >= deadline) throw new DOMException('Wide search timed out', 'TimeoutError')
    }

    let manifest: WideSearchManifest
    try {
      manifest = await fetchWideSearchManifest(attempt)
    } catch (error) {
      if (!(error instanceof ApiError) || (error.status !== 404 && error.status !== 503)) throw error
      preferred = false
      return undefined
    }
    preferred = true
    onWideAdmission?.()

    let abandoned: CachedCorpus | undefined
    async function discard(storage: WideSearchStorage, corpus: CachedCorpus) {
      try {
        await forget(storage, corpus)
      } catch {
        abandoned = corpus
      }
    }

    async function run(storage: WideSearchStorage) {
      check(attempt)
      const windows = corpusWindows(manifest.pages)
      const existing = await storage.select(manifest, windows.length)
      // A different tab may have held the lock while the published generation changed.
      try {
        await verifyWideSearchGeneration(manifest, attempt)
      } catch (error) {
        if (existing !== undefined && (error instanceof ProtocolError || error instanceof ApiError &&
            (error.status === 409 || error.status === 404))) {
          await discard(storage, { manifest, ...existing })
        }
        throw error
      }
      check(attempt)
      const owner = existing ?? await storage.begin(manifest, windows.length)
      const corpus: CachedCorpus = { manifest, ...owner }
      let sealed = existing !== undefined
      const reuseVerified = sealed && retainedVerified !== undefined &&
        sameOwner(retainedVerified.corpus, corpus) &&
        sameIdentity(retainedVerified.corpus.manifest, manifest)
      // Keep the byte count with the map so cancellation cannot leave stale accounting.
      const cache = reuseVerified ? retainedVerified!.cache : createVerifiedPageCache(manifest.byteCount)
      if (!reuseVerified) retainedVerified = undefined
      const { scan, rememberVerifiedWindow } = createWideSearchReader(storage, owner, windows, cache, scoring, check)
      try {
        let admission: AdmissionStats | undefined
        let statsFailure: { cause: unknown } | undefined
        if (!sealed && owner.layout === 'packed') {
          const collectStats = manifest.byteCount > maxVerifiedPageCacheBytes
          const pages = manifest.pages
          const fetchCtrl = new AbortController()
          const fetchSignal = AbortSignal.any([attempt, fetchCtrl.signal])
          const inflight = new Map<number, Promise<Uint8Array<ArrayBuffer>>>()
          let nextToFetch = 0
          const schedulePrefetch = () => {
            while (nextToFetch < pages.length && inflight.size < widePrefetchConcurrency) {
              const part = pages[nextToFetch++]
              const promise = fetchWideSearchPage(manifest, part, fetchSignal)
              // Prevent unhandled rejection noise if an earlier page throws and cancels in-flight prefetches.
              promise.catch(() => {})
              inflight.set(part.number, promise)
            }
          }
          try {
            schedulePrefetch()
            for (const window of windows) {
              const bodies: Uint8Array<ArrayBuffer>[] = []
              for (const part of window.parts) {
                check(attempt)
                const pending = inflight.get(part.number) ?? fetchWideSearchPage(manifest, part, fetchSignal)
                inflight.delete(part.number)
                const bytes = await pending
                schedulePrefetch()
                validatePage(bytes, part)
                // Collect Pass 1 from verified input while it is resident. A superseded
                // query stops collecting here, while admission keeps its own lifetime.
                if (collectStats && !scoring.aborted && !statsFailure) {
                  check(attempt)
                  try {
                    admission ??= { stats: createGlobalCorpusStats(), candidates: new Set<number>() }
                    if (accumulateGlobalCorpusStats(bytes, plan, admission.stats)) admission.candidates.add(part.number)
                  } catch (cause) {
                    // Keep query errors private until the generation check and seal succeed.
                    admission = undefined
                    statsFailure = { cause }
                  }
                }
                bodies.push(bytes)
              }
              check(attempt)
              await storage.append(owner, window, bodies)
              rememberVerifiedWindow(window, window.parts, bodies)
            }
          } finally {
            fetchCtrl.abort()
          }
          await verifyWideSearchGeneration(manifest, attempt)
          check(attempt)
          await storage.seal(owner)
          sealed = true
        }
        retained = corpus
        check(scoring)
        if (statsFailure) throw statsFailure.cause
        const cached = ranking
        const current = cached && sameOwner(cached.corpus, corpus) && sameIdentity(cached.corpus.manifest, manifest) &&
          cached.sort === sort && cached.normalizedQuery === plan.normalizedText
          ? cached
          : {
              corpus, normalizedQuery: plan.normalizedText, sort,
              positions: await rankPages(plan, sort, manifest, scan, admission, cache.frequencies?.pages),
            }
        ranking = current
        const frame = await readResults(current.positions, page, size, scan)
        check(scoring)
        if (sealed && (cache.pages.size || cache.frequencies?.pages.size)) retainedVerified = { corpus, cache }
        const { generation, digest, pageCount } = manifest
        return { frame, identity: { generation, digest, pageCount } }
      } catch (error) {
        const interrupted = request.aborted && error === request.reason || attempt.aborted && error === attempt.reason ||
          error instanceof DOMException && error.name === 'TimeoutError'
        if (!sealed || !interrupted) {
          await discard(storage, corpus)
        }
        throw error
      }
    }

    try {
      return await withWideSearchStorage(attempt, run)
    } finally {
      if (abandoned) await discardOwned(abandoned).catch(() => {})
    }
  }

  return { search, invalidate, prefersWide: () => preferred }
}
