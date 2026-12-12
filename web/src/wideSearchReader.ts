import { ProtocolError } from '../contracts/aeds.ts'
import type { WideSearchStorage, WideSearchStorageOwner } from './wideSearchStorage.ts'
import { verifyWideSearchPageBytes, type WideSearchPage } from './wideSearchWire.ts'

export const maxVerifiedPageCacheBytes = 32 * 1024 * 1024
export type CorpusWindow = Readonly<{ parts: readonly WideSearchPage[]; length: number }>
export type VerifiedPageCache = { pages: Map<number, Uint8Array<ArrayBuffer>>; bytes: number }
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
  function rememberVerifiedPage(number: number, bytes: Uint8Array<ArrayBuffer>) {
    if (cache.pages.has(number) || cache.bytes + bytes.byteLength > maxVerifiedPageCacheBytes) return
    // A single page must not pin a larger backing buffer.
    const page = bytes.byteLength === bytes.buffer.byteLength ? bytes : bytes.slice()
    cache.pages.set(number, page)
    cache.bytes += page.buffer.byteLength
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
      const backing = loaded[0].buffer
      if (owner.layout === 'packed' && missing.length > 1 && missing.length === window.parts.length &&
          backing.byteLength === window.length && cache.bytes + backing.byteLength <= maxVerifiedPageCacheBytes &&
          loaded.every(bytes => bytes.buffer === backing)) {
        // Retain a shared backing only after every page in it has been verified.
        for (let i = 0; i < missing.length; i++) cache.pages.set(missing[i].number, loaded[i])
        cache.bytes += backing.byteLength
      } else {
        for (let i = 0; i < missing.length; i++) rememberVerifiedPage(missing[i].number, loaded[i])
      }
    }
  }
  return { scan, rememberVerifiedPage }
}
