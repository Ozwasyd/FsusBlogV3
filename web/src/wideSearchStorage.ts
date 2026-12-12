import { ProtocolError } from '../contracts/aeds.ts'
import { WireLimits } from '../contracts/wire.generated.ts'
import * as corpusDb from './searchStorageDatabase.ts'

export type WideSearchStorageIdentity = Readonly<{
  generation: string
  digest: string
  pageCount: number
  byteCount: number
}>

export type PackedWideSearchStorageOwner = Readonly<{ owner: string; layout: 'packed' }>
export type WideSearchStorageOwner = PackedWideSearchStorageOwner | Readonly<{ owner: string; layout: 'pages' }>
export type WideSearchStoragePage = Readonly<{ number: number; offset: number; length: number }>
export type WideSearchStorageWindow = Readonly<{ parts: readonly WideSearchStoragePage[]; length: number }>

export interface WideSearchStorage {
  select(identity: WideSearchStorageIdentity, windowCount: number): Promise<WideSearchStorageOwner | undefined>
  begin(identity: WideSearchStorageIdentity, windowCount: number): Promise<PackedWideSearchStorageOwner>
  append(owner: PackedWideSearchStorageOwner, window: WideSearchStorageWindow, bodies: readonly Uint8Array[]): Promise<void>
  seal(owner: PackedWideSearchStorageOwner): Promise<void>
  readWindow(owner: WideSearchStorageOwner, window: WideSearchStorageWindow, parts: readonly WideSearchStoragePage[],
    signal: AbortSignal): Promise<Uint8Array<ArrayBuffer>[]>
  discard(owner: WideSearchStorageOwner): Promise<void>
}

type State = WideSearchStorageIdentity & {
  owner: string
  status: 'loading' | 'sealed'
  writtenPages: number
  writtenBytes: number
}
type PackedState = State & { windowCount: number; writtenWindows: number }
type Stores = { state?: State | PackedState; metadata: IDBObjectStore; pages: IDBObjectStore }
type Guard = (work: () => void) => void
type Operation<T> = (stores: Stores, complete: (value: T) => void, guard: Guard) => void

const databaseName = 'fsusblog-v2-wide-search-v1'
const packedStateKey = 'packed-corpus'
const packedWindowPrefix = 'packed-window'
const ownerPattern = /^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$/
export const wideSearchReadWindowPages = 8
export const wideSearchReadWindowBytes = 2 * 1024 * 1024

export function canUseWideSearchStorage(): boolean {
  return corpusDb.isAvailable('wide')
}

/** The caller supplies the wall deadline and freshly verified public identity. */
export async function withWideSearchStorage<T>(signal: AbortSignal,
  operation: (storage: WideSearchStorage) => Promise<T>): Promise<T> {
  signal.throwIfAborted()
  if (!canUseWideSearchStorage()) throw new ProtocolError('Wide search storage is unavailable')

  return navigator.locks.request(databaseName, { mode: 'exclusive', signal }, async () => {
    signal.throwIfAborted()
    const database = await corpusDb.open(databaseName, signal, () => new ProtocolError('Wide search storage is blocked'))
    const stop = new AbortController()
    const scoped = AbortSignal.any([signal, stop.signal])
    let pending: Promise<unknown> | undefined
    database.onversionchange = () => {
      stop.abort(new ProtocolError('Wide search storage changed version'))
      database.close()
    }
    database.onclose = () => stop.abort(new ProtocolError('Wide search storage closed'))

    async function scopedOperation<V>(start: (signal: AbortSignal) => Promise<V>, request?: AbortSignal): Promise<V> {
      const signal = request ? AbortSignal.any([scoped, request]) : scoped
      signal.throwIfAborted()
      if (pending) throw new ProtocolError('Concurrent wide search storage operation')
      const task = start(signal)
      pending = task
      try {
        return await task
      } finally {
        pending = undefined
      }
    }

    function run<V>(mode: IDBTransactionMode, layout: WideSearchStorageOwner['layout'], work: Operation<V>,
      request?: AbortSignal): Promise<V> {
      return scopedOperation(signal => transaction(database, mode, layout, signal, work), request)
    }

    const storage: WideSearchStorage = {
      select(identity, windowCount) {
        const requested = copyIdentity(identity)
        return run<WideSearchStorageOwner | undefined>('readonly', 'packed', ({ state, metadata }, complete, guard) => {
          if (state?.status === 'sealed' && 'windowCount' in state && state.windowCount === windowCount &&
              sameIdentity(state, requested)) {
            complete({ owner: state.owner, layout: 'packed' })
            return
          }
          const legacy = metadata.get(corpusDb.stateKey)
          legacy.onsuccess = () => guard(() => {
            const state = readState(legacy.result)
            complete(state?.status === 'sealed' && sameIdentity(state, requested)
              ? { owner: state.owner, layout: 'pages' } : undefined)
          })
        })
      },

      begin(identity, windowCount) {
        const requested = copyIdentity(identity)
        if (!validWindowCount(windowCount, requested.pageCount))
          throw new ProtocolError('Invalid wide search storage window count')
        const owner = crypto.randomUUID()
        return run<PackedWideSearchStorageOwner>('readwrite', 'packed', ({ state, metadata }, complete) => {
          if (state?.status === 'sealed' && 'windowCount' in state && state.windowCount === windowCount &&
              sameIdentity(state, requested))
            throw new ProtocolError('This wide search corpus is already sealed')
          // The v1 layout can still be read by older tabs. Replace only this layout's namespace.
          metadata.delete(packedWindowRange())
          const stateToWrite: PackedState = {
            ...requested, owner, status: 'loading', writtenPages: 0, writtenBytes: 0, windowCount, writtenWindows: 0,
          }
          metadata.put(stateToWrite, packedStateKey)
          complete({ owner, layout: 'packed' })
        })
      },

      append(owner, window, bodies) {
        return run('readwrite', 'packed', ({ state, metadata }, complete) => {
          const loading = requirePackedOwner(state, owner, 'loading')
          const first = validateWindow(window)
          const count = window.parts.length
          if (first.number !== loading.writtenPages + 1 || first.offset !== loading.writtenBytes || bodies.length !== count)
            throw new ProtocolError('Invalid wide search page sequence or size')
          const next = {
            ...loading, writtenPages: loading.writtenPages + count, writtenBytes: loading.writtenBytes + window.length,
            writtenWindows: loading.writtenWindows + 1,
          }
          if (!validPackedProgress(next)) throw new ProtocolError('Wide search storage budget exceeded')
          const parts = bodies.map((bytes, index) => {
            const { buffer, byteOffset, byteLength } = bytes
            if (!corpusDb.isFixedBuffer(buffer) || byteLength !== window.parts[index].length)
              throw new ProtocolError('Invalid wide search page byte count')
            return new Uint8Array(buffer, byteOffset, byteLength)
          })
          const body = new Blob(parts)
          if (body.size !== window.length) throw new ProtocolError('Invalid wide search packed window byte count')
          metadata.add({ owner: owner.owner, first: first.number, offset: first.offset, count, length: window.length, body },
            packedWindowKey(first.number))
          metadata.put(next, packedStateKey)
          complete(undefined)
        })
      },

      seal(owner) {
        return run('readwrite', 'packed', ({ state, metadata }, complete, guard) => {
          const loading = requirePackedOwner(state, owner, 'loading')
          if (!completeProgress(loading) || loading.writtenWindows !== loading.windowCount)
            throw new ProtocolError('Wide search storage is incomplete')
          const count = metadata.count(packedWindowRange())
          count.onsuccess = () => guard(() => {
            if (count.result !== loading.windowCount) throw new ProtocolError('Wide search stored window count changed')
            metadata.put({ ...loading, status: 'sealed' } satisfies PackedState, packedStateKey)
            complete(undefined)
          })
        })
      },

      async readWindow(owner, window, parts, signal) {
        const first = validateWindow(window)
        validateRequestedPages(window, parts, first.number)
        if (owner.layout === 'packed') {
          return scopedOperation(async signal => {
            const body = await transaction<Blob>(database, 'readonly', 'packed', signal, ({ state, metadata }, complete, guard) => {
              const sealed = requirePackedOwner(state, owner, 'sealed')
              validateWindowBounds(window, first, sealed)
              requestPackedWindow(metadata, owner.owner, window, first, guard, complete)
            })
            signal.throwIfAborted()
            // The record is validated above. Materialize just the span of the
            // requested pages, which can be sparse and in any order.
            let offset = window.length
            let end = 0
            for (const part of parts) {
              const at = part.offset - first.offset
              offset = Math.min(offset, at)
              end = Math.max(end, at + part.length)
            }
            const length = end - offset
            const source = length === window.length ? body : body.slice(offset, end)
            if (source.size !== length) throw new ProtocolError('Invalid wide search packed window byte count')
            const buffer = await source.arrayBuffer()
            signal.throwIfAborted()
            if (buffer.byteLength !== length) throw new ProtocolError('Invalid wide search packed window byte count')
            return parts.map(part => new Uint8Array(buffer, part.offset - first.offset - offset, part.length))
          }, signal)
        }
        return run<Uint8Array<ArrayBuffer>[]>('readonly', 'pages', ({ state, pages }, complete, guard) => {
          const sealed = requireOwner(state, owner.owner, 'sealed')
          validateWindowBounds(window, first, sealed)
          const result: Uint8Array<ArrayBuffer>[] = []
          // Chain legacy gets in their success handlers to keep one pending page clone.
          function next() {
            const part = parts[result.length]
            requestPage(pages, sealed, part.number, guard, bytes => {
              if (bytes.byteLength !== part.length) throw new ProtocolError('Invalid wide search page byte count')
              result.push(bytes)
              if (result.length === parts.length) complete(result)
              else next()
            })
          }
          next()
        }, signal)
      },

      discard(owner) {
        return run('readwrite', owner.layout, ({ state, metadata, pages }, complete) => {
          if (state?.owner === owner.owner) {
            if (owner.layout === 'packed') {
              metadata.delete(packedWindowRange())
              metadata.delete(packedStateKey)
            } else corpusDb.clearStores(metadata, pages)
          }
          complete(undefined)
        })
      },
    }

    try {
      const result = await operation(storage)
      scoped.throwIfAborted()
      return result
    } finally {
      // Keep the cross-tab lock until pending transactions and bounded Blob reads have settled.
      stop.abort()
      await pending?.catch(() => {})
      database.close()
    }
  })
}

function packedWindowKey(number: number): [string, number] {
  return [packedWindowPrefix, number]
}

function packedWindowRange(): IDBKeyRange {
  return IDBKeyRange.bound(packedWindowKey(1), packedWindowKey(WireLimits.SearchWideCorpusMaxPages))
}

function validateWindow(window: WideSearchStorageWindow): WideSearchStoragePage {
  const { parts, length } = window
  const first = parts[0]
  if (!first || parts.length > wideSearchReadWindowPages || parts.length > 1 && length > wideSearchReadWindowBytes ||
      !Number.isInteger(first.number) || first.number < 1 ||
      first.number + parts.length - 1 > WireLimits.SearchWideCorpusMaxPages ||
      !Number.isInteger(first.offset) || first.offset < 0)
    throw new ProtocolError('Invalid wide search stored page window')
  let byteCount = 0
  for (let index = 0; index < parts.length; index++) {
    const part = parts[index]
    if (part.number !== first.number + index || part.offset !== first.offset + byteCount)
      throw new ProtocolError('Invalid wide search stored page window')
    if (!corpusDb.validPageLength(part.length)) throw new ProtocolError('Invalid wide search page byte count')
    byteCount += part.length
  }
  if (length !== byteCount || first.offset + byteCount > WireLimits.SearchWideCorpusTotalBytes)
    throw new ProtocolError('Invalid wide search stored page window')
  return first
}

function validateRequestedPages(window: WideSearchStorageWindow, parts: readonly WideSearchStoragePage[],
  firstNumber: number): void {
  if (parts.length === 0 || parts.length > window.parts.length)
    throw new ProtocolError('Invalid wide search stored page window')
  for (const part of parts) {
    const declared = window.parts[part.number - firstNumber]
    if (!declared || part.number !== declared.number || part.offset !== declared.offset || part.length !== declared.length)
      throw new ProtocolError('Invalid wide search stored page window')
  }
}

function validateWindowBounds(window: WideSearchStorageWindow, first: WideSearchStoragePage, state: State): void {
  if (first.number + window.parts.length - 1 > state.pageCount || first.offset + window.length > state.byteCount)
    throw new ProtocolError('Invalid wide search stored page window')
}

function requestPackedWindow(metadata: IDBObjectStore, owner: string, window: WideSearchStorageWindow,
  first: WideSearchStoragePage, guard: Guard, receive: (body: Blob) => void): void {
  const request = metadata.get(packedWindowKey(first.number))
  request.onsuccess = () => guard(() => {
    const row: unknown = request.result
    if (typeof row !== 'object' || row === null || !('owner' in row) || row.owner !== owner ||
        !('first' in row) || row.first !== first.number || !('offset' in row) || row.offset !== first.offset ||
        !('count' in row) || row.count !== window.parts.length || !('body' in row) || !(row.body instanceof Blob))
      throw new ProtocolError('Wide search stored window is unavailable')
    if (!('length' in row) || row.length !== window.length || row.body.size !== window.length)
      throw new ProtocolError('Invalid wide search packed window byte count')
    receive(row.body)
  })
}

function requestPage(pages: IDBObjectStore, sealed: State, number: number, guard: Guard,
  receive: (bytes: Uint8Array<ArrayBuffer>) => void): void {
  if (!Number.isInteger(number) || number < 1 || number > sealed.pageCount)
    throw new ProtocolError('Invalid wide search stored page number')
  const request = pages.get(number)
  request.onsuccess = () => guard(() => {
    const row: unknown = request.result
    if (typeof row !== 'object' || row === null || !('owner' in row) || row.owner !== sealed.owner ||
        !('body' in row) || !corpusDb.isFixedBuffer(row.body) || !corpusDb.validPageLength(row.body.byteLength) ||
        !('length' in row) || row.length !== row.body.byteLength)
      throw new ProtocolError('Wide search stored page is unavailable')
    receive(new Uint8Array(row.body))
  })
}

function transaction<T>(database: IDBDatabase, mode: IDBTransactionMode, layout: WideSearchStorageOwner['layout'], signal: AbortSignal,
  work: Operation<T>): Promise<T> {
  return new Promise((resolve, reject) => {
    const tx = database.transaction([corpusDb.metadataStore, corpusDb.pageStore], mode)
    const metadata = tx.objectStore(corpusDb.metadataStore)
    const pages = tx.objectStore(corpusDb.pageStore)
    let failure: unknown
    let value: { result: T } | undefined
    const complete = (result: T) => { value = { result } }
    const abort = (cause: unknown) => {
      try {
        tx.abort()
        failure ??= cause
      } catch (error) {
        if (!(error instanceof DOMException) || error.name !== 'InvalidStateError') throw error
      }
    }
    const cancel = () => abort(signal.reason)
    const guard = (request: () => void) => {
      try {
        signal.throwIfAborted()
        request()
      } catch (error) {
        abort(error)
      }
    }
    tx.oncomplete = () => {
      signal.removeEventListener('abort', cancel)
      if (failure !== undefined) reject(failure)
      else if (value === undefined) reject(new ProtocolError('Wide search storage transaction completed without a result'))
      else resolve(value.result)
    }
    tx.onabort = () => {
      signal.removeEventListener('abort', cancel)
      reject(failure ?? tx.error ?? new ProtocolError('Wide search storage transaction aborted'))
    }
    signal.addEventListener('abort', cancel, { once: true })
    guard(() => {
      const request = metadata.get(layout === 'packed' ? packedStateKey : corpusDb.stateKey)
      request.onsuccess = () => guard(() => {
        const state = layout === 'packed' ? readPackedState(request.result) : readState(request.result)
        work({ state, metadata, pages }, complete, guard)
      })
    })
  })
}

function copyIdentity(identity: WideSearchStorageIdentity): WideSearchStorageIdentity {
  const { generation, digest, pageCount, byteCount } = identity
  const copy = { generation, digest, pageCount, byteCount }
  if (!validIdentity(copy)) throw new ProtocolError('Invalid wide search storage identity')
  return copy
}

function validIdentity(value: Partial<WideSearchStorageIdentity>): boolean {
  const { generation, digest, pageCount, byteCount } = value
  return corpusDb.validGeneration(generation) &&
    typeof digest === 'string' && corpusDb.digestPattern.test(digest) &&
    typeof pageCount === 'number' && Number.isInteger(pageCount) && pageCount >= 1 &&
    pageCount <= WireLimits.SearchWideCorpusMaxPages &&
    typeof byteCount === 'number' && Number.isInteger(byteCount) && byteCount <= WireLimits.SearchWideCorpusTotalBytes &&
    byteCount >= pageCount * corpusDb.minimumPageBytes && byteCount <= pageCount * WireLimits.SearchCorpusPageBytes
}

function readState(value: unknown): State | undefined {
  if (typeof value !== 'object' || value === null) return undefined
  const state = value as State
  if (!validIdentity(state) || typeof state.owner !== 'string' || !ownerPattern.test(state.owner) ||
      state.status !== 'loading' && state.status !== 'sealed' || !validProgress(state) ||
      state.status === 'sealed' && !completeProgress(state)) return undefined
  const { generation, digest, pageCount, byteCount, owner, status, writtenPages, writtenBytes } = state
  return { generation, digest, pageCount, byteCount, owner, status, writtenPages, writtenBytes }
}

function requireOwner(state: State | undefined, owner: string, status: State['status']): State {
  if (!state || state.owner !== owner || state.status !== status) throw new ProtocolError('Wide search storage owner changed')
  return state
}

function readPackedState(value: unknown): PackedState | undefined {
  const base = readState(value)
  if (!base) return undefined
  const { windowCount, writtenWindows } = value as PackedState
  const state = { ...base, windowCount, writtenWindows }
  if (!validPackedProgress(state) || state.status === 'sealed' && state.writtenWindows !== state.windowCount)
    return undefined
  return state
}

function requirePackedOwner(state: State | PackedState | undefined, owner: PackedWideSearchStorageOwner,
  status: State['status']): PackedState {
  if (!state || !('windowCount' in state) || state.owner !== owner.owner || state.status !== status)
    throw new ProtocolError('Wide search storage owner changed')
  return state
}

function sameIdentity(left: WideSearchStorageIdentity, right: WideSearchStorageIdentity): boolean {
  return left.generation === right.generation && left.digest === right.digest &&
    left.pageCount === right.pageCount && left.byteCount === right.byteCount
}

function validProgress(state: State): boolean {
  const { writtenPages, writtenBytes, pageCount, byteCount } = state
  return Number.isInteger(writtenPages) && writtenPages >= 0 && writtenPages <= pageCount &&
    Number.isInteger(writtenBytes) && writtenBytes >= writtenPages * corpusDb.minimumPageBytes &&
    writtenBytes <= writtenPages * WireLimits.SearchCorpusPageBytes &&
    byteCount - writtenBytes >= (pageCount - writtenPages) * corpusDb.minimumPageBytes &&
    byteCount - writtenBytes <= (pageCount - writtenPages) * WireLimits.SearchCorpusPageBytes
}

function completeProgress(state: State): boolean {
  return state.writtenPages === state.pageCount && state.writtenBytes === state.byteCount
}

function validWindowCount(windowCount: number, pageCount: number): boolean {
  return Number.isInteger(windowCount) && windowCount <= pageCount && pageCount <= windowCount * wideSearchReadWindowPages
}

function validPackedProgress(state: PackedState): boolean {
  const { writtenWindows, windowCount, writtenPages, pageCount } = state
  return validProgress(state) && validWindowCount(windowCount, pageCount) &&
    Number.isInteger(writtenWindows) && writtenWindows >= 0 && writtenWindows <= windowCount &&
    validWindowCount(writtenWindows, writtenPages) &&
    validWindowCount(windowCount - writtenWindows, pageCount - writtenPages)
}
