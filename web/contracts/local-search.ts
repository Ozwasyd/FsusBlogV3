import { ApiError, decodeApiError, decodeFrame, ProtocolError } from './aeds.ts';
import { ByteView, dataView, decodeUtf8, toHex } from './binary.ts';
import { collectBounded } from './bounded-stream.ts';
import type { ArticleCard } from './public-articles.ts';
import { FrameType, WireHeaders, WireLayouts as L, WireLimits as Limit, WireRoutes } from './wire.generated.ts';
import lexicon from '../../contracts/search-lexicon.json' with { type: 'json' };
import { analyzeQuery, hashTerm32, isStrictExactIdentifier } from './search-analyzer.ts';
import { fspkScorePageWasm, prepareFspkPrefixesWasm, withFspkScorePageWasm } from './wasm-accel.ts';
import {
  allowsRelaxation,
  BODY_PHRASE_BONUS_FACTOR,
  EXACT_FORM_BONUS_FACTOR,
  inverseDocumentFrequency,
  isQuerySupportedByLocalFspk,
  MAX_RELAXED_RESULTS,
  minRelaxedConcepts,
  minRelaxedIdfRatio,
  planSearchQuery,
  RELAXATION_TRIGGER_PRIMARY_COUNT,
  TIGHT_PROXIMITY_BONUS_FACTOR,
  TITLE_OR_HEADING_PHRASE_BONUS_FACTOR,
  type SearchConcept,
  type SearchConceptStep,
  type SearchMatchTier,
  type SearchQueryPlan,
} from './search-query-plan.ts';

import {
  decodeLocalSearchResult,
  normalizeLocalSearchQuery,
  normalizePublicSearchSort,
  verifySearchGeneration,
  type CompactSearchStorage,
  type PersistedCompactCorpus,
  type PublicSearchSort,
} from './local-search-wire.ts';
export {
  decodeLocalSearchResult,
  normalizeLocalSearchQuery,
  normalizePublicSearchSort,
  verifySearchGeneration,
  type CompactSearchStorage,
  type PersistedCompactCorpus,
  type PublicSearchSort,
};

export const LOCAL_SEARCH_PROFILE = 'local-fspk-v4-global-concept-v3';

type Term = { offset: number; end: number; idf: number; hasPositions: boolean };
type SearchArticle = ArticleCard & { length: number; row: number };
type Taxon = ArticleCard['category'];
type Shard = { documents: Map<number, SearchArticle>; matches: Map<number, number> };
type PositionSpan = (row: number, start: number, end: number) => void;
type CorpusPages = { generation: string; pages: Uint8Array[] };
type CachedCompactRanking = {
  generation: string;
  normalizedQuery: string;
  sort: PublicSearchSort;
  ordered: readonly (AdmittedHit & { pageIndex: number })[];
};
type CorpusCache = { corpus?: CorpusPages; ranking?: CachedCompactRanking };
type PreviousCorpusPage = { generation: string; bytes: Uint8Array };

export type AdmittedHit = Readonly<{ row: number; id: number; publishedAt: number; views: number; score: number; tier?: SearchMatchTier }>;
export interface GlobalCorpusStats {
  totalDocs: number;
  totalDocLength: number;
  avgLength: number;
  docFreqs: Map<number, number>;
  shortPrefixDfs: Map<string, number>;
}

const utf8 = new TextEncoder();
const none: Taxon = { id: 0, name: '' };
const tf = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 15, 20, 30, 50, 100, 140];
const titleField = 1;
const bodyField = 4;
const phraseBonus = 1.25;
const asciiMinPrefixLength = 3;
const shortPrefixTitleBoost = 0.6;
const shortPrefixMetaBoost = 0.25;
const corpusPatchType = 'application/vnd.fsus.search-patch';
const cjk = /^[\u3400-\u4dbf\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]+$/u;
let maxWord = 1;
for (const word in lexicon.words) {
  if (word.length > maxWord && cjk.test(word)) maxWord = word.length;
}
for (const word of lexicon.stopwords) {
  if (word.length > maxWord) maxWord = word.length;
}

const failWire = (field: string): never => { throw new ProtocolError(`Invalid local search ${field}`); };
function requireWire(condition: boolean, field: string): asserts condition {
  if (!condition) failWire(field);
}

const openBytes = (data: Uint8Array) => new ByteView(data, failWire);
const align = (offset: number) => Math.ceil(offset / 8) * 8;
const bm25 = (idf: number, frequency: number, docLength: number, average: number) =>
  idf * (frequency * 2.2) / (frequency + 1.2 * (0.25 + 0.75 * docLength / average));

function readShardHeader(b: ByteView) {
  const postingAt = b.u32(60);
  return {
    termCount: b.u32(16), docCount: b.u32(20), categoryCount: b.u32(24), tagCount: b.u32(28),
    referenceCount: b.u32(32), termAt: b.u32(36), docAt: b.u32(40), categoryAt: b.u32(44),
    tagAt: b.u32(48), tagRefAt: b.u32(52), stringAt: b.u32(56), postingAt,
    end: postingAt + b.u32(64), average: b.f32(68),
  };
}

function coordinates(bytes: ByteView, offset: number) {
  const revision = bytes.i64(offset);
  const revisionNo = bytes.u32(offset + 8);
  const publication = bytes.i64(offset + 12);
  const publicationNo = bytes.u32(offset + 20);
  requireWire(revision > 0n && publication > 0n && revisionNo > 0 && revisionNo <= 0x7fffffff &&
    publicationNo > 0 && publicationNo <= 0x7fffffff, 'publication coordinates');
  return { revision, revisionNo, publication, publicationNo };
}

function textBytes(bytes: ByteView, start: number, offset: number, length: number, end: number, limit: number) {
  requireWire(length <= limit && start + offset + length <= end, 'string slice');
  return bytes.sub(start + offset, start + offset + length);
}

function text(bytes: ByteView, start: number, offset: number, length: number, end: number, limit: number) {
  return decodeUtf8(textBytes(bytes, start, offset, length, end, limit));
}

function isAsciiString(value: string): boolean {
  return !nonAsciiMetadata.test(value);
}

function requireNormalizedQuery(query: string): string {
  const normalized = normalizeLocalSearchQuery(query);
  requireWire(normalized !== undefined, query.length > Limit.SearchQueryChars ? 'query length' : 'normalized query length');
  return normalized;
}

export function searchTerms(query: string): readonly number[] {
  const normalized = requireNormalizedQuery(query);
  const analyzed = analyzeQuery(normalized);
  if (analyzed.isOverlongExactIdentifier || analyzed.tokens.length === 0) return [];
  // Emit ordered primary hashes first, followed by any distinct script-alias hashes (deduped for phrase order safety).
  // Note: phrase matching in FSPK v4 matches consecutive ordered terms; keep one canonical token per query position
  // when all tokens are primary, or prefer the simplified/canonical alias when traditional tokens occur.
  const hashes: number[] = [];
  for (const token of analyzed.tokens) {
    if (token.kind === 'scriptAlias') continue;
    hashes.push(token.hash32);
  }
  for (const token of analyzed.tokens) {
    if (token.kind === 'scriptAlias' && !hashes.includes(token.hash32)) {
      hashes.push(token.hash32);
    }
  }
  return hashes;
}

export function searchShortAsciiPrefixes(query: string): readonly string[] {
  const normalized = requireNormalizedQuery(query);
  const analyzed = analyzeQuery(normalized);
  if (analyzed.isOverlongExactIdentifier || isStrictExactIdentifier(analyzed.normalizedText)) return [];
  return [...analyzed.shortAsciiPrefixes];
}

const isAsciiLower = (c: number) => c >= 97 && c <= 122;
const isAsciiUpper = (c: number) => c >= 65 && c <= 90;
const isAsciiDigit = (c: number) => c >= 48 && c <= 57;

// Zero marks a separator. Digits and both letter cases share 36 indices.
const prefixStride = 37;
const prefixCode = new Uint8Array(128);
for (let i = 0; i < 10; i++) prefixCode[48 + i] = i + 1;
for (let i = 0; i < 26; i++) prefixCode[65 + i] = prefixCode[97 + i] = i + 11;

const isAsciiWord = (c: number) => c < 128 && prefixCode[c] !== 0;
const lowerAscii = (c: number) => isAsciiUpper(c) ? c + 32 : c;

// At a word start, a prefix may cross subwords. For an interior start, both
// the prefix and at least one following character must fit in a single subword.
// The caller has checked the prefix, the preceding character and the one after it.
function insidePrefix(value: string, at: number, after: number): boolean {
  const prev = value.charCodeAt(at - 1), first = value.charCodeAt(at);
  if (isAsciiDigit(first)) {
    if (isAsciiDigit(prev)) return false;
    for (let i = at + 1; i <= after; i++) if (!isAsciiDigit(value.charCodeAt(i))) return false;
    return true;
  }
  if (isAsciiLower(first)) {
    if (!isAsciiDigit(prev)) return false;
  } else if (!isAsciiLower(value.charCodeAt(at + 1))) {
    // Acronyms end before a capital followed by lowercase.
    if (isAsciiUpper(prev) || (after + 1 < value.length && isAsciiLower(value.charCodeAt(after + 1)))) return false;
    for (let i = at + 1; i <= after; i++) if (!isAsciiUpper(value.charCodeAt(i))) return false;
    return true;
  }
  for (let i = at + 1; i <= after; i++) if (!isAsciiLower(value.charCodeAt(i))) return false;
  return true;
}

const nonAsciiMetadata = /[^\x00-\x7f]/;
const asciiPrefix = /^[a-z0-9]+$/;

// Probe possible starts in one pass, preserving original case for subword boundaries.
// Only letters can use the case bit. Folding digits would also match control characters.
function countNormalizedPrefix(value: string, prefix: string): number {
  if (!asciiPrefix.test(prefix)) return 0;
  const first = prefix.charCodeAt(0);
  const mask = isAsciiLower(first) ? 0x20 : 0;
  const second = prefix.length > 1 ? prefix.charCodeAt(1) : 0;
  const secondMask = isAsciiLower(second) ? 0x20 : 0;
  const end = value.length - prefix.length;
  let hits = 0;
  candidate: for (let at = 0; at < end; at++) {
    const c = value.charCodeAt(at);
    if ((c | mask) !== first) continue;
    // Skip positions inside runs before comparing the rest of the prefix.
    if (at) {
      const before = value.charCodeAt(at - 1);
      if (c === first) {
        if (mask ? isAsciiLower(before | 32) : isAsciiDigit(before)) continue;
      } else if (isAsciiUpper(before) && !isAsciiLower(value.charCodeAt(at + 1))) continue;
    }
    if (second && (value.charCodeAt(at + 1) | secondMask) !== second) continue;
    for (let i = 2; i < prefix.length; i++) {
      if (lowerAscii(value.charCodeAt(at + i)) !== prefix.charCodeAt(i)) continue candidate;
    }
    const after = at + prefix.length;
    if (!isAsciiWord(value.charCodeAt(after))) continue;
    if (at && isAsciiWord(value.charCodeAt(at - 1)) && !insidePrefix(value, at, after)) continue;
    hits++;
    // Count at most once per word.
    at = after;
    while (at + 1 < end && isAsciiWord(value.charCodeAt(at + 1))) at++;
  }
  return hits;
}

type PrefixTable = {
  first: Int16Array;
  pairs: Uint8Array;
  seen: Uint32Array;
};
// Keys are the private, de-duplicated arrays from collectPlanHashes.
// Counts are synchronous and the seen markers reset before reading each field.
const prefixTables = new WeakMap<readonly string[], PrefixTable>();

function prefixTable(prefixes: readonly string[]): PrefixTable | undefined {
  const cached = prefixTables.get(prefixes);
  if (cached) return cached;
  if (prefixes.length > 255) return undefined;
  const first = new Int16Array(prefixStride);
  const pairs = new Uint8Array(prefixStride * prefixStride);
  for (let i = 0; i < prefixes.length; i++) {
    const prefix = prefixes[i];
    if (prefix.length > 2 || !asciiPrefix.test(prefix)) return undefined;
    const code = prefixCode[prefix.charCodeAt(0)];
    if (prefix.length === 1) {
      if (first[code] > 0) return undefined;
      first[code] = i + 1;
    } else {
      const pair = code * prefixStride + prefixCode[prefix.charCodeAt(1)];
      if (pairs[pair]) return undefined;
      pairs[pair] = i + 1;
      if (!first[code]) first[code] = -1; // Only a pair starts here.
    }
  }
  const table = { first, pairs, seen: new Uint32Array(prefixes.length + 1) };
  prefixTables.set(prefixes, table);
  return table;
}

function addPrefixTable(source: string, table: PrefixTable, out: Uint32Array): void {
  const { first, pairs, seen } = table;
  seen.fill(0);
  let word = 0;
  for (let i = 0; i + 1 < source.length; i++) {
    const c = source.charCodeAt(i);
    const code = c < 128 ? prefixCode[c] : 0;
    if (!code) { word = 0; continue; }
    const start = !word;
    if (start) word = i + 1;
    const short = first[code];
    if (!short) continue;
    const next = prefixCode[source.charCodeAt(i + 1)];
    if (!next) continue;
    if (short > 0 && seen[short] !== word && (start || insidePrefix(source, i, i + 1))) {
      seen[short] = word;
      out[short - 1]++;
    }
    const long = pairs[code * prefixStride + next];
    if (long && seen[long] !== word && i + 2 < source.length && prefixCode[source.charCodeAt(i + 2)] &&
        (start || insidePrefix(source, i, i + 2))) {
      seen[long] = word;
      out[long - 1]++;
    }
  }
}

function addAsciiPrefixMatchesMulti(
  value: string,
  prefixes: readonly string[],
  out: Uint32Array,
  minPrefixLen: number,
): void {
  if (value.length <= minPrefixLen) return;
  const source = isAsciiString(value) ? value : value.normalize('NFKC');
  if (prefixes.length >= 2) {
    const table = prefixTable(prefixes);
    if (table) return addPrefixTable(source, table, out);
  }
  for (let i = 0; i < prefixes.length; i++) out[i] += countNormalizedPrefix(source, prefixes[i]);
}

function countAsciiPrefixMatches(value: string, prefix: string): number {
  if (value.length <= prefix.length) return 0;
  return countNormalizedPrefix(isAsciiString(value) ? value : value.normalize('NFKC'), prefix);
}

function dictionary(bytes: ByteView, start: number, count: number, strings: number, end: number): Taxon[] {
  const result: Taxon[] = [];
  let previous = 0;
  for (let i = 0; i < count; i++) {
    const at = start + i * L.SearchDictionaryRecordSize;
    const id = bytes.u32(at);
    requireWire(id > previous && id <= 0x7fffffff, 'dictionary identity');
    previous = id;
    bytes.zero(at + 10, L.SearchDictionaryRecordSize - 10);
    const name = text(bytes, strings, bytes.u32(at + 4), bytes.u16(at + 8), end, Limit.TaxonomyNameBytes);
    result.push({ id, name });
  }
  return result;
}

class PostingReader {
  private readonly data: Uint8Array;
  offset: number;
  readonly end: number;
  constructor(bytes: ByteView, offset: number, end: number) {
    this.data = bytes.data;
    this.offset = offset;
    this.end = end;
  }

  vint() {
    let offset = this.offset;
    const end = this.end;
    if (offset >= end) failWire('posting length');
    const data = this.data;
    const b0 = data[offset++];
    if (b0 < 128) {
      this.offset = offset;
      return b0;
    }
    let result = b0 & 127;
    for (let i = 1; i < 5; i++) {
      if (offset >= end) failWire('posting length');
      const next = data[offset++];
      if (i === 4 && next >= 16) failWire('varint range');
      result += i < 4 ? ((next & 127) << (i * 7)) : (next & 127) * 268435456;
      if (next < 128) {
        if (next === 0) failWire('varint encoding');
        this.offset = offset;
        return result;
      }
    }
    throw new ProtocolError('Invalid local search varint');
  }
}

function readPostings(
  bytes: ByteView,
  term: Term,
  documents: Map<number, SearchArticle>,
  meanLength: number,
  matches: Map<number, number> | undefined,
  recordPositions: PositionSpan | undefined,
) {
  const read = new PostingReader(bytes, term.offset, term.end);
  const count = read.vint();
  requireWire(count > 0 && count <= documents.size, 'posting document count');
  let id = 0;
  let hasPositions = false;
  for (let i = 0; i < count; i++) {
    const delta = read.vint();
    id += delta;
    const doc = documents.get(id);
    requireWire(delta > 0 && doc !== undefined && read.offset + 3 < term.end, 'posting document ID');
    const title = tf[bytes.u8(read.offset++)];
    const meta = tf[bytes.u8(read.offset++)];
    const body = tf[bytes.u8(read.offset++)];
    requireWire(title !== undefined && meta !== undefined && body !== undefined && title + meta + body > 0, 'term frequency');
    const positions = read.vint();
    requireWire((term.hasPositions || positions === 0) && positions <= doc.length * maxWord &&
      positions * 3 <= term.end - read.offset, 'posting position count');
    hasPositions ||= positions > 0;
    let position = 0;
    let previousField = 0;
    let previousWidth = 0;
    let titlePositions = 0;
    let bodyPositions = 0;
    const positionStart = read.offset;
    for (let j = 0; j < positions; j++) {
      const delta = read.vint();
      const width = read.vint();
      const field = read.vint();
      position += delta;
      requireWire(width > 0 && width <= maxWord && position + width <= doc.length &&
        (field === titleField || field === bodyField) &&
        (delta > 0 || field > previousField || field === previousField && width > previousWidth), 'posting position');
      previousField = field;
      previousWidth = width;
      if (field === titleField) titlePositions++;
      else bodyPositions++;
    }
    requireWire((titlePositions === 0 || title > 0) && (bodyPositions === 0 || body > 0), 'posting position fields');
    if (positions > 0) recordPositions?.(doc.row, positionStart, read.offset);
    if (matches) matches.set(id, (matches.get(id) ?? 0) + bm25(term.idf, title * 2.5 + meta * 0.9 + body, doc.length, meanLength));
  }
  requireWire(read.offset === term.end && term.hasPositions === hasPositions, 'posting end or position flag');
}

class PhraseSpans {
  private readonly slots = new Map<number, number>();
  private readonly masks: bigint[] = [];
  private readonly docCount: number;
  private spans: Uint32Array | null = null;
  private readonly expected: bigint;

  constructor(terms: readonly number[], docCount: number) {
    for (const [index, hash] of terms.entries()) {
      const slot = this.slots.get(hash) ?? this.masks.length;
      this.slots.set(hash, slot);
      this.masks[slot] = (this.masks[slot] ?? 0n) | (1n << BigInt(index));
    }
    this.docCount = docCount;
    this.expected = 1n << BigInt(terms.length - 1);
  }

  get width(): number {
    return this.masks.length;
  }

  slotFor(hash: number): number {
    return this.slots.get(hash) ?? -1;
  }

  replaceSpans(next: Uint32Array | null): void {
    this.spans = next;
  }

  recorder(hash: number): PositionSpan | undefined {
    const slot = this.slots.get(hash);
    if (slot === undefined) return undefined;
    return (row, start, end) => {
      // Allocate lazily so the Wasm zero-copy path never constructs a throwaway Uint32Array.
      const spans = (this.spans ??= new Uint32Array(this.docCount * this.masks.length * 2));
      const at = (row * this.masks.length + slot) * 2;
      spans[at] = start;
      spans[at + 1] = end;
    };
  }

  hasMatch(bytes: ByteView, row: number): boolean {
    const spans = this.spans;
    if (spans === null) return false;
    const width = this.masks.length;
    const first = row * width * 2;
    for (let slot = 0; slot < width; slot++) {
      if (spans[first + slot * 2 + 1] === 0) return false;
    }
    const positions: PositionStream[] = [];
    for (let slot = 0; slot < width; slot++) {
      const at = first + slot * 2;
      positions.push(new PositionStream(bytes, spans[at], spans[at + 1], this.masks[slot]));
    }
    return hasPhrase(positions, this.expected);
  }
}

class PositionStream {
  private readonly read: PostingReader;
  private position = 0;
  readonly words: bigint;
  coordinate = 0;

  constructor(bytes: ByteView, start: number, end: number, words: bigint) {
    this.read = new PostingReader(bytes, start, end);
    this.words = words;
    this.advance();
  }

  advance(): boolean {
    if (this.read.offset === this.read.end) return false;
    this.position += this.read.vint();
    const width = this.read.vint();
    const field = this.read.vint();
    const lane = this.position * 2 + (field === bodyField ? 1 : 0);
    this.coordinate = lane * maxWord + width - 1;
    return true;
  }
}

function replacePositionHead(heap: PositionStream[], value: PositionStream) {
  let parent = 0;
  for (let child = 1; child < heap.length; child = parent * 2 + 1) {
    if (child + 1 < heap.length && heap[child + 1].coordinate < heap[child].coordinate) child++;
    if (value.coordinate <= heap[child].coordinate) break;
    heap[parent] = heap[child];
    parent = child;
  }
  heap[parent] = value;
}

function hasPhrase(positions: PositionStream[], expected: bigint): boolean {
  // Each lane encodes one field and offset. A matching word advances by its stored width.
  const lanes = (maxWord + 1) * 2;
  const endpoints = new Array<number>(lanes).fill(-1);
  const prefixes = new Array<bigint>(lanes).fill(0n);
  // One head per matched term. Each individual span is already in coordinate order.
  positions.sort((a, b) => a.coordinate - b.coordinate);
  while (positions.length > 0) {
    const coordinate = positions[0].coordinate;
    let words = 0n;
    do {
      const head = positions[0];
      words |= head.words;
      if (head.advance()) replacePositionHead(positions, head);
      else {
        const last = positions.pop()!;
        if (positions.length > 0) replacePositionHead(positions, last);
      }
    } while (positions[0]?.coordinate === coordinate);
    const lane = Math.floor(coordinate / maxWord);
    const slot = lane % lanes;
    const prefix = endpoints[slot] === lane ? prefixes[slot] : 0n;
    const matched = ((prefix << 1n) | 1n) & words;
    if ((matched & expected) !== 0n) return true;
    if (matched === 0n) continue;
    const width = (coordinate % maxWord) + 1;
    const end = lane + width * 2;
    const next = end % lanes;
    prefixes[next] = (endpoints[next] === end ? prefixes[next] : 0n) | matched;
    endpoints[next] = end;
  }
  return false;
}

function validateDictionary(bytes: ByteView, start: number, count: number, strings: number, end: number): void {
  let previous = 0;
  for (let i = 0; i < count; i++) {
    const at = start + i * L.SearchDictionaryRecordSize;
    const id = bytes.u32(at);
    requireWire(id > previous && id <= 0x7fffffff, 'dictionary identity');
    previous = id;
    bytes.zero(at + 10, L.SearchDictionaryRecordSize - 10);
    text(bytes, strings, bytes.u32(at + 4), bytes.u16(at + 8), end, Limit.TaxonomyNameBytes);
  }
}

function findSortedU32(arr: Uint32Array, target: number, low: number): number {
  const n = arr.length;
  if (low >= n) return -1;
  let step = 1;
  let hi = low;
  while (hi < n && arr[hi] < target) {
    low = hi + 1;
    hi += step;
    step <<= 1;
  }
  let right = hi < n ? hi : n - 1;
  let left = low;
  while (left <= right) {
    const mid = (left + right) >>> 1;
    const value = arr[mid];
    if (value === target) return mid;
    if (value < target) left = mid + 1;
    else right = mid - 1;
  }
  return -1;
}

export type ValidatedCorpusPage = Readonly<{
  docCount: number;
  firstArticleId: number;
  lastArticleId: number;
}>;

/** Validate a complete FSPK v4 shard before publishing any document IDs. */
export function validateCorpusPage(
  payload: Uint8Array,
  seenIds?: Set<number>,
  allowEmptyPage = true,
): ValidatedCorpusPage {
  if (!(payload.buffer instanceof ArrayBuffer)) {
    requireWire(payload.length <= Limit.SearchCorpusPageBytes, 'package header');
    payload = Uint8Array.from(payload);
  }
  try {
    const p = openBytes(payload);
    requireWire(p.length >= L.SearchPackagePayloadOffset + L.SearchShardHeaderSize &&
      p.length <= Limit.SearchCorpusPageBytes && p.u32(0) === L.SearchPackageMagic &&
      p.u32(4) === L.SearchArtifactVersion && p.u32(8) === 1, 'package header');
    const entry = L.SearchPackageEntryOffset;
    const start = p.u32(entry + 8);
    requireWire(p.u32(entry) === 0 && p.u32(entry + 4) === 0 && start === L.SearchPackagePayloadOffset &&
      p.u32(entry + 12) === p.length - start, 'core package entry');
    p.zero(entry + 16, start - (entry + 16));

    const b = openBytes(p.sub(start, p.length));
    const {
      termCount, docCount, categoryCount, tagCount, referenceCount,
      termAt, docAt, categoryAt, tagAt, tagRefAt, stringAt, postingAt, end, average,
    } = readShardHeader(b);
    requireWire(b.u32(0) === L.SearchShardMagic && b.u32(4) === L.SearchArtifactVersion &&
      b.u32(8) === 0 && b.u32(12) === 1 && docCount <= Limit.SearchIndexPageSize &&
      categoryCount < 65535 && tagCount < 65535 && referenceCount <= docCount * Limit.TaxonomyTagCount &&
      Number.isFinite(average) && average >= 1 && termAt === L.SearchShardHeaderSize &&
      docAt === align(termAt + termCount * L.SearchTermRecordSize) &&
      categoryAt === align(docAt + docCount * L.SearchDocumentRecordSize) &&
      tagAt === align(categoryAt + categoryCount * L.SearchDictionaryRecordSize) &&
      tagRefAt === align(tagAt + tagCount * L.SearchDictionaryRecordSize) &&
      stringAt === align(tagRefAt + referenceCount * 2) && postingAt >= stringAt && postingAt === align(postingAt) &&
      end === b.length, 'shard layout');
    requireWire(allowEmptyPage || docCount > 0, 'empty corpus page');

    b.zero(termAt + termCount * L.SearchTermRecordSize, docAt - (termAt + termCount * L.SearchTermRecordSize));
    b.zero(docAt + docCount * L.SearchDocumentRecordSize, categoryAt - (docAt + docCount * L.SearchDocumentRecordSize));
    b.zero(tagRefAt + referenceCount * 2, stringAt - (tagRefAt + referenceCount * 2));
    validateDictionary(b, categoryAt, categoryCount, stringAt, postingAt);
    validateDictionary(b, tagAt, tagCount, stringAt, postingAt);

    const docIds = new Uint32Array(docCount);
    const docLengths = new Uint32Array(docCount);
    const tagSeenStamp = tagCount > 0 ? new Uint32Array(tagCount) : undefined;
    let lastId = 0;
    let consumedReferences = 0;
    for (let i = 0; i < docCount; i++) {
      const at = docAt + i * L.SearchDocumentRecordSize;
      const id = b.u32(at);
      const categoryIndex = b.u16(at + 4);
      const references = b.u16(at + 6);
      const views = b.u32(at + 12);
      const length = b.u32(at + 20);
      b.timestamp(at + 24, false);
      requireWire(id > lastId && id <= 0x7fffffff &&
        (categoryIndex === 65535 || categoryIndex < categoryCount) &&
        length > 0 && views <= 0x7fffffff &&
        b.u32(at + 8) === consumedReferences && references <= Limit.TaxonomyTagCount &&
        consumedReferences + references <= referenceCount, 'document identity or tags');
      if (seenIds) requireWire(!seenIds.has(id), 'duplicate corpus article');
      lastId = id;
      docIds[i] = id;
      docLengths[i] = length;
      b.zero(at + 38, 2);
      b.zero(at + 46, 6);
      const title = text(b, stringAt, b.u32(at + 32), b.u16(at + 36), postingAt, Limit.TitleBytes);
      requireWire(title.length > 0 && !title.includes('\0'), 'document title');
      text(b, stringAt, b.u32(at + 40), b.u16(at + 44), postingAt, 2048);
      const stamp = i + 1;
      for (let j = 0; j < references; j++) {
        const tagIndex = b.u16(tagRefAt + consumedReferences++ * 2);
        requireWire(tagIndex < tagCount && tagSeenStamp![tagIndex] !== stamp, 'document tag order');
        tagSeenStamp![tagIndex] = stamp;
      }
      const rev = b.i64(at + 52);
      const revNo = b.u32(at + 60);
      const pub = b.i64(at + 64);
      const pubNo = b.u32(at + 72);
      requireWire(rev > 0n && pub > 0n && revNo > 0 && revNo <= 0x7fffffff &&
        pubNo > 0 && pubNo <= 0x7fffffff, 'publication coordinates');
    }
    requireWire(consumedReferences === referenceCount, 'shard tag references');

    // IDs are now strictly increasing. Map nearby IDs to row + 1 (zero means
    // absent), limiting the table to 4 KiB even for a page with large ID gaps.
    const firstId = docCount ? docIds[0] : 0;
    const span = lastId - firstId + 1;
    const rows = span <= 2048 && termCount > 0 ? new Uint16Array(span) : undefined;
    if (rows) {
      for (let i = 0; i < docCount; i++) rows[docIds[i] - firstId] = i + 1;
    }
    const view = b.view;
    let priorHash = -1;
    let consumed = postingAt;
    for (let i = 0; i < termCount; i++) {
      const at = termAt + i * L.SearchTermRecordSize;
      const hash = view.getUint32(at, true);
      const idf = view.getFloat32(at + 4, true);
      const offset = postingAt + view.getUint32(at + 8, true);
      const length = view.getUint32(at + 12, true);
      const positionFlag = view.getUint32(at + 16, true);
      requireWire(hash > priorHash && Number.isFinite(idf) && idf > 0 && offset === consumed &&
        length > 0 && offset + length <= end && positionFlag <= 1 && view.getUint32(at + 20, true) === 0, 'term metadata');
      const termEnd = offset + length;
      const hasPosFlag = positionFlag === 1;
      const read = new PostingReader(b, offset, termEnd);
      const count = read.vint();
      requireWire(count > 0 && count <= docCount, 'posting document count');
      let id = 0;
      let rowHint = 0;
      let hasPositions = false;
      for (let d = 0; d < count; d++) {
        const delta = read.vint();
        id += delta;
        const row = rows ? (rows[id - firstId] ?? 0) - 1 : findSortedU32(docIds, id, rowHint);
        requireWire(delta > 0 && row >= 0 && read.offset + 3 < termEnd, 'posting document ID');
        rowHint = row + 1;
        const docLen = docLengths[row];
        // The preceding length check covers three frequency buckets and the
        // first position-count byte. Only a literal zero can skip the varint.
        const flags = view.getUint32(read.offset, true);
        const title = tf[flags & 255];
        const meta = tf[(flags >>> 8) & 255];
        const body = tf[(flags >>> 16) & 255];
        requireWire(title !== undefined && meta !== undefined && body !== undefined && title + meta + body > 0, 'term frequency');
        read.offset += 3;
        if ((flags >>> 24) === 0) {
          read.offset++;
          continue;
        }
        const positions = read.vint();
        requireWire((hasPosFlag || positions === 0) && positions <= docLen * maxWord &&
          positions * 3 <= termEnd - read.offset, 'posting position count');
        if (positions > 0) hasPositions = true;
        let position = 0;
        let previousField = 0;
        let previousWidth = 0;
        let titlePositions = 0;
        let bodyPositions = 0;
        for (let j = 0; j < positions; j++) {
          const pDelta = read.vint();
          const width = read.vint();
          const field = read.vint();
          position += pDelta;
          requireWire(width > 0 && width <= maxWord && position + width <= docLen &&
            (field === titleField || field === bodyField) &&
            (pDelta > 0 || field > previousField || (field === previousField && width > previousWidth)), 'posting position');
          previousField = field;
          previousWidth = width;
          if (field === titleField) titlePositions++;
          else bodyPositions++;
        }
        requireWire((titlePositions === 0 || title > 0) && (bodyPositions === 0 || body > 0), 'posting position fields');
      }
      requireWire(read.offset === termEnd && hasPosFlag === hasPositions, 'posting end or position flag');
      priorHash = hash;
      consumed += length;
    }
    requireWire(consumed === end, 'shard trailing bytes');

    if (seenIds) {
      for (let i = 0; i < docCount; i++) seenIds.add(docIds[i]);
    }
    return {
      docCount,
      firstArticleId: firstId,
      lastArticleId: lastId,
    };
  } catch (error) {
    if (error instanceof RangeError) throw new ProtocolError('Truncated local search corpus');
    throw error;
  }
}

/** Parses a complete core shard, including all posting lists even when their terms do not match. */
export function queryCorpusPage(
  payload: Uint8Array,
  terms: readonly number[],
  shortPrefixes: readonly string[] = [],
): Shard {
  requireWire(terms.length <= Limit.SearchQueryChars, 'term count');
  requireWire(shortPrefixes.length <= Limit.SearchQueryChars, 'prefix count');
  // The phrase pass reuses validated byte spans. Isolate potentially shared backing first.
  if (!(payload.buffer instanceof ArrayBuffer)) {
    requireWire(payload.length <= Limit.SearchCorpusPageBytes, 'package header');
    payload = Uint8Array.from(payload);
  }
  try {
    return parseCorpusPage(payload, terms, false, shortPrefixes);
  } catch (error) {
    if (error instanceof RangeError) throw new ProtocolError('Truncated local search corpus');
    throw error;
  }
}

function parseCorpusPage(
  payload: Uint8Array,
  terms: readonly number[],
  admitted: boolean,
  shortPrefixes: readonly string[],
): Shard {
  const p = openBytes(payload);
  requireWire(p.length >= L.SearchPackagePayloadOffset + L.SearchShardHeaderSize &&
    p.length <= Limit.SearchCorpusPageBytes && p.u32(0) === L.SearchPackageMagic &&
    p.u32(4) === L.SearchArtifactVersion && p.u32(8) === 1, 'package header');
  const entry = L.SearchPackageEntryOffset;
  const start = p.u32(entry + 8);
  requireWire(p.u32(entry) === 0 && p.u32(entry + 4) === 0 && start === L.SearchPackagePayloadOffset &&
    p.u32(entry + 12) === p.length - start, 'core package entry');
  p.zero(entry + 16, start - (entry + 16));

  const b = openBytes(p.sub(start, p.length));
  const {
    termCount, docCount, categoryCount, tagCount, referenceCount,
    termAt, docAt, categoryAt, tagAt, tagRefAt, stringAt, postingAt, end, average,
  } = readShardHeader(b);
  requireWire(b.u32(0) === L.SearchShardMagic && b.u32(4) === L.SearchArtifactVersion &&
    b.u32(8) === 0 && b.u32(12) === 1 && docCount <= Limit.SearchIndexPageSize &&
    categoryCount < 65535 && tagCount < 65535 && referenceCount <= docCount * Limit.TaxonomyTagCount &&
    Number.isFinite(average) && average >= 1 && termAt === L.SearchShardHeaderSize &&
    docAt === align(termAt + termCount * L.SearchTermRecordSize) &&
    categoryAt === align(docAt + docCount * L.SearchDocumentRecordSize) &&
    tagAt === align(categoryAt + categoryCount * L.SearchDictionaryRecordSize) &&
    tagRefAt === align(tagAt + tagCount * L.SearchDictionaryRecordSize) &&
    stringAt === align(tagRefAt + referenceCount * 2) && postingAt >= stringAt && postingAt === align(postingAt) &&
    end === b.length, 'shard layout');

  b.zero(termAt + termCount * L.SearchTermRecordSize, docAt - (termAt + termCount * L.SearchTermRecordSize));
  b.zero(docAt + docCount * L.SearchDocumentRecordSize, categoryAt - (docAt + docCount * L.SearchDocumentRecordSize));
  b.zero(tagRefAt + referenceCount * 2, stringAt - (tagRefAt + referenceCount * 2));
  const categories = dictionary(b, categoryAt, categoryCount, stringAt, postingAt);
  const tags = dictionary(b, tagAt, tagCount, stringAt, postingAt);
  const documents = new Map<number, SearchArticle>();
  let lastId = 0;
  let consumedReferences = 0;
  for (let i = 0; i < docCount; i++) {
    const at = docAt + i * L.SearchDocumentRecordSize;
    const id = b.u32(at);
    const categoryIndex = b.u16(at + 4);
    const category = categoryIndex === 65535 ? none : categories[categoryIndex];
    const references = b.u16(at + 6);
    const views = b.u32(at + 12);
    const length = b.u32(at + 20);
    const publishedAt = b.timestamp(at + 24, false);
    requireWire(id > lastId && id <= 0x7fffffff && category !== undefined && length > 0 && views <= 0x7fffffff &&
      b.u32(at + 8) === consumedReferences && references <= Limit.TaxonomyTagCount &&
      consumedReferences + references <= referenceCount, 'document identity or tags');
    lastId = id;
    b.zero(at + 38, 2);
    b.zero(at + 46, 6);
    const title = text(b, stringAt, b.u32(at + 32), b.u16(at + 36), postingAt, Limit.TitleBytes);
    requireWire(title.length > 0 && !title.includes('\0'), 'document title');
    const summary = text(b, stringAt, b.u32(at + 40), b.u16(at + 44), postingAt, 2048);
    const articleTags: Taxon[] = [];
    const seenTags = new Set<number>();
    for (let j = 0; j < references; j++) {
      const tag = tags[b.u16(tagRefAt + consumedReferences++ * 2)];
      requireWire(tag !== undefined && !seenTags.has(tag.id), 'document tag order');
      articleTags.push(tag);
      seenTags.add(tag.id);
    }
    documents.set(id, {
      id, title, summary, views, category, tags: articleTags, createdAt: publishedAt, publishedAt, updatedAt: null,
      scheduledPublishAt: null, length, row: i, ...coordinates(b, at + 52),
    });
  }
  requireWire(consumedReferences === referenceCount, 'shard tag references');

  const matches = new Map<number, number>();
  const phrase = terms.length > 1 ? new PhraseSpans(terms, docCount) : undefined;
  const uniqueTerms = new Set(terms);
  let priorHash = -1;
  let consumed = postingAt;
  for (let i = 0; i < termCount; i++) {
    const at = termAt + i * L.SearchTermRecordSize;
    const hash = b.u32(at);
    const idf = b.f32(at + 4);
    const offset = postingAt + b.u32(at + 8);
    const length = b.u32(at + 12);
    const positionFlag = b.u32(at + 16);
    requireWire(hash > priorHash && Number.isFinite(idf) && idf > 0 && offset === consumed &&
      length > 0 && offset + length <= end && positionFlag <= 1 && b.u32(at + 20) === 0, 'term metadata');
    const hit = uniqueTerms.has(hash);
    if (hit || !admitted) {
      readPostings(b, { offset, end: offset + length, idf, hasPositions: positionFlag === 1 }, documents,
        average, hit ? matches : undefined, positionFlag === 1 ? phrase?.recorder(hash) : undefined);
    }
    priorHash = hash;
    consumed += length;
  }
  requireWire(consumed === end, 'shard trailing bytes');
  if (phrase) {
    for (const [id, doc] of documents) {
      if (phrase.hasMatch(b, doc.row)) matches.set(id, (matches.get(id) ?? 0) + phraseBonus);
    }
  }
  if (shortPrefixes.length > 0 && docCount > 0) {
    const docRows = [...documents.values()];
    scoreShortMetadataPrefixes(b, termAt, termCount, docCount, postingAt, average, shortPrefixes,
      row => docRows[row],
      (row, delta) => {
        const id = docRows[row].id;
        matches.set(id, (matches.get(id) ?? 0) + delta);
      });
  }
  return { documents, matches };
}

function exactDocumentFrequency(b: ByteView, termAt: number, termCount: number, postingAt: number, hash: number): number {
  const at = findTermRecord(b, termAt, termCount, hash);
  if (at < 0) return 0;
  const offset = postingAt + b.u32(at + 8);
  return new PostingReader(b, offset, offset + b.u32(at + 12)).vint();
}

function scoreShortMetadataPrefixes(
  b: ByteView,
  termAt: number,
  termCount: number,
  docCount: number,
  postingAt: number,
  average: number,
  shortPrefixes: readonly string[],
  readDoc: (row: number) => { title: string; summary: string; category: Taxon; tags: readonly Taxon[]; length: number },
  addScore: (row: number, delta: number) => void,
) {
  const frequencies = new Float64Array(docCount);
  for (const prefix of shortPrefixes) {
    if (prefix.length === 0 || prefix.length >= asciiMinPrefixLength) continue;
    frequencies.fill(0);
    let prefixDf = 0;
    for (let row = 0; row < docCount; row++) {
      const doc = readDoc(row);
      const titleHits = countAsciiPrefixMatches(doc.title, prefix);
      let metaHits = countAsciiPrefixMatches(doc.summary, prefix) + countAsciiPrefixMatches(doc.category.name, prefix);
      for (let j = 0; j < doc.tags.length; j++) metaHits += countAsciiPrefixMatches(doc.tags[j].name, prefix);
      const frequency = titleHits * shortPrefixTitleBoost + metaHits * shortPrefixMetaBoost;
      if (frequency > 0) {
        frequencies[row] = frequency;
        prefixDf++;
      }
    }
    if (prefixDf === 0) continue;
    const exactDf = exactDocumentFrequency(b, termAt, termCount, postingAt, hashTerm32(prefix));
    const combinedDf = Math.min(docCount, exactDf + prefixDf);
    const idf = Math.log(1 + (docCount - combinedDf + 0.5) / (combinedDf + 0.5));
    for (let row = 0; row < docCount; row++) {
      if (frequencies[row] !== 0) addScore(row, bm25(idf, frequencies[row], readDoc(row).length, average));
    }
  }
}

function binarySearchU32(b: ByteView, base: number, count: number, stride: number, target: number, low = 0): number {
  let high = count - 1;
  if (low > high) return -1;
  // Exponential galloping when low > 0 (monotonic sorted posting lookups hit in O(log delta) probes!)
  if (low > 0) {
    const first = b.u32(base + low * stride);
    if (first === target) return low;
    if (first > target) return -1;
    let step = 1;
    let probe = low + step;
    while (probe <= high) {
      const value = b.u32(base + probe * stride);
      if (value === target) return probe;
      if (value > target) {
        high = probe - 1;
        break;
      }
      low = probe + 1;
      step <<= 1;
      probe = low + step;
    }
  }
  while (low <= high) {
    const mid = (low + high) >>> 1;
    const value = b.u32(base + mid * stride);
    if (value === target) return mid;
    if (value < target) low = mid + 1;
    else high = mid - 1;
  }
  return -1;
}

const findTermRecord = (b: ByteView, termAt: number, termCount: number, hash: number): number => {
  const index = binarySearchU32(b, termAt, termCount, L.SearchTermRecordSize, hash);
  return index < 0 ? -1 : termAt + index * L.SearchTermRecordSize;
};

const findDocumentRow = (b: ByteView, docAt: number, docCount: number, id: number, lowStart: number): number =>
  binarySearchU32(b, docAt, docCount, L.SearchDocumentRecordSize, id, lowStart);

/** Fast binary-search scoring over an already-admitted FSPK v4 page without decoding non-matching strings. */
export function scoreAdmittedCorpusPage(
  payload: Uint8Array,
  terms: readonly number[],
  shortPrefixes: readonly string[] = [],
): AdmittedHit[] {
  requireWire(terms.length <= Limit.SearchQueryChars, 'term count');
  requireWire(shortPrefixes.length <= Limit.SearchQueryChars, 'prefix count');
  if (terms.length === 0 && shortPrefixes.length === 0) return [];
  const shardBytes = payload.subarray(L.SearchPackagePayloadOffset);
  const b = openBytes(shardBytes);
  const { termCount, docCount, termAt, docAt, postingAt, average } = readShardHeader(b);
  if (docCount === 0 || (termCount === 0 && shortPrefixes.length === 0)) return [];
  const phrase = terms.length > 1 ? new PhraseSpans(terms, docCount) : undefined;
  const uniqueTerms = [...new Set(terms)].sort((a, b) => a - b);

  if (shortPrefixes.length === 0 && uniqueTerms.length > 0 && Number.isFinite(average) && average >= 1) {
    const fastHits = withFspkScorePageWasm(
      shardBytes,
      uniqueTerms,
      docCount,
      (scores, matchedRows, phraseSpans) => {
        if (phrase && phraseSpans) {
          phrase.replaceSpans(phraseSpans);
          try {
            for (let i = 0; i < matchedRows.length; i++) {
              const row = matchedRows[i];
              if (phrase.hasMatch(b, row)) scores[row] += phraseBonus;
            }
          } finally {
            phrase.replaceSpans(null);
          }
        }
        const out = new Array<AdmittedHit>(matchedRows.length);
        for (let i = 0; i < matchedRows.length; i++) {
          const row = matchedRows[i];
          const at = docAt + row * L.SearchDocumentRecordSize;
          out[i] = { row, id: b.u32(at), views: b.u32(at + 12), publishedAt: b.timestamp(at + 24, false), score: scores[row] };
        }
        return out;
      },
      phrase ? uniqueTerms.map(hash => phrase.slotFor(hash)) : undefined,
      phrase ? phrase.width : 0,
    );
    if (fastHits !== null) return fastHits;
  }

  let scores: Float64Array;
  let matchedRows: number[];
  const wasmResult = uniqueTerms.length > 0 && Number.isFinite(average) && average >= 1
    ? fspkScorePageWasm(
        shardBytes,
        uniqueTerms,
        docCount,
        phrase ? uniqueTerms.map(hash => phrase.slotFor(hash)) : undefined,
        phrase ? phrase.width : 0,
      )
    : null;

  if (wasmResult) {
    scores = wasmResult.scores;
    matchedRows = Array.from(wasmResult.matchedRows);
    if (phrase && wasmResult.phraseSpans) phrase.replaceSpans(wasmResult.phraseSpans);
  } else {
    scores = new Float64Array(docCount);
    matchedRows = [];
    for (const hash of uniqueTerms) {
      const at = findTermRecord(b, termAt, termCount, hash);
      if (at < 0) continue;
      const idf = b.f32(at + 4);
      const offset = postingAt + b.u32(at + 8);
      const length = b.u32(at + 12);
      const recordPositions = b.u32(at + 16) === 1 ? phrase?.recorder(hash) : undefined;
      const read = new PostingReader(b, offset, offset + length);
      const count = read.vint();
      let id = 0;
      let rowHint = 0;
      for (let i = 0; i < count; i++) {
        id += read.vint();
        const row = findDocumentRow(b, docAt, docCount, id, rowHint);
        requireWire(row >= 0, 'posting document ID');
        rowHint = row + 1;
        const title = tf[b.u8(read.offset++)];
        const meta = tf[b.u8(read.offset++)];
        const body = tf[b.u8(read.offset++)];
        const positions = read.vint();
        const positionStart = read.offset;
        for (let j = 0; j < positions; j++) {
          read.vint();
          read.vint();
          read.vint();
        }
        if (positions > 0) recordPositions?.(row, positionStart, read.offset);
        const docLength = b.u32(docAt + row * L.SearchDocumentRecordSize + 20);
        if (scores[row] === 0) matchedRows.push(row);
        scores[row] += bm25(idf, title * 2.5 + meta * 0.9 + body, docLength, average);
      }
    }
  }

  if (phrase) {
    for (const row of matchedRows) {
      if (phrase.hasMatch(b, row)) scores[row] += phraseBonus;
    }
  }

  if (shortPrefixes.length > 0) {
    const allRows = Array.from({ length: docCount }, (_, i) => i);
    const cards = decodeCorpusDocuments(payload, allRows);
    scoreShortMetadataPrefixes(b, termAt, termCount, docCount, postingAt, average, shortPrefixes,
      row => ({ ...cards[row], length: b.u32(docAt + row * L.SearchDocumentRecordSize + 20) }),
      (row, delta) => {
        if (scores[row] === 0) matchedRows.push(row);
        scores[row] += delta;
      });
  }

  return matchedRows.map(row => {
    const at = docAt + row * L.SearchDocumentRecordSize;
    return { row, id: b.u32(at), views: b.u32(at + 12), publishedAt: b.timestamp(at + 24, false), score: scores[row] };
  });
}

/** Decode only the requested document rows from an already-admitted FSPK v4 page. */
export function decodeCorpusDocuments(payload: Uint8Array, rows: readonly number[]): ArticleCard[] {
  if (rows.length === 0) return [];
  const b = openBytes(payload.subarray(L.SearchPackagePayloadOffset));
  const { docCount, categoryCount, tagCount, docAt, categoryAt, tagAt, tagRefAt, stringAt, postingAt } = readShardHeader(b);
  const readTaxon = (tableAt: number, index: number, cache: Map<number, Taxon>): Taxon => {
    let entry = cache.get(index);
    if (!entry) {
      const at = tableAt + index * L.SearchDictionaryRecordSize;
      entry = { id: b.u32(at), name: text(b, stringAt, b.u32(at + 4), b.u16(at + 8), postingAt, Limit.TaxonomyNameBytes) };
      cache.set(index, entry);
    }
    return entry;
  };
  const decodedCategories = new Map<number, Taxon>();
  const decodedTags = new Map<number, Taxon>();
  return rows.map(row => {
    requireWire(Number.isInteger(row) && row >= 0 && row < docCount, 'document row');
    const at = docAt + row * L.SearchDocumentRecordSize;
    const categoryIndex = b.u16(at + 4);
    let category: Taxon = none;
    if (categoryIndex !== 65535) {
      requireWire(categoryIndex < categoryCount, 'category index');
      category = readTaxon(categoryAt, categoryIndex, decodedCategories);
    }
    const references = b.u16(at + 6);
    const tagOffset = b.u32(at + 8);
    const publishedAt = b.timestamp(at + 24, false);
    const articleTags = Array.from({ length: references }, (_, j) => {
      const tagIndex = b.u16(tagRefAt + (tagOffset + j) * 2);
      requireWire(tagIndex < tagCount, 'tag index');
      return readTaxon(tagAt, tagIndex, decodedTags);
    });
    return {
      id: b.u32(at),
      title: text(b, stringAt, b.u32(at + 32), b.u16(at + 36), postingAt, Limit.TitleBytes),
      summary: text(b, stringAt, b.u32(at + 40), b.u16(at + 44), postingAt, 2048),
      views: b.u32(at + 12), category, tags: articleTags, createdAt: publishedAt, publishedAt,
      updatedAt: null, scheduledPublishAt: null, ...coordinates(b, at + 52),
    };
  });
}

/** Encode the pinned raw browser search-worker result contract, separate from FAS4 HTTP. */
export function encodeLocalSearchResult(articles: readonly ArticleCard[], total: number): Uint8Array<ArrayBuffer> {
  const fields = articles.map(article => ({
    title: utf8.encode(article.title),
    summary: utf8.encode(article.summary),
    category: utf8.encode(article.category.name),
    tags: article.tags.map(tag => utf8.encode(tag.name)),
  }));
  const count = articles.length;
  const tagCount = fields.reduce((n, article) => n + article.tags.length, 0);
  const textSize = fields.reduce((n, article) => n + article.title.length + article.summary.length +
    article.category.length + article.tags.reduce((sum, tag) => sum + tag.length, 0), 0);
  const tagAt = L.SearchResultHeaderSize + count * L.SearchResultRecordSize;
  const blobAt = tagAt + tagCount * L.SearchResultTagRecordSize;
  const bytes = new Uint8Array(blobAt + textSize);
  const v = new DataView(bytes.buffer);
  const i32 = (offset: number, value: number) => v.setUint32(offset, value, true);
  const i64 = (offset: number, value: bigint) => v.setBigInt64(offset, value, true);
  let textAt = blobAt;
  let tagIndex = 0;
  const writeText = (at: number, value: Uint8Array) => {
    i32(at, textAt - blobAt);
    i32(at + 4, value.length);
    bytes.set(value, textAt);
    textAt += value.length;
  };
  [L.SearchResultMagic, L.SearchArtifactVersion, total, count, tagAt, blobAt].forEach((value, i) => i32(i * 4, value));
  for (let i = 0; i < count; i++) {
    const a = articles[i];
    const f = fields[i];
    const at = L.SearchResultHeaderSize + i * L.SearchResultRecordSize;
    i32(at, a.id);
    i32(at + 4, a.views);
    i64(at + 8, BigInt(a.publishedAt ?? a.createdAt));
    i32(at + 16, a.category.id);
    writeText(at + 20, f.category);
    writeText(at + 28, f.title);
    writeText(at + 36, f.summary);
    i32(at + 44, tagIndex);
    i32(at + 48, a.tags.length);
    i64(at + 52, a.revision);
    i32(at + 60, a.revisionNo);
    i64(at + 64, a.publication);
    i32(at + 72, a.publicationNo);
    for (let j = 0; j < a.tags.length; j++) {
      const tagAtOffset = tagAt + tagIndex++ * L.SearchResultTagRecordSize;
      i32(tagAtOffset, a.tags[j].id);
      writeText(tagAtOffset + 4, f.tags[j]);
    }
  }
  return bytes;
}

async function readBytes(response: Response, limit: number): Promise<Uint8Array> {
  requireWire(response.body !== null, 'response body');
  return collectBounded(response.body, limit, 'Local search corpus exceeds its byte limit');
}

const digestTag = (digest: Uint8Array) => `"${toHex(digest)}"`;

async function pageTag(bytes: Uint8Array<ArrayBuffer>): Promise<string> {
  return digestTag(new Uint8Array(await crypto.subtle.digest('SHA-256', bytes)));
}

async function applyCorpusPatch(
  patch: Uint8Array, base: PreviousCorpusPage, baseTag: string, targetTag: string, generation: string, page: number,
): Promise<Uint8Array> {
  const headerSize = L.SearchCorpusPatchHeaderSize;
  const header = dataView(patch);
  requireWire(patch.length >= headerSize && header.getUint32(0, true) === L.SearchCorpusPatchMagic &&
    header.getUint32(4, true) === L.SearchCorpusPatchVersion && header.getBigInt64(8, true).toString() === base.generation &&
    header.getBigInt64(16, true).toString() === generation && header.getUint32(24, true) === page &&
    header.getUint32(28, true) === base.bytes.length && digestTag(patch.subarray(44, 76)) === baseTag &&
    digestTag(patch.subarray(76, 108)) === targetTag, 'patch binding');
  const length = header.getUint32(32, true);
  const prefix = header.getUint32(36, true);
  const suffix = header.getUint32(40, true);
  requireWire(length <= Limit.SearchCorpusPatchPageBytes && patch.length <= length / 2 &&
    prefix + suffix <= base.bytes.length && prefix + suffix <= length &&
    patch.length === headerSize + length - prefix - suffix, 'patch spans');

  const bytes = new Uint8Array(length);
  bytes.set(base.bytes.subarray(0, prefix));
  bytes.set(patch.subarray(headerSize), prefix);
  bytes.set(base.bytes.subarray(base.bytes.length - suffix), length - suffix);
  requireWire(await pageTag(bytes) === targetTag, 'patch target digest');
  return bytes;
}

async function corpusRequest(
  signal: AbortSignal | undefined,
  generation: string | undefined,
  page: number | undefined,
  previous?: PreviousCorpusPage,
): Promise<{ generation: string; pages: number; bytes: Uint8Array }> {
  const query = new URLSearchParams();
  if (page !== undefined) query.set('page', String(page));
  if (generation !== undefined) query.set('generation', generation);
  const headers = new Headers({ Accept: 'application/octet-stream' });
  let validator: string | undefined;
  if (page !== undefined && previous?.bytes.buffer instanceof ArrayBuffer && globalThis.crypto?.subtle) {
    const bytes = new Uint8Array(previous.bytes.buffer, previous.bytes.byteOffset, previous.bytes.byteLength);
    validator = await pageTag(bytes);
    headers.set('If-None-Match', validator);
  }
  const patchBase = validator !== undefined && page !== undefined && page > 1 && generation !== undefined &&
    previous && previous.generation !== generation && previous.bytes.length <= Limit.SearchCorpusPatchPageBytes ? previous : undefined;
  if (patchBase) {
    query.set('baseGeneration', patchBase.generation);
    headers.set('Accept', `${corpusPatchType}, application/octet-stream`);
  }
  signal?.throwIfAborted();
  const response = await fetch(`${WireRoutes.PublicSearchCorpus}?${query}`, {
    method: page === undefined ? 'HEAD' : 'GET',
    cache: 'no-store', credentials: 'omit', headers, signal,
  });
  const unchanged = response.status === 304;
  if (!response.ok && !unchanged) {
    if (page !== undefined && response.headers.get('Content-Type')?.split(';')[0] === 'application/octet-stream') {
      const frame = decodeFrame(await readBytes(response, 4096), FrameType.ApiError);
      throw decodeApiError(frame.payload, response.status);
    }
    throw new ApiError('Search corpus is unavailable', response.status);
  }
  const current = response.headers.get(WireHeaders.SearchIndexGeneration);
  requireWire(current !== null && /^(0|[1-9][0-9]{0,18})$/.test(current) &&
    (generation === undefined || current === generation), 'publication generation');
  if (page === undefined) {
    requireWire(response.status === 204, 'generation response');
    return { generation: current, pages: 0, bytes: new Uint8Array() };
  }
  const pagesText = response.headers.get(WireHeaders.SearchIndexPages);
  const pages = Number(pagesText);
  requireWire(pagesText !== null && /^[1-9][0-9]{0,2}$/.test(pagesText) && pages >= page &&
    pages <= Limit.SearchCorpusMaxPages, 'corpus response headers');
  if (unchanged) {
    requireWire(previous !== undefined && validator !== undefined && response.headers.get('ETag') === validator,
      'corpus page validator');
    // Chromium exposes an empty stream for an HTTP 304.
    if (response.body !== null) await readBytes(response, 0);
    return { generation: current, pages, bytes: previous.bytes };
  }
  const contentType = response.headers.get('Content-Type')?.split(';')[0];
  if (contentType === corpusPatchType) {
    requireWire(patchBase !== undefined && validator !== undefined, 'unsolicited patch');
    try {
      requireWire(response.status === 200 && response.headers.get('ETag') === null, 'patch representation');
      const targetDigest = response.headers.get(WireHeaders.SearchCorpusTargetDigest);
      requireWire(targetDigest !== null && /^[0-9a-f]{64}$/.test(targetDigest), 'patch target header');
      const patch = await readBytes(response, Limit.SearchCorpusPatchBytes);
      const bytes = await applyCorpusPatch(patch, patchBase, validator, `"${targetDigest}"`, current, page);
      signal?.throwIfAborted();
      return { generation: current, pages, bytes };
    } catch (error) {
      signal?.throwIfAborted();
      if (!(error instanceof ProtocolError)) throw error;
      // Retry only the same pinned page, without the previous validator or the patch offer.
      return corpusRequest(signal, current, page);
    }
  }
  requireWire(response.status === 200 && contentType === 'application/octet-stream', 'corpus response type');
  return { generation: current, pages, bytes: await readBytes(response, Limit.SearchCorpusPageBytes) };
}

export type CorpusSearch = ((
  query: string,
  signal?: AbortSignal,
  page?: number,
  size?: number,
  sort?: PublicSearchSort,
) => Promise<{ frame: Uint8Array<ArrayBuffer>; generation: string | null }>) & {
  invalidate(generation: string, signal?: AbortSignal): Promise<void>;
};

/** Search published corpus data. The consumer revalidates the result generation before display. */
export function searchCorpus(query: string, signal?: AbortSignal, page = 1, size = 10, sort: PublicSearchSort = 'relevance') {
  return runCorpusSearch(query, signal, page, size, sort);
}

/** Keep one completely admitted generation in the owning search worker's memory and optional persistent storage. */
export function createCorpusSearch(options?: { storage?: CompactSearchStorage }): CorpusSearch {
  const storage = options?.storage;
  const cache: CorpusCache = {};
  let searching = false;
  const search = (async (query: string, signal?: AbortSignal, page = 1, size = 10, sort: PublicSearchSort = 'relevance') => {
    requireWire(!searching, 'concurrent corpus query');
    searching = true;
    try {
      return await runCorpusSearch(query, signal, page, size, sort, cache, storage);
    } catch (error) {
      cache.corpus = undefined;
      cache.ranking = undefined;
      throw error;
    } finally {
      searching = false;
    }
  }) as CorpusSearch;
  search.invalidate = async (generation: string, signal?: AbortSignal) => {
    if (cache.corpus?.generation === generation) {
      cache.corpus = undefined;
      cache.ranking = undefined;
    }
    await storage?.discard(generation, signal).catch(() => {});
  };
  return search;
}

function compareHits(
  a: { score: number; publishedAt: number; id: number; tier?: SearchMatchTier },
  b: { score: number; publishedAt: number; id: number; tier?: SearchMatchTier },
  sort: PublicSearchSort,
): number {
  const tierDiff = (a.tier ?? 0) - (b.tier ?? 0);
  if (tierDiff !== 0) return tierDiff;
  return sort === 'latest'
    ? b.publishedAt - a.publishedAt || b.score - a.score || b.id - a.id
    : b.score - a.score || b.publishedAt - a.publishedAt || b.id - a.id;
}

export function planLocalSearchQuery(query: string): SearchQueryPlan {
  // Overlong strict exact identifiers (> 128 up to 256 HTTP bound) return empty cleanly rather than failing
  if (query.length <= 256) {
    const trimmedNfkc = (isAsciiString(query) ? query : query.normalize('NFKC')).trim();
    const unquoted = trimmedNfkc.length >= 2 &&
      ((trimmedNfkc[0] === '"' && trimmedNfkc[trimmedNfkc.length - 1] === '"') ||
       (trimmedNfkc[0] === '“' && trimmedNfkc[trimmedNfkc.length - 1] === '”'))
      ? trimmedNfkc.slice(1, -1).trim()
      : trimmedNfkc;
    if (isStrictExactIdentifier(unquoted) && unquoted.length > Limit.SearchQueryChars) {
      return planSearchQuery(query);
    }
  }
  const normalized = requireNormalizedQuery(query);
  const plan = planSearchQuery(normalized);
  const support = isQuerySupportedByLocalFspk(plan);
  if (!support.supported) {
    throw new ProtocolError(`Unsupported local search query profile: ${support.reason}`);
  }
  return plan;
}

const planHashesCache = new WeakMap<SearchQueryPlan, { hashes: number[]; shortPrefixes: string[] }>();

function collectPlanHashes(plan: SearchQueryPlan): { hashes: number[]; shortPrefixes: string[] } {
  const cached = planHashesCache.get(plan);
  if (cached) return cached;
  const hashSet = new Set<number>();
  const prefixSet = new Set<string>();
  for (const phrase of plan.quotedPhrases) {
    for (const st of phrase.steps) {
      if (!st.isStopword) hashSet.add(st.canonicalHash32);
    }
  }
  for (const c of plan.contentConcepts) {
    for (const st of c.steps) {
      hashSet.add(st.canonicalHash32);
      if (st.differsFromExactForm) hashSet.add(st.exactFormHash32);
    }
    if (c.shortAsciiPrefix) prefixSet.add(c.shortAsciiPrefix);
  }
  for (const st of plan.orderedQuerySequence) {
    if (!st.isStopword) hashSet.add(st.canonicalHash32);
  }
  const result = { hashes: [...hashSet].sort((a, b) => a - b), shortPrefixes: [...prefixSet] };
  planHashesCache.set(plan, result);
  return result;
}

type PrefixWeights = Float64Array<ArrayBuffer> | Uint16Array<ArrayBuffer>;
// Titles are limited to 256 bytes. Summaries and taxonomy names share the larger field.
const prefixMetaBits = 10;
const prefixMetaMask = (1 << prefixMetaBits) - 1;
const prefixOverflow = 0xffff;
const prefixWeight = (title: number, meta: number) => title * (4.5 * 0.5) + meta * (2.2 * 0.25);

export function allocateSinglePrefixWeights(
  plan: SearchQueryPlan,
  documentCount: number,
  remainingBytes: number,
): Uint16Array<ArrayBuffer> | undefined {
  if (documentCount === 0 || documentCount * Uint16Array.BYTES_PER_ELEMENT > remainingBytes ||
    collectPlanHashes(plan).shortPrefixes.length !== 1) return undefined;
  return new Uint16Array(documentCount);
}

// Corpus admission has already validated the full document. Prefix scoring only needs its metadata text.
function shortPrefixWeights(
  b: ByteView,
  header: ReturnType<typeof readShardHeader>,
  prefixes: readonly string[],
  output?: PrefixWeights,
): PrefixWeights {
  const { docCount, categoryCount, tagCount, docAt, categoryAt, tagAt, tagRefAt, stringAt, postingAt } = header;
  const pCount = prefixes.length;
  const length = pCount * docCount;
  if (output) requireWire(output.length === length, 'short prefix weight count');
  const weights = output ?? new Float64Array(length);
  const pack = weights instanceof Uint16Array;
  const dictionaryCounts = new Map<number, Uint32Array>();
  const titleHits = new Uint32Array(pCount);
  const metaHits = new Uint32Array(pCount);
  let minPrefixLen = prefixes[0]?.length ?? 0;
  for (let i = 1; i < pCount; i++) {
    if (prefixes[i].length < minPrefixLen) minPrefixLen = prefixes[i].length;
  }

  const countPrefixes = prepareFspkPrefixesWasm(prefixes);
  function addField(bytes: Uint8Array, hits: Uint32Array) {
    if (bytes.length >= 24 && countPrefixes?.(bytes, hits)) return;
    addAsciiPrefixMatchesMulti(decodeUtf8(bytes), prefixes, hits, minPrefixLen);
  }

  function addDictionaryHits(at: number) {
    let counts = dictionaryCounts.get(at);
    if (!counts) {
      counts = new Uint32Array(pCount);
      addField(textBytes(b, stringAt, b.u32(at + 4), b.u16(at + 8), postingAt, Limit.TaxonomyNameBytes), counts);
      dictionaryCounts.set(at, counts);
    }
    for (let i = 0; i < pCount; i++) metaHits[i] += counts[i];
  }

  for (let row = 0; row < docCount; row++) {
    const at = docAt + row * L.SearchDocumentRecordSize;
    titleHits.fill(0);
    metaHits.fill(0);
    addField(textBytes(b, stringAt, b.u32(at + 32), b.u16(at + 36), postingAt, Limit.TitleBytes), titleHits);
    addField(textBytes(b, stringAt, b.u32(at + 40), b.u16(at + 44), postingAt, 2048), metaHits);

    const category = b.u16(at + 4);
    if (category !== 65535) {
      requireWire(category < categoryCount, 'category index');
      addDictionaryHits(categoryAt + category * L.SearchDictionaryRecordSize);
    }
    const references = b.u16(at + 6);
    const tagOffset = b.u32(at + 8);
    for (let j = 0; j < references; j++) {
      const tag = b.u16(tagRefAt + (tagOffset + j) * 2);
      requireWire(tag < tagCount, 'tag index');
      addDictionaryHits(tagAt + tag * L.SearchDictionaryRecordSize);
    }

    for (let i = 0; i < pCount; i++) {
      // Preserve integer counts for the exact same Float64 arithmetic in Pass 2.
      const t = titleHits[i], m = metaHits[i];
      weights[i * docCount + row] = pack
        ? (t >= 64 || m > prefixMetaMask ? prefixOverflow : (t << prefixMetaBits) | m)
        : prefixWeight(t, m);
    }
  }
  return weights;
}

/** Exact statistics for an already verified page whose full bytes do not fit in the cache. */
export type PageFrequencies = Readonly<{
  hashes: Uint32Array;
  counts: Uint8Array;
  documents: number;
  totalLength: number;
}>;

const frequencyEntryBytes = Uint32Array.BYTES_PER_ELEMENT + Uint8Array.BYTES_PER_ELEMENT;

function sumDocumentLengths(b: ByteView, docAt: number, count: number): number {
  let total = 0;
  for (let row = 0; row < count; row++) total += b.u32(docAt + row * L.SearchDocumentRecordSize + 20);
  return total;
}

export function pageFrequencyBytes(payload: Uint8Array): number {
  return readShardHeader(openBytes(payload.subarray(L.SearchPackagePayloadOffset))).termCount * frequencyEntryBytes;
}

export function summarizeAdmittedPage(payload: Uint8Array, budget: number): PageFrequencies | undefined {
  const b = openBytes(payload.subarray(L.SearchPackagePayloadOffset));
  const { termCount, docCount, termAt, docAt, postingAt } = readShardHeader(b);
  const size = termCount * frequencyEntryBytes;
  if (size > budget || docCount > 255) return undefined;
  const data = new ArrayBuffer(size);
  const hashes = new Uint32Array(data, 0, termCount);
  const counts = new Uint8Array(data, hashes.byteLength, termCount);
  // FSPK validation guarantees strictly increasing hashes and a count in [1, docCount].
  const view = b.view;
  for (let i = 0; i < termCount; i++) {
    const at = termAt + i * L.SearchTermRecordSize;
    hashes[i] = view.getUint32(at, true);
    const start = postingAt + view.getUint32(at + 8, true);
    const end = start + view.getUint32(at + 12, true);
    const lead = b.u8(start);
    counts[i] = lead < 128 && start < end ? lead : new PostingReader(b, start, end).vint();
  }
  const totalLength = sumDocumentLengths(b, docAt, docCount);
  return { hashes, counts, documents: docCount, totalLength };
}

export function accumulatePageFrequencies(
  page: PageFrequencies, plan: SearchQueryPlan, stats: GlobalCorpusStats,
): boolean | undefined {
  const { hashes, shortPrefixes } = collectPlanHashes(plan);
  if (shortPrefixes.length) return undefined; // Prefixes also match unindexed metadata.
  stats.totalDocs += page.documents;
  stats.totalDocLength += page.totalLength;
  let matches = false;
  let low = 0;
  for (const hash of hashes) {
    const i = findSortedU32(page.hashes, hash, low);
    if (i < 0) continue;
    low = i + 1;
    matches = true;
    stats.docFreqs.set(hash, (stats.docFreqs.get(hash) ?? 0) + page.counts[i]);
  }
  return matches;
}

/**
 * Always accumulate the full page. Return whether Pass 2 could have any candidate rows.
 * Keep in sync with the two sources of rows in scoreAdmittedCorpusPageGlobal.
 */
export function accumulateGlobalCorpusStats(
  payload: Uint8Array,
  plan: SearchQueryPlan,
  stats: GlobalCorpusStats,
  prefixWeights?: PrefixWeights,
): boolean {
  // Zero-copy JS ByteView scan directly on shardBytes: avoids copying every multi-MB shard into Wasm
  // linear memory in Pass 1 (only ~docCount u32 reads + ~hashes.length binary searches = ~2 us vs ~1 ms memcpy!).
  const shardBytes = payload.subarray(L.SearchPackagePayloadOffset);
  const { hashes, shortPrefixes } = collectPlanHashes(plan);
  const b = openBytes(shardBytes);
  const header = readShardHeader(b);
  const { termCount, docCount, termAt, docAt, postingAt } = header;
  if (docCount === 0) return false;
  stats.totalDocs += docCount;
  stats.totalDocLength += sumDocumentLengths(b, docAt, docCount);
  let hasRows = false;
  for (let i = 0; i < hashes.length; i++) {
    const hash = hashes[i];
    const df = exactDocumentFrequency(b, termAt, termCount, postingAt, hash);
    if (df > 0) {
      hasRows = true;
      stats.docFreqs.set(hash, (stats.docFreqs.get(hash) ?? 0) + df);
    }
  }
  if (shortPrefixes.length > 0) {
    const weights = shortPrefixWeights(b, header, shortPrefixes, prefixWeights);
    for (let i = 0; i < shortPrefixes.length; i++) {
      const prefix = shortPrefixes[i];
      let count = 0;
      const base = i * docCount;
      for (let row = 0; row < docCount; row++) if (weights[base + row] > 0) count++;
      if (count > 0) {
        hasRows = true;
        stats.shortPrefixDfs.set(prefix, (stats.shortPrefixDfs.get(prefix) ?? 0) + count);
      }
    }
  }
  return hasRows;
}

export function createGlobalCorpusStats(): GlobalCorpusStats {
  return { totalDocs: 0, totalDocLength: 0, avgLength: 1, docFreqs: new Map(), shortPrefixDfs: new Map() };
}

export function finalizeGlobalCorpusStats(stats: GlobalCorpusStats): GlobalCorpusStats {
  stats.avgLength = stats.totalDocs > 0 ? Math.max(1, stats.totalDocLength / stats.totalDocs) : 1;
  return stats;
}

type DecodedFieldPositions = {
  readonly title: Int32Array;
  readonly body: Int32Array;
};

const emptyI32 = new Int32Array(0);
const emptyFieldPositions: DecodedFieldPositions = { title: emptyI32, body: emptyI32 };

function decodeRowPositions(b: ByteView, start: number, end: number): DecodedFieldPositions {
  if (end <= start) return emptyFieldPositions;
  const read = new PostingReader(b, start, end);
  const titleTmp: number[] = [];
  const bodyTmp: number[] = [];
  let pos = 0;
  while (read.offset < read.end) {
    pos += read.vint();
    read.vint(); // width
    const field = read.vint();
    if (field === titleField) titleTmp.push(pos);
    else if (field === bodyField) bodyTmp.push(pos);
  }
  return {
    title: titleTmp.length > 0 ? Int32Array.from(titleTmp) : emptyI32,
    body: bodyTmp.length > 0 ? Int32Array.from(bodyTmp) : emptyI32,
  };
}

function fieldMatchesExactSequence(
  fieldLists: readonly Int32Array[],
  relOffsets: ArrayLike<number>,
): boolean {
  const stepCount = fieldLists.length;
  const baseList = fieldLists[0];
  if (baseList.length === 0) return false;
  if (stepCount === 1) return true;
  for (let s = 1; s < stepCount; s++) {
    if (fieldLists[s].length === 0) return false;
  }
  // Strictly O(sum(P_i)) monotonic k-way advancing pointers over sorted Int32Array position lists!
  const cursors = new Int32Array(stepCount);
  const baseOffset = relOffsets[0];
  for (let i = 0; i < baseList.length; i++) {
    const pos0 = baseList[i];
    let ok = true;
    for (let s = 1; s < stepCount; s++) {
      const target = pos0 + (relOffsets[s] - baseOffset);
      const listS = fieldLists[s];
      let c = cursors[s];
      while (c < listS.length && listS[c] < target) c++;
      cursors[s] = c;
      if (c >= listS.length) return false; // Monotonic: all subsequent pos0 are >= current pos0!
      if (listS[c] !== target) { ok = false; break; }
    }
    if (ok) return true;
  }
  return false;
}

type CompiledSeq = Readonly<{
  hIdxs: Int32Array;
  relOffsets: Int32Array;
}>;

function compileStepSeq(
  steps: readonly SearchConceptStep[],
  hashToIdx: ReadonlyMap<number, number>,
): CompiledSeq | null {
  let activeCount = 0;
  for (let i = 0; i < steps.length; i++) if (!steps[i].isStopword) activeCount++;
  if (activeCount === 0) return null;
  const hIdxs = new Int32Array(activeCount);
  const relOffsets = new Int32Array(activeCount);
  let k = 0;
  for (let i = 0; i < steps.length; i++) {
    const st = steps[i];
    if (st.isStopword) continue;
    const hIdx = hashToIdx.get(st.canonicalHash32);
    if (hIdx === undefined) return null;
    hIdxs[k] = hIdx;
    relOffsets[k] = st.relativeOffset;
    k++;
  }
  return { hIdxs, relOffsets };
}

function localMatchesCompiledExactSequence(
  b: ByteView,
  seq: CompiledSeq | null,
  row: number,
  table: Uint32Array,
  docCount: number,
  posCache: Map<number, DecodedFieldPositions>,
): { matched: boolean; inTitle: boolean } {
  if (!seq) return { matched: false, inTitle: false };
  const { hIdxs, relOffsets } = seq;
  const count = hIdxs.length;
  const titleLists = new Array<Int32Array>(count);
  const bodyLists = new Array<Int32Array>(count);
  let anyTitle = true;
  let anyBody = true;
  for (let i = 0; i < count; i++) {
    const slot = hIdxs[i] * docCount + row;
    const base = slot * 3;
    if ((table[base] >>> 24) === 0) return { matched: false, inTitle: false };
    const posStart = table[base + 1];
    const posEnd = table[base + 2];
    if (posEnd <= posStart) return { matched: false, inTitle: false };
    let decoded = posCache.get(slot);
    if (!decoded) {
      decoded = decodeRowPositions(b, posStart, posEnd);
      posCache.set(slot, decoded);
    }
    if (decoded.title.length === 0) anyTitle = false;
    if (decoded.body.length === 0) anyBody = false;
    if (!anyTitle && !anyBody) return { matched: false, inTitle: false };
    titleLists[i] = decoded.title;
    bodyLists[i] = decoded.body;
  }
  if (anyTitle && fieldMatchesExactSequence(titleLists, relOffsets)) {
    return { matched: true, inTitle: true };
  }
  if (anyBody && fieldMatchesExactSequence(bodyLists, relOffsets)) {
    return { matched: true, inTitle: false };
  }
  return { matched: false, inTitle: false };
}

function fieldMatchesTightProximity(
  fieldLists: readonly Int32Array[],
  maxSpan: number,
): boolean {
  const stepCount = fieldLists.length;
  const baseList = fieldLists[0];
  if (baseList.length === 0) return false;
  for (let s = 1; s < stepCount; s++) {
    if (fieldLists[s].length === 0) return false;
  }
  // Strictly O(sum(P_i)) monotonic nearest-neighbor cursor per list as anchor increases!
  const cursors = new Int32Array(stepCount);
  for (let i = 0; i < baseList.length; i++) {
    const anchor = baseList[i];
    let minP = anchor;
    let maxP = anchor;
    let ok = true;
    for (let s = 1; s < stepCount; s++) {
      const listS = fieldLists[s];
      let c = cursors[s];
      while (c < listS.length && listS[c] < anchor) c++;
      cursors[s] = c;
      let closest: number;
      if (c === 0) {
        closest = listS[0];
      } else if (c >= listS.length) {
        closest = listS[listS.length - 1];
      } else {
        const left = listS[c - 1];
        const right = listS[c];
        closest = (anchor - left <= right - anchor) ? left : right;
      }
      if (closest < minP) minP = closest;
      if (closest > maxP) maxP = closest;
      if (maxP - minP > maxSpan) { ok = false; break; }
    }
    if (ok) return true;
  }
  return false;
}

function localMatchesCompiledTightProximity(
  b: ByteView,
  seq: CompiledSeq | null,
  row: number,
  table: Uint32Array,
  docCount: number,
  posCache: Map<number, DecodedFieldPositions>,
  maxSpan: number,
): boolean {
  if (!seq || seq.hIdxs.length < 2) return false;
  const { hIdxs } = seq;
  const count = hIdxs.length;
  const titleLists = new Array<Int32Array>(count);
  const bodyLists = new Array<Int32Array>(count);
  let anyTitle = true;
  let anyBody = true;
  for (let i = 0; i < count; i++) {
    const slot = hIdxs[i] * docCount + row;
    const base = slot * 3;
    if ((table[base] >>> 24) === 0) return false;
    const posStart = table[base + 1];
    const posEnd = table[base + 2];
    if (posEnd <= posStart) return false;
    let decoded = posCache.get(slot);
    if (!decoded) {
      decoded = decodeRowPositions(b, posStart, posEnd);
      posCache.set(slot, decoded);
    }
    if (decoded.title.length === 0) anyTitle = false;
    if (decoded.body.length === 0) anyBody = false;
    if (!anyTitle && !anyBody) return false;
    titleLists[i] = decoded.title;
    bodyLists[i] = decoded.body;
  }
  return (anyTitle && fieldMatchesTightProximity(titleLists, maxSpan)) ||
    (anyBody && fieldMatchesTightProximity(bodyLists, maxSpan));
}

function computeLocalConceptIdf(concept: SearchConcept, stats: GlobalCorpusStats): number {
  const n = stats.totalDocs;
  if (concept.kind === 'cjkSequence') {
    let maxIdf = 0;
    for (const st of concept.steps) {
      const idf = inverseDocumentFrequency(n, stats.docFreqs.get(st.canonicalHash32) ?? 0);
      if (idf > maxIdf) maxIdf = idf;
    }
    return maxIdf;
  }
  if (concept.kind === 'compoundHyphen') {
    const exactDf = stats.docFreqs.get(concept.steps[0].canonicalHash32) ?? 0;
    let minSub = n;
    let allSub = concept.steps.length > 1;
    for (let i = 1; i < concept.steps.length; i++) {
      const d = stats.docFreqs.get(concept.steps[i].canonicalHash32) ?? 0;
      if (d === 0) allSub = false;
      if (d < minSub) minSub = d;
    }
    return inverseDocumentFrequency(n, Math.min(n, Math.max(exactDf, allSub ? minSub : 0)));
  }
  return inverseDocumentFrequency(n, stats.docFreqs.get(concept.steps[0].canonicalHash32) ?? 0);
}

/**
 * Pass 2 helper: score one already-admitted FSPK v4 page using global corpus-wide statistics,
 * concept-aware matching, exact CJK bigram / quoted-phrase positions, and bounded relaxation.
 */
export function scoreAdmittedCorpusPageGlobal(
  payload: Uint8Array,
  plan: SearchQueryPlan,
  stats: GlobalCorpusStats,
  prefixWeights?: PrefixWeights,
): AdmittedHit[] {
  if (plan.isEmpty || plan.isOverlongExactIdentifier || stats.totalDocs === 0) return [];
  const shardBytes = payload.subarray(L.SearchPackagePayloadOffset);
  const b = openBytes(shardBytes);
  const header = readShardHeader(b);
  const { termCount, docCount, termAt, docAt, postingAt } = header;
  if (docCount === 0) return [];

  // Early reject if any quoted phrase term is globally absent
  for (const phrase of plan.quotedPhrases) {
    for (const st of phrase.steps) {
      if (!st.isStopword && (stats.docFreqs.get(st.canonicalHash32) ?? 0) === 0) return [];
    }
  }

  const concepts = plan.contentConcepts;
  const canRelax = allowsRelaxation(plan);
  const minRelax = minRelaxedConcepts(concepts.length);
  const minRatio = minRelaxedIdfRatio(concepts.length);
  const conceptIdfs = new Float64Array(concepts.length);
  const shortPrefixIdfs = new Float64Array(concepts.length);
  let totalQueryIdf = 0;

  for (let c = 0; c < concepts.length; c++) {
    const concept = concepts[c];
    const idf = computeLocalConceptIdf(concept, stats);
    conceptIdfs[c] = idf;
    totalQueryIdf += idf;
    if (concept.shortAsciiPrefix) {
      const pDf = stats.shortPrefixDfs.get(concept.shortAsciiPrefix) ?? 0;
      if (pDf > 0) {
        const exDf = stats.docFreqs.get(concept.steps[0].canonicalHash32) ?? 0;
        shortPrefixIdfs[c] = inverseDocumentFrequency(stats.totalDocs, Math.min(stats.totalDocs, exDf + pDf));
      }
    }
  }

  const { hashes, shortPrefixes } = collectPlanHashes(plan);
  if (prefixWeights) requireWire(prefixWeights.length === shortPrefixes.length * docCount, 'short prefix weight count');
  const hashToIdx = new Map<number, number>();
  for (let i = 0; i < hashes.length; i++) hashToIdx.set(hashes[i], i);

  // Zero-memcpy direct ByteView extraction (avoids copying multi-MB shards into Wasm linear memory in Pass 2!)
  const table = new Uint32Array(hashes.length * docCount * 3);
  const seen = new Uint8Array(docCount);
  const rows: number[] = [];
  for (let hIdx = 0; hIdx < hashes.length; hIdx++) {
    const at = findTermRecord(b, termAt, termCount, hashes[hIdx]);
    if (at < 0) continue;
    const offset = postingAt + b.u32(at + 8);
    const length = b.u32(at + 12);
    const read = new PostingReader(b, offset, offset + length);
    const count = read.vint();
    const rowBase = hIdx * docCount;
    let id = 0;
    let rowHint = 0;
    for (let i = 0; i < count; i++) {
      id += read.vint();
      const row = findDocumentRow(b, docAt, docCount, id, rowHint);
      requireWire(row >= 0, 'posting document ID');
      rowHint = row + 1;
      const title = tf[b.u8(read.offset++)];
      const meta = tf[b.u8(read.offset++)];
      const body = tf[b.u8(read.offset++)];
      const positions = read.vint();
      const posStart = read.offset;
      for (let j = 0; j < positions; j++) {
        read.vint();
        read.vint();
        read.vint();
      }
      const cell = (rowBase + row) * 3;
      table[cell] = (title | (meta << 8) | (body << 16) | 0x01000000) >>> 0;
      table[cell + 1] = posStart;
      table[cell + 2] = read.offset;
      if (seen[row] === 0) {
        seen[row] = 1;
        rows.push(row);
      }
    }
  }

  const shortPrefixWeightsByPrefix = new Map<string, PrefixWeights>();
  if (shortPrefixes.length > 0) {
    // The sentinel (including the pair 63, 1023) is a positive hit for DF.
    // Recompute the page for scoring instead of rounding or saturating any count.
    if (prefixWeights instanceof Uint16Array && prefixWeights.includes(prefixOverflow)) prefixWeights = undefined;
    const allWeights = prefixWeights ?? shortPrefixWeights(b, header, shortPrefixes);
    for (let i = 0; i < shortPrefixes.length; i++) {
      const weights = allWeights.subarray(i * docCount, (i + 1) * docCount);
      shortPrefixWeightsByPrefix.set(shortPrefixes[i], weights);
      for (let row = 0; row < docCount; row++) {
        if (weights[row] > 0 && seen[row] === 0) {
          seen[row] = 1;
          rows.push(row);
        }
      }
    }
  }

  if (rows.length === 0) return [];

  // Precompile step -> hIdx arrays ONCE per page (eliminates per-candidate hashToIdx.get & .filter allocations!)
  const compiledPhrases = plan.quotedPhrases.map(p => compileStepSeq(p.steps, hashToIdx));
  const compiledOrderedSeq = compileStepSeq(plan.orderedQuerySequence, hashToIdx);
  const compiledConcepts = concepts.map(concept => {
    const stepHIdxs = new Int32Array(concept.steps.length);
    const exactHIdxs = new Int32Array(concept.steps.length);
    for (let s = 0; s < concept.steps.length; s++) {
      stepHIdxs[s] = hashToIdx.get(concept.steps[s].canonicalHash32) ?? -1;
      exactHIdxs[s] = hashToIdx.get(concept.steps[s].exactFormHash32) ?? -1;
    }
    return {
      concept,
      stepHIdxs,
      exactHIdxs,
      cjkSeq: concept.kind === 'cjkSequence' ? compileStepSeq(concept.steps, hashToIdx) : null,
      shortWeights: concept.shortAsciiPrefix ? shortPrefixWeightsByPrefix.get(concept.shortAsciiPrefix) : undefined,
    };
  });

  const posCache = new Map<number, DecodedFieldPositions>();
  const hits: AdmittedHit[] = [];
  const avgLen = stats.avgLength;

  for (let ci = 0; ci < rows.length; ci++) {
    const row = rows[ci];
    let phraseOk = true;
    let firstPhraseResult: { matched: boolean; inTitle: boolean } | undefined;
    for (let pi = 0; pi < compiledPhrases.length; pi++) {
      const res = localMatchesCompiledExactSequence(b, compiledPhrases[pi], row, table, docCount, posCache);
      if (!res.matched) {
        phraseOk = false;
        break;
      }
      if (pi === 0) firstPhraseResult = res;
    }
    if (!phraseOk) continue;

    const docLength = b.u32(docAt + row * L.SearchDocumentRecordSize + 20);
    let matchedCount = 0;
    let matchedIdfSum = 0;
    let strictOk = true;
    let score = 0;

    for (let c = 0; c < compiledConcepts.length; c++) {
      const cc = compiledConcepts[c];
      const concept = cc.concept;
      let matched = false;
      let weightedTf = 0;
      let exactFormHit = false;
      let usedShortPrefixOnly = false;

      if (concept.kind === 'cjkSequence') {
        if (localMatchesCompiledExactSequence(b, cc.cjkSeq, row, table, docCount, posCache).matched) {
          matched = true;
          let minT = Infinity;
          let minM = Infinity;
          let minB = Infinity;
          let allExact = true;
          for (let s = 0; s < cc.stepHIdxs.length; s++) {
            const hIdx = cc.stepHIdxs[s];
            const packed = hIdx >= 0 ? table[(hIdx * docCount + row) * 3] : 0;
            if ((packed >>> 24) === 0) { minT = minM = minB = 0; break; }
            const pt = packed & 0xff;
            const pm = (packed >>> 8) & 0xff;
            const pb = (packed >>> 16) & 0xff;
            if (pt < minT) minT = pt;
            if (pm < minM) minM = pm;
            if (pb < minB) minB = pb;
            const ehIdx = cc.exactHIdxs[s];
            if (ehIdx < 0 || (table[(ehIdx * docCount + row) * 3] >>> 24) === 0) allExact = false;
          }
          weightedTf = (minT === Infinity ? 0 : minT) * 4.5 + (minM === Infinity ? 0 : minM) * 2.2 + (minB === Infinity ? 0 : minB);
          exactFormHit = allExact;
        }
      } else if (concept.kind === 'compoundHyphen') {
        const h0 = cc.stepHIdxs[0];
        const exPacked = h0 >= 0 ? table[(h0 * docCount + row) * 3] : 0;
        const hasEx = (exPacked >>> 24) !== 0;
        let allSub = cc.stepHIdxs.length > 1;
        let minT = Infinity;
        let minM = Infinity;
        let minB = Infinity;
        for (let i = 1; i < cc.stepHIdxs.length; i++) {
          const sh = cc.stepHIdxs[i];
          const sp = sh >= 0 ? table[(sh * docCount + row) * 3] : 0;
          if ((sp >>> 24) === 0) { allSub = false; break; }
          const st = sp & 0xff;
          const sm = (sp >>> 8) & 0xff;
          const sb = (sp >>> 16) & 0xff;
          if (st < minT) minT = st;
          if (sm < minM) minM = sm;
          if (sb < minB) minB = sb;
        }
        if (hasEx || allSub) {
          matched = true;
          const exW = hasEx ? (exPacked & 0xff) * 4.5 + ((exPacked >>> 8) & 0xff) * 2.2 + ((exPacked >>> 16) & 0xff) : 0;
          const subW = allSub ? minT * 4.5 + minM * 2.2 + minB : 0;
          weightedTf = Math.max(exW, subW);
          exactFormHit = hasEx;
        }
      } else {
        const h0 = cc.stepHIdxs[0];
        const packed = h0 >= 0 ? table[(h0 * docCount + row) * 3] : 0;
        if ((packed >>> 24) !== 0) {
          matched = true;
          weightedTf = (packed & 0xff) * 4.5 + ((packed >>> 8) & 0xff) * 2.2 + ((packed >>> 16) & 0xff);
          const eh0 = cc.exactHIdxs[0];
          exactFormHit = !concept.steps[0].differsFromExactForm ||
            (eh0 >= 0 && (table[(eh0 * docCount + row) * 3] >>> 24) !== 0);
        } else if (cc.shortWeights) {
          const w = cc.shortWeights[row] ?? 0;
          if (w > 0) {
            matched = true;
            weightedTf = cc.shortWeights instanceof Uint16Array
              ? prefixWeight(w >>> prefixMetaBits, w & prefixMetaMask) : w;
            usedShortPrefixOnly = true;
          }
        }
      }

      if (!matched) {
        if (concept.isStrictIdentifier) { strictOk = false; break; }
        continue;
      }
      matchedCount++;
      matchedIdfSum += conceptIdfs[c];
      const activeIdf = usedShortPrefixOnly ? shortPrefixIdfs[c] : conceptIdfs[c];
      score += bm25(activeIdf, weightedTf, docLength, avgLen);
      if (exactFormHit) score += EXACT_FORM_BONUS_FACTOR * activeIdf;
    }

    if (!strictOk || matchedCount === 0) continue;

    const isPrimary = matchedCount === concepts.length;
    const isRelaxed = !isPrimary && canRelax &&
      matchedCount >= minRelax &&
      totalQueryIdf > 0 &&
      (matchedIdfSum / totalQueryIdf) >= minRatio;
    if (!isPrimary && !isRelaxed) continue;

    if (compiledPhrases.length > 0 || (isPrimary && plan.orderedQuerySequence.length >= 2)) {
      // Reuse already-verified firstPhraseResult when quoted phrases are present (zero duplicate position decode!)
      const exactSeq = firstPhraseResult ??
        localMatchesCompiledExactSequence(b, compiledOrderedSeq, row, table, docCount, posCache);
      if (exactSeq.matched) {
        score += (exactSeq.inTitle ? TITLE_OR_HEADING_PHRASE_BONUS_FACTOR : BODY_PHRASE_BONUS_FACTOR) * matchedIdfSum;
      } else if (isPrimary && concepts.length >= 2 &&
          localMatchesCompiledTightProximity(b, compiledOrderedSeq, row, table, docCount, posCache, 2 * concepts.length + 4)) {
        score += TIGHT_PROXIMITY_BONUS_FACTOR * matchedIdfSum;
      }
    }

    const at = docAt + row * L.SearchDocumentRecordSize;
    hits.push({
      row,
      id: b.u32(at),
      views: b.u32(at + 12),
      publishedAt: b.timestamp(at + 24, false),
      score,
      tier: isPrimary ? 0 : 1,
    });
  }

  return hits;
}

export function selectGlobalTieredHits<T extends { score: number; publishedAt: number; id: number; tier?: SearchMatchTier }>(
  allHits: T[],
  plan: SearchQueryPlan,
  sort: PublicSearchSort,
): T[] {
  const primary: T[] = [];
  const relaxed: T[] = [];
  for (const h of allHits) {
    if ((h.tier ?? 0) === 0) primary.push(h);
    else relaxed.push(h);
  }
  primary.sort((a, b) => compareHits(a, b, sort));
  if (allowsRelaxation(plan) && primary.length < RELAXATION_TRIGGER_PRIMARY_COUNT && relaxed.length > 0) {
    relaxed.sort((a, b) => compareHits(a, b, sort));
    const capped = relaxed.length > MAX_RELAXED_RESULTS ? relaxed.slice(0, MAX_RELAXED_RESULTS) : relaxed;
    return primary.concat(capped);
  }
  return primary;
}

function rankAdmittedCorpusGlobal(
  pages: readonly Uint8Array[],
  plan: SearchQueryPlan,
  sort: PublicSearchSort,
  signal?: AbortSignal,
): (AdmittedHit & { pageIndex: number })[] {
  if (plan.isEmpty || plan.isOverlongExactIdentifier || pages.length === 0) return [];
  const { shortPrefixes } = collectPlanHashes(plan);
  // Reuse Pass-1 short-prefix weights directly in Pass 2 to avoid decoding every title/summary/taxon UTF-8 string twice!
  const pagePrefixWeights: (Float64Array<ArrayBuffer> | undefined)[] | undefined = shortPrefixes.length > 0
    ? new Array(pages.length)
    : undefined;
  const stats = createGlobalCorpusStats();
  for (let i = 0; i < pages.length; i++) {
    signal?.throwIfAborted();
    let pw: Float64Array<ArrayBuffer> | undefined;
    if (pagePrefixWeights) {
      const docCount = openBytes(pages[i].subarray(L.SearchPackagePayloadOffset)).u32(20);
      if (docCount > 0) {
        pw = new Float64Array(shortPrefixes.length * docCount);
        pagePrefixWeights[i] = pw;
      }
    }
    accumulateGlobalCorpusStats(pages[i], plan, stats, pw);
  }
  finalizeGlobalCorpusStats(stats);

  const rawHits: (AdmittedHit & { pageIndex: number })[] = [];
  for (let i = 0; i < pages.length; i++) {
    signal?.throwIfAborted();
    for (const hit of scoreAdmittedCorpusPageGlobal(pages[i], plan, stats, pagePrefixWeights?.[i])) {
      rawHits.push({ ...hit, pageIndex: i });
    }
  }
  return selectGlobalTieredHits(rawHits, plan, sort);
}

function encodeRankedCorpusPage(
  pages: readonly Uint8Array[],
  ordered: readonly (AdmittedHit & { pageIndex: number })[],
  page: number,
  size: number,
): Uint8Array<ArrayBuffer> {
  const start = (page - 1) * size;
  const selected = ordered.slice(start, start + size);
  const items = new Array<ArticleCard>(selected.length);
  const byPage = new Map<number, { row: number; resultIndex: number }[]>();
  for (let i = 0; i < selected.length; i++) {
    const entry = selected[i];
    const group = byPage.get(entry.pageIndex) ?? [];
    group.push({ row: entry.row, resultIndex: i });
    byPage.set(entry.pageIndex, group);
  }
  for (const [pageIndex, group] of byPage) {
    const decoded = decodeCorpusDocuments(pages[pageIndex], group.map(entry => entry.row));
    for (let i = 0; i < group.length; i++) items[group[i].resultIndex] = decoded[i];
  }
  return encodeLocalSearchResult(items, ordered.length);
}

export function scoreAdmittedCorpusGlobal(
  pages: readonly Uint8Array[],
  plan: SearchQueryPlan,
  page: number,
  size: number,
  sort: PublicSearchSort,
  signal?: AbortSignal,
): Uint8Array<ArrayBuffer> {
  const ordered = rankAdmittedCorpusGlobal(pages, plan, sort, signal);
  return encodeRankedCorpusPage(pages, ordered, page, size);
}

async function currentCachedCorpus(
  cache: CorpusCache,
  storage: CompactSearchStorage | undefined,
  signal: AbortSignal | undefined,
): Promise<{ admitted?: CorpusPages; persisted?: CorpusPages; previous?: CorpusPages }> {
  let prior = cache.corpus;
  let fromStorage = false;
  if (!prior && storage) {
    try {
      const loaded = await storage.load(signal);
      if (loaded && loaded.pages.length > 0 && loaded.pages.length <= Limit.SearchCorpusMaxPages) {
        prior = { generation: loaded.generation, pages: [...loaded.pages] };
        fromStorage = true;
      }
    } catch (error) {
      signal?.throwIfAborted();
    }
  }
  if (!prior) return {};
  try {
    await verifySearchGeneration(prior.generation, signal);
    return fromStorage ? { persisted: prior } : { admitted: prior };
  } catch (error) {
    cache.corpus = undefined;
    cache.ranking = undefined;
    if (error instanceof ApiError && error.status === 409) return { previous: prior };
    if (fromStorage && (error instanceof ProtocolError || error instanceof ApiError && (error.status === 404 || error.status === 503))) {
      await storage?.discard(prior.generation).catch(() => {});
    }
    throw error;
  }
}

async function runCorpusSearch(
  query: string,
  signal: AbortSignal | undefined,
  page: number,
  size: number,
  sort: PublicSearchSort = 'relevance',
  cache?: CorpusCache,
  storage?: CompactSearchStorage,
): Promise<{ frame: Uint8Array<ArrayBuffer>; generation: string | null }> {
  requireWire(Number.isInteger(page) && page > 0 && page <= 10000 &&
    Number.isInteger(size) && size > 0 && size <= 100, 'query page');
  const plan = planLocalSearchQuery(query);
  signal?.throwIfAborted();
  if (plan.isEmpty || plan.isOverlongExactIdentifier) return { frame: encodeLocalSearchResult([], 0), generation: null };

  const cached = cache ? await currentCachedCorpus(cache, storage, signal) : {};
  if (cached.admitted) {
    const gen = cached.admitted.generation;
    const hitRanking = cache?.ranking;
    const ordered = hitRanking && hitRanking.generation === gen &&
      hitRanking.normalizedQuery === plan.normalizedText && hitRanking.sort === sort
      ? hitRanking.ordered
      : rankAdmittedCorpusGlobal(cached.admitted.pages, plan, sort, signal);
    signal?.throwIfAborted();
    if (cache) cache.ranking = { generation: gen, normalizedQuery: plan.normalizedText, sort, ordered };
    return { frame: encodeRankedCorpusPage(cached.admitted.pages, ordered, page, size), generation: gen };
  }

  const admitAndScorePages = async (
    pageCount: number,
    readPage: (index: number) => Promise<Uint8Array> | Uint8Array,
    onLoaded?: (bytes: Uint8Array, totalBytes: number) => void,
    generationForCache?: string,
  ): Promise<Uint8Array<ArrayBuffer>> => {
    const ids = new Set<number>();
    const admittedPages: Uint8Array[] = [];
    let totalBytes = 0;
    for (let i = 0; i < pageCount; i++) {
      signal?.throwIfAborted();
      const bytes = await readPage(i);
      totalBytes += bytes.length;
      requireWire(totalBytes <= Limit.SearchCorpusTotalBytes, 'corpus pages or byte budget');
      onLoaded?.(bytes, totalBytes);
      // Full canonical wire validation on admission with zero per-document card/Map/Set allocations
      validateCorpusPage(bytes, ids, pageCount === 1);
      admittedPages.push(bytes);
    }
    const ordered = rankAdmittedCorpusGlobal(admittedPages, plan, sort, signal);
    signal?.throwIfAborted();
    if (cache && generationForCache !== undefined) {
      cache.ranking = { generation: generationForCache, normalizedQuery: plan.normalizedText, sort, ordered };
    }
    return encodeRankedCorpusPage(admittedPages, ordered, page, size);
  };

  if (cached.persisted) {
    try {
      const { pages, generation } = cached.persisted;
      const frame = await admitAndScorePages(pages.length, i => pages[i], undefined, generation);
      if (cache) cache.corpus = cached.persisted;
      return { frame, generation };
    } catch (error) {
      signal?.throwIfAborted();
      if (!(error instanceof ProtocolError)) throw error;
      await storage?.discard(cached.persisted.generation).catch(() => {});
    }
  }

  // Reused or reconstructed pages still pass the canonical parser and generation checks.
  // Retire unmatched buffers as we go under the same aggregate budget between requests.
  const previous = cached.previous;
  const reusable: (Uint8Array | undefined)[] | undefined = previous?.pages;
  let unusedBytes = reusable?.reduce((sum, bytes) => sum + (bytes?.length ?? 0), 0) ?? 0;
  function takePrevious(pageNumber: number): PreviousCorpusPage | undefined {
    const old = reusable?.[pageNumber - 1];
    if (old && reusable && previous) {
      reusable[pageNumber - 1] = undefined;
      unusedBytes -= old.length;
      return { generation: previous.generation, bytes: old };
    }
  }
  try {
    const first = await corpusRequest(signal, undefined, 1, takePrevious(1));
    const pendingPages: Uint8Array[] | undefined = cache ? [] : undefined;
    // Bounded 4-way concurrent prefetch of compact pages 2..N while preserving strict in-order admission & byte budget.
    const fetchCtrl = new AbortController();
    const fetchSignal = signal ? AbortSignal.any([signal, fetchCtrl.signal]) : fetchCtrl.signal;
    const inflight = new Map<number, Promise<{ generation: string; pages: number; bytes: Uint8Array }>>();
    const compactPrefetchConcurrency = 4;
    let nextToFetch = 2;
    const schedulePrefetch = () => {
      while (nextToFetch <= first.pages && inflight.size < compactPrefetchConcurrency) {
        const pageNum = nextToFetch++;
        const p = corpusRequest(fetchSignal, first.generation, pageNum, takePrevious(pageNum));
        p.catch(() => {}); // Handled deterministically in in-order consumer below
        inflight.set(pageNum, p);
      }
    };
    let frame: Uint8Array<ArrayBuffer>;
    try {
      schedulePrefetch();
      frame = await admitAndScorePages(first.pages, async i => {
        if (i === 0) return first.bytes;
        const pageNum = i + 1;
        const pending = inflight.get(pageNum) ?? corpusRequest(fetchSignal, first.generation, pageNum, takePrevious(pageNum));
        inflight.delete(pageNum);
        const loaded = await pending;
        schedulePrefetch();
        requireWire(loaded.pages === first.pages, 'corpus pages or byte budget');
        return loaded.bytes;
      }, (bytes, totalBytes) => {
        if (reusable && totalBytes + unusedBytes > Limit.SearchCorpusTotalBytes) { reusable.fill(undefined); unusedBytes = 0; }
        pendingPages?.push(bytes);
      }, first.generation);
    } finally {
      fetchCtrl.abort();
    }
    if (cache && pendingPages) {
      cache.corpus = { generation: first.generation, pages: pendingPages };
      await storage?.save({ generation: first.generation, pages: pendingPages }, signal).catch(() => {});
    }
    return { frame, generation: first.generation };
  } catch (error) {
    if (previous) await storage?.discard(previous.generation).catch(() => {});
    throw error;
  }
}
