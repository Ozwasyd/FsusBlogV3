import { crc16, prepareAedsCrc, CrcWarmupBytes } from './aeds-crc.ts';
import { decodeFixedText, PodWriter, ProtocolError } from './binary.ts';
import { FrameType, WireHeader, WireLayouts, WireLimits } from './wire.generated.ts';

export { ProtocolError } from './binary.ts';

const knownTypes: ReadonlySet<number> = new Set(Object.values(FrameType));

function isKnownType(value: number): value is FrameType {
  return knownTypes.has(value);
}

function writeAedsHeader(frame: Uint8Array<ArrayBuffer>, type: FrameType, payloadLen: number, checksum: number): void {
  const magic = WireHeader.Magic;
  frame[0] = magic & 0xff;
  frame[1] = (magic >>> 8) & 0xff;
  frame[2] = (magic >>> 16) & 0xff;
  frame[3] = (magic >>> 24) & 0xff;
  frame[WireHeader.VersionOffset] = WireHeader.Version;
  frame[WireHeader.LengthOffset] = WireHeader.HeaderSize;
  frame[WireHeader.FlagsOffset] = 0;
  frame[WireHeader.FlagsOffset + 1] = 0;
  frame[WireHeader.TypeOffset] = type & 0xff;
  frame[WireHeader.TypeOffset + 1] = (type >>> 8) & 0xff;
  frame[WireHeader.PayloadLengthOffset] = payloadLen & 0xff;
  frame[WireHeader.PayloadLengthOffset + 1] = (payloadLen >>> 8) & 0xff;
  frame[WireHeader.PayloadLengthOffset + 2] = (payloadLen >>> 16) & 0xff;
  frame[WireHeader.PayloadLengthOffset + 3] = (payloadLen >>> 24) & 0xff;
  frame[WireHeader.CrcOffset] = checksum & 0xff;
  frame[WireHeader.CrcOffset + 1] = (checksum >>> 8) & 0xff;
}

export function encodeFrame(type: FrameType, payload: Uint8Array): Uint8Array<ArrayBuffer> {
  if (!isKnownType(type) || payload.length > WireLimits.MaxPayloadBytes)
    throw new ProtocolError('Unsupported AEDS type or payload size');

  const frame = new Uint8Array(WireHeader.HeaderSize + payload.length);
  writeAedsHeader(frame, type, payload.length, crc16(payload));
  frame.set(payload, WireHeader.HeaderSize);
  return frame;
}

export function encodePod(type: FrameType, write: (writer: PodWriter) => void): Uint8Array<ArrayBuffer> {
  if (!isKnownType(type)) throw new ProtocolError('Unsupported AEDS type or payload size');
  const writer = new PodWriter(256, WireHeader.HeaderSize);
  write(writer);
  const frame = writer.finishWithHead();
  const payload = frame.subarray(WireHeader.HeaderSize);
  if (payload.length > WireLimits.MaxPayloadBytes)
    throw new ProtocolError('Unsupported AEDS type or payload size');
  writeAedsHeader(frame, type, payload.length, crc16(payload));
  return frame;
}

interface FrameHeader {
  type: FrameType;
  length: number;
  checksum: number;
}

function parseHeader(frame: Uint8Array, expected?: FrameType): FrameHeader {
  if (
    frame.length < WireHeader.HeaderSize || frame.length > WireHeader.HeaderSize + WireLimits.MaxPayloadBytes ||
    (((frame[0] | (frame[1] << 8) | (frame[2] << 16) | (frame[3] << 24)) >>> 0) !== WireHeader.Magic) ||
    frame[WireHeader.VersionOffset] !== WireHeader.Version ||
    frame[WireHeader.LengthOffset] !== WireHeader.HeaderSize ||
    (frame[WireHeader.FlagsOffset] | frame[WireHeader.FlagsOffset + 1]) !== 0
  ) throw new ProtocolError('Invalid AEDS header');

  const type = frame[WireHeader.TypeOffset] | (frame[WireHeader.TypeOffset + 1] << 8);
  const p = WireHeader.PayloadLengthOffset;
  const length = (frame[p] | (frame[p + 1] << 8) | (frame[p + 2] << 16) | (frame[p + 3] << 24)) >>> 0;
  const checksum = frame[WireHeader.CrcOffset] | (frame[WireHeader.CrcOffset + 1] << 8);
  if (!isKnownType(type) || (expected !== undefined && expected !== type) || length > WireLimits.MaxPayloadBytes) {
    throw new ProtocolError('Invalid AEDS type, length, or checksum');
  }
  return { type, length, checksum };
}

export function decodeFrame(
  frame: Uint8Array,
  expected?: FrameType,
): { type: FrameType; payload: Uint8Array } {
  const { type, length, checksum } = parseHeader(frame, expected);
  const payload = frame.subarray(WireHeader.HeaderSize);
  if (length !== payload.length || checksum !== crc16(payload)) {
    throw new ProtocolError('Invalid AEDS type, length, or checksum');
  }
  return { type, payload };
}

// Validate the envelope as soon as its 16 bytes arrive. Keep one contiguous
// payload, never an unbounded list of stream chunks. EOF is mandatory even
// when the declared length and CRC already match.
export async function readFrame(
  body: ReadableStream<Uint8Array<ArrayBuffer>>,
  expected?: FrameType,
): Promise<{ type: FrameType; payload: Uint8Array }> {
  const reader = body.getReader();
  let prefix: Uint8Array | undefined;
  let prefixBytes = 0;
  let header: FrameHeader | undefined;
  let payload: Uint8Array | undefined;
  let received = 0;
  let checked = 0;
  let crc: number = WireHeader.CrcInitial;
  let ended = false;
  try {
    for (;;) {
      const { done, value } = await reader.read();
      if (done) {
        ended = true;
        break;
      }
      if (!value.length) continue;
      let chunk = value;
      if (!header) {
        if (!prefix && chunk.length >= WireHeader.HeaderSize) {
          header = parseHeader(chunk);
          chunk = chunk.subarray(WireHeader.HeaderSize);
        } else {
          prefix ??= new Uint8Array(WireHeader.HeaderSize);
          const n = Math.min(prefix.length - prefixBytes, chunk.length);
          prefix.set(chunk.subarray(0, n), prefixBytes);
          prefixBytes += n;
          if (prefixBytes !== prefix.length) continue;
          header = parseHeader(prefix);
          chunk = chunk.subarray(n);
        }
        if (expected !== undefined && header.type !== expected && header.type !== FrameType.ApiError) {
          throw new ProtocolError('Unexpected AEDS response frame');
        }
        if (header.type === FrameType.ApiError && header.length !== WireLayouts.ErrorBytes) {
          throw new ProtocolError('Invalid AEDS error record');
        }
        if (header.length >= CrcWarmupBytes) void prepareAedsCrc();
      }
      if (chunk.length > header.length - received) throw new ProtocolError('AEDS response exceeds its byte limit');
      const end = received + chunk.length;
      if (!received && chunk.length === header.length) {
        payload = chunk;
      } else {
        if (!chunk.length) continue;
        if (!payload || end > payload.length) {
          // Keep the receive budget, but work backwards from the final size
          // to avoid copying an almost complete frame for its last few bytes.
          const budget = Math.ceil(end / 16384) * 65536;
          let capacity = header.length;
          // Round down to the last receive window before that size fits.
          // The result is at least end and less than a quarter of the old size.
          while (capacity > budget) capacity = Math.floor((capacity - 1) / 65536) * 16384;
          const next = new Uint8Array(capacity);
          if (payload) next.set(payload.subarray(0, received));
          payload = next;
        }
        payload.set(chunk, received);
      }
      received = end;
      // A checksum failure is conclusive even if the peer leaves the stream open.
      if (received === header.length) {
        if (crc16(checked ? payload.subarray(checked) : payload, crc) !== header.checksum) {
          throw new ProtocolError('Invalid AEDS type, length, or checksum');
        }
      } else if (received - checked >= 32 * 1024) {
        crc = crc16(payload.subarray(checked, received), crc);
        checked = received;
      }
    }
    if (!header || !payload || received !== header.length) throw new ProtocolError('Truncated AEDS response');
    return { type: header.type, payload };
  } finally {
    if (!ended) void reader.cancel().catch(() => {});
    reader.releaseLock();
  }
}

export class ApiError extends Error {
  override readonly name = 'ApiError';
  readonly code: number;
  readonly category: number;
  readonly status: number;
  readonly details: string;
  readonly traceId: string;

  constructor(
    message: string,
    status: number,
    details = '',
    traceId = '',
    code = 0,
    category = 0,
  ) {
    super(message);
    this.code = code;
    this.category = category;
    this.status = status;
    this.details = details;
    this.traceId = traceId;
  }
}

export function decodeApiError(payload: Uint8Array, httpStatus: number): ApiError {
  if (payload.length !== WireLayouts.ErrorBytes || payload[2] !== 0 || payload[3] !== 0)
    throw new ProtocolError('Invalid AEDS error record');
  const [code, category] = payload;
  const sOff = WireLayouts.ErrorStatusOffset;
  const status = payload[sOff] | (payload[sOff + 1] << 8) | (payload[sOff + 2] << 16) | (payload[sOff + 3] << 24);
  if (code < 1 || code > 7 || category < 1 || category > 13 || status !== httpStatus ||
      status < 400 || status > 599)
    throw new ProtocolError('Invalid AEDS error semantics');

  const message = decodeFixedText(payload.subarray(WireLayouts.ErrorMessageOffset, WireLayouts.ErrorDetailsOffset));
  const details = decodeFixedText(payload.subarray(WireLayouts.ErrorDetailsOffset, WireLayouts.ErrorTraceIdOffset));
  const trace = decodeFixedText(payload.subarray(WireLayouts.ErrorTraceIdOffset));
  return new ApiError(message, status, details, trace, code, category);
}

export function decodeSuccess(payload: Uint8Array): void {
  if (payload.length !== WireLayouts.SuccessBytes || payload[0] !== 1)
    throw new ProtocolError('Invalid AEDS success record');
  for (let i = 1; i < payload.length; i++) {
    if (payload[i] !== 0) throw new ProtocolError('Invalid AEDS success record');
  }
}
