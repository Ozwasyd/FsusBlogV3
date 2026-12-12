import { AEDS_CRC_BASE64, AEDS_CRC_SLICES } from './aeds-crc.generated.ts';
import { decodeBase64Bytes } from './wasm-bytes.ts';
import { WireHeader } from './wire.generated.ts';

const crcTable = (() => {
  const table = new Uint16Array(8 * 256);
  for (let byte = 0; byte < 256; byte++) {
    let crc = byte;
    for (let bit = 0; bit < 8; bit++) {
      crc = (crc >>> 1) ^ ((crc & 1) === 0 ? 0 : WireHeader.CrcPolynomial);
    }
    table[byte] = crc;
  }
  // Each successive slice advances the previous remainder by one zero byte.
  extendTable(table, 256);
  return table;
})();

function extendTable(table: Uint16Array, start: number): void {
  for (let i = start; i < table.length; i++) {
    const previous = table[i - 256];
    table[i] = (previous >>> 8) ^ table[previous & 255];
  }
}

export const CrcWarmupBytes = 8192;
const MinWasmBytes = 256;

interface ChecksumRuntime {
  readonly scratch: Uint8Array;
  readonly update: (start: number, length: number, seed: number) => number;
}

let runtime: ChecksumRuntime | undefined;
let loading: Promise<boolean> | undefined;
let coldBytes = 0;

async function instantiateCrc(): Promise<boolean> {
  if (typeof WebAssembly === 'undefined' ||
      new Uint16Array(new Uint8Array([1, 0]).buffer)[0] !== 1) return false;
  const binary = decodeBase64Bytes(AEDS_CRC_BASE64);
  const { instance } = await WebAssembly.instantiate(binary);
  const { memory, update } = instance.exports as unknown as {
    memory: WebAssembly.Memory;
    update: ChecksumRuntime['update'];
  };
  const table = new Uint16Array(memory.buffer, 0, AEDS_CRC_SLICES * 256);
  table.set(crcTable);
  extendTable(table, crcTable.length);
  runtime = { scratch: new Uint8Array(memory.buffer, table.byteLength), update };
  return true;
}

// Compile once and keep the scalar path immediately available, including under a restrictive CSP.
export function prepareAedsCrc(): Promise<boolean> {
  return loading ??= instantiateCrc().catch(() => false);
}

export function crc16(payload: Uint8Array, crc: number = WireHeader.CrcInitial): number {
  if (payload.length >= MinWasmBytes) {
    if (runtime) {
      const { scratch, update } = runtime;
      try {
        if (payload.length <= scratch.length) {
          scratch.set(payload);
          return update(scratch.byteOffset, payload.length, crc);
        }
        for (let off = 0; off < payload.length; off += scratch.length) {
          const part = payload.subarray(off, off + scratch.length);
          scratch.set(part);
          crc = update(scratch.byteOffset, part.length, crc);
        }
        return crc;
      } finally {
        // The instance outlives individual responses, including authenticated ones.
        scratch.fill(0, 0, Math.min(payload.length, scratch.length));
      }
    }
    if (!loading && (coldBytes += payload.length) >= CrcWarmupBytes) void prepareAedsCrc();
  }
  return scalarCrc16(payload, crc);
}

function scalarCrc16(payload: Uint8Array, crc: number): number {
  let i = 0;
  for (; i + 8 <= payload.length; i += 8) {
    const a = crcTable[7 * 256 + ((crc ^ payload[i]) & 255)]
      ^ crcTable[6 * 256 + ((crc >>> 8) ^ payload[i + 1])];
    const b = crcTable[5 * 256 + payload[i + 2]] ^ crcTable[4 * 256 + payload[i + 3]];
    const c = crcTable[3 * 256 + payload[i + 4]] ^ crcTable[2 * 256 + payload[i + 5]];
    const d = crcTable[256 + payload[i + 6]] ^ crcTable[payload[i + 7]];
    crc = (a ^ b) ^ (c ^ d);
  }
  for (; i < payload.length; i++) crc = (crc >>> 8) ^ crcTable[(crc ^ payload[i]) & 255];
  return crc;
}
