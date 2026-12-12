// This module is also used by the small AEDS entry point. Keep generated kernels in their callers.
export function decodeBase64Bytes(b64: string): Uint8Array<ArrayBuffer> {
  const fromB64 = (Uint8Array as unknown as { fromBase64?: (s: string) => Uint8Array<ArrayBuffer> }).fromBase64;
  if (typeof fromB64 === 'function') return fromB64(b64);
  const binary = atob(b64);
  const out = new Uint8Array(binary.length);
  for (let i = 0; i < binary.length; i++) out[i] = binary.charCodeAt(i);
  return out;
}
