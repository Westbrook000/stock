export function displaySymbolName(name: string | null | undefined, code: string): string | null {
  const rawName = String(name ?? '').trim();
  const normalizedCode = String(code ?? '').trim();
  if (!rawName) return null;
  if (rawName === normalizedCode) return null;
  if (
    /^\d+$/.test(rawName) &&
    normalizedCode.length === 6 &&
    rawName.padStart(6, '0') === normalizedCode
  ) {
    return null;
  }
  return rawName;
}
