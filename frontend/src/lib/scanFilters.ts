export const TERMINAL_PATTERN_STATES = new Set([
  'expired',
  'invalidated',
  'target_reached',
  'followthrough_confirmed',
]);

export interface FilterablePattern {
  pattern_type: string;
  state?: string | null;
}

export interface FilterableScanRow {
  action: string;
  patterns?: FilterablePattern[];
}

export interface ScanRowFilters {
  action?: string;
  patternType?: string;
  patternTypes?: string[];
}

export function isTerminalPattern(pattern: { state?: string | null }): boolean {
  return Boolean(pattern.state && TERMINAL_PATTERN_STATES.has(pattern.state));
}

export function filterScanRows<T extends FilterableScanRow>(
  rows: T[] = [],
  filters: ScanRowFilters = {},
): T[] {
  const { action = '', patternType = '' } = filters;
  const patternTypes = filters.patternTypes ?? (patternType ? [patternType] : []);

  return rows.filter((row) => {
    if (action && row.action !== action) return false;
    if (!patternTypes.length) return true;
    return (row.patterns ?? []).some(
      (pattern) =>
        patternTypes.includes(pattern.pattern_type) &&
        !TERMINAL_PATTERN_STATES.has(pattern.state ?? ''),
    );
  });
}
