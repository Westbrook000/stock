import { describe, expect, it } from 'vitest';
import { formatRefreshSummary } from '../refreshReport';

describe('refreshReport', () => {
  it('formats single-symbol refresh summary with dates, source, attempts, and failure notice', () => {
    const summary = formatRefreshSummary(
      {
        job_id: 'fixture-job',
        status: 'completed',
        success_count: 1,
        failure_count: 1,
        results: [
          {
            code: '000001',
            kind: 'stock',
            first_date: '1991-04-03',
            last_date: '2026-10-23',
            source: 'AkShare Sina daily history',
            provider_attempts: 2,
          },
        ],
        failures: [{ code: '510300', kind: 'etf', error: 'provider throttled' }],
      },
      true,
    );
    expect(summary).toContain('2026-10-23');
    expect(summary).toContain('2 次');
    expect(summary).toContain('AkShare Sina daily history');
    expect(summary).toContain('1991-04-03');
    expect(summary).toContain('成功 1 个，失败 1 个');
  });
});
