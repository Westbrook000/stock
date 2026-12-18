import { render, screen } from '@testing-library/react';
import { MemoryRouter } from 'react-router-dom';
import { describe, expect, it } from 'vitest';
import type { ScanResultRow } from '../../api/caisenApi';
import { ScanResultRowCard } from '../ScanResultRowCard';

describe('ScanResultRowCard watch labels', () => {
  it('renders all colored labels from every WATCH entry and supports legacy rows', () => {
    const row = {
      summary_version: 2,
      code: '000001',
      kind: 'stock',
      name: '平安银行',
      action: 'WATCH',
      reason_codes: ['pending_breakout_confirmation'],
      watch: [
        {
          pattern_id: 'pending-1',
          pattern_type: 'triangle_bottom',
          timeframe: '1d',
          observed_date: '2026-10-10',
          boundary: 10,
          distance_atr: 0.3,
          labels: [
            {
              label_kind: 'pending_breakout_confirmation',
              label: '站上颈线待确认',
              level: 10,
              distance_atr: 0.3,
              required_close: 10.8,
            },
          ],
        },
      ],
      patterns: [],
    } as unknown as ScanResultRow;

    const { rerender } = render(
      <MemoryRouter>
        <ScanResultRowCard row={row} />
      </MemoryRouter>,
    );
    const pending = screen.getByText('站上颈线待确认');
    expect(pending).toHaveAttribute('data-label-kind', 'pending_breakout_confirmation');
    expect(pending.className).toContain('bg-sky-50');

    rerender(
      <MemoryRouter>
        <ScanResultRowCard
          row={{
            ...row,
            watch: [
              {
                pattern_type: 'pure_neckline_bottom',
                timeframe: '1d',
                observed_date: '2026-10-10',
                boundary: 10,
                distance_atr: 0.1,
              },
            ],
          } as unknown as ScanResultRow}
        />
      </MemoryRouter>,
    );
    expect(screen.getByText('颈线下2ATR内接近')).toHaveAttribute(
      'data-label-kind',
      'below_boundary_proximity',
    );
  });
});
