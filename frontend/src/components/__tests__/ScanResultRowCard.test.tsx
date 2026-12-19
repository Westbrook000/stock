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
          close: 10.3,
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
    const pendingCard = pending.closest('article');
    expect(pendingCard).toHaveTextContent(
      '冻结边界 10.000 · 确认价 10.800 · 当前收盘 10.300，距确认价 0.500',
    );
    expect(pendingCard).not.toHaveTextContent('ATR');
    expect(pendingCard).not.toHaveTextContent('距边界');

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
                close: 9.9,
                distance_atr: 0.1,
              },
            ],
          } as unknown as ScanResultRow}
        />
      </MemoryRouter>,
    );
    const legacyLabel = screen.getByText('颈线下2ATR内接近');
    expect(legacyLabel).toHaveAttribute('data-label-kind', 'below_boundary_proximity');
    const legacyCard = legacyLabel.closest('article');
    expect(legacyCard).toHaveTextContent('冻结边界 10.000 · 当前收盘 9.900，低于边界 0.100');
    expect(legacyCard).not.toHaveTextContent('距边界');
    expect(legacyCard).not.toHaveTextContent('0.10 ATR');
  });

  it('renders confirmed and pending neckline breakout attempts with frozen confirmation price', () => {
    const baseRow = {
      summary_version: 2,
      code: '000001',
      kind: 'stock',
      name: '平安银行',
      action: 'WATCH',
      reason_codes: [],
      watch: [],
      patterns: [],
    } as unknown as ScanResultRow;
    const confirmed = {
      pattern_id: 'pure-confirmed',
      pattern_type: 'pure_neckline_bottom',
      timeframe: '1d',
      state: 'confirmed',
      confirmation_date: '2026-12-09',
      breakout_attempt: {
        state: 'confirmed',
        started_at: '2026-12-05',
        boundary: 10.4,
        atr14_previous: 0.4,
        required_close: 11.8,
        confirmed_at: '2026-12-09',
      },
    };
    const pending = {
      pattern_id: 'triangle-pending',
      pattern_type: 'triangle_bottom',
      timeframe: '1d',
      state: 'forming',
      formed_at: '2026-09-01',
      breakout_attempt: {
        state: 'waiting_confirmation',
        started_at: '2026-12-08',
        boundary: 20.1,
        atr14_previous: 0.55,
        required_close: 20.9,
      },
    };
    const { container, rerender } = render(
      <MemoryRouter>
        <ScanResultRowCard row={{ ...baseRow, patterns: [confirmed] } as unknown as ScanResultRow} />
      </MemoryRouter>,
    );
    const confirmedCard = container.querySelector('article');
    expect(confirmedCard).toHaveTextContent('已确认 · 2026-12-09 · 冻结确认价 11.800');
    expect(confirmedCard).not.toHaveTextContent('冻结确认价 —');

    rerender(
      <MemoryRouter>
        <ScanResultRowCard row={{ ...baseRow, patterns: [pending] } as unknown as ScanResultRow} />
      </MemoryRouter>,
    );
    const pendingCard = container.querySelector('article');
    expect(pendingCard).toHaveTextContent('待确认 · 首次越界 2026-12-08 · 冻结确认价 20.900');
    expect(pendingCard).not.toHaveTextContent('冻结确认价 —');
  });
});
