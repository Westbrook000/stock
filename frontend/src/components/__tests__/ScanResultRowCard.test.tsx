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
    expect(screen.getByText('平安银行').closest('article')).toHaveTextContent('000001 · 股票');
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

  it('falls back to the code when the name is missing or equals the code', () => {
    const baseRow = {
      summary_version: 2,
      code: '000001',
      kind: 'stock',
      action: 'WAIT',
      reason_codes: [],
      patterns: [],
    };
    const { rerender } = render(
      <MemoryRouter>
        <ScanResultRowCard row={{ ...baseRow, name: '000001' } as unknown as ScanResultRow} />
      </MemoryRouter>,
    );
    const card = screen.getByText('000001').closest('article');
    expect(card).not.toBeNull();
    expect(card).not.toHaveTextContent('000001 · 股票');
    expect(screen.getByText('股票')).toBeInTheDocument();

    rerender(
      <MemoryRouter>
        <ScanResultRowCard row={{ ...baseRow, name: '1' } as unknown as ScanResultRow} />
      </MemoryRouter>,
    );
    expect(screen.getByText('000001').closest('article')).not.toHaveTextContent(
      '000001 · 股票',
    );

    rerender(
      <MemoryRouter>
        <ScanResultRowCard row={{ ...baseRow, name: '平安银行' } as unknown as ScanResultRow} />
      </MemoryRouter>,
    );
    expect(screen.getByText('平安银行').closest('article')).toHaveTextContent('000001 · 股票');
  });
});
