import type { ScanPatternSummary, ScanResultRow } from '../api/caisenApi';
import { patternName } from '../lib/patternCatalog';
import { breakoutStatus, decodeMiniCandles, type MiniCandle } from '../lib/scanResults';

function MiniCandlesSvg({ bars }: { bars: MiniCandle[] }) {
  if (!bars.length) {
    return <span className="text-xs text-slate-400">暂无K线</span>;
  }
  const width = 160;
  const height = 48;
  const pad = 3;
  const step = (width - pad * 2) / bars.length;
  const lows = bars.map((b) => Number(b.low));
  const highs = bars.map((b) => Number(b.high));
  const min = Math.min(...lows);
  const max = Math.max(...highs);
  const range = max - min || 1;
  const y = (value: number) => pad + ((max - value) / range) * (height - pad * 2);

  return (
    <svg
      className="h-12 w-40 shrink-0"
      viewBox={`0 0 ${width} ${height}`}
      role="img"
      aria-label={`最近${bars.length}根日K线`}
    >
      {bars.map((bar, index) => {
        const x = pad + index * step + step / 2;
        const open = y(Number(bar.open));
        const close = y(Number(bar.close));
        const up = Number(bar.close) >= Number(bar.open);
        const color = up ? '#d84a4a' : '#18866b';
        const body = Math.max(1, Math.abs(close - open));
        return (
          <g key={index}>
            <line
              x1={x}
              y1={y(Number(bar.high))}
              x2={x}
              y2={y(Number(bar.low))}
              stroke={color}
              strokeWidth={1}
            />
            <rect
              x={x - step * 0.28}
              y={Math.min(open, close)}
              width={Math.max(1, step * 0.56)}
              height={body}
              fill={color}
            />
          </g>
        );
      })}
    </svg>
  );
}

interface ThumbnailGeometry {
  close: [number, number][];
  lines: [number, number][][];
  anchors: [number, number][];
  events: [number, number][];
}

export function ShapeThumbnail({
  row,
  pattern,
}: {
  row: ScanResultRow;
  pattern?: ScanPatternSummary;
}) {
  const geometry = pattern?.thumbnail as unknown as ThumbnailGeometry | undefined;
  const status = breakoutStatus(pattern);

  if (!geometry || !pattern) {
    if (row.summary_version === 2) {
      return (
        <span className="text-xs text-slate-400">
          {pattern ? `暂无结构图${status ? ` · ${status}` : ''}` : '暂无当前形态'}
        </span>
      );
    }
    const bars = Array.isArray(row.mini_bars)
      ? (row.mini_bars as MiniCandle[])
      : decodeMiniCandles(row.mini_candles_u8);
    return <MiniCandlesSvg bars={bars} />;
  }

  const x = (point: [number, number]) => 7 + (Number(point[0]) * 146) / 255;
  const y = (point: [number, number]) => 54 - (Number(point[1]) * 47) / 255;
  const toPoints = (points: [number, number][]) =>
    points.map((pt) => `${x(pt)},${y(pt)}`).join(' ');
  const label = `${pattern.timeframe === '1w' ? '周线' : '日线'} · ${patternName(pattern)}`;

  return (
    <div className="flex flex-col items-start gap-1">
      <svg
        className="h-14 w-40 shrink-0 rounded border border-slate-200/70 bg-white"
        viewBox="0 0 160 60"
        role="img"
        aria-label={label}
      >
        <polyline points={toPoints(geometry.close)} className="shape-thumbnail-price" />
        {geometry.lines.map((line, idx) => (
          <polyline key={idx} points={toPoints(line)} className="shape-thumbnail-boundary" />
        ))}
        {geometry.anchors.map((pt, idx) => (
          <circle key={idx} cx={x(pt)} cy={y(pt)} r={2} className="shape-thumbnail-anchor" />
        ))}
        {geometry.events.map((pt, idx) => (
          <circle key={idx} cx={x(pt)} cy={y(pt)} r={2.8} className="shape-thumbnail-event" />
        ))}
      </svg>
      <span className="text-[11px] leading-tight text-slate-500">
        {label}
        {status ? ` · ${status}` : ''}
      </span>
    </div>
  );
}
