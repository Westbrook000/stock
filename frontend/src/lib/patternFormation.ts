type AnyRecord = Record<string, unknown>;

export interface FormationPatternLike {
  state?: string;
  formed_at?: string;
  formation_start?: string | null;
  formation_end?: string | null;
  formation_bars?: number | null;
  confirmation_date?: string | null;
  evidence?: Array<{ code?: string; value?: unknown }>;
}

function asRecord(value: unknown): AnyRecord | undefined {
  return value && typeof value === 'object' ? (value as AnyRecord) : undefined;
}

function asDate(value: unknown): string | undefined {
  return typeof value === 'string' && value ? value : undefined;
}

function lifecycleRecord(pattern: FormationPatternLike): AnyRecord | undefined {
  return asRecord(
    pattern.evidence?.find((item) => item.code === 'joint_lifecycle')?.value,
  );
}

function relevantEvents(lifecycle?: AnyRecord) {
  const events = Array.isArray(lifecycle?.events) ? (lifecycle!.events as AnyRecord[]) : [];
  const instanceId = lifecycle?.instance_id;
  const boundaryVersionId = lifecycle?.boundary_version_id;
  if (!instanceId || !boundaryVersionId) return [];
  return events.filter(
    (event) =>
      event.instance_id === instanceId && event.boundary_version_id === boundaryVersionId,
  );
}

function eventDate(events: AnyRecord[], ...kinds: string[]): string | undefined {
  const event = events.find((item) => kinds.includes(String(item.kind ?? '')));
  return asDate(event?.occurred_at) ?? asDate(event?.date);
}

export function formatFormationSpan(pattern: FormationPatternLike): string {
  const start = asDate(pattern.formation_start) ?? asDate(pattern.formed_at);
  const end = asDate(pattern.formation_end);
  if (start && end) {
    const bars = Number(pattern.formation_bars);
    const barsText =
      pattern.formation_bars !== null &&
      pattern.formation_bars !== undefined &&
      Number.isFinite(bars)
        ? `（${bars}根K）`
        : '';
    return `形成 ${start} ~ ${end}${barsText}`;
  }
  return start ? `形成 ${start}` : '';
}

export function patternFirstConfirmationDate(pattern: FormationPatternLike): string | undefined {
  const lifecycle = lifecycleRecord(pattern);
  const events = relevantEvents(lifecycle);
  const lifecycleConfirmedAt = asDate(lifecycle?.confirmed_at);
  return (
    asDate(lifecycle?.canonical_confirmation_date) ||
    lifecycleConfirmedAt ||
    eventDate(events, 'confirmed') ||
    asDate(pattern.confirmation_date)
  );
}

export function formatFirstConfirmation(pattern: FormationPatternLike): string {
  return `首次确认 ${patternFirstConfirmationDate(pattern) || '待确认'}`;
}

export function formatPatternTerminal(pattern: FormationPatternLike): string {
  if (pattern.state === 'target_reached') {
    const lifecycle = lifecycleRecord(pattern);
    const events = relevantEvents(lifecycle);
    const evidenceTarget = asRecord(
      pattern.evidence?.find((item) => item.code === 'target_reached')?.value,
    );
    const date =
      asDate(lifecycle?.target_reached_at) ||
      eventDate(events, 'target_reached') ||
      asDate(evidenceTarget?.date);
    return date ? `目标达成 ${date}` : '目标达成';
  }
  if (pattern.state === 'invalidated' || pattern.state === 'expired') {
    return '失效';
  }
  return '';
}

export function formatPatternStatusLine(
  pattern: FormationPatternLike,
  separator = ' · ',
): string {
  return [
    formatFormationSpan(pattern),
    formatFirstConfirmation(pattern),
    formatPatternTerminal(pattern),
  ]
    .filter(Boolean)
    .join(separator);
}
