export interface RefreshResultItem {
  code?: string;
  kind?: string;
  first_date?: string;
  last_date?: string;
  source?: string;
  provider_attempts?: number;
}

export interface RefreshFailureItem {
  code?: string;
  kind?: string;
  error?: string;
}

export interface RefreshJobLike {
  job_id?: string;
  status?: string;
  success_count?: number;
  failure_count?: number;
  results?: RefreshResultItem[];
  failures?: RefreshFailureItem[];
}

export function formatRefreshSummary(job: RefreshJobLike, single = false): string {
  const successes = Number(job.success_count || 0);
  const failures = Number(job.failure_count || 0);
  let message = `行情更新完成：成功 ${successes} 个，失败 ${failures} 个。`;
  if (single && Array.isArray(job.results) && job.results.length) {
    const item = job.results[job.results.length - 1];
    const range =
      item.first_date && item.last_date ? `；覆盖 ${item.first_date} 至 ${item.last_date}` : '';
    const latest = item.last_date ? `；最新数据截至 ${item.last_date}` : '';
    const source = item.source ? `；来源 ${item.source}` : '';
    const attempts = item.provider_attempts ? `；请求 ${item.provider_attempts} 次` : '';
    message += `${item.code || ''}${range}${latest}${source}${attempts}`;
  }
  if (failures) message += '请查看失败标的和原因。';
  return message;
}
