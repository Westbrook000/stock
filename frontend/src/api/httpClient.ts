export async function fetchJson<T>(url: string, options?: RequestInit): Promise<T> {
  const response = await fetch(url, options);
  const body = await response.text();
  let data: unknown;
  try {
    data = JSON.parse(body);
  } catch {
    const plain = body
      .replace(/<[^>]*>/g, ' ')
      .replace(/\s+/g, ' ')
      .trim()
      .slice(0, 240);
    const genericServerError = /^(internal server error|bad gateway|service unavailable)$/i.test(plain);
    const message =
      plain && !genericServerError ? plain : '服务器暂时无法完成请求，请稍后重试。';
    throw new Error(
      response.ok
        ? '服务器返回了无法识别的响应。'
        : `请求失败（${response.status}）：${message}`,
    );
  }

  if (!response.ok) {
    const record = data && typeof data === 'object' ? (data as Record<string, unknown>) : null;
    const detail = record ? record.detail ?? record.error : undefined;
    throw new Error(
      typeof detail === 'string' ? detail : `请求失败（${response.status}）`,
    );
  }

  return data as T;
}
