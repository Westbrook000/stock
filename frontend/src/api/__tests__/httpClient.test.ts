import { afterEach, describe, expect, it, vi } from 'vitest';
import { fetchJson } from '../httpClient';

describe('httpClient', () => {
  afterEach(() => {
    vi.unstubAllGlobals();
  });

  it('HTTP JSON errors use the server detail', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue({
        ok: false,
        status: 422,
        text: async () => '{"detail":"日期无效"}',
      }),
    );
    await expect(fetchJson('/api')).rejects.toThrow(/日期无效/);
  });

  it('plain text server errors become readable messages', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue({
        ok: false,
        status: 500,
        text: async () => 'Internal Server Error',
      }),
    );
    await expect(fetchJson('/api')).rejects.toThrow(/请求失败（500）：服务器暂时无法完成请求/);
  });

  it('non-standard NaN bodies are rejected as invalid JSON', async () => {
    vi.stubGlobal(
      'fetch',
      vi.fn().mockResolvedValue({
        ok: true,
        status: 200,
        text: async () => '{"value":NaN}',
      }),
    );
    await expect(fetchJson('/api')).rejects.toThrow(/无法识别的响应/);
  });
});
