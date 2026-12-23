import { describe, expect, it } from 'vitest';
import { displaySymbolName } from '../symbolName';

describe('displaySymbolName', () => {
  it('returns distinct names and hides code placeholders', () => {
    expect(displaySymbolName('平安银行', '000001')).toBe('平安银行');
    expect(displaySymbolName(' 沪深300ETF ', '510300')).toBe('沪深300ETF');
    expect(displaySymbolName('000001', '000001')).toBeNull();
    expect(displaySymbolName('1', '000001')).toBeNull();
    expect(displaySymbolName('', '000001')).toBeNull();
    expect(displaySymbolName(null, '000001')).toBeNull();
  });
});
