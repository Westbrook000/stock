const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

function createMockElement(id = '') {
  const children = [];
  const attrs = {};
  const classList = new Set();
  const el = {
    id,
    children,
    dataset: {},
    style: {},
    classList: {
      toggle(cls, force) {
        if (force === undefined) {
          if (classList.has(cls)) classList.delete(cls);
          else classList.add(cls);
        } else if (force) classList.add(cls);
        else classList.delete(cls);
      },
      contains(cls) { return classList.has(cls); },
    },
    append(...nodes) {
      for (const node of nodes) {
        if (typeof node === 'object' && node !== null) children.push(node);
      }
    },
    querySelectorAll(selector) {
      if (selector === 'label') return children.filter(c => c.tagName === 'LABEL');
      if (selector === 'input') return children.flatMap(c => c.tagName === 'INPUT' ? [c] : c.querySelectorAll('input'));
      return [];
    },
    setAttribute(k, v) { attrs[k] = String(v); },
    removeAttribute(k) { delete attrs[k]; },
    getAttribute(k) { return attrs[k]; },
    addEventListener() {},
  };
  return el;
}

function loadAppInit() {
  const source = fs.readFileSync(require.resolve('../../caisen/static/app.js'), 'utf8');
  const initEnd = source.indexOf('function escapeHtml(');
  const initSlice = source.slice(0, initEnd);
  const patternNameStart = source.indexOf('function patternName(');
  const patternNameEnd = source.indexOf('function stateLabel(');
  const patternNameSlice = source.slice(patternNameStart, patternNameEnd);

  const elements = {};
  const getEl = id => (elements[id] ||= createMockElement(id));
  const document = {
    getElementById: getEl,
    querySelectorAll: () => [],
    querySelector: () => null,
    createElement(tag) {
      const el = createMockElement();
      el.tagName = tag.toUpperCase();
      return el;
    },
  };
  const context = vm.createContext({
    document,
    window: { location: { search: '' }, scrollTo() {} },
    URLSearchParams,
    Intl,
    Date,
    isMainBottom: () => false,
    fetchJson: () => new Promise(() => {}),
  });
  vm.runInContext(initSlice + '\n' + patternNameSlice, context);
  return { elements, context };
}

test('market scan historyPatterns excludes merged triangle_top option while keeping bull_flag and triangle_bottom', () => {
  const { elements, context } = loadAppInit();
  const historyInputs = elements.historyPatterns.querySelectorAll('input').map(i => i.value);
  assert.equal(historyInputs.includes('triangle_top'), false);
  assert.equal(historyInputs.includes('bull_flag'), true);
  assert.equal(historyInputs.includes('triangle_bottom'), true);
  assert.equal(context.patternName({ pattern_type: 'triangle_top', direction: 'bullish' }), '收敛三角形');
});
