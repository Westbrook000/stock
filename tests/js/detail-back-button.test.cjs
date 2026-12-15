const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const vm = require('node:vm');

function makeNode(id, extra = {}) {
  const attrs = {};
  const classList = new Set(extra.classes || []);
  return {
    id,
    dataset: extra.dataset || {},
    textContent: extra.textContent || '',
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
    setAttribute(k, v) { attrs[k] = String(v); },
    removeAttribute(k) { delete attrs[k]; },
    getAttribute(k) { return attrs[k]; },
    querySelectorAll() { return []; },
    append() {},
    click() {
      if (typeof this.onclick === 'function') this.onclick();
    },
    ...extra,
  };
}

test('detail panel has backToScanBtn and clicking it switches back to scan panel', () => {
  const html = fs.readFileSync(require.resolve('../../caisen/static/index.html'), 'utf8');
  assert.match(html, /id="backToScanBtn"/);

  const navScan = makeNode('nav-scan', { dataset: { panel: 'scan' }, textContent: '市场扫描', classes: ['active'] });
  const navDetail = makeNode('nav-detail', { dataset: { panel: 'detail' }, textContent: '形态详情' });
  const navBacktest = makeNode('nav-backtest', { dataset: { panel: 'daily-backtest' }, textContent: '日线策略回测' });
  const panelScan = makeNode('scan', { classes: ['panel', 'active'] });
  const panelDetail = makeNode('detail', { classes: ['panel'] });
  const panelBacktest = makeNode('daily-backtest', { classes: ['panel'] });
  const pageName = makeNode('pageName', { textContent: '市场扫描' });
  const backToScanBtn = makeNode('backToScanBtn');
  const workspaceDate = makeNode('workspaceDate');
  const historyPatterns = makeNode('historyPatterns');
  const scanPatternTypes = makeNode('scanPatternTypes');
  const scanBtn = makeNode('scanBtn');
  const researchSnapshotDate = makeNode('researchSnapshotDate');
  const health = makeNode('health');
  health.parentElement = makeNode('system-line');

  const elements = {
    pageName,
    backToScanBtn,
    workspaceDate,
    historyPatterns,
    scanPatternTypes,
    scanBtn,
    researchSnapshotDate,
    health,
  };

  const navItems = [navScan, navDetail, navBacktest];
  const panels = [panelScan, panelDetail, panelBacktest];

  const source = fs.readFileSync(require.resolve('../../caisen/static/app.js'), 'utf8');
  const initEnd = source.indexOf('function escapeHtml(');
  const initSlice = source.slice(0, initEnd);

  const document = {
    getElementById: id => (elements[id] ||= makeNode(id)),
    querySelectorAll(selector) {
      if (selector === 'nav [data-panel]') return navItems;
      if (selector === '.panel') return panels;
      return [];
    },
    querySelector(selector) {
      if (selector === '[data-panel=scan]' || selector === '[data-panel="scan"]') return navScan;
      if (selector === '[data-panel=detail]' || selector === '[data-panel="detail"]') return navDetail;
      return null;
    },
    createElement: tag => makeNode(tag),
  };

  const context = vm.createContext({
    document,
    window: { location: { search: '' }, scrollTo() {} },
    URLSearchParams,
    Intl,
    Date,
    fetchJson: () => new Promise(() => {}),
  });
  vm.runInContext(initSlice, context);

  navDetail.click();
  assert.equal(panelDetail.classList.contains('active'), true);
  assert.equal(panelScan.classList.contains('active'), false);
  assert.equal(pageName.textContent, '形态详情');

  backToScanBtn.click();
  assert.equal(panelScan.classList.contains('active'), true);
  assert.equal(panelDetail.classList.contains('active'), false);
  assert.equal(navScan.classList.contains('active'), true);
  assert.equal(navScan.getAttribute('aria-current'), 'page');
  assert.equal(navDetail.classList.contains('active'), false);
  assert.equal(pageName.textContent, '市场扫描');
});
