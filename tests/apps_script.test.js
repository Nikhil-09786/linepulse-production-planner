// Node tests for the pure logic in apps_script/ShortageDetector.gs
// Run: node --test tests/
const test = require('node:test');
const assert = require('node:assert');
const gs = require('../apps_script/ShortageDetector.gs');

const inv = [
  { part: 'A', on_hand: 100, safety_stock: 20, lead_time_days: 2, order_qty: 50 },
  { part: 'B', on_hand: 1000, safety_stock: 50, lead_time_days: 3, order_qty: 500 },
];
const bom = [{ parent: 'X', child: 'A', qty: 1 }, { parent: 'X', child: 'B', qty: 2 }];
const mps = ['2026-01-02', '2026-01-03', '2026-01-05'].map(d => ({ date: d, line: 'VL1', shift: 'A', model: 'X', qty: 60 }));

test('stock-out inside lead time is RED', () => {
  const r = gs.computeShortages(inv, bom, mps, [], '2026-01-01', 10);
  const a = r.summary.find(s => s.part === 'A');
  assert.strictEqual(a.status, 'RED');           // 100 - 60 - 60 < 0 on day 2 (lead time 2)
  assert.strictEqual(a.stockout_date, '2026-01-03');
});

test('open PO arriving in time clears the alert', () => {
  const pos = [{ part: 'A', qty: 200, expected_date: '2026-01-02' }];
  const r = gs.computeShortages(inv, bom, mps, pos, '2026-01-01', 10);
  assert.strictEqual(r.summary.find(s => s.part === 'A').status, 'GREEN');
});

test('well-stocked part is GREEN and projection is correct', () => {
  const r = gs.computeShortages(inv, bom, mps, [], '2026-01-01', 10);
  assert.strictEqual(r.summary.find(s => s.part === 'B').status, 'GREEN');
  assert.deepStrictEqual(r.projection.B, [880, 760, 640]);
});
