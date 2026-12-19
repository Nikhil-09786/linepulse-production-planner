/**
 * LinePulse - Material Shortage Detector for Google Sheets (Google Apps Script)
 * ---------------------------------------------------------------------------
 * A lightweight version of the MRP shortage check that runs directly in a
 * Google Sheet, for shop floors where planners work in Sheets rather than Python.
 *
 * Required tabs (import the CSVs in apps_script/templates/):
 *   Inventory : part | description | on_hand | safety_stock | lead_time_days | order_qty
 *   BOM       : parent | child | qty
 *   MPS       : date | line | shift | model | qty        (vehicles AND battery-line builds)
 *   OpenPOs   : po_id | part | qty | supplier | order_date | expected_date
 * Optional:
 *   Settings  : key | value      (e.g. alert_email | you@company.com)
 *
 * Output tabs (created automatically):
 *   Shortages  - one row per part with status (RED / AMBER / GREEN), stock-out date and action
 *   Projection - projected on-hand per part per day
 *
 * Status rules (same as the Python app):
 *   RED   - projected stock goes negative before a new order could arrive (within lead time) -> expedite
 *   AMBER - projected stock drops below safety stock within lead time, or a stock-out later in the horizon
 *   GREEN - covered
 *
 * Setup: Extensions > Apps Script > paste this file > Save > reload the sheet.
 * A "LinePulse" menu appears. "Install daily 6 AM check" e-mails RED/AMBER parts every morning.
 */

var HORIZON_DAYS = 10;

/* ------------------------------------------------------------------ */
/* Menu                                                               */
/* ------------------------------------------------------------------ */
function onOpen() {
  SpreadsheetApp.getUi()
    .createMenu('LinePulse')
    .addItem('Run shortage check', 'runShortageCheck')
    .addItem('Run check + e-mail alert', 'runAndAlert')
    .addSeparator()
    .addItem('Install daily 6 AM check', 'installDailyTrigger')
    .addItem('Remove daily check', 'removeTriggers')
    .addToUi();
}

/* ------------------------------------------------------------------ */
/* Pure logic (no Sheets calls) - easy to test                        */
/* ------------------------------------------------------------------ */

/** Convert a sheet range (header row + rows) into an array of objects. */
function toObjects(values) {
  var head = values[0].map(function (h) { return String(h).trim(); });
  return values.slice(1).filter(function (r) { return r.join('') !== ''; }).map(function (r) {
    var o = {};
    head.forEach(function (h, i) { o[h] = r[i]; });
    return o;
  });
}

function dayKey(d) {
  if (typeof d === 'string' && /^\d{4}-\d{2}-\d{2}/.test(d)) return d.slice(0, 10);
  var x = (d instanceof Date) ? d : new Date(d);
  return x.getFullYear() + '-' + ('0' + (x.getMonth() + 1)).slice(-2) + '-' + ('0' + x.getDate()).slice(-2);
}

/**
 * Core MRP check.
 * @param {Object[]} inventory, bom, mps, openPos  rows as objects
 * @param {string} todayKey  'YYYY-MM-DD' - planning starts the day after
 * @return {{summary: Object[], days: string[], projection: Object}}
 */
function computeShortages(inventory, bom, mps, openPos, todayKey, horizon) {
  horizon = horizon || HORIZON_DAYS;

  // planning days = next `horizon` distinct MPS dates after today
  var days = [];
  mps.forEach(function (r) {
    var k = dayKey(r.date);
    if (k > todayKey && days.indexOf(k) < 0) days.push(k);
  });
  days.sort();
  days = days.slice(0, horizon);

  // BOM lookup: parent -> [{child, qty}]
  var children = {};
  bom.forEach(function (b) {
    (children[b.parent] = children[b.parent] || []).push({ child: b.child, qty: Number(b.qty) });
  });

  // gross requirements: each MPS row explodes one level
  // (vehicle rows -> vehicle parts + packs; battery-line rows -> cells, BMS, ...)
  var gross = {};
  mps.forEach(function (r) {
    var k = dayKey(r.date);
    if (days.indexOf(k) < 0) return;
    (children[r.model] || []).forEach(function (c) {
      gross[c.child] = gross[c.child] || {};
      gross[c.child][k] = (gross[c.child][k] || 0) + Number(r.qty) * c.qty;
    });
  });

  // scheduled receipts from open POs (overdue POs counted on day 1)
  var receipts = {};
  openPos.forEach(function (po) {
    var k = dayKey(po.expected_date);
    if (k <= todayKey) k = days[0];
    if (days.indexOf(k) < 0) return;
    receipts[po.part] = receipts[po.part] || {};
    receipts[po.part][k] = (receipts[po.part][k] || 0) + Number(po.qty);
  });

  // battery packs built on the battery line count as receipts of packs
  mps.forEach(function (r) {
    var k = dayKey(r.date);
    if (String(r.line) === 'BL1' && days.indexOf(k) >= 0) {
      receipts[r.model] = receipts[r.model] || {};
      receipts[r.model][k] = (receipts[r.model][k] || 0) + Number(r.qty);
    }
  });

  var summary = [], projection = {};
  inventory.forEach(function (it) {
    var part = it.part, oh = Number(it.on_hand), ss = Number(it.safety_stock) || 0;
    var lt = Math.max(1, Math.ceil(Number(it.lead_time_days) || 1));
    var proj = [], stockout = null, belowSsInLt = false, totalNeed = 0;
    days.forEach(function (k, i) {
      var g = (gross[part] && gross[part][k]) || 0;
      var rc = (receipts[part] && receipts[part][k]) || 0;
      totalNeed += g;
      oh = oh + rc - g;
      proj.push(oh);
      if (oh < 0 && stockout === null) stockout = { day: k, idx: i };
      if (i < lt && oh < ss) belowSsInLt = true;
    });
    projection[part] = proj;
    var avgNeed = totalNeed / Math.max(days.length, 1);
    var status = 'GREEN', action = 'OK';
    if (stockout && stockout.idx < lt) {
      status = 'RED';
      action = 'EXPEDITE: short ' + Math.round(-Math.min.apply(null, proj)) + ' on ' + stockout.day;
    } else if (stockout || belowSsInLt) {
      status = 'AMBER';
      var need = Math.max(0, ss - Math.min.apply(null, proj));
      var oq = Number(it.order_qty) || need;
      var qty = oq > 0 ? Math.ceil(need / oq) * oq : need;
      action = stockout ? ('Release PO for ' + qty + ' now - stock-out on ' + stockout.day)
                        : ('Below safety stock within lead time - order ' + qty);
    }
    summary.push({
      part: part, description: it.description || '', status: status,
      on_hand: Number(it.on_hand), avg_daily_need: Math.round(avgNeed),
      days_of_cover: avgNeed > 0 ? Math.round(Number(it.on_hand) / avgNeed * 10) / 10 : '',
      stockout_date: stockout ? stockout.day : '', min_projected: Math.round(Math.min.apply(null, proj)),
      action: action
    });
  });

  var rank = { RED: 0, AMBER: 1, GREEN: 2 };
  summary.sort(function (a, b) {
    return (rank[a.status] - rank[b.status]) || ((a.days_of_cover || 999) - (b.days_of_cover || 999));
  });
  return { summary: summary, days: days, projection: projection };
}

/* ------------------------------------------------------------------ */
/* Sheets I/O                                                         */
/* ------------------------------------------------------------------ */
function readTab(ss, name) {
  var sh = ss.getSheetByName(name);
  if (!sh) throw new Error('Missing tab: ' + name);
  return toObjects(sh.getDataRange().getValues());
}

function getSetting(ss, key, fallback) {
  var sh = ss.getSheetByName('Settings');
  if (!sh) return fallback;
  var rows = sh.getDataRange().getValues();
  for (var i = 0; i < rows.length; i++) if (String(rows[i][0]) === key) return rows[i][1];
  return fallback;
}

function runShortageCheck() {
  var ss = SpreadsheetApp.getActiveSpreadsheet();
  var today = getSetting(ss, 'today', null);
  var todayKey = today ? dayKey(today) : dayKey(new Date());
  var res = computeShortages(readTab(ss, 'Inventory'), readTab(ss, 'BOM'), readTab(ss, 'MPS'),
                             readTab(ss, 'OpenPOs'), todayKey, Number(getSetting(ss, 'horizon_days', HORIZON_DAYS)));

  // Shortages tab
  var out = ss.getSheetByName('Shortages') || ss.insertSheet('Shortages');
  out.clear();
  var cols = ['status', 'part', 'description', 'on_hand', 'avg_daily_need', 'days_of_cover', 'stockout_date', 'min_projected', 'action'];
  var rows = [cols].concat(res.summary.map(function (r) { return cols.map(function (c) { return r[c]; }); }));
  out.getRange(1, 1, rows.length, cols.length).setValues(rows);
  out.getRange(1, 1, 1, cols.length).setFontWeight('bold').setBackground('#1f2a37').setFontColor('#ffffff');
  var colors = { RED: '#d9534f', AMBER: '#e8a33d', GREEN: '#1f9e74' };
  res.summary.forEach(function (r, i) {
    out.getRange(i + 2, 1).setBackground(colors[r.status]).setFontColor('#ffffff').setFontWeight('bold');
  });
  out.setFrozenRows(1);
  out.autoResizeColumns(1, cols.length);
  out.getRange(rows.length + 2, 1).setValue('Last run: ' + new Date() + ' | planning from ' + todayKey);

  // Projection tab
  var pj = ss.getSheetByName('Projection') || ss.insertSheet('Projection');
  pj.clear();
  var grid = [['part'].concat(res.days)];
  Object.keys(res.projection).forEach(function (p) { grid.push([p].concat(res.projection[p].map(Math.round))); });
  pj.getRange(1, 1, grid.length, grid[0].length).setValues(grid);
  pj.getRange(1, 1, 1, grid[0].length).setFontWeight('bold');
  var rule = SpreadsheetApp.newConditionalFormatRule().whenNumberLessThan(0).setBackground('#f4c7c3')
    .setRanges([pj.getRange(2, 2, grid.length - 1, grid[0].length - 1)]).build();
  pj.setConditionalFormatRules([rule]);
  pj.setFrozenRows(1);
  return res;
}

function runAndAlert() {
  var ss = SpreadsheetApp.getActiveSpreadsheet();
  var res = runShortageCheck();
  var bad = res.summary.filter(function (r) { return r.status !== 'GREEN'; });
  if (!bad.length) return;
  var to = getSetting(ss, 'alert_email', Session.getActiveUser().getEmail());
  var body = bad.map(function (r) {
    return (r.status === 'RED' ? '[RED] ' : '[AMBER] ') + r.part + ' - ' + r.action + ' (cover ' + r.days_of_cover + ' d)';
  }).join('\n');
  MailApp.sendEmail(to, 'LinePulse: ' + bad.length + ' material alert(s)',
                    body + '\n\nSheet: ' + ss.getUrl());
}

function installDailyTrigger() {
  removeTriggers();
  ScriptApp.newTrigger('runAndAlert').timeBased().atHour(6).everyDays(1).create();
  SpreadsheetApp.getUi().alert('Daily 6 AM shortage check installed.');
}

function removeTriggers() {
  ScriptApp.getProjectTriggers().forEach(function (t) {
    if (t.getHandlerFunction() === 'runAndAlert') ScriptApp.deleteTrigger(t);
  });
}

/* Allow Node.js tests to import the pure functions (ignored by Apps Script). */
if (typeof module !== 'undefined') {
  module.exports = { computeShortages: computeShortages, toObjects: toObjects, dayKey: dayKey };
}
