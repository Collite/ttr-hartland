import { test } from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync, readdirSync } from 'node:fs';
import { execFileSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const root = new URL('../../../', import.meta.url);
const read = path => readFileSync(new URL(path, root), 'utf8');
const inventory = read('data/inventory.yaml').split(/^tables:$/m)[1].split(/^views:$/m)[0];
const tables = [...inventory.matchAll(/^  - name: (\w+)/gm)].map(m => m[1]);
const excluded = new Set([
  'cost_pool', 'cost_allocation', 'pos_pilot_assignment', 'pos_placement_decision',
  'return_request_hdr', 'return_receipt', 'credit_note', 'refund_payment', 'replacement_shipment',
]);
const sourceOnly = new Set([
  'area_okres', 'seasonal_exclusion', 'standard_price', 'channel_price', 'sales_order_line',
  'sales_order_line_discount', 'return_request_line', 'invoice_line', 'payment_allocation',
  'asset_register', 'purchase_order_line', 'goods_receipt_line', 'stock_movement',
  'pos_handout', 'campaign_cost', 'document_golden', 'shop_receipt_line',
]);
const direct = [...tables.filter(t => !excluded.has(t)), 'return_request'].sort();
const files = readdirSync(new URL('model/er/', root)).filter(f => f.endsWith('.ttrm'));
const entities = files.flatMap(file =>
  [...read('model/er/' + file).matchAll(/^def entity (\w+) \{([\s\S]*?)^\}/gm)]);
const bindings = read('model/binding/er2db.ttrm');

test('Direct entities cover the selected inventory and the return request view exactly once', () => {
  assert.equal(tables.length, 102);
  assert.equal(direct.length, 94);
  const owners = [...bindings.matchAll(/^def er2db_entity .*entity: er\.entity\.(\w+).*\{ (table|view): db\.hartland\.(\w+)/gm)];
  assert.deepEqual(owners.map(m => m[1]).sort(), direct);
  for (const [, name, kind, target] of owners) {
    assert.equal(target, name);
    assert.equal(kind, name === 'return_request' ? 'view' : 'table');
  }
  assert.deepEqual(entities.filter(m => direct.includes(m[1])).map(m => m[1]).sort(), direct);
  const attrs = entities.filter(m => direct.includes(m[1])).flatMap(([, name, body]) =>
    [...body.matchAll(/def attribute (\w+)/g)].map(m => name + '.' + m[1]));
  const mapped = [...bindings.matchAll(/^def er2db_attribute .*attribute: er\.entity\.(\w+\.\w+)/gm)];
  assert.equal(attrs.length, 739);
  assert.deepEqual(mapped.map(m => m[1]).sort(), attrs.sort());
});

test('Direct entities describe each row in Czech and hide source-only labels', () => {
  for (const [, name, body] of entities) {
    if (!direct.includes(name)) continue;
    assert.match(body, /^    description: "[^"\n]*[áčďéěíňóřšťúůýž]/im, name);
    if (sourceOnly.has(name)) {
      assert.doesNotMatch(body, /^    (displayLabel|labelPlural|label):/m, name);
    } else {
      assert.match(body, /^    displayLabel: \{ cs: "[^"\n]+" \}/m, name);
    }
  }
  assert.equal(direct.filter(name => !sourceOnly.has(name)).length, 77);
  assert.match(read('model/er/marketing.ttrm'), /evidovanou částku kampaně podle měsíce a média\. Rozpočet/);
});

test('Direct FK names match the physical inventory minus the exact boundary', () => {
  const fks = [...read('model/db/fks.ttrm').matchAll(/^def fk (\w+)\s*\{([^}]+)\}/gm)];
  const omitted = fks.filter(([, name, body]) => name === 'document_golden_document_id_fkey'
    || [...body.matchAll(/db\.hartland\.(\w+)\./g)].some(m => excluded.has(m[1])));
  assert.equal(fks.length, 216);
  assert.deepEqual(omitted.map(m => m[1]).sort(), [
    'cost_allocation_pool_id_fkey',
    'cost_allocation_sales_order_line_id_fkey',
    'cost_pool_reverses_pool_id_fkey',
    'credit_note_cn_customer_sk_fkey',
    'credit_note_cn_line_id_fkey',
    'document_golden_document_id_fkey',
    'pos_pilot_assignment_customer_id_fkey',
    'pos_pilot_assignment_region_id_fkey',
    'pos_placement_decision_customer_id_fkey',
    'pos_placement_decision_delivery_point_id_fkey',
    'pos_placement_decision_forecast_material_id_fkey',
    'pos_placement_decision_loan_id_fkey',
    'pos_placement_decision_manager_id_fkey',
    'pos_placement_decision_region_id_fkey',
    'refund_payment_rp_credit_note_id_fkey',
    'replacement_shipment_rs_item_sk_fkey',
    'replacement_shipment_rs_line_id_fkey',
    'return_receipt_rc_item_sk_fkey',
    'return_receipt_rc_line_id_fkey',
    'return_request_hdr_document_id_fkey',
    'return_request_hdr_rr_customer_sk_fkey',
    'return_request_hdr_rr_order_number_fkey',
    'return_request_line_rl_request_number_fkey',
  ]);
  const links = [...read('model/er/relations.ttrm').matchAll(/fk: db\.hartland\.(\w+)/g)];
  assert.equal(links.length, 193);
  assert.deepEqual(links.map(m => m[1]).sort(), fks.filter(m => !omitted.includes(m)).map(m => m[1]).sort());
  execFileSync('python3', ['-B', '-m', 'unittest', 'discover', '-s', 'scripts/tests', '-p', 'test_gen_relations.py'],
    { cwd: fileURLToPath(root) });
});
