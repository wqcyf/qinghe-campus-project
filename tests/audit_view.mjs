// node --test tests/audit_view.mjs
import test from 'node:test'
import assert from 'node:assert/strict'
import {locate} from '../app/static/audit.js'

const record = {
  label: 'ad', text: '📚社团活动，加微信。加微信',
  evidence: '加微信', evidence_start: 6, evidence_end: 9
}

test('证据按码点而非 UTF-16 单元定位，重复内容只标记指定区间', () => {
  assert.deepEqual(locate(record), ['📚社团活动，', '加微信', '。加微信'])
  assert.deepEqual(locate({...record, evidence_start: 10, evidence_end: 13}),
    ['📚社团活动，加微信。', '加微信', ''])
})

test('正常内容、位置越界和引文不匹配时均不显示标记', () => {
  for (const diff of [{label: 'normal'}, {evidence_start: null}, {evidence_start: -1},
                     {evidence_end: 23}, {evidence: '手机号'}, {evidence_end: 8}]) {
    assert.equal(locate({...record, ...diff}), null)
  }
})
