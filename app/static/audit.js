const labels = {normal: '正常', ad: '广告引流', abuse: '辱骂攻击', privacy: '隐私风险'}
const causes = {
  invalid_json: 'JSON 格式错误', invalid_fields: '字段不完整或多余', duplicate_field: '字段重复',
  invalid_label: '标签无效', invalid_confidence: '置信度无效', invalid_evidence: '证据无法回溯',
  missing_trigger: '证据缺少触发词', network_error: '连接失败', timeout: '响应超时',
  invalid_response: '响应格式错误'
}

// 服务器返回的是 Python 字符位置。按码点拆分，避免表情符号使后面的标记错位。
export function locate(record) {
  const {text, evidence, evidence_start: start, evidence_end: end} = record
  if (record.label === 'normal' || !evidence) return null
  const chars = Array.from(text)
  if (!Number.isInteger(start) || !Number.isInteger(end) || start < 0 || end <= start ||
      end > chars.length || chars.slice(start, end).join('') !== evidence) return null
  return [chars.slice(0, start).join(''), evidence, chars.slice(end).join('')]
}

function part(tag, style, text) {
  const element = document.createElement(tag)
  element.className = style
  element.textContent = text
  return element
}

export function auditCard(record) {
  const card = document.createElement('article')
  const allowed = record.label === 'normal'
  card.className = allowed ? 'review' : 'review blocked'
  const head = part('div', 'row', '')
  head.append(part('strong', 'verdict', allowed ? '已通过' : '已拦截'),
    part('b', '', labels[record.label]), part('time', 'right', record.created_at))
  const body = part('p', 'original', record.text)
  const span = locate(record)
  if (span) body.replaceChildren(span[0], part('mark', '', span[1]), span[2])
  const position = span ? '原文第 ' + (record.evidence_start + 1) + ' 至 ' + record.evidence_end + ' 字'
                        : '无法核对证据位置'
  const note = allowed ? '已发布至推荐流 · ' + record.item_id : '未发布 · ' + position
  const backend = record.backend === 'mock' ? '离线规则' : record.backend
  const score = Math.round(record.confidence * 1000) / 10 + '%'
  const meta = part('div', 'review-meta', '')
  for (const value of ['审核 #' + record.audit_id, backend, '置信度 ' + score, '重试 ' + record.retries + ' 次']) {
    meta.append(part('span', '', value))
  }
  card.append(head, body, part('p', 'decision', note), meta)
  if (record.fallback) {
    const why = causes[record.fallback_reason] || record.fallback_reason
    card.append(part('p', 'degraded', record.requested_backend + ' 审核异常（' + why + '），已降级到离线规则。'))
  }
  const details = document.createElement('details')
  details.append(part('summary', '', '查看审核 JSON'), part('pre', '', JSON.stringify(record, null, 2)))
  card.append(details)
  return card
}
