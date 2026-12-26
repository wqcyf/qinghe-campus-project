import {catalog} from './catalog.js'

const icons = {'课程资料': 'book', '社团活动': 'flag', '二手交易': 'bag',
  '失物招领': 'find', '讲座信息': 'mic', '校园动态': 'pen'}
const methods = {
  itemknn: 'ItemKNN', socialmf: 'SocialMF', recent: '新帖曝光',
  popularity: '校园热度', unread: '未读补充'
}

function text(tag, value, style = '') {
  const n = document.createElement(tag)
  n.className = style
  n.textContent = value
  return n
}

function icon(id) {
  const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg')
  const use = document.createElementNS(svg.namespaceURI, 'use')
  use.setAttribute('href', '#' + id)
  svg.setAttribute('aria-hidden', 'true')
  svg.append(use)
  return svg
}

function explain(row) {
  const details = document.createElement('details')
  const summary = text('summary', '推荐依据')
  summary.append(text('span', row.reason))
  details.append(summary)
  const line = value => details.append(text('p', value))
  const first = row.evidence[0]
  if (row.algorithm === 'itemknn') {
    line('从实际计分的已读内容中，列出相似度最高的两项（不足两项时按实际数量展示）。')
    for (const src of row.evidence) {
      const name = catalog[src.item_id]?.[0] || src.title
      line(src.item_id + ' · ' + src.title + '《' + name + '》 · 相似度 ' + src.similarity.toFixed(4))
    }
  } else if (row.algorithm === 'socialmf') {
    line(first.friends + ' 位好友中有 ' + first.friends_read + ' 位读过这条内容。好友关系用于训练，分数取自两个向量的内积。')
    line('贡献最大的第 ' + first.dimension + ' 维 · ' + first.user_value.toFixed(5) + ' × ' +
      first.item_value.toFixed(5) + ' ≈ ' + first.products[first.dimension - 1].toFixed(5))
    line('各维乘积 · ' + first.products.map(x => x.toFixed(5)).join('，'))
    line('按原始精度相加 · ' + first.products.reduce((a,b) => a + b, 0).toFixed(4))
  } else if (row.algorithm === 'recent') {
    line(first.published_at + ' 由 ' + first.owner_id + ' 发布。每有一条新动态通过审核，此帖的曝光分减半。')
  } else if (row.algorithm === 'popularity') {
    line('没有历史交互，按基础数据中参与互动的人数排序。这条内容有 ' + first.count + ' 人互动。')
  } else {
    line('在 ' + first.count + ' 条历史中没有找到参与计分的相似项。')
  }
  if (row.algorithm !== 'recent') line('原始条目 · ' + row.item_id + ' · ' + row.title + ' · 发布者 ' + row.owner_id)
  return details
}

export function feedCard(row) {
  const article = document.createElement('article')
  article.className = 'story'
  const type = icons[row.category] || 'pen'
  const head = text('div', '', 'row')
  const chip = text('span', row.category, 'category ' + type)
  chip.prepend(icon(type))
  head.append(chip, text('small', row.item_id), text('small', row.owner_id, 'right'))
  const [title, intro] = row.algorithm === 'recent' ? [row.title] : (catalog[row.item_id] || [row.title])
  article.append(head, text('h2', title))
  if (intro) article.append(text('p', intro, 'intro'))
  const metric = row.algorithm === 'popularity' ? row.score + ' 人互动' : row.score.toFixed(4) + ' 分'
  const score = text('div', methods[row.algorithm] + ' · ' + metric, 'score')
  article.append(score, explain(row))
  return article
}
