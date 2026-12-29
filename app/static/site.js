import {auditCard} from './audit.js'
import {feedCard} from './feed.js'

const $ = s => document.querySelector(s)
const $$ = s => document.querySelectorAll(s)
const names = {login: '登录', feed: '推荐流', publish: '发布动态', audit: '审核记录'}
let user = null, page, feedVersion = 0, auditVersion = 0
let records = [], model = 'itemknn', filter = 'all'
const storedUser = 'qinghe.user'

async function api(path, body) {
  let response
  try {
    response = await fetch('/api/' + path, body ? {
      method: 'POST', headers: {'Content-Type': 'application/json'}, body: JSON.stringify(body)
    } : {cache: 'no-store'})
  } catch {
    throw Error('连接失败，请确认服务已启动后重试。')
  }
  if (!response.ok) {
    const data = await response.json().catch(() => ({}))
    throw Error(typeof data.detail === 'string' ? data.detail : '服务异常，请稍后重试。')
  }
  return {data: await response.json(), cache: response.headers.get('X-Cache')}
}

function link(hash, label) {
  const a = document.createElement('a')
  a.href = '#' + hash
  a.textContent = label
  return a
}

function empty(message, action) {
  const box = document.createElement('div')
  box.className = 'panel empty'
  box.append(message)
  if (action) box.append(action)
  return box
}

function activate(selector, match) {
  for (const button of $$(selector + ' button')) {
    button.setAttribute('aria-pressed', match(button))
  }
}

function showPage() {
  const requested = location.hash.slice(1)
  page = !user ? 'login' : ['feed', 'publish', 'audit'].includes(requested) ? requested : 'feed'
  if (requested !== page) history.replaceState(null, '', '#' + page)
  document.title = names[page] + ' · 青禾校园'
  $('header').hidden = !user
  for (const el of $$('main > section')) el.hidden = el.id !== page
  for (const a of $$('nav a')) {
    if (a.hash === '#' + page) a.setAttribute('aria-current', 'page')
    else a.removeAttribute('aria-current')
  }
  window.scrollTo(0, 0)
  if (page === 'feed') loadFeed()
  if (page === 'audit') loadAudit()
  if (page === 'publish') {
    $('#service').textContent = ''
    api('stats').then(({data}) => {
      $('#service').textContent = data.llm_backend === 'mock' ? '离线规则审核' : data.llm_model
    }).catch(() => { $('#service').textContent = '审核服务暂不可用' })
  }
}

function selectUser() {
  const id = $('#uid').value.trim().toLowerCase()
  activate('.presets', b => b.dataset.id === id)
  $('#loginError').textContent = ''
}

async function login(id, restore = false) {
  const form = $('#signin')
  for (const el of form.elements) el.disabled = true
  try {
    const {data} = await api('login', {user_id: id})
    user = data
    sessionStorage.setItem(storedUser, id)
    $('#account').textContent = id
    $('#profile').textContent = data.dept + ' · 已读 ' + data.history + ' 条 · ' + data.friends + ' 位好友'
    if (!restore) history.replaceState(null, '', '#feed')
  } catch (error) {
    sessionStorage.removeItem(storedUser)
    $('#loginError').textContent = error.message
  } finally {
    for (const el of form.elements) el.disabled = false
    showPage()
  }
}
$('#uid').oninput = selectUser
for (const b of $$('.presets button')) {
  b.onclick = () => { $('#uid').value = b.dataset.id; selectUser() }
}
$('#signin').onsubmit = event => {
  event.preventDefault()
  login($('#uid').value.trim().toLowerCase())
}
$('#switch').onclick = () => {
  sessionStorage.removeItem(storedUser)
  user = null
  records = []
  model = 'itemknn'
  filter = 'all'
  $('#k').value = '10'
  $('#account').textContent = $('#profile').textContent = ''
  for (const el of $$('#recs, #records, #receipt, #auditStatus, #feedStatus')) el.replaceChildren()
  setDraft('')
  selectUser()
  history.replaceState(null, '', '#login')
  showPage()
  $('#uid').select()
}

async function loadFeed() {
  const version = ++feedVersion
  const params = new URLSearchParams({user_id: user.user_id, algorithm: model, k: $('#k').value})
  const feed = $('#recs'), status = $('#feedStatus')
  activate('#algorithms', b => b.dataset.model === model)
  feed.replaceChildren()
  status.textContent = '正在获取推荐…'
  try {
    const {data, cache} = await api('recommend?' + params)
    if (version !== feedVersion || page !== 'feed') return
    const mode = model === 'socialmf' ? '社交矩阵分解' : user.history ? '物品协同过滤' : '暂无阅读记录，按校园热度推荐'
    status.textContent = mode + ' · ' + data.length + ' 条未读' + (cache === 'HIT' ? ' · 缓存命中' : '')
    if (data.length) feed.replaceChildren(...data.map(feedCard))
    else feed.append(empty('你已经读完了全部内容，等同学们发新动态吧。', link('publish', '我也来发一条')))
  } catch (error) {
    if (version === feedVersion && page === 'feed') status.textContent = error.message
  }
}
for (const b of $$('#algorithms button')) b.onclick = () => { model = b.dataset.model; loadFeed() }
$('#k').onchange = $('#refresh').onclick = loadFeed

function count() {
  const n = Array.from($('#txt').value.trim()).length
  $('#counter').textContent = n + ' / 500 字'
  $('#counter').classList.toggle('warning', n > 500)
  $('#postError').textContent = ''
  $('#receipt').replaceChildren()
  return n
}
function setDraft(value) {
  $('#txt').value = value
  count()
}
$('#txt').oninput = count
$('#clear').onclick = () => { setDraft(''); $('#txt').focus() }
for (const b of $$('[data-sample]')) {
  b.onclick = () => { setDraft(b.dataset.sample); $('#txt').focus() }
}
$('#composer').onsubmit = async event => {
  event.preventDefault()
  const n = count()
  if (n < 4 || n > 500) {
    $('#postError').textContent = '请填写 4 至 500 个字符，首尾空白不计入字数。'
    $('#txt').focus()
    return
  }
  const form = $('#composer'), receipt = $('#receipt')
  const author = user
  for (const el of form.elements) el.disabled = true
  receipt.textContent = '正在审核，请稍候…'
  try {
    const {data} = await api('publish', {user_id: author.user_id, text: $('#txt').value})
    if (user !== author) return
    const {audit, published, ...record} = data
    if (published) setDraft('')
    filter = 'all'
    receipt.replaceChildren(auditCard({...record, user_id: author.user_id, ...audit}),
      link('audit', '查看审核记录'), link('feed', '返回推荐流'))
    if (page === 'audit') loadAudit()
    if (page === 'publish') receipt.scrollIntoView({block: 'nearest'})
  } catch (error) {
    if (user === author) {
      receipt.replaceChildren()
      $('#postError').textContent = error.message
    }
  } finally {
    for (const el of form.elements) el.disabled = false
  }
}

function renderAudit() {
  activate('#filters', b => b.dataset.filter === filter)
  const visible = records.filter(row => filter === 'all' || (filter === 'pass') === (row.label === 'normal'))
  $('#auditStatus').textContent = user.user_id + ' · 共 ' + visible.length + ' 条'
  const box = $('#records')
  if (visible.length) box.replaceChildren(...visible.map(auditCard))
  else if (records.length) box.replaceChildren(empty('没有符合筛选条件的记录。'))
  else box.replaceChildren(empty('还没有审核记录。', link('publish', '发布第一条动态')))
}
async function loadAudit() {
  const version = ++auditVersion
  records = []
  activate('#filters', b => b.dataset.filter === filter)
  $('#records').replaceChildren()
  $('#auditStatus').textContent = '正在读取审核记录…'
  try {
    const {data} = await api('audit?limit=100&user_id=' + encodeURIComponent(user.user_id))
    if (version !== auditVersion || page !== 'audit') return
    records = data.reverse()
    renderAudit()
  } catch (error) {
    if (version === auditVersion && page === 'audit') $('#auditStatus').textContent = error.message
  }
}
for (const b of $$('#filters button')) b.onclick = () => { filter = b.dataset.filter; renderAudit() }
$('#reloadAudit').onclick = loadAudit

window.onhashchange = showPage
selectUser()
count()
const previous = sessionStorage.getItem(storedUser)
if (previous) {
  $('#uid').value = previous
  selectUser()
  login(previous, true)
} else showPage()
