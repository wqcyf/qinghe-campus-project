// 项目根目录运行 node --test tests/web_flow.cjs。需要 playwright-core 和本机 Chrome。
// 可用 PYTHON、CHROME_PATH 指定解释器与浏览器。测试不访问已启动的演示服务。
const assert = require('node:assert/strict')
const {spawn} = require('node:child_process')
const {existsSync} = require('node:fs')
const path = require('node:path')
const test = require('node:test')
const {chromium} = require('playwright-core')

const root = path.resolve(__dirname, '..')
const venv = path.join(root, '.venv', process.platform === 'win32' ? 'Scripts/python.exe' : 'bin/python')
const python = process.env.PYTHON || (existsSync(venv) ? venv : 'python')
const chrome = process.env.CHROME_PATH || (process.platform === 'darwin'
  ? '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome' : null)

async function startServer(t) {
  // 让系统分配端口，等待实际启动日志。每个窗口尺寸从空的审核记录和推荐缓存开始。
  const child = spawn(python, ['-B', '-m', 'uvicorn', 'app.main:app', '--host', '127.0.0.1',
    '--port', '0', '--workers', '1', '--no-access-log', '--no-use-colors'], {
    cwd: root, env: {...process.env, LLM_BACKEND: 'mock', REC_OPTIMIZED: '1'}
  })
  const closed = new Promise(resolve => child.once('close', resolve))
  t.after(async () => {
    if (child.exitCode === null && child.signalCode === null) child.kill()
    await closed
  })
  let output = '', timer
  return new Promise((resolve, reject) => {
    child.once('error', reject)
    child.once('exit', () => reject(Error('启动失败\n' + output)))
    timer = setTimeout(() => reject(Error('服务未就绪\n' + output)), 60000)
    child.stderr.on('data', chunk => {
      output += chunk
      const match = output.match(/Uvicorn running on (http:\/\/127\.0\.0\.1:\d+)/)
      if (match) resolve(match[1])
    })
  }).finally(() => clearTimeout(timer))
}

for (const width of [1300, 390]) {
  test('四页离线验收，窗口宽度 ' + width, async t => {
    const origin = await startServer(t)
    const browser = await chromium.launch(chrome ? {executablePath: chrome} : {channel: 'chrome'})
    t.after(() => browser.close())
    const page = await browser.newPage({viewport: {width, height: 820}})
    page.setDefaultTimeout(8000)
    const errors = []
    page.on('pageerror', err => errors.push(err.message))
    await page.route('**/*', route => {
      if (new URL(route.request().url()).origin === origin) return route.continue()
      errors.push('页面请求了站外地址')
      return route.abort()
    })
    const click = selector => page.locator(selector).click()
    const wait = selector => page.locator(selector).waitFor({state: 'visible'})
    const text = selector => page.locator(selector).innerText()
    async function layout(id) {
      await wait('#' + id)
      assert.equal(new URL(page.url()).hash, '#' + id)
      assert.equal(await page.locator('main > section:visible').count(), 1)
      assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), width, id + ' 横向溢出')
    }
    async function login(id) {
      await page.fill('#uid', id)
      await click('#signin .primary')
      await wait('#recs > :first-child')
      assert.equal(await text('#account'), id)
    }

    await page.goto(origin)
    await layout('login')
    await page.fill('#uid', 'u0000')
    await click('#signin .primary')
    await wait('#loginError:not(:empty)')
    await login('u0001')
    assert.match(await text('#recs'), /读完/)
    await click('#switch')
    await login('u0320')
    assert.match(await text('#recs'), /校园热度/)
    await click('#switch')
    await login('u0100')
    const first = '.story:first-child'
    await click(first + ' summary')
    assert.match(await text(first), /相似度 0\.\d+/)
    await layout('feed')
    await click('#refresh')
    await wait('#feedStatus:has-text("缓存命中")')
    await click('[data-model=socialmf]')
    await wait(first + ' .score:has-text("SocialMF")')
    await click(first + ' summary')
    const score = (await text(first + ' .score')).match(/-?\d+\.\d+/)[0]
    assert.ok((await text(first + ' details')).includes('按原始精度相加 · ' + score))
    await layout('feed')
    for (const k of [5, 20]) {
      await page.selectOption('#k', String(k))
      await wait('#recs .story:nth-child(' + k + ')')
      assert.equal(await page.locator('.story').count(), k)
    }

    await click('nav a[href="#publish"]')
    await click('#composer .primary')
    await wait('#postError:not(:empty)')
    const ad = '📚图书馆资料免费领，加微信。<b>示例</b>'
    await page.fill('#txt', ad)
    await click('#composer .primary')
    assert.equal(await text('#receipt mark'), '加微信')
    assert.equal(await text('#receipt .original'), ad)
    assert.equal(await page.locator('#receipt .original b').count(), 0)
    await layout('publish')
    await click('[data-sample^=明天]')
    const invitation = await page.inputValue('#txt')
    await click('#composer .primary')
    await wait('#receipt .review:not(.blocked)')
    assert.match(await text('#receipt'), /i0061/)
    assert.equal(await page.inputValue('#txt'), '')

    await click('#receipt a[href="#audit"]')
    assert.equal(await text('#records mark'), '加微信')
    assert.equal(await page.locator('#records article').count(), 2)
    await click('[data-filter=block]')
    assert.equal(await text('#records .original'), ad)
    await click('#records summary')
    const audit = JSON.parse(await text('#records pre'))
    assert.equal(audit.backend, 'mock')
    assert.equal(audit.label, 'ad')
    assert.equal(Array.from(ad).slice(audit.evidence_start, audit.evidence_end).join(''), '加微信')
    await layout('audit')
    await click('[data-filter=pass]')
    assert.equal(await text('#records .original'), invitation)
    await click('nav a[href="#feed"]')
    await wait(first)
    assert.ok(!(await text('#recs')).includes(invitation))
    await click('#switch')
    await login('u0101')
    assert.equal(await text(first + ' h2'), invitation)
    assert.doesNotMatch(await text('#recs'), /加微信/)
    await click('nav a[href="#audit"]')
    await wait('#records .empty')
    await page.reload()
    await wait('#records .empty')
    assert.equal(await text('#account'), 'u0101')
    assert.deepEqual(errors, [])
    t.diagnostic('Chrome ' + browser.version() + '，' + width + ' × 820')
  })
}
