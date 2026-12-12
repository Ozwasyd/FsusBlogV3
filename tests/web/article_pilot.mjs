import assert from 'node:assert/strict'
import { mkdir, readFile, writeFile } from 'node:fs/promises'
import { createRequire } from 'node:module'
import { join } from 'node:path'

const requireFromWeb = createRequire(new URL('../../web/package.json', import.meta.url))
const { chromium, expect } = requireFromWeb('@playwright/test')
const job = JSON.parse(process.env.FSUS_ARTICLE_PILOT_JOB)
const browser = await chromium.launch({
  executablePath: process.env.FSUS_BROWSER_EXECUTABLE || undefined,
  args: ['--no-sandbox', '--disable-dev-shm-usage'],
})
const pilot = job.variant === 'pilot'
const url = `${job.origin}/article/${job.article}`
const rootComment = '#comment-321'
const pageTwo = '#comment-300'
const commentLink = '#comment-400'
const chromePaths = ['/api/binary/system/seo', '/api/binary/system/compliance']
const authorityPath = '/api/v2/identity/refresh/authority.aeds'
const sessionPath = '/api/v2/identity/session.aeds'
const refreshStatus = '/api/v2/identity/refresh/status.aeds'
const passkeyAvailabilityPath = '/api/v2/identity/passkey/availability.aeds'
const passkeyAvailabilityHeader = 'x-fsus-site-passkey-available'
const authorityPaths = [authorityPath, sessionPath, refreshStatus, '/api/v2/identity/refresh/rotate.aeds']
const legacyGuest = [sessionPath, sessionPath, refreshStatus]
const refreshLock = 'fsusblog-v2-site-refresh'
const manifest = pilot && JSON.parse(await readFile(join(job.dist, 'sfc/public-article/manifest.json'), 'utf8'))
const editorRequest = request => pilot && new URL(request.url()).pathname === '/' + manifest.deferred.script
const quadrants = [
  ['desktop-light', { width: 1280, height: 800 }, 'light', false],
  ['desktop-dark', { width: 1280, height: 800 }, 'dark', false],
  ['mobile-light', { width: 390, height: 844 }, 'light', true],
  ['mobile-dark', { width: 390, height: 844 }, 'dark', true],
]
const rows = []

async function context(viewport, colorScheme, mobile, signedIn = false) {
  const ctx = await browser.newContext({ viewport, colorScheme, isMobile: mobile, hasTouch: mobile, locale: 'zh-CN' })
  if (signedIn) await ctx.addCookies(job.cookies.map(([name, value]) => ({ name, value, url: job.origin, httpOnly: true })))
  await ctx.addInitScript(speculationCapable => {
    Object.defineProperty(navigator, 'connection', { value: { saveData: !speculationCapable, downlink: 4 } })
    window.articleLcp = 0
    new PerformanceObserver(list => {
      for (const entry of list.getEntries()) window.articleLcp = entry.startTime
    }).observe({ type: 'largest-contentful-paint', buffered: true })
  }, Boolean(job.readOnlyArticle || job.prewarmOff))
  return ctx
}

function observe(page) {
  const urls = []
  const errors = []
  page.on('request', request => urls.push(request.url()))
  page.on('pageerror', error => errors.push(error.message))
  return { urls, errors }
}

async function initial(page, path = '', content = rootComment) {
  const response = await page.goto(url + path)
  assert.equal(response.status(), 200)
  const html = await response.text()
  if (pilot) {
    assert.ok(html.includes('/' + manifest.enhancement), 'expected admitted SFC reading entry')
    assert.ok(!html.includes('modulepreload'), 'article HTML includes unconditional modulepreload')
    assert.ok(!html.includes('vue-vendor'), 'article HTML references Vue vendor')
  }
  await expect(page.locator('h1')).toHaveText(job.title)
  await expect(page.locator(content)).toBeVisible()
  await expect(page.locator('.public-initial-brand')).toHaveAccessibleName(/\S/)
}

function noVue(urls) {
  if (!pilot) return
  const js = urls.map(name => new URL(name).pathname).filter(path => /\.(?:m?js)$/.test(path))
  assert.deepEqual([...new Set(js)], ['/' + manifest.enhancement])
}

function articleDetailRequests(trace, article = job.article) {
  const path = `/api/binary/article/${article}.aeds`
  return trace.urls.filter(href => new URL(href).pathname === path).length
}

function neighborQueries(trace, article = job.article) {
  const path = `/api/binary/article/${article}/related.aeds`
  return trace.urls.map(href => new URL(href)).filter(url => url.pathname === path).map(url => [...url.searchParams])
}

function verifyCompactNeighborRequest(trace) {
  assert.deepEqual(neighborQueries(trace),
    [[['publication', job.metadata.publication], ['neighbors', '1']]], 'reader did not make exactly one compact request')
}

async function verifyNeighbors(page) {
  const nav = page.getByRole('navigation', { name: '相关文章', exact: true })
  await expect(nav.getByRole('link')).toHaveCount(2)
  for (const [side, rel, label] of [['previous', 'prev', '上一篇'], ['next', 'next', '下一篇']]) {
    const [id, title] = job.neighbors[side]
    const link = nav.getByRole('link', { name: `${label} · ${title}`, exact: true })
    await expect(link).toBeVisible()
    await expect(link).toContainText(label)
    await expect(link).toHaveAttribute('href', `/article/${id}`)
    await expect(link).toHaveAttribute('rel', rel)
  }
}

function chromeRequests(trace) {
  return trace.urls.map(href => new URL(href).pathname).filter(path => chromePaths.includes(path)).sort()
}

function verifyAuthorityRequests(trace, expected, since = 0) {
  const requests = trace.urls.slice(since).map(href => new URL(href).pathname).filter(path => authorityPaths.includes(path))
  assert.deepEqual(requests, expected)
}

function verifyPasskeyRequests(trace, expected, since = 0) {
  const requests = trace.urls.slice(since).filter(href => new URL(href).pathname === passkeyAvailabilityPath)
  assert.equal(requests.length, expected, 'unexpected number of standalone Passkey availability reads')
}

async function verifyGuestAuthority(page, trace, expected, standalonePasskeyRequests, since = 0) {
  await expect(page.locator('[data-comment-sign-in]')).toBeVisible()
  verifyAuthorityRequests(trace, expected, since)
  verifyPasskeyRequests(trace, standalonePasskeyRequests, since)
}

async function verifyPendingCommentJump(page, trace) {
  await page.goto('about:blank')
  trace.urls.length = 0
  const roots = `${job.origin}/api/binary/comment/${job.article}`
  let resume
  const gate = new Promise(resolve => { resume = resolve })
  await page.route(roots, async route => {
    await gate
    await route.continue()
  }, { times: 1 })
  try {
    await Promise.all([page.waitForRequest(roots), page.goto(url, { waitUntil: 'domcontentloaded' })])
    await page.evaluate(() => new Promise(resolve => {
      window.addEventListener('hashchange', () => resolve(), { once: true })
      location.hash = '#article-comments-title'
    }))
  } finally {
    resume()
  }
  await expect(page.locator(rootComment)).toBeVisible()
  assert.equal(trace.urls.filter(href => href === roots).length, 1)
  await verifyGuestAuthority(page, trace, [authorityPath], 0)

  // A different target still loads context and returning to the list reads fresh roots.
  await page.evaluate(hash => { location.hash = hash }, commentLink)
  await expect(page.locator(commentLink)).toBeFocused()
  await Promise.all([page.waitForResponse(roots), page.locator('[data-comment-all]').click()])
  await expect(page.locator(rootComment)).toBeVisible()
  assert.equal(trace.urls.filter(href => href === roots).length, 2)
}

async function verifyAuthorityFallbacks(page, trace) {
  for (const [status, expected] of [[404, [authorityPath, ...legacyGuest]], [403, [authorityPath]]]) {
    await page.goto('about:blank')
    trace.urls.length = 0
    await page.route(`${job.origin}${authorityPath}`, route => route.fulfill({
      status, contentType: 'application/octet-stream', body: Buffer.from(job.authorityFailures[status], 'base64'),
      headers: { [passkeyAvailabilityHeader]: '0' },
    }), { times: 1 })
    await initial(page)
    await verifyGuestAuthority(page, trace, expected, 1)
  }
}

async function verifyPasskeyHintFallbacks(page, trace) {
  const cases = [
    { hint: undefined, visible: true, requests: 1 },
    { hint: 'invalid', visible: true, requests: 1 },
    { hint: '0', visible: false, requests: 0 },
    { hint: undefined, visible: false, requests: 1, blocked: true },
  ]
  for (const { hint, visible, requests, blocked } of cases) {
    await page.goto('about:blank')
    trace.urls.length = 0
    await page.route(`${job.origin}${authorityPath}`, async route => {
      const response = await route.fetch()
      assert.equal(response.status(), 401)
      const headers = response.headers()
      assert.equal(headers[passkeyAvailabilityHeader], '1')
      if (hint === undefined) delete headers[passkeyAvailabilityHeader]
      else headers[passkeyAvailabilityHeader] = hint
      await route.fulfill({ response, headers })
    }, { times: 1 })
    if (blocked) {
      await page.route(`${job.origin}${passkeyAvailabilityPath}`, route => route.fulfill({
        status: 403, contentType: 'application/octet-stream', body: Buffer.from(job.authorityFailures[403], 'base64'),
      }), { times: 1 })
    }
    await initial(page)
    if (visible) {
      await verifyGuestAuthority(page, trace, [authorityPath], requests)
    } else {
      await page.waitForLoadState('networkidle')
      await expect(page.locator('[data-comment-sign-in]')).toBeHidden()
      verifyAuthorityRequests(trace, [authorityPath])
      verifyPasskeyRequests(trace, requests)
    }
  }
}

async function verifyBrowserWithoutPasskeys(viewport, colorScheme, mobile) {
  const reader = await context(viewport, colorScheme, mobile)
  try {
    await reader.addInitScript(() => Object.defineProperty(globalThis, 'PublicKeyCredential', { value: undefined }))
    const page = await reader.newPage()
    const trace = observe(page)
    await initial(page)
    assert.equal(await page.evaluate(() => typeof PublicKeyCredential), 'undefined')
    await page.waitForLoadState('networkidle')
    await expect(page.locator('[data-comment-sign-in]')).toBeHidden()
    verifyAuthorityRequests(trace, [authorityPath])
    verifyPasskeyRequests(trace, 0)
    assert.deepEqual(trace.errors, [])
  } finally {
    await reader.close()
  }
}

async function verifyCompetingAuthorityLock(page) {
  const waiting = await page.context().newPage()
  const trace = observe(waiting)
  try {
    await page.evaluate(name => new Promise(held => {
      void navigator.locks.request(name, () => new Promise(release => {
        window.releaseArticleTestLock = release
        held()
      }))
    }), refreshLock)
    await initial(waiting)
    await expect.poll(() => page.evaluate(async name => {
      const { pending } = await navigator.locks.query()
      return pending.some(lock => lock.name === name)
    }, refreshLock)).toBe(true)
    await page.evaluate(() => window.releaseArticleTestLock())
    await verifyGuestAuthority(waiting, trace, [sessionPath, sessionPath], 1)
    assert.deepEqual(trace.errors, [])
  } finally {
    await page.evaluate(() => window.releaseArticleTestLock?.())
    await waiting.close()
  }
}

async function verifySiteChrome(page, expected, scheme = 'light', index = false) {
  const brand = page.locator('.public-initial-brand')
  const logo = brand.locator('.site-brand-logo')
  const wordmark = brand.locator('.site-brand-wordmark')
  await expect(logo).toHaveAttribute('src', scheme === 'dark' ? expected.dark : expected.light)
  await expect(wordmark).toHaveAttribute('src', expected.wordmark)
  await expect(logo).toHaveAttribute('referrerpolicy', 'no-referrer')
  await expect(wordmark).toHaveAttribute('referrerpolicy', 'no-referrer')
  const year = await page.evaluate(() => new Date().getFullYear())
  const copyright = page.locator(index ? '.site-footer-copyright' : '[data-reader-copyright]')
  await expect(copyright).toHaveText(`© ${expected.year}–${year} ${expected.owner} ${expected.rights}`)
  const compliance = page.locator(index ? '.site-compliance-links' : '[data-reader-compliance]')
  await expect(compliance).toBeVisible()
  const legal = compliance.locator(':scope > *')
  await expect(legal).toHaveText(expected.links.map(([text]) => text))
  assert.deepEqual(await legal.evaluateAll(items => items.map(item => item.getAttribute('href'))),
    expected.links.map(([, href]) => href))
  if (index) {
    await expect(brand).toHaveAccessibleName(expected.title)
    const badge = compliance.locator('.site-police-badge')
    await expect(badge).toHaveAttribute('src', expected.badge)
    await expect.poll(() => badge.evaluate(image => image.naturalWidth)).toBeGreaterThan(0)
  }
}

async function verifyInitialSiteChrome(page, trace) {
  await page.waitForFunction(() => performance.getEntriesByName('fsus-article-reading-ready').length)
  await expect(page.locator('head meta[name="fsus-article-chrome"]')).toHaveCount(1)
  await verifySiteChrome(page, job.chrome.initial)
  assert.deepEqual(chromeRequests(trace), [], 'bootstrapped reader fetched site SEO or compliance on initial load')
}

async function verifyRestoredReader(page, trace) {
  await page.waitForFunction(() => performance.getEntriesByName('fsus-article-reading-ready').length)
  await verifyGuestAuthority(page, trace, [authorityPath], 0)
  const restoreStart = trace.urls.length
  assert.deepEqual(neighborQueries(trace), [], 'bootstrapped reader requested related articles before restore')
  const path = `/api/binary/article/${job.article}/related.aeds`
  const paths = [path, ...chromePaths]
  const chromeRoute = requestUrl => chromePaths.includes(requestUrl.pathname)
  const chromeFrames = [job.chrome.restoreSeo, job.chrome.restoreCompliance]
  await page.route(chromeRoute, route => route.fulfill({ status: 200, contentType: 'application/octet-stream',
    body: Buffer.from(chromeFrames[chromePaths.indexOf(new URL(route.request().url()).pathname)], 'base64') }))
  try {
    const restored = Promise.all(paths.map(path => page.waitForResponse(response => new URL(response.url()).pathname === path)))
    const cacheModes = await page.locator('[data-related-role="previous"]').evaluate((link, paths) => {
      const fetch = window.fetch
      const observed = []
      window.fetch = function (input, init) {
        const address = input instanceof Request ? input.url : input
        const path = new URL(address, location.href).pathname
        if (paths.includes(path)) observed.push([path, init?.cache ?? null])
        return fetch.call(this, input, init)
      }
      try {
        link.removeAttribute('aria-label')
        link.removeAttribute('href')
        document.querySelector('[data-comment-sign-in]').hidden = true
        window.dispatchEvent(new PageTransitionEvent('pagehide', { persisted: true }))
        window.dispatchEvent(new PageTransitionEvent('pageshow', { persisted: true }))
      } finally {
        window.fetch = fetch
      }
      return observed
    }, paths)
    assert.ok((await restored).every(response => response.status() === 200))
    assert.deepEqual(cacheModes.sort(), paths.sort().map(path => [path, 'no-store']),
      'restored public reader requests must bypass the browser HTTP cache')
    await verifySiteChrome(page, job.chrome.restored)
    assert.deepEqual(chromeRequests(trace), [...chromePaths].sort())
  } finally {
    await page.unroute(chromeRoute)
  }
  await verifyGuestAuthority(page, trace, legacyGuest, 1, restoreStart)
  await verifyNeighbors(page)
  verifyCompactNeighborRequest(trace)
}

async function replaceChromeMeta(page, address, meta, replacement) {
  await page.route(address, async route => {
    const response = await route.fetch()
    const html = await response.text()
    assert.match(html, meta)
    const headers = response.headers()
    delete headers['content-encoding']
    delete headers['content-length']
    delete headers.etag
    await route.fulfill({ response, headers, body: html.replace(meta, replacement) })
  }, { times: 1 })
}

async function verifyChromeFallbacks(page, trace) {
  const meta = /<meta\b[^>]*\bname="fsus-article-chrome"[^>]*>/
  for (const [mode, replacement] of [['missing', ''], ['invalid', '<meta name="fsus-article-chrome" content="[]">']]) {
    await page.goto('about:blank')
    trace.urls.length = 0
    await replaceChromeMeta(page, url, meta, replacement)
    await initial(page)
    await page.waitForFunction(() => performance.getEntriesByName('fsus-article-reading-ready').length)
    await verifySiteChrome(page, job.chrome.initial)
    assert.deepEqual(chromeRequests(trace), [...chromePaths].sort(), `${mode} site bootstrap did not fetch both APIs`)
    noVue(trace.urls)
  }
}

async function verifyReaderMetadata(page, trace) {
  const { links, cover, gallery, listing } = job.metadata
  const taxonomy = page.locator('[data-article-taxonomy] a')
  await expect(taxonomy).toHaveText(links.map(([, label]) => label))
  assert.deepEqual(await taxonomy.evaluateAll(items => items.map(item => item.getAttribute('href'))),
    links.map(([href]) => href))
  await verifyNeighbors(page)
  assert.deepEqual(neighborQueries(trace), [], 'SFC reader requested related articles on initial load')

  const image = page.locator('[data-article-cover]')
  await expect(page.locator('[data-fsus-article-cover-url]')).toHaveAttribute('href', cover)
  await expect(image).toBeVisible()
  assert.equal(await image.evaluate(el => el.decode().then(() => new URL(el.currentSrc).pathname)), cover)

  const imageError = page.locator('[data-article-image-error]')
  await expect(imageError).toBeVisible()
  await page.locator('[data-article-reload-images]').click()
  const galleryImages = page.locator('[data-article-images] img')
  await expect(galleryImages).toHaveCount(1)
  await expect(galleryImages).toHaveAttribute('src', gallery)
  await expect(imageError).toBeHidden()

  const paths = trace.urls.map(href => new URL(href).pathname)
  assert.equal(paths.filter(path => path === cover).length, 1)
  assert.equal(paths.filter(path => path === listing).length, 2)
  assert.equal(articleDetailRequests(trace), 0, 'SFC reader downloaded the full ArticleDetail')
}

async function metrics(page) {
  await page.evaluate(() => document.fonts.ready)
  // Give LCP and post-render requests a fixed observation window before input.
  await page.waitForTimeout(1200)
  return page.evaluate(() => {
    const resources = performance.getEntriesByType('resource').filter(entry =>
      /\.(?:m?js)$/.test(new URL(entry.name).pathname))
    const h1 = document.querySelector('h1')
    const bounds = h1.getBoundingClientRect().toJSON()
    const style = getComputedStyle(h1)
    return {
      jsNetworkBytes: resources.reduce((total, entry) => total + entry.transferSize, 0),
      jsBodyBytes: resources.reduce((total, entry) => total + (entry.transferSize ? entry.encodedBodySize : 0), 0),
      lcpMs: Math.round(window.articleLcp),
      geometry: { x: bounds.x, y: bounds.y, width: bounds.width, height: bounds.height,
        font: style.fontFamily, fontSize: style.fontSize, text: style.color },
    }
  })
}

async function editorInteraction(page, retry = false) {
  const editor = page.locator('.public-comment-composer textarea')
  const trigger = pilot ? page.locator('[data-comment-write]') : editor
  await expect(trigger).toBeVisible()
  if (retry) {
    // Abort the first module request and let the user recover via the visible retry action.
    await trigger.evaluate(element => element.addEventListener('click', () => {
      window.articleEditorActivated = true
    }, { once: true, capture: true }))
    await page.route(requestUrl => new URL(requestUrl).pathname === '/' + manifest.deferred.script,
      async route => {
        await page.waitForFunction(() => window.articleEditorActivated)
        await route.abort()
      }, { times: 1 })
    await trigger.press('Enter')
    await expect(page.locator('[data-comment-editor-error]')).toBeVisible()
    await expect(page.locator('[data-comment-editor-retry]')).toBeFocused()
  }
  const button = retry ? page.locator('[data-comment-editor-retry]') : trigger
  await button.evaluate(element => element.addEventListener('click', () => {
    window.articleClick = performance.now()
    const ready = () => {
      const field = document.querySelector('.public-comment-composer textarea')
      if (!field || field.disabled || field.readOnly || field !== document.activeElement) return
      window.articleReady = performance.now()
      observer.disconnect()
      document.removeEventListener('focusin', ready)
    }
    const observer = new MutationObserver(ready)
    observer.observe(document.body, { subtree: true, childList: true, attributes: true,
      attributeFilter: ['disabled', 'readonly'] })
    document.addEventListener('focusin', ready)
    ready()
  }, { once: true, capture: true }))
  if (retry) await button.press('Enter')
  else await button.click()
  await expect(editor).toBeEditable({ timeout: 15_000 })
  await expect(editor).toBeFocused()
  const elapsed = await page.evaluate(() => Math.round(window.articleReady - window.articleClick))
  assert.ok(Number.isFinite(elapsed) && elapsed >= 0, 'missing click-to-editable observation')
  await expect(editor).toHaveAccessibleName(/\S/)
  await editor.fill('Pilot editable field check')
  await expect(editor).toHaveValue('Pilot editable field check')
  return elapsed
}

async function measure(layout, viewport, colorScheme, mobile) {
  const reader = await context(viewport, colorScheme, mobile)
  const page = await reader.newPage()
  const trace = observe(page)
  for (const cache of ['cold', 'warm']) {
    trace.urls.length = 0
    await initial(page)
    const numbers = await metrics(page)
    assert.ok(numbers.lcpMs > 0, 'LCP entry was never observed')
    noVue(trace.urls)
    assert.deepEqual(trace.errors, [])
    rows.push({ layout, cache, scenario: 'read', ...numbers })
    if (cache === 'cold') {
      await page.screenshot({ path: join(job.output, `${job.variant}-${layout}.png`) })
    }
    await page.goto('about:blank')
  }
  await reader.close()

  const signed = await context(viewport, colorScheme, mobile, true)
  const editor = await signed.newPage()
  const editorTrace = observe(editor)
  for (const cache of ['cold', 'warm']) {
    editorTrace.urls.length = 0
    await initial(editor)
    noVue(editorTrace.urls)
    const clickToEditableMs = await editorInteraction(editor)
    if (pilot) {
      assert.equal(editorTrace.urls.filter(url => new URL(url).pathname === '/' + manifest.deferred.script).length, 1)
      assert.equal(await editor.locator('[data-fsus-article-pilot][data-v-app], main[data-v-app], article[data-v-app]').count(), 0)
    }
    assert.deepEqual(editorTrace.errors, [])
    rows.push({ layout, cache, scenario: 'edit', clickToEditableMs })
    await editor.goto('about:blank')
  }
  await signed.close()
}

async function verify() {
  const [, viewport, colorScheme, mobile] = quadrants[0]
  const read = await context(viewport, colorScheme, mobile)
  const page = await read.newPage()
  const trace = observe(page)
  // Keep interception active throughout this verification page. Removing the last one-shot
  // handler can switch Chromium's Fetch domain and HTTP cache while other requests are in flight.
  let failFirstListing = true
  await page.route(`${job.origin}${job.metadata.listing}`, route => {
    if (!failFirstListing) return route.continue()
    failFirstListing = false
    return route.abort()
  })
  const proof = page.waitForResponse(response => response.url().endsWith('/read/submit.aeds'), { timeout: 18_000 })
  const authority = page.waitForResponse(response => new URL(response.url()).pathname === authorityPath)
  await initial(page)
  const authorityResponse = await authority
  assert.equal(authorityResponse.request().method(), 'GET')
  assert.equal(authorityResponse.status(), 401)
  assert.equal(await authorityResponse.headerValue(passkeyAvailabilityHeader), '1')
  await verifyGuestAuthority(page, trace, [authorityPath], 0)
  await verifyInitialSiteChrome(page, trace)
  await page.emulateMedia({ colorScheme: 'dark' })
  await verifySiteChrome(page, job.chrome.initial, 'dark')
  await page.emulateMedia({ colorScheme })
  if (job.prewarmOff) await expect(page.locator('[data-fsus-editor-prewarm]')).toHaveText('0')
  assert.equal((await proof).status(), 200)
  await verifyReaderMetadata(page, trace)
  noVue(trace.urls)
  const theme = page.getByRole('button', { name: '主题' })
  await theme.press('ArrowDown')
  await expect(page.getByRole('menuitemradio').first()).toBeFocused()
  await page.keyboard.press('Escape')
  await expect(theme).toBeFocused()
  const paginationStart = trace.urls.length
  const paginatedAvailability = page.waitForResponse(response => new URL(response.url()).pathname === passkeyAvailabilityPath)
  await page.getByRole('button', { name: '加载更多评论' }).click()
  await expect(page.locator(pageTwo)).toBeVisible()
  assert.equal((await paginatedAvailability).status(), 200)
  await expect(page.locator('[data-comment-sign-in]')).toBeVisible()
  verifyPasskeyRequests(trace, 1, paginationStart)
  noVue(trace.urls)
  assert.equal(articleDetailRequests(trace), 0)
  if (pilot) {
    await verifyPendingCommentJump(page, trace)
    await page.goto('about:blank')
    trace.urls.length = 0
    await initial(page, commentLink, commentLink)
    await expect(page.locator(commentLink)).toBeFocused()
    await expect(page.locator(commentLink).getByRole('link', { name: /\S/ })).toBeVisible()
    noVue(trace.urls)
    assert.equal(articleDetailRequests(trace), 0)
    await page.screenshot({ path: join(job.output, 'pilot-comment-permalink.png') })
    await verifyInitialSiteChrome(page, trace)
    await verifyRestoredReader(page, trace)
    await verifyChromeFallbacks(page, trace)
    await verifyAuthorityFallbacks(page, trace)
    await verifyPasskeyHintFallbacks(page, trace)
    await verifyCompetingAuthorityLock(page)
    await verifyBrowserWithoutPasskeys(viewport, colorScheme, mobile)
  }
  assert.deepEqual(trace.errors, [])
  await read.close()

  if (!pilot) return
  const signed = await context(viewport, colorScheme, mobile, true)
  const write = await signed.newPage()
  const writes = observe(write)
  await initial(write)
  if (job.prewarmOff) {
    await write.waitForFunction(() => performance.getEntriesByName('fsus-article-reading-ready').length)
    const trigger = write.locator('[data-comment-write]')
    await trigger.hover()
    await write.waitForTimeout(250)
  }
  noVue(writes.urls)
  await editorInteraction(write, true)
  const confirm = write.locator('.public-comment-composer').getByRole('checkbox')
  await expect(confirm).toHaveAccessibleName(/\S/)
  await confirm.press('Space')
  await expect(confirm).toBeChecked()
  const submit = write.waitForResponse(response => response.url().endsWith('/comments/submit.aeds'))
  await write.locator('.public-comment-composer button[type=submit]').click()
  assert.equal((await submit).status(), 200)
  await expect(write.locator('[data-comment-status]')).toHaveText('评论已公开发布。')
  await expect(write.locator('[data-comment-list]').getByText('Pilot editable field check', { exact: true })).toBeVisible()
  assert.equal(writes.urls.filter(url => new URL(url).pathname === '/' + manifest.deferred.script).length, 2)
  assert.deepEqual(writes.errors, [])
  await signed.close()
}

async function verifyFallback() {
  const [, viewport, colorScheme, mobile] = quadrants[0]
  const reader = await context(viewport, colorScheme, mobile)
  try {
    const page = await reader.newPage()
    const trace = observe(page)
    await initial(page)
    await expect(page.locator('[data-fsus-article-pilot]')).toHaveCount(0)
    await expect(page.locator('head meta[name="fsus-public-chrome"]')).toHaveCount(0)
    assert.ok(articleDetailRequests(trace) > 0, 'original reader did not fetch ArticleDetail')
    await verifyNeighbors(page)
    verifyCompactNeighborRequest(trace)
    const [nextId, nextTitle] = job.neighbors.next
    await page.locator('.article-neighbors a[rel="next"]').click()
    await expect(page).toHaveURL(`${job.origin}/article/${nextId}`)
    await expect(page.locator('h1')).toHaveText(nextTitle)
    assert.deepEqual(trace.errors, [])
  } finally {
    await reader.close()
  }
}

async function verifyIndexChrome() {
  const home = job.origin + '/'
  const marker = /<meta\b[^>]*\bname="fsus-public-chrome"[^>]*>/
  const routes = ['/', '/archive', '/search', job.metadata.links[0][0], job.metadata.links[1][0]]
  for (const [layout, viewport, scheme, mobile] of quadrants) {
    const index = await context(viewport, scheme, mobile)
    try {
      const locale = layout === 'mobile-dark' ? 'en' : 'zh-CN'
      await index.addCookies([{ name: 'fsus_locale', value: locale, url: job.origin }])
      const page = await index.newPage()
      const trace = observe(page)
      for (const path of layout === 'desktop-light' ? routes : ['/']) {
        trace.urls.length = 0
        assert.equal((await page.goto(job.origin + path)).status(), 200)
        await expect(page.locator('html')).toHaveAttribute('lang', locale)
        await expect(page.locator('#app[data-v-app]')).toBeVisible()
        await expect(page.locator('head meta[name="fsus-public-chrome"]')).toHaveCount(1)
        await verifySiteChrome(page, job.chrome.initial, scheme, true)
        assert.deepEqual(chromeRequests(trace), [], 'public index fetched SEO or compliance after a valid bootstrap')
        if (path === '/') {
          assert.ok(await page.evaluate(() => document.documentElement.scrollWidth - innerWidth <= 1))
          await page.screenshot({ path: join(job.output, 'index-chrome-' + layout + '.png'), fullPage: true })
        }
      }
      if (layout === 'desktop-light') {
        for (const replacement of ['', '<meta name="fsus-public-chrome" content="[]">']) {
          trace.urls.length = 0
          await replaceChromeMeta(page, home, marker, replacement)
          assert.equal((await page.goto(home)).status(), 200)
          await verifySiteChrome(page, job.chrome.initial, scheme, true)
          assert.deepEqual(chromeRequests(trace), [...chromePaths].sort())
        }
        await page.goto(home)
        await verifySiteChrome(page, job.chrome.initial, scheme, true)
        trace.urls.length = 0
        const frameByPath = new Map([[chromePaths[0], job.chrome.restoreSeo], [chromePaths[1], job.chrome.restoreCompliance]])
        let failedCompliance = false
        await page.route(address => frameByPath.has(address.pathname), route => {
          const path = new URL(route.request().url()).pathname
          if (path === chromePaths[1] && !failedCompliance) {
            failedCompliance = true
            return route.fulfill({ status: 503 })
          }
          return route.fulfill({
            status: 200,
            contentType: 'application/octet-stream',
            body: Buffer.from(frameByPath.get(path), 'base64'),
          })
        })
        const failure = page.waitForResponse(response =>
          new URL(response.url()).pathname === chromePaths[1] && response.status() === 503)
        const cacheModes = await page.evaluate(async paths => {
          const fetch = window.fetch
          const observed = []
          window.fetch = (input, init) => {
            const address = input instanceof Request ? input.url : input
            const path = new URL(address, location.href).pathname
            if (paths.includes(path)) observed.push([path, init?.cache ?? null])
            return fetch.call(window, input, init)
          }
          try {
            window.dispatchEvent(new PageTransitionEvent('pageshow', { persisted: true }))
            await Promise.resolve()
            return observed
          } finally {
            window.fetch = fetch
          }
        }, chromePaths)
        await failure
        assert.deepEqual(cacheModes.sort(), [...chromePaths].sort().map(path => [path, 'no-store']))
        await expect(page.locator('.site-brand-logo')).toHaveAttribute('src', job.chrome.restored.light)
        await expect(page.locator('.site-footer-copyright')).toContainText(job.chrome.initial.owner)
        assert.deepEqual(chromeRequests(trace), [...chromePaths].sort())

        trace.urls.length = 0
        await page.locator('.public-header-nav a[href="/archive"]').click()
        await expect(page).toHaveURL(job.origin + '/archive')
        await verifySiteChrome(page, job.chrome.restored, scheme, true)
        assert.deepEqual(chromeRequests(trace), [...chromePaths].sort())
      }
      assert.deepEqual(trace.errors, [])
    } finally {
      await index.close()
    }
  }
  console.log('Public index metadata skipped both AEDS reads in four layouts and refreshed on missing, invalid or restored state')
}

async function verifySpeculation() {
  const [, viewport, colorScheme, mobile] = quadrants[2]
  const reader = await context(viewport, colorScheme, mobile)
  const readOnlyReader = await context(viewport, colorScheme, mobile)
  try {
    const page = await reader.newPage()
    const openTrace = observe(page)
    await initial(page, commentLink, commentLink)
    await expect(page.locator('[data-fsus-editor-prewarm]')).toHaveText('1')
    await page.waitForFunction(() => performance.getEntriesByName('fsus-article-editor-assets-ready').length)
    const timing = await page.evaluate(paths => {
      const ready = performance.getEntriesByName('fsus-article-reading-ready')[0].startTime
      const assets = performance.getEntriesByType('resource').filter(entry => paths.includes(new URL(entry.name).pathname))
      return { ready, starts: assets.map(entry => entry.startTime) }
    }, [manifest.deferred.script, ...manifest.deferred.styles].map(path => '/' + path))
    assert.equal(timing.starts.length, 1 + manifest.deferred.styles.length)
    assert.ok(timing.starts.every(start => start >= timing.ready))
    assert.equal(await page.locator('.public-comment-composer').count(), 0)
    await expect(page.locator(commentLink)).toBeFocused()
    assert.deepEqual(openTrace.errors, [])

    const readOnly = await readOnlyReader.newPage()
    const trace = observe(readOnly)
    const response = await readOnly.goto(`${job.origin}/article/${job.readOnlyArticle}${commentLink}`)
    assert.ok((await response.text()).includes('data-fsus-article-pilot'))
    await expect(readOnly.locator(commentLink)).toBeVisible()
    await expect(readOnly.locator(commentLink)).toBeFocused()
    await readOnly.waitForFunction(() => performance.getEntriesByName('fsus-article-reading-ready').length)
    await readOnly.waitForTimeout(1000)
    noVue(trace.urls)
    const paths = trace.urls.map(url => new URL(url).pathname)
    assert.equal(articleDetailRequests(openTrace), 0)
    assert.equal(articleDetailRequests(trace, job.readOnlyArticle), 0)
    assert.deepEqual(neighborQueries(openTrace), [])
    assert.deepEqual(neighborQueries(trace, job.readOnlyArticle), [])
    assert.ok(!paths.some(path => path.startsWith(`/api/v2/public/articles/${job.readOnlyArticle}/`) && path.endsWith('/media.aeds')),
      'cover-free SFC reader requested a media manifest')
    assert.ok(manifest.deferred.styles.every(style => !paths.includes('/' + style)))
    assert.deepEqual(trace.errors, [])
    console.log('Default editor prewarm followed readiness, and the real read-only permalink made zero editor requests')
  } finally {
    await Promise.all([reader.close(), readOnlyReader.close()])
  }
}

try {
  await mkdir(job.output, { recursive: true })
  if (job.measure) {
    for (const [layout, viewport, scheme, mobile] of quadrants) await measure(layout, viewport, scheme, mobile)
    await writeFile(join(job.output, `${job.variant}-${job.trial}.json`),
      JSON.stringify({ variant: job.variant, trial: job.trial, revision: job.revision, browser: browser.version(), rows }, null, 2) + '\n')
  } else if (job.readOnlyArticle) {
    await verifySpeculation()
  } else if (!pilot) {
    await verifyFallback()
    await verifyIndexChrome()
    console.log('Original Vue reader still loads ArticleDetail')
  } else {
    await verify()
    console.log(`${job.variant}: visible read proof, roots and pagination${pilot ? ', permalink, lazy retry, focus and submission' : ''} passed`)
  }
} finally {
  await browser.close()
}
