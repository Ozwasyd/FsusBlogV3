import { setTimeout as delay } from 'node:timers/promises'
import { expect, test, type Page } from '@playwright/test'
import { encodeFrame } from '../../web/contracts/aeds.ts'
import { FrameType, WireLayouts } from '../../web/contracts/wire.generated.ts'

const ARTICLE_ID = process.env.FSUSBLOG_E2E_ARTICLE_ID || '1'
const LONG_ARTICLE_ID = process.env.FSUSBLOG_E2E_LONG_ARTICLE_ID || '2'
const ARTICLE_TITLE = process.env.FSUSBLOG_E2E_ARTICLE_TITLE || 'FsusBlogV3'
const articleViewChunk = /\/assets\/Article-[^/]+\.js$/
const articleWasmPreload = 'head link[rel="preload"][as="fetch"][type="application/wasm"]'

interface PageDiagnostics {
  pageErrors: string[]
  consoleErrors: string[]
  failedRequests: string[]
  badResponses: string[]
}

function isExpectedAnonymousSessionProbe(url: string): boolean {
  return url.includes('/session') || url.includes('/identity/') || url.includes('/auth/')
}

function attachDiagnostics(page: Page, allowUnauthorizedAdmin = false): PageDiagnostics {
  const diag: PageDiagnostics = {
    pageErrors: [],
    consoleErrors: [],
    failedRequests: [],
    badResponses: [],
  }
  page.on('pageerror', err => {
    diag.pageErrors.push(err.message)
  })
  page.on('console', msg => {
    if (msg.type() === 'error') {
      const text = msg.text()
      const locUrl = msg.location()?.url || ''
      if (text.startsWith('Failed to load resource:') && text.includes('status of 401') && isExpectedAnonymousSessionProbe(locUrl)) {
        return
      }
      if (allowUnauthorizedAdmin && text.startsWith('Failed to load resource:') && /status of 40[13]/.test(text)) {
        return
      }
      diag.consoleErrors.push(text)
    }
  })
  page.on('requestfailed', req => {
    const reason = req.failure()?.errorText || 'unknown'
    // Ignore benign cancellations triggered by route transitions or sendBeacon teardown
    if (/ERR_ABORTED|NS_BINDING_ABORTED/.test(reason)) return
    diag.failedRequests.push(`${req.method()} ${req.url()} (${reason})`)
  })
  page.on('response', resp => {
    const status = resp.status()
    if (status < 400) return
    const url = resp.url()
    // Unauthenticated session probe or admin page check may legitimately return 401/403
    if ((status === 401 || status === 403) && (allowUnauthorizedAdmin || isExpectedAnonymousSessionProbe(url))) {
      return
    }
    diag.badResponses.push(`${status} ${resp.request().method()} ${url}`)
  })
  return diag
}

function assertCleanDiagnostics(diag: PageDiagnostics): void {
  expect(diag.pageErrors, `Uncaught page errors: ${diag.pageErrors.join('; ')}`).toEqual([])
  expect(diag.consoleErrors, `Console errors: ${diag.consoleErrors.join('; ')}`).toEqual([])
  expect(diag.failedRequests, `Failed network requests: ${diag.failedRequests.join('; ')}`).toEqual([])
  expect(diag.badResponses, `Unexpected HTTP >=400 responses: ${diag.badResponses.join('; ')}`).toEqual([])
}

async function assertNoHorizontalOverflow(page: Page): Promise<void> {
  const metrics = await page.evaluate(() => ({
    scrollWidth: document.documentElement.scrollWidth,
    innerWidth: window.innerWidth,
  }))
  expect(
    metrics.scrollWidth,
    `Horizontal overflow detected: scrollWidth=${metrics.scrollWidth} > innerWidth=${metrics.innerWidth}`,
  ).toBeLessThanOrEqual(metrics.innerWidth + 1)
}

test.describe('FsusBlogV3 Web Smoke Suite', () => {
  test('home page hydrates with published article, clean assets, theme, and no horizontal overflow', async ({ page }, testInfo) => {
    const diag = attachDiagnostics(page)
    const chromeRequests: string[] = []
    page.on('request', request => {
      const path = new URL(request.url()).pathname
      if (path === '/api/binary/system/seo' || path === '/api/binary/system/compliance') chromeRequests.push(path)
    })
    const resp = await page.goto('/', { waitUntil: 'networkidle' })
    expect(resp?.status()).toBe(200)

    await expect(page.locator('#app')).toBeVisible()
    await expect(page.getByText(ARTICLE_TITLE).first()).toBeVisible()
    await expect(page.locator('head meta[name="fsus-public-chrome"]')).toHaveCount(1)
    await expect(page.locator('.site-compliance-links')).toHaveCount(0)
    expect(chromeRequests).toEqual([])

    // Verify theme scheme matches project configuration
    const prefersDark = testInfo.project.name.endsWith('-dark')
    const mediaMatches = await page.evaluate(
      dark => window.matchMedia(`(prefers-color-scheme: ${dark ? 'dark' : 'light'})`).matches,
      prefersDark,
    )
    expect(mediaMatches).toBe(true)

    await assertNoHorizontalOverflow(page)
    assertCleanDiagnostics(diag)
  })

  test('home overlaps its route and listing loads without restarting a slow request', async ({ page }) => {
    let releaseChunk!: () => void
    let releaseListing!: () => void
    const heldChunk = new Promise<void>(resolve => { releaseChunk = resolve })
    const heldListing = new Promise<void>(resolve => { releaseListing = resolve })
    const listingPath = '/api/binary/article/list/home/1/10.aeds'
    let listingRequests = 0
    await page.route(`**${listingPath}`, async route => {
      listingRequests++
      await heldListing
      await route.continue()
    })
    const listingChunk = /\/assets\/PublicListing-[^/]+\.js$/
    await page.route(listingChunk, async route => {
      await heldChunk
      await route.continue()
    })
    try {
      const [document] = await Promise.all([
        page.goto('/', { waitUntil: 'commit' }),
        page.waitForRequest(`**${listingPath}`),
        page.waitForRequest(listingChunk),
      ])
      expect(document?.ok()).toBe(true)
      await expect(page.locator('#app[data-v-app]')).toHaveCount(0)
      releaseChunk()
      await expect(page.locator('#app[data-v-app]')).toBeVisible()
      // The article entry budget is 2.5 seconds. A listing may still be loading then.
      await delay(2_750)
      expect(listingRequests).toBe(1)
    } finally {
      releaseChunk()
      releaseListing()
    }

    await expect(page.locator('#app[data-v-app] .article-list').getByRole('link', { name: ARTICLE_TITLE, exact: true })).toBeVisible()
    expect(listingRequests).toBe(1)
  })

  test('home displays the first listing error and retries only on request', async ({ page }) => {
    let listingRequests = 0
    await page.route('**/api/binary/article/list/home/1/10.aeds', async route => {
      listingRequests++
      if (listingRequests === 1) await route.fulfill({ status: 503 })
      else await route.continue()
    })
    expect((await page.goto('/'))?.ok()).toBe(true)
    const retry = page.locator('#page-content button.retry')
    await expect(retry).toBeVisible()
    expect(listingRequests).toBe(1)
    await retry.click()

    await expect(page.locator('#app[data-v-app] .article-list').getByRole('link', { name: ARTICLE_TITLE, exact: true })).toBeVisible()
    expect(listingRequests).toBe(2)
  })

  test('article detail page renders SSR metadata, Markdown content, and zero broken resources', async ({ page }) => {
    const diag = attachDiagnostics(page)
    const resp = await page.goto(`/article/${ARTICLE_ID}`, { waitUntil: 'networkidle' })
    expect(resp?.status()).toBe(200)
    expect(await resp?.text()).toContain('rel="canonical"')

    const article = page.locator('article[data-fsus-surface="reading"]')
    await expect(article.getByRole('heading', { name: ARTICLE_TITLE, exact: true })).toBeVisible()
    const body = article.locator('[data-fsus-article-read-body]')
    await expect(body.getByRole('heading', { name: '架构下探', exact: true })).toBeVisible()
    await expect(body.getByText(/零外部依赖 C\+\+23 模块引擎实测/).first()).toBeVisible()

    await assertNoHorizontalOverflow(page)
    assertCleanDiagnostics(diag)
  })

  test('article heading jumps keep the comment list while permalinks still load their context', async ({ page }) => {
    const path = `**/api/binary/comment/${ARTICLE_ID}`
    const diagnostics = attachDiagnostics(page)
    const calls: string[] = []
    const contentType = 'application/octet-stream'
    const empty = Buffer.from(encodeFrame(FrameType.CommentTreeRootCursor, new Uint8Array(13)))
    const unavailable = new Uint8Array(32)
    unavailable[24] = 1 // Unavailable permalink, so the reader falls back to roots.
    const context = Buffer.from(encodeFrame(FrameType.CommentPermalinkContext, unavailable))
    let release!: () => void
    const pending = new Promise<void>(resolve => { release = resolve })
    await page.route(path, async route => {
      calls.push('roots')
      await pending
      return route.fulfill({ contentType, body: empty })
    })
    await page.route(`${path}/context/17`, route => {
      calls.push('context')
      return route.fulfill({ contentType, body: context })
    })
    const jump = (hash: string) => page.evaluate(value => new Promise<void>(resolve => {
      window.addEventListener('hashchange', () => requestAnimationFrame(() => resolve()), { once: true })
      location.hash = value
    }), hash)
    await page.goto('/')
    try {
      await Promise.all([
        page.waitForRequest(path),
        page.locator(`#app[data-v-app] .article-list a[href="/article/${ARTICLE_ID}"]`).click(),
      ])
      await jump('#opening')
      expect(calls).toEqual(['roots'])
    } finally {
      release()
    }
    const comments = page.locator('#app[data-v-app] .article-comments')
    const list = comments.locator('.comment-empty')
    await expect(list).toBeVisible()
    const initial = await list.elementHandle()
    await jump('#page-content')
    await jump('#reading-section')
    await jump('#comment-0')
    expect(await initial.evaluate(node => node.isConnected)).toBe(true)
    expect(calls).toEqual(['roots'])

    await jump('#comment-17')
    await expect(comments.locator(':scope > .comment-status')).toHaveCount(1)
    await expect(list).toBeVisible()
    expect(calls).toEqual(['roots', 'context', 'roots'])
    await jump('#article-comments-title')
    await expect(comments.locator(':scope > .comment-status')).toHaveCount(0)
    await expect(list).toBeVisible()
    expect(calls).toEqual(['roots', 'context', 'roots', 'roots'])
    assertCleanDiagnostics(diagnostics)
  })

  test('a long article starts while its route loads and keeps its final link reachable from the home list', async ({ page, browserName }) => {
    const detailPath = `**/api/binary/article/${LONG_ARTICLE_ID}.aeds`
    let releaseDetail!: () => void
    let releaseChunk!: () => void
    const heldDetail = new Promise<void>(resolve => { releaseDetail = resolve })
    const heldChunk = new Promise<void>(resolve => { releaseChunk = resolve })
    let detailRequests = 0
    await page.route(detailPath, async route => {
      detailRequests++
      await heldDetail
      await route.continue()
    })
    await page.route(articleViewChunk, async route => {
      await heldChunk
      await route.continue()
    })
    await page.goto('/')
    try {
      await Promise.all([
        page.waitForRequest(detailPath),
        page.waitForRequest(articleViewChunk),
        page.locator(`#app[data-v-app] .article-list a[href="/article/${LONG_ARTICLE_ID}"]`).click(),
      ])
      await expect(page).toHaveURL(/\/$/)
      releaseChunk()
      await expect(page).toHaveURL(new RegExp(`/article/${LONG_ARTICLE_ID}$`))
      await expect(page.locator('#page-content .reading-column [role="status"]')).toBeVisible()
      await expect(page.locator(articleWasmPreload)).toHaveCount(0)
    } finally {
      releaseChunk()
      releaseDetail()
    }
    const body = page.locator('[data-fsus-article-read-body] [data-markdown-renderer][aria-busy="false"]')
    await expect(body.getByText(/^Reading record 1\. /).first()).toBeVisible()
    const preload = page.locator(articleWasmPreload)
    await expect(preload).toHaveCount(browserName === 'webkit' ? 0 : 1)
    if (browserName !== 'webkit') {
      await expect(preload).toHaveAttribute('crossorigin', 'anonymous')
      await expect(preload).toHaveAttribute('href', /\/assets\/markdown_(?:basic|simd)-[^/]+\.wasm$/)
      const preloadOrigin = await preload.evaluate(link => new URL((link as HTMLLinkElement).href).origin)
      expect(preloadOrigin).toBe(new URL(page.url()).origin)
    }
    expect(detailRequests).toBe(1)
    await body.evaluate(element => {
      const bottom = element.getBoundingClientRect().bottom
      window.scrollBy({ top: bottom - window.innerHeight * 0.8, behavior: 'instant' })
    })
    const heading = body.getByRole('heading', { name: 'Closing references', exact: true })
    await expect(heading).toBeInViewport()
    const last = body.locator('p').filter({ hasText: 'The final published paragraph' })
    const link = last.getByRole('link', { name: 'the public archive' })
    await expect(link).toHaveAttribute('href', /\/archive$/)
    await link.focus()
    await expect(link).toBeFocused()
    await expect(link).toBeInViewport()
  })

  test('a different navigation cancels an article request while its route code is held', async ({ page }) => {
    const detailPath = `/api/binary/article/${LONG_ARTICLE_ID}.aeds`
    await page.addInitScript(path => {
      const fetch = window.fetch.bind(window)
      window.fetch = (input, init) => {
        const signal = init?.signal
        if (input === path && signal) {
          signal.addEventListener('abort', () => {
            document.documentElement.dataset.articlePrefetchAbort = signal.reason.name
          }, { once: true })
        }
        return fetch(input, init)
      }
    }, detailPath)
    let release!: () => void
    const held = new Promise<void>(resolve => { release = resolve })
    const detail = `**${detailPath}`
    for (const target of [articleViewChunk, detail]) {
      await page.route(target, async route => {
        await held
        await route.continue()
      })
    }
    await page.goto('/')
    try {
      await Promise.all([
        page.waitForRequest(detail),
        page.waitForRequest(articleViewChunk),
        page.locator(`#app[data-v-app] .article-list a[href="/article/${LONG_ARTICLE_ID}"]`).click(),
      ])
      await page.locator('.site-policy-links a[href="/about"]').click()
      await expect(page).toHaveURL(/\/about$/)
      await expect(page.locator('html')).toHaveAttribute('data-article-prefetch-abort', 'AbortError')
      await expect(page.locator('[data-fsus-article-read-body]')).toHaveCount(0)
      await expect(page.locator(articleWasmPreload)).toHaveCount(0)
    } finally {
      release()
    }
  })

  test('article shows its body while the gallery is pending and retries only on request', async ({ page }) => {
    const detailPath = `**/api/binary/article/${ARTICLE_ID}.aeds`
    const mediaPath = `**/api/v2/public/articles/${ARTICLE_ID}/*/media.aeds`
    let releaseMedia!: () => void
    const heldMedia = new Promise<void>(resolve => { releaseMedia = resolve })
    let detailRequests = 0
    let mediaRequests = 0
    await page.route(detailPath, async route => {
      detailRequests++
      await route.continue()
    })
    await page.route(mediaPath, async route => {
      mediaRequests++
      if (mediaRequests === 1) {
        await heldMedia
        await route.fulfill({ status: 503 })
      } else {
        await route.continue()
      }
    })
    await page.goto('/')
    const body = page.locator('[data-fsus-article-read-body]')
    try {
      await Promise.all([
        page.waitForRequest(mediaPath),
        page.locator(`#app[data-v-app] .article-list a[href="/article/${ARTICLE_ID}"]`).click(),
      ])
      await expect(body.getByRole('heading', { name: '架构下探', exact: true })).toBeVisible()
      await expect(page.locator('.article-image-error')).toHaveCount(0)
      expect(detailRequests).toBe(1)
      expect(mediaRequests).toBe(1)
    } finally {
      releaseMedia()
    }
    const retry = page.locator('.article-image-error button')
    await expect(retry).toBeVisible()
    await expect(body.getByRole('heading', { name: '架构下探', exact: true })).toBeVisible()
    expect(detailRequests).toBe(1)

    await retry.click()
    const image = page.locator('[data-fsus-public-article-media] img')
    await expect(image).toBeVisible()
    await image.scrollIntoViewIfNeeded()
    await expect(image).toHaveJSProperty('naturalWidth', 2)
    await expect(retry).toHaveCount(0)
    expect(detailRequests).toBe(2)
    expect(mediaRequests).toBe(2)
  })

  test('article shows the first detail error and a same-article retry can report not found', async ({ page }) => {
    let detailRequests = 0
    await page.route(`**/api/binary/article/${ARTICLE_ID}.aeds`, async route => {
      detailRequests++
      await route.fulfill({ status: detailRequests === 1 ? 503 : 404 })
    })
    await page.goto('/')
    await page.locator(`#app[data-v-app] .article-list a[href="/article/${ARTICLE_ID}"]`).click()
    const retry = page.locator('#page-content .reading-column button')
    await expect(retry).toBeVisible()
    expect(detailRequests).toBe(1)
    await retry.click()
    await expect(page.locator('#page-content .reading-column a[href="/"]')).toBeVisible()
    expect(detailRequests).toBe(2)
  })

  test('leaving an article cancels its pending gallery after the router hands it off', async ({ page }) => {
    const mediaPath = `**/api/v2/public/articles/${ARTICLE_ID}/*/media.aeds`
    await page.addInitScript(articleId => {
      const fetch = window.fetch.bind(window)
      window.fetch = (input, init) => {
        const signal = init?.signal
        if (signal && typeof input === 'string' &&
            input.startsWith(`/api/v2/public/articles/${articleId}/`) && input.endsWith('/media.aeds')) {
          signal.addEventListener('abort', () => {
            document.documentElement.dataset.mediaAbortReason = signal.reason.name
          }, { once: true })
        }
        return fetch(input, init)
      }
    }, ARTICLE_ID)
    let releaseMedia!: () => void
    const heldMedia = new Promise<void>(resolve => { releaseMedia = resolve })
    await page.route(mediaPath, async route => {
      await heldMedia
      await route.continue()
    })
    await page.goto('/')
    try {
      await Promise.all([
        page.waitForRequest(mediaPath),
        page.locator(`#app[data-v-app] .article-list a[href="/article/${ARTICLE_ID}"]`).click(),
      ])
      await expect(page.locator('article[data-fsus-surface="reading"]')).toBeVisible()
      await page.locator('.public-initial-brand').click()
      await expect(page.locator('#app[data-v-app] .article-list')).toBeVisible()
      await expect(page.locator('html')).toHaveAttribute('data-media-abort-reason', 'AbortError')
    } finally {
      releaseMedia()
    }
  })

  test('article keeps verified server text until the safe fallback is ready when Markdown Wasm is unavailable', async ({ page }) => {
    let releaseEntry!: () => void
    const heldEntry = new Promise<void>(resolve => { releaseEntry = resolve })
    await page.route(/\/assets\/index-[^/]+\.js$/, async route => {
      await heldEntry
      await route.continue()
    })
    let releaseWasm!: () => void
    const heldWasm = new Promise<void>(resolve => { releaseWasm = resolve })
    await page.route(/\/assets\/markdown_(?:basic|simd)-[^/]+\.wasm$/, async route => {
      await heldWasm
      await route.abort()
    })
    const body = page.locator('#app[data-v-app] [data-fsus-article-read-body]')
    const retained = body.locator('[data-fsus-server-reading]')
    const heading = '检索加速'
    try {
      // The long fixture exceeds the SFC snapshot budget and exercises the Vue fallback.
      const response = await page.goto(`/article/${LONG_ARTICLE_ID}`, { waitUntil: 'commit' })
      expect(response?.status()).toBe(200)
      expect(await response?.text()).not.toContain('data-fsus-article-pilot')
      const initial = page.locator('.public-initial').getByRole('heading', { name: heading, exact: true })
      await initial.evaluate(element => window.getSelection()?.selectAllChildren(element))
      releaseEntry()
      await expect(retained.getByRole('heading', { name: heading, exact: true })).toBeVisible()
      await expect(page.locator(articleWasmPreload)).toHaveCount(0)
      await expect(body.getByRole('heading', { name: heading, exact: true })).toHaveCount(1)
      // A slow module must leave the first paint readable through the entire wait.
      await page.waitForTimeout(2_700)
      await expect(retained.getByRole('heading', { name: heading, exact: true })).toBeVisible()
    } finally {
      releaseEntry()
      releaseWasm()
    }

    await expect(body.locator('[inert] pre code')).toContainText('通过 64-doc 块剪枝')
    expect(await page.evaluate(() => window.getSelection()?.toString())).toBe(heading)
    await page.evaluate(() => window.getSelection()?.removeAllRanges())
    await expect(retained).toHaveCount(0)
    await expect(page.locator('[data-fsus-article-read-body]')).toHaveCount(1)
  })

  test('archive, search, and policy pages navigate cleanly without console errors or overflow', async ({ page }) => {
    const diag = attachDiagnostics(page)
    for (const route of ['/archive', '/search', '/about']) {
      const resp = await page.goto(route, { waitUntil: 'networkidle' })
      expect(resp?.status(), `Route ${route}`).toBe(200)
      await expect(page.locator('#app')).toBeVisible()
      const textLen = await page.evaluate(() => document.body.innerText.trim().length)
      expect(textLen, `Rendered text on ${route} must not be empty`).toBeGreaterThan(10)
      await assertNoHorizontalOverflow(page)
    }
    assertCleanDiagnostics(diag)
  })

  test('default public search submits from home without loading the local search module', async ({ page }) => {
    const diag = attachDiagnostics(page)
    const requests: string[] = []
    const localSearch = /\/assets\/(?:localSearch|search\.worker)-[^/]+\.js$/
    await page.route(localSearch, route => route.abort())
    page.on('request', request => requests.push(new URL(request.url()).pathname))
    await page.goto('/')

    await page.locator('#app[data-v-app] button[aria-controls="public-header-search"]').click()
    const field = page.locator('#public-header-search input[name="q"]')
    await expect(field).toBeFocused()
    await field.fill('WAND')
    await field.press('Enter')

    await expect(page).toHaveURL(/\/search\?q=WAND$/)
    await expect(page.locator(`.article-list a[href="/article/${LONG_ARTICLE_ID}"]`)).toBeVisible()
    await expect(page.locator('.article-list mark').first()).toBeVisible()
    expect(requests.filter(path => path === '/api/v2/public/search.aeds')).toHaveLength(1)
    expect(requests.filter(path => localSearch.test(path))).toEqual([])
    await assertNoHorizontalOverflow(page)
    assertCleanDiagnostics(diag)
  })

  test('default public search retries a changed generation once and returns to page one', async ({ page }) => {
    const payload = new Uint8Array(WireLayouts.ErrorBytes)
    payload[0] = 1
    payload[1] = 1
    new DataView(payload.buffer).setInt32(WireLayouts.ErrorStatusOffset, 409, true)
    payload.set(new TextEncoder().encode('search_generation_changed'), WireLayouts.ErrorDetailsOffset)
    const conflict = Buffer.from(encodeFrame(FrameType.ApiError, payload))
    const cursors: (string | null)[] = []
    await page.route(/\/api\/v2\/public\/search\.aeds\?/, async route => {
      cursors.push(new URL(route.request().url()).searchParams.get('cursor'))
      if (cursors.length === 1) {
        await route.fulfill({ status: 409, contentType: 'application/octet-stream', body: conflict })
      } else {
        await route.continue()
      }
    })

    await page.goto('/search?q=WAND&page=2&cursor=previous-generation')
    await expect(page).toHaveURL(/\/search\?q=WAND$/)
    await expect(page.locator(`.article-list a[href="/article/${LONG_ARTICLE_ID}"]`)).toBeVisible()
    await expect(page.getByText('已发布文章已更新，已从第 1 页显示最新搜索结果。', { exact: true })).toBeVisible()
    expect(cursors).toEqual(['previous-generation', null])
  })

  test('changing a default public query cancels the obsolete AEDS request', async ({ page }) => {
    const obsolete = '/api/v2/public/search.aeds?q=FsusBlogV3&size=10'
    await page.addInitScript(path => {
      const fetch = window.fetch.bind(window)
      window.fetch = (input, init) => {
        const signal = init?.signal
        if (signal && typeof input === 'string' && input === path) {
          signal.addEventListener('abort', () => {
            document.documentElement.dataset.searchAbortReason = signal.reason.name
          }, { once: true })
        }
        return fetch(input, init)
      }
    }, obsolete)
    let release!: () => void
    const held = new Promise<void>(resolve => { release = resolve })
    await page.route(address => address.pathname + address.search === obsolete, async route => {
      await held
      await route.continue()
    })
    try {
      await Promise.all([
        page.waitForRequest(request => request.url().endsWith(obsolete)),
        page.goto('/search?q=FsusBlogV3'),
      ])
      const field = page.locator('form.search-form input[name="q"]')
      await field.fill('WAND')
      await field.press('Enter')
      await expect(page).toHaveURL(/\/search\?q=WAND$/)
      await expect(page.locator(`.article-list a[href="/article/${LONG_ARTICLE_ID}"]`)).toBeVisible()
      await expect(page.locator('html')).toHaveAttribute('data-search-abort-reason', 'AbortError')
    } finally {
      release()
    }
  })

  test('V3 admin SPA shells (/admin/analytics, /admin/shield, /admin/ops) mount cleanly with noindex and zero page crashes', async ({ page }) => {
    const diag = attachDiagnostics(page, true)
    for (const route of ['/admin/analytics', '/admin/shield', '/admin/ops']) {
      const resp = await page.goto(route, { waitUntil: 'networkidle' })
      expect(resp?.status(), `Admin shell ${route}`).toBe(200)
      expect(resp?.headers()['x-robots-tag'] || '').toContain('noindex')
      await expect(page.locator('#app')).toBeVisible()
      await assertNoHorizontalOverflow(page)
    }
    assertCleanDiagnostics(diag)
  })
})
