import type { Session } from '../../contracts/client'
import { commentAuthorEligibility } from '../../contracts/comment-author'
import { comments, type CommentNode } from '../../contracts/comment-read'
import { commentReportingAvailable } from '../../contracts/comment-reports'
import { commentEligibility } from '../../contracts/comment-eligibility'
import { passkeyAvailable } from '../../contracts/passkey-availability'
import { v3ModerationApi } from '../../contracts/v3-moderation'
import { WireLimits } from '../../contracts/wire.generated'
import { getMediumShortDateTimeFormatter } from '../dateFormatCache'
import type { ArticleCoordinate } from '../visible-article-read'
import type { EditorIntent, MountedEditor } from './comment-editor-contract'
import { readingText, type PublicMessage, type ReadingLocale } from './locale'

type ReadingComments = {
  coordinate: ArticleCoordinate
  section: HTMLElement
  locale: ReadingLocale
  session: Promise<Session | null>
  initialGuestPasskey: () => boolean | undefined
  canWarm: () => boolean
  signal: AbortSignal
}

const editorTimeoutMs = 12_000

function untilAborted<T>(promise: Promise<T>, signal: AbortSignal): Promise<T> {
  return new Promise((resolve, reject) => {
    const cancel = () => reject(signal.reason)
    if (signal.aborted) cancel()
    else signal.addEventListener('abort', cancel, { once: true })
    void promise.then(resolve, reject).finally(() => signal.removeEventListener('abort', cancel))
  })
}

function afterPaint(signal: AbortSignal) {
  return new Promise<void>(resolve => {
    let frame = requestAnimationFrame(() => { frame = requestAnimationFrame(finish) })
    function finish() {
      cancelAnimationFrame(frame)
      signal.removeEventListener('abort', finish)
      resolve()
    }
    signal.addEventListener('abort', finish, { once: true })
  })
}

export function startReaderComments({ coordinate, section, locale, session, initialGuestPasskey, canWarm, signal }: ReadingComments) {
  const required = <T extends HTMLElement>(selector: string) => section.querySelector<T>(selector)!
  const list = required<HTMLOListElement>('[data-comment-list]')
  const heading = required<HTMLElement>('#article-comments-title')
  const status = required<HTMLElement>('[data-comment-status]')
  const paging = required<HTMLButtonElement>('[data-comment-paging]')
  const all = required<HTMLAnchorElement>('[data-comment-all]')
  const write = required<HTMLButtonElement>('[data-comment-write]')
  const signIn = required<HTMLElement>('[data-comment-sign-in]')
  const host = required<HTMLElement>('[data-comment-editor]')
  const loadingStatus = required<HTMLElement>('[data-comment-editor-loading]')
  const loadError = required<HTMLElement>('[data-comment-editor-error]')
  const retryEditor = required<HTMLButtonElement>('[data-comment-editor-retry]')
  const template = required<HTMLTemplateElement>('[data-comment-template]')
  const text = (key: PublicMessage, params?: Record<string, string | number>) => readingText(locale, key, params)
  const formatter = getMediumShortDateTimeFormatter(locale)
  const { id, publication } = coordinate
  let next: string | null = null
  let page: AbortController | undefined
  let pendingFragment: string | undefined
  let failed = false
  let writeEnabled = false
  let editorSpeculationAllowed = false
  let mounted: MountedEditor | undefined
  let composerShown = false
  let opening = false
  let editorAssets: { script: string; ready: boolean; promote: () => void; cancel: () => void } | undefined
  let hoverTimer: ReturnType<typeof setTimeout> | undefined
  let pendingIntent: EditorIntent | undefined
  let attempt = 0
  const deferredScript = document.querySelector<HTMLMetaElement>('meta[name=fsus-article-deferred-script]')?.content
  const deferredStyles = Array.from(document.querySelectorAll<HTMLMetaElement>('meta[name=fsus-article-deferred-style]'), meta => meta.content)
  const eligible = session.then(async current => {
    if (!current || current.expiresAt <= Date.now()) return null
    return commentEligibility(id, publication, signal).catch(() => null)
  })

  const policy = v3ModerationApi.publicCommentPolicy(id, signal).catch(() => null).then(value => {
    if (signal.aborted || !deferredScript) return false
    editorSpeculationAllowed = Boolean(value?.globalEnabled && value.articleMode !== 'readonly' && value.articleMode !== 'disabled')
    return Boolean(typeof WebAssembly !== 'undefined' && typeof crypto !== 'undefined'
      && value?.globalEnabled && value.allowAnonymous && value.articleAllowAnonymous !== false
      && value.articleMode !== 'closed' && value.articleMode !== 'disabled' && value.articleMode !== 'readonly')
  })

  function resourceLink(href: string, rel: 'stylesheet' | 'preload' | 'modulepreload') {
    const link = document.createElement('link')
    link.rel = rel
    if (rel === 'preload') link.as = 'style'
    link.href = href
    return link
  }

  function loadLinks(links: HTMLLinkElement[]) {
    // Append the styles in manifest order even if their transfers finish out of order.
    return Promise.all(links.map(link => new Promise<void>((resolve, reject) => {
      link.onload = () => resolve()
      link.onerror = () => reject(new Error('Comment editor asset unavailable'))
      document.head.append(link)
    })))
  }

  function nextEditorScript() {
    if (!deferredScript) throw new Error('Comment editor is unavailable')
    const script = new URL(deferredScript, location.origin)
    if (script.origin !== location.origin) throw new Error('Invalid comment editor origin')
    if (attempt) script.searchParams.set('retry', String(attempt))
    attempt++
    return script.href
  }

  function warmEditor(reason: 'hover' | 'focus' | 'idle') {
    if (!editorSpeculationAllowed || opening || mounted || editorAssets || !deferredScript || !canWarm() ||
        !document.createElement('link').relList.supports('modulepreload')) return
    const script = nextEditorScript()
    const links = [resourceLink(script, 'modulepreload'), ...deferredStyles.map(href => resourceLink(href, 'preload'))]
    for (const link of links) link.fetchPriority = 'low'
    const request = new AbortController()
    const active = AbortSignal.any([signal, request.signal, AbortSignal.timeout(editorTimeoutMs)])
    const flight = {
      script,
      ready: false,
      promote() {
        for (const link of links) link.fetchPriority = 'high'
      },
      cancel() {
        request.abort()
        for (const link of links) link.remove()
      },
    }
    performance.mark('fsus-article-editor-assets-start', { detail: reason })
    editorAssets = flight
    // Only one speculative transfer at a time. Leave remaining assets to the
    // editor if the reader has started another task or the tab is hidden.
    const prefetch = async () => {
      for (const link of links) {
        if (opening || active.aborted || !canWarm()) return
        await untilAborted(loadLinks([link]), active)
      }
      flight.ready = true
      performance.mark('fsus-article-editor-assets-ready', { detail: reason })
    }
    void prefetch().catch(() => {
      flight.cancel()
      if (editorAssets === flight) editorAssets = undefined
    })
  }

  async function loadEditor(active: AbortSignal, painted: Promise<void> | undefined) {
    const warming = editorAssets
    warming?.promote()
    const script = warming?.script ?? nextEditorScript()
    const urgent = warming ? undefined : resourceLink(script, 'preload')
    if (urgent) {
      performance.mark('fsus-article-editor-assets-start', { detail: 'click' })
      // Start the explicit download now, with the module's request credentials.
      urgent.as = 'script'
      urgent.crossOrigin = 'anonymous'
      document.head.append(urgent)
    }
    const styles = deferredStyles.map(href => resourceLink(href, 'stylesheet'))
    try {
      // Keep speculative styles unapplied and the module unevaluated until explicit activation.
      if (painted) await untilAborted(painted, active)
      active.throwIfAborted()
      performance.mark('fsus-article-editor-initialize')
      const [module] = await untilAborted(Promise.all([
        import(/* @vite-ignore */ script) as Promise<typeof import('./editor')>, loadLinks(styles),
      ]), active)
      if (!warming) performance.mark('fsus-article-editor-assets-ready', { detail: 'click' })
      active.throwIfAborted()
      return await module.mount(host, {
        ...coordinate,
        signal: active,
        writeEnabled,
        onChange(notice, commentId) {
          void load(false).then(() => {
            if (signal.aborted) return
            status.textContent = notice
            if (!commentId || commentId === parseTarget() || document.activeElement === document.body) heading.focus()
          })
        },
      })
    } catch (error) {
      for (const link of styles) link.remove()
      throw error
    } finally {
      urgent?.remove()
      warming?.cancel()
      if (editorAssets === warming) editorAssets = undefined
    }
  }

  async function activate(intent: EditorIntent) {
    if (opening || signal.aborted) return
    pendingIntent = intent
    const canTransferFocus = document.activeElement
    const keepFocus = () => document.activeElement === canTransferFocus || document.activeElement === document.body
    loadError.hidden = true
    retryEditor.hidden = true
    const deadline = new AbortController()
    const timeout = setTimeout(() => deadline.abort(new DOMException('Editor load timed out', 'TimeoutError')), editorTimeoutMs)
    const active = AbortSignal.any([signal, deadline.signal])
    let feedback: ReturnType<typeof setTimeout> | undefined
    opening = true
    try {
      if (!mounted) {
        host.setAttribute('aria-busy', 'true')
        let painted: Promise<void> | undefined
        const showLoading = () => { loadingStatus.textContent = text('comment.editorLoading') }
        if (editorAssets?.ready) feedback = setTimeout(showLoading, 120)
        else {
          showLoading()
          painted = afterPaint(active)
        }
        mounted = await untilAborted(loadEditor(active, painted), active)
      }
      active.throwIfAborted()
      mounted.setWriteEnabled(writeEnabled)
      mounted.open(intent, keepFocus())
      if (intent.kind === 'write' || intent.kind === 'reply') {
        composerShown = true
        write.hidden = true
      }
      pendingIntent = undefined
    } catch (error) {
      if (signal.aborted) return
      const timedOut = error instanceof DOMException && error.name === 'TimeoutError'
      loadError.textContent = text(timedOut ? 'comment.editorTimeout' : 'comment.editorFailed')
      loadError.hidden = false
      retryEditor.hidden = false
      if (keepFocus()) retryEditor.focus()
    } finally {
      clearTimeout(timeout)
      clearTimeout(feedback)
      opening = false
      loadingStatus.textContent = ''
      host.removeAttribute('aria-busy')
    }
  }

  function button(key: PublicMessage, run: () => void, classes = 'comment-action') {
    const control = document.createElement('button')
    control.type = 'button'
    control.className = classes
    control.textContent = text(key)
    control.addEventListener('click', run, { signal })
    return control
  }

  function parseTarget() {
    return /^#comment-([1-9][0-9]{0,18})$/.exec(location.hash)?.[1]
  }

  let loadGeneration = 0

  async function showWriteActions(initial: boolean, generation: number) {
    const [current, canWrite, anonAllowed] = await Promise.all([session, eligible, policy])
    if (signal.aborted || generation !== loadGeneration) return
    const signedIn = Boolean(current && current.expiresAt > Date.now())
    write.hidden = composerShown || !(deferredScript && signedIn && ((writeEnabled && canWrite) || anonAllowed))
    signIn.hidden = true
    if (!signedIn && (writeEnabled || anonAllowed)) {
      const passkey = await passkeyAvailable(signal, initial ? initialGuestPasskey() : undefined).catch(() => false)
      if (!signal.aborted && generation === loadGeneration && (writeEnabled || anonAllowed)) signIn.hidden = !passkey
    }
  }

  function branch(node: CommentNode, preview: CommentNode[], target?: string, contextOnly = false, threadOpen = true) {
    const item = template.content.firstElementChild!.cloneNode(true) as HTMLLIElement
    const at = <T extends HTMLElement>(selector: string) => item.querySelector<T>(selector)!
    const article = at<HTMLElement>('article')
    article.id = `comment-${node.id}`
    article.classList.toggle('is-deleted', node.deleted)
    if (node.id === target) {
      article.tabIndex = -1
      article.classList.add('is-target')
    }
    const author = at<HTMLElement>('.comment-author')
    author.textContent = node.author.displayName
    author.classList.toggle('is-muted', node.deleted || node.author.mode !== 'public')
    const badge = at<HTMLElement>('.comment-badge')
    if (!node.deleted) {
      if (node.author.badge === 'author' || node.author.badge === 'admin') {
        badge.hidden = false
        badge.textContent = text(node.author.badge === 'author' ? 'comment.badgeAuthor' : 'comment.badgeAdmin')
      } else if (node.author.mode !== 'public') {
        badge.hidden = false
        badge.textContent = text('comment.anonymous')
      }
    }
    const edited = at<HTMLElement>('.comment-meta-note')
    edited.hidden = !node.edited
    edited.textContent = text('comment.edited')
    const reply = at<HTMLElement>('.comment-reply-target')
    if (node.replyToAuthor) {
      reply.hidden = false
      reply.textContent = text('comment.replyTo', { name: node.replyToAuthor.displayName })
    }
    const link = at<HTMLAnchorElement>('.comment-time-link')
    link.href = `#comment-${node.id}`
    link.setAttribute('aria-label', text('comment.permalink'))
    const time = at<HTMLTimeElement>('time')
    time.dateTime = new Date(node.createdAt).toISOString()
    time.textContent = formatter.format(node.createdAt)
    const content = at<HTMLElement>('.comment-text')
    content.lang = node.author.language
    content.textContent = node.content
    const actions = at<HTMLElement>('.comment-actions')
    const replies = at<HTMLElement>('.comment-replies')
    replies.id = `comment-replies-${node.id}`

    if (!contextOnly && node.childCount > 0) {
      const children = replies.querySelector<HTMLOListElement>('ol')!
      children.classList.toggle('is-deep', node.depth >= 3)
      const seen = new Set<string>()
      let cursor = node.moreChildren ? preview.at(-1)?.id ?? null : null
      let done = !node.moreChildren && preview.length === node.childCount
      let reading = false
      let expanded = preview.length > 0
      const more = button('comment.moreReplies', () => void loadChildren(), 'comment-action comment-replies-more')
      const toggle = button('comment.showReplies', () => expand(!expanded))
      toggle.setAttribute('aria-controls', replies.id)
      const limit = replies.querySelector<HTMLElement>('.comment-limit-note')!
      const issue = replies.querySelector<HTMLElement>('.comment-replies-alert')!
      function expand(value: boolean) {
        expanded = value
        replies.hidden = !expanded
        toggle.setAttribute('aria-expanded', String(expanded))
        toggle.textContent = expanded ? text('comment.hideReplies') : text('comment.showReplies', { count: node.childCount })
        if (expanded && seen.size === 0) void loadChildren()
      }
      function appendChildren(nodes: CommentNode[]) {
        for (const entry of nodes) {
          if (seen.has(entry.id) || seen.size >= 300) continue
          children.append(branch(entry, [], target, false, threadOpen))
          seen.add(entry.id)
        }
        more.hidden = done || seen.size >= 300
        checkActions()
        limit.hidden = done || seen.size < 300
      }
      async function loadChildren() {
        if (reading || done || seen.size >= 300) return
        reading = true
        issue.hidden = true
        more.disabled = true
        try {
          const result = await comments.children(id, node, cursor, signal)
          if (signal.aborted) return
          cursor = result.cursor
          done = cursor === null
          appendChildren(result.items)
          more.textContent = text('comment.moreReplies')
        } catch {
          if (signal.aborted) return
          issue.hidden = false
          issue.textContent = text('comment.repliesFailed')
          more.hidden = false
          more.textContent = text('comment.retryReplies')
        } finally {
          reading = false
          more.disabled = false
        }
      }
      limit.textContent = text('comment.branchLimit')
      replies.append(more)
      actions.append(toggle)
      actions.hidden = false
      appendChildren(preview)
      expand(expanded)
      article.addEventListener('keydown', event => {
        if (event.target !== article || !['ArrowRight', 'ArrowLeft'].includes(event.key)) return
        event.preventDefault()
        expand(event.key === 'ArrowRight')
      }, { signal })
    }

    if (!node.deleted && deferredScript) {
      const add = (key: PublicMessage, kind: 'reply' | 'edit' | 'delete' | 'report') => {
        if (signal.aborted || !item.isConnected) return
        actions.append(button(key, () => void activate({ kind, node })))
        actions.hidden = false
      }
      if (threadOpen && node.depth < 32) void Promise.all([eligible, session, policy]).then(([value, current, anonAllowed]) => {
        if (value?.canReply || (anonAllowed && current && current.expiresAt > Date.now())) add('comment.reply', 'reply')
      })
      pendingActions.push({ node, add })
    }
    return item
  }

  // Batch ownership checks by the rendered set rather than requesting each comment separately.
  type ActionTarget = { node: CommentNode; add: (key: PublicMessage, kind: 'reply' | 'edit' | 'delete' | 'report') => void }
  const pendingActions: ActionTarget[] = []
  let actionBatch = false
  let reportAccess: Promise<boolean> | undefined
  function checkActions() {
    if (actionBatch || !pendingActions.length) return
    actionBatch = true
    queueMicrotask(async () => {
      actionBatch = false
      const nodes = pendingActions.splice(0)
      const current = await session
      const handle = current?.siteSessionId
      if (!handle || current.expiresAt <= Date.now() || signal.aborted) return
      reportAccess ??= commentReportingAvailable(handle, signal).then(() => true, () => false)
      void reportAccess.then(enabled => {
        if (enabled) for (const { add } of nodes) add('comment.report', 'report')
      })
      const candidates = nodes.filter(({ node }) => node.author.mode === 'public')
      if (candidates.length === 0) return
      const batches: ActionTarget[][] = []
      for (let start = 0; start < candidates.length; start += WireLimits.CommentAuthorBatchSize) {
        batches.push(candidates.slice(start, start + WireLimits.CommentAuthorBatchSize))
      }
      const results = await Promise.all(
        batches.map(batch => commentAuthorEligibility(id, batch.map(({ node }) => node.id), handle, signal).catch(() => null)),
      )
      if (signal.aborted) return
      const now = Date.now()
      for (let bi = 0; bi < batches.length; bi++) {
        const allowed = results[bi]
        if (!allowed) continue
        const owned = new Set(allowed.ids)
        for (const { node, add } of batches[bi]) {
          if (!owned.has(node.id)) continue
          add('comment.deleteMine', 'delete')
          if (allowed.editEnabled && now < node.createdAt + WireLimits.CommentAuthorEditWindowMinutes * 60_000) {
            add('comment.editMine', 'edit')
          }
        }
      }
    })
  }

  async function load(follow: boolean, initial = false) {
    if (follow && page) return
    const generation = ++loadGeneration
    page?.abort()
    const request = page = new AbortController()
    const active = AbortSignal.any([request.signal, signal])
    const target = parseTarget()
    // The initial root read also serves a jump to the comments heading.
    // Cursor pages never satisfy a request for the start of the list.
    pendingFragment = follow ? undefined : target ? location.hash : '#article-comments-title'
    if (!follow) {
      writeEnabled = false
      write.hidden = true
      signIn.hidden = true
      next = null
      list.replaceChildren()
      all.hidden = true
    }
    paging.hidden = true
    failed = false
    status.textContent = text('comment.loading')
    try {
      if (!follow && target) {
        const { context, writeEnabled: allowed } = await comments.context(id, target, active)
        if (active.aborted) return
        writeEnabled = allowed
        if (context) {
          const { ancestors, siblings, target: focused } = context
          const window = [...siblings, focused].sort((a, b) => a.id.length - b.id.length || (a.id > b.id ? 1 : -1))
          for (const node of [...ancestors, ...window]) {
            list.append(branch(node, [], target, true, node.depth === 0 || ancestors.some(root => root.id === node.rootId && !root.deleted)))
          }
          status.textContent = ''
          all.hidden = false
          document.getElementById(`comment-${focused.id}`)?.focus()
          return
        }
      }
      const result = await comments.roots(id, follow ? next : null, active)
      if (active.aborted) return
      writeEnabled = result.writeEnabled
      for (const root of result.items) {
        if (document.getElementById(`comment-${root.node.id}`)) continue
        list.append(branch(root.node, root.preview, target, false, !root.node.deleted))
      }
      next = result.cursor
      status.textContent = target ? text('comment.unavailable') : list.children.length ? '' : text('comment.empty')
    } catch {
      if (active.aborted) return
      failed = true
      status.textContent = text('comment.loadFailed')
    } finally {
      if (!active.aborted) {
        page = undefined
        pendingFragment = undefined
        paging.hidden = !failed && !next
        paging.textContent = text(failed ? 'comment.retry' : 'comment.more')
        mounted?.setWriteEnabled(writeEnabled)
        void showWriteActions(initial, generation)
        checkActions()
      }
    }
  }

  function cancelHover() {
    clearTimeout(hoverTimer)
    hoverTimer = undefined
  }
  // Pointer movement distinguishes actual hover from a stationary pointer over scrolling content.
  write.addEventListener('pointermove', event => {
    if (event.pointerType === 'mouse' && !hoverTimer && !editorAssets) hoverTimer = setTimeout(() => {
      hoverTimer = undefined
      warmEditor('hover')
    }, 80)
  }, { passive: true, signal })
  write.addEventListener('pointerleave', cancelHover, { signal })
  write.addEventListener('focus', () => { if (write.matches(':focus-visible')) warmEditor('focus') }, { signal })
  write.addEventListener('click', () => {
    cancelHover()
    void activate({ kind: 'write' })
  }, { signal })
  retryEditor.addEventListener('click', () => { if (pendingIntent) void activate(pendingIntent) }, { signal })
  paging.addEventListener('click', () => void load(Boolean(next)), { signal })
  window.addEventListener('hashchange', () => {
    if (parseTarget() || location.hash === '#article-comments-title') {
      mounted?.clearReply()
      if (location.hash !== pendingFragment) void load(false)
    }
  }, { signal })
  signal.addEventListener('abort', () => {
    cancelHover()
    editorAssets?.cancel()
    mounted?.dispose()
    loadingStatus.textContent = ''
    host.removeAttribute('aria-busy')
  }, { once: true })
  return { initial: Promise.all([load(false, true), policy]), settled: () => !page, warmEditor }
}
