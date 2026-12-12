# Web Build and End-to-End Validation

> **Role**: Frontend verification guide
> **Audience**: Frontend contributors, reviewers, and release engineers
> **Authority**: Authoritative frontend scripts live in `web/package.json` and `web/vite.config.ts`; automated Playwright smoke lives in `tests/web/`; serving integration lives in `src/http_public/public_and_media_endpoints.cpp`.

This guide defines the local and CI verification gates for changes touching `web/contracts/` or `web/src/`.

## 1. Unified Frontend Gate (`tools/test.py web`)

Run from repository root whenever modifying TypeScript contracts, Vue components, styles, or Vite configuration:

```sh
# Typecheck + Vite build + Playwright 4-quadrant smoke against isolated PG18 + fsusblog-server
python3 tools/test.py web

# Static frontend gate only (matches PR CI `web` job)
python3 tools/test.py web --skip-playwright
```

What this verifies:
- Strict TypeScript + Vue SFC checking via `vue-tsc --noEmit` (`typescript@6.0.2`).
- Fail-closed presence of all 7 bundled `@ozwasyd/fsusui@2.0.1` native Wasm assets inside `vite.config.ts`.
- The AEDS contract tests exercise frame boundaries, every header split, unaligned and incremental CRC updates, the 4 MiB payload limit, early stream cancellation, trailing and truncated data, and invalid UTF-8 inside V3 frames.
- Production Rollup bundle output into `web/dist/` with manual chunks (`authoring-model`, `diagram-primitives`) and zero private `@fsusui/*` leaks.
- Real Chromium rendering via `tests/web/run_web_e2e.py` + `tests/web/playwright.config.ts` + `tests/web/smoke.spec.ts` against an isolated PostgreSQL 18 + `fsusblog-server` serving `web/dist` across all four viewport/theme quadrants (`desktop-light`, `desktop-dark`, `mobile-light`, `mobile-dark`).
  The article checks cover a single ArticleDetail request started during lazy route loading and transferred to the view, cancellation when another route supersedes it, a readable body while the gallery waits or fails, gallery cancellation on navigation, explicit retry, and not-found handling.
  The public index checks cover snapshot-provided branding and compliance in both document languages, including zero startup SEO or compliance requests, fallback for missing or invalid metadata, and live refresh on restoration.
  The public search checks cover direct AEDS dispatch in server mode without loading the local-search module, result highlights, and a single restart when the publication generation changes.

## 2. Live Integration Against `fsusblog-server`

For interactive feature verification beyond the automated smoke suite, run `./tools/dev.sh --seed` (or `./tools/dev.sh --reset --seed --admin-session`) to boot an isolated `.dev-data/` PostgreSQL 18 cluster, seeded demo content (including ML-DSA-65 signed `.fstheme` packages and publication signing keys), `fsusblog-server`, and Vite HMR (`http://localhost:5173/`), or start `fsusblog-server` manually serving `FSUSBLOG_WEB_DIST_DIR="$(pwd)/web/dist"` / proxied through `cd web && pnpm dev`:

- **Public entry & SSR hydration**: Confirm `/`, `/archive`, `/search`, `/article/<id>`, `/about`, `/privacy`, `/guidelines`, `/copyright` render with matching SSR `<meta name="fsus-*">`, zero hydration mismatches, and active `/site-appearance/...` styles.
- Open a **long article** directly, delay the Markdown renderer, and verify that the server text remains readable. Select text or scroll to a passage before Vue mounts. Check the same selection or passage after takeover, then navigate away and back. With JavaScript disabled, check the complete article and its links.
- Open a long article with headings, links, and fenced code from the home page. After rendering completes, scroll to the final heading and paragraph. Confirm that the final link works and the print preview includes the end of the article.
- **AEDS binary inspection (dev mode)**: In browser DevTools console during `vite dev`, call `__fsusDebug.aeds(true)` (`web/src/devDebug.ts`) to log AEDS v2 binary frame types, byte lengths, and `X-Fsus-*` response headers in real time (stripped from production builds).
- **WebSocket wake streams**: Verify live inbox notifications over `WS /api/v2/notifications/inbox/wake`, `/api/v2/admin/identity/inbox/wake`, and `/api/v2/admin/identity/inbox/{id}/wake` (`fsus-inbox-wake.v2`).
- **V3 / V1-Fusion consoles**: Exercise `/admin/shield` (WAF rules, 8-provider security challenges, audit verify), `/admin/ops` (cluster, deployment fence, cache diagnostics, themes/fonts/Vault/plugins), and anonymous comment flows via `v3-zk-comments.ts` ensuring zero `Cookie`/`Authorization` headers leak on anonymous endpoints.

## 3. Rendered Visual & Responsive Acceptance

For any observable UI, layout, theme, or interaction change, static compilation (`typecheck` / `build`) is **not** sufficient acceptance. Run `python3 tools/test.py web` and inspect real rendered Chromium output across all four viewports/themes:

- **Desktop + Light mode** (`1280×800`)
- **Desktop + Dark mode** (`1280×800`)
- **Mobile + Light mode** (`390×844`)
- **Mobile + Dark mode** (`390×844`)

Verify:
1. Zero uncaught `pageerror`, zero unexpected console errors, zero unexpected `4xx`/`5xx` network responses, and zero broken Wasm/font/media loads.
2. Clean focus visibility, keyboard navigation, no horizontal overflow or clipped overlays on mobile, and clean locale switching (`zh-CN` / `en` via `contracts/site-locales.json`).
3. Keep Playwright/browser screenshots out of tracked repository docs; test traces land under gitignored `build/playwright-results/`.

## 4. CI & Nightly Coverage

- **PR & `main` CI (`.github/workflows/ci.yml`)**: The `web` job enforces `pnpm install --frozen-lockfile`, `vue-tsc --noEmit`, and `vite build` on every PR and push to `main`.
- **Nightly CI (`.github/workflows/nightly.yml`)**: The `web-playwright` job compiles `fsusblog-server`, installs Chromium, and executes the 4-quadrant Playwright suite against an isolated PostgreSQL 18 cluster. The release journeys register and use real browser Passkeys with a Chromium virtual authenticator, save and reload a draft, create a Canvas, check the authenticated Inbox WebSocket upgrade, and refresh Shield and Ops data. A separate reader journey registers, signs in, and submits a PQ anonymous comment, checking that the submission carries neither a cookie nor an authorization header. Follow the [Release Readiness Matrix](releases/readiness.md) for the frozen-commit acceptance gate.

## 5. Public Article SFC Pilot

The normal web gate runs the SFC contract fixtures and, with Playwright enabled, a disposable PG18 article pilot after the public smoke suite. The pilot test publishes through the standard authoring endpoint, seeds a two-page public comment tree, and exercises the canonical article route and a nested comment permalink. It checks escaped taxonomy links, managed cover and gallery retry, and verifies that only the ordinary Vue fallback requests ArticleDetail. In the standalone reader, a jump to the comments heading during the initial list read reuses that request and the initial Passkey availability hint. The check also follows a different permalink and returns to a fresh list. It also checks visible dwell read proof, keyboard navigation, the absence of speculative Vue requests, failure recovery, editor focus, submission, draft isolation, asset admission, retraction and rollback. It does not gate on absolute timings.

To measure paired production builds, build the web and native targets in the baseline and candidate checkouts. Start the runner from the candidate checkout with Chromium installed. Use the full commit SHAs and paths to each release's files.

```bash
python3 tests/web/run_article_pilot.py \
  --baseline-dist "$BASELINE_DIST" \
  --baseline-server "$BASELINE_SERVER" \
  --baseline-revision "$BASELINE_SHA" \
  --candidate-revision "$CANDIDATE_SHA" \
  --runs 3
```

The runner preserves the same article, comments, database and origin across paired variants and alternates the variant order. Each case uses production assets and Chromium at the four viewport and color-scheme combinations above. Cold visits use a fresh browser context. Warm visits repeat navigation with the same context and browser cache. LCP and JavaScript transfer come from browser performance entries, including script resources initiated through preload. The runner records both network transfer and encoded JavaScript bodies. Click-to-editable starts at the user's click and stops when the existing editor is focused and accepts input. The original route presents the textarea before that click, whereas the pilot loads its editor on intent. Review the timing with that difference in mind.

Review the screenshots, heading geometry, navigation, reading typography and keyboard behavior with the paired measurements. Report the build identities, browser version, environment, unresolved parity issues and cache/rollback results with the PR. Keep shared-runner timings outside CI pass criteria.

For cold LCP diagnostics, run `tests/web/article_pilot_performance.py` with the original and pilot production checkouts. Pass each build as `label=commit=checkout`. The optional optimized checkout adds a second paired comparison. The runner uploads a managed cover through authoring, publishes a separate cover-free article, and alternates both variants against a single disposable database per run. A/A pairs restart the original pilot twice and use a fresh browser context for each visit.

```bash
python3 tests/web/article_pilot_performance.py \
  --baseline "legacy=$BASELINE_SHA=$BASELINE_CHECKOUT" \
  --pilot "original=$PILOT_SHA=$PILOT_CHECKOUT" \
  --optimized "optimized=$OPTIMIZED_SHA=$OPTIMIZED_CHECKOUT" \
  --rounds 3 --calibration-rounds 2 --throttled --proof \
  --output build/article-pilot-cold
python3 tests/web/summarize_article_pilot.py build/article-pilot-cold
```

The invoking checkout supplies the fixture server, CLI and Playwright. Each revision uses its exact locked frontend dependencies and its production native build. The cold trace records the browser's LCP elements and URLs, navigation TTFB, resource timings and desktop navigation geometry. The optional CDP profile is 4 Mbit/s in each direction with 40 ms of added latency. The editor exercise times immediate activation and separate 250 ms hover and keyboard focus intents. Keep the raw observations and A/A spread alongside the paired summary.
