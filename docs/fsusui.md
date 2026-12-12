# FsusUI Frontend Integration and TypeScript Contracts

> **Role**: Frontend architecture and integration guide
> **Audience**: Frontend engineers and full-stack contributors
> **Authority**: Implemented in `web/package.json`, `web/vite.config.ts`, `web/src/main.ts`, `web/src/adminWorkspaceRoutes.ts`, and `web/contracts/`.

The FsusBlogV3 web client lives under `web/` as a Vue 3.5 / TypeScript application (`web/src/`) paired with shared binary/AEDS TypeScript contracts (`web/contracts/`, importing cross-stack JSON schemas directly from root `contracts/`). It consumes the published `@ozwasyd/fsusui@2.0.1` npm package via public ESM entry points only, including its bundled native WebAssembly assets.

## 1. Stack & `@ozwasyd/fsusui@2.0.1` Consumption

Defined in [`web/package.json`](../web/package.json):

- **Core Runtime**: `vue@3.5.32`, `vue-router@4.6.4`, `vite@7.3.1`, `typescript@6.0.2`, `vue-tsc@3.2.6`, `sass@1.99.0`, package manager `pnpm@10.33.0`.
- **UI & Rich Rendering**: `@ozwasyd/fsusui@2.0.1`, `@fontsource/google-sans@5.2.1`, and optional Markdown peer renderers `katex@0.17.0`, `mermaid@11.17.2`, and `shiki@4.6.0`.
- **Public Entry Points Only**: Imports strictly from documented package subpaths:
  - `@ozwasyd/fsusui`
  - `@ozwasyd/fsusui/styles/fsus.css`, `@ozwasyd/fsusui/styles/markdown.css`
  - `@ozwasyd/fsusui/theme`
  - `@ozwasyd/fsusui/locale` (`en`, `zhCN`)
  - `@ozwasyd/fsusui/icons`
  - `@ozwasyd/fsusui/markdown` (`FsusMarkdownRenderer`, `FsusMarkdownEditor`, `createMarkdownOutlineModel`, `createMarkdownSourceCoordinateMap`, `renderMarkdownResultWithRuntime`)
  - `@ozwasyd/fsusui/wasm` (`initMarkdownRuntime`, `resolveMarkdownAsset`)
  - `@ozwasyd/fsusui/render-pipeline` (`provideFsusRenderPipelineContext`). Public articles select the synchronous strategy within the Markdown reader so that find, fragment links, assistive technology, and printing can reach the complete document.
  - Never import private internals (`@fsusui/*`) or forge `--el-*` legacy tokens.

### Fail-Closed Bundled Native Wasm Gate (`web/vite.config.ts`)

At Vite startup and build time, `vite.config.ts` resolves `@ozwasyd/fsusui/package.json` and verifies all **7** bundled native Wasm assets exist inside `@ozwasyd/fsusui/dist/wasm`:

1. `ep_wasm.mjs`
2. `ep_wasm.wasm`
3. `markdown_basic.js`
4. `markdown_basic.wasm`
5. `markdown_simd.js`
6. `markdown_simd.wasm`
7. `markdown-heavy-feature-frame.mjs`

If any asset is missing, Vite throws immediately and aborts the build. `optimizeDeps.exclude` keeps `@ozwasyd/fsusui`, `@ozwasyd/fsusui/markdown`, and `@ozwasyd/fsusui/wasm` out of esbuild pre-bundling, sets `import.meta.env.FSUS_MARKDOWN_NATIVE = true`, and defines two explicit Rollup manual chunks (`authoring-model` and `diagram-primitives`) to isolate authoring state and diagram dependencies cleanly.

Once the Vue article view accepts its ArticleDetail and has no retained server-rendered body, supported browsers can preload the same-origin Markdown Wasm asset before the renderer asks for it. The view uses the public FsusUI asset resolver and a WebAssembly SIMD feature check, and only adds the hint once per page. WebKit uses the normal loader because the preload and the renderer fetch can each transfer the full Wasm file. FsusUI owns runtime initialization and the safe rendering fallback.

In the Vue article view, heading navigation preserves the current comment list, expanded replies and pending reads. Changing the article, publication or comment permalink still reloads the appropriate list or context. Explicit retries and successful mutations still refresh comments. Reply and edit controls continue to respond to the full route and identity changes.

## 2. Vite Dev Server Integration (`vite.config.ts`)

Running `pnpm --dir web dev` binds `localhost:5173` (`FSUS_WEB_PORT`, `strictPort: true`) and proxies backend traffic to `http://127.0.0.1:5080` (`FSUS_SERVER_URL`, `changeOrigin: false`):

- **Proxied Prefixes**: `/api` (with `ws: true` for WebSocket wake streams), `/public-media`, `/site-appearance`, `/manifest.webmanifest`, `/integrity`, `/feed`, `/sitemap.xml`, `/sitemap`, `/robots.txt`, and `/health`.
- **`syncServerHeadMeta()` Plugin**: Uses `AsyncLocalStorage` to forward the incoming `Host` header to `fsusblog-server` (400 ms timeout), scraping `<meta name="fsus-*">`, `/site-appearance/...` stylesheets, manifest, icons (falling back to `defaultDevIconTags`), and SSR `<!--fsus-public-content-->` markup for `/about`, `/privacy`, `/guidelines`, and `/copyright` into `index.html`.
- **`companionLoopback()` Plugin**: Bridges TCP between `127.0.0.1` and `::1` on the Vite port so `localhost` WebAuthn Passkey RP ID resolution works reliably regardless of browser IPv4/IPv6 preference.

## 3. SPA Route Map & Boot Sequence

Defined in `web/src/main.ts` and `web/src/adminWorkspaceRoutes.ts`:

- **Public Routes**: `/` (`home`), `/archive`, `/search`, `/category/:id(\d+)`, `/tag/:id(\d+)`, `/article/:id(\d+)`, `/about`, `/privacy`, `/guidelines`, `/copyright`, `/login`, `/register`, `/subscribe`.
- **Reader Account Routes**: `/user` (redirects to `/user/identity/mfa`), `/user/identity/mfa` (`security`), `/user/messagebox` (`messages`), `/user/comments` (`own-comments`). Signed-in administrators on admin-enabled nodes (`canAuthor`) are automatically redirected from `/user/*` to the corresponding tab under `/admin/identity?tab=credentials|comments|messages` (falling back fail-closed to `/user/*` when `FSUSBLOG_ADMIN_ENABLED=0`).
- **Admin Workspace Routes**:
  - `/admin` redirects to `/admin/site`.
  - Seven workspace sections rendered by `AdminIdentity.vue`: `/admin/site`, `/admin/analytics`, `/admin/articles`, `/admin/interaction`, `/admin/shield`, `/admin/ops`, `/admin/identity` (unified administrator & account hub via `AdminAccountWorkspace.vue` with `overview`, `credentials`, `comments`, and `messages` tabs).
  - Dedicated authoring & asset views: `/admin/canvas`, `/admin/canvas/:id`, `/admin/assets` (`private-media`), `/admin/articles/write`, `/admin/articles/workspace`, `/admin/articles/edit/:id(\d+)`.
  - Catch-all `/:missing(.*)*` -> `NotFound.vue`.
- **Boot Sequence**: Theme synchronization -> optional dev AEDS inspector (`devDebug.ts`) -> `router.isReady()` -> `installV3RumTelemetry(router)` -> `captureInitialSitePage()` -> `preloadPublicEntry()` -> `app.mount('#app')`.

## 4. Production Serving from `fsusblog-server`

After `pnpm --dir web build`, point `fsusblog-server` to `web/dist` via `FSUSBLOG_WEB_DIST_DIR` (or alias `FSUSBLOG_WEB_DIST`). When unset, `fsusblog-server` automatically probes `{web,../web,../../web}/dist/index.html` and falls back to `public/favicon.ico`. `fsusblog-server` injects live capability `<meta name="fsus-*">`, SEO tags, active signed appearance `<link rel="stylesheet">`, and SSR content directly into the HTML shell.

## 5. TypeScript Contract Layer (`web/contracts/`)

`web/contracts/` contains:
- **Freestanding Wasm32 PQC & Device Key Layer**: `pq-crypto.generated.ts` (built from `wasm/pq_wasm.cpp` via `tools/build_wasm.py` — FIPS 204 ML-DSA-65 keygen/sign/verify, FIPS 180-4 SHA-384, batched SHA-384 PoW) and `pq-device-key.ts` (per-device ML-DSA-65 keypair with 32 B seed wrapped under a non-extractable WebCrypto `AES-256-GCM` key in IndexedDB `fsus-pq-device-keys`, automatically attaching `X-Fsus-Device-Pq-*` headers across Passkey, Step-Up, and Recovery flows).
- **V2 AEDS Binary Contracts**: `wire.generated.ts` (matching root `contracts/wire.schema.json`), `aeds.ts`, `binary.ts`, `bounded-stream.ts`, `client.ts`, `pod-record.ts`, `pow.ts` + `pow.worker.ts`, `local-search.ts` + `search-analyzer.ts`, and per-domain V2 clients (`public-articles.ts`, `article-publication-proof.ts` with ML-DSA-65 & SHA-384 verification, `passkey.ts`, `mfa.ts` with TOTP `SHA-512`, `authoring-workspace.ts`, `canvas-graph.ts`, `comment-write.ts`, `inbox.ts`, etc.).
- **AEDS response path**: `client.ts` and `v3-transport.ts` share `readFrame` from `aeds.ts`. It validates the header before buffering more data and checks the final length, CRC and EOF. `aeds-crc.ts` starts asynchronous compilation for a declared payload of at least 8 KiB or after processing that much eligible data. Once ready, inputs of at least 256 bytes use an independent WebAssembly SIMD128 kernel with a fixed 8 KiB table and a 56 KiB scratch region in one page. It folds 128-byte blocks with a shared SIMD mask and wipes the used scratch after each call. Both Wasm entry points use the byte decoder in `wasm-bytes.ts`, which prefers `Uint8Array.fromBase64` and falls back to an indexed copy of `atob` output. The decoder imports neither kernel. JavaScript handles small inputs, initialization and environments that lack SIMD or block WebAssembly. Run `python3 tools/generate_web_wasm.py` to regenerate both `aeds-crc.generated.ts` and `wasm-accel.generated.ts`.
- **6 V3 / V1-Fusion Extension Modules (`v3-*.ts`)**:

| Module | Scope |
| --- | --- |
| `v3-transport.ts` | `v3Request`, `v3DownloadBlob`, `v3UploadRaw`, `encodeV3JsonFrame` — wraps/unwraps strict JSON inside AEDS `FrameType.EmptySuccess`, enforces bounded stream cap (`HeaderSize + MaxPayloadBytes`), `redirect: 'error'`, and `FrameType.ApiError` decoding |
| `v3-extensions.ts` | JS/Lua plugin CRUD & hook test, theme/font registries & activations, customization profiles/publish, article templates, pins, prepublish checks, preview, bulk ZIP/Markdown export & import, Article Vault sync |
| `v3-moderation.ts` | Public comment policy (`credentials: 'omit'`), moderation overview/runtime/global/regional state, Aho-Corasick dictionaries (reload/enable/disable/rollback), anti-spam model & replay preview, per-article & per-thread comment policies |
| `v3-ops.ts` | Cluster nodes/status/drain, Blue/Green deployment fence (`activate`/`drain`/`toggle-readonly`), L1/L2 cache diagnostics & actions, ops health/backup/dangerous-ops policy, integrity check & fix, analytics/stats, RUM Web Vitals beacons (`keepalive: true`) |
| `v3-security.ts` | WAF overview/options/rollback, custom rules CRUD, CIDR allow/blocklists, crawler range sync, simulator, risk events/reset, 8-provider security challenge issue/verify/cancel, client-side `solveV3PowSha384` (Wasm SHA-384 batched solver), persistent HMAC-SHA384 + ML-DSA-65 hash-chained audit & checkpoints |
| `v3-zk-comments.ts` | Client-side ML-DSA-65 (via `pq-crypto.generated.ts` Wasm) & SHA-384 mix-pool anonymous credential request/collect/verify, ML-DSA-65 self-management keypair generation & challenge signing, anonymous credential root/circuit/issuer/revocation APIs, credential-free anonymous ticket/comment/management/report APIs, admin nullifier/revocation governance |
