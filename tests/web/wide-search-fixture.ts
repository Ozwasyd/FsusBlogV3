import { readFile } from 'node:fs/promises'
import { createRequire } from 'node:module'
import { join, resolve } from 'node:path'
import type { Route } from '@playwright/test'

const sourceRoot = resolve(__dirname, '../../web')
const compiler = createRequire(join(sourceRoot, 'package.json'))('typescript') as typeof import('typescript')
export const origin = 'http://127.0.0.1:53773'

// Exercise the production module graph in Chromium without a test entry in the app.
export async function serveSearchModule(route: Route, path: string) {
  if (/^\/contracts\/search-(lexicon|sc-tc-map)\.json$/.test(path))
    return route.fulfill({ path: join(sourceRoot, '..', path.slice(1)), contentType: 'application/json' })
  if (!/^\/(?:src|contracts)\/[\w.-]+\.ts$/.test(path)) return route.abort()
  const file = join(sourceRoot, path.slice(1))
  const source = await readFile(file, 'utf8')
  const { outputText } = compiler.transpileModule(source, {
    fileName: file,
    compilerOptions: { target: compiler.ScriptTarget.ES2022, module: compiler.ModuleKind.ESNext },
  })
  return route.fulfill({ contentType: 'text/javascript', body: outputText })
}
