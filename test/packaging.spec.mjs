/**
 * Packaging receipts: what the published artifact needs, asserted at test time.
 */
import assert from 'node:assert/strict'
import { readFileSync, existsSync } from 'node:fs'
import { dirname, join, resolve } from 'node:path'
import { fileURLToPath } from 'node:url'
import test from 'node:test'

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), '..')
const manifest = JSON.parse(readFileSync(join(ROOT, 'package.json'), 'utf8'))

function bareSpecifiers(source) {
  const specifiers = new Set()
  const patterns = [
    /(?:^|[\s;{])(?:import|export)\s[^'"]*?from\s*['"]([^'"]+)['"]/g,
    /(?:^|[\s;(=])(?:import|require)\s*\(\s*['"]([^'"]+)['"]\s*\)/g,
    /(?:^|[\s;{])import\s*['"]([^'"]+)['"]/g,
  ]
  for (const pattern of patterns) {
    for (const match of source.matchAll(pattern)) specifiers.add(match[1])
  }
  return [...specifiers].filter((s) => !s.startsWith('.') && !s.startsWith('/') && !s.startsWith('node:'))
}

const built = readFileSync(join(ROOT, 'lib', 'index.js'), 'utf8')

test('the package identifies the plugin and ships a built entry', () => {
  assert.equal(manifest.name, '@argszero/dsh-side-request-budget')
  assert.equal(manifest.main, 'lib/index.js')
  assert.ok(existsSync(join(ROOT, 'lib', 'index.js')), 'lib/index.js must be built')
  assert.ok(existsSync(join(ROOT, 'lib', 'index.d.ts')), 'lib/index.d.ts must be built')
  assert.ok(manifest.files.includes('lib/index.js'))
  assert.ok(manifest.files.includes('lib/index.d.ts'))
})

test('the shipped entry has no runtime dependency at all', () => {
  assert.deepEqual(bareSpecifiers(built), [], 'both imports are type-only and erased by tsc')
})

test('the shipped entry exports named declarations, not a default export', () => {
  assert.match(built, /\bexport\s+(?:function|const)\s+apply\b/)
  assert.match(built, /\bexport\s+(?:function|const)\s+name\b/)
  assert.match(built, /\bexport\s+(?:function|const)\s+inject\b/)
  assert.match(built, /\bexport\s+(?:function|const)\s+Config\b/)
  assert.doesNotMatch(built, /\bexport\s+default\b/)
})

test('the dsh bundle patch exists and mounts this package by name and id', () => {
  assert.equal(manifest.dsh?.bundle?.patch, './cordis.patch.yml')
  const patch = readFileSync(join(ROOT, 'cordis.patch.yml'), 'utf8')
  assert.match(patch, /id:\s*side-request-budget/)
  assert.match(patch, /name:\s*'@argszero\/dsh-side-request-budget'/)
})

test('the engines range covers the reported lines', () => {
  assert.equal(manifest.engines?.dsh, '>=0.2.2-rc.1 <0.2.3-0 || >=0.2.3-alpha.1 <0.3.0-0 || >=0.3.0-rc.1 <0.4.0-0 || >=0.4.0-alpha.1 <0.4.1-0')
})

test('the README names the discussions it answers and the install channel that exists', () => {
  const readme = readFileSync(join(ROOT, 'README.md'), 'utf8')
  assert.match(readme, /discussions\/15703/)
  assert.match(readme, /discussions\/15651/)
  assert.match(readme, /discussions\/16054/)
  assert.match(readme, /dsh plugin --profile <profile> add github:argszero\/dsh-side-request-budget#v0\.3\.0/)
  assert.doesNotMatch(readme, /npm install @argszero\/dsh-side-request-budget/)
})
