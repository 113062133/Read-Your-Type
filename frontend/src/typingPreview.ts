export const FULL_39_TEST_SEQUENCE = 'abcdefghijklmnopqrstuvwxyz1234567890␣↵⌫'

const VALID_SINGLE_CHARS = new Set('abcdefghijklmnopqrstuvwxyz0123456789')

export function buildTypingPreview(keys: Iterable<string>) {
  return Array.from(keys)
}

export function keysToText(keys: Iterable<string>): string {
  const characters: string[] = []
  for (const key of keys) {
    if (key === 'backspace') characters.pop()
    else characters.push(key === 'space' ? ' ' : key === 'enter' ? '\n' : key)
  }
  return characters.join('')
}

export function parseReferenceTokens(text: string): string[] {
  const tokens: string[] = []
  const lower = text.toLowerCase()
  for (const ch of lower) {
    if (VALID_SINGLE_CHARS.has(ch)) {
      tokens.push(ch)
    } else if (ch === ' ' || ch === '␣') {
      tokens.push('space')
    } else if (ch === '\n' || ch === '\r' || ch === '↵') {
      tokens.push('enter')
    } else if (ch === '⌫' || ch === '\b') {
      tokens.push('backspace')
    }
  }
  return tokens
}

export function countMatchedSequenceKeys(expected: string[], predicted: string[]): number {
  const m = expected.length
  const n = predicted.length
  if (!m || !n) return 0
  let prev = new Uint16Array(n + 1)
  let curr = new Uint16Array(n + 1)
  for (let i = 1; i <= m; i++) {
    curr.fill(0)
    const target = expected[i - 1]
    for (let j = 1; j <= n; j++) {
      if (target === predicted[j - 1]) {
        curr[j] = prev[j - 1] + 1
      } else {
        curr[j] = prev[j] >= curr[j - 1] ? prev[j] : curr[j - 1]
      }
    }
    const tmp = prev
    prev = curr
    curr = tmp
  }
  return prev[n]
}
