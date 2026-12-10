export function buildTypingPreview(keys: Iterable<string>) {
  const characters: string[] = []
  const deletions = new Map<number, number>()

  for (const key of keys) {
    if (key !== 'backspace') {
      characters.push(key === 'space' ? ' ' : key === 'enter' ? '\n' : key)
      continue
    }

    const previousEnd = characters.length
    if (previousEnd === 0) {
      deletions.set(0, (deletions.get(0) ?? 0) + 1)
      continue
    }

    characters.pop()
    const removedBoundary = deletions.get(previousEnd) ?? 0
    deletions.delete(previousEnd)
    deletions.set(characters.length, (deletions.get(characters.length) ?? 0) + removedBoundary + 1)
  }

  return { characters, deletions }
}
