import { test } from 'node:test'
import assert from 'node:assert/strict'
import { setTimeout as sleep } from 'node:timers/promises'
import { LatestCorrectionQueue } from '../src/correctionQueue.ts'

test('continuous updates send snapshots without overlapping inference', async () => {
  const seen = []
  let release
  const blocked = new Promise(resolve => { release = resolve })
  const queue = new LatestCorrectionQueue(async value => {
    seen.push(value)
    if (value === 'first') await blocked
  }, assert.fail, 5)
  queue.submit('first')
  await sleep(20)
  assert.deepEqual(seen, ['first'])
  queue.submit('middle')
  queue.submit('latest')
  await sleep(20)
  assert.deepEqual(seen, ['first'])
  release()
  await sleep(20)
  assert.deepEqual(seen, ['first', 'latest'])
  queue.dispose()
})

test('errors allow later real snapshots and dispose stops pending work', async () => {
  const seen = [], errors = []
  const queue = new LatestCorrectionQueue(async value => {
    seen.push(value)
    if (value === 'bad') throw new Error('model unavailable')
  }, error => errors.push(error.message), 5)
  queue.submit('bad')
  await sleep(20)
  queue.submit('good')
  await sleep(20)
  assert.deepEqual(seen, ['bad', 'good'])
  assert.deepEqual(errors, ['model unavailable'])
  queue.submit('discarded')
  queue.dispose()
  await sleep(20)
  assert.deepEqual(seen, ['bad', 'good'])
})

test('clearing a recording discards its pending snapshot', async () => {
  const seen = []
  const queue = new LatestCorrectionQueue(async value => { seen.push(value) }, assert.fail, 5)
  queue.submit('old recording')
  queue.clearPending()
  await sleep(20)
  assert.deepEqual(seen, [])
  queue.dispose()
})
