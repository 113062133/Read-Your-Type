import { Fragment, useEffect, useMemo, useRef, useState } from 'react'
import { LatestCorrectionQueue } from './correctionQueue'
import {
  buildTypingPreview,
  countMatchedSequenceKeys,
  FULL_39_TEST_SEQUENCE,
  keysToText,
  parseReferenceTokens,
} from './typingPreview'

type Guess = { key: string; prob: number }
export type KeyResult = Guess & { t: number; uncertain: boolean; top: Guess[] }
export type Decision = KeyResult & {
  status: 'accepted' | 'non_key' | 'low_key_confidence' | 'nearby_key'
  output_key: string | null
}
export type RecordingResult = { n_keys: number; keys: KeyResult[]; decisions: Decision[] }

const rejectedLabels = {
  non_key: '略過 · 非按鍵',
  low_key_confidence: '略過 · 弱峰信心不足',
  nearby_key: '略過 · 與附近按鍵太近',
}

function DecisionTable({ rows, showDecision }: { rows: KeyResult[]; showDecision: boolean }) {
  return (
    <div className="table-scroll">
      <table aria-label={showDecision ? '全部判斷' : '只看按鍵'}>
        <thead>
          <tr>
            <th>時間</th>
            <th>{showDecision ? '模型判斷' : '按鍵'}</th>
            <th>信心</th>
            <th>其他候選</th>
            {showDecision && <th>處理結果</th>}
          </tr>
        </thead>
        <tbody>
          {rows.map((row, index) => {
            const decision = showDecision ? row as Decision : null
            return (
              <tr key={`${row.t}-${index}`}>
                <td>{row.t.toFixed(3)} 秒</td>
                <td>{row.key}</td>
                <td>{Math.round(row.prob * 100)}%{row.uncertain ? '（低）' : ''}</td>
                <td>{row.top.slice(1).map((guess) => `${guess.key} (${Math.round(guess.prob * 100)}%)`).join('、') || '—'}</td>
                {decision && (
                  <td className={decision.status === 'accepted' ? 'decision-accepted' : undefined}>
                    {decision.status === 'accepted'
                      ? (decision.output_key === decision.key ? '已輸出' : `已輸出為 ${decision.output_key}`)
                      : rejectedLabels[decision.status]}
                  </td>
                )}
              </tr>
            )
          })}
        </tbody>
      </table>
    </div>
  )
}

function TypingPreview({ keys }: { keys: KeyResult[] }) {
  const tokens = buildTypingPreview(keys.map(({ key }) => key))
  return (
    <>
      <div className="typing-preview" role="region" aria-label="辨識文字" tabIndex={0}>
        {tokens.map((key, i) => (
          <Fragment key={i}>
            {key === 'space' ? <span className="typing-space">{' '}</span>
              : key === 'enter' ? <span className="typing-enter" aria-label="Enter" />
                : key === 'backspace' ? <span className="typing-deletion" data-marker="⌫" aria-label="Backspace" />
                  : key}
          </Fragment>
        ))}
        <span className="typing-caret" aria-hidden="true" />
      </div>
      <p className="typing-legend">␣ 空白、↵ Enter、⌫ Backspace</p>
    </>
  )
}

export function RecognitionResults({ result, live = false }: { result: RecordingResult; live?: boolean }) {
  type Snapshot = { keys: KeyResult[]; profile: string }
  const [correction, setCorrection] = useState<{ source: string; text: string; count: number; profile: string } | null>(null)
  const [correcting, setCorrecting] = useState(false)
  const [correctionError, setCorrectionError] = useState('')
  const [profile, setProfile] = useState(() => /Mac/.test(navigator.platform) ? 'mac' : 'windows')
  const [automatic, setAutomatic] = useState(true)
  const queue = useRef<LatestCorrectionQueue<Snapshot> | null>(null)
  const source = JSON.stringify(result.keys)
  useEffect(() => {
    if (!automatic) return
    let active = true
    const worker = new LatestCorrectionQueue<Snapshot>(async ({ keys, profile: selectedProfile }) => {
      if (!active) return
      setCorrecting(true)
      setCorrectionError('')
      try {
        if (keys.some(k => !k.top || k.top.length < 3)) {
          throw new Error('辨識結果缺少真實 Top-3，無法送出校正。')
        }
        const response = await fetch('/api/correct-text', {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ original_text: keysToText(keys.map(k => k.key)), profile: selectedProfile,
            events: keys.map(k => ({ key: k.key, top: k.top.slice(0, 3) })) }),
        })
        const data = await response.json()
        if (!response.ok) throw new Error(typeof data.detail === 'string' ? data.detail : '校正輸入格式不符')
        if (active) setCorrection({ source: JSON.stringify(keys), text: data.corrected_text,
          count: keys.length, profile: selectedProfile })
      } finally { if (active) setCorrecting(false) }
    }, error => { if (active) setCorrectionError(error instanceof Error ? error.message : '校正失敗') })
    queue.current = worker
    return () => { active = false; worker.dispose(); queue.current = null }
  }, [automatic])
  useEffect(() => {
    const keys: KeyResult[] = JSON.parse(source)
    if (automatic && keys.length && keysToText(keys.map(k => k.key)).length) {
      queue.current?.submit({ keys, profile })
    } else queue.current?.clearPending()
  }, [source, profile, automatic])
  const visibleCorrection = correction?.profile === profile &&
    JSON.stringify(result.keys.slice(0, correction.count)) === correction.source ? correction : null
  const [showAll, setShowAll] = useState(false)
  const [referenceInput, setReferenceInput] = useState('')
  const rows = showAll ? result.decisions : result.keys

  const expectedTokens = useMemo(() => parseReferenceTokens(referenceInput), [referenceInput])
  const predictedTokens = useMemo(() => result.keys.map((k) => k.key), [result.keys])
  const correctCount = useMemo(
    () => countMatchedSequenceKeys(expectedTokens, predictedTokens),
    [expectedTokens, predictedTokens],
  )
  const judgedCount = result.n_keys
  const precisionPct = judgedCount > 0 ? ((correctCount / judgedCount) * 100).toFixed(1) : '0.0'
  const recallPct = expectedTokens.length > 0 ? ((correctCount / expectedTokens.length) * 100).toFixed(1) : '0.0'

  return (
    <section aria-label="辨識結果">
      <h2>辨識結果</h2>
      <p role="status">共 {result.n_keys} 下按鍵</p>
      <TypingPreview keys={result.keys} />
      <div aria-label="本地文字校正">
        <label><input type="checkbox" checked={automatic} onChange={e => {
          setAutomatic(e.target.checked); setCorrecting(false)
        }} />自動轉送 Qwen 校正</label>
        <select aria-label="校正模型" value={profile} onChange={e => { setProfile(e.target.value); setCorrection(null) }} disabled={correcting}>
          <option value="windows">Windows · Qwen3-0.6B</option>
          <option value="mac">Mac Apple Silicon · Qwen2.5-7B (4-bit)</option>
        </select>
        {automatic && <p role="status">{correcting ? 'Qwen 校正中…' : '辨識結果更新後自動校正'}</p>}
        {visibleCorrection && <p aria-label="校正文字">校正文字（前 {visibleCorrection.count} 下）：{visibleCorrection.text}</p>}
        {correctionError && <p role="alert">{correctionError}</p>}
        <p>參考 Top-3 與英文上下文，可補字或改成其他相近字。上方原始辨識與準確率維持原值。</p>
      </div>
      <div className="accuracy-box" aria-label="判斷正確率對照">
        <label htmlFor={live ? 'ref-keys-live' : 'ref-keys-upload'}>
          對照實際輸入按鍵（計算「判斷正確 / 判斷」百分比）
        </label>
        <input
          id={live ? 'ref-keys-live' : 'ref-keys-upload'}
          type="text"
          value={referenceInput}
          placeholder="輸入實際打的字（空白＝␣，也可用下方按鈕插入 ↵ / ⌫ 或套用 39 鍵測試序列）"
          onChange={(event) => setReferenceInput(event.target.value)}
        />
        <div className="prompt-presets">
          <button type="button" onClick={() => setReferenceInput(FULL_39_TEST_SEQUENCE)}>
            套用 39 鍵測試序列（a-z 1-0 ␣↵⌫）
          </button>
          <button type="button" onClick={() => setReferenceInput((v) => v + '␣')}>+ ␣ Space</button>
          <button type="button" onClick={() => setReferenceInput((v) => v + '↵')}>+ ↵ Enter</button>
          <button type="button" onClick={() => setReferenceInput((v) => v + '⌫')}>+ ⌫ Backspace</button>
          {referenceInput && (
            <button type="button" onClick={() => setReferenceInput('')}>清空</button>
          )}
        </div>
        {expectedTokens.length > 0 && (
          <p className="accuracy-stats" role="status">
            <strong>判斷正確 / 判斷：{correctCount} / {judgedCount}（{precisionPct}%）</strong>
            <span> · 實際按鍵命中：{correctCount} / {expectedTokens.length}（{recallPct}%）</span>
          </p>
        )}
      </div>
      <div className="result-views" role="group" aria-label="結果檢視">
        <button type="button" aria-pressed={!showAll} onClick={() => setShowAll(false)}>只看按鍵</button>
        <button type="button" aria-pressed={showAll} onClick={() => setShowAll(true)}>
          全部判斷（{result.decisions.length}）
        </button>
      </div>
      {rows.length > 0
        ? <DecisionTable rows={rows} showDecision={showAll} />
        : <p>{showAll
          ? (live ? '目前沒有送進模型的片段。' : '這段錄音沒有送進模型的片段。')
          : (live ? '目前沒有辨識出的按鍵。' : '這段錄音沒有辨識出的按鍵。')}</p>}
    </section>
  )
}
