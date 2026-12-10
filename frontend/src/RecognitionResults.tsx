import { Fragment, useState } from 'react'
import { buildTypingPreview } from './typingPreview'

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

function DeletionMark({ count }: { count: number | undefined }) {
  if (!count) return null
  return <span className="typing-deletion" data-marker={count === 1 ? '⌫' : `⌫×${count}`} />
}

function TypingPreview({ keys }: { keys: KeyResult[] }) {
  const { characters, deletions } = buildTypingPreview(keys.map(({ key }) => key))
  return (
    <>
      <div className="typing-preview" role="region" aria-label="辨識文字" tabIndex={0}>
        {characters.map((character, i) => (
          <Fragment key={i}>
            <DeletionMark count={deletions.get(i)} />
            {character === ' ' ? <span className="typing-space">{character}</span>
              : character === '\n' ? <><span className="typing-enter" />{character}</>
                : character}
          </Fragment>
        ))}
        <DeletionMark count={deletions.get(characters.length)} />
        <span className="typing-caret" aria-hidden="true" />
      </div>
      <p className="typing-legend">␣ 空白、↵ Enter、⌫ Backspace</p>
    </>
  )
}

export function RecognitionResults({ result, live = false }: { result: RecordingResult; live?: boolean }) {
  const [showAll, setShowAll] = useState(false)
  const rows = showAll ? result.decisions : result.keys

  return (
    <section aria-label="辨識結果">
      <h2>辨識結果</h2>
      <p role="status">共 {result.n_keys} 下按鍵</p>
      <TypingPreview keys={result.keys} />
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
