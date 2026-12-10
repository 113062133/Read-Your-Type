import { useState, type FormEvent } from 'react'
import { LiveRecognition } from './LiveRecognition'

type Guess = { key: string; prob: number }
type KeyResult = Guess & { t: number; uncertain: boolean; top: Guess[] }
type RecordingResult = { text: string; n_keys: number; keys: KeyResult[] }

export default function App() {
  const [file, setFile] = useState<File | null>(null)
  const [pending, setPending] = useState(false)
  const [result, setResult] = useState<RecordingResult | null>(null)
  const [error, setError] = useState('')

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!file) return
    setResult(null)
    setError('')
    setPending(true)
    try {
      const body = new FormData()
      body.append('file', file)
      const response = await fetch('/api/predict/recording', { method: 'POST', body })
      const payload = await response.json().catch(() => null)
      if (!response.ok || !payload) {
        throw new Error(typeof payload?.detail === 'string' ? payload.detail : '無法取得辨識結果，請確認後端服務已啟動。')
      }
      setResult(payload as RecordingResult)
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : '辨識失敗。')
    } finally {
      setPending(false)
    }
  }

  return (
    <main>
      <h1>Read Your Type</h1>
      <p><a href="./neon.html">開啟霓虹版 Demo</a></p>
      <LiveRecognition />
      <p>上傳一段 WAV 或 FLAC 鍵盤錄音。程式會先扣除人聲，再辨識按鍵。</p>
      <form onSubmit={submit}>
        <label htmlFor="recording">預錄音檔</label>
        <input
          id="recording"
          type="file"
          accept=".wav,.flac"
          disabled={pending}
          required
          onChange={(event) => {
            setFile(event.target.files?.[0] ?? null)
            setResult(null)
            setError('')
          }}
        />
        <button type="submit" disabled={!file || pending}>開始辨識</button>
      </form>
      <div role="status" aria-live="polite">
        {pending && <p>正在扣除人聲、切割並辨識音檔…</p>}
        {result && (
          <section aria-label="辨識結果">
            <h2>辨識結果</h2>
            {result.n_keys ? (
              <>
                <p>共 {result.n_keys} 下</p>
                <p className="prediction">{result.text}</p>
                <table>
                  <thead><tr><th>時間</th><th>按鍵</th><th>信心</th><th>其他候選</th></tr></thead>
                  <tbody>
                    {result.keys.map((key, index) => (
                      <tr key={index}>
                        <td>{key.t.toFixed(3)} 秒</td>
                        <td>{key.key}</td>
                        <td>{Math.round(key.prob * 100)}%{key.uncertain ? '（低）' : ''}</td>
                        <td>{key.top.slice(1).map((guess) => `${guess.key} (${Math.round(guess.prob * 100)}%)`).join('、') || '—'}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </>
            ) : <p>這段錄音沒有偵測到清楚的按鍵聲。</p>}
          </section>
        )}
      </div>
      {error && <p role="alert">{error}</p>}
    </main>
  )
}
