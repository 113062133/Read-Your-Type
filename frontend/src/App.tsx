import { useState, type FormEvent } from 'react'

import { LiveRecognition } from './LiveRecognition'
import { RecognitionResults, type RecordingResult } from './RecognitionResults'

type CleaningMode = 'hybrid_noisy' | 'clearvoice' | 'audiosep_detect' | 'audiosep' | 'clearvoice_audiosep' | 'none'

const CLEANING_LABELS: Record<CleaningMode, string> = {
  hybrid_noisy: '抗噪混合模式：ClearVoice 扣人聲 ＋ AudioSep 抓按鍵位置 ＋ 44.1kHz 滑動降噪（吵雜環境推薦）',
  clearvoice: 'ClearVoice 扣人聲 ＋ 44.1kHz 滑動降噪（一般／人聲干擾推薦）',
  audiosep_detect: 'AudioSep 抓按鍵位置 ＋ 44.1kHz 原音降噪（非人聲環境／保真）',
  audiosep: '純 AudioSep 分離鍵盤聲（僅供對照，32kHz 頻譜易失真）',
  clearvoice_audiosep: 'ClearVoice ＋ AudioSep 雙重分離波形（僅供對照）',
  none: '不分離（直接滑動降噪與辨識）',
}

const PROMPT_PRESETS = [
  'keyboard typing',
  'computer keyboard clicking',
  'mechanical keyboard typing',
]

type UploadRunResult = RecordingResult & {
  cleaning?: CleaningMode
  prompt?: string
  elapsed_ms?: number
  duration_sec?: number
}

function RecordingUpload() {
  const [file, setFile] = useState<File | null>(null)
  const [cleaning, setCleaning] = useState<CleaningMode>('hybrid_noisy')
  const [prompt, setPrompt] = useState('keyboard typing')
  const [pending, setPending] = useState(false)
  const [result, setResult] = useState<UploadRunResult | null>(null)
  const [error, setError] = useState('')

  const usesAudioSep =
    cleaning === 'hybrid_noisy' ||
    cleaning === 'audiosep' ||
    cleaning === 'audiosep_detect' ||
    cleaning === 'clearvoice_audiosep'

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    if (!file) return
    if (usesAudioSep && !prompt.trim()) {
      setError('請輸入 AudioSep 文字提示（例如 keyboard typing）。')
      return
    }
    setResult(null)
    setError('')
    setPending(true)
    try {
      const params = new URLSearchParams({ cleaning })
      if (usesAudioSep) params.set('prompt', prompt.trim())
      const body = new FormData()
      body.append('file', file)
      const response = await fetch(`/api/predict/recording?${params.toString()}`, { method: 'POST', body })
      const payload = await response.json().catch(() => null)
      if (!response.ok || !payload) {
        throw new Error(typeof payload?.detail === 'string' ? payload.detail : '無法取得辨識結果，請確認後端服務已啟動。')
      }
      setResult(payload as UploadRunResult)
    } catch (cause) {
      setError(cause instanceof Error ? cause.message : '辨識失敗。')
    } finally {
      setPending(false)
    }
  }

  return (
    <section aria-label="上傳音檔辨識">
      <p>上傳一段 WAV 或 FLAC 鍵盤錄音，可切換 AudioSep 目標聲音分離或 ClearVoice 去人聲後辨識按鍵。</p>
      <form onSubmit={submit}>
        <div className="field-group">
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
        </div>
        <div className="field-group">
          <label htmlFor="cleaning-mode">音訊清理模式</label>
          <select
            id="cleaning-mode"
            value={cleaning}
            disabled={pending}
            onChange={(event) => setCleaning(event.target.value as CleaningMode)}
          >
            {(Object.keys(CLEANING_LABELS) as CleaningMode[]).map((key) => (
              <option key={key} value={key}>{CLEANING_LABELS[key]}</option>
            ))}
          </select>
        </div>
        {usesAudioSep && (
          <div className="field-group">
            <label htmlFor="audiosep-prompt">AudioSep 文字提示（描述要保留的目標聲音）</label>
            <input
              id="audiosep-prompt"
              type="text"
              value={prompt}
              disabled={pending}
              placeholder="keyboard typing"
              onChange={(event) => setPrompt(event.target.value)}
            />
            <div className="prompt-presets" aria-label="常用提示詞">
              {PROMPT_PRESETS.map((preset) => (
                <button
                  key={preset}
                  type="button"
                  disabled={pending}
                  onClick={() => setPrompt(preset)}
                >
                  {preset}
                </button>
              ))}
            </div>
          </div>
        )}
        <button type="submit" disabled={!file || pending}>開始辨識</button>
      </form>
      <div role="status" aria-live="polite">
        {pending && <p>正在執行音訊分離、切割並辨識按鍵…</p>}
      </div>
      {result && (
        <>
          {result.cleaning && (
            <p className="run-meta">
              前處理：{CLEANING_LABELS[result.cleaning] ?? result.cleaning}
              {result.prompt ? `（Prompt: "${result.prompt}"）` : ''}
              {result.elapsed_ms != null ? ` · 處理耗時 ${result.elapsed_ms} ms` : ''}
            </p>
          )}
          <RecognitionResults result={result} />
        </>
      )}
      {error && <p role="alert">{error}</p>}
    </section>
  )
}

export default function App() {
  const [mode, setMode] = useState<'upload' | 'live'>(() => {
    const initial = new URLSearchParams(location.search).get('mode')
    return initial === 'live' ? 'live' : 'upload'
  })

  return (
    <main>
      <h1>Read Your Type</h1>
      <p><a href="./neon.html">開啟霓虹版 Demo</a></p>
      <div className="result-views" role="group" aria-label="辨識模式">
        <button type="button" aria-pressed={mode === 'upload'} onClick={() => setMode('upload')}>上傳音檔</button>
        <button type="button" aria-pressed={mode === 'live'} onClick={() => setMode('live')}>即時辨識</button>
      </div>
      <div hidden={mode !== 'upload'}><RecordingUpload /></div>
      {mode === 'live' && <LiveRecognition />}
    </main>
  )
}
