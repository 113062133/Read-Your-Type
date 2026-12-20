import { useEffect, useRef, useState } from 'react'
import workletUrl from './pcm-worklet.js?url&no-inline'
import { RecognitionResults, type Decision, type KeyResult, type RecordingResult } from './RecognitionResults'

type Phase = 'idle' | 'connecting' | 'recording' | 'stopping'
type LiveMode = 'fast' | 'accurate'

const LIVE_MODE_LABELS: Record<LiveMode, string> = {
  fast: '低延遲模式（約 0.2 秒）：滑動頻譜降噪 ＋ KeyGate 把關（一般／低延遲推薦）',
  accurate: '抗噪準確模式（允許約 2 秒延遲）：ClearVoice 扣人聲 ＋ AudioSep 抓位置 ＋ KeyGate（吵雜環境推薦）',
}
type Capture = {
  context: AudioContext
  stream?: MediaStream
  source?: MediaStreamAudioSourceNode
  processor?: AudioWorkletNode
  socket?: WebSocket
  phase: Exclude<Phase, 'idle'>
  timeout?: number
}

type StreamMessage =
  | { type: 'ready' }
  | { type: 'level'; rms: number }
  | ({ type: 'key'; decision: Decision } & KeyResult)
  | ({ type: 'decision' } & Decision)
  | { type: 'done' }

function closeCapture(capture: Capture) {
  window.clearTimeout(capture.timeout)
  capture.source?.disconnect()
  if (capture.processor) {
    capture.processor.port.onmessage = null
    capture.processor.port.close()
    capture.processor.disconnect()
  }
  capture.stream?.getTracks().forEach((track) => track.stop())
  if (capture.socket) {
    capture.socket.onmessage = null
    capture.socket.onerror = null
    capture.socket.onclose = null
    capture.socket.close()
  }
  void capture.context.close().catch(() => {})
}

function microphoneError(error: unknown) {
  if (error instanceof DOMException) {
    if (error.name === 'NotAllowedError') return '麥克風權限未開啟。請在瀏覽器允許麥克風後再試一次。'
    if (error.name === 'NotFoundError') return '找不到可用的麥克風。'
  }
  return '麥克風無法啟動，請確認瀏覽器支援即時音訊並檢查裝置。'
}

export function useLiveRecognition() {
  const active = useRef<Capture | null>(null)
  const listeningArea = useRef<HTMLDivElement>(null)
  const [phase, setPhase] = useState<Phase>('idle')
  const [liveMode, setLiveMode] = useState<LiveMode>('fast')
  const [message, setMessage] = useState('')
  const [error, setError] = useState('')
  const [level, setLevel] = useState(0)
  const [result, setResult] = useState<RecordingResult | null>(null)

  useEffect(() => () => {
    if (!active.current) return
    const capture = active.current
    active.current = null
    closeCapture(capture)
  }, [])

  function finish(capture: Capture, failure = '') {
    if (active.current !== capture) return
    active.current = null
    closeCapture(capture)
    setPhase('idle')
    setLevel(0)
    setMessage(failure ? '' : '已停止錄音。')
    setError(failure)
  }

  async function start() {
    if (active.current) return
    setError('')
    setResult(null)
    if (!navigator.mediaDevices?.getUserMedia || !window.AudioContext) {
      setError('此頁面無法使用麥克風。請使用支援音訊的瀏覽器，並透過 localhost 或 HTTPS 開啟。')
      return
    }

    let capture: Capture | undefined
    try {
      const context = new AudioContext()
      const session: Capture = { context, phase: 'connecting' }
      capture = session
      active.current = session
      setPhase('connecting')
      setMessage('正在開啟麥克風…')
      await context.resume()
      if (active.current !== session) return
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: { channelCount: 1, echoCancellation: false, noiseSuppression: false, autoGainControl: false },
      })
      if (active.current !== session) {
        stream.getTracks().forEach((track) => track.stop())
        return
      }
      session.stream = stream
      stream.getAudioTracks().forEach((track) => {
        track.addEventListener('ended', () => finish(session, '麥克風已中斷。'), { once: true })
      })
      await context.audioWorklet.addModule(workletUrl)
      if (active.current !== session) return

      const source = context.createMediaStreamSource(stream)
      const processor = new AudioWorkletNode(context, 'keyboard-pcm', { channelCount: 1 })
      session.source = source
      session.processor = processor
      processor.onprocessorerror = () => finish(session, '即時音訊處理已中斷。')
      const protocol = location.protocol === 'https:' ? 'wss:' : 'ws:'
      const params = new URLSearchParams({
        sr: String(context.sampleRate),
        fmt: 'f32',
        mode: liveMode,
      })
      const socket = new WebSocket(`${protocol}//${location.host}/ws/stream?${params.toString()}`)
      session.socket = socket
      setMessage('正在連線到辨識服務…')
      session.timeout = window.setTimeout(() => finish(session, '辨識服務連線逾時。'), 10000)
      socket.onerror = () => finish(session, '即時辨識服務連線失敗。')
      socket.onclose = () => finish(session, '即時辨識服務已中斷。')
      let sentSamples = 0
      processor.port.onmessage = ({ data }: MessageEvent<ArrayBuffer | null>) => {
        if (active.current !== session || socket.readyState !== WebSocket.OPEN) return
        if (socket.bufferedAmount > context.sampleRate * 16) {
          finish(session, '即時連線速度不足，已停止錄音。')
          return
        }
        if (data === null) {
          socket.send('finish')
        } else {
          const calibrated = sentSamples >= context.sampleRate * 0.35
          socket.send(data)
          sentSamples += data.byteLength / Float32Array.BYTES_PER_ELEMENT
          if (!calibrated && sentSamples >= context.sampleRate * 0.35 && session.phase === 'recording') {
            setMessage(
              liveMode === 'accurate'
                ? '正在錄音（抗噪準確模式，結果約延遲 2 秒顯示），請開始打字。'
                : '正在錄音（低延遲模式），請開始打字。',
            )
          }
        }
      }
      socket.onmessage = ({ data }) => {
        if (active.current !== session) return
        let event: StreamMessage
        try {
          event = JSON.parse(data) as StreamMessage
        } catch {
          finish(session, '辨識服務回傳了無效資料。')
          return
        }
        if (event.type === 'ready' && session.phase === 'connecting') {
          window.clearTimeout(session.timeout)
          session.phase = 'recording'
          setPhase('recording')
          setResult({ n_keys: 0, keys: [], decisions: [] })
          setMessage('正在量測背景音量，請稍等…')
          source.connect(processor)
          processor.connect(context.destination)
          listeningArea.current?.focus()
        } else if (event.type === 'level' && session.phase === 'recording') {
          setLevel(Math.max(0, Math.min(1, (20 * Math.log10(event.rms || 0.00001) + 72) / 60)))
        } else if (event.type === 'key' || event.type === 'decision') {
          setResult((prior) => {
            if (!prior) return prior
            if (event.type === 'decision') {
              return { ...prior, decisions: [...prior.decisions, event] }
            }
            return {
              n_keys: prior.n_keys + 1,
              keys: [...prior.keys, event],
              decisions: [...prior.decisions, event.decision],
            }
          })
        } else if (event.type === 'done') {
          finish(session)
        }
      }
    } catch (cause) {
      const failure = microphoneError(cause)
      if (capture) finish(capture, failure)
      else setError(failure)
    }
  }

  function stop() {
    const capture = active.current
    if (!capture) return
    if (capture.phase === 'connecting') {
      finish(capture)
      return
    }
    if (capture.phase !== 'recording') return
    capture.phase = 'stopping'
    setPhase('stopping')
    setMessage('正在完成最後的辨識…')
    capture.source?.disconnect()
    capture.stream?.getTracks().forEach((track) => track.stop())
    capture.processor?.port.postMessage('flush')
    capture.timeout = window.setTimeout(() => finish(capture, '錄音已停止，最後的辨識結果未能完整收到。'), 15000)
  }

  const buttonLabel = phase === 'idle' ? '開始即時辨識'
    : phase === 'connecting' ? '取消連線'
    : phase === 'recording' ? '停止錄音'
    : '正在停止…'

  return { phase, message, error, level, result, start, stop, buttonLabel, listeningArea, liveMode, setLiveMode }
}

export function LiveRecognition() {
  const { phase, message, error, level, result, start, stop, buttonLabel, listeningArea, liveMode, setLiveMode } = useLiveRecognition()
  return (
    <section aria-label="即時辨識">
      <p>開始後直接打字，可切換「低延遲即時」或允許約 2 秒延遲的「抗噪準確」模式。</p>
      <div className="field-group" style={{ marginBottom: '0.85rem' }}>
        <label htmlFor="live-mode">即時辨識模式</label>
        <select
          id="live-mode"
          value={liveMode}
          disabled={phase !== 'idle'}
          onChange={(event) => setLiveMode(event.target.value as LiveMode)}
        >
          {(Object.keys(LIVE_MODE_LABELS) as LiveMode[]).map((key) => (
            <option key={key} value={key}>{LIVE_MODE_LABELS[key]}</option>
          ))}
        </select>
      </div>
      <div className="live-controls">
        <button type="button" disabled={phase === 'stopping'} onClick={(event) => {
          event.currentTarget.blur()
          if (phase === 'idle') void start()
          else stop()
        }}>{buttonLabel}</button>
        {phase === 'recording' && <meter aria-label="麥克風音量" min="0" max="1" value={level} />}
      </div>
      <div tabIndex={-1} ref={listeningArea}>
        {message && <p role="status">{message}</p>}
      </div>
      {error && <p role="alert">{error}</p>}
      {result && <RecognitionResults result={result} live />}
    </section>
  )
}
