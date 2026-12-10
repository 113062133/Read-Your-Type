import { useCallback, useEffect, useRef, useState } from 'react'
import { buildTypingPreview } from '../typingPreview'
import { useLiveRecognition } from '../LiveRecognition'
import BootSequence, { introDisabled, saveIntroPreference } from './BootSequence'
import { Countermeasure, useCountermeasure } from './Countermeasure'

function isNetrunnerPhrase(text: string) {
  return text.trim().toLowerCase() === 'hello world'
}

export default function App() {
  const echo = useCountermeasure()
  const [skipIntro, setSkipIntro] = useState(introDisabled)
  const [booting, setBooting] = useState(() => !skipIntro)
  const dismissIntro = useCallback(() => setBooting(false), [])
  const resultEvent = useRef(0)
  const [error, setError] = useState('')
  const live = useLiveRecognition()
  const [liveSelected, setLiveSelected] = useState(false)
  const completed = useRef<typeof live.result>(null)
  const [debugText, setDebugText] = useState<string | null>(null)
  const [debugLog, setDebugLog] = useState<{ key: string; time: string }[]>([])
  const [netrunnerReplied, setNetrunnerReplied] = useState(false)
  const [breach, setBreach] = useState<'idle' | 'recovering' | 'revealing' | 'recovered'>('idle')
  const [recoveryMs, setRecoveryMs] = useState(3200)
  const recovery = useRef<number | undefined>(undefined)
  const debugging = debugText !== null
  const lastInput = debugText?.slice(-1).toUpperCase()
  const lastDebugKey = debugLog[debugLog.length - 1]?.key
  const recording = liveSelected ? live.result : null
  const recordingText = recording ? buildTypingPreview(recording.keys.map(key => key.key)).characters.join('') : ''
  const modelKey = recording?.keys.at(-1)
  const modelLabel = modelKey?.key
  const modelActive = modelLabel === 'space' ? ' ' : modelLabel === 'enter' ? '\n'
    : modelLabel === 'backspace' ? '⌫' : modelLabel?.toUpperCase()
  const active = debugging ? lastInput || (lastDebugKey === 'Enter' ? '\n' : undefined)
    : modelActive
  const score = !debugging && modelKey ? modelKey.prob * 100 : undefined
  const output = debugText ?? recordingText
  const operatorStatus = echo.phase > 0 && echo.phase < 4 && echo.memory.sudoAttempts === 1
    ? 'OPERATOR' : echo.memory.operatorStatus

  useEffect(() => () => {
    window.clearTimeout(recovery.current)
  }, [])

  useEffect(() => {
    if (live.phase !== 'idle' || !recording || recording === completed.current) return
    completed.current = recording
    if (!live.error && recordingText) echo.accept(++resultEvent.current, recordingText)
  }, [live.phase, live.error, recording, recordingText, echo])

  function clearRecording() {
    live.stop()
    setLiveSelected(false)
  }

  function startLive() {
    setLiveSelected(true)
    setDebugText(null)
    setDebugLog([])
    setError('')
    void live.start()
  }

  function simulateBreach() {
    if (breach === 'recovering' || breach === 'revealing') return
    const delay = 2400 + Math.floor(Math.random() * 2000)
    setRecoveryMs(delay)
    setBreach('recovering')
    recovery.current = window.setTimeout(() => {
      setBreach('revealing')
      recovery.current = window.setTimeout(() => setBreach('recovered'), 2000)
    }, delay)
  }

  return (
    <>
    {booting && <BootSequence returning={echo.memory.sudoAttempts > 0} dismiss={dismissIntro} />}
    {!booting && <Countermeasure echo={echo} />}
    <main inert={booting} className={`dashboard${breach === 'recovering' ? ' glitching' : ''}${echo.phase >= 2 && echo.phase <= 4 ? ' echo-redshift' : ''}`}>
      <header className="masthead">
        <div className="brand">Read <span>Your</span> Type</div>
        <h1>Acoustic keyboard recognition<small>Keystroke decoding from sound</small></h1>
        <div className="status"><i /> {live.phase === 'recording' ? 'Listening live' : debugging ? 'Debug mode' : liveSelected ? 'Live model' : 'Ready'} · {operatorStatus}</div>
      </header>
      {breach === 'recovering' && (
        <section className="breach-alert" role="status">
          <header>⚠ Critical system alert <span>Simulation</span></header>
          <h2>Security breach</h2>
          <ul>
            <li>Unauthorized signal detected</li>
            <li>Acoustic firewall compromised</li>
            <li>Unknown entity connected</li>
            <li>Initiating countermeasures…</li>
          </ul>
          <div className="recovery-meter" aria-hidden="true"><i style={{ animationDuration: `${recoveryMs}ms` }} /></div>
          <p>System recovery in progress</p>
        </section>
      )}
      {breach === 'recovering' && <div className="glitch-layer" aria-hidden="true" />}
      {breach === 'revealing' && (
        <section className="breach-alert breach-resolved" role="status">
          <header>✓ System restored <span>Simulation complete</span></header>
          <h2>Just kidding</h2>
          <p>Netrunner.</p>
        </section>
      )}
      <aside className="rail">
        <nav aria-label="Dashboard sections">
          <a href="#signal">◈ <span>Signal</span></a>
          <a href="#keyboard">⌨ <span>Keyboard</span></a>
          <a href="#output">▤ <span>Output</span></a>
          <a href="./index.html">◈ <span>Standard view</span></a>
        </nav>
        <dl className="telemetry">
          <div><dt>Input</dt><dd>Microphone</dd></div>
          <div><dt>Model</dt><dd>Keystroke classifier</dd></div>
        </dl>
      </aside>
      <div className="signals">
        <section className="panel" id="signal">
          <h2><b>01 //</b> Microphone signal</h2>
          <div className="live-signal">
            <meter aria-label="Microphone level" min={0} max={1} value={live.level} />
            <p>{live.phase === 'recording' ? 'Live input level' : 'Microphone idle'}</p>
          </div>
        </section>
        <section className="panel" id="keyboard">
          <h2><b>03 //</b> Keyboard detection</h2>
          <div className="keyboard">
            {['1234567890', 'QWERTYUIOP', 'ASDFGHJKL', 'ZXCVBNM', ' '].map(row => (
              <div className="key-row" key={row}>
                {[...row].map(key => <span className={key === echo.animatedKey ? 'key echo-lit' : key === active ? 'key active' : 'key'} key={key}>{key === ' ' ? 'Space' : key}</span>)}
                {row === ' ' && <span className={active === '\n' ? 'key enter active' : 'key enter'}>Enter</span>}
              </div>
            ))}
          </div>
        </section>
      </div>
      <div className="results">
        <section className="panel">
          <h2>Detection result</h2>
          <div className="metrics">
            <div><span>{debugging ? 'Input key' : 'Detected key'}</span><strong>{active === '\n' ? '↵' : active === ' ' ? '␣' : active || '—'}</strong></div>
            <div><span>Confidence</span><strong>{score === undefined ? '—' : `${score.toFixed(1)}%`}</strong><div className="meter"><i style={{ width: `${score ?? 0}%` }} /></div></div>
          </div>
        </section>
        <section className="panel" id="output">
          <h2><b>04 //</b> Decoded output</h2>
          <output aria-live="polite">{output}{output && <span aria-hidden="true">_</span>}</output>
          <div ref={live.listeningArea} tabIndex={-1}>
            {liveSelected && live.message && <p role="status">{live.message}</p>}
            {liveSelected && live.error && <p role="alert">{live.error}</p>}
            {live.phase === 'idle' && recording?.keys.length === 0 && <p role="status">No keystrokes detected.</p>}
          </div>
          <label className="debug-input">
            Debug keyboard input
            <textarea
              rows={2}
              spellCheck={false}
              placeholder="Type here, including Space or Enter"
              value={debugText ?? ''}
              onKeyDown={event => {
                if (event.ctrlKey || event.metaKey || event.altKey || event.nativeEvent.isComposing) return
                const key = event.key
                if (!/^[a-z0-9 ]$/i.test(key) && key !== 'Enter') return
                const label = key === ' ' ? 'Space' : key === 'Enter' ? 'Enter' : key.toUpperCase()
                const time = new Date().toLocaleTimeString()
                setDebugLog(previous => [...previous.slice(-4), { key: label, time }])
                if (key === 'Enter') {
                  event.preventDefault()
                  clearRecording()

                  setError('')

                  if (isNetrunnerPhrase(event.currentTarget.value)) setNetrunnerReplied(true)
                  if (!echo.phase && event.currentTarget.value.trim().toLowerCase() === 'hack') simulateBreach()
                  echo.accept(++resultEvent.current, event.currentTarget.value)
                  setDebugText('')
                }
              }}
              onChange={event => {
                clearRecording()

                setError('')

                setDebugText(event.currentTarget.value)
              }}
            />
          </label>
        </section>
        <section className="panel logs">
          <h2>System log</h2>
          {recording ? <ul>{recording.keys.slice(-5).map((key, index) => (
            <li key={index}><time>{key.t.toFixed(3)} s</time><span>Inference: {key.key} ({(key.prob * 100).toFixed(1)}%)</span></li>
          ))}</ul> : debugging ? (
            debugLog.length ? <ul>{debugLog.map(({ key, time }, index) => (
              <li key={index}><time>{time}</time><span>Inference: {key} (Debug)</span></li>
            ))}</ul> : <p>Debug input from the physical keyboard.</p>
          ) : <p>Ready for live recognition.</p>}
          <div role="status">{netrunnerReplied && <p className="system-reply">System: hello, netrunner</p>}</div>
          <div role="status">{(breach === 'revealing' || breach === 'recovered') && <p className="system-reply">System: JUST KIDDING, NETRUNNER.</p>}</div>
        </section>
        <div className="controls">
          <button className="capture" disabled={live.phase === 'stopping'} onClick={live.phase === 'idle' ? startLive : live.stop}>
            {live.phase === 'idle' ? 'Start live recognition' : live.phase === 'connecting' ? 'Cancel connection' : live.phase === 'stopping' ? 'Stopping…' : 'Stop microphone'}
          </button>
          <button onClick={() => {

            clearRecording()
            window.clearTimeout(recovery.current)
            setBreach('idle')
            setError('')

            setDebugText(null)
            setDebugLog([])
            setNetrunnerReplied(false)
          }}>↻ Reset system</button>
        </div>
        <details className="echo-memory">
          <summary>ECHO-01 memory</summary>
          <p>{operatorStatus} · Trust {echo.memory.trustLevel}% · Attempts {echo.memory.sudoAttempts}</p>
          {echo.memory.unlockedAchievements.length > 0 && <ul>{echo.memory.unlockedAchievements.map(item => <li key={item}>{item}</li>)}</ul>}
          <button onClick={echo.reset}>Reset ECHO-01 memory</button>
        </details>
        <details className="boot-settings">
          <summary>Display settings</summary>
          <label><input type="checkbox" checked={skipIntro} onChange={event => {
            const disabled = event.currentTarget.checked
            setSkipIntro(disabled)
            saveIntroPreference(disabled)
          }} /> Skip startup animation on future visits</label>
        </details>
        {error && <p role="alert">{error}</p>}
      </div>
    </main>
    </>
  )
}
