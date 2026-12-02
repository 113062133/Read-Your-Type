import { useEffect, useRef, useState } from 'react'

const rate = 44100
const duration = 2
const keys = [...'HELLO WORLD']
const times = keys.map((_, index) => 0.18 + index * 0.167)
const scores = [96.8, 93.4, 98.1, 97.2, 95.4, 98.5, 92.8, 96.2, 94.6, 97.7, 95.1]

function signal(time: number) {
  let value = 0.003 * Math.sin(time * 26291) * Math.sin(time * 7753)
  for (const [index, onset] of times.entries()) {
    const age = time - onset
    if (age < 0 || age > 0.13) continue
    value += Math.min(age * 450, 1) * Math.exp(-age * (29 + index % 3 * 8)) *
      (0.52 * Math.sin(age * (1540 + index * 89)) + 0.27 * Math.sin(age * 6170) + 0.16 * Math.sin(age * 14110))
  }
  return value
}

const waveform = Array.from({ length: 901 }, (_, i) => {
  const samples = Array.from({ length: 16 }, (_, offset) => signal((i + offset / 16) * duration / 900))
  return `${i},${65 - (i % 2 ? Math.min(...samples) : Math.max(...samples)) * 62}`
}).join(' ')

function Spectrum() {
  const canvas = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const context = canvas.current?.getContext('2d')
    if (!context) return
    const { width, height } = context.canvas
    const pixels = context.createImageData(width, height)
    for (let x = 0; x < width; x++) {
      const time = x / width * duration
      for (let y = 0; y < height; y++) {
        const frequency = 1 - y / height
        const texture = Math.abs(Math.sin(x * 28.59 + y * 9.71) * Math.cos(y * 0.48 + x * 0.91))
        let energy = texture * (0.12 + (1 - frequency) * 0.16)
        for (const [index, onset] of times.entries()) {
          const age = time - onset
          if (age < -0.009 || age > 0.14) continue
          const envelope = Math.exp(-Math.abs(age) * (40 + frequency * 38))
          const band = Math.exp(-((frequency - 0.15 - index % 4 * 0.035) ** 2) / 0.015)
          energy += envelope * (0.39 + band * 0.73) * (0.65 + texture * 0.48)
        }
        const offset = (y * width + x) * 4
        pixels.data[offset] = 8 + energy * 345
        pixels.data[offset + 1] = 4 + Math.max(0, energy - 0.52) * 460
        pixels.data[offset + 2] = 23 + energy * 490 - Math.max(0, energy - 0.64) * 650
        pixels.data[offset + 3] = 255
      }
    }
    context.putImageData(pixels, 0, 0)
  }, [])
  return <canvas ref={canvas} width="780" height="176" role="img" aria-label="Illustrative frequency heatmap for the sample" />
}

export default function App() {
  const [playing, setPlaying] = useState(false)
  const [elapsed, setElapsed] = useState(duration)
  const [error, setError] = useState('')
  const context = useRef<AudioContext | null>(null)
  const source = useRef<AudioBufferSourceNode | null>(null)
  const frame = useRef(0)
  const run = useRef(0)
  const count = times.filter(time => time <= elapsed).length
  const active = keys[count - 1]
  const score = scores[count - 1]

  useEffect(() => () => {
    run.current++
    cancelAnimationFrame(frame.current)
    void context.current?.close()
    context.current = null
  }, [])

  function stop() {
    run.current++
    cancelAnimationFrame(frame.current)
    source.current?.stop()
    source.current = null
    setPlaying(false)
  }

  async function play() {
    setError('')
    setElapsed(0)
    setPlaying(true)
    const session = ++run.current
    try {
      const audio = context.current ?? new AudioContext()
      context.current = audio
      await audio.resume()
      if (session !== run.current) return
      const buffer = audio.createBuffer(1, rate * duration, rate)
      const channel = buffer.getChannelData(0)
      for (let i = 0; i < channel.length; i++) channel[i] = signal(i / rate)
      const node = audio.createBufferSource()
      node.buffer = buffer
      node.connect(audio.destination)
      node.onended = () => node.disconnect()
      source.current = node
      const started = audio.currentTime
      node.start(started)
      function tick() {
        if (session !== run.current) return
        const time = Math.min(duration, audio.currentTime - started)
        setElapsed(time)
        if (time < duration) frame.current = requestAnimationFrame(tick)
        else {
          source.current = null
          setPlaying(false)
        }
      }
      tick()
    } catch {
      if (session !== run.current) return
      stop()
      setError('Sample playback is unavailable in this browser.')
    }
  }

  return (
    <main className="dashboard">
      <header className="masthead">
        <div className="brand">Read <span>Your</span> Type</div>
        <h1>Acoustic keyboard recognition<small>Keystroke decoding from sound</small></h1>
        <div className="status"><i /> {playing ? 'Playing sample' : 'Sample mode'}</div>
      </header>
      <aside className="rail">
        <nav aria-label="Dashboard sections">
          <a href="#signal">◈ <span>Signal</span></a>
          <a href="#spectrum">▥ <span>Frequency</span></a>
          <a href="#keyboard">⌨ <span>Keyboard</span></a>
          <a href="#output">▤ <span>Output</span></a>
        </nav>
        <dl className="telemetry">
          <div><dt>Audio</dt><dd>44.1 kHz</dd></div>
          <div><dt>Input</dt><dd>Synthetic</dd></div>
          <div><dt>Model</dt><dd>Sample data</dd></div>
        </dl>
      </aside>
      <div className="signals">
        <section className="panel" id="signal">
          <h2><b>01 //</b> Signal acquisition</h2>
          <div className="wave plot">
            <svg viewBox="0 0 900 130" preserveAspectRatio="none" aria-hidden="true">
              <polyline points={waveform} />
              {playing && <line x1={elapsed / duration * 900} x2={elapsed / duration * 900} y1="0" y2="130" />}
            </svg>
          </div>
          <div className="metadata"><span>Input: synthesized keystrokes</span><span>SR: 44.1 kHz</span><span>Buffer: 2.0 s</span></div>
        </section>
        <section className="panel" id="spectrum">
          <h2><b>02 //</b> Frequency analysis</h2>
          <div className="frequency">
            <div className="axis"><span>20 kHz</span><span>10 kHz</span><span>5 kHz</span><span>1 kHz</span><span>0 Hz</span></div>
            <div className="spectrogram">
              <div className="heatmap">
                <Spectrum />
                {playing && <i className="cursor" style={{ left: `${elapsed / duration * 100}%` }} />}
              </div>
              <div className="times">{[0, 0.4, 0.8, 1.2, 1.6, 2].map(time => <span key={time}>{time.toFixed(1)} s</span>)}</div>
            </div>
          </div>
        </section>
        <section className="panel" id="keyboard">
          <h2><b>03 //</b> Keyboard detection</h2>
          <div className="keyboard">
            {['1234567890', 'QWERTYUIOP', 'ASDFGHJKL', 'ZXCVBNM', ' '].map(row => (
              <div className="key-row" key={row}>
                {[...row].map(key => <span className={key === active ? 'key active' : 'key'} key={key}>{key === ' ' ? 'Space' : key}</span>)}
              </div>
            ))}
          </div>
        </section>
      </div>
      <div className="results">
        <section className="panel">
          <h2>Detection result</h2>
          <div className="metrics">
            <div><span>Detected key</span><strong>{active === ' ' ? '␣' : active ?? '—'}</strong></div>
            <div><span>Confidence</span><strong>{score === undefined ? '—' : `${score.toFixed(1)}%`}</strong><div className="meter"><i style={{ width: `${score ?? 0}%` }} /></div></div>
          </div>
        </section>
        <section className="panel" id="output">
          <h2><b>04 //</b> Decoded output</h2>
          <output aria-live="polite">{keys.slice(0, count).join('')}<span aria-hidden="true">_</span></output>
        </section>
        <section className="panel logs">
          <h2>System log</h2>
          {count ? <ul>{keys.slice(Math.max(0, count - 5), count).map((key, index) => {
            const entry = Math.max(0, count - 5) + index
            return <li key={entry}><time>{times[entry].toFixed(3)} s</time><span>Inference: {key === ' ' ? 'Space' : key} ({scores[entry].toFixed(1)}%)</span></li>
          })}</ul> : <p>{playing ? 'Sample playback started.' : 'Ready for sample playback.'}</p>}
        </section>
        <div className="controls">
          <button className="capture" onClick={playing ? stop : play}>{playing ? '■ Stop playback' : '▶ Play sample'}</button>
          <button onClick={() => { stop(); setError(''); setElapsed(0) }}>↻ Reset system</button>
        </div>
        {error && <p role="alert">{error}</p>}
      </div>
    </main>
  )
}
