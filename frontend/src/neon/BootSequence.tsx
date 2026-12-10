import { useEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import { Eye } from './Countermeasure'
import './boot-sequence.css'

const preference = 'read-your-type.skip-intro'
const minimum = 4200
const grantTime = 3500
const signal = 'INCOMING CONNECTION...\nSIGNAL DETECTED.'
const glyphs = 'アイウエオカキクケコサシスセソタチツテトナニヌネノハヒフヘホABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789ABCDEF<>+*#%@$∑'
const logLines = [
  'Establishing secure connection',
  'Initializing acoustic engine',
  'Loading signal processor',
  'Preparing neural interface',
  'Synchronizing ECHO-01',
  'Calibrating keyboard decoder',
]
const stops = [[600, 0], [890, 19], [1110, 19], [1420, 51], [1600, 53], [1780, 53], [2130, 88], [2470, 100]]

export function introDisabled() {
  try { return localStorage.getItem(preference) === 'true' } catch { return false }
}

export function saveIntroPreference(disabled: boolean) {
  try { localStorage.setItem(preference, String(disabled)) } catch { /* Storage may be unavailable. */ }
}

function bootProgress(time: number) {
  const next = stops.findIndex(([at]) => time <= at)
  if (next < 0) return 100
  if (next === 0) return 0
  const [start, from] = stops[next - 1]
  const [end, to] = stops[next]
  return Math.floor(from + (to - from) * (time - start) / (end - start))
}

function DigitalRain({ clock }: { clock: { current: number } }) {
  const canvas = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const target = canvas.current
    const context = target?.getContext('2d', { alpha: false })
    if (!target || !context) return
    const motion = window.matchMedia('(prefers-reduced-motion: reduce)')
    let width = 0
    let height = 0
    let font = 15
    let frame = 0
    let last = 0
    let pointer = { x: -1000, y: -1000 }
    let columns: { head: number; tail: number; speed: number; light: number; glyphs: string[] }[] = []
    const character = () => glyphs[Math.floor(Math.random() * glyphs.length)]

    function resize() {
      if (!target || !context) return
      width = target.clientWidth
      height = target.clientHeight
      const ratio = window.devicePixelRatio || 1
      target.width = Math.max(1, Math.round(width * ratio))
      target.height = Math.max(1, Math.round(height * ratio))
      context.setTransform(ratio, 0, 0, ratio, 0, 0)
      font = width < 560 ? 13 : 16
      context.font = `${font}px ui-monospace, monospace`
      context.textBaseline = 'top'
      columns = Array.from({ length: Math.ceil(width / font) }, (_, index) => {
        const tail = 6 + Math.floor(Math.random() * 19)
        return {
          head: clock.current > 650 ? Math.random() * height : -Math.random() * height * .7 - index % 9 * 12,
          tail, speed: 100 + Math.random() * 430, light: .3 + Math.random() * .65,
          glyphs: Array.from({ length: tail }, character),
        }
      })
      if (motion.matches) paint(0, true)
    }

    function paint(delta: number, still = false) {
      if (!context) return
      const time = clock.current
      const velocity = time >= grantTime ? 3.2 : time >= 2500 ? .26 : 1
      const density = still ? 1 : Math.min(1, .14 + time / 1500)
      context.fillStyle = still ? '#000' : 'rgba(0,0,0,.32)'
      context.fillRect(0, 0, width, height)
      columns.forEach((column, index) => {
        if (((index * 37) % 97) / 97 > density) return
        column.head += delta * column.speed * velocity
        if (column.head - column.tail * font > height) column.head = -Math.random() * height * .23
        const x = index * font
        const head = still ? (index * 61) % (height || 1) : column.head
        for (let cell = 0; cell < column.tail; cell += 1) {
          const y = head - cell * font
          if (y < -font || y > height) continue
          const close = !still && Math.hypot(x - pointer.x, y - pointer.y) < 92
          const strength = column.light * (1 - cell / column.tail) ** 1.5
          if (!still && Math.random() < .035) column.glyphs[cell] = character()
          const glitch = !still && Math.random() < .004
          context.fillStyle = cell === 0 ? '#d7ffe3' : time >= grantTime
            ? `rgba(${index % 9 === 0 ? '255,0,128' : '0,240,255'},${strength})`
            : `rgba(0,255,65,${Math.min(1, strength + (close ? .27 : 0))})`
          context.fillText(column.glyphs[cell], x + (glitch ? 4 : 0), y)
        }
      })
    }

    function render(now: number) {
      frame = requestAnimationFrame(render)
      if (now - last < 30) return
      const delta = last ? Math.min(.06, (now - last) / 1000) : 0
      last = now
      paint(delta)
    }
    function syncMotion() {
      cancelAnimationFrame(frame)
      last = 0
      if (motion.matches) paint(0, true)
      else frame = requestAnimationFrame(render)
    }
    function track(event: PointerEvent) { pointer = { x: event.clientX, y: event.clientY } }
    resize()
    syncMotion()
    window.addEventListener('resize', resize)
    window.addEventListener('pointermove', track, { passive: true })
    motion.addEventListener('change', syncMotion)
    return () => {
      cancelAnimationFrame(frame)
      window.removeEventListener('resize', resize)
      window.removeEventListener('pointermove', track)
      motion.removeEventListener('change', syncMotion)
    }
  }, [clock])
  return <canvas ref={canvas} className="boot-rain" aria-hidden="true" />
}

export default function BootSequence({ returning, dismiss }: { returning: boolean; dismiss: () => void }) {
  const clock = useRef(0)
  const [time, setTime] = useState(0)
  const [grant, setGrant] = useState(false)
  const skip = useRef<HTMLButtonElement>(null)
  useEffect(() => {
    const start = performance.now()
    let ready = document.readyState === 'complete'
    let grantedAt: number | null = null
    let frame = 0
    function markReady() { ready = true }
    function tick(now: number) {
      const elapsed = now - start
      if (grantedAt === null && ready && elapsed >= grantTime) {
        grantedAt = elapsed
        setGrant(true)
      }
      clock.current = grantedAt === null ? Math.min(elapsed, grantTime - 1) : grantTime + elapsed - grantedAt
      if (clock.current >= minimum) {
        dismiss()
        return
      }
      setTime(clock.current)
      frame = requestAnimationFrame(tick)
    }
    function escape(event: KeyboardEvent) {
      if (event.key === 'Escape') dismiss()
    }
    skip.current?.focus({ preventScroll: true })
    window.addEventListener('load', markReady)
    window.addEventListener('keydown', escape)
    frame = requestAnimationFrame(tick)
    return () => {
      cancelAnimationFrame(frame)
      window.removeEventListener('load', markReady)
      window.removeEventListener('keydown', escape)
    }
  }, [dismiss])

  const phase = grant ? 4 : time < 600 ? 1 : time < 2500 ? 2 : 3
  const progress = bootProgress(time)
  const reduced = window.matchMedia('(prefers-reduced-motion: reduce)').matches
  return createPortal(
    <section className={`boot-sequence boot-phase-${phase}`} aria-label="ECHO//KEY system boot sequence">
      <DigitalRain clock={clock} />
      <div className="boot-mask" aria-hidden="true" />
      <div className="boot-core">
        {phase === 1 && <p className="boot-signal">{reduced ? signal : signal.slice(0, Math.floor(time / 14))}<i className="boot-caret" /></p>}
        {phase === 2 && <>
          <h2 className="boot-logo">ECHO<span>//</span>KEY</h2>
          <p className="boot-subtitle">Acoustic decoding system</p>
          <ul className="boot-log" aria-label="Simulated startup log">
            {logLines.slice(0, Math.min(logLines.length, 1 + Math.floor((time - 600) / 300))).map(line => <li key={line}><b>[ OK ]</b> {line}</li>)}
          </ul>
          <div className="boot-progress" aria-label="Simulated boot progress">
            <div aria-hidden="true"><i style={{ width: `${progress}%` }} /></div><span>{progress}%</span>
          </div>
        </>}
        {phase === 3 && <>
          <div className="boot-iris"><Eye /><i aria-hidden="true" /></div>
          <p>ECHO-01 ONLINE.</p>
          {time >= 2770 && <p>EVERY KEYSTROKE LEAVES A TRACE.</p>}
          {time >= 3040 && <p className={returning ? 'boot-returning' : ''}>{returning ? <>WELCOME BACK, INTRUDER.<br />I REMEMBER YOU.</> : 'WELCOME, NETRUNNER.'}</p>}
          {time >= grantTime - 1 && <p role="status" className="boot-wait">Waiting for the dashboard to finish loading…</p>}
        </>}
        {phase === 4 && <p className="boot-grant">ACCESS GRANTED</p>}
      </div>
      <button ref={skip} type="button" className="boot-skip" onClick={dismiss}>Skip intro <kbd>Esc</kbd></button>
    </section>,
    document.body,
  )
}
