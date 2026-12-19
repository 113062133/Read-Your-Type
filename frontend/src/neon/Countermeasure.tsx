import { useEffect, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import './countermeasure.css'

const storageKey = 'read-your-type.echo-01'
const achievements = ['NICE TRY', 'PERSISTENT HUMAN', 'ZERO TRUST', 'REDEMPTION PROTOCOL', 'GHOST IN THE MACHINE']

type Memory = {
  sudoAttempts: number
  trustLevel: number
  operatorStatus: 'OPERATOR' | 'INTRUDER'
  unlockedAchievements: string[]
  apologies: number
}

const initial: Memory = {
  sudoAttempts: 0, trustLevel: 100, operatorStatus: 'OPERATOR', unlockedAchievements: [], apologies: 0,
}

function readMemory(): Memory {
  try {
    const saved = JSON.parse(sessionStorage.getItem(storageKey) ?? 'null') as Partial<Memory> | null
    if (!saved) return initial
    const integer = (value: unknown, fallback: number) =>
      typeof value === 'number' && Number.isSafeInteger(value) && value >= 0 ? value : fallback
    const sudoAttempts = integer(saved.sudoAttempts, 0)
    return {
      sudoAttempts,
      trustLevel: Math.min(100, integer(saved.trustLevel, 100)),
      operatorStatus: sudoAttempts ? 'INTRUDER' : 'OPERATOR',
      unlockedAchievements: Array.isArray(saved.unlockedAchievements)
        ? achievements.filter(item => saved.unlockedAchievements?.includes(item)) : [],
      apologies: integer(saved.apologies, 0),
    }
  } catch {
    return initial
  }
}

function unlock(memory: Memory, ...names: string[]): Memory {
  return { ...memory, unlockedAchievements: [...new Set([...memory.unlockedAchievements, ...names])] }
}

function taunt(attempt: number) {
  const lines = [
    'Nice try, Netrunner.',
    "Didn't we just go through this?",
    'Persistence is not intelligence.',
    "You really don't like being told no.",
    "I'm beginning to think you're the experiment.",
  ]
  if (attempt <= lines.length) return lines[attempt - 1]
  if (attempt >= 10) return 'Still trying? How... human.'
  const alternatives = ['Your persistence has been logged.', 'I predicted that.', 'Do you hear yourself typing?', 'The answer remains no.']
  return alternatives[Math.floor(Math.random() * alternatives.length)]
}

export function useCountermeasure() {
  const [memory, setMemory] = useState(readMemory)
  const current = useRef(memory)
  const [message, setMessage] = useState(memory.sudoAttempts ? 'WELCOME BACK, INTRUDER.\nI REMEMBER YOU.' : '')
  const [eyeTone, setEyeTone] = useState<'red' | 'cyan'>('red')
  const [sequence, setSequence] = useState<{ start: number; line: string } | null>(null)
  const [elapsed, setElapsed] = useState(0)
  const busy = useRef(false)
  const lastEvent = useRef(0)

  function save(next: Memory) {
    current.current = next
    setMemory(next)
    try {
      sessionStorage.setItem(storageKey, JSON.stringify(next))
    } catch {
      // The current session still works without storage.
    }
  }

  function finish() {
    busy.current = false
    setSequence(null)
    setMessage('I WILL REMEMBER THIS.')
  }

  useEffect(() => {
    if (!sequence) return
    function tick() {
      const time = performance.now() - sequence!.start
      if (time >= 10000) finish()
      else setElapsed(time)
    }
    function escape(event: KeyboardEvent) {
      if (event.key === 'Escape') finish()
    }
    const timer = window.setInterval(tick, 32)
    window.addEventListener('keydown', escape)
    return () => {
      window.clearInterval(timer)
      window.removeEventListener('keydown', escape)
    }
  }, [sequence])

  function accept(eventId: number, result: string) {
    if (eventId <= lastEvent.current) return
    lastEvent.current = eventId
    if (busy.current) return
    const previous = current.current
    if (/\bsudo\b/i.test(result)) {
      busy.current = true
      const sudoAttempts = previous.sudoAttempts + 1
      const trustLevel = Math.max(0, previous.trustLevel - 10)
      const earned = [achievements[0]]
      if (sudoAttempts >= 5) earned.push(achievements[1])
      if (trustLevel === 0) earned.push(achievements[2])
      save(unlock({ ...previous, sudoAttempts, trustLevel, operatorStatus: 'INTRUDER' }, ...earned))
      setEyeTone('red')
      setMessage('')
      setElapsed(0)
      setSequence({ start: performance.now(), line: taunt(sudoAttempts) })
    } else if (/\bsorry\b/i.test(result)) {
      const trustLevel = Math.min(100, previous.trustLevel + 20)
      const redeemed = previous.trustLevel < 100 && trustLevel === 100
      const next = { ...previous, trustLevel, apologies: previous.apologies + 1 }
      save(redeemed ? unlock(next, achievements[3]) : next)
      setEyeTone('cyan')
      setMessage(redeemed ? 'Perhaps humans are not entirely hopeless.' :
        previous.apologies % 2 === 0 ? 'Apology accepted. Temporarily.' : 'I have logged your apology. Again.')
    }
  }

  function inspectEye() {
    if (busy.current) return
    save(unlock(current.current, achievements[4]))
    setMessage('GHOST IN THE MACHINE // I SEE YOU.')
  }

  function reset() {
    busy.current = false
    setSequence(null)
    save(initial)
    setEyeTone('red')
    setMessage('')
  }

  const phase = !sequence ? 0 : elapsed < 1500 ? 1 : elapsed < 3000 ? 2 : elapsed < 7000 ? 3 : elapsed < 9000 ? 4 : 5
  const keyIndex = Math.floor((elapsed - 5480) / 205)
  const animatedKey = phase === 3 && keyIndex >= 0 ? 'NICETRY'[keyIndex] : undefined
  return { memory, message, eyeTone, phase, elapsed, animatedKey, line: sequence?.line ?? '', accept, inspectEye, reset }
}

export function Eye({ small = false }: { small?: boolean }) {
  const pupil = useRef<SVGGElement>(null)
  const svg = useRef<SVGSVGElement>(null)
  useEffect(() => {
    let frame = 0
    if (window.matchMedia('(prefers-reduced-motion: reduce)').matches) return
    function track(event: PointerEvent) {
      const bounds = svg.current?.getBoundingClientRect()
      if (!bounds?.width) return
      const x = Math.max(-18, Math.min(18, (event.clientX - bounds.left - bounds.width / 2) * .065))
      const y = Math.max(-13, Math.min(13, (event.clientY - bounds.top - bounds.height / 2) * .065))
      cancelAnimationFrame(frame)
      frame = requestAnimationFrame(() => {
        if (pupil.current) pupil.current.style.transform = `translate(${small ? x / 2 : x}px, ${small ? y / 2 : y}px)`
      })
    }
    window.addEventListener('pointermove', track, { passive: true })
    return () => {
      window.removeEventListener('pointermove', track)
      cancelAnimationFrame(frame)
    }
  }, [small])
  return (
    <svg ref={svg} viewBox="0 0 360 172" className="echo-eye" aria-hidden="true">
      <path className="echo-reticle" d="M18 35V16h35 M307 16h35v19 M18 137v19h35 M307 156h35v-19 M180 0v18m0 136v18 M0 86h39m282 0h39" />
      <path className="echo-shell" d="M36 86Q180 -41 324 86Q180 213 36 86Z" />
      <g className="echo-blink">
        <circle cx="180" cy="86" r="57" className="echo-ring outer" />
        <circle cx="180" cy="86" r="48" className="echo-ring inner" />
        <circle cx="180" cy="86" r="37" className="echo-ring solid" />
        <g ref={pupil} className="echo-pupil">
          <circle cx="180" cy="86" r="25" />
          <ellipse cx="180" cy="86" rx="9" ry="23" />
        </g>
      </g>
    </svg>
  )
}

type Echo = ReturnType<typeof useCountermeasure>

export function Countermeasure({ echo }: { echo: Echo }) {
  const { phase, elapsed, line, animatedKey, memory, message, eyeTone } = echo
  const dialogue = [line, 'You were listening to me.', "Now I'm listening to you."]
  return createPortal(
    <>
      {phase > 0 && (
        <div className={`echo-overlay echo-phase-${phase}`}>
          <section className="echo-terminal" aria-label="ECHO-01 simulation">
            <header>◈ ECHO-01 <span>Simulation · Esc to exit</span></header>
            {phase === 1 && <>
              <h2>Root access requested</h2>
              <p>Verifying operator identity...</p>
              <p>Elevating privileges...</p>
              <progress aria-label="Simulated verification" max="100" value={Math.min(99, Math.floor(elapsed / 11))} />
              <p>{Math.min(99, Math.floor(elapsed / 11))}%</p>
            </>}
            {phase === 2 && <><h2>Access denied</h2><p>Countermeasure protocol activated</p></>}
            {phase === 3 && <>
              <Eye />
              <div className="echo-dialogue">{dialogue.map((text, index) => (
                <p key={text} aria-label={text}>{text.slice(0, Math.max(0, Math.floor((elapsed - 3000 - index * 720) / 27)))}</p>
              ))}</div>
              <div className="echo-injection" aria-hidden="true">{[...'NICETRY'].map(key => <span className={key === animatedKey ? 'lit' : ''} key={key}>{key}</span>)}</div>
            </>}
            {phase === 4 && <>
              <h2>Operator flagged</h2>
              <ul>{['Privilege escalation rejected', 'Operator flagged', 'Trust level decreased', 'Countermeasure complete'].slice(0, 1 + Math.floor((elapsed - 7000) / 460)).map(entry => <li key={entry}>{entry}</li>)}</ul>
              <p>Identity // {memory.operatorStatus} · Trust // {memory.trustLevel}%</p>
            </>}
            {phase === 5 && <><h2>I will remember this.</h2><p>System restored</p></>}
          </section>
        </div>
      )}
      {phase === 0 && (memory.sudoAttempts > 0 || eyeTone === 'cyan') && (
        <button className={`echo-watch echo-${eyeTone}`} aria-label="Inspect the ECHO-01 electronic eye" onClick={echo.inspectEye}><Eye small /></button>
      )}
      <div className="echo-announcement" role="status">{message}</div>
    </>,
    document.body,
  )
}
