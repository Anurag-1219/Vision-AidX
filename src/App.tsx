import { useState, useEffect, useRef, useCallback } from 'react'

type ActionKey = 'detect' | 'ocr' | 'describe' | 'find' | 'currency'

interface ActionResult {
  key: ActionKey
  text: string
  timestamp: Date
}

function Waveform({ active }: { active: boolean }) {
  const bars = [0.3, 0.7, 1, 0.85, 0.5, 0.9, 0.6, 1, 0.4, 0.75, 0.95, 0.55, 0.8, 0.35, 0.65]
  return (
    <div role="img" aria-label={active ? 'Audio waveform — speaking' : 'Audio waveform — idle'} className="flex items-center gap-[3px] h-8">
      {bars.map((h, i) => (
        <span
          key={i}
          className="wave-bar inline-block w-[3px] rounded-full transition-colors duration-300"
          style={{
            '--delay': `${0.1 + i * 0.07}s`,
            height: active ? `${h * 100}%` : '20%',
            backgroundColor: active ? 'var(--cyan)' : 'var(--text-muted)',
            animationPlayState: active ? 'running' : 'paused',
            transform: active ? undefined : 'scaleY(0.3)',
          } as React.CSSProperties}
        />
      ))}
    </div>
  )
}

interface ActionBtnProps {
  label: string
  emoji: string
  color: string
  colorDim: string
  borderColor: string
  description: string
  loading: boolean
  onClick: () => void
}

function ActionBtn({ label, emoji, color, colorDim, borderColor, description, loading, onClick }: ActionBtnProps) {
  return (
    <button
      onClick={onClick}
      disabled={loading}
      aria-label={`${label} — ${description}`}
      aria-busy={loading}
      className="relative group flex flex-col items-center justify-center gap-3 p-6 rounded-2xl font-display font-700 text-center transition-all duration-200 active:scale-95 disabled:opacity-60 disabled:cursor-not-allowed min-h-[140px] sm:min-h-[160px] focus-visible:outline-none"
      style={{ backgroundColor: colorDim, border: `2px solid ${borderColor}`, color: color }}
      onMouseEnter={e => { if (!loading) (e.currentTarget as HTMLElement).style.backgroundColor = borderColor + '33' }}
      onMouseLeave={e => { (e.currentTarget as HTMLElement).style.backgroundColor = colorDim }}
    >
      <span className="text-4xl" role="img" aria-hidden="true">{emoji}</span>
      <span className="text-lg sm:text-xl leading-tight" style={{ fontFamily: 'var(--font-display)', fontWeight: 700, color: color }}>{label}</span>
      <span className="text-xs sm:text-sm font-normal leading-snug" style={{ fontFamily: 'var(--font-body)', color: color, opacity: 0.7 }}>{description}</span>
      {loading && (
        <span className="absolute inset-0 rounded-2xl flex items-center justify-center" style={{ backgroundColor: colorDim + 'cc' }}>
          <svg className="animate-spin w-8 h-8" viewBox="0 0 24 24" fill="none" aria-hidden="true">
            <circle cx="12" cy="12" r="10" stroke={color} strokeWidth="3" strokeOpacity="0.3" />
            <path d="M22 12a10 10 0 00-10-10" stroke={color} strokeWidth="3" strokeLinecap="round" />
          </svg>
        </span>
      )}
    </button>
  )
}

function matchCommand(command: string): { key: ActionKey; item?: string } | null {
  const c = command.toLowerCase()
  if (['where is', 'find', 'kahan hai', 'search'].some(w => c.includes(w))) {
    let cleaned = c
    for (const phrase of ['where is my', 'where is the', 'where is', 'find my', 'find the', 'find', 'kahan hai', 'search']) {
      cleaned = cleaned.replace(phrase, '')
    }
    return { key: 'find', item: cleaned.trim() || 'that item' }
  }
  if (['currency', 'note', 'rupee', 'money', 'paisa'].some(w => c.includes(w))) return { key: 'currency' }
  if (['detect', 'object', 'obstacle', 'item', 'kya hai', 'danger'].some(w => c.includes(w))) return { key: 'detect' }
  if (['read', 'text', 'padho', 'book', 'label'].some(w => c.includes(w))) return { key: 'ocr' }
  if (['describe', 'what', 'samne', 'see', 'look'].some(w => c.includes(w))) return { key: 'describe' }
  return null
}

export default function App() {
  const [muted, setMuted] = useState(false)
  const [speaking, setSpeaking] = useState(false)
  const [activeAction, setActiveAction] = useState<ActionKey | null>(null)
  const [output, setOutput] = useState<ActionResult | null>(null)
  const [voiceReady, setVoiceReady] = useState(false)
  const [listening, setListening] = useState(false)
  const [autoScanOn, setAutoScanOn] = useState(true)
  const [cameraReady, setCameraReady] = useState(false)
  const [cameraError, setCameraError] = useState(false)
  const [lang, setLang] = useState<'en' | 'hi'>('en')

  const videoRef = useRef<HTMLVideoElement>(null)
  const canvasRef = useRef<HTMLCanvasElement>(null)
  const outputRef = useRef<HTMLDivElement>(null)
  const recognitionRef = useRef<any>(null)
  const shouldListenRef = useRef(true)
  const speakingRef = useRef(false)
  const activeActionRef = useRef<ActionKey | null>(null)
  const langRef = useRef<'en' | 'hi'>('en')

  useEffect(() => { speakingRef.current = speaking }, [speaking])
  useEffect(() => { activeActionRef.current = activeAction }, [activeAction])
  useEffect(() => { langRef.current = lang }, [lang])

  // Public backend URL via ngrok tunnel — works from anywhere with
  // internet, not just the same WiFi network.
  const API_BASE = 'https://refusal-among-robust.ngrok-free.dev'

  useEffect(() => {
    let stream: MediaStream | null = null
    navigator.mediaDevices
      ?.getUserMedia({ video: { facingMode: { ideal: 'environment' } }, audio: false })
      .then(s => {
        stream = s
        if (videoRef.current) {
          videoRef.current.srcObject = s
          videoRef.current.play().catch(() => {})
          setCameraReady(true)
        }
      })
      .catch(() => setCameraError(true))
    return () => { stream?.getTracks().forEach(t => t.stop()) }
  }, [])

  function captureFrameAsBase64(): string | null {
    const video = videoRef.current
    const canvas = canvasRef.current
    if (!video || !canvas || video.videoWidth === 0) return null
    canvas.width = video.videoWidth
    canvas.height = video.videoHeight
    const ctx = canvas.getContext('2d')
    if (!ctx) return null
    ctx.drawImage(video, 0, 0)
    return canvas.toDataURL('image/jpeg', 0.8)
  }

  const speak = useCallback((text: string, onDone?: () => void) => {
    if (muted || !('speechSynthesis' in window)) { onDone?.(); return }
    recognitionRef.current?.stop()
    window.speechSynthesis.cancel()
    const utterance = new SpeechSynthesisUtterance(text)
    utterance.rate = 0.95
    utterance.lang = langRef.current === 'hi' ? 'hi-IN' : 'en-IN'
    utterance.onstart = () => setSpeaking(true)
    utterance.onend = () => { setSpeaking(false); onDone?.() }
    utterance.onerror = () => { setSpeaking(false); onDone?.() }
    window.speechSynthesis.speak(utterance)
  }, [muted])

  const stopSpeaking = useCallback(() => {
    window.speechSynthesis?.cancel()
    setSpeaking(false)
  }, [])

  const fetchOpts = (body: any) => ({
    method: 'POST',
    headers: {
      'Content-Type': 'application/json',
      // ngrok free tier shows a warning interstitial page unless this
      // header is sent — required for the tunnel to pass requests through.
      'ngrok-skip-browser-warning': 'true',
    },
    body: JSON.stringify(body),
  })

  const handleAction = useCallback(async (key: ActionKey, spokenItem?: string) => {
    stopSpeaking()
    setActiveAction(key)
    try {
      if (key === 'find') {
        const item = spokenItem ?? window.prompt('What are you looking for?')
        if (!item) { setActiveAction(null); recognitionRef.current?.start(); return }
        const response = await fetch(`${API_BASE}/api/find`, fetchOpts({ item }))
        const data = await response.json()
        const text: string = data.text ?? data.detail ?? 'No response.'
        setOutput({ key, text, timestamp: new Date() })
        setActiveAction(null)
        speak(text, () => { if (shouldListenRef.current) recognitionRef.current?.start() })
        return
      }

      const imageBase64 = captureFrameAsBase64()
      if (!imageBase64) throw new Error('Camera not ready yet.')

      const response = await fetch(`${API_BASE}/api/${key}`, fetchOpts({ image_base64: imageBase64, lang: langRef.current }))
      const data = await response.json()
      const text: string = data.text ?? data.detail ?? 'No response from server.'
      setOutput({ key, text, timestamp: new Date() })
      setActiveAction(null)
      setTimeout(() => {
        speak(text, () => { if (shouldListenRef.current) recognitionRef.current?.start() })
        outputRef.current?.focus()
      }, 150)
    } catch (err) {
      const text = 'Could not reach the VisionAid X backend. Make sure it is running and reachable.'
      setOutput({ key, text, timestamp: new Date() })
      setActiveAction(null)
      speak(text, () => { if (shouldListenRef.current) recognitionRef.current?.start() })
    }
  }, [speak, stopSpeaking])

  useEffect(() => {
    const SpeechRecognitionCtor = (window as any).SpeechRecognition || (window as any).webkitSpeechRecognition
    if (!SpeechRecognitionCtor) return

    const recognition = new SpeechRecognitionCtor()
    recognition.continuous = false
    recognition.interimResults = false
    recognition.lang = 'en-IN'

    recognition.onresult = (event: any) => {
      const command = event.results[event.results.length - 1][0].transcript
      const match = matchCommand(command)
      if (match) handleAction(match.key, match.item)
      else recognitionRef.current?.start()
    }
    recognition.onerror = () => {
      if (shouldListenRef.current) setTimeout(() => recognitionRef.current?.start(), 500)
    }
    recognition.onend = () => setListening(false)
    recognition.onstart = () => setListening(true)
    recognitionRef.current = recognition

    const introTimer = setTimeout(() => {
      setVoiceReady(true)
      speak('VisionAid X is ready.', () => recognitionRef.current?.start())
    }, 1200)

    const lastAutoTextRef = { current: '' }
    const lastAutoSpokenAtRef = { current: 0 }
    const autoScanInterval = setInterval(async () => {
      if (!autoScanOn || speakingRef.current || activeActionRef.current !== null) return
      const imageBase64 = captureFrameAsBase64()
      if (!imageBase64) return
      try {
        const response = await fetch(`${API_BASE}/api/detect`, fetchOpts({ image_base64: imageBase64, lang: langRef.current }))
        const data = await response.json()
        const text: string = data.text ?? ''
        const urgent: boolean = data.urgent ?? false
        if (!text) return
        const now = Date.now()
        const sameAsLast = text === lastAutoTextRef.current
        const cooldownPassed = now - lastAutoSpokenAtRef.current > 8000
        if (urgent || (!sameAsLast && cooldownPassed)) {
          recognitionRef.current?.stop()
          speak(text, () => { if (shouldListenRef.current) recognitionRef.current?.start() })
          lastAutoTextRef.current = text
          lastAutoSpokenAtRef.current = now
        }
      } catch {}
    }, 4000)

    const lastHazardTextRef = { current: '' }
    const hazardScanInterval = setInterval(async () => {
      if (!autoScanOn || speakingRef.current || activeActionRef.current !== null) return
      const imageBase64 = captureFrameAsBase64()
      if (!imageBase64) return
      try {
        const response = await fetch(`${API_BASE}/api/hazard_scan`, fetchOpts({ image_base64: imageBase64, lang: langRef.current }))
        const data = await response.json()
        const text: string = data.text ?? ''
        if (!text) return
        const isClear = /path is clear/i.test(text)
        const sameAsLast = text === lastHazardTextRef.current
        if (!isClear && !sameAsLast) {
          recognitionRef.current?.stop()
          speak(text, () => { if (shouldListenRef.current) recognitionRef.current?.start() })
        }
        lastHazardTextRef.current = text
      } catch {}
    }, 12000)

    return () => {
      shouldListenRef.current = false
      clearTimeout(introTimer)
      clearInterval(autoScanInterval)
      clearInterval(hazardScanInterval)
      recognition.onend = null
      recognition.stop()
    }
  }, [])

  const toggleMute = useCallback(() => {
    setMuted(m => { if (!m) stopSpeaking(); return !m })
  }, [stopSpeaking])

  return (
    <div className="min-h-screen" style={{ backgroundColor: 'var(--background)', fontFamily: 'var(--font-body)' }}>
      <div className="max-w-4xl mx-auto px-4 pb-12 pt-4 sm:px-6 sm:pt-6">

        <header className="flex items-center justify-between mb-6 rounded-2xl px-5 py-4 flex-wrap gap-3" style={{ backgroundColor: 'var(--surface)', border: '1px solid var(--border-bright)' }}>
          <div>
            <h1 className="text-xl sm:text-2xl font-900" style={{ fontFamily: 'var(--font-display)', color: 'var(--text-primary)' }}>
              VisionAid<span style={{ color: 'var(--cyan)' }}>&nbsp;X</span>
            </h1>
            <span className="text-xs font-600 uppercase tracking-widest" style={{ fontFamily: 'var(--font-mono)', color: listening ? 'var(--cyan)' : 'var(--text-muted)' }}>
              {listening ? 'Listening…' : voiceReady ? 'Voice Ready' : cameraReady ? 'Starting…' : 'Waiting for camera permission…'}
            </span>
          </div>
          <div className="flex items-center gap-2 flex-wrap">
            <button onClick={() => setLang(l => l === 'en' ? 'hi' : 'en')} className="px-4 py-2 rounded-xl text-sm font-600" style={{ backgroundColor: 'var(--surface-2)', border: '1px solid var(--border)', color: 'var(--text-secondary)' }}>
              {lang === 'hi' ? 'हिंदी' : 'English'}
            </button>
            <button onClick={() => setAutoScanOn(v => !v)} className="px-4 py-2 rounded-xl text-sm font-600" style={{ backgroundColor: autoScanOn ? 'var(--cyan-dim)' : 'var(--surface-2)', border: `1.5px solid ${autoScanOn ? 'var(--cyan)' : 'var(--border)'}`, color: autoScanOn ? 'var(--cyan)' : 'var(--text-secondary)' }}>
              {autoScanOn ? 'Auto-Scan On' : 'Auto-Scan Off'}
            </button>
            <button onClick={toggleMute} className="px-4 py-2 rounded-xl text-sm font-600" style={{ backgroundColor: muted ? 'rgba(239,68,68,0.15)' : 'var(--cyan-dim)', border: `1.5px solid ${muted ? 'rgba(239,68,68,0.5)' : 'var(--cyan)'}`, color: muted ? '#f87171' : 'var(--cyan)' }}>
              {muted ? 'Muted' : 'Audio On'}
            </button>
          </div>
        </header>

        <section className="mb-6 rounded-2xl overflow-hidden relative" style={{ border: '1.5px solid var(--border-bright)', backgroundColor: 'var(--surface)', aspectRatio: '16/9' }}>
          <video ref={videoRef} playsInline muted className="w-full h-full object-cover" style={{ display: cameraReady ? 'block' : 'none' }} />
          <canvas ref={canvasRef} style={{ display: 'none' }} />
          {!cameraReady && (
            <div className="absolute inset-0 flex items-center justify-center text-center p-6">
              <p style={{ color: 'var(--text-secondary)' }}>
                {cameraError ? 'Camera permission denied. Please allow camera access and reload.' : 'Requesting camera access…'}
              </p>
            </div>
          )}
        </section>

        <section className="mb-6">
          <div className="grid grid-cols-2 sm:grid-cols-3 gap-3 sm:gap-4">
            <ActionBtn label="Detect Objects & Safety" emoji="🛡️" color="var(--blue)" colorDim="var(--blue-dim)" borderColor="rgba(59,130,246,0.5)" description="Say 'detect' — or click" loading={activeAction === 'detect'} onClick={() => handleAction('detect')} />
            <ActionBtn label="Read Text / OCR" emoji="📖" color="var(--green)" colorDim="var(--green-dim)" borderColor="rgba(16,185,129,0.5)" description="Say 'read' — or click" loading={activeAction === 'ocr'} onClick={() => handleAction('ocr')} />
            <ActionBtn label="Describe Scene" emoji="👁️" color="var(--purple)" colorDim="var(--purple-dim)" borderColor="rgba(168,85,247,0.5)" description="Say 'describe' — or click" loading={activeAction === 'describe'} onClick={() => handleAction('describe')} />
            <ActionBtn label="Find My Item" emoji="🔍" color="var(--amber)" colorDim="var(--amber-dim)" borderColor="rgba(245,158,11,0.5)" description="Say 'where is my...' — or click" loading={activeAction === 'find'} onClick={() => handleAction('find')} />
            <ActionBtn label="Currency" emoji="💵" color="var(--green)" colorDim="var(--green-dim)" borderColor="rgba(16,185,129,0.5)" description="Say 'currency' — or click" loading={activeAction === 'currency'} onClick={() => handleAction('currency')} />
          </div>
        </section>

        <section aria-live="polite">
          <div className="rounded-2xl p-5 sm:p-6" style={{ backgroundColor: 'var(--surface)', border: `1.5px solid ${speaking ? 'var(--cyan)' : 'var(--border)'}` }}>
            <div className="flex items-center justify-between mb-4">
              <span className="text-sm font-600 uppercase tracking-widest" style={{ fontFamily: 'var(--font-mono)', color: speaking ? 'var(--cyan)' : 'var(--text-muted)' }}>
                {speaking ? 'Speaking…' : output ? 'Output Ready' : 'Awaiting Command'}
              </span>
              <Waveform active={speaking} />
            </div>
            <div ref={outputRef} tabIndex={output ? 0 : -1} className="min-h-[100px] rounded-xl p-4" style={{ backgroundColor: 'var(--surface-2)', border: '1px solid var(--border)' }}>
              {output ? (
                <p className="text-lg leading-relaxed" style={{ color: 'var(--text-primary)' }}>{output.text}</p>
              ) : (
                <p style={{ color: 'var(--text-muted)' }}>Say a command, or press a button.</p>
              )}
            </div>
          </div>
        </section>
      </div>
    </div>
  )
}
