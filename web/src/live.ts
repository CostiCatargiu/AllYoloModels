import type { FrameHeader, Gpu, LiveParams, Phase, SourceInfo, Status } from './types'

export interface Sample {
  t: number
  fps: number
  pre: number
  inf: number
  post: number
  total: number
  n: number
  counts: Record<number, number>
}

const dec = new TextDecoder()
const RING = 600

/**
 * One browser connection to a running session. Frames bypass React: they are decoded and handed to `onFrame`,
 * which draws them. The React side only reads the counters on a timer.
 */
export class LiveSession {
  status: Status = 'connecting'
  error: string | null = null
  names: Record<number, string> = {}
  device = ''
  task: 'detect' | 'segment' | 'pose' | 'classify' = 'detect'
  skeleton: number[][] | null = null
  runId: string | null = null
  phases: Phase[] = []
  log: string[] = []
  startedAt = Date.now()
  model = ''
  source: SourceInfo | null = null
  params: LiveParams | null = null
  summary: { frames: number; avg_ms: number; avg_fps: number | null; output: string | null } | null = null
  gpus: Gpu[] = []
  gpuHist: { util: number; mem: number }[] = []
  samples: Sample[] = []
  perFrame: number[] = []           // detections per frame index, -1 = not processed yet
  classTotals: Record<number, { count: number; conf: number }> = {}
  framesSeen = 0
  last: { hdr: FrameHeader; bitmap: ImageBitmap } | null = null
  onFrame: (() => void) | null = null
  private ws: WebSocket
  private busy = false
  private pending: [FrameHeader, Blob] | null = null
  private closed = false

  constructor(public id: string) {
    const proto = location.protocol === 'https:' ? 'wss' : 'ws'
    this.ws = new WebSocket(`${proto}://${location.host}/ws/sessions/${id}`)
    this.ws.binaryType = 'arraybuffer'
    this.ws.onmessage = e => this.message(e.data as ArrayBuffer)
    this.ws.onclose = () => {
      if (!this.closed && !['stopped', 'finished', 'error'].includes(this.status)) this.status = 'stopped'
    }
  }

  send(obj: unknown) {
    if (this.ws.readyState === WebSocket.OPEN) this.ws.send(JSON.stringify(obj))
  }

  private pend: Partial<LiveParams> = {}
  private timer: number | null = null

  /** Applies locally at once and sends to the server at most every 40 ms, so sliders feel instant. */
  set(p: Partial<LiveParams>) {
    if (this.params) this.params = { ...this.params, ...p }
    Object.assign(this.pend, p)
    if (this.timer === null) {
      this.timer = window.setTimeout(() => {
        this.send({ set: this.pend })
        this.pend = {}
        this.timer = null
      }, 40)
    }
  }

  seek(frame: number) {
    this.send({ cmd: 'seek', frame })
  }

  close() {
    this.closed = true
    this.ws.close()
    this.last?.bitmap.close()
  }

  private message(buf: ArrayBuffer) {
    const dv = new DataView(buf)
    const kind = dv.getUint8(0)
    const hl = dv.getUint32(1, true)
    const pl = dv.getUint32(5, true)
    const hdr = JSON.parse(dec.decode(new Uint8Array(buf, 9, hl)))
    if (kind === 0) this.enqueue(hdr as FrameHeader, new Blob([new Uint8Array(buf, 9 + hl, pl)], { type: 'image/jpeg' }))
    else this.event(hdr)
  }

  private enqueue(h: FrameHeader, b: Blob) {
    if (this.busy) {
      this.pending = [h, b]                  // keep only the newest while one is decoding
      return
    }
    this.busy = true
    createImageBitmap(b)
      .then(bm => this.frame(h, bm))
      .catch(() => undefined)
      .finally(() => {
        this.busy = false
        if (this.pending) {
          const [ph, pb] = this.pending
          this.pending = null
          this.enqueue(ph, pb)
        }
      })
  }

  private frame(h: FrameHeader, bm: ImageBitmap) {
    this.last?.bitmap.close()
    this.last = { hdr: h, bitmap: bm }
    this.framesSeen++
    const counts: Record<number, number> = {}
    const cls = this.task === 'classify'
    const ds = cls ? h.dets.slice(0, 1) : h.dets          // a classifier's answer is its first class
    for (const d of ds) {
      counts[d[0]] = (counts[d[0]] ?? 0) + 1
      const c = (this.classTotals[d[0]] ??= { count: 0, conf: 0 })
      c.count++
      c.conf += d[1]
    }
    this.samples.push({ t: h.ts, fps: h.fps, pre: h.t.pre, inf: h.t.inf, post: h.t.post, total: h.t.total, n: ds.length, counts })
    const v = cls ? Math.round((h.dets[0]?.[1] ?? 0) * 100) : h.dets.length
    if (this.samples.length > RING) this.samples.splice(0, this.samples.length - RING)
    if (h.total) {
      if (this.perFrame.length !== h.total) this.perFrame = Array.from({ length: h.total }, (_, i) => this.perFrame[i] ?? -1)
      this.perFrame[h.frame] = v
    } else {
      this.perFrame.push(v)
      if (this.perFrame.length > 400) this.perFrame.splice(0, this.perFrame.length - 400)
    }
    this.onFrame?.()
  }

  private event(e: Record<string, any>) {
    switch (e.type) {
      case 'status':
        this.status = e.status
        if (e.error) this.error = e.error
        break
      case 'ready':
        this.names = Object.fromEntries(Object.entries(e.names ?? {}).map(([k, v]) => [Number(k), String(v)]))
        this.device = e.device
        this.model = e.model
        this.task = e.task ?? 'detect'
        this.skeleton = e.skeleton ?? null
        this.source = e.source
        this.status = 'running'
        break
      case 'phases':
        this.phases = e.phases
        break
      case 'log':
        this.log.push(...(e.lines as string[]))
        if (this.log.length > 400) this.log.splice(0, this.log.length - 400)
        break
      case 'params':
        this.params = e.params
        this.runId = e.run ?? this.runId
        break
      case 'summary':
        this.summary = { frames: e.frames, avg_ms: e.avg_ms, avg_fps: e.avg_fps, output: e.output }
        break
      case 'error':
        this.error = e.message
        this.status = 'error'
        break
      case 'system': {
        this.gpus = e.gpus ?? []
        const g = this.gpus[0]
        if (g) {
          this.gpuHist.push({ util: g.util ?? 0, mem: g.mem_total ? ((g.mem_used ?? 0) / g.mem_total) * 100 : 0 })
          if (this.gpuHist.length > 180) this.gpuHist.shift()
        }
        break
      }
    }
  }
}
