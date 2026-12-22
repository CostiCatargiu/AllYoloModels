/* Reads the console output of a training (Ultralytics, YOLOv5, YOLOv7, YOLOv9) and turns it into named numbers:
 * the columns of the progress line ("1/10  11.3G  2.957  5.251 ...") get the names of the header line printed above it
 * ("Epoch GPU_mem box_loss cls_loss ..."), and the validation summary ("all 3973 9120 0.61 0.52 ...") those of its own. */

export interface Stat { key: string; label: string; value: string; hint: string }
export interface TrainLive {
  epoch: number | null          // 1-based
  epochs: number | null
  batch: number | null
  batches: number | null
  rate: string | null
  left: string | null           // time left in this epoch, as the trainer prints it
  progress: number              // 0..1 over the whole training
  train: Stat[]                 // the current batch
  val: Stat[]                   // the last validation
  valEpoch: number | null
  lines: string[]               // the output, one progress line per epoch instead of hundreds
}

const NAMES: Record<string, [string, string]> = {
  gpu_mem: ['GPU memory', 'Memory the training uses on the graphics card'],
  box_loss: ['Box loss', 'How far the predicted boxes are from the labelled ones. Lower is better.'],
  box: ['Box loss', 'How far the predicted boxes are from the labelled ones. Lower is better.'],
  box_om: ['Box loss', 'How far the predicted boxes are from the labelled ones. Lower is better.'],
  cls_loss: ['Class loss', 'How wrong the predicted classes are. Lower is better.'],
  cls: ['Class loss', 'How wrong the predicted classes are. Lower is better.'],
  cls_om: ['Class loss', 'How wrong the predicted classes are. Lower is better.'],
  dfl_loss: ['DFL loss', 'Distribution focal loss: how precisely the box edges are placed. Lower is better.'],
  dfl_om: ['DFL loss', 'Distribution focal loss: how precisely the box edges are placed. Lower is better.'],
  rpn_loss: ['Proposal box loss', 'How far the region proposals are from the labelled boxes (R-CNN models). Lower is better.'],
  ctr_loss: ['Centerness loss', 'How well it predicts how central each point is in its object (FCOS). Lower is better.'],
  obj_loss: ['Objectness loss', 'How well it tells objects from background. Lower is better.'],
  obj: ['Objectness loss', 'How well it tells objects from background. Lower is better.'],
  seg_loss: ['Mask loss', 'How far the predicted outlines are from the labelled ones. Lower is better.'],
  sem_loss: ['Semantic loss', 'Extra per-pixel class loss some segmentation models use while training. Lower is better.'],
  pose_loss: ['Keypoint loss', 'How far the predicted keypoints are from the labelled ones. Lower is better.'],
  kobj_loss: ['Keypoint visibility loss', 'How well it predicts which keypoints are visible. Lower is better.'],
  total: ['Total loss', 'All the losses added up. Lower is better.'],
  loss: ['Loss', 'How wrong the predicted classes are (cross-entropy). Lower is better.'],
  top1_acc: ['Top-1 accuracy', 'Share of validation pictures whose most likely class is the right one. Higher is better.'],
  top5_acc: ['Top-5 accuracy', 'Share of validation pictures whose right class is among the 5 most likely. Higher is better.'],
  instances: ['Objects in batch', 'Labelled objects in the pictures of the current batch'],
  labels: ['Objects in batch', 'Labelled objects in the pictures of the current batch'],
  targets: ['Objects in batch', 'Labelled objects in the pictures of the current batch'],
  size: ['Image size', 'Pixels on the long side the pictures are resized to'],
  img_size: ['Image size', 'Pixels on the long side the pictures are resized to'],
  images: ['Pictures', 'Validation pictures'],
  p: ['Precision', 'Of the boxes it found, the share that are right. Higher is better.'],
  r: ['Recall', 'Of the labelled objects, the share it found. Higher is better.'],
  map50: ['mAP50', 'Average precision when a box counts as right from 50 % overlap. Higher is better.'],
  'map@.5': ['mAP50', 'Average precision when a box counts as right from 50 % overlap. Higher is better.'],
  'map50-95': ['mAP50-95', 'Average precision over overlap rules from 50 to 95 %: the main accuracy score. Higher is better.'],
  'map@.5:.95': ['mAP50-95', 'Average precision over overlap rules from 50 to 95 %: the main accuracy score. Higher is better.'],
}
const GROUP: Record<string, string> = { Box: '', Mask: 'Mask ', Pose: 'Keypoint ' }

const PROGRESS = /^\s*(\d+)\/(\d+)\s+\S/
const isBar = (t: string) => /%|\||[━─█▏▎▍▌▋▊▉]/.test(t)

function name(tok: string, group = '', val = false): [string, string] {
  const clean = tok.replace(/[()]/g, '').replace(/:$/, '')
  const k = clean.toLowerCase()
  if (val && (k === 'instances' || k === 'labels')) return ['Labelled objects', 'Labelled objects in the validation pictures']
  const n = NAMES[k] ?? [clean, '']
  return group ? [`${group}${n[0]}`, n[1]] : n
}

/** The column names of a header line, stopping where a progress bar starts. Box(P R ...) / Mask(P ...) groups are kept. */
function headerCols(line: string, first: string): { label: string; hint: string; key: string }[] {
  const t = line.trim().split(/\s+/)
  const out: { label: string; hint: string; key: string }[] = []
  let group = ''
  for (const tok of t.slice(1)) {
    if (isBar(tok)) break
    const m = tok.match(/^(Box|Mask|Pose)\((.*)$/)
    let core = tok
    if (m) { group = GROUP[m[1]]; core = m[2] }
    const [label, hint] = name(core, group, first === 'val')
    out.push({ key: `${first}:${group}${core}`, label, hint })
    if (tok.includes(')')) group = ''
  }
  return out
}

export function parseTrainLog(raw: string[], epochsAsked: number | null): TrainLive {
  let trainHead: ReturnType<typeof headerCols> = []
  let valHead: ReturnType<typeof headerCols> = []
  let last: string | null = null
  let lastVal: string | null = null
  let valEpoch: number | null = null
  let cur: number | null = null
  const lines: string[] = []
  let prevKey = ''
  for (const ln of raw) {
    const t = ln.trim()
    const first = t.split(/\s+/)[0] ?? ''
    if (/^epoch$/i.test(first) && t.split(/\s+/).length >= 4) trainHead = headerCols(t, 'train')
    else if (first === 'Class' && /Images/.test(t)) valHead = headerCols(t, 'val')
    else if (first === 'classes' && /top1_acc/.test(t)) valHead = headerCols(t, 'val')
    else if (first === 'all' && valHead.length) { lastVal = t; valEpoch = cur }
    const m = t.match(PROGRESS)
    if (m) { last = t; cur = Number(m[1]) }
    // keep one line per stretch of progress updates (the last one), so the header stays next to its numbers
    const key = m ? `p${m[1]}` : first === 'Class' && isBar(t) ? 'val' : ''
    if (key && key === prevKey && lines.length) lines[lines.length - 1] = ln
    else lines.push(ln)
    prevKey = key
  }
  const live: TrainLive = { epoch: null, epochs: epochsAsked, batch: null, batches: null, rate: null, left: null, progress: 0, train: [], val: [], valEpoch: null, lines }
  if (last) {
    const m = last.match(PROGRESS)!
    let a = Number(m[1]); let b = Number(m[2])
    if (epochsAsked && b === epochsAsked - 1) { a += 1; b += 1 }          // YOLOv5/v7/v9 count epochs from 0
    live.epoch = a; live.epochs = b
    const toks = last.split(/\s+/).filter(Boolean).slice(1)
    const vals: string[] = []
    for (const tok of toks) {
      if (isBar(tok)) break
      vals.push(tok.replace(/:$/, ''))
      if (tok.endsWith(':')) break
    }
    live.train = trainHead.map((h, i) => ({ ...h, value: vals[i] ?? '' })).filter(s => s.value)
    const bars = [...last.matchAll(/(\d+)\/(\d+)/g)]
    const bt = bars.length > 1 ? bars[bars.length - 1] : null
    if (bt) { live.batch = Number(bt[1]); live.batches = Number(bt[2]) }
    live.rate = last.match(/([\d.]+\s?(?:it\/s|s\/it))/)?.[1] ?? null
    live.left = last.match(/<\s*([\d:.]+s?)/)?.[1] ?? null
    const within = live.batch && live.batches ? live.batch / live.batches : 0
    live.progress = Math.min(1, Math.max(0, ((a - 1) + within) / Math.max(1, b)))
  }
  if (lastVal) {
    const v = lastVal.split(/\s+/).slice(1)
    live.val = valHead.map((h, i) => ({ ...h, value: v[i] ?? '' })).filter(s => s.value && s.label !== 'Pictures')
    live.valEpoch = valEpoch
  }
  return live
}

export function niceLeft(s: string | null) {
  if (!s) return ''
  if (/^\d+(\.\d+)?s$/.test(s)) { const n = Number(s.slice(0, -1)); return n < 60 ? `${Math.round(n)} s` : `${Math.round(n / 60)} min` }
  const p = s.split(':').map(Number)
  const sec = p.reduce((acc, x) => acc * 60 + x, 0)
  return sec < 60 ? `${Math.round(sec)} s` : sec < 3600 ? `${Math.round(sec / 60)} min` : `${(sec / 3600).toFixed(1)} h`
}
