/** What a segmentation or pose model adds to a box, as fractions of the frame:
 *  s = outline [x, y, x, y, ...], k = keypoints [x, y, confidence, ...] */
export interface Shape { s?: number[]; k?: number[]; id?: number }
/** cls, confidence, then x1 y1 x2 y2 as fractions (0..1) of the frame, then the outline or keypoints if the model has them */
export type Det = [number, number, number, number, number, number] | [number, number, number, number, number, number, Shape]

export interface FrameHeader {
  frame: number
  total: number | null
  w: number
  h: number
  pw: number
  ph: number
  dets: Det[]
  t: { pre: number; inf: number; post: number; total: number }
  fps: number
  loop: number
  ts: number
  grid?: number[][]          // the tiles of sliced inference, as fractions of the picture
}

export type Task = 'detect' | 'segment' | 'pose' | 'classify'

/** Published accuracy and size of a model (model_stats.yaml). */
export interface ModelStats {
  map?: number      // COCO val mAP50-95, boxes
  mask?: number
  pose?: number
  top1?: number     // ImageNet-1k, %
  top5?: number
  params?: number   // millions
  gflops?: number
  size?: number     // px the numbers were measured at
  mb?: number
}

export interface Family {
  family: string
  title: string
  group?: string
  line?: string
  imgsz?: number | null
  notes?: string | null
  stats?: Record<string, ModelStats>
  year?: number
  released?: string
  note?: string | null
  backend: string
  env: string
  models: string[]
  ready: boolean
  planned: boolean
  task?: Task
  hint: string | null
  installable?: boolean
  exportable?: boolean
  export_note?: string | null
}

export interface WeightFile {
  label: string
  path: string
  model: string | null
  kind: 'trained' | 'pretrained' | 'exported' | 'ours'
  run?: string
  format?: 'onnx' | 'engine'
  half?: boolean | null
  imgsz?: number | null
  size?: number
  source?: string
}

export interface BenchRow {
  label: string
  fmt: string
  error?: string
  imgsz?: number
  device_name?: string
  load_s?: number
  frames?: number
  ms_mean?: number
  ms_median?: number
  ms_p95?: number
  fps?: number
  pre_ms?: number
  inf_ms?: number
  post_ms?: number
  dets_per_frame?: number
  precision?: number
  recall?: number
  f1?: number
  baseline?: boolean
  weights?: string
  providers?: string[]
  fallback?: boolean
}

export interface JobResult {
  files?: { format: string; path: string; mb: number }[]
  model?: string
  source?: string
  frames?: number
  rows?: BenchRow[]
  device?: string
  set?: string | null
  images?: number
  boxes?: number
  note?: string
  classes?: string[]
}

export interface Gpu {
  index: number
  name: string
  util: number | null
  mem_used: number | null
  mem_total: number | null
  temp: number | null
  power: number | null
}

export interface ServerInfo {
  version: string
  root: string
  roots: string[]
  gpus: Gpu[]
  defaults: Record<string, number | string>
}

export interface SliceParams {
  on: boolean
  size: number
  overlap: number
  full: boolean
  merge: 'greedy_nmm' | 'nmm' | 'nms'
  metric: 'ios' | 'iou'
  thr: number
}

export const DEFAULT_SLICE: SliceParams = { on: true, size: 640, overlap: 0.2, full: false, merge: 'greedy_nmm', metric: 'ios', thr: 0.5 }

export interface LiveParams {
  conf: number
  iou: number
  classes: number[] | null
  imgsz: number
  realtime: boolean
  loop: boolean
  paused: boolean
  preview_width: number
  jpeg_quality: number
  slice?: SliceParams | null
  track?: 'off' | 'sort' | 'bytetrack'   // follow the detections from frame to frame and number them
}

export interface SourceInfo {
  path: string
  kind: 'video' | 'images'
  fps: number
  total: number | null
  seekable: boolean
  live: boolean
}

export type Status = 'connecting' | 'starting' | 'loading' | 'running' | 'ended' | 'finished' | 'stopped' | 'error'

/** What is drawn on top of the frame. All of it happens in the browser, so changes apply instantly. */
export interface Display {
  showBoxes: boolean
  showMasks: boolean
  showKeypoints: boolean
  showPanel: boolean
  showCounts: boolean
  showTiles: boolean
  hideLabels: boolean
  hideConf: boolean
  fontSize: number
  fontThickness: number
  lineSpacing: number
  top: number
  boxThickness: number
  labelSize: number
}

export const DEFAULT_DISPLAY: Display = {
  showBoxes: true,
  showMasks: true,
  showKeypoints: true,
  showPanel: true,
  showCounts: false,
  showTiles: true,
  hideLabels: false,
  hideConf: false,
  fontSize: 1,
  fontThickness: 0,
  lineSpacing: 0,
  top: 20,
  boxThickness: 0,
  labelSize: 0,
}

export interface RunSummary {
  id: string
  model: string | null
  family: string | null
  weights: string | null
  source: string | null
  source_exists: boolean
  created: string | null
  status: string | null
  live: boolean
  frames: number
  avg_ms: number | null
  conf: number | null
  size: number
  has_names: boolean
  thumb?: string | null
  output: string | null
  seconds: number | null
}

export interface RunDetail extends RunSummary {
  names: Record<string, string>
  task?: 'detect' | 'segment' | 'pose' | 'classify'
  skeleton?: number[][] | null
  params: Record<string, unknown>
  media: { fps: number; total: number | null; w: number; h: number } | null
  is_video: boolean
  images?: string[] | null        // an image run: its pictures in frame order, relative to image_root
  image_root?: string | null
}

export interface Phase {
  key: string
  title: string
  state: 'pending' | 'active' | 'done' | 'error'
  detail: string
  progress: number | null
  secs: number | null
}

export interface SourceInfoProbe {
  kind: 'video' | 'image' | 'folder'
  name: string
  path: string
  size?: number
  fps?: number
  total?: number | null
  w?: number
  h?: number
  duration?: number
  count?: number
  first?: string | null
}

export interface WeightItem {
  model: string
  file: string
  kind: 'inference' | 'training' | 'support'
  url: string | null
  path: string
  exists: boolean
  size: number | null
}

export interface LibFamily {
  family: string
  title: string
  year?: number
  released?: string
  backend: string
  planned: boolean
  note?: string | null
  models: string[]
  env_name?: string
  repo?: { path: string; ok: boolean; url: string; ref: string | null } | null
  env?: { python: string; source: string; exists: boolean; own: boolean; configured: boolean; probed: boolean; torch?: string | null; cuda?: boolean; gpu?: string | null; ultralytics?: string | null; error?: string | null }
  weights?: WeightItem[]
  python_max?: string | null
  notes?: string | null
  installed?: boolean
  needs_install?: boolean
}

export interface InstallStep {
  key: string
  title: string
  detail: string
  state: 'pending' | 'active' | 'done' | 'error'
  progress: number | null
  secs: number | null
}

export interface InstallInfo {
  id: string
  title: string
  family: string
  kind?: 'install' | 'export' | 'bench' | 'propose' | 'train' | 'dataset' | 'benchmark' | 'dsexport' | 'roboflow' | 'luggage' | 'autolabel' | 'zs-install' | 'openimages' | 'oid-import'
  result?: JobResult | null
  state: 'running' | 'done' | 'error' | 'cancelled'
  error: string | null
  warnings: string[]
  steps: InstallStep[]
  log: string[]
  log_n: number
  seconds: number
}

export interface InstallRequest {
  family: string
  kind?: 'family' | 'url'
  models?: string[]
  training?: boolean
  python?: string
  url?: string
}

/* ---- labeling */
export interface LabelSplit { id: string; images: string; labels: string; layout: 'yolo' | 'plain' }
export interface SuggestionSet { id: string; kind: 'model' | 'folder' | 'file'; title: string; created: string; images: number; boxes: number; note?: string; model?: string; split?: string; dir?: string }
export interface QueueMeta { id: string; title: string; source: string; split: string; images: number; rows: number; missing: number; reasons: Record<string, number>; has_priority: boolean; created: string }
export interface Workspace { mode: 'inplace' | 'separate'; out: string | null; flat: string | null; configured: boolean; edits: string; export: string }
export interface LabelProject {
  ref: string
  home: string
  name: string
  yaml: string | null
  classes: string[]
  classes_from: string
  notes: string[]
  splits: LabelSplit[]
  workspace: Workspace
  suggestions: SuggestionSet[]
  queues: QueueMeta[]
}
/** name, boxes (-1: there is no label file), reviewed 0/1, suggestions that disagree, strongest of them in percent, edited 0/1, queue priority, queue reasons ("a|b") */
export type LabelRow = [string, number, number, number, number, number, number, string]
export interface LabelBox { c: number; x: number; y: number; w: number; h: number }
export interface Suggestion { i: number; c: number; conf: number; x: number; y: number; w: number; h: number; kind: 'match' | 'swap' | 'new'; ref: number | null; gone: boolean }
export interface LabelItem {
  name: string
  path: string
  boxes: LabelBox[]
  orig: LabelBox[]
  polys: { c: number; pts: number[] }[]
  mtime: number | null
  has_file: boolean
  reviewed: boolean
  edited: boolean
  backup: boolean
  label_file: string
  source_label: string
  size: number
  priority: number
  reasons: string[]
  detail: string[]
  suggestions: Suggestion[]
}
export interface ExportResult { path: string; images: number; edited: number; mode: 'full' | 'edited' }

export interface FoundFile { kind: 'queue' | 'preds'; path: string; name: string; folder: string; rows: number; matches: number; mtime: number }
export interface Discovered { found: FoundFile[]; searched: string[]; complete: boolean; total: number }

export interface TrainDataset {
  ref: string
  title: string
  task: 'detect' | 'segment' | 'pose'
  example: boolean
  note?: string
  source?: string
  nc?: number
  names?: string[]
  splits: Record<string, number>
  error?: string
  mini?: boolean
}
export interface TrainHeadline { mAP50?: number | null; mAP50_95?: number | null; mask_mAP50_95?: number | null; pose_mAP50_95?: number | null; box_loss?: number | null; cls_loss?: number | null; top1?: number | null; top5?: number | null; loss?: number | null }
export interface TrainRun {
  id: string
  model: string
  family: string
  dataset: string | null
  tag: string | null
  status: string
  error: string | null
  created: string | null
  finished: string | null
  seconds: number | null
  epochs: number | null
  done: number
  imgsz: number | null
  batch: number | null
  last: TrainHeadline
  best: string | null
  metrics: { precision?: number; recall?: number; mAP50?: number; mAP50_95?: number; top1?: number; top5?: number } | null
  title?: string | null; imported?: string | null      // a training made outside AllYolo: where its files are
}
export interface TrainImportItem {
  weights: string; folder: string | null; size: number; name: string; note?: string; model: string | null; task?: Task | null; names: string[]
  dataset: string | null; epochs: number | null; done: number | null; imgsz: number | null; batch: number | null; date: string | null; version?: string | null
  table: string | null; metrics: { precision?: number; recall?: number; mAP50?: number; mAP50_95?: number; top1?: number }; plots: number; arch: string | null; already: string | null
}
export interface TrainDetail extends TrainRun { rows: Record<string, number | null>[]; log: string[]; path: string }
export interface JobItem { id: string; title: string; family: string; state: InstallInfo['state']; kind: InstallInfo['kind']; result: { tag?: string; id?: string; bench?: string } | null }
export interface TrainFile { path: string; name: string; size: number; kind: 'image' | 'csv' | 'text' | 'weights' | 'video' | 'other' }

/* ---------------------------------------------------------------- Datasets page */
export interface BenchDataset {
  id: string; title: string; group: string; task: Task; images: string; classes: number; gb: number
  how: 'coco-val' | 'voc' | 'zip' | 'ultralytics' | 'import'; src: string; note: string
  ready: boolean; partial: boolean; busy?: boolean; ref: string; folder: string
  info: { date?: string; images?: number; splits?: Record<string, number>; parts?: string[]; val_images?: number; train_images?: number } | null
  more?: { by?: string; year?: number; site?: string; size?: string; splits?: string; metric?: string; terms?: string; names?: string[]; classes_note?: string; source?: string }
}
export interface RoboflowItem { workspace: string; project: string; version: number; task: Task; title: string; type?: string; images: number; downloaded: string; url: string; folder: string; ref: string }
export interface RoboflowMine { id: string; title: string; workspace: string; project: string; version: number | null; task: Task | 'auto'; note: string; user: boolean; ready: boolean; ref?: string; folder?: string; images?: number }
export interface RoboflowState { key: { saved: boolean; hint: string }; root: string; items: RoboflowItem[]; mine: RoboflowMine[] }
export interface OpenImagesClass { id: string; name: string }
export interface OpenImagesItem { name: string; title: string; kind: 'boxes' | 'labels'; task: Task; classes: string[]; splits: Record<string, number>; images: number; limit?: number | null; source?: string; folder: string; ref: string; downloaded: string }
export interface OpenImagesState { root: string; items: OpenImagesItem[]; index: { lists: Partial<Record<'boxes' | 'labels', Record<string, string[]>>>; bytes: number }; list_mb: Record<'boxes' | 'labels', Record<string, number>> }
export interface BenchData { datasets: BenchDataset[]; groups: string[]; root: string; free_gb: number | null }
export interface BenchListItem { id: string; created: string; dataset: string; task: Task; split: string; state: string; models: string[]; done: number; ok: number }
export interface ModelBenchRow {
  model: string; family?: string; title?: string; status: 'ok' | 'error'; error?: string; imgsz?: number | null; seconds?: number; run?: string | null
  published?: number | null; params?: number | null; gflops?: number | null; params_measured?: number
  metrics?: { precision?: number; recall?: number; mAP50?: number; mAP50_95?: number; mAP75?: number; top1?: number; top5?: number }
  mask?: { precision?: number; recall?: number; mAP50?: number; mAP50_95?: number } | null
  pose?: { precision?: number; recall?: number; mAP50?: number; mAP50_95?: number } | null
  speed_ms?: Record<string, number> | null
}
export interface BenchSummary { id: string; created: string; finished?: string; data: string; dataset: string; task: Task; split: string; device?: string | null; imgsz?: number | null; own_size?: boolean; models: string[]; rows: ModelBenchRow[]; state: string
  comparable?: boolean; classes?: { mode: 'same' | 'map' | 'different' | 'n/a'; note?: string; missing?: string[]; data?: string }
}

/* ---------------------------------------------------------------- My datasets */
export interface MyDataItem {
  ref: string; title: string; task: Task | null; kind: 'own' | 'mini' | 'export' | 'web' | 'benchmark' | 'roboflow' | 'openimages'; splits: Record<string, number>; nc?: number | null
  names?: string[]; nolabels?: boolean; words?: Record<string, string>; path?: string; error?: string | null; from?: string; created?: string
  last?: { scanned: string; images: number; boxes: number; errors: number; warnings: number; task: Task }
}
export interface DsSplit { id: string; path: string; images: number; labeled: number; empty: number; nolabel: number; boxes: number; unreadable: number }
export interface DsClass { id: number; name: string; boxes: Record<string, number>; images: Record<string, number>; known: boolean }
export interface DsIssue { code: string; severity: 'error' | 'warning' | 'info'; title: string; hint: string; count: number; by_split?: Record<string, number>; examples?: string[] }
export interface DsSummary {
  ref: string; name: string; path: string; task: Task; names: string[]; nc: number; kpt: number[] | null; notes: string[]
  splits: DsSplit[]; classes: DsClass[]; images: number; boxes: number
  sizes: { edges: number[]; counts: Record<string, number[]> }; coco: Record<string, number[]>
  per_image: { edges: number[]; counts: Record<string, number[]> }
  resolutions: { w: number; h: number; n: number }[]; n_resolutions: number; wh: [number, number, number][]
  issues: DsIssue[]; seconds: number; scanned: string
}
export interface DsScan { state: 'idle' | 'running' | 'done' | 'error'; progress?: number; text?: string; error?: string | null; summary?: DsSummary; stale?: DsSummary | null }
export interface DsPic { s: string; n: string; w: number | null; h: number | null; i: string[]; b?: number[][]; l?: string; c?: string; d?: string[] }
export interface DsDetailClass {
  id: number; name: string; known: boolean; objects: number; images: number; share: number; by_split: Record<string, number>
  per_picture?: number; most?: number; edge?: number; side?: (number | null)[]; box?: (number | null)[]; area?: number | null
  coco?: number[]; fit?: number | null; fit_small?: number[]; fit_n?: number
}
export interface DsFinding { level: 'error' | 'warning' | 'info' | 'ok'; text: string; issue?: string }
/** Near-identical pictures across the splits (Datasets page > Health check), allyolo/dsleak.py */
export interface DsLeakReport {
  threshold: number; pictures: number; groups: number; singletons: number; largest: number; mean: number
  crossing: number; pairs: Record<string, number>; leaking: Record<string, number>; within: Record<string, number>; unhashed: number
  examples: { size: number; splits?: Record<string, number>; pictures: { s: string; n: string }[] }[]
}
export interface DsLeak { state: 'idle' | 'running' | 'done' | 'error'; progress?: number; text?: string; error?: string; threshold?: number; report?: DsLeakReport | null; stale?: boolean }
export interface DsDetails {
  ref: string; imgsz: number; task: Task; splits: string[]; objects: number; background: number; duplicates: number
  per_picture: { mean: number; median: number; most: { s: string; n: string; count: number } | null } | null
  files: { formats: { ext: string; n: number; bytes: number }[]; bytes: number; median: number | null; largest: { s: string; n: string; bytes: number } | null }
  resolution: { min: number[]; max: number[]; median: number[]; orientation: { landscape: number; portrait: number; square: number } } | null
  classes: DsDetailClass[]; fit: { n: number; median: number; under: Record<string, number> } | null
  heat: { n: number; all: number[]; classes: Record<string, number[]> } | null
  pairs: { ids: number[]; cut: boolean; counts: number[][] } | null
  findings: DsFinding[]
}
export interface DsPicDetail {
  split: string; name: string; path: string; w: number | null; h: number | null; bytes: number; task: Task; class?: string; label_file?: string
  boxes?: number[][]; polys?: Record<string, number[]>; kpts?: Record<string, number[]>; bad?: number; lines?: string[] | null; issues?: string[]
}

/* ---- auto-label: zero-shot models */
export interface AutoModel { id: string; size: string; title: string; here: boolean }
export interface AutoFamily { id: string; title: string; by: string; note: string; licence: string; speed: 'fast' | 'medium' | 'slow'; best: string; floor: number; start: number; gated: string | null; masks: boolean; sizes: boolean; default: string; models: AutoModel[] }
export interface AutoClass { name: string; prompts: string[] }
export interface AutoRunRow { id: string; status: 'done' | 'partial' | 'failed'; group?: string | null; error?: string | null; created: string; model: string; title: string; name: string; source: string; images: number; total: number; done: number; boxes: number; trial: boolean; saved: string | null; classes: string[]; s_per_image?: number | null; device?: string | null; load_s?: number | null }
export interface AutoCheckItem { kind: 'missing' | 'class' | 'box'; box: number[]; label: string | null; overlap: number }
export interface AutoCheckPic { i: string; w: number; h: number; items: AutoCheckItem[]; sure: number; labels: number[][] }
export interface AutoCheck { counts: Record<'missing' | 'class' | 'box', number>; pictures: number; checked: number; total: number; items: AutoCheckPic[]; label_names: string[]; classes: string[]; sure: number; evaluated: string[] }
export interface WebItem { id: string; source: string; title: string; creator: string; licence: string; licence_code: string; licence_url: string; page: string; url: string; thumb: string; w?: number | null; h?: number | null; via?: string }
export interface WebCollection { name: string; ref: string; classes: string[]; pictures: Record<string, number>; total: number; updated?: string; sources: string[]; words?: Record<string, string>
  last?: { when?: string; count?: number; kept?: Record<string, number>; short?: Record<string, string>; notes?: string[]; skipped?: Record<string, number> } | null }
export interface WebState { sources: Record<string, { title: string; key: boolean; note: string; terms: string; page: number; signup?: string }>; licences: Record<string, string>; collections: WebCollection[] }
export interface AutoGroup { id: string; created: string; name: string; source: string; images: number; total: number; trial: boolean; classes: string[]; runs: AutoRunRow[] }
export interface AutoState { env: { ready: boolean; path: string }; families: AutoFamily[]; runs: AutoRunRow[]; groups: AutoGroup[]; active: { id: string; kind: 'autolabel' | 'zs-install'; result: { run?: string } | null }[] }
export interface AutoLook { name: string; path: string; classes: string[]; notes: string[]; splits: { id: string; images: number; path: string }[] }
export interface AutoBest { t: number; p: number | null; r: number | null; f1: number }
export interface AutoEval { gt: number; tp: number; fp: number; fn: number; p: number | null; r: number | null; f1: number | null; ap50?: number | null; map50?: number | null; best?: AutoBest | null }
export interface AutoTiming { device?: string; load_s?: number; run_s?: number; images?: number }
export interface AutoStats {
  pictures: number; objects: number; with_objects: number; per_picture: number; distribution: number[]; review: number; timing: AutoTiming; per_image_s: number | null
  classes: { objects: number; pictures: number; mean_conf: number | null; median_side: number | null; small: number; medium: number; large: number; review: number; max: number; eval: AutoEval | null }[]
  eval: { pictures: number; total: AutoEval; evaluated: number[]; label_names: string[] } | null
}
export interface AutoCmpModel {
  id: string; model: string; title: string; status: string; error: string | null; threshold: number; floor: number; start: number; objects: number; with_objects: number
  mean_conf: number | null; confirmed: number | null; counts: number[]; device: string | null; load_s: number | null; per_image_s: number | null
  settings: { created: string | null; trial: boolean; pictures: number; imgsz: number | null; slice: number | null; exclusive: boolean | null; group: string | null; words: Record<string, string> }
  eval: { total: AutoEval; classes: Record<string, { ap50: number | null; f1: number | null; p: number | null; r: number | null; tp: number; fp: number; fn: number; gt: number }>; own: number[]; curve: [number, number | null, number, number][] | null; best: AutoBest | null } | null
}
export interface AutoCompare { pictures: number; classes: string[]; models: AutoCmpModel[]; agreement: (number | null)[][]; source: string; name: string; evaluated: { pictures: number; classes: number[]; objects: number } | null }
export interface AutoCmpPic { i: string; w: number; h: number; disagree: number; gt: number[][] | null; m: Record<string, number[][]> }
export interface AutoRun extends Omit<AutoRunRow, 'classes'> { timing?: AutoTiming; scope?: string; combined?: { of: string[]; titles: string[]; votes: number; thresholds: number[]; iou: number }; classes: AutoClass[]; split: string; splits: string[]; floor: number; start: number; masks: boolean; slice: number; imgsz: number | null; own: string[]; error?: string; hist: number[][]; request: Record<string, unknown> }
export interface AutoPic { i: string; w: number; h: number; d: number[][]; s?: Record<string, number[]> }
export interface AutoSaved { ref: string; name: string; pictures: Record<string, number>; boxes: number; names: string[]; missing: number }

/* ---- our models, unattended luggage */
export interface OurModel { id: string; group: string; title: string; model: string | null; path: string; note: string; exists: boolean; size: number | null; user: boolean }
export interface LuggageAlarm { luggage_track: number; owner_track: number | null; luggage_class?: string; first_seen_sec: number; left_at_sec: number; alarm_at_sec: number; [k: string]: unknown }
export interface LuggageRun {
  id: string; dir: string; video: string | null; label: string | null; luggage: string | null
  state: string; error: string | null; alarms: LuggageAlarm[] | number | null; frames: number | null; fps: number | null; seconds: number | null
  started: string; params: Record<string, number> | null; preview: string | null; video_out: string | null; video_raw: string | null; request?: Record<string, unknown> | null
  events?: { events?: LuggageAlarm[] } | null
  stats?: LuggageStats | null
  stories?: { lid: number; tag: string; snaps: { kind: string; t: number; caption: string; file: string; owner?: number }[] }[]
}
export interface LuggageStats {
  frames: number; fps: number; video_s: number
  detections: Record<'person' | 'luggage', { per_frame: number; weak_per_frame: number; avg_conf: number }>
  speed: { infer_ms_avg: number; infer_ms_p95: number; loop_fps_avg: number }
  tracking: Record<'person' | 'luggage', { created: number; lost: number; reidentified: number; refused: number; suppressed: number; avg_life_s: number; max_alive: number }>
  ids_used: { person: number | null; luggage: number | null }
  pairs: { bags: number; with_owner: number; owned_frames_pct: number; alarmed: number; events: Record<string, number> }
  bags: { lid: number; name: string; owner: number | null; state: string; alarmed: boolean; first_t: number; last_seen_t: number; away_since: number | null; unattended_s: number; elected_t: number | null; margin: number | null; bag_seen_frac: number | null; owner_seen_frac: number | null }[]
  identity?: Record<string, number>
  alarms?: { lid: number; name: string; owner: number | null; left_at_sec: number; t: number; bag_drift_w: number | null; bag_seen_frac: number | null; owner_seen_frac: number | null; confidence: number | null; review: boolean | null; scene_object: boolean | null; owner_rule: string | null; owner_margin: number | null; owner_carry_s: number | null }[]
  anomalies?: { t: number; frame: number; kind: string; text: string }[]
  physical?: { ids: number; bags: number; joins: number; rebuilt: number; under_1s: number; to_5s: number; longer: number; groups: { ids: number[]; alarmed: boolean; name: string; from: number; to: number }[] } | null
  series: { step_s: number; persons: number[]; luggage: number[]; owned: number[]; unattended: number[]; alarms: number[] }
}
export interface LuggageState { models: OurModel[]; pretrained: string[]; runs: LuggageRun[]; root: string; active: { id: string; run: string; dir: string }[] }
