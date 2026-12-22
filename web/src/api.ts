import type { JobItem, TrainDataset, TrainDetail, TrainFile, TrainImportItem, TrainRun, Discovered, ExportResult, LabelBox, LabelItem, LabelProject, LabelRow, QueueMeta, SuggestionSet, Workspace, SourceInfoProbe, Family, InstallInfo, InstallRequest, LibFamily, RunDetail, RunSummary, ServerInfo, WeightFile, BenchData, RoboflowState, OpenImagesState, OpenImagesClass, BenchListItem, BenchSummary, MyDataItem, DsScan, DsPic, DsPicDetail, DsDetails, DsLeak, AutoState, AutoLook, AutoRun, AutoPic, AutoSaved, AutoStats, AutoCheck, WebState, WebItem, AutoCompare, AutoCmpPic, OurModel, LuggageState, LuggageRun } from './types'

async function j<T>(r: Response): Promise<T> {
  if (!r.ok) {
    let msg = r.statusText
    try {
      msg = (await r.json()).detail ?? msg
    } catch {
      /* not json */
    }
    throw new Error(msg)
  }
  return r.json()
}

const post = <T>(url: string, body: unknown) =>
  fetch(url, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }).then(r => j<T>(r))

export const api = {
  info: () => fetch('/api/info').then(r => j<ServerInfo>(r)),
  models: () => fetch('/api/models').then(r => j<Family[]>(r)),
  weights: () => fetch('/api/weights').then(r => j<WeightFile[]>(r)),
  fs: (path?: string, files?: string) =>
    fetch('/api/fs?' + [path ? `path=${encodeURIComponent(path)}` : '', files ? `files=${encodeURIComponent(files)}` : ''].filter(Boolean).join('&')).then(r =>
      j<{ path: string; parent: string | null; roots: string[]; entries: { name: string; type: 'dir' | 'video' | 'image' | 'file'; size?: number }[] }>(r),
    ),
  start: (body: Record<string, unknown>) =>
    fetch('/api/sessions', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }).then(r =>
      j<{ id: string }>(r),
    ),
  sessions: () => fetch('/api/sessions').then(r => j<{ id: string; status: string; run?: string }[]>(r)),
  runs: () => fetch('/api/runs').then(r => j<RunSummary[]>(r)),
  run: (id: string) => fetch(`/api/runs/${encodeURIComponent(id)}`).then(r => j<RunDetail>(r)),
  runDelete: (id: string) => fetch(`/api/runs/${encodeURIComponent(id)}`, { method: 'DELETE' }).then(r => j<{ deleted: string }>(r)),
  preds: async (id: string) => {
    const r = await fetch(`/api/runs/${encodeURIComponent(id)}/preds`)
    if (!r.ok) await j(r)
    return r.text()
  },
  probe: (path: string) => fetch(`/api/probe?path=${encodeURIComponent(path)}`).then(r => j<SourceInfoProbe>(r)),
  pythons: (max: string) => fetch(`/api/pythons?max=${encodeURIComponent(max)}`).then(r => j<{ path: string; version: string; source: string }[]>(r)),
  library: (probe = false) => fetch(`/api/library${probe ? '?probe=true' : ''}`).then(r => j<LibFamily[]>(r)),
  installPlan: (body: InstallRequest) =>
    fetch('/api/installs/plan', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }).then(r =>
      j<{ warnings: string[]; steps: { key: string; title: string; detail: string }[] }>(r),
    ),
  install: (body: InstallRequest) =>
    fetch('/api/installs', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }).then(r => j<InstallInfo>(r)),
  job: (body: Record<string, unknown>) =>
    fetch('/api/installs', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }).then(r => j<InstallInfo>(r)),
  jobPlan: (body: Record<string, unknown>) =>
    fetch('/api/installs/plan', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }).then(r =>
      j<{ warnings: string[]; steps: { key: string; title: string; detail: string }[] }>(r)),
  exportsDelete: (path: string) => fetch(`/api/exports?path=${encodeURIComponent(path)}`, { method: 'DELETE' }).then(r => j<{ ok: boolean }>(r)),
  installGet: (id: string, since = 0) => fetch(`/api/installs/${id}?since=${since}`).then(r => j<InstallInfo>(r)),
  installs: () => fetch('/api/installs').then(r => j<JobItem[]>(r)),
  roboflow: () => fetch('/api/roboflow').then(r => j<RoboflowState>(r)),
  openimages: () => fetch('/api/openimages').then(r => j<OpenImagesState>(r)),
  openimagesClasses: (kind: 'boxes' | 'labels') => fetch(`/api/openimages/classes?kind=${kind}`).then(r => j<{ kind: string; classes: OpenImagesClass[] }>(r)),
  openimagesDelete: (name: string) => fetch('/api/openimages/delete', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ name }) }).then(r => j<{ ok: boolean }>(r)),
  roboflowMineAdd: (body: Record<string, unknown>) => fetch('/api/roboflow/mine', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }).then(r => j<{ ok: boolean }>(r)),
  roboflowMineDelete: (id: string) => fetch('/api/roboflow/mine/delete', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ id }) }).then(r => j<{ ok: boolean }>(r)),
  roboflowForgetKey: () => fetch('/api/roboflow/forget-key', { method: 'POST' }).then(r => j<{ ok: boolean }>(r)),
  roboflowDelete: (name: string) => fetch('/api/roboflow/delete', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ name }) }).then(r => j<{ ok: boolean }>(r)),
  benchdata: () => fetch('/api/benchdata').then(r => j<BenchData>(r)),
  benchdataDelete: (id: string) => fetch('/api/benchdata/delete', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ id }) }).then(r => j<{ ok: boolean }>(r)),
  benchmarks: () => fetch('/api/benchmarks').then(r => j<BenchListItem[]>(r)),
  benchmark: (id: string) => fetch(`/api/benchmarks/${encodeURIComponent(id)}`).then(r => j<BenchSummary>(r)),
  mydata: () => fetch('/api/mydata').then(r => j<MyDataItem[]>(r)),
  mydataScan: (ref: string) => fetch(`/api/mydata/scan?ref=${encodeURIComponent(ref)}`).then(r => j<DsScan>(r)),
  mydataScanStart: (ref: string, force = false) => post<DsScan>('/api/mydata/scan', { ref, force }),
  mydataDetails: (ref: string, imgsz = 640) => fetch(`/api/mydata/details?${new URLSearchParams({ ref, imgsz: String(imgsz) })}`).then(r => j<DsDetails>(r)),
  mydataLeak: (ref: string) => fetch(`/api/mydata/leak?ref=${encodeURIComponent(ref)}`).then(r => j<DsLeak>(r)),
  mydataLeakStart: (ref: string, threshold: number) => post<DsLeak>('/api/mydata/leak', { ref, threshold }),
  mydataPictures: (p: { ref: string; split?: string; cls?: string; issue?: string; sort?: string; offset?: number; limit?: number; q?: string }) =>
    fetch('/api/mydata/pictures?' + new URLSearchParams(Object.entries(p).filter(([, v]) => v !== undefined && v !== '').map(([k, v]) => [k, String(v)])).toString())
      .then(r => j<{ total: number; items: DsPic[] }>(r)),
  mydataPicture: (ref: string, split: string, name: string) =>
    fetch(`/api/mydata/picture?${new URLSearchParams({ ref, split, name })}`).then(r => j<DsPicDetail>(r)),
  mydataImage: (ref: string, split: string, name: string, w = 320) => `/api/mydata/image?${new URLSearchParams({ ref, split, name, w: String(w) })}`,
  mydataExportDelete: (name: string) => post<{ ok: boolean }>('/api/mydata/exports/delete', { name }),
  benchmarksDelete: (ids: string[]) => fetch('/api/benchmarks/delete', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ ids }) }).then(r => j<{ ok: boolean }>(r)),
  train: {
    datasets: () => fetch('/api/train/datasets').then(r => j<TrainDataset[]>(r)),
    runs: () => fetch('/api/train/runs').then(r => j<TrainRun[]>(r)),
    run: (id: string) => fetch(`/api/train/runs/${encodeURIComponent(id)}`).then(r => j<TrainDetail>(r)),
    files: (id: string) => fetch(`/api/train/runs/${encodeURIComponent(id)}/files`).then(r => j<TrainFile[]>(r)),
    fileUrl: (id: string, path: string, download = false) => `/api/train/runs/${encodeURIComponent(id)}/file?path=${encodeURIComponent(path)}${download ? '&download=1' : ''}`,
    remove: (ids: string[]) => post<{ deleted: string[]; skipped: { id: string; reason: string }[] }>('/api/train/runs/delete', { ids }),
    importLook: (path: string) => post<{ path: string; items: TrainImportItem[] }>('/api/train/import/look', { path }),
    importRuns: (items: { weights: string; folder: string | null; model: string; title: string }[]) => post<{ imported: string[]; skipped: { weights: string; reason: string }[] }>('/api/train/import', { items }),
    mini: (ref: string, images = 200) => post<{ ref: string; title: string; train: number; val: number }>('/api/train/datasets/mini', { ref, images }),
  },
  web: {
    state: () => fetch('/api/webimages').then(r => j<WebState>(r)),
    search: (body: { source: string; q: string; licence: string; key?: string; page?: number }) => post<{ items: WebItem[]; more: boolean }>('/api/webimages/search', body),
  },
  auto: {
    state: () => fetch('/api/autolabel').then(r => j<AutoState>(r)),
    look: (ref: string) => fetch(`/api/autolabel/look?ref=${encodeURIComponent(ref)}`).then(r => j<AutoLook>(r)),
    run: (id: string) => fetch(`/api/autolabel/runs/${id}`).then(r => j<AutoRun>(r)),
    pictures: (id: string, body: Record<string, unknown>) => post<{ total: number; items: AutoPic[] }>(`/api/autolabel/runs/${id}/pictures`, body),
    image: (id: string, key: string, w: number) => `/api/autolabel/runs/${id}/image?${new URLSearchParams({ key, w: String(w) })}`,
    save: (id: string, body: Record<string, unknown>) => post<AutoSaved>(`/api/autolabel/runs/${id}/save`, body),
    suggest: (id: string, body: Record<string, unknown>) => post<{ ref: string; set: string; boxes: number; images: number; note: string }>(`/api/autolabel/runs/${id}/suggest`, body),
    remove: (id: string) => post<{ ok: boolean }>(`/api/autolabel/runs/${id}/delete`, {}),
    stats: (id: string, thresholds: Record<string, number | null>) => post<AutoStats>(`/api/autolabel/runs/${id}/stats`, { thresholds }),
    compare: (runs: string[], thresholds: Record<string, number | null>) => post<AutoCompare>('/api/autolabel/compare', { runs, thresholds }),
    comparePictures: (body: { runs: string[]; thresholds: Record<string, number | null>; sort: string; offset: number; limit: number }) => post<{ total: number; items: AutoCmpPic[] }>('/api/autolabel/compare/pictures', body),
    check: (id: string, body: { thresholds: Record<string, number | null>; sure: number; kind?: string; offset?: number; limit?: number }) => post<AutoCheck | null>(`/api/autolabel/runs/${id}/check`, body),
    combine: (runs: string[], thresholds: Record<string, number | null>, votes: number) => post<{ run: string }>('/api/autolabel/combine', { runs, thresholds, votes }),
    removeGroup: (id: string) => post<{ ok: boolean }>(`/api/autolabel/groups/${id}/delete`, {}),
  },
  installCancel: (id: string) => fetch(`/api/installs/${id}`, { method: 'DELETE' }).then(r => j<InstallInfo>(r)),
  label: {
    open: (path: string) => post<LabelProject>('/api/label/open', { path }),
    images: (project: string, split: string, o: { suggest?: string; conf?: number; queue?: string; sort?: string; all?: boolean } = {}) =>
      fetch(`/api/label/images?project=${encodeURIComponent(project)}&split=${encodeURIComponent(split)}&suggest=${encodeURIComponent(o.suggest ?? '')}&conf=${o.conf ?? 0.25}&queue=${encodeURIComponent(o.queue ?? '')}&sort=${o.sort ?? 'file'}&all=${o.all ? 'true' : 'false'}`).then(r =>
        j<{ split: string; items: LabelRow[]; class_counts: Record<string, number> }>(r)),
    item: (project: string, split: string, name: string, suggest = '', queue = '') =>
      fetch(`/api/label/item?project=${encodeURIComponent(project)}&split=${encodeURIComponent(split)}&name=${encodeURIComponent(name)}&suggest=${encodeURIComponent(suggest)}&queue=${encodeURIComponent(queue)}`).then(r => j<LabelItem>(r)),
    save: (body: { project: string; split: string; name: string; boxes: LabelBox[]; mtime: number | null; force?: boolean; suggest?: string; conf?: number }) =>
      fetch('/api/label/item', { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }).then(r => j<{ mtime: number; n: number; d: number; s: number; edited: boolean }>(r)),
    reviewed: (project: string, split: string, name: string, value: boolean) => post<{ ok: boolean }>('/api/label/reviewed', { project, split, name, value }),
    revert: (project: string, split: string, name: string) => post<{ mtime: number | null }>('/api/label/revert', { project, split, name }),
    classes: (project: string, names: string[]) =>
      fetch('/api/label/classes', { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ project, names }) }).then(r => j<{ classes: string[]; classes_from: string }>(r)),
    workspace: (project: string, out: string | null) =>
      fetch('/api/label/workspace', { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ project, out }) }).then(r => j<Workspace>(r)),
    exportDataset: (project: string, mode: 'full' | 'edited') => post<ExportResult>('/api/label/export', { project, mode }),
    suggestions: (project: string) => fetch(`/api/label/suggestions?project=${encodeURIComponent(project)}`).then(r => j<SuggestionSet[]>(r)),
    importSuggestions: (project: string, path: string, split?: string) => post<SuggestionSet>('/api/label/suggestions/import', { project, path, split }),
    deleteSuggestions: (project: string, id: string) => fetch(`/api/label/suggestions?project=${encodeURIComponent(project)}&id=${encodeURIComponent(id)}`, { method: 'DELETE' }).then(r => j<{ ok: boolean }>(r)),
    discover: (project: string, split: string) => post<Discovered>('/api/label/discover', { project, split }),
    importQueue: (project: string, split: string, path: string) => post<QueueMeta>('/api/label/queue/import', { project, split, path }),
    deleteQueue: (project: string, id: string) => fetch(`/api/label/queue?project=${encodeURIComponent(project)}&id=${encodeURIComponent(id)}`, { method: 'DELETE' }).then(r => j<{ ok: boolean }>(r)),
    dismiss: (project: string, suggest: string, split: string, name: string, idx: number[], undo = false) => post<{ dismissed: number[] }>('/api/label/dismiss', { project, suggest, split, name, idx, undo }),
  },
  ours: () => fetch('/api/ours').then(r => j<{ items: OurModel[]; groups: string[] }>(r)),
  oursAdd: (body: Record<string, unknown>) => post<{ ok: boolean }>('/api/ours', body),
  oursDelete: (id: string) => post<{ ok: boolean }>('/api/ours/delete', { id }),
  luggage: () => fetch('/api/luggage').then(r => j<LuggageState>(r)),
  luggageRun: (id: string) => fetch(`/api/luggage/run/${encodeURIComponent(id)}`).then(r => j<LuggageRun>(r)),
  luggageDelete: (id: string) => post<{ ok: boolean }>('/api/luggage/delete', { id }),
  stop: (id: string) => fetch(`/api/sessions/${id}`, { method: 'DELETE' }).then(r => j<unknown>(r)),
}

export const mediaUrl = (path: string) => `/api/media?path=${encodeURIComponent(path)}`
export const frameUrl = (path: string, n: number, w = 0) => `/api/frame?path=${encodeURIComponent(path)}&n=${n}${w ? `&w=${w}` : ''}`
