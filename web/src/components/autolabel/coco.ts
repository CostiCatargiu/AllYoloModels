/* The 80 COCO classes, with words that zero-shot models tend to understand better, and a few common groups.
   A word list is only a suggestion: it is put in the "words" box and can be changed. */

export interface ClassIdea { name: string; words?: string; group: string; coco: boolean }

const C = (group: string, list: (string | [string, string])[]): ClassIdea[] =>
  list.map(x => (typeof x === 'string' ? { name: x, group, coco: true } : { name: x[0], words: x[1], group, coco: true }))

export const COCO: ClassIdea[] = [
  ...C('People', [['person', 'person, pedestrian']]),
  ...C('Vehicles', ['bicycle', 'car', ['motorcycle', 'motorcycle, motorbike'], 'airplane', 'bus', 'train', 'truck', 'boat']),
  ...C('Outdoor', ['traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench']),
  ...C('Animals', ['bird', 'cat', 'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe']),
  ...C('Bags and accessories', [['backpack', 'backpack, rucksack'], ['umbrella', 'umbrella'], ['handbag', 'handbag, purse, shoulder bag'], ['tie', 'necktie'], ['suitcase', 'suitcase, luggage, trolley bag']]),
  ...C('Sports', ['frisbee', 'skis', 'snowboard', ['sports ball', 'ball'], 'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket']),
  ...C('Kitchen', ['bottle', 'wine glass', ['cup', 'cup, mug'], 'fork', 'knife', 'spoon', 'bowl']),
  ...C('Food', ['banana', 'apple', 'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake']),
  ...C('Furniture', ['chair', ['couch', 'couch, sofa'], 'potted plant', 'bed', 'dining table', 'toilet']),
  ...C('Electronics', [['tv', 'television, monitor'], 'laptop', ['mouse', 'computer mouse'], ['remote', 'remote control'], ['keyboard', 'computer keyboard'], ['cell phone', 'mobile phone, smartphone']]),
  ...C('Household', ['microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book', 'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush']),
]

/** Not in COCO, but asked for often here. */
export const EXTRA: ClassIdea[] = [
  { name: 'trolley', words: 'trolley bag, rolling suitcase, wheeled luggage', group: 'Luggage', coco: false },
  { name: 'bag', words: 'bag, travel bag, duffel bag', group: 'Luggage', coco: false },
  { name: 'box', words: 'cardboard box, package, parcel', group: 'Luggage', coco: false },
  { name: 'pistol', words: 'pistol, handgun', group: 'Weapons', coco: false },
  { name: 'rifle', words: 'rifle, long gun, assault rifle', group: 'Weapons', coco: false },
  { name: 'knife', words: 'knife, blade', group: 'Weapons', coco: false },
  { name: 'helmet', words: 'helmet, hard hat', group: 'Safety', coco: false },
  { name: 'vest', words: 'safety vest, high-visibility vest', group: 'Safety', coco: false },
  { name: 'fire', words: 'fire, flames', group: 'Safety', coco: false },
  { name: 'smoke', words: 'smoke', group: 'Safety', coco: false },
  { name: 'face', words: 'human face', group: 'People', coco: false },
  { name: 'license plate', words: 'license plate, number plate', group: 'Vehicles', coco: false },
]

export const IDEAS: ClassIdea[] = [...COCO, ...EXTRA.filter(e => !COCO.some(c => c.name === e.name))]
const withWords = (n: string) => IDEAS.find(i => i.name === n) ?? { name: n, group: '', coco: false }

export const PRESETS: { title: string; note: string; classes: ClassIdea[] }[] = [
  { title: 'Unattended luggage', note: 'person, backpack, handbag, suitcase, trolley', classes: ['person', 'backpack', 'handbag', 'suitcase', 'trolley'].map(withWords) },
  { title: 'Weapons', note: 'pistol, rifle, knife', classes: ['pistol', 'rifle', 'knife'].map(withWords) },
  { title: 'People and vehicles', note: 'person, bicycle, car, motorcycle, bus, truck', classes: ['person', 'bicycle', 'car', 'motorcycle', 'bus', 'truck'].map(withWords) },
  { title: 'Site safety', note: 'person, helmet, vest, fire, smoke', classes: ['person', 'helmet', 'vest', 'fire', 'smoke'].map(withWords) },
  { title: 'All 80 COCO classes', note: 'every class of the COCO dataset', classes: COCO },
]

/** The best matches for what was typed: names starting with it first, then names and words containing it. */
export function suggest(q: string, taken: string[], limit = 8): ClassIdea[] {
  const t = q.trim().toLowerCase()
  const used = new Set(taken.map(x => x.toLowerCase()))
  const free = IDEAS.filter(i => !used.has(i.name))
  if (!t) return free.slice(0, limit)
  const score = (i: ClassIdea) => (i.name.startsWith(t) ? 0 : i.name.includes(t) ? 1 : (i.words ?? '').includes(t) ? 2 : i.group.toLowerCase().includes(t) ? 3 : 9)
  return free.map(i => [score(i), i] as const).filter(([s]) => s < 9).sort((a, b) => a[0] - b[0]).slice(0, limit).map(([, i]) => i)
}
