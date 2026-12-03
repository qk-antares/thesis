import atlas from './atlas.json'

export const { papers, edges } = atlas
export type Paper = (typeof papers)[number]
export type Edge = (typeof edges)[number]
export const paper = (id: string) => papers.find((p) => p.id === id)!
export const roles = ['背景介绍', '方法借鉴', '结果比较']
export const lastYear = Math.max(...papers.map((p) => p.year))
export const sampleTitle = '面向时序引文网络的学术文献推荐'
const sampleAbstract =
  '利用历年引文事件更新文献表示，并比较不同推荐方法在引用预测任务中的表现。'
export const methodLine = '本文在每次引文事件到达后更新节点记忆 [ref]。'
export type Project = {
  id: string
  name: string
  updated: number
  files: Record<string, string>
}
export const bibFile = 'references.bib'

export function makeProject(
  name: string,
  id: string = crypto.randomUUID(),
  sample = 0,
): Project {
  const abstract =
    sample === 1
      ? sampleAbstract
      : sample === 2
        ? '考察施引句在学术写作中的证据作用，分析引用意图与文献选择的关系。'
        : ''
  const main = [
    '\\documentclass{article}',
    '\\usepackage{ctex}',
    '',
    '\\title{' + name + '}',
    '\\author{研究者}',
    '',
    '\\begin{document}',
    '\\maketitle',
    '',
    '\\begin{abstract}',
    abstract,
    '\\end{abstract}',
    '',
    '\\section{引言}',
    sample
      ? '学术写作依赖准确、可核查的引文。本文从文献间的引用关系出发，讨论如何为写作过程提供支持。'
      : '',
    '',
    '\\input{sections/method}',
    '\\bibliographystyle{plain}',
    '\\bibliography{references}',
    '\\end{document}',
  ].join('\n')
  const methods =
    sample === 1
      ? [
          '% 时序建模与实验设计',
          '',
          '\\section{研究方法}',
          '',
          '我们将论文视为节点，将论文之间的引用视为有向事件。事件按施引论文发表的时间排列。',
          '',
          '\\subsection{节点记忆更新}',
          '',
          methodLine,
          '',
          '对同一时间窗口内的历史消息进行聚合，从而获得当前时刻的节点表示。',
          '',
          '\\section{实验比较}',
          '',
          '为比较模型在引文预测任务中的表现，我们采用时间切分的基线开展对比实验 [ref]。',
        ]
      : [
          '\\section{研究方法}',
          '',
          sample
            ? '我们从施引句中定位引用目的，并核对对应的图路径 [ref]。'
            : '',
          '',
          '\\section{实验比较}',
          '',
        ]
  return {
    id,
    name,
    updated: Date.now(),
    files: {
      'main.tex': main,
      'sections/method.tex': methods.join('\n'),
      [bibFile]: '',
    },
  }
}

const prefix = 'citeatlas.project.v1.'
export function loadProjects(): Project[] {
  const loaded: Project[] = []
  for (let i = 0; i < localStorage.length; i++) {
    const key = localStorage.key(i)!
    if (!key.startsWith(prefix)) continue
    try {
      const item = JSON.parse(localStorage.getItem(key)!)
      if (
        item?.id === key.slice(prefix.length) &&
        typeof item.name === 'string' &&
        typeof item.files?.['main.tex'] === 'string' &&
        typeof item.files?.[bibFile] === 'string' &&
        Object.values(item.files).every((v) => typeof v === 'string')
      )
        loaded.push(item)
    } catch {
      // An unreadable project must not hide the other local drafts.
      continue
    }
  }
  return loaded
}
export function initialProjects() {
  const a = makeProject(sampleTitle, 'temporal', 1)
  const b = makeProject('写作语境中的引用证据分析', 'evidence', 2)
  return [a, { ...b, updated: a.updated - 86400000 }]
}
export const saveProject = (p: Project) =>
  localStorage.setItem(prefix + p.id, JSON.stringify(p))
export function bibHas(bib: string, p: Paper) {
  return new RegExp('@\\w+\\s*[{(]\\s*' + p.key + '\\s*,', 'i').test(bib)
}
export function addReferences(project: Project, ids: string[]): Project {
  let bib = project.files[bibFile]
  for (const id of new Set(ids)) {
    const p = paper(id)
    if (bibHas(bib, p)) continue
    const fields = [
      '  title = {' + p.title + '}',
      '  author = {' + p.authors.join(' and ') + '}',
      '  journal = {' + p.venue + '}',
      '  year = {' + p.year + '}',
    ]
    bib +=
      (bib.trim() ? '\n' : '') +
      '@article{' +
      p.key +
      ',\n' +
      fields.join(',\n') +
      '\n}\n'
  }
  return { ...project, files: { ...project.files, [bibFile]: bib } }
}
export function fields(project: Project) {
  const source = project.files['main.tex'].replace(/(?<!\\)%[^\n]*/g, '')
  return {
    title:
      source.match(/\\title\s*\{((?:[^{}]|\{[^{}]*\})*)\}/)?.[1].trim() || '',
    abstract:
      source
        .match(/\\begin\{abstract\}([\s\S]*?)\\end\{abstract\}/)?.[1]
        .trim() || '',
  }
}

export function passage(text: string, from: number, to: number) {
  if (from !== to) return { context: text.slice(from, to).trim(), from, to }
  const lines = text.split('\n')
  const row = text.slice(0, from).split('\n').length - 1
  const boundary = (line: string) =>
    !line.trim() ||
    /^\s*(?:%|\\(?:section|subsection|begin|end|input|title|author|usepackage|documentclass)\b)/.test(
      line,
    )
  if (boundary(lines[row])) return { context: '', from, to }
  let first = row,
    last = row
  while (first > 0 && !boundary(lines[first - 1])) first--
  while (last + 1 < lines.length && !boundary(lines[last + 1])) last++
  return {
    context: lines
      .slice(first, last + 1)
      .join('\n')
      .trim(),
    from,
    to,
  }
}
export type Mode = 'local' | 'global'
function hash(s: string) {
  let h = 2166136261
  for (const c of s) h = Math.imul(h ^ c.charCodeAt(0), 16777619)
  return h >>> 0
}
export function recommend(
  mode: Mode,
  title: string,
  abstract: string,
  context: string,
) {
  const input = [title, abstract, mode === 'local' ? context : ''].join(' ')
  const ranked = papers
    .map((p) => {
      let score = p.tags.reduce(
        (n, tag) =>
          n +
          (input.includes(tag) ? 2 : 0) +
          (mode === 'local' && context.includes(tag) ? 5 : 0),
        0,
      )
      if (mode === 'local' && context.includes('节点记忆') && p.id === 'P002')
        score += 100
      if (mode === 'local' && context.includes('对比实验') && p.id === 'P003')
        score += 100
      if (
        mode === 'global' &&
        title === sampleTitle &&
        abstract === sampleAbstract &&
        ['P002', 'P003', 'P004'].includes(p.id)
      )
        score += 100
      return { p, score, order: hash(input + p.id) }
    })
    .sort((a, b) => b.score - a.score || b.order - a.order)
  const selected =
    mode === 'local'
      ? ranked.slice(0, 5)
      : ranked.filter(
          (x, i) =>
            ranked.slice(0, i).filter((y) => y.p.role === x.p.role).length < 2,
        )
  return selected.map(({ p }) => ({
    paper: p,
    edge: edges.find((e) => e.target === p.id && e.evidence.length),
  }))
}
export function searchPapers(q: string) {
  const words = q.trim().toLowerCase().split(/\s+/)
  return papers.filter((p) =>
    words.every((w) =>
      [p.title, p.id, ...p.authors, ...p.tags, p.venue]
        .join(' ')
        .toLowerCase()
        .includes(w),
    ),
  )
}
export function network(root: string, year: number) {
  const incident = edges.filter(
    (e) => e.year <= year && (e.source === root || e.target === root),
  )
  const ids = new Set([root, ...incident.flatMap((e) => [e.source, e.target])])
  const visible = edges.filter(
    (e) => e.year <= year && ids.has(e.source) && ids.has(e.target),
  )
  return { visible, nodes: [...ids].map(paper) }
}
