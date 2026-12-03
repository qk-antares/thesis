import { useEffect, useLayoutEffect, useRef, useState } from 'react'
import { basicSetup } from 'codemirror'
import { StreamLanguage } from '@codemirror/language'
import { stex } from '@codemirror/legacy-modes/mode/stex'
import { EditorState } from '@codemirror/state'
import { EditorView } from '@codemirror/view'
import {
  ArrowLeft,
  ArrowUpRight,
  BookOpen,
  Check,
  CheckCheck,
  ChevronDown,
  ChevronRight,
  FileCode2,
  FolderOpen,
  GitBranch,
  Globe2,
  Layers,
  ListTree,
  LocateFixed,
  PanelLeftClose,
  PanelLeftOpen,
  Plus,
  Quote,
  TextCursorInput,
  X,
} from 'lucide-react'
import {
  addReferences,
  bibFile,
  bibHas,
  fields,
  methodLine,
  paper,
  passage,
  recommend,
  roles,
  type Mode,
  type Project,
} from './model'

type Query = {
  mode: Mode
  file: string
  from: number
  to: number
  source: string
  context: string
  title: string
  abstract: string
  results: ReturnType<typeof recommend>
}
type Props = {
  project: Project
  write: (p: Project) => void
  failed: boolean
  notify: (s: string) => void
}
export default function Workspace({ project, write, failed, notify }: Props) {
  const initialFile =
    project.id === 'temporal' ? 'sections/method.tex' : 'main.tex'
  const [file, setFile] = useState(initialFile),
    [side, setSide] = useState(true)
  const [q, setQ] = useState<Query | null>(null),
    [error, setError] = useState(''),
    [expanded, setExpanded] = useState(''),
    [filter, setFilter] = useState('全部'),
    [picked, setPicked] = useState<string[]>([])
  const [errorMode, setErrorMode] = useState<Mode>('local')
  const [queryOpen, setQueryOpen] = useState(false)
  const mount = useRef<HTMLDivElement>(null),
    view = useRef<EditorView | null>(null),
    silent = useRef(false)
  const refs = useRef({ project, write })
  refs.current = { project, write }
  const positions = useRef<Record<string, number>>({}),
    jump = useRef<number | null>(null)
  const value = project.files[file]
  useLayoutEffect(() => {
    const start = refs.current.project.files[file]
    const demoPoint = start.indexOf(
      '[ref]',
      Math.max(0, start.indexOf(methodLine)),
    )
    const anchor = Math.min(
      start.length,
      jump.current ??
        positions.current[file] ??
        (demoPoint >= 0 ? demoPoint : 0),
    )
    jump.current = null
    const cm = new EditorView({
      parent: mount.current!,
      state: EditorState.create({
        doc: start,
        selection: { anchor },
        extensions: [
          basicSetup,
          StreamLanguage.define(stex),
          EditorView.lineWrapping,
          EditorView.contentAttributes.of({
            'aria-label': 'LaTeX 源码',
            spellcheck: 'false',
          }),
          EditorView.updateListener.of((u) => {
            positions.current[file] = u.state.selection.main.head
            if (u.docChanged && !silent.current) {
              const current = refs.current.project
              const next = {
                ...current,
                files: { ...current.files, [file]: u.state.doc.toString() },
              }
              refs.current.project = next
              refs.current.write(next)
            }
          }),
        ],
      }),
    })
    view.current = cm
    cm.dispatch({
      effects: EditorView.scrollIntoView(anchor, { y: 'nearest' }),
    })
    return () => {
      positions.current[file] = cm.state.selection.main.head
      cm.destroy()
      view.current = null
    }
  }, [file])
  useEffect(() => {
    const cm = view.current
    if (cm && cm.state.doc.toString() !== value) {
      silent.current = true
      try {
        cm.dispatch({
          changes: { from: 0, to: cm.state.doc.length, insert: value },
        })
      } finally {
        silent.current = false
      }
    }
  }, [file, value])
  const metadata = fields(project)
  const stale =
    !!q &&
    (q.title !== metadata.title ||
      q.abstract !== metadata.abstract ||
      (q.mode === 'local' &&
        (q.file !== file || q.source !== project.files[q.file])))
  function run(mode: Mode) {
    const sel = view.current!.state.selection.main
    const { context, from, to } = passage(value, sel.from, sel.to)
    const missing = [
      !metadata.title && '标题',
      !metadata.abstract && '摘要',
      mode === 'local' && (!context || file === bibFile) && '正文引用上下文',
    ].filter(Boolean)
    if (missing.length) {
      setQ(null)
      setErrorMode(mode)
      setError('请先补充' + missing.join('、') + '，再获取推荐。')
      return
    }
    const results = recommend(mode, metadata.title, metadata.abstract, context)
    setQ({
      ...metadata,
      mode,
      file,
      from,
      to,
      source: value,
      context: mode === 'local' ? context : '',
      results,
    })
    setError('')
    setExpanded(mode === 'local' ? results[0].paper.id : '')
    setPicked([])
    setFilter('全部')
    setQueryOpen(false)
  }
  function insert(id: string) {
    if (!q || stale || q.mode !== 'local') return
    const cm = view.current!,
      doc = cm.state.doc.toString()
    if (doc !== q.source) return
    let start = q.to,
      end = q.to
    const mark = Array.from(doc.matchAll(/\[ref\]/g)).find(
      (m) => q.from <= m.index! + 5 && q.to >= m.index!,
    )
    if (mark) {
      start = mark.index!
      end = start + 5
    }
    const cite = '\\cite{' + paper(id).key + '}'
    const next = addReferences(project, [id])
    silent.current = true
    try {
      cm.dispatch({
        changes: { from: start, to: end, insert: cite },
        selection: { anchor: start + cite.length },
        scrollIntoView: true,
      })
    } finally {
      silent.current = false
    }
    next.files[file] = cm.state.doc.toString()
    write(next)
    setQ(null)
    cm.focus()
    notify('已插入引用并保存参考文献')
  }
  function jumpTo(f: string, pos: number) {
    if (file !== f) {
      jump.current = pos
      setFile(f)
    } else {
      view.current?.dispatch({
        selection: { anchor: pos },
        effects: EditorView.scrollIntoView(pos, { y: 'center' }),
      })
      view.current?.focus()
    }
  }
  const outline = Object.entries(project.files)
    .filter(([f]) => f.endsWith('.tex'))
    .flatMap(([f, v]) =>
      Array.from(v.matchAll(/^\\(subsection|section)\*?\{([^}]+)\}/gm)).map(
        (m) => ({ f, pos: m.index!, name: m[2], sub: m[1] === 'subsection' }),
      ),
    )
  const panel = !!q || !!error
  return (
    <main className="studio">
      <div className="studio-title">
        <a className="quiet-link" href="#/projects">
          <ArrowLeft size={16} />
          写作项目
        </a>
        <ChevronRight size={14} />
        <b>{project.name}</b>
        <span className="pill">LaTeX</span>
      </div>
      <div
        className={
          'studio-shell ' +
          (side ? 'with-files ' : '') +
          (panel ? 'with-recs' : '')
        }
      >
        {side && (
          <aside className="files">
            <div className="side-head">
              <span className="eyebrow">
                <span className="line" />
                PROJECT FILES
              </span>
              <h2>项目资源</h2>
            </div>
            <div className="file-tree">
              {Object.keys(project.files).map((f) => (
                <div key={f}>
                  {f.includes('/') && (
                    <div className="folder">
                      <ChevronDown size={13} />
                      <FolderOpen size={15} />
                      sections
                    </div>
                  )}
                  <button
                    className={
                      'file ' +
                      (file === f ? 'on' : '') +
                      (f.includes('/') ? ' nested' : '')
                    }
                    onClick={() => setFile(f)}
                  >
                    {f === bibFile ? (
                      <BookOpen size={15} />
                    ) : (
                      <FileCode2 size={15} />
                    )}{' '}
                    {f.split('/').pop()}
                  </button>
                </div>
              ))}
            </div>
            <div className="group-label">
              <ListTree size={14} />
              文档大纲
            </div>
            {outline.map((o) => (
              <button
                key={o.f + o.pos}
                className={'outline ' + (o.sub ? 'sub' : '')}
                onClick={() => jumpTo(o.f, o.pos)}
              >
                {o.name}
              </button>
            ))}
          </aside>
        )}
        <section className="editor">
          <div className="editor-bar">
            <button
              title="切换项目资源"
              className="icon"
              onClick={() => setSide(!side)}
            >
              {side ? (
                <PanelLeftClose size={16} />
              ) : (
                <PanelLeftOpen size={16} />
              )}
            </button>
            <span className="filename">
              <FileCode2 size={15} />
              {file.split('/').pop()}
            </span>
            <span className="saved">
              <CheckCheck size={14} />
              {failed ? '保存失败' : '已保存'}
            </span>
          </div>
          <div className="editor-actions">
            <span className="source-label">LaTeX 源码</span>
            <button
              className={q?.mode === 'local' ? 'btn active' : 'btn'}
              onClick={() => run('local')}
            >
              <LocateFixed size={15} />
              局部推荐
            </button>
            <button
              className={q?.mode === 'global' ? 'btn active' : 'btn'}
              onClick={() => run('global')}
            >
              <Globe2 size={15} />
              全局推荐
            </button>
          </div>
          <div className="cm-mount" ref={mount} />
          <div className="editor-foot">
            <span>UTF-8　·　LaTeX</span>
            <span>{value.length} 字符</span>
          </div>
        </section>
        {panel && (
          <aside className="recommend">
            <div className="rec-head">
              <div>
                <span className="eyebrow">
                  <span className="line" />
                  CITATION ASSIST
                </span>
                <h2>
                  {(q?.mode || errorMode) === 'global'
                    ? '全局文献推荐'
                    : '局部文献推荐'}
                </h2>
              </div>
              <button
                className="icon"
                title="关闭推荐"
                onClick={() => {
                  setQ(null)
                  setError('')
                }}
              >
                <X size={17} />
              </button>
            </div>
            {error && <p className="warning">{error}</p>}
            {q && (
              <>
                <div className="query-box">
                  <button onClick={() => setQueryOpen(!queryOpen)}>
                    <span>
                      <TextCursorInput size={14} />
                      {q.mode === 'local' ? '当前引用上下文' : '当前稿件摘要'}
                    </span>
                    <ChevronDown size={14} />
                  </button>
                  <p>{q.context || q.abstract}</p>
                  {queryOpen && (
                    <small>
                      标题　{q.title}
                      {q.mode === 'local' && (
                        <>
                          <br />
                          摘要　{q.abstract}
                        </>
                      )}
                    </small>
                  )}
                </div>
                {stale && (
                  <div className="warning">
                    查询内容或位置已变化。
                    <button onClick={() => run(q.mode)}>重新获取推荐</button>
                  </div>
                )}
                {q.mode === 'global' && (
                  <div className="chips">
                    {['全部', ...roles].map((t) => (
                      <button
                        key={t}
                        aria-pressed={filter === t}
                        className={filter === t ? 'on' : ''}
                        onClick={() => setFilter(t)}
                      >
                        {t}
                      </button>
                    ))}
                  </div>
                )}
                <div className="rec-count">
                  <span>
                    推荐结果 ·{' '}
                    {
                      q.results.filter(
                        (r) => filter === '全部' || r.paper.role === filter,
                      ).length
                    }{' '}
                    篇
                  </span>
                  <small>演示数据</small>
                </div>
                <div className="rec-items">
                  {q.results.map(({ paper: p, edge }, i) => {
                    if (filter !== '全部' && p.role !== filter) return null
                    const open = expanded === p.id,
                      exists = bibHas(project.files[bibFile], p)
                    return (
                      <article
                        className={'rec-card ' + (open ? 'open' : '')}
                        key={p.id}
                      >
                        <div className="rec-card-top">
                          <span className="rank">
                            {String(i + 1).padStart(2, '0')}
                          </span>
                          <span className="intent">{p.role}</span>
                          {q.mode === 'global' && (
                            <input
                              type="checkbox"
                              aria-label={'选择 ' + p.title}
                              checked={picked.includes(p.id)}
                              onChange={(e) =>
                                setPicked(
                                  e.target.checked
                                    ? [...picked, p.id]
                                    : picked.filter((v) => v !== p.id),
                                )
                              }
                            />
                          )}
                        </div>
                        <h3>{p.title}</h3>
                        <small>
                          {p.authors[0]} 等 · {p.year} · {p.venue}
                        </small>
                        <div className="rec-controls">
                          <button onClick={() => setExpanded(open ? '' : p.id)}>
                            <GitBranch size={13} />
                            {open ? '收起详情' : edge ? '查看证据' : '查看详情'}
                          </button>
                          {q.mode === 'local' ? (
                            <button
                              className="insert"
                              disabled={stale}
                              onClick={() => insert(p.id)}
                            >
                              <Plus size={13} />
                              插入引用
                            </button>
                          ) : (
                            exists && (
                              <span>
                                <Check size={12} />
                                已入书目
                              </span>
                            )
                          )}
                        </div>
                        {open && (
                          <div className="rec-evidence">
                            <p>{p.abstract}</p>
                            {edge ? (
                              <>
                                <b>
                                  <Quote size={12} />
                                  模拟施引句 · {edge.evidence[0].section}
                                </b>
                                <blockquote>
                                  {edge.evidence[0].sentence}
                                </blockquote>
                                <small>
                                  {paper(edge.source).title} → {p.title}
                                </small>
                                <a
                                  href={
                                    '#/graph/' +
                                    edge.source +
                                    '?edge=' +
                                    edge.id +
                                    '&from=' +
                                    project.id
                                  }
                                >
                                  查看图中证据 <ArrowUpRight size={13} />
                                </a>
                              </>
                            ) : (
                              <small>直接召回 · 依据题录与查询字段匹配</small>
                            )}
                          </div>
                        )}
                      </article>
                    )
                  })}
                </div>
                {q.mode === 'global' && (
                  <div className="batch">
                    <button
                      className="primary full"
                      disabled={!picked.length || stale}
                      onClick={() => {
                        write(addReferences(project, picked))
                        setPicked([])
                        notify('所选文献已加入项目书目')
                      }}
                    >
                      <Layers size={16} />
                      加入项目参考文献（{picked.length}）
                    </button>
                  </div>
                )}
              </>
            )}
          </aside>
        )}
      </div>
    </main>
  )
}
