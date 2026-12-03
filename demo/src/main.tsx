import { lazy, Suspense, useEffect, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import {
  ArrowRight,
  ArrowUpRight,
  BookOpen,
  Check,
  ChevronRight,
  Database,
  FileText,
  FolderOpen,
  Library,
  Network,
  Orbit,
  Pencil,
  Plus,
  Search,
  X,
} from 'lucide-react'
import {
  addReferences,
  initialProjects,
  loadProjects,
  makeProject,
  papers,
  edges,
  saveProject,
  searchPapers,
  type Project,
} from './model'
import MapPreview from './MapPreview'
import './style.css'

const Graph = lazy(() => import('./Graph'))
const Workspace = lazy(() => import('./Workspace'))

function route() {
  const [path, query = ''] = location.hash.slice(1).split('?')
  return { path: path || '/', params: new URLSearchParams(query) }
}
function Brand() {
  return (
    <a className="brand" href="#/">
      <span className="brandmark">
        <Orbit size={24} />
      </span>
      <strong>引文图志</strong>
      <span className="latin">CiteAtlas</span>
    </a>
  )
}
function App() {
  const [r, setR] = useState(route)
  const [notice, setNotice] = useState('')
  const [failed, setFailed] = useState(false)
  const [projects, setProjects] = useState<Project[]>(() => {
    try {
      const saved = loadProjects()
      return saved.length ? saved : initialProjects()
    } catch {
      return initialProjects()
    }
  })
  const state = useRef(projects)
  state.current = projects
  useEffect(() => {
    const change = () => {
      setR(route())
      window.scrollTo(0, 0)
    }
    window.addEventListener('hashchange', change)
    return () => window.removeEventListener('hashchange', change)
  }, [])
  useEffect(() => {
    try {
      for (const p of state.current) saveProject(p)
    } catch {
      setFailed(true)
    }
  }, [])
  useEffect(() => {
    if (notice) {
      const t = setTimeout(() => setNotice(''), 3000)
      return () => clearTimeout(t)
    }
  }, [notice])
  const write = (p: Project) => {
    const next = { ...p, updated: Date.now() }
    const all = [next, ...state.current.filter((v) => v.id !== p.id)]
    state.current = all
    setProjects(all)
    try {
      saveProject(next)
      setFailed(false)
    } catch {
      setFailed(true)
      setNotice('本地保存失败，请保留当前页面。')
    }
  }
  const [, page, id] = r.path.split('/')
  const editorId =
    page === 'edit' ? id : page === 'graph' ? r.params.get('from') : null
  const project = projects.find((p) => p.id === editorId)
  const inProjects = page === 'projects' || page === 'edit'
  return (
    <Suspense fallback={<main className="container">正在打开工作区…</main>}>
      <header className="topbar">
        <div className="topinner">
          <Brand />
          <nav>
            <a href="#/" className={!inProjects ? 'active' : ''}>
              <Network size={17} />
              文献探索
            </a>
            <a href="#/projects" className={inProjects ? 'active' : ''}>
              <FolderOpen size={17} />
              写作项目
            </a>
          </nav>
          <span className="environment">
            <i />
            本地工作区
          </span>
        </div>
      </header>
      {!page && <Discover projects={projects} />}
      {page === 'search' && (
        <Results key={r.params.get('q')} query={r.params.get('q') || ''} />
      )}
      {page === 'projects' && <Projects projects={projects} write={write} />}
      {page === 'graph' && papers.some((p) => p.id === id) && (
        <Graph
          key={id + ':' + (r.params.get('edge') || '')}
          rootId={id}
          edgeId={r.params.get('edge')}
          from={project?.id}
          projects={projects}
          add={(pid, paperId) => {
            const p = state.current.find((v) => v.id === pid)
            if (p) {
              write(addReferences(p, [paperId]))
              setNotice('已加入「' + p.name + '」的参考文献')
            }
          }}
        />
      )}
      {editorId && project && (
        <div hidden={page !== 'edit'}>
          <Workspace
            key={project.id}
            project={project}
            write={write}
            failed={failed}
            notify={setNotice}
          />
        </div>
      )}
      {((page === 'edit' && !project) ||
        (page === 'graph' && !papers.some((p) => p.id === id)) ||
        (page && !['search', 'projects', 'edit', 'graph'].includes(page))) && (
        <main className="container">
          <h1>未找到此页面</h1>
          <a href="#/">返回文献探索</a>
        </main>
      )}
      {notice && (
        <div role="status" className="toast">
          <Check size={16} />
          {notice}
        </div>
      )}
      {failed && (
        <div role="alert" className="save-error">
          浏览器未能保存项目。请保留当前页面并检查本地存储空间。
        </div>
      )}
    </Suspense>
  )
}
function SearchBox({
  value = '',
  compact = false,
}: {
  value?: string
  compact?: boolean
}) {
  const [q, setQ] = useState(value)
  return (
    <form
      role="search"
      className={'searchbox ' + (compact ? 'compact' : '')}
      onSubmit={(e) => {
        e.preventDefault()
        if (q.trim())
          location.hash = '/search?q=' + encodeURIComponent(q.trim())
      }}
    >
      <Search size={20} />
      <input
        aria-label="检索文献"
        placeholder="输入论文标题、主题词、作者或文献编号…"
        value={q}
        onChange={(e) => setQ(e.target.value)}
      />
      <button className="primary" disabled={!q.trim()}>
        检索 <ArrowRight size={15} />
      </button>
    </form>
  )
}
function Discover({ projects }: { projects: Project[] }) {
  return (
    <main className="container discovery">
      <div className="page-kicker">
        <Library size={16} /> 文献探索 <span>/</span> <b>研究工作台</b>
      </div>
      <section className="hero">
        <div className="hero-content">
          <div className="hero-tag">
            <i /> 引文检索与可视化
          </div>
          <h1>
            探索文献的<span>引用脉络</span>
          </h1>
          <p>从一篇论文出发，追溯方法出处，发现后续研究。</p>
          <SearchBox />
          <div className="quick">
            <span>试试</span>
            {['时序网络', '节点记忆', '引用意图'].map((q) => (
              <a key={q} href={'#/search?q=' + q}>
                {q}
              </a>
            ))}
          </div>
        </div>
        <MapPreview />
      </section>
      <div className="home-grid">
        <section className="library panel">
          <div className="section-head">
            <div>
              <span className="eyebrow">
                <span className="line" />
                PAPER INDEX
              </span>
              <h2>示例文献库</h2>
            </div>
            <a className="quiet-link" href="#/search">
              全部 {papers.length} 篇 <ArrowRight size={15} />
            </a>
          </div>
          {['P001', 'P002', 'P003', 'P005'].map((id, i) => {
            const p = papers.find((v) => v.id === id)!
            return (
              <a className="paper-row" key={id} href={'#/graph/' + id}>
                <span className={'folio tint' + i}>
                  <FileText size={21} />
                </span>
                <div>
                  <b>{p.title}</b>
                  <small>
                    {p.authors.join('、')} <em>·</em> {p.year} <em>·</em>{' '}
                    {p.venue}
                  </small>
                </div>
                <span className="pill">{p.tags[0]}</span>
                <ArrowUpRight size={17} />
              </a>
            )
          })}
        </section>
        <aside className="home-aside">
          <div className="panel projects-peek">
            <div className="section-head">
              <div>
                <span className="eyebrow">
                  <span className="line" />
                  WORKSPACE
                </span>
                <h2>最近写作</h2>
              </div>
              <FolderOpen size={22} />
            </div>
            {[...projects]
              .sort((a, b) => b.updated - a.updated)
              .slice(0, 2)
              .map((p) => (
                <a className="recent-row" key={p.id} href={'#/edit/' + p.id}>
                  <span className="mini-icon">
                    <FileText size={17} />
                  </span>
                  <div>
                    <b>{p.name}</b>
                    <small>LaTeX 项目</small>
                  </div>
                  <ChevronRight size={15} />
                </a>
              ))}
            <a className="quiet-link" href="#/projects">
              管理项目 <ArrowRight size={15} />
            </a>
          </div>
          <div className="catalog-note">
            <Database size={19} />
            <div>
              <b>演示数据</b>
              <small>
                {papers.length} 篇模拟文献 · {edges.length} 条有向引文
              </small>
            </div>
          </div>
        </aside>
      </div>
    </main>
  )
}
function Results({ query }: { query: string }) {
  const results = searchPapers(query)
  return (
    <main className="container">
      <div className="crumb">
        <a href="#/">文献探索</a> / 检索结果
      </div>
      <div className="page-title">
        <h1>{query ? '检索结果' : '文献索引'}</h1>
        <span className="pill">演示数据</span>
      </div>
      <SearchBox value={query} compact />
      <p className="muted">
        {query ? '“' + query + '” · ' : ''}共 {results.length} 篇文献
      </p>
      <div className="result-grid">
        {results.map((p) => (
          <article className="panel result-card" key={p.id}>
            <div className="meta">
              <span className="mono">{p.id}</span>
              <span>{p.year}</span>
            </div>
            <h2>{p.title}</h2>
            <small>
              {p.authors.join('、')} · {p.venue}
            </small>
            <p>{p.abstract}</p>
            <a className="quiet-link" href={'#/graph/' + p.id}>
              查看引文网络 <ArrowUpRight size={15} />
            </a>
          </article>
        ))}
      </div>
      {!results.length && (
        <div className="empty">
          <Search />
          <h3>未找到匹配的文献</h3>
          <p>试试更短的关键词或文献编号。</p>
          <a className="btn" href="#/graph/P001">
            打开示例图谱
          </a>
        </div>
      )}
    </main>
  )
}
function Projects({
  projects,
  write,
}: {
  projects: Project[]
  write: (p: Project) => void
}) {
  const [q, setQ] = useState(''),
    [editing, setEditing] = useState<string | null>(null),
    [name, setName] = useState('')
  const list = [...projects]
    .sort((a, b) => b.updated - a.updated)
    .filter((p) => p.name.toLowerCase().includes(q.toLowerCase()))
  return (
    <main className="container">
      <div className="page-kicker">
        <FolderOpen size={16} /> 写作项目 <span>/</span>
        <b>项目管理</b>
      </div>
      <div className="page-title">
        <div>
          <span className="eyebrow">
            <span className="line" />
            WORKSPACE
          </span>
          <h1>我的写作项目</h1>
        </div>
        <button
          className="primary"
          onClick={() => {
            setEditing('new')
            setName('')
          }}
        >
          <Plus size={16} />
          新建项目
        </button>
      </div>
      <section className="panel project-list">
        <div className="section-head">
          <h2>
            所有项目 <small>{projects.length}</small>
          </h2>
          <label className="filter">
            <Search size={16} />
            <input
              value={q}
              onChange={(e) => setQ(e.target.value)}
              placeholder="搜索项目名称"
            />
          </label>
        </div>
        {list.map((p) => (
          <div className="project-row" key={p.id}>
            <span className="folio">
              <BookOpen size={22} />
            </span>
            <a href={'#/edit/' + p.id}>
              <b>{p.name}</b>
              <small>LaTeX · {Object.keys(p.files).length} 个文件</small>
            </a>
            <span className="muted">
              最近修改　{new Date(p.updated).toLocaleDateString('zh-CN')}
            </span>
            <button
              title="重命名"
              aria-label={'重命名 ' + p.name}
              className="icon"
              onClick={() => {
                setEditing(p.id)
                setName(p.name)
              }}
            >
              <Pencil size={15} />
            </button>
            <a className="icon" title="打开项目" href={'#/edit/' + p.id}>
              <ArrowUpRight size={17} />
            </a>
          </div>
        ))}
        {!list.length && <p className="empty">没有匹配的项目</p>}
      </section>
      {editing && (
        <div
          className="overlay"
          onKeyDown={(e) => {
            if (e.key === 'Escape') setEditing(null)
          }}
        >
          <form
            role="dialog"
            aria-label="项目名称"
            className="dialog"
            onSubmit={(e) => {
              e.preventDefault()
              if (!name.trim()) return
              const p =
                editing === 'new'
                  ? makeProject(name.trim())
                  : {
                      ...projects.find((p) => p.id === editing)!,
                      name: name.trim(),
                    }
              write(p)
              setEditing(null)
              if (editing === 'new') location.hash = '/edit/' + p.id
            }}
          >
            <div className="section-head">
              <h2>{editing === 'new' ? '新建项目' : '重命名项目'}</h2>
              <button
                type="button"
                className="icon"
                aria-label="关闭"
                onClick={() => setEditing(null)}
              >
                <X size={17} />
              </button>
            </div>
            <label>
              项目名称
              <input
                autoFocus
                required
                maxLength={120}
                value={name}
                onChange={(e) => setName(e.target.value)}
              />
            </label>
            <button disabled={!name.trim()} className="primary">
              {editing === 'new' ? '创建并打开' : '保存名称'}
            </button>
          </form>
        </div>
      )}
    </main>
  )
}
createRoot(document.getElementById('root')!).render(<App />)
