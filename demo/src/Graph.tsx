import { useEffect, useRef, useState } from 'react'
import cytoscape, { type Core, type ElementDefinition } from 'cytoscape'
import {
  ArrowLeft,
  ArrowRight,
  ArrowUpRight,
  BookPlus,
  CalendarDays,
  ChevronRight,
  Crosshair,
  FileText,
  GitBranch,
  Minus,
  Network,
  Plus,
  Quote,
} from 'lucide-react'
import {
  bibFile,
  bibHas,
  lastYear,
  network,
  paper,
  type Project,
} from './model'

function color(year: number) {
  return year <= 2018
    ? '#93aaa0'
    : year <= 2021
      ? '#638b80'
      : year <= 2023
        ? '#3c6a68'
        : '#274658'
}
type Props = {
  rootId: string
  edgeId: string | null
  from?: string
  projects: Project[]
  add: (id: string, p: string) => void
}
export default function Graph({ rootId, edgeId, from, projects, add }: Props) {
  const root = paper(rootId),
    [year, setYear] = useState(lastYear),
    [selected, select] = useState(edgeId || rootId)
  const [target, setTarget] = useState(from || projects[0]?.id || '')
  const holder = useRef<HTMLDivElement>(null),
    engine = useRef<Core | null>(null)
  const { visible, nodes } = network(rootId, year)
  const edge = visible.find((e) => e.id === selected),
    p = paper(edge?.target || selected) || root
  const project = projects.find((v) => v.id === target)
  const returnTo = from ? '#/edit/' + from : '#/'
  const recenter = (id: string) => {
    location.hash =
      '/graph/' + id + (from ? '?from=' + encodeURIComponent(from) : '')
  }
  useEffect(() => {
    const cy = cytoscape({
      container: holder.current!,
      minZoom: 0.35,
      maxZoom: 3,
      wheelSensitivity: 0.22,
      style: [
        {
          selector: 'node',
          style: {
            'background-color': 'data(color)',
            width: 21,
            height: 21,
            label: 'data(label)',
            'font-size': 10,
            'font-family': 'sans-serif',
            color: '#38504d',
            'text-valign': 'bottom',
            'text-margin-y': 5,
            'text-background-color': '#fafbf6',
            'text-background-opacity': 0.86,
            'text-background-padding': '2px',
          },
        },
        {
          selector: '.origin',
          style: {
            width: 30,
            height: 30,
            'background-color': '#bd6349',
            'border-width': 2,
            'border-color': '#91402e',
            'border-style': 'double',
            'font-weight': 'bold',
            color: '#904631',
          },
        },
        {
          selector: 'edge',
          style: {
            width: 1.4,
            'line-color': '#adbbb4',
            'target-arrow-color': '#91a49a',
            'target-arrow-shape': 'triangle',
            'arrow-scale': 0.85,
            'curve-style': 'bezier',
            'overlay-padding': 7,
          },
        },
        {
          selector: '.crosslink',
          style: {
            width: 1,
            'line-color': '#c2ccc4',
            'target-arrow-color': '#abbcb0',
            'arrow-scale': 0.65,
          },
        },
        {
          selector: 'node.chosen',
          style: {
            'underlay-color': '#c87852',
            'underlay-opacity': 0.21,
            'underlay-padding': 6,
          },
        },
        {
          selector: 'edge.chosen',
          style: {
            width: 3,
            'line-color': '#bb6348',
            'target-arrow-color': '#bb6348',
          },
        },
      ],
    })
    engine.current = cy
    cy.on('tap', 'node,edge', (e) => select(e.target.id()))
    const ro = new ResizeObserver(() => {
      cy.resize()
      if (cy.elements().length) cy.fit(cy.elements(), 36)
    })
    ro.observe(holder.current!)
    return () => {
      ro.disconnect()
      cy.destroy()
      engine.current = null
    }
  }, [rootId])
  useEffect(() => {
    const cy = engine.current!
    const all = network(rootId, lastYear)
      .nodes.filter((v) => v.id !== rootId)
      .sort((a, b) => a.year - b.year || a.id.localeCompare(b.id))
    const positions = new Map<string, { x: number; y: number }>()
    const innerCount = Math.min(all.length, 7)
    for (let i = 0; i < all.length; i++) {
      const inner = i < innerCount,
        count = inner ? innerCount : all.length - innerCount
      const theta =
        (2 * Math.PI * (inner ? i : i - innerCount)) / count +
        (inner ? 0.28 : 0.1)
      const rx = inner ? 138 : 255,
        ry = inner ? 105 : 198
      positions.set(all[i].id, {
        x: Math.cos(theta) * rx,
        y: Math.sin(theta) * ry,
      })
    }
    const elements: ElementDefinition[] = [
      ...nodes.map((n) => ({
        data: {
          id: n.id,
          color: color(n.year),
          label: n.authors[0] + ' · ' + n.year,
        },
        position: positions.get(n.id) || { x: 0, y: 0 },
        classes: n.id === rootId ? 'origin' : '',
      })),
      ...visible.map((e) => ({
        data: { id: e.id, source: e.source, target: e.target },
        classes: e.source !== rootId && e.target !== rootId ? 'crosslink' : '',
      })),
    ]
    const first = cy.elements().length === 0
    const keep = new Set(elements.map((e) => e.data.id))
    cy.batch(() => {
      cy.elements()
        .filter((el) => !keep.has(el.id()))
        .remove()
      cy.add(elements.filter((el) => !cy.getElementById(el.data.id!).length))
    })
    if (first) cy.fit(cy.elements(), 36)
  }, [rootId, year])
  useEffect(() => {
    const cy = engine.current!
    cy.elements().removeClass('chosen')
    const hit = cy.getElementById(selected)
    hit.addClass('chosen')
    if (edge) hit.connectedNodes().addClass('chosen')
  }, [selected, year, rootId, edge])
  function cutoff(value: number) {
    const view = network(rootId, value)
    if (
      !view.nodes.some((n) => n.id === selected) &&
      !view.visible.some((e) => e.id === selected)
    )
      select(rootId)
    setYear(value)
  }
  function locate(id: string) {
    select(id)
    const cy = engine.current!,
      node = cy.getElementById(id),
      pos = node.renderedPosition()
    if (
      pos.x < 25 ||
      pos.x > cy.width() - 25 ||
      pos.y < 25 ||
      pos.y > cy.height() - 25
    )
      cy.center(node)
  }
  function zoom(by: number) {
    const cy = engine.current!
    cy.zoom({
      level: cy.zoom() * by,
      renderedPosition: { x: cy.width() / 2, y: cy.height() / 2 },
    })
  }
  return (
    <main className="graph-page">
      <div className="graph-heading">
        <a className="quiet-link" href={returnTo}>
          <ArrowLeft size={16} />
          {from ? '返回写作' : '文献探索'}
        </a>
        <span>/</span>
        <b>引文网络</b>
        <span className="pill">演示数据</span>
      </div>
      <div className="graph-work">
        <aside className="neighbors">
          <div className="side-head">
            <span className="eyebrow">
              <span className="line" />
              CITATION INDEX
            </span>
            <h2>文献邻域</h2>
          </div>
          <button
            className={'origin-card ' + (selected === rootId ? 'on' : '')}
            onClick={() => locate(rootId)}
          >
            <small>
              <Crosshair size={13} />
              中心论文 · {root.year}
            </small>
            <b>{root.title}</b>
          </button>
          {[
            {
              name: '它引用的论文',
              items: visible
                .filter((e) => e.source === rootId)
                .map((e) => paper(e.target)),
            },
            {
              name: '引用它的论文',
              items: visible
                .filter((e) => e.target === rootId)
                .map((e) => paper(e.source)),
            },
          ].map((g) => (
            <div key={g.name}>
              <div className="group-label">
                {g.name}
                <span>{g.items.length}</span>
              </div>
              {g.items.map((v) => (
                <button
                  className={'neighbor ' + (selected === v.id ? 'on' : '')}
                  key={v.id}
                  onClick={() => locate(v.id)}
                >
                  <i style={{ background: color(v.year) }} />
                  <div>
                    <b>{v.title}</b>
                    <small>
                      {v.authors[0]} · {v.year}
                    </small>
                  </div>
                </button>
              ))}
            </div>
          ))}
        </aside>
        <section className="graph-middle">
          <div className="canvas-head">
            <div>
              <span className="eyebrow">
                <Network size={14} /> TEMPORAL GRAPH
              </span>
              <h2>{root.title}</h2>
            </div>
            <small>
              {nodes.length} 个节点 · {visible.length} 条引文
            </small>
          </div>
          <div className="graph-stage">
            <div
              className="graph-canvas"
              ref={holder}
              aria-label="交互式时序引文图"
            />
            <div className="graph-tools">
              <button title="放大" onClick={() => zoom(1.25)}>
                <Plus size={16} />
              </button>
              <button title="缩小" onClick={() => zoom(0.8)}>
                <Minus size={16} />
              </button>
              <button
                title="适应画布"
                onClick={() => engine.current?.fit(undefined, 36)}
              >
                <Crosshair size={16} />
              </button>
            </div>
            <span className="edge-legend">
              施引论文 <ArrowRight size={14} /> 被引论文
            </span>
          </div>
          <div className="timeline">
            <div>
              <CalendarDays size={16} />
              <b>时间截面</b>
              <span>截至 {year} 年底</span>
            </div>
            <input
              aria-label="截止年份"
              type="range"
              min={root.year}
              max={lastYear}
              value={year}
              onChange={(e) => cutoff(+e.target.value)}
            />
            <small>
              <span>{root.year}</span>
              <span>
                节点色阶　早 <i /> 晚
              </span>
              <span>{lastYear}</span>
            </small>
          </div>
        </section>
        <aside className="graph-detail">
          <div className="side-head">
            <span className="eyebrow">
              <span className="line" />
              {edge ? 'CITATION EVIDENCE' : 'PAPER RECORD'}
            </span>
            <h2>{edge ? '引文证据' : '文献详情'}</h2>
          </div>
          {edge && (
            <div className="evidence-box">
              <b>
                <GitBranch size={15} />
                引用路径 · {edge.year}
              </b>
              <p>
                {paper(edge.source).title} <ChevronRight size={12} />{' '}
                {paper(edge.target).title}
              </p>
              {edge.evidence.length ? (
                edge.evidence.map((ev, i) => (
                  <div key={i}>
                    <small>{ev.section} · 模拟施引句</small>
                    <blockquote>{ev.sentence}</blockquote>
                  </div>
                ))
              ) : (
                <small>该条关系仅有题录记录。</small>
              )}
            </div>
          )}
          <span className="record-id">
            <FileText size={13} />
            {p.id} / {p.year}
          </span>
          <h3 className="record-title">{p.title}</h3>
          <p className="authors">
            {p.authors.join('、')}
            <br />
            {p.venue} · {p.year}
          </p>
          <div className="tags">
            {p.tags.map((t) => (
              <span key={t}>{t}</span>
            ))}
          </div>
          <hr />
          <h4>
            <Quote size={15} /> 摘要
          </h4>
          <p className="abstract">{p.abstract}</p>
          {p.id !== rootId && (
            <button className="btn full" onClick={() => recenter(p.id)}>
              <Network size={15} />
              以此文献为中心 <ArrowUpRight size={14} />
            </button>
          )}
          <hr />
          <label className="form-label">
            项目参考文献
            <select value={target} onChange={(e) => setTarget(e.target.value)}>
              {projects.map((v) => (
                <option key={v.id} value={v.id}>
                  {v.name}
                </option>
              ))}
            </select>
          </label>
          <button
            className="primary full"
            disabled={!project || bibHas(project.files[bibFile], p)}
            onClick={() => add(target, p.id)}
          >
            <BookPlus size={16} />
            {project && bibHas(project.files[bibFile], p)
              ? '已在项目书目中'
              : '加入项目书目'}
          </button>
        </aside>
      </div>
    </main>
  )
}
