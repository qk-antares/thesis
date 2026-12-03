import { useEffect, useRef } from 'react'
import { ArrowUpRight } from 'lucide-react'
import { edges, paper } from './model'

const anchors: Record<string, [number, number]> = {
  P001: [0.48, 0.52],
  P002: [0.27, 0.35],
  P003: [0.24, 0.73],
  P004: [0.17, 0.57],
  P005: [0.72, 0.34],
  P006: [0.8, 0.59],
  P007: [0.84, 0.42],
  P008: [0.08, 0.3],
  P009: [0.1, 0.78],
  P010: [0.63, 0.73],
  P011: [0.92, 0.2],
  P012: [0.3, 0.18],
  P014: [0.65, 0.89],
  P015: [0.39, 0.83],
  P019: [0.91, 0.77],
  P021: [0.57, 0.22],
  P023: [0.17, 0.11],
  P024: [0.77, 0.12],
  P027: [0.42, 0.28],
  P029: [0.7, 0.56],
}
export default function MapPreview() {
  const ref = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    const canvas = ref.current!
    function draw() {
      const w = canvas.clientWidth,
        h = canvas.clientHeight,
        d = window.devicePixelRatio || 1
      if (!w || !h) return
      canvas.width = w * d
      canvas.height = h * d
      const c = canvas.getContext('2d')!
      c.scale(d, d)
      const at = (id: string) => [anchors[id][0] * w, anchors[id][1] * h]
      const [x, y] = at('P001')
      c.strokeStyle = '#c4d0c4'
      c.lineWidth = 0.6
      c.setLineDash([3, 5])
      for (const rx of [62, 113, 170]) {
        c.beginPath()
        c.ellipse(x, y, rx * 1.45, rx * 0.72, -0.25, 0, Math.PI * 2)
        c.stroke()
      }
      c.setLineDash([])
      for (const e of edges.filter(
        (e) => anchors[e.source] && anchors[e.target],
      )) {
        const [a, b] = at(e.source),
          [u, v] = at(e.target)
        c.beginPath()
        c.moveTo(a, b)
        c.lineTo(u, v)
        c.strokeStyle = e.target === 'P001' ? '#96aba5' : '#acbcb2'
        c.lineWidth = e.target === 'P001' ? 1 : 0.8
        c.stroke()
      }
      for (const id of Object.keys(anchors)) {
        const [a, b] = at(id)
        const p = paper(id)
        const r = id === 'P001' ? 9 : id === 'P002' || id === 'P005' ? 5.5 : 3.5
        if (id === 'P001') {
          c.beginPath()
          c.arc(a, b, r + 5, 0, Math.PI * 2)
          c.strokeStyle = '#c56141'
          c.stroke()
        }
        c.beginPath()
        c.arc(a, b, r, 0, Math.PI * 2)
        c.fillStyle =
          id === 'P001' ? '#bc573b' : p.year < 2022 ? '#597a75' : '#192f42'
        c.fill()
      }
      for (const [id, txt] of Object.entries({
        P001: '时序文献表示 · 2022',
        P002: '节点记忆 · 2019',
        P005: '动态索引 · 2025',
      })) {
        const [a, b] = at(id)
        c.font = (id === 'P001' ? '600 ' : '') + '11px sans-serif'
        const tw = c.measureText(txt).width
        c.fillStyle = '#edf1e7'
        c.fillRect(a - tw / 2 - 4, b + 13, tw + 8, 17)
        c.fillStyle = id === 'P001' ? '#93452f' : '#344e4e'
        c.fillText(txt, a - tw / 2, b + 25)
      }
    }
    const ro = new ResizeObserver(draw)
    ro.observe(canvas)
    draw()
    return () => ro.disconnect()
  }, [])
  return (
    <a className="map-preview" href="#/graph/P001" aria-label="打开示例图谱">
      <div className="map-caption">
        <span className="live-dot" />
        示例图谱
      </div>
      <canvas ref={ref} />
      <span className="map-link">
        探索此图 <ArrowUpRight size={14} />
      </span>
    </a>
  )
}
