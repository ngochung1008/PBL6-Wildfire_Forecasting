// Giai đoạn 3 — hai trang trình bày trước hội đồng: "Bản đồ đánh giá" và "Đánh giá mô hình".
// MỌI con số đọc từ /api/v4/eval/summary = reports/v6/stage2/eval_summary_canonical.json (scripts/stage3_build_eval_json.py).
// Không viết cứng số nào ở đây, để số trên web luôn khớp báo cáo STAGE2_D0_D2.md.
import React, { useEffect, useMemo, useState } from 'react'
import {
  Bar as RBar,
  BarChart,
  CartesianGrid,
  Cell,
  ComposedChart,
  Legend,
  Line,
  ReferenceLine,
  ResponsiveContainer,
  Scatter,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { apiV4, type EvalDay, type EvalOp, type EvalSummary } from '../lib/apiV4'
import { MapCanvas, type MapCell, type MapPoint } from './MapCanvas'
import { useLoad } from './pagesMain'
import { Card, Check, LoadState, Seg } from './ui'

type Split = 'test' | 'val'
const SPLIT_LABEL: Record<Split, string> = { test: 'test 2025–2026', val: 'val 2024' }

// ───────────────────────────── định dạng số kiểu Việt Nam ─────────────────────────────
const fp = (v: number | null | undefined, d = 1) => (v == null || Number.isNaN(v) ? '—' : `${(v * 100).toFixed(d).replace('.', ',')} %`)
// Nhãn điểm vận hành trong JSON canonical ghi "Kiểm lâm": hiển thị rõ là mô phỏng (không sửa file canonical).
const opLabel = (l: string) => l.replace(/Kiểm lâm/g, 'KL mô phỏng')
const fx = (v: number | null | undefined, d = 3) => (v == null || Number.isNaN(v) ? '—' : v.toFixed(d).replace('.', ','))
const fn = (v: number | null | undefined, d = 0) =>
  v == null || Number.isNaN(v) ? '—' : v.toLocaleString('vi-VN', { minimumFractionDigits: d, maximumFractionDigits: d })
const fdate = (iso: string) => `${iso.slice(8, 10)}/${iso.slice(5, 7)}/${iso.slice(0, 4)}`

// Màu: nền sáng, tương phản cao, đọc được trên máy chiếu.
const COL = {
  v50: '#B91C1C',
  hit: '#B91C1C',
  falseAlarm: '#FB923C',
  miss: '#1D4ED8',
  watch: '#FDE68A',
  viirsForest: '#111827',
  viirsOther: '#9CA3AF',
  press: '#7C3AED',
  kl: '#6B7280',
  clim: '#0EA5E9',
  other: '#94A3B8',
  good: '#047857',
}

let summaryP: Promise<EvalSummary> | null = null
function loadSummary(): Promise<EvalSummary> {
  if (!summaryP) {
    summaryP = apiV4.evalSummary().catch((e) => {
      summaryP = null
      throw e
    })
  }
  return summaryP
}

// ───────────────────────────── thành phần nhỏ dùng chung ─────────────────────────────
function Big({ label, value, sub, tone = '#111827' }: { label: React.ReactNode; value: React.ReactNode; sub?: React.ReactNode; tone?: string }) {
  return (
    <div className="min-w-0 rounded-2xl border border-[#E5E7EB] bg-white px-3.5 py-2">
      <div className="text-[13px] font-semibold text-[#4B5563]">{label}</div>
      <div className="font-mono-num text-[25px] font-extrabold leading-tight" style={{ color: tone }}>{value}</div>
      {sub && <div className="text-[12.5px] leading-snug text-[#4B5563]">{sub}</div>}
    </div>
  )
}

function Note({ children, tone = 'gray', title }: { children: React.ReactNode; tone?: 'gray' | 'amber' | 'blue'; title?: React.ReactNode }) {
  const cls = {
    gray: 'border-[#E5E7EB] bg-[#F9FAFB]',
    amber: 'border-[#FCD34D] bg-[#FFFBEB]',
    blue: 'border-[#BFDBFE] bg-[#EFF6FF]',
  }[tone]
  return (
    <div className={`rounded-xl border px-3.5 py-2.5 text-[13px] leading-snug text-[#1F2937] ${cls}`}>
      {title && <div className="mb-0.5 font-bold">{title}</div>}
      {children}
    </div>
  )
}

/** Thanh ngang lớn (div, không SVG): giá trị 0..1. */
function HBar({ label, value, color, text, sub }: { label: React.ReactNode; value: number; color: string; text: React.ReactNode; sub?: React.ReactNode }) {
  return (
    <div>
      <div className="flex items-baseline justify-between gap-2 text-[14px]">
        <span className="font-semibold text-[#111827]">{label}</span>
        <span className="font-mono-num text-[18px] font-extrabold" style={{ color }}>{text}</span>
      </div>
      <div className="mt-1 h-4 w-full rounded-full bg-[#F1F3F5]">
        <div className="h-4 rounded-full" style={{ width: `${Math.max(0, Math.min(1, value)) * 100}%`, background: color }} />
      </div>
      {sub && <div className="mt-0.5 text-[12px] text-[#4B5563]">{sub}</div>}
    </div>
  )
}

function SplitSeg({ split, onChange }: { split: Split; onChange: (s: Split) => void }) {
  return (
    <Seg<Split>
      value={split}
      onChange={onChange}
      options={[
        { v: 'test', label: 'Test 2025–2026', title: 'Ngoài mẫu: mô hình chưa từng học, ngưỡng không chọn trên tập này' },
        { v: 'val', label: 'Val 2024', title: 'Tập dùng để chọn ngưỡng và hiệu chuẩn' },
      ]}
    />
  )
}

function Swatch({ fill, stroke, round, w = 2 }: { fill: string; stroke?: string; round?: boolean; w?: number }) {
  return (
    <span
      className={`inline-block h-3.5 w-3.5 shrink-0 ${round ? 'rounded-full' : 'rounded-[3px]'}`}
      style={{ background: fill, border: `${w}px solid ${stroke ?? fill}` }}
    />
  )
}

// ═════════════════════════════════ BẢN ĐỒ ĐÁNH GIÁ ═════════════════════════════════
type Mode = 'threshold' | 'topk'

export function EvalMapPage() {
  const s = useLoad(loadSummary, [])
  if (!s.data) return <LoadState err={s.err} hint="chạy: python -X utf8 scripts/stage3_build_eval_json.py" rows={12} />
  return <EvalMapInner sum={s.data} />
}

function EvalMapInner({ sum }: { sum: EvalSummary }) {
  const defaultDate = useMemo(() => {
    const press = sum.presets.filter((p) => p.kind === 'press')
    return (press.length ? press.reduce((a, b) => (b.n_fire_cells > a.n_fire_cells ? b : a)) : sum.presets[0]).date
  }, [sum])
  const [date, setDate] = useState(defaultDate)
  const [split, setSplit] = useState<Split>('test')
  const [mode, setMode] = useState<Mode>('threshold')
  const [layers, setLayers] = useState({ risk: true, viirs: true, press: true })
  const [focus, setFocus] = useState<{ lat: number; lon: number; zoom?: number } | null>(null)

  // Mức ngưỡng tăng dần (trái = ngưỡng thấp = bắt nhiều); top-K giảm dần (trái = nhiều ô = bắt nhiều).
  const thrRows = useMemo(() => [...sum.sweeps[split].threshold].sort((a, b) => a.t - b.t), [sum, split])
  const kRows = useMemo(() => sum.sweeps[split].topk.filter((r) => r.K >= 10 && r.K <= 1000).sort((a, b) => b.K - a.K), [sum, split])
  const opF1 = sum.operating_points.find((o) => o.id === 'f1')!
  const nearestThr = (t: number) => thrRows.reduce((bi, r, i) => (Math.abs(r.t - t) < Math.abs(thrRows[bi].t - t) ? i : bi), 0)
  const nearestK = (k: number) => kRows.reduce((bi, r, i) => (Math.abs(r.K - k) < Math.abs(kRows[bi].K - k) ? i : bi), 0)
  const [thrIdx, setThrIdx] = useState(() => nearestThr(opF1.value))
  const [kIdx, setKIdx] = useState(() => nearestK(52))

  const thrRow = thrRows[Math.min(thrIdx, thrRows.length - 1)]
  const kRow = kRows[Math.min(kIdx, kRows.length - 1)]
  const cur = mode === 'threshold'
    ? { P: thrRow.P, R: thrRow.R, F1: thrRow.F1, cells: thrRow.cells_day }
    : { P: kRow.P, R: kRow.R, F1: kRow.F1, cells: kRow.K }
  const activeOp = sum.operating_points.find((o) =>
    o.mode === mode && (mode === 'threshold' ? Math.abs(o.value - thrRow.t) < 1e-6 : o.value === kRow.K))

  const applyOp = (o: EvalOp) => {
    setMode(o.mode)
    if (o.mode === 'threshold') setThrIdx(nearestThr(o.value))
    else setKIdx(nearestK(o.value))
  }

  const day = useLoad<EvalDay>(() => apiV4.evalDay(date), [date])
  const preset = sum.presets.find((p) => p.date === date)

  const view = useMemo(() => {
    const d = day.data
    if (!d || d.date !== date) return null
    const n = d.p.length
    const alert = new Uint8Array(n)
    let effThr: number
    if (mode === 'threshold') {
      effThr = thrRow.t
      for (let i = 0; i < n; i++) if (d.p[i] >= effThr) alert[i] = 1
    } else {
      const order = Array.from({ length: n }, (_, i) => i).sort((a, b) => d.p[b] - d.p[a] || a - b)
      const K = Math.min(kRow.K, n)
      for (let j = 0; j < K; j++) alert[order[j]] = 1
      effThr = d.p[order[K - 1]]
    }
    const fire = new Set(d.fire)
    let hits = 0
    let alerts = 0
    alert.forEach((a, i) => {
      if (a) {
        alerts++
        if (fire.has(i)) hits++
      }
    })
    // ô lân cận 3×3 để xét vụ báo chí
    const key = (la: number, lo: number) => `${Math.round(la * 10)}_${Math.round(lo * 10)}`
    const idx = new Map<string, number>()
    d.cells.forEach((c, i) => idx.set(key(c.lat, c.lon), i))
    const gidIdx = new Map(d.cells.map((c, i) => [c.grid_id, i]))
    const press = d.press.map((e) => {
      const ci = gidIdx.get(e.grid_id)
      let status: 'cell' | 'near' | 'none' = 'none'
      if (ci !== undefined) {
        if (alert[ci]) status = 'cell'
        else {
          const c = d.cells[ci]
          for (let a = -1; a <= 1 && status === 'none'; a++)
            for (let b = -1; b <= 1; b++) {
              const j = idx.get(key(c.lat + a / 10, c.lon + b / 10))
              if (j !== undefined && alert[j]) {
                status = 'near'
                break
              }
            }
        }
      }
      return { ...e, ci, status }
    })
    return { d, alert, fire, hits, alerts, misses: fire.size - hits, effThr, press }
  }, [day.data, date, mode, thrRow, kRow])

  useEffect(() => {
    const d = day.data
    if (!d || d.date !== date) return
    const e = d.press.find((x) => x.lat != null && x.lon != null)
    setFocus(e ? { lat: e.lat as number, lon: e.lon as number, zoom: 8 } : { lat: 16.2, lon: 106.0, zoom: 6 })
  }, [day.data, date])

  const cells: MapCell[] = useMemo(() => {
    if (!view) return []
    const out: MapCell[] = []
    const { d, alert, fire, effThr } = view
    const truth = layers.viirs
    d.cells.forEach((c, i) => {
      const p = d.p[i]
      const isFire = fire.has(i)
      const base = { id: c.grid_id, lat: c.lat, lon: c.lon, half: 0.05, level: 3, p }
      const tipHead = `<b>${c.province ?? ''}</b> · ô ${c.grid_id}<br/>Xác suất cháy ngày ${fdate(d.date)}: <b>${fp(p, 1)}</b>`
      if (layers.risk && alert[i]) {
        const hit = truth && isFire
        out.push({
          ...base,
          fill: hit ? COL.hit : truth ? COL.falseAlarm : '#EA580C',
          stroke: hit ? '#111827' : '#C2410C',
          weight: hit ? 2 : 0.6,
          fillOpacity: hit ? 0.9 : 0.6,
          tip: `${tipHead}<br/>${hit ? '<b>Cảnh báo trúng</b>: vệ tinh thấy cháy rừng trong ô' : truth ? 'Có cảnh báo, vệ tinh không thấy cháy rừng trong ô' : 'Có cảnh báo'}`,
        })
      } else if (truth && isFire) {
        out.push({ ...base, fill: '#FFFFFF', stroke: COL.miss, weight: 2.2, fillOpacity: 0.25,
          tip: `${tipHead}<br/><b>${layers.risk ? 'Bỏ sót' : 'Ô có cháy VIIRS'}</b>: vệ tinh thấy cháy rừng${layers.risk ? ' nhưng ô không được cảnh báo' : ''}` })
      } else if (layers.risk && p >= 0.5 * effThr) {
        out.push({ ...base, fill: COL.watch, stroke: COL.watch, weight: 0, fillOpacity: 0.45, tip: `${tipHead}<br/>Dưới ngưỡng cảnh báo (≥ ½ ngưỡng)` })
      }
    })
    return out
  }, [view, layers])

  const points: MapPoint[] = useMemo(() => {
    if (!view) return []
    const pts: MapPoint[] = []
    if (layers.viirs) {
      view.d.viirs.forEach(([la, lo, frp, cls]) => {
        const forest = cls === 'forest'
        pts.push({ lat: la, lon: lo, color: forest ? COL.viirsForest : COL.viirsOther, radius: forest ? 2.6 : 2, weight: 0.6,
          tip: `Điểm nhiệt VIIRS ngày ${fdate(view.d.date)}${frp != null ? ` · FRP ${fx(frp, 1)} MW` : ''}<br/>Nền: ${forest ? 'rừng' : cls === 'agro' ? 'đất nông nghiệp' : cls === 'wildland' ? 'cỏ, cây bụi thưa' : 'khác'}` })
      })
    }
    if (layers.press) {
      view.press.forEach((e) => {
        if (e.lat == null || e.lon == null) return
        const st = e.status === 'cell' ? 'Ô vụ cháy ĐƯỢC cảnh báo' : e.status === 'near' ? 'Có ô cảnh báo trong 3×3 ô quanh vụ' : 'Không có cảnh báo trong 3×3 ô quanh vụ (bỏ sót)'
        pts.push({ lat: e.lat, lon: e.lon, color: COL.press, radius: 9, stroke: '#FFFFFF', weight: 3,
          tip: `<b>Vụ cháy báo chí</b> · ${e.province ?? ''}<br/>${e.title ?? e.place ?? ''}<br/>${st} (ở mức chọn hiện tại)<br/>` +
            `v5.0 xếp ô vụ cháy ở phân vị ${fx(e.v50_cell, 1)} % cả nước; ô tốt nhất 3×3: ${fx(e.v50_3x3, 1)} %` })
      })
    }
    return pts
  }, [view, layers])

  const legend = (
    <div className="flex flex-col gap-1 text-[12px] text-[#1F2937]">
      <div className="text-[12.5px] font-bold">Chú giải</div>
      {layers.risk && layers.viirs && (
        <>
          <span className="flex items-center gap-2"><Swatch fill={COL.hit} stroke="#111827" />Cảnh báo trúng (vệ tinh thấy cháy)</span>
          <span className="flex items-center gap-2"><Swatch fill={COL.falseAlarm} stroke="#C2410C" w={1} />Cảnh báo, vệ tinh không thấy cháy</span>
          <span className="flex items-center gap-2"><Swatch fill="#FFFFFF" stroke={COL.miss} />Bỏ sót: có cháy, không cảnh báo</span>
        </>
      )}
      {layers.risk && !layers.viirs && <span className="flex items-center gap-2"><Swatch fill="#EA580C" stroke="#C2410C" w={1} />Ô được cảnh báo</span>}
      {!layers.risk && layers.viirs && <span className="flex items-center gap-2"><Swatch fill="#FFFFFF" stroke={COL.miss} />Ô có cháy rừng (VIIRS)</span>}
      {layers.risk && <span className="flex items-center gap-2"><Swatch fill={COL.watch} w={1} />Dưới ngưỡng, xác suất ≥ ½ ngưỡng</span>}
      {layers.viirs && (
        <span className="flex items-center gap-2">
          <Swatch fill={COL.viirsForest} round w={1} />VIIRS trên rừng
          <Swatch fill={COL.viirsOther} round w={1} />ngoài rừng
        </span>
      )}
      {layers.press && <span className="flex items-center gap-2"><Swatch fill={COL.press} stroke="#FFFFFF" round />Vụ cháy báo chí</span>}
    </div>
  )

  const thrLabel = mode === 'threshold' ? `ngưỡng ${fx(thrRow.t, 3)}` : `top ${kRow.K} ô/ngày`

  return (
    <div className="grid min-h-0 grid-cols-1 gap-3 lg:h-full lg:grid-cols-[minmax(0,1fr)_380px]">
      <Card
        className="max-lg:h-[70dvh]"
        title={
          <span className="text-[15px]">
            Ngày {fdate(date)} · phát hành tối {view ? fdate(view.d.as_of).slice(0, 5) : '…'}
          </span>
        }
        right={
          <div className="flex shrink-0 items-center gap-3 whitespace-nowrap text-[13px]">
            <span className="hidden text-[12px] font-semibold text-[#4B5563] xl:inline">Lớp:</span>
            <Check checked={layers.risk} onChange={(v) => setLayers({ ...layers, risk: v })}><span className="text-[13px] font-semibold">Cảnh báo VNFire</span></Check>
            <Check checked={layers.viirs} onChange={(v) => setLayers({ ...layers, viirs: v })}><span className="text-[13px] font-semibold">VIIRS</span></Check>
            <Check checked={layers.press} onChange={(v) => setLayers({ ...layers, press: v })}><span className="text-[13px] font-semibold">Báo chí</span></Check>
          </div>
        }
        bodyClass="!overflow-hidden flex flex-col !pb-3"
      >
        <div className="relative min-h-0 flex-1">
          {day.err ? <LoadState err={day.err} /> : <MapCanvas cells={cells} points={points} focus={focus} legend={legend} />}
          {!view && !day.err && <div className="absolute inset-0 grid place-items-center bg-white/60 text-[14px] font-semibold text-[#4B5563]">Đang tải ngày {fdate(date)}…</div>}
          {view && layers.press && view.press.length > 0 && (
            <div className="absolute right-2.5 top-2.5 z-[500] flex w-[290px] flex-col gap-1">
              {view.press.map((e) => (
                <button key={e.event_id} type="button" onClick={() => e.lat != null && e.lon != null && setFocus({ lat: e.lat, lon: e.lon, zoom: 9 })}
                  className="rounded-xl border border-[#DDD6FE] bg-white/95 px-2.5 py-1.5 text-left text-[12px] leading-snug shadow-md hover:bg-[#F5F3FF]">
                  <span className="font-bold text-[#5B21B6]">Vụ báo chí · {e.province}</span>
                  <span className="line-clamp-2 block text-[#1F2937]">{e.title ?? e.place}</span>
                  <span className={e.status === 'none' ? 'font-semibold text-[#1E40AF]' : 'font-semibold text-[#991B1B]'}>
                    {e.status === 'cell' ? 'Ô vụ cháy được cảnh báo' : e.status === 'near' ? 'Có ô cảnh báo trong 3×3 quanh vụ' : 'Không có cảnh báo trong 3×3 quanh vụ'}
                  </span>
                  <span className="text-[#4B5563]"> · phân vị ô {fx(e.v50_cell, 1)} %{e.sat === false ? ' · vệ tinh không thấy' : ''}</span>
                </button>
              ))}
            </div>
          )}
        </div>
        <div className="flex flex-wrap items-center gap-x-3 gap-y-1 pt-2 text-[13px]">
          {view ? (
            <>
              <span className="rounded-lg bg-[#FEF2F2] px-2 py-0.5 font-bold text-[#991B1B] ring-1 ring-[#FECACA]">Trúng {fn(view.hits)}</span>
              <span className="rounded-lg bg-[#FFF7ED] px-2 py-0.5 font-bold text-[#9A3412] ring-1 ring-[#FED7AA]">Không thấy cháy {fn(view.alerts - view.hits)}</span>
              <span className="rounded-lg bg-[#EFF6FF] px-2 py-0.5 font-bold text-[#1E40AF] ring-1 ring-[#BFDBFE]">Bỏ sót {fn(view.misses)}</span>
              <span className="text-[#374151]">
                {fn(view.alerts)} ô cảnh báo ({thrLabel}) · {fn(view.fire.size)} ô có cháy rừng · {fn(view.d.viirs.length)} điểm VIIRS
                {preset?.kind === 'peak' ? ' · ngày nhiều cháy nhất năm' : ''}
              </span>
            </>
          ) : <span className="text-[#4B5563]">…</span>}
        </div>
        <div className="pt-0.5 text-[11.5px] leading-snug text-[#4B5563]">
          v5.0 + NWP, dự báo trước 1 ngày; thời tiết dự báo mô phỏng (ERA5 + sai số Open-Meteo) vì ngày thuộc tập test. Cháy = điểm VIIRS 375 m trên rừng trong ô 0,1°.
        </div>
      </Card>

      <div className="scroll-slim flex min-h-0 flex-col gap-2.5 lg:overflow-y-auto">
        <Card title={<span className="text-[14px]">Ngày minh hoạ (test)</span>} bodyClass="!overflow-visible">
          <div className="grid grid-cols-4 gap-1.5">
            {sum.presets.map((p) => {
              const on = p.date === date
              const sub = p.kind === 'peak' ? 'nhiều cháy' : p.v50_best_3x3_pct != null ? `3×3: ${fx(p.v50_best_3x3_pct, 1)} %` : ''
              return (
                <button key={p.date} type="button" onClick={() => setDate(p.date)} title={p.note}
                  className={`rounded-lg border px-1 py-1 text-center leading-tight transition-colors ${on ? 'border-[#0B3D2E] bg-[#0B3D2E] text-white' : 'border-[#E5E7EB] bg-white text-[#111827] hover:bg-[#F3F4F6]'}`}>
                  <div className="font-mono-num text-[12.5px] font-bold">{p.label.slice(0, 5)}<span className="font-normal opacity-70">/{p.label.slice(8, 10)}</span></div>
                  <div className={`text-[10.5px] ${on ? 'text-white/80' : p.kind === 'peak' ? 'text-[#B91C1C]' : 'text-[#6D28D9]'}`}>{sub}</div>
                </button>
              )
            })}
          </div>
          <div className="pt-1.5 text-[11.5px] leading-snug text-[#4B5563]">
            Mọi ngày test có vụ báo chí đã định vị + ngày nhiều cháy nhất mỗi năm (chọn theo quy tắc). "3×3" = phân vị tốt nhất của v5.0
            quanh vụ; xếp ngẫu nhiên được {fx(sum.press.random_baseline.best3x3_median_pct, 1)} %.
          </div>
        </Card>

        <Card title={<span className="text-[14px]">Ngưỡng cảnh báo</span>} right={<SplitSeg split={split} onChange={setSplit} />} bodyClass="!overflow-visible">
          <div className="flex items-center justify-between gap-2 pb-1">
            <Seg<Mode> value={mode} onChange={setMode} options={[{ v: 'threshold', label: 'Theo xác suất' }, { v: 'topk', label: 'Theo số ô/ngày' }]} />
            <span className="font-mono-num text-[13px] font-bold text-[#111827]">{thrLabel}</span>
          </div>
          {mode === 'threshold' ? (
            <input type="range" min={0} max={thrRows.length - 1} value={thrIdx} onChange={(e) => setThrIdx(Number(e.target.value))}
              className="w-full accent-[#B91C1C]" aria-label="Ngưỡng xác suất" />
          ) : (
            <input type="range" min={0} max={kRows.length - 1} value={kIdx} onChange={(e) => setKIdx(Number(e.target.value))}
              className="w-full accent-[#B91C1C]" aria-label="Số ô cảnh báo mỗi ngày" />
          )}
          <div className="flex justify-between text-[11.5px] font-semibold text-[#4B5563]"><span>Bắt nhiều hơn</span><span>Bắt đúng hơn</span></div>
          <div className="mt-1.5 grid grid-cols-2 gap-1.5">
            {sum.operating_points.map((o) => (
              <button key={o.id} type="button" onClick={() => applyOp(o)} title={o.desc}
                className={`rounded-lg border px-2 py-1 text-left leading-tight ${activeOp?.id === o.id ? 'border-[#B91C1C] bg-[#FEF2F2]' : 'border-[#E5E7EB] bg-white hover:bg-[#F9FAFB]'}`}>
                <div className="text-[12.5px] font-bold text-[#111827]">{opLabel(o.label)}</div>
                <div className="font-mono-num text-[11.5px] text-[#4B5563]">~{fn(o[split].cells_day)} ô/ngày</div>
              </button>
            ))}
          </div>
          <div className="mt-2 grid grid-cols-4 gap-1.5 text-center">
            {([['Precision', cur.P], ['Recall', cur.R], ['F1', cur.F1]] as Array<[string, number]>).map(([k, v]) => (
              <div key={k} className="rounded-lg bg-[#F3F4F6] py-1">
                <div className="text-[11.5px] font-semibold text-[#4B5563]">{k}</div>
                <div className="font-mono-num text-[18px] font-extrabold text-[#111827]">{fp(v, 1)}</div>
              </div>
            ))}
            <div className="rounded-lg bg-[#F3F4F6] py-1">
              <div className="text-[11.5px] font-semibold text-[#4B5563]">Ô/ngày</div>
              <div className="font-mono-num text-[18px] font-extrabold text-[#111827]">{fn(cur.cells, mode === 'topk' ? 0 : 1)}</div>
            </div>
          </div>
          <div className="pt-1 text-[11.5px] leading-snug text-[#4B5563]">
            Tính trên toàn bộ <b>{SPLIT_LABEL[split]}</b> ({fn(sum.headline[split].n_days)} ngày). Ngưỡng Max F1 / Max F2 chọn trên val 2024.
            {activeOp ? ` ${activeOp.desc}` : ''}
            {activeOp?.id === 'f2' && cur.P + cur.R > 0
              ? ` Ô trên là P / R / F1; điểm F2 ở mức này là ${fp((5 * cur.P * cur.R) / (4 * cur.P + cur.R), 1)}.`
              : ''}
          </div>
        </Card>

      </div>
    </div>
  )
}

// ═════════════════════════════════ ĐÁNH GIÁ MÔ HÌNH ═════════════════════════════════
type View = 'model' | 'curves' | 'kiemlam' | 'why' | 'tol'

export function EvaluationPage() {
  const s = useLoad(loadSummary, [])
  const [v, setV] = useState<View>('model')
  const [split, setSplit] = useState<Split>('test')
  if (!s.data) return <LoadState err={s.err} hint="chạy: python -X utf8 scripts/stage3_build_eval_json.py" rows={12} />
  const sum = s.data
  return (
    <div className="flex min-h-0 flex-col gap-2.5 lg:h-full">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <Seg<View>
          value={v}
          onChange={setV}
          options={[
            { v: 'model', label: '1. Mô hình & quy trình' },
            { v: 'curves', label: '2. Đường PR · ROC · hiệu chuẩn' },
            { v: 'kiemlam', label: '3. So với Kiểm lâm (mô phỏng)' },
            { v: 'why', label: '4. Vì sao giữ v5.0' },
            { v: 'tol', label: '5. Chấm có dung sai' },
          ]}
        />
        <div className="flex items-center gap-2 text-[12px] text-[#4B5563]">
          <span className="hidden xl:inline">v{sum.model.release.replace(/^v/, '')} + NWP · dự báo cho ngày mai · nguồn: eval_summary_canonical.json</span>
          {v !== 'model' && <SplitSeg split={split} onChange={setSplit} />}
        </div>
      </div>
      <div className="min-h-0 flex-1">
        {v === 'model' && <ModelView sum={sum} />}
        {v === 'curves' && <CurvesView sum={sum} split={split} />}
        {v === 'kiemlam' && <KiemLamView sum={sum} split={split} />}
        {v === 'why' && <WhyView sum={sum} split={split} />}
        {v === 'tol' && <TolView sum={sum} split={split} />}
      </div>
    </div>
  )
}

// ── 1. Mô hình & quy trình ──
function ModelView({ sum }: { sum: EvalSummary }) {
  const m = sum.model
  const h = sum.headline.test
  const tb = sum.headline_tiebreak.test
  const rows: Array<[string, React.ReactNode]> = [
    ['Mô hình phục vụ', String(m.served)],
    ['Dự phòng', String(m.fallback)],
    ['Hiệu chuẩn', String(m.calibration)],
    ['Quy tắc cảnh báo', String(m.alert_rule)],
    ['Nhãn "có cháy"', String(m.label)],
    ['Lưới', String(m.grid)],
    ['Chia dữ liệu', `Học ${m.splits.train.join(' → ')} · chọn ngưỡng/hiệu chuẩn ${m.splits.val.join(' → ')} · kiểm tra ${m.splits.test.join(' → ')}`],
    ['Thời tiết khi đánh giá', String(m.nwp_in_eval)],
  ]
  return (
    <div className="grid min-h-0 grid-cols-1 gap-3 lg:h-full lg:grid-cols-[minmax(0,1.15fr)_minmax(0,1fr)]">
      <Card title={<span className="text-[15px]">{String(m.ensemble)}</span>}>
        <dl className="grid grid-cols-[150px_minmax(0,1fr)] gap-x-3 gap-y-1.5 text-[13.5px] leading-snug">
          {rows.map(([k, val]) => (
            <React.Fragment key={k}>
              <dt className="font-bold text-[#0B3D2E]">{k}</dt>
              <dd className="text-[#1F2937]">{val}</dd>
            </React.Fragment>
          ))}
        </dl>
        <div className="mt-3">
          <Note tone="amber" title="Về tập test">{sum.protocol.test_note} Mọi lựa chọn (ngưỡng, hiệu chuẩn, trọng số thử nghiệm) chỉ làm trên {sum.protocol.selection_on.split(' (')[0]}.</Note>
        </div>
      </Card>
      <div className="grid min-h-0 grid-rows-[auto_auto_minmax(0,1fr)] gap-2.5">
        <div className="grid grid-cols-2 gap-2">
          <Big label="PR-AUC (test)" value={fx(h.pr_auc_v50)} tone={COL.v50}
            sub={<>{fx(tb.pr_auc_v50_tiebreak)} nếu phá đồng hạng · khí hậu {fx(h.pr_auc_clim)} · ngẫu nhiên {fx(h.base_rate)}</>} />
          <Big label="ROC-AUC (test)" value={fx(h.roc_v50)} sub={<>khí hậu cháy đã đạt {fx(h.roc_clim)}</>} />
          <Big label="Ngưỡng Max F1 (test)" value={<>{fp(h.op_F1.P, 1)} <span className="text-[16px] font-bold text-[#4B5563]">đúng</span></>}
            sub={<>bắt được {fp(h.op_F1.R, 1)} ô-ngày cháy · F1 {fp(h.op_F1.F1, 1)} · {fn(h.op_F1.cells_day, 0)} ô/ngày</>} />
          <Big label="Brier (test)" value={fx(h.brier_v50, 4)} sub={<>tỷ lệ cháy {fp(h.base_rate, 2)} · {fn(h.n_pos)} ô-ngày cháy / {fn(h.n_days)} ngày</>} />
        </div>
        <Note tone="blue" title="Vì sao đọc PR-AUC kèm mốc đối chứng">
          {sum.protocol.why_pr_auc}
        </Note>
        <Card title={<span className="text-[14px]">Ghi chú đối chiếu số liệu</span>}>
          <ul className="list-disc space-y-1 pl-4 text-[12px] leading-snug text-[#1F2937]">
            <li>{sum.notes.prf_test}</li>
            <li>{sum.notes.recall_750}</li>
          </ul>
        </Card>
      </div>
    </div>
  )
}

const SHORT_CAND: Record<string, string> = {
  v50: 'v5.0 + NWP (phục vụ)',
  v50_tb: 'v5.0, phá đồng hạng',
  prob2: 'Trộn v4.2 + v5.0',
  prob3: 'Trộn v4.2 + v5.0 + X6',
}

// ── 2. Đường cong ──
const axisStyle = { fontSize: 12, fill: '#374151' }

function CurvesView({ sum, split }: { sum: EvalSummary; split: Split }) {
  const c = sum.curves[split]
  const other: Split = split === 'test' ? 'val' : 'test'
  const h = sum.headline[split]
  const pr = c.pr.map(([x, y]) => ({ x, y }))
  const prOther = sum.curves[other].pr.map(([x, y]) => ({ x, y }))
  const ops = sum.operating_points.map((o) => ({ x: o[split].R, y: o[split].P, name: opLabel(o.label) }))
  const kl = sum.kiemlam[split][0]
  const klPt = [{ x: kl.kl_R, y: kl.kl_P, name: 'Kiểm lâm ≥ III (mô phỏng)' }]
  const roc = c.roc_v50.map(([x, y]) => ({ x, y }))
  const rocC = c.roc_clim.map(([x, y]) => ({ x, y }))
  const cal = c.calibration.map((b) => ({ x: b.p_mean, y: b.obs, n: b.n }))
  const calMax = Math.max(...cal.map((b) => Math.max(b.x, b.y))) * 1.05
  const tip = (d: number) => (v: number) => fx(v, d)
  return (
    <div className="grid min-h-0 grid-cols-1 gap-3 lg:h-full lg:grid-cols-3">
      <Card title={<span className="text-[14px]">Precision–Recall · PR-AUC {fx(h.pr_auc_v50)}</span>} bodyClass="flex flex-col !overflow-hidden">
        <div className="min-h-[260px] flex-1">
          <ResponsiveContainer width="100%" height="100%">
            <ComposedChart margin={{ top: 8, right: 12, bottom: 18, left: 0 }}>
              <CartesianGrid stroke="#EEF0F3" />
              <XAxis type="number" dataKey="x" domain={[0, 1]} tick={axisStyle} tickFormatter={(v) => `${Math.round(v * 100)}`} label={{ value: 'Recall (%)', position: 'insideBottom', offset: -8, style: axisStyle }} />
              <YAxis type="number" dataKey="y" domain={[0, 'auto']} tick={axisStyle} tickFormatter={(v) => `${Math.round(v * 100)}`} width={34} />
              <Tooltip formatter={tip(3)} labelFormatter={(v) => `Recall ${fx(Number(v), 3)}`} />
              <ReferenceLine y={h.base_rate} stroke={COL.other} strokeDasharray="4 4" label={{ value: 'ngẫu nhiên', position: 'insideTopRight', style: { fontSize: 11, fill: '#6B7280' } }} />
              <Line data={prOther} dataKey="y" name={`v5.0 (${SPLIT_LABEL[other]})`} stroke={COL.other} strokeDasharray="5 4" dot={false} strokeWidth={1.5} isAnimationActive={false} />
              <Line data={pr} dataKey="y" name={`v5.0 + NWP (${SPLIT_LABEL[split]})`} stroke={COL.v50} dot={false} strokeWidth={2.5} isAnimationActive={false} />
              <Scatter data={ops} name="4 điểm vận hành" fill="#111827" shape="circle" isAnimationActive={false} />
              <Scatter data={klPt} name="Kiểm lâm ≥ III (mô phỏng)" fill={COL.kl} shape="square" isAnimationActive={false} />
              <Legend verticalAlign="top" align="left" wrapperStyle={{ fontSize: 12, paddingBottom: 4 }} />
            </ComposedChart>
          </ResponsiveContainer>
        </div>
        <p className="pt-1 text-[12px] leading-snug text-[#4B5563]">
          Chấm đen: {sum.operating_points.map((o) => `${opLabel(o.label)} (R ${fp(o[split].R, 0)}, P ${fp(o[split].P, 0)})`).join('; ')}.
          Ô vuông xám: Kiểm lâm mô phỏng cấp ≥ III (R {fp(kl.kl_R, 0)}, P {fp(kl.kl_P, 1)}).
        </p>
      </Card>
      <Card title={<span className="text-[14px]">ROC · {fx(h.roc_v50)} (khí hậu {fx(h.roc_clim)})</span>} bodyClass="flex flex-col !overflow-hidden">
        <div className="min-h-[260px] flex-1">
          <ResponsiveContainer width="100%" height="100%">
            <ComposedChart margin={{ top: 8, right: 12, bottom: 18, left: 0 }}>
              <CartesianGrid stroke="#EEF0F3" />
              <XAxis type="number" dataKey="x" domain={[0, 1]} tick={axisStyle} tickFormatter={(v) => `${Math.round(v * 100)}`} label={{ value: 'Tỷ lệ báo nhầm (%)', position: 'insideBottom', offset: -8, style: axisStyle }} />
              <YAxis type="number" dataKey="y" domain={[0, 1]} tick={axisStyle} tickFormatter={(v) => `${Math.round(v * 100)}`} width={34} />
              <Tooltip formatter={tip(3)} labelFormatter={(v) => `Báo nhầm ${fx(Number(v), 3)}`} />
              <ReferenceLine segment={[{ x: 0, y: 0 }, { x: 1, y: 1 }]} stroke={COL.other} strokeDasharray="4 4" />
              <Line data={rocC} dataKey="y" name={`Khí hậu cháy 2012–2023 (${fx(h.roc_clim)})`} stroke={COL.clim} dot={false} strokeWidth={2} isAnimationActive={false} />
              <Line data={roc} dataKey="y" name={`v5.0 + NWP (${fx(h.roc_v50)})`} stroke={COL.v50} dot={false} strokeWidth={2.5} isAnimationActive={false} />
              <Legend verticalAlign="top" align="left" wrapperStyle={{ fontSize: 12, paddingBottom: 4 }} />
            </ComposedChart>
          </ResponsiveContainer>
        </div>
        <p className="pt-1 text-[12px] leading-snug text-[#4B5563]">
          Chỉ đoán theo "mùa này ô này hay cháy" đã đạt ROC {fx(h.roc_clim)}, nên ROC cao không chứng minh nhiều. PR-AUC của khí hậu là {fx(h.pr_auc_clim)}, của v5.0 là {fx(h.pr_auc_v50)}.
        </p>
      </Card>
      <Card title={<span className="text-[14px]">Hiệu chuẩn · Brier {fx(h.brier_v50, 4)}</span>} bodyClass="flex flex-col !overflow-hidden">
        <div className="min-h-[260px] flex-1">
          <ResponsiveContainer width="100%" height="100%">
            <ComposedChart data={cal} margin={{ top: 8, right: 12, bottom: 18, left: 0 }}>
              <CartesianGrid stroke="#EEF0F3" />
              <XAxis type="number" dataKey="x" domain={[0, calMax]} tick={axisStyle} tickFormatter={(v) => `${Math.round(v * 100)}`} label={{ value: 'Xác suất dự báo (%)', position: 'insideBottom', offset: -8, style: axisStyle }} />
              <YAxis type="number" domain={[0, calMax]} tick={axisStyle} tickFormatter={(v) => `${Math.round(v * 100)}`} width={34} />
              <Tooltip formatter={(val: number, name: string) => (name === 'n' ? fn(val) : fp(val, 2))} labelFormatter={(v) => `Dự báo TB ${fp(Number(v), 2)}`} />
              <ReferenceLine segment={[{ x: 0, y: 0 }, { x: calMax, y: calMax }]} stroke={COL.other} strokeDasharray="4 4" label={{ value: 'hoàn hảo', position: 'insideTopLeft', style: { fontSize: 11, fill: '#6B7280' } }} />
              <Line dataKey="y" name="Tỷ lệ ô có điểm nhiệt trong nhóm" stroke={COL.v50} strokeWidth={2.5} dot={{ r: 4, fill: COL.v50 }} isAnimationActive={false} />
              <Legend verticalAlign="top" align="left" wrapperStyle={{ fontSize: 12, paddingBottom: 4 }} />
            </ComposedChart>
          </ResponsiveContainer>
        </div>
        <p className="pt-1 text-[12px] leading-snug text-[#4B5563]">
          Gom ô-ngày theo xác suất dự báo; điểm càng sát đường chéo thì "xác suất 20 %" càng đúng nghĩa 20 % số ô đó cháy. Hiệu chuẩn khớp trên val 2024.
        </p>
      </Card>
    </div>
  )
}

// ── 3. So với Kiểm lâm ──
function KiemLamView({ sum, split }: { sum: EvalSummary; split: Split }) {
  const rows = sum.kiemlam[split]
  const g3 = rows[0]
  const lv = (l: string) => l.replace('>=', '≥ cấp ').replace(/^V$/, 'cấp V')
  return (
    <div className="grid min-h-0 grid-cols-1 gap-3 lg:h-full lg:grid-cols-[minmax(0,1.2fr)_minmax(0,1fr)]">
      <Card title={<span className="text-[15px]">Cùng lưới, cùng ngày, cùng nhãn, cùng số ô mỗi ngày ({SPLIT_LABEL[split]})</span>}>
        <div className="mb-2 rounded-lg bg-[#F3F4F6] px-3 py-1.5 text-[13px] font-bold text-[#374151]">{sum.notes.kiemlam_sim}</div>
        <table className="w-full text-[14px]">
          <thead>
            <tr className="text-left text-[12.5px] text-[#4B5563]">
              <th className="pb-1 font-semibold">Mức Kiểm lâm</th>
              <th className="pb-1 text-right font-semibold">Ô/ngày</th>
              <th className="pb-1 text-right font-semibold">KL bắt được</th>
              <th className="pb-1 text-right font-semibold">KL đúng</th>
              <th className="pb-1 text-right font-semibold">VNFire bắt được</th>
              <th className="pb-1 text-right font-semibold">VNFire đúng</th>
              <th className="pb-1 text-right font-semibold" title="Số ô/ngày cố định VNFire cần để bắt được bằng Kiểm lâm">VNFire cần</th>
            </tr>
          </thead>
          <tbody className="font-mono-num">
            {rows.map((r) => (
              <tr key={r.level} className="border-t border-[#EEF0F3]">
                <td className="py-1.5 font-sans font-bold">{lv(r.level)}</td>
                <td className="text-right">{fn(r.kl_cells_day)}</td>
                <td className="text-right">{fp(r.kl_R, 1)}</td>
                <td className="text-right">{fp(r.kl_P, 1)}</td>
                <td className="text-right font-extrabold text-[#B91C1C]">{fp(r.v50_R, 1)}</td>
                <td className="text-right">{fp(r.v50_P, 1)}</td>
                <td className="text-right font-bold text-[#047857]">{fn(r.v50_need)} ô</td>
              </tr>
            ))}
          </tbody>
        </table>
        <div className="mt-3 space-y-3">
          {rows.slice(0, 1).map((r) => (
            <div key={r.level} className="grid grid-cols-[110px_minmax(0,1fr)] items-center gap-3">
              <span className="text-[13px] font-bold">{lv(r.level)}</span>
              <div className="space-y-1">
                <HBar label="Kiểm lâm (mô phỏng)" value={r.kl_R} color={COL.kl} text={fp(r.kl_R, 1)} />
                <HBar label="VNFire v5.0 + NWP, cùng số ô" value={r.v50_R} color={COL.v50} text={fp(r.v50_R, 1)} />
              </div>
            </div>
          ))}
        </div>
      </Card>
      <div className="flex min-h-0 flex-col gap-2.5">
        <div className="grid grid-cols-2 gap-2">
          <Big label={`Cùng ${fn(g3.kl_cells_day)} ô/ngày (≥ cấp III)`} value={fp(g3.v50_R, 1)} tone={COL.v50} sub={<>VNFire bắt được, Kiểm lâm {fp(g3.kl_R, 1)}</>} />
          <Big label="Để bắt bằng Kiểm lâm" value={`${fn(g3.v50_need)} ô`} tone={COL.good} sub={<>mỗi ngày, thay vì {fn(g3.kl_cells_day)} ô ({fp(g3.v50_need / g3.kl_cells_day, 0)} diện tích)</>} />
        </div>
        <Note tone="amber" title="Vì sao không so thô với v2.pcccr.vn">{sum.notes.pcccr}</Note>
        <Note title="81,9 % hay 81,3 %?">{sum.notes.recall_750}</Note>
        {split === 'test' && g3.core_v42_R != null && (
          <Note>
            Bản so sánh cũ (<code>reports/v4_2/compare_kiemlam.json</code>) dùng v4.2 lõi, không dự báo thời tiết: {fp(g3.core_v42_R, 1)}, cần {fn(g3.core_v42_need)} ô/ngày.
            Bản đang phục vụ v5.0 + NWP ở trên tốt hơn một chút.
          </Note>
        )}
      </div>
    </div>
  )
}

// ── 4. Vì sao giữ v5.0 ──
const REG_SHOW = ['ĐB sông Hồng', 'ĐBSCL', 'Đông Nam Bộ', 'Bắc Trung Bộ', 'Đông Bắc', 'Tây Bắc', 'Nam Trung Bộ', 'Tây Nguyên']

function WhyView({ sum, split }: { sum: EvalSummary; split: Split }) {
  const rg = sum.region[split]
  const lab = (k: string) => sum.candidates.find((c) => c.key === k)?.label ?? k
  const chart = REG_SHOW.map((r) => ({
    region: `${r} (n=${fn(rg.n_pos[r])})`,
    prob2: (rg.delta.prob2[r] ?? 0) * 100,
    prob3: (rg.delta.prob3[r] ?? 0) * 100,
  }))
  const ps = sum.press.summary.test_2025plus
  const rb = sum.press.random_baseline
  const st = (k: string) => ps[k] as { median: number; top5: number; top10: number }
  const lc = sum.press.link_check
  const pressRows: Array<[string, string, string]> = [
    ['v5.0 + NWP (phục vụ)', 'v50_3', 'v50'],
    [lab('prob3'), 'prob3_3', 'prob3'],
    ['v4.2 + NWP', 'v42_3', 'v42'],
  ]
  return (
    <div className="grid min-h-0 grid-cols-1 gap-3 lg:h-full lg:grid-cols-[minmax(0,1.05fr)_minmax(0,1fr)]">
      <div className="grid min-h-0 grid-rows-[auto_minmax(0,1fr)] gap-2.5">
        <Card title={<span className="text-[14px]">Các ứng viên (trọng số chọn trên val 2024, test chấm một lần)</span>} bodyClass="!overflow-visible">
          <table className="w-full whitespace-nowrap text-[13px] [&_td]:py-1 [&_td+td]:pl-2.5 [&_th+th]:pl-2.5">
            <thead>
              <tr className="text-left text-[12px] text-[#4B5563]">
                <th className="pb-1 font-semibold">Ứng viên</th><th className="pb-1 text-right font-semibold">PR-AUC val</th>
                <th className="pb-1 text-right font-semibold">PR-AUC test</th><th className="pb-1 text-right font-semibold">F1 test</th>
                <th className="pb-1 text-right font-semibold">Ô/ngày</th><th className="pb-1 text-right font-semibold">Top 5 % test</th>
              </tr>
            </thead>
            <tbody className="font-mono-num">
              {sum.candidates.map((c) => (
                <tr key={c.key} className={`border-t border-[#EEF0F3] ${c.key === 'v50' ? 'bg-[#FEF2F2]' : ''}`} title={c.note ?? (c.weights ? `Trọng số (v4.2, v5.0, X6) = ${c.weights.join(' / ')}` : '')}>
                  <td className="font-sans font-semibold" title={c.label}>{SHORT_CAND[c.key] ?? c.label}</td>
                  <td className="text-right">{fx(c.pr_val)}</td><td className="text-right font-bold">{fx(c.pr_test)}</td>
                  <td className="text-right">{fp(c.f1_test, 1)}</td><td className="text-right">{fn(c.cells_day_test)}</td>
                  <td className="text-right">{fp(c.top5_test, 1)}</td>
                </tr>
              ))}
            </tbody>
          </table>
          <p className="pt-1 text-[12px] leading-snug text-[#374151]">
            Bản trộn có X6 tăng PR-AUC test {fx((sum.candidates.find((c) => c.key === 'prob3')?.pr_test ?? 0) - (sum.candidates.find((c) => c.key === 'v50')?.pr_test ?? 0))},
            trong đó khoảng {fx((sum.candidates.find((c) => c.key === 'v50_tb')?.pr_test ?? 0) - (sum.candidates.find((c) => c.key === 'v50')?.pr_test ?? 0))} chỉ là do đồng hạng (dòng 2).
            Phần còn lại phải trả bằng miền Bắc, ĐBSCL và Đông Nam Bộ (biểu đồ bên phải).
          </p>
        </Card>
        <Card title={<span className="text-[14px]">{ps.n} vụ báo chí test: phân vị hạng trung vị (0 % = rủi ro nhất)</span>}>
          <table className="w-full whitespace-nowrap text-[13px] [&_td]:py-[3px] [&_td+td]:pl-2.5 [&_th+th]:pl-2.5">
            <thead>
              <tr className="text-left text-[12px] text-[#4B5563]">
                <th className="pb-1 font-semibold">Mô hình</th><th className="pb-1 text-right font-semibold">Đúng ô</th>
                <th className="pb-1 text-right font-semibold">Tốt nhất 3×3</th><th className="pb-1 text-right font-semibold">3×3 top 5 %</th>
                <th className="pb-1 text-right font-semibold">3×3 top 10 %</th>
              </tr>
            </thead>
            <tbody className="font-mono-num">
              {pressRows.map(([name, k3, k1], i) => (
                <tr key={name} className={`border-t border-[#EEF0F3] ${i === 0 ? 'bg-[#FEF2F2]' : ''}`}>
                  <td className="font-sans font-semibold">{name}</td>
                  <td className="text-right">{fx(st(k1).median, 1)} %</td>
                  <td className="text-right font-bold">{fx(st(k3).median, 1)} %</td>
                  <td className="text-right">{st(k3).top5}/{ps.n}</td><td className="text-right">{st(k3).top10}/{ps.n}</td>
                </tr>
              ))}
              <tr className="border-t border-[#EEF0F3] text-[#4B5563]">
                <td className="font-sans">Xếp ngẫu nhiên (mốc)</td>
                <td className="text-right">{fx(rb.exact_median_pct, 1)} %</td><td className="text-right">{fx(rb.best3x3_median_pct, 1)} %</td>
                <td className="text-right">≈ {fx(rb.best3x3_p_top5 * ps.n, 1)}/{ps.n}</td><td className="text-right">≈ {fx(rb.best3x3_p_top10 * ps.n, 1)}/{ps.n}</td>
              </tr>
            </tbody>
          </table>
          <p className="pt-1 text-[12px] leading-snug text-[#374151]">
            Đúng ô hơn hẳn ngẫu nhiên ({fx(st('v50').median, 1)} % so với {fx(rb.exact_median_pct, 0)} %); tốt nhất 3×3 chỉ ngang ngẫu nhiên: vụ báo chí là điểm yếu của mô hình.
          </p>
          {lc && lc.broken.length > 0 && (
            <p className="mt-1 rounded-lg bg-[#FFFBEB] px-2 py-0.5 text-[11.5px] leading-snug text-[#78350F] ring-1 ring-[#FDE68A]" title={sum.notes.press_links}>
              Nguồn: {lc.origins.manual_seed ?? 0} vụ nhập tay + {lc.origins.catalog ?? 0} catalog, chưa duyệt tay. {lc.broken.length} link không mở được:{' '}
              {lc.broken.map((b) => `${b.province} ${b.fire_date.slice(8, 10)}/${b.fire_date.slice(5, 7)}/${b.fire_date.slice(0, 4)} (${b.http_status ?? 'lỗi mạng'})`).join('; ')}.
              Bỏ {lc.broken.length} vụ này: 3×3 còn {fx(lc.median_v50_3x3_link_ok ?? 0, 1)} % / {lc.n_link_ok} vụ, vẫn ngang ngẫu nhiên {fx(lc.random_best3x3_median_pct, 1)} %.
            </p>
          )}
        </Card>
      </div>
      <Card title={<span className="text-[14px]">Thay đổi top 5 % theo vùng so với v5.0 ({SPLIT_LABEL[split]}, điểm %)</span>} bodyClass="flex flex-col !overflow-hidden">
        <div className="min-h-[300px] flex-1">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={chart} layout="vertical" margin={{ top: 4, right: 16, bottom: 4, left: 8 }}>
              <CartesianGrid stroke="#EEF0F3" horizontal={false} />
              <XAxis type="number" tick={axisStyle} domain={['dataMin - 1', 'dataMax + 1']} tickFormatter={(v) => `${Math.round(v)}`} />
              <YAxis type="category" dataKey="region" width={150} tick={{ fontSize: 12.5, fill: '#111827' }} />
              <Tooltip formatter={(v: number) => `${v > 0 ? '+' : ''}${fx(v, 1)} điểm`} />
              <ReferenceLine x={0} stroke="#111827" />
              <ReferenceLine x={-2} stroke="#B91C1C" strokeDasharray="4 3" label={{ value: '−2 điểm (tiêu chí)', position: 'top', style: { fontSize: 11, fill: '#B91C1C' } }} />
              <RBar dataKey="prob2" name={lab('prob2')} fill="#F59E0B" isAnimationActive={false}>
                {chart.map((d) => <Cell key={d.region} fill={d.prob2 < -2 ? '#D97706' : '#FCD34D'} />)}
              </RBar>
              <RBar dataKey="prob3" name={lab('prob3')} fill="#7C3AED" isAnimationActive={false}>
                {chart.map((d) => <Cell key={d.region} fill={d.prob3 < -2 ? '#6D28D9' : '#C4B5FD'} />)}
              </RBar>
              <Legend wrapperStyle={{ fontSize: 12.5 }} />
            </BarChart>
          </ResponsiveContainer>
        </div>
        <p className="pt-1 text-[12.5px] leading-snug text-[#374151]">
          Màu đậm = tụt quá 2 điểm, trượt tiêu chí đã chốt từ v6. Phá đồng hạng (không đổi cảnh báo) gần như không đổi các vùng.
          Vì vậy giữ nguyên v5.0 + NWP làm mô hình cuối.
        </p>
      </Card>
    </div>
  )
}

// ── 5. Chấm có dung sai ──
function TolView({ sum, split }: { sum: EvalSummary; split: Split }) {
  const t = sum.tolerant[split]
  const r = t.rows
  const e = t.events
  return (
    <div className="grid min-h-0 grid-cols-1 gap-3 lg:h-full lg:grid-cols-[minmax(0,1.1fr)_minmax(0,1fr)]">
      <Card title={<span className="text-[15px]">Bao nhiêu % cảnh báo rơi gần một ô điểm nhiệt rừng? ({SPLIT_LABEL[split]})</span>}>
        <div className="space-y-4 pt-1">
          <HBar label={`VNFire v5.0, ngưỡng Max F1 (${fn(r.v50_f1.alerts_day)} ô/ngày)`} value={r.v50_f1.b_P_alert_tol} color={COL.v50} text={fp(r.v50_f1.b_P_alert_tol, 1)} />
          <HBar label={`Lặp lại ô cháy hôm qua (${fn(r.persistence.alerts_day)} ô/ngày)`} value={r.persistence.b_P_alert_tol} color="#F59E0B" text={fp(r.persistence.b_P_alert_tol, 1)} />
          <HBar label={`Chọn ngẫu nhiên (${fn(r.random52.alerts_day)} ô/ngày)`} value={r.random52.b_P_alert_tol} color={COL.kl} text={fp(r.random52.b_P_alert_tol, 1)} />
        </div>
        <div className="mt-4">
          <div className="mb-1 text-[13.5px] font-bold">Chuẩn gốc (đúng ô 0,1°, đúng ngày) — vẫn là số chính</div>
          <table className="w-full text-[13.5px]">
            <thead><tr className="text-left text-[12px] text-[#4B5563]"><th className="pb-1 font-semibold">Bộ cảnh báo</th><th className="pb-1 text-right font-semibold">Precision</th><th className="pb-1 text-right font-semibold">Recall</th><th className="pb-1 text-right font-semibold">F1</th></tr></thead>
            <tbody className="font-mono-num">
              {([['VNFire v5.0, Max F1', r.v50_f1], ['Lặp lại ô cháy hôm qua', r.persistence], ['Chọn ngẫu nhiên', r.random52]] as Array<[string, typeof r.v50_f1]>).map(([n, x]) => (
                <tr key={n} className="border-t border-[#EEF0F3]"><td className="py-1.5 font-sans font-semibold">{n}</td><td className="text-right">{fp(x.a_P_celld, 1)}</td><td className="text-right">{fp(x.a_R_celld, 1)}</td><td className="text-right font-bold">{fp(x.a_F1, 1)}</td></tr>
              ))}
            </tbody>
          </table>
        </div>
      </Card>
      <div className="flex min-h-0 flex-col gap-2.5">
        <Note tone="blue" title="Định nghĩa (chốt trước khi chấm, chỉ dùng nhãn)">{sum.notes.tolerant}</Note>
        <Note tone="amber" title='Vì sao KHÔNG dùng "recall theo vụ"'>
          {fn(e.n_pos_celldays)} ô-ngày cháy gộp thành {fn(e.n_events)} vụ, {fp(e.share_single_cellday, 0)} vụ chỉ có 1 ô-ngày. Với dung sai 3×3 ô × 3 ngày,
          chọn ngẫu nhiên {fn(r.random52.alerts_day)} ô/ngày đã "bắt" {fp(r.random52.b_R_event_tol, 0)} số vụ, còn VNFire ở ngưỡng Max F1 là {fp(r.v50_f1.b_R_event_tol, 0)}
          (VNFire dồn cảnh báo vào các cụm cháy). Recall theo vụ vì vậy không phân biệt được mô hình tốt hay kém, nên không đưa ra làm bằng chứng.
        </Note>
        <Note>
          Đọc đúng: {fp(r.v50_f1.b_P_alert_tol, 0)} cảnh báo của VNFire nằm trong khoảng 1 ô / 1 ngày quanh một điểm cháy rừng VIIRS thật, so với {fp(r.random52.b_P_alert_tol, 0)} nếu chọn ngẫu nhiên
          và {fp(r.persistence.b_P_alert_tol, 0)} nếu chỉ lặp lại ô cháy hôm qua. Ở chuẩn gốc, F1 của VNFire là {fp(r.v50_f1.a_F1, 1)} so với {fp(r.persistence.a_F1, 1)} của cách lặp lại.
        </Note>
      </div>
    </div>
  )
}
