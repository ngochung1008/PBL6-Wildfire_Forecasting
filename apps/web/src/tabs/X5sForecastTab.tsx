import React, { useEffect, useMemo, useRef, useState } from 'react'
import L from 'leaflet'
import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceArea,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import {
  AlertTriangle,
  BrainCircuit,
  CalendarDays,
  CheckCircle2,
  Crosshair,
  Flame,
  Info,
  Layers,
  MapPin,
  Network,
  Radar,
  Target,
  Trees,
} from 'lucide-react'
import {
  X5S_OVERLAY,
  X5S_PROB_BINS,
  X5S_REGIONS,
  api,
  fmtPct,
  x5sProbColor,
} from '../lib/api'
import type {
  X5sCell,
  X5sCellHistory,
  X5sDailyResponse,
  X5sMeta,
  X5sOperatingPoint,
  X5sPeriodCode,
  X5sPrRow,
  X5sWindow,
} from '../types/api'

interface X5sForecastTabProps {
  meta: X5sMeta | null
  data: X5sDailyResponse | null
  loading: boolean
  error: string | null
  op: X5sOperatingPoint
  onOpChange: (op: X5sOperatingPoint) => void
  onPickDate: (date: string) => void
}

const WINDOWS: X5sWindow[] = ['24h', '48h', '72h']
const WINDOW_LABEL: Record<X5sWindow, string> = { '24h': '24 giờ', '48h': '48 giờ', '72h': '72 giờ' }

const PERIOD_STYLE: Record<X5sPeriodCode, { box: string; icon: React.ComponentType<{ className?: string }> }> = {
  out_of_sample: { box: 'border-emerald-200 bg-emerald-50/70 text-emerald-950', icon: CheckCircle2 },
  tune: { box: 'border-amber-200 bg-amber-50/70 text-amber-950', icon: Info },
  in_train: { box: 'border-slate-200 bg-slate-50 text-slate-800', icon: AlertTriangle },
}

const CARD = 'rounded-2xl border border-[#E2E6DF] bg-white shadow-[0_1px_3px_rgba(22,48,38,0.06)]'

function fmtNum(v: number | null | undefined, digits = 1, unit = ''): string {
  if (v === null || v === undefined || Number.isNaN(v)) return '—'
  return `${v.toFixed(digits)}${unit}`
}

// ----------------------------------------------------------------------------- bảng PR-AUC (in đậm giá trị tốt nhất mỗi dòng)
const VersionTable: React.FC<{ rows: X5sPrRow[] }> = ({ rows }) => {
  if (!rows.length) return null
  return (
    <div className="overflow-x-auto">
      <table className="w-full text-[13px]">
        <thead>
          <tr className="border-b border-[#E2E6DF] text-left text-slate-500">
            <th className="py-1.5 pr-3 font-semibold">Khung</th>
            {rows.map((r) => (
              <th key={r.model} className="py-1.5 pr-3 font-semibold" title={r.desc}>
                {r.model}
              </th>
            ))}
          </tr>
        </thead>
        <tbody>
          {WINDOWS.map((w) => {
            const best = Math.max(...rows.map((r) => r[w]))
            return (
              <tr key={w} className="border-b border-[#F0F2EE] last:border-0">
                <td className="py-1.5 pr-3 font-semibold text-slate-600">{w}</td>
                {rows.map((r) => (
                  <td
                    key={r.model}
                    className={`font-mono-num py-1.5 pr-3 ${r[w] === best ? 'font-extrabold text-[#163026]' : 'text-slate-600'}`}
                  >
                    {r[w].toFixed(3)}
                  </td>
                ))}
              </tr>
            )
          })}
        </tbody>
      </table>
    </div>
  )
}

// ----------------------------------------------------------------------------- biểu đồ nhỏ 14 ngày (mỗi biểu đồ 1 đại lượng, 1 trục)
interface MiniChartProps {
  history: X5sCellHistory
  field: 'fwi' | 'rh_min'
  title: string
  unit: string
}

const MiniChart: React.FC<MiniChartProps> = ({ history, field, title, unit }) => {
  const rows = history.series.map((s) => ({ ...s, day: s.date.slice(5) }))
  const targets = rows.filter((r) => r.is_target)
  const renderDot = (props: { cx?: number; cy?: number; payload?: { fire: boolean | null }; index?: number }) => {
    const { cx, cy, payload, index } = props
    if (cx === undefined || cy === undefined || !payload?.fire) return <g key={`n-${index}`} />
    return (
      <circle key={`f-${index}`} cx={cx} cy={cy} r={4.5} fill={X5S_OVERLAY.observed} stroke="#ffffff" strokeWidth={2} />
    )
  }
  return (
    <div>
      <div className="mb-1 flex items-center justify-between text-[12.5px]">
        <span className="font-semibold text-slate-700">{title}</span>
        <span className="text-slate-500">{unit}</span>
      </div>
      <div className="h-[92px] w-full">
        <ResponsiveContainer width="100%" height="100%">
          <LineChart data={rows} margin={{ top: 6, right: 18, bottom: 0, left: -18 }}>
            <CartesianGrid stroke="#EEF1EC" vertical={false} />
            {targets.length > 0 && (
              <ReferenceArea
                x1={targets[0].day}
                x2={targets[targets.length - 1].day}
                fill="#E2E6DF"
                fillOpacity={0.55}
                ifOverflow="extendDomain"
              />
            )}
            <XAxis dataKey="day" tick={{ fontSize: 10, fill: '#64748b' }} interval={3} tickLine={false} axisLine={false} />
            <YAxis tick={{ fontSize: 10, fill: '#64748b' }} tickLine={false} axisLine={false} width={44} />
            <Tooltip
              formatter={(v: number) => [`${Number(v).toFixed(1)} ${unit}`, title]}
              labelFormatter={(l: string, p) => {
                const row = p?.[0]?.payload as { fire?: boolean | null; is_target?: boolean } | undefined
                const fire = row?.fire === null ? 'chưa có nhãn' : row?.fire ? 'có cháy' : 'không cháy'
                return `${l}${row?.is_target ? ' (ngày đích)' : ''} · ${fire}`
              }}
              contentStyle={{ fontSize: 12, borderRadius: 10, borderColor: '#E2E6DF' }}
            />
            <Line
              type="monotone"
              dataKey={field}
              stroke="#257de0"
              strokeWidth={2}
              dot={renderDot}
              activeDot={{ r: 5, stroke: '#ffffff', strokeWidth: 2 }}
              isAnimationActive={false}
              connectNulls
            />
          </LineChart>
        </ResponsiveContainer>
      </div>
    </div>
  )
}

// ----------------------------------------------------------------------------- tab chính
export const X5sForecastTab: React.FC<X5sForecastTabProps> = ({
  meta,
  data,
  loading,
  error,
  op,
  onOpChange,
  onPickDate,
}) => {
  const [win, setWin] = useState<X5sWindow>('24h')
  const [region, setRegion] = useState<string>('Tất cả vùng')
  const [layers, setLayers] = useState({ tierA: true, tierB: true, observed: true })
  const [selectedId, setSelectedId] = useState<string | null>(null)
  const [history, setHistory] = useState<X5sCellHistory | null>(null)
  const [historyError, setHistoryError] = useState<string | null>(null)

  const mapRef = useRef<HTMLDivElement | null>(null)
  const mapObj = useRef<L.Map | null>(null)
  const cellLayer = useRef<L.LayerGroup | null>(null)
  const overlayLayer = useRef<L.LayerGroup | null>(null)
  const renderer = useRef<L.Canvas | null>(null)

  const cells = data?.cells ?? []
  const summary = data?.windows[win]

  const shownCells = useMemo(
    () => (region === 'Tất cả vùng' ? cells : cells.filter((c) => c.region === region)),
    [cells, region],
  )

  const topCells = useMemo(
    () => [...shownCells].sort((a, b) => b.p[win] - a.p[win]).slice(0, 15),
    [shownCells, win],
  )

  const selected: X5sCell | null = useMemo(() => {
    if (!cells.length) return null
    return cells.find((c) => c.grid_id === selectedId) ?? topCells[0] ?? cells[0]
  }, [cells, selectedId, topCells])

  // bản đồ Leaflet (vẽ bằng canvas cho 2.793 ô)
  useEffect(() => {
    if (!mapRef.current || mapObj.current) return
    const map = L.map(mapRef.current, { center: [16.1, 106.4], zoom: 6, minZoom: 5, maxZoom: 13, preferCanvas: true })
    L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Topo_Map/MapServer/tile/{z}/{y}/{x}', {
      attribution: 'Tiles &copy; Esri | X5s lưới 0,1°',
      maxZoom: 18,
    }).addTo(map)
    const hs = L.divIcon({ className: '', html: '<div class="sovereignty-label">Quần đảo Hoàng Sa (Việt Nam)</div>', iconSize: [200, 26], iconAnchor: [100, 13] })
    const ts = L.divIcon({ className: '', html: '<div class="sovereignty-label">Quần đảo Trường Sa (Việt Nam)</div>', iconSize: [205, 26], iconAnchor: [102, 13] })
    L.marker([16.5, 112.0], { icon: hs, interactive: false }).addTo(map)
    L.marker([10.5, 114.4], { icon: ts, interactive: false }).addTo(map)
    renderer.current = L.canvas({ padding: 0.5 })
    cellLayer.current = L.layerGroup().addTo(map)
    overlayLayer.current = L.layerGroup().addTo(map)
    mapObj.current = map
    const timer = window.setTimeout(() => {
      map.invalidateSize()
      map.fitBounds([[8.4, 102.1], [23.4, 109.6]], { padding: [12, 12] })
    }, 150)
    const onResize = () => map.invalidateSize()
    window.addEventListener('resize', onResize)
    // khung bản đồ cao theo khung chi tiết bên phải -> báo Leaflet mỗi khi kích thước đổi
    const ro = new ResizeObserver(() => map.invalidateSize())
    ro.observe(mapRef.current)
    return () => {
      window.clearTimeout(timer)
      window.removeEventListener('resize', onResize)
      ro.disconnect()
      map.remove()
      mapObj.current = null
      cellLayer.current = null
      overlayLayer.current = null
    }
  }, [])

  // vẽ lại ô và lớp phủ
  useEffect(() => {
    const base = cellLayer.current
    const over = overlayLayer.current
    const rend = renderer.current
    if (!base || !over || !rend) return
    base.clearLayers()
    over.clearLayers()
    const half = 0.05
    for (const c of shownCells) {
      const p = c.p[win]
      const fill = x5sProbColor(p)
      const isSel = selected?.grid_id === c.grid_id
      const inA = layers.tierA && c.alert_A[win]
      const inB = layers.tierB && c.zone_B[win]
      const rect = L.rectangle(
        [
          [c.lat - half, c.lon - half],
          [c.lat + half, c.lon + half],
        ],
        {
          renderer: rend,
          stroke: isSel || inA || inB,
          color: isSel ? '#000000' : inA ? X5S_OVERLAY.tierA : X5S_OVERLAY.tierB,
          weight: isSel ? 2.6 : inA ? 1.6 : 1.4,
          dashArray: !isSel && !inA && inB ? '4 3' : undefined,
          fill: true,
          fillColor: fill ?? '#ffffff',
          fillOpacity: fill ? 0.78 : 0.0,
        },
      )
      const obs = c.observed[win]
      rect.bindTooltip(
        `<div style="font-family:'Be Vietnam Pro',sans-serif;font-size:13px;line-height:1.5">
          <div style="font-weight:700;color:#163026">${c.province} <span style="font-family:'JetBrains Mono',monospace;color:#64748b">(${c.grid_id})</span></div>
          <div style="color:#1A241F">Xác suất cháy ${WINDOW_LABEL[win]}: <b>${(p * 100).toFixed(1)}%</b></div>
          <div style="color:#475569;font-size:12.5px">${c.alert_A[win] ? 'Tầng A · ' : ''}${c.zone_B[win] ? 'Vùng tầng B · ' : ''}${obs === null ? 'chưa có nhãn' : obs ? 'có cháy thật' : 'không cháy'}</div>
        </div>`,
        { sticky: true, direction: 'top' },
      )
      rect.on('click', () => setSelectedId(c.grid_id))
      rect.addTo(base)
      if (layers.observed && obs) {
        L.circleMarker([c.lat, c.lon], {
          renderer: rend,
          radius: 3.6,
          color: '#ffffff',
          weight: 1.5,
          fillColor: X5S_OVERLAY.observed,
          fillOpacity: 1,
          interactive: false,
        }).addTo(over)
      }
    }
  }, [shownCells, win, layers, selected?.grid_id])

  // chuỗi 14 ngày của ô đang chọn
  useEffect(() => {
    if (!selected || !data) return
    let cancelled = false
    setHistoryError(null)
    api
      .getX5sCell(selected.grid_id, data.issue_date)
      .then((h) => {
        if (!cancelled) setHistory(h)
      })
      .catch((err) => {
        if (!cancelled) setHistoryError(err instanceof Error ? err.message : 'Không tải được chuỗi thời tiết.')
      })
    return () => {
      cancelled = true
    }
  }, [selected?.grid_id, data?.issue_date])

  const focusCell = (c: X5sCell) => {
    setSelectedId(c.grid_id)
    mapObj.current?.setView([c.lat, c.lon], Math.max(mapObj.current.getZoom(), 8), { animate: true })
  }

  if (error && !data) {
    return (
      <div className={`${CARD} p-6`}>
        <div className="flex items-start gap-3">
          <AlertTriangle className="mt-0.5 h-5 w-5 shrink-0 text-[#C2410C]" />
          <div>
            <h2 className="text-base font-bold text-[#163026]">Chưa chạy được X5s trên máy chủ</h2>
            <p className="mt-1 text-sm leading-relaxed text-slate-600">{error}</p>
            <p className="mt-2 text-[13px] text-slate-500">
              X5s cần khối dữ liệu 0,1° (≈ 10 GB) và gói mô hình <code>models_x5s</code> từ gói <code>shared2</code>; xem README, mục 1.4.
            </p>
          </div>
        </div>
      </div>
    )
  }

  const period = data?.period
  const PeriodIcon = period ? PERIOD_STYLE[period.code].icon : Info
  const selWin = selected ? selected.p[win] : 0

  return (
    <div className="space-y-5">
      {/* giai đoạn dữ liệu + ngày mẫu */}
      <div className="grid grid-cols-1 gap-4 xl:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
        <div className={`flex items-start gap-3 rounded-2xl border px-4 py-3.5 ${period ? PERIOD_STYLE[period.code].box : 'border-[#E2E6DF] bg-white'}`}>
          <PeriodIcon className="mt-0.5 h-5 w-5 shrink-0" />
          <div className="min-w-0 text-[13px] leading-relaxed">
            <div className="text-sm font-bold">
              {period ? period.label : 'Đang tải…'}
              {data && <span className="font-mono-num ml-2 font-semibold opacity-80">· bản tin {data.issue_date}</span>}
            </div>
            {period && <p className="mt-0.5 opacity-90">{period.note}</p>}
            <p className="mt-0.5 opacity-75">{meta?.forecast_source ?? data?.forecast_source}</p>
          </div>
        </div>
        <div className={`${CARD} px-4 py-3.5`}>
          <div className="mb-2 flex items-center gap-2 text-[13px] font-bold text-[#163026]">
            <CalendarDays className="h-4 w-4 text-[#D97706]" />
            Ngày nhiều cháy (bấm để xem)
          </div>
          <div className="flex flex-wrap gap-2">
            {(meta?.sample_dates ?? []).map((s) => (
              <button
                key={s.date}
                type="button"
                onClick={() => onPickDate(s.date)}
                className={`rounded-lg border px-2.5 py-1 text-[12.5px] font-semibold transition-colors ${
                  data?.issue_date === s.date
                    ? 'border-[#163026] bg-[#163026] text-white'
                    : 'border-[#E2E6DF] bg-[#F5F6F2] text-slate-700 hover:bg-[#E7EBE3]'
                }`}
                title={`${s.fire_cells_next_day} ô cháy ngày hôm sau`}
              >
                <span className="font-mono-num">{s.date}</span>
                <span className="ml-1.5 opacity-70">{s.period === 'out_of_sample' ? 'ngoài mẫu' : 'trong mẫu'}</span>
              </button>
            ))}
          </div>
        </div>
      </div>

      {/* bộ lọc: khung, ngưỡng, vùng, lớp */}
      <div className={`${CARD} flex flex-wrap items-center justify-between gap-3 px-5 py-3`}>
        <div className="flex flex-wrap items-center gap-3">
          <div className="inline-flex items-center rounded-xl border border-[#E2E6DF] bg-[#F5F6F2] p-1">
            {WINDOWS.map((w) => (
              <button
                key={w}
                type="button"
                onClick={() => setWin(w)}
                className={`rounded-lg px-3 py-1.5 text-[13px] font-semibold ${win === w ? 'bg-[#163026] text-white' : 'text-slate-700 hover:text-[#163026]'}`}
              >
                Cháy trong {WINDOW_LABEL[w]}
              </button>
            ))}
          </div>
          <div className="inline-flex items-center rounded-xl border border-[#E2E6DF] bg-[#F5F6F2] p-1" title="Ngưỡng của tầng A">
            {(
              [
                ['fp_v5', 'Ngưỡng vận hành'],
                ['f1', 'Ngưỡng F1'],
              ] as Array<[X5sOperatingPoint, string]>
            ).map(([k, label]) => (
              <button
                key={k}
                type="button"
                onClick={() => onOpChange(k)}
                className={`rounded-lg px-3 py-1.5 text-[13px] font-semibold ${op === k ? 'bg-[#D97706] text-white' : 'text-slate-700 hover:text-[#163026]'}`}
              >
                {label}
              </button>
            ))}
          </div>
          <select
            value={region}
            onChange={(e) => setRegion(e.target.value)}
            className="rounded-xl border border-[#E2E6DF] bg-[#F5F6F2] px-3 py-1.5 text-sm font-semibold text-[#163026] outline-none"
          >
            {X5S_REGIONS.map((r) => (
              <option key={r} value={r}>
                {r}
              </option>
            ))}
          </select>
        </div>
        <div className="flex flex-wrap items-center gap-2 text-[13px]">
          <Layers className="h-4 w-4 text-slate-500" />
          {(
            [
              ['tierA', 'Tầng A'],
              ['tierB', 'Tầng B'],
              ['observed', 'Cháy thật'],
            ] as Array<[keyof typeof layers, string]>
          ).map(([k, label]) => (
            <label key={k} className="inline-flex cursor-pointer items-center gap-1.5 font-semibold text-slate-700">
              <input
                type="checkbox"
                checked={layers[k]}
                onChange={() => setLayers((s) => ({ ...s, [k]: !s[k] }))}
                className="accent-[#163026]"
              />
              {label}
            </label>
          ))}
        </div>
      </div>

      {/* 4 thẻ số liệu của khung đang xem */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <div className={`${CARD} px-5 py-4`}>
          <div className="flex items-center gap-2 text-[13px] font-semibold text-slate-500">
            <Flame className="h-4 w-4 text-[#C2410C]" /> Tầng A · ô nóng
          </div>
          <div className="font-mono-num mt-1 text-3xl font-extrabold text-[#163026]">{loading || !summary ? '—' : summary.alerts_A}</div>
          <div className="mt-1 text-[12.5px] text-slate-500">
            ô vượt ngưỡng {summary ? `${summary.threshold_on === 'p_cal' ? 'F1' : 'vận hành'} ${(summary.threshold * 100).toFixed(1)}%` : ''}
          </div>
        </div>
        <div className={`${CARD} px-5 py-4`}>
          <div className="flex items-center gap-2 text-[13px] font-semibold text-slate-500">
            <Radar className="h-4 w-4 text-[#257de0]" /> Tầng B · vùng cháy mới
          </div>
          <div className="font-mono-num mt-1 text-3xl font-extrabold text-[#163026]">{loading || !summary ? '—' : summary.zones_B}</div>
          <div className="mt-1 text-[12.5px] text-slate-500">
            vùng 3×3 ({summary?.cells_in_zones_B ?? '—'} ô) trên ô chưa cháy 7 ngày qua
          </div>
        </div>
        <div className={`${CARD} px-5 py-4`}>
          <div className="flex items-center gap-2 text-[13px] font-semibold text-slate-500">
            <Target className="h-4 w-4 text-[#00b894]" /> Cháy thật trong khung
          </div>
          <div className="font-mono-num mt-1 text-3xl font-extrabold text-[#163026]">
            {loading || !summary ? '—' : summary.observed_available ? summary.observed_fire_cells : 'n/a'}
          </div>
          <div className="mt-1 text-[12.5px] text-slate-500">
            {summary?.observed_available
              ? `ô cháy (nhãn LU), trong đó ${summary.observed_new_fire_cells} ô cháy mới`
              : 'chưa có nhãn cho các ngày đích'}
          </div>
        </div>
        <div className={`${CARD} px-5 py-4`}>
          <div className="flex items-center gap-2 text-[13px] font-semibold text-slate-500">
            <Crosshair className="h-4 w-4 text-[#163026]" /> Đối chứng ngày này
          </div>
          {summary?.observed_available ? (
            <>
              <div className="font-mono-num mt-1 text-3xl font-extrabold text-[#163026]">
                {summary.hits_warned}/{summary.observed_fire_cells}
              </div>
              <div className="mt-1 text-[12.5px] text-slate-500">
                ô cháy nằm trong tầng A hoặc B · precision tầng A {fmtPct(summary.precision_A, 0)} · cháy mới trúng tầng B {summary.hits_new_in_zones_B}/
                {summary.observed_new_fire_cells}
              </div>
            </>
          ) : (
            <div className="mt-2 text-[13px] text-slate-500">Không có nhãn để đối chứng.</div>
          )}
        </div>
      </div>

      {/* bản đồ + chi tiết ô */}
      <div className="grid grid-cols-1 gap-5 xl:grid-cols-[minmax(0,1fr)_420px]">
        <div className={`${CARD} flex flex-col overflow-hidden`}>
          <div className="relative min-h-[640px] w-full flex-1">
            <div ref={mapRef} className="h-full w-full" />
            {loading && (
              <div className="pointer-events-none absolute inset-x-0 top-0 z-[450] bg-white/70 px-4 py-2 text-center text-[13px] font-semibold text-[#163026]">
                Đang chấm X5s cho 2.793 ô… (lần đầu mỗi ngày mất khoảng 5–10 giây)
              </div>
            )}
            <div className="pointer-events-auto absolute bottom-4 left-4 z-[400] max-w-[340px] rounded-xl border border-[#E2E6DF] bg-white/95 px-4 py-3 shadow-md">
              <div className="mb-1.5 text-xs font-bold uppercase tracking-wider text-slate-500">
                Xác suất cháy trong {WINDOW_LABEL[win]}
              </div>
              <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-[12.5px] font-semibold text-[#1A241F]">
                {[...X5S_PROB_BINS].reverse().map((b) => (
                  <span key={b.label} className="inline-flex items-center gap-1.5">
                    <span className="h-3 w-3 rounded-sm" style={{ backgroundColor: b.hex }} />
                    {b.label}
                  </span>
                ))}
              </div>
              <div className="mt-2 flex flex-wrap items-center gap-x-3 gap-y-1 text-[12.5px] font-semibold text-[#1A241F]">
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-3 w-3 rounded-sm border-2" style={{ borderColor: X5S_OVERLAY.tierA }} /> Tầng A
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-3 w-3 rounded-sm border-2 border-dashed" style={{ borderColor: X5S_OVERLAY.tierB }} /> Vùng tầng B
                </span>
                <span className="inline-flex items-center gap-1.5">
                  <span className="h-2.5 w-2.5 rounded-full ring-2 ring-white" style={{ backgroundColor: X5S_OVERLAY.observed }} /> Cháy thật
                </span>
              </div>
            </div>
          </div>
        </div>

        <div className={`${CARD} flex flex-col p-5`}>
          {selected ? (
            <div className="space-y-4">
              <div className="border-b border-[#E2E6DF] pb-3">
                <div className="flex flex-wrap items-center gap-2">
                  {selected.alert_A[win] && (
                    <span className="inline-flex items-center gap-1 rounded-full border border-[#163026]/30 bg-[#163026] px-2.5 py-0.5 text-[12.5px] font-bold text-white">
                      <Flame className="h-3.5 w-3.5" /> Tầng A
                    </span>
                  )}
                  {selected.zone_B[win] && (
                    <span className="inline-flex items-center gap-1 rounded-full border border-blue-200 bg-blue-50 px-2.5 py-0.5 text-[12.5px] font-bold text-[#1b64be]">
                      <Radar className="h-3.5 w-3.5" /> Vùng tầng B
                    </span>
                  )}
                  {selected.recent_fire && (
                    <span className="rounded-full border border-amber-200 bg-amber-50 px-2.5 py-0.5 text-[12.5px] font-bold text-[#B45309]">
                      Có cháy gần đây (7 ngày)
                    </span>
                  )}
                  <span className="font-mono-num rounded-lg bg-[#F5F6F2] px-2 py-0.5 text-[12.5px] font-bold text-slate-600">
                    hạng 24h #{selected.rank_24h}
                  </span>
                </div>
                <h2 className="mt-2 text-lg font-bold text-[#163026]">{selected.province}</h2>
                <div className="text-[13px] text-slate-600">
                  {selected.region} · <span className="font-mono-num">{selected.grid_id}</span> ({selected.lat.toFixed(2)}°N,{' '}
                  {selected.lon.toFixed(2)}°E) · rừng {fmtPct(selected.forest_ratio, 0)}
                </div>
              </div>

              {/* xác suất 3 khung */}
              <div className="grid grid-cols-3 gap-2">
                {WINDOWS.map((w) => {
                  const obs = selected.observed[w]
                  return (
                    <button
                      key={w}
                      type="button"
                      onClick={() => setWin(w)}
                      className={`rounded-xl border px-2.5 py-2 text-center ${win === w ? 'border-[#D97706] bg-amber-50/70' : 'border-[#E2E6DF] bg-[#F9FAF7]'}`}
                    >
                      <div className="text-xs font-semibold text-slate-500">{WINDOW_LABEL[w]}</div>
                      <div className="font-mono-num text-lg font-extrabold text-[#163026]">{fmtPct(selected.p[w], 1)}</div>
                      <div className="text-[11.5px] font-medium text-slate-500">
                        {obs === null ? 'chưa có nhãn' : obs ? '● có cháy thật' : 'không cháy'}
                      </div>
                    </button>
                  )
                })}
              </div>

              {/* 3 họ mô hình */}
              <div className="rounded-xl border border-[#E2E6DF] bg-[#F9FAF7] p-3.5">
                <div className="mb-2 text-[12.5px] font-bold uppercase tracking-wider text-slate-600">
                  Ba họ mô hình ({WINDOW_LABEL[win]}, trước khi trộn và hiệu chỉnh)
                </div>
                {(
                  [
                    ['LightGBM (6)', selected.p_lgb[win], Trees],
                    ['CNN (9)', selected.p_cnn[win], BrainCircuit],
                    ['GNN (3)', selected.p_gnn[win], Network],
                  ] as Array<[string, number, React.ComponentType<{ className?: string }>]>
                ).map(([label, v, Icon]) => (
                  <div key={label} className="mb-1.5 last:mb-0">
                    <div className="mb-0.5 flex items-center justify-between text-[13px]">
                      <span className="inline-flex items-center gap-1.5 font-medium text-slate-700">
                        <Icon className="h-4 w-4 text-slate-500" />
                        {label}
                      </span>
                      <span className="font-mono-num font-bold text-[#163026]">{fmtPct(v, 1)}</span>
                    </div>
                    <div className="h-1.5 w-full overflow-hidden rounded-full bg-[#E2E6DF]">
                      <div className="h-full rounded-full bg-[#ee7a3c]" style={{ width: `${Math.max(2, v * 100)}%` }} />
                    </div>
                  </div>
                ))}
                <div className="mt-2 text-[12px] text-slate-500">
                  Sau trộn và hiệu chỉnh: <b className="font-mono-num text-[#163026]">{fmtPct(selWin, 1)}</b>
                </div>
              </div>

              {/* thời tiết ngày phát tin */}
              <div className="grid grid-cols-3 gap-2 text-center">
                {[
                  ['FWI', fmtNum(selected.weather.fwi, 1)],
                  ['FFMC', fmtNum(selected.weather.ffmc, 1)],
                  ['Ẩm thấp nhất', fmtNum(selected.weather.rh_min, 0, '%')],
                  ['VPD 13h', fmtNum(selected.weather.vpd13, 2, ' kPa')],
                  ['Nhiệt cao nhất', fmtNum(selected.weather.t_max, 1, '°C')],
                  ['Gió mạnh nhất', fmtNum(selected.weather.wind_max, 1, ' m/s')],
                  ['Mưa 3 ngày', fmtNum(selected.weather.rain_3d, 1, ' mm')],
                  ['Ngày khô liên tiếp', fmtNum(selected.weather.dry_days, 0)],
                  ['Ngày từ lần cháy cuối', fmtNum(selected.weather.days_since_ff, 0)],
                ].map(([k, v]) => (
                  <div key={k} className="rounded-lg border border-[#E2E6DF] bg-white px-2 py-1.5">
                    <div className="text-[11.5px] font-medium text-slate-500">{k}</div>
                    <div className="font-mono-num text-[13px] font-bold text-[#163026]">{v}</div>
                  </div>
                ))}
              </div>

              {/* chuỗi 14 ngày */}
              <div className="space-y-2 rounded-xl border border-[#E2E6DF] p-3">
                <div className="flex items-center justify-between text-[12.5px]">
                  <span className="font-bold uppercase tracking-wider text-slate-600">14 ngày qua + 3 ngày đích</span>
                  <span className="inline-flex items-center gap-1 text-slate-500">
                    <span className="h-2.5 w-2.5 rounded-full" style={{ backgroundColor: X5S_OVERLAY.observed }} /> ngày có cháy
                  </span>
                </div>
                {historyError && <div className="text-[12.5px] text-[#B91C1C]">{historyError}</div>}
                {history && history.grid_id === selected.grid_id ? (
                  <>
                    <MiniChart history={history} field="fwi" title="Chỉ số thời tiết cháy FWI" unit="" />
                    <MiniChart history={history} field="rh_min" title="Độ ẩm thấp nhất" unit="%" />
                    <div className="text-[12px] text-slate-500">
                      Vùng xám là 3 ngày đích. Ô này có cháy {history.fire_days_30d} ngày trong 30 ngày qua.
                    </div>
                  </>
                ) : (
                  !historyError && <div className="py-6 text-center text-[12.5px] text-slate-500">Đang tải…</div>
                )}
              </div>
            </div>
          ) : (
            <div className="flex flex-1 flex-col items-center justify-center py-16 text-center text-slate-500">
              <MapPin className="mb-2 h-8 w-8 opacity-60" />
              <p className="text-base font-semibold text-slate-700">Chưa có dữ liệu</p>
              <p className="mt-1 text-sm">Chọn một ngày để chạy X5s.</p>
            </div>
          )}
        </div>
      </div>

      {/* top 15 + thông tin mô hình */}
      <div className="grid grid-cols-1 gap-5 xl:grid-cols-[minmax(0,1fr)_minmax(0,1fr)]">
        <div className={`${CARD} p-5`}>
          <h3 className="text-base font-bold text-[#163026]">
            15 ô nguy cơ cao nhất · {WINDOW_LABEL[win]}
            {region !== 'Tất cả vùng' ? ` · ${region}` : ''}
          </h3>
          <div className="mt-3 overflow-x-auto">
            <table className="w-full text-[13px]">
              <thead>
                <tr className="border-b border-[#E2E6DF] text-left text-slate-500">
                  <th className="py-1.5 pr-2 font-semibold">#</th>
                  <th className="py-1.5 pr-2 font-semibold">Tỉnh · vùng</th>
                  <th className="py-1.5 pr-2 text-right font-semibold">Xác suất</th>
                  <th className="py-1.5 pr-2 font-semibold">Cảnh báo</th>
                  <th className="py-1.5 font-semibold">Thực tế</th>
                </tr>
              </thead>
              <tbody>
                {topCells.map((c, i) => {
                  const obs = c.observed[win]
                  return (
                    <tr
                      key={c.grid_id}
                      onClick={() => focusCell(c)}
                      className={`cursor-pointer border-b border-[#F0F2EE] last:border-0 hover:bg-[#F5F6F2] ${selected?.grid_id === c.grid_id ? 'bg-amber-50/60' : ''}`}
                    >
                      <td className="font-mono-num py-1.5 pr-2 text-slate-500">{i + 1}</td>
                      <td className="py-1.5 pr-2">
                        <div className="font-semibold text-[#163026]">{c.province}</div>
                        <div className="font-mono-num text-[11.5px] text-slate-500">
                          {c.region} · {c.grid_id}
                        </div>
                      </td>
                      <td className="font-mono-num py-1.5 pr-2 text-right font-bold text-[#163026]">{fmtPct(c.p[win], 1)}</td>
                      <td className="py-1.5 pr-2 text-slate-600">
                        {[c.alert_A[win] ? 'A' : '', c.zone_B[win] ? 'B' : ''].filter(Boolean).join(' + ') || '—'}
                      </td>
                      <td className="py-1.5 text-slate-600">{obs === null ? 'chưa có nhãn' : obs ? 'có cháy' : 'không'}</td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        </div>

        <div className={`${CARD} space-y-4 p-5`}>
          <div>
            <h3 className="text-base font-bold text-[#163026]">Mô hình X5s</h3>
            <p className="mt-1 text-[13px] leading-relaxed text-slate-600">
              Ba họ mô hình chạy song song rồi được trộn bằng hồi quy logistic và hiệu chỉnh isotonic. Tầng A báo các ô vượt
              ngưỡng; tầng B chọn {meta?.tier_b.zones_per_day ?? 40} vùng 3×3 mỗi ngày trên các ô chưa cháy trong 7 ngày qua để
              bắt cháy mới.
            </p>
          </div>
          <div className="grid grid-cols-1 gap-2 sm:grid-cols-3">
            {(meta?.components ?? []).map((c) => (
              <div key={c.family} className="rounded-xl border border-[#E2E6DF] bg-[#F9FAF7] px-3 py-2">
                <div className="text-[13px] font-bold text-[#163026]">
                  {c.count} × {c.family}
                </div>
                <div className="text-[12px] text-slate-500">{c.size}</div>
                <div className="mt-0.5 text-[12px] text-slate-600">{c.role}</div>
              </div>
            ))}
          </div>
          <div>
            <div className="mb-1 text-[13px] font-bold text-slate-700">PR-AUC trên các năm mô hình chưa thấy</div>
            <table className="w-full text-[13px]">
              <thead>
                <tr className="border-b border-[#E2E6DF] text-left text-slate-500">
                  <th className="py-1.5 pr-3 font-semibold">Giai đoạn</th>
                  {WINDOWS.map((w) => (
                    <th key={w} className="py-1.5 pr-3 font-semibold">
                      {w}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {(meta?.eval_pr_auc ?? []).map((r) => (
                  <tr key={r.period} className="border-b border-[#F0F2EE] last:border-0">
                    <td className="py-1.5 pr-3 text-slate-700">{r.period}</td>
                    {WINDOWS.map((w) => (
                      <td key={w} className="font-mono-num py-1.5 pr-3 text-slate-700">
                        {r[w].toFixed(3)}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="mt-1 text-[12px] text-slate-500">Mô hình đoán ngẫu nhiên chỉ đạt khoảng 0,02–0,04.</p>
          </div>
          <div>
            <div className="mb-1 text-[13px] font-bold text-slate-700">So với các phiên bản trước (gộp 2023–26)</div>
            <VersionTable rows={meta?.version_pr_auc ?? []} />
          </div>
        </div>
      </div>
    </div>
  )
}
