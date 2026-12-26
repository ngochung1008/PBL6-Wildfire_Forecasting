// Các trang vận hành: Tổng quan · Dự báo 7 ngày · Điểm nhiệt vệ tinh · Theo tỉnh. Mỗi trang vừa một màn hình.
import React, { useEffect, useMemo, useState } from 'react'
import {
  apiV4,
  RISK_COLORS,
  RISK_LABELS,
  type V4ForecastResponse,
  type V4HotspotsResponse,
  type V4Pixel,
  type V4ProvinceMatrix,
  type V4StatusResponse,
  type V4SubCell,
} from '../lib/apiV4'
import { AlertTriangle, CalendarRange, ChevronDown, ChevronUp, ChevronsUpDown, Flame, Scale, Search } from 'lucide-react'
import { HotspotLegend, MapCanvas, RiskLegend, hotspotPoints, type MapCell } from './MapCanvas'
import { Bar, Card, Check, Empty, HelpTip, LoadState, SOFT_SHADOW, Seg, Skeleton, addDays, dayLabel, dec, num, pct, useFitRows, usePager } from './ui'

export const PATROL_SHARE = 0.01 // danh sách tuần tra: 1% số ô rủi ro nhất mỗi ngày (~28 ô 0,1°)

export function useLoad<T>(fn: () => Promise<T>, deps: unknown[]) {
  const [data, setData] = useState<T | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const [loading, setLoading] = useState(false)
  useEffect(() => {
    let alive = true
    setLoading(true)
    setErr(null)
    fn()
      .then((d) => alive && setData(d))
      .catch((e) => alive && setErr(String(e?.message ?? e)))
      .finally(() => alive && setLoading(false))
    return () => {
      alive = false
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps)
  return { data, err, loading }
}

// ---- 3 tầng diện tích → tỉ lệ bắt cháy thật (test 2025→, đọc từ eval_summary_canonical.json = trang Đánh giá mô hình)
type Tier = { name: string; area: number; cap: number; color: string; note: string }
type Tiers = { model: string; test: string[]; rows: Tier[] }
const GRID_CELLS = 2793 // số ô 0,1° có rừng của lưới
let tiersCache: Promise<Tiers | null> | null = null
function loadTiers(): Promise<Tiers | null> {
  if (!tiersCache) {
    tiersCache = apiV4.evalSummary()
      .then((s) => {
        const op = s.headline.test.op_F1
        const top5 = s.candidates.find((c) => c.key === 'v50')
        const kl = s.kiemlam.test.find((r) => r.level === '>=III')
        const rows: Tier[] = [{ name: 'Cảnh báo', area: op.cells_day / GRID_CELLS, cap: op.R, color: RISK_COLORS[4], note: 'ô vượt ngưỡng (màu cam/đỏ trên bản đồ)' }]
        if (top5) rows.push({ name: '5% rủi ro nhất', area: 0.05, cap: top5.top5_test, color: RISK_COLORS[3], note: '5% ô rủi ro nhất cả nước mỗi ngày' })
        if (kl) {
          const area = kl.kl_cells_day / GRID_CELLS
          rows.push({ name: `${Math.round(area * 100)}% rủi ro nhất`, area, cap: kl.v50_R, color: RISK_COLORS[2], note: 'mỗi ngày bằng đúng số ô Kiểm lâm mô phỏng (Nesterov) báo cấp ≥ III' })
        }
        return { model: `${s.model.release} + NWP`, test: s.model.splits.test, rows }
      })
      .catch(() => null)
  }
  return tiersCache
}

function CaptureTiers() {
  const [t, setT] = useState<Tiers | null>(null)
  useEffect(() => {
    let alive = true
    loadTiers().then((x) => alive && setT(x))
    return () => { alive = false }
  }, [])
  if (!t) return null
  return (
    <div title={`Mô hình ${t.model}, dữ liệu kiểm tra ${t.test.join(' → ')} (mô hình chưa từng thấy), dự báo trước 1 ngày. Diện tích theo dõi càng rộng càng bắt được nhiều đám cháy, nhưng phải đi kiểm tra nhiều ô hơn.`}>
      <div className="mb-0.5 text-[10.5px] font-semibold text-[#1F2937]">Diện tích theo dõi → % ô điểm nhiệt rừng bắt được ({t.model})</div>
      {t.rows.map((x) => (
        <div key={x.name} className="flex items-center gap-1.5 leading-[15px]" title={x.note}>
          <span className="w-[86px] shrink-0 truncate text-[#374151]">{x.name}</span>
          <span className="w-[34px] shrink-0 text-right font-mono-num">{pct(x.area, x.area < 0.02 ? 1 : 0)}</span>
          <span className="relative h-1.5 w-[60px] shrink-0 rounded-full bg-[#EEF0F3]">
            <span className="absolute inset-y-0 left-0 rounded-full" style={{ width: `${x.cap * 100}%`, background: x.color }} />
          </span>
          <span className="font-mono-num font-semibold text-[#1F2937]">{pct(x.cap, 1)}</span>
        </div>
      ))}
    </div>
  )
}

function forecastCells(fc: V4ForecastResponse | null, showLow: boolean, patrolIds: Set<string>): MapCell[] {
  if (!fc) return []
  return fc.cells
    .filter((c) => c.risk_level >= (showLow ? 2 : 3) || patrolIds.has(c.grid_id))
    .map((c) => ({
      id: c.grid_id,
      lat: c.lat_center,
      lon: c.lon_center,
      half: 0.05,
      level: Math.max(c.risk_level, 2),
      p: c.p_fire,
      ring: patrolIds.has(c.grid_id),
      tip:
        `<b>${c.province ?? ''}</b> · ${c.grid_id}<br/>P(cháy) ${pct(c.p_fire, 1)} · ngưỡng ${pct(c.threshold, 1)} · ${RISK_LABELS[c.risk_level]}` +
        `<br/>Khí hậu ${pct(c.climatology, 1)} · P(mưa ≥1 mm) ${pct(c.p_rain_ge1mm, 0)}` +
        (patrolIds.has(c.grid_id) ? '<br/><b>Trong danh sách tuần tra (1% rủi ro nhất)</b>' : ''),
    }))
}

function patrolOf(fc: V4ForecastResponse | null): V4ForecastResponse['cells'] {
  if (!fc) return []
  const k = Math.max(1, Math.round(PATROL_SHARE * fc.cells.length))
  return [...fc.cells].sort((a, b) => b.p_fire - a.p_fire).slice(0, k)
}

// ------------------------------------------------------------------------------------------------ Tổng quan
const TINT = {
  red: { bg: '#FEE2E2', fg: '#DC2626' },
  amber: { bg: '#FEF3C7', fg: '#B45309' },
  fire: { bg: '#FFF1EB', fg: '#C2410C' },
  green: { bg: '#ECF5F1', fg: '#0B3D2E' },
} as const

/** Thẻ số liệu: biểu tượng + con số lớn + nhãn phụ màu ở hàng trên, mô tả ở hàng dưới. */
function StatCard({ icon: Icon, tint, badge, badgeTitle, value, unit, label, help, loading }: {
  icon: React.ComponentType<{ className?: string; style?: React.CSSProperties }>
  tint: keyof typeof TINT
  badge?: React.ReactNode
  badgeTitle?: string
  value: React.ReactNode
  unit?: string
  label: React.ReactNode
  help: React.ReactNode
  loading?: boolean
}) {
  const t = TINT[tint]
  return (
    <div className={`min-w-0 rounded-2xl border border-[#EEF0F3] bg-white px-3 py-2 ${SOFT_SHADOW}`}>
      <div className="flex items-center gap-2">
        <span className="flex h-8 w-8 shrink-0 items-center justify-center rounded-full" style={{ background: t.bg }}>
          <Icon className="h-[17px] w-[17px]" style={{ color: t.fg }} />
        </span>
        {loading ? (
          <Skeleton className="h-6 w-14" />
        ) : (
          <span className="shrink-0 whitespace-nowrap font-mono-num text-[22px] font-extrabold leading-none tracking-tight text-[#1F2937]">
            {value}
            {unit && <span className="ml-1 font-sans text-[11.5px] font-semibold text-[#6B7280]">{unit}</span>}
          </span>
        )}
        <span className="ml-auto shrink-0">
          <HelpTip text={help} />
        </span>
      </div>
      <div className="mt-1 line-clamp-2 text-[11.5px] leading-snug text-[#6B7280]">
        {badge !== undefined && (
          <span className="mr-1 whitespace-nowrap rounded-md px-1.5 py-px text-[10.5px] font-bold" style={{ background: t.bg, color: t.fg }} title={badgeTitle}>
            {badge}
          </span>
        )}
        {label}
      </div>
    </div>
  )
}

const LEVEL_SERIES: Array<{ k: 3 | 4 | 5; name: string }> = [
  { k: 3, name: 'Trung bình' },
  { k: 4, name: 'Cao' },
  { k: 5, name: 'Rất cao' },
]

/** Cột chồng: mỗi ngày = số ô cảnh báo, chia theo mức TB / Cao / Rất cao. */
function SevenDayChart({ pm }: { pm: V4ProvinceMatrix }) {
  const [hover, setHover] = useState<number | null>(null)
  const alerts = pm.totals.alerts_per_lead
  const levels = pm.totals.levels_per_lead
  const max = Math.max(1, ...alerts)
  const H = 96
  const detail = (i: number) => {
    const lv = levels?.[i]
    const parts = lv ? LEVEL_SERIES.map((x) => `${lv[String(x.k)] ?? 0} ${x.name}`).join(' · ') : ''
    return `${dayLabel(pm.dates[i])}: ${alerts[i]} ô cảnh báo${parts ? ` (${parts})` : ''}`
  }
  return (
    <div className="flex h-full flex-col">
      {levels && (
        <div className="flex items-center gap-3 pb-1 text-[10.5px] text-[#4B5563]">
          {LEVEL_SERIES.map((x) => (
            <span key={x.k} className="flex items-center gap-1">
              <span className="inline-block h-2.5 w-2.5 rounded-[3px]" style={{ background: RISK_COLORS[x.k] }} />
              {x.name}
            </span>
          ))}
        </div>
      )}
      <div className="grid grid-cols-7 items-end gap-1.5 border-b border-[#E5E7EB]" style={{ height: H + 18 }} onMouseLeave={() => setHover(null)}>
        {alerts.map((a, i) => {
          const lv = levels?.[i]
          const h = a ? Math.max(4, (a / max) * H) : 0
          return (
            <button
              key={i}
              type="button"
              className="flex h-full flex-col items-center justify-end outline-none"
              onMouseEnter={() => setHover(i)}
              onFocus={() => setHover(i)}
              aria-label={detail(i)}
            >
              <span className={`font-mono-num text-[11px] font-semibold ${hover === i ? 'text-[#1F2937]' : 'text-[#4B5563]'}`}>{a}</span>
              <div
                className={`flex w-[62%] flex-col-reverse gap-[2px] overflow-hidden rounded-t-[4px] transition-opacity ${hover !== null && hover !== i ? 'opacity-45' : ''}`}
                style={{ height: h }}
              >
                {lv
                  ? LEVEL_SERIES.map((x) => {
                      const n = lv[String(x.k)] ?? 0
                      return n ? <div key={x.k} style={{ flexGrow: n, flexBasis: 0, minHeight: 2, background: RISK_COLORS[x.k] }} /> : null
                    })
                  : <div className="flex-1" style={{ background: '#FF6B35' }} />}
              </div>
            </button>
          )
        })}
      </div>
      <div className="grid grid-cols-7 gap-1.5 pt-1 text-center text-[10px] text-[#6B7280]">
        {pm.dates.map((d, i) => (
          <span key={d} className={hover === i ? 'font-semibold text-[#1F2937]' : ''}>{dayLabel(d)}</span>
        ))}
      </div>
      <div className="truncate pt-1 text-[11px] text-[#4B5563]" aria-live="polite">
        {hover !== null ? detail(hover) : 'Rê chuột lên một cột để xem số ô theo từng mức.'}
      </div>
    </div>
  )
}

/** Bỏ dấu tiếng Việt để tìm "lam dong" ra "Lâm Đồng". */
const fold = (x: string) => x.normalize('NFD').replace(/[\u0300-\u036f]/g, '').replace(/đ/g, 'd').replace(/Đ/g, 'D').toLowerCase()

type ProvSortKey = 'province' | 'alerts_7d' | 'p_max' | 'nesterov_ge3'

function ProvinceRiskTable({ pm, onPick, picked, fitRef, rows }: {
  pm: V4ProvinceMatrix
  onPick: (province: string) => void
  picked: string | null
  fitRef: React.Ref<HTMLDivElement>
  rows: number
}) {
  const [q, setQ] = useState('')
  const [sort, setSort] = useState<{ key: ProvSortKey; dir: 1 | -1 }>({ key: 'alerts_7d', dir: -1 })
  const items = useMemo(() => {
    const qq = fold(q.trim())
    const list = pm.provinces
      .filter((r) => !qq || fold(r.province).includes(qq))
      .map((r) => ({ ...r, p_max: Math.max(...r.days.map((d) => d.p_max)), level: Math.max(...r.days.map((d) => d.level)) }))
    const { key, dir } = sort
    return list.sort((a, b) => {
      if (key === 'province') return dir * a.province.localeCompare(b.province, 'vi')
      return dir * ((a[key] as number) - (b[key] as number)) || b.p_max - a.p_max
    })
  }, [pm, q, sort])
  const pager = usePager(items, rows)
  const head = (key: ProvSortKey, label: string, right = true, title?: string) => {
    const on = sort.key === key
    return (
      <th className={`font-medium ${right ? 'text-right' : 'text-left'}`} title={title} aria-sort={on ? (sort.dir === 1 ? 'ascending' : 'descending') : 'none'}>
        <button
          type="button"
          className={`inline-flex items-center gap-0.5 hover:text-[#1F2937] ${on ? 'font-semibold text-[#0B3D2E]' : ''}`}
          onClick={() => setSort(on ? { key, dir: sort.dir === 1 ? -1 : 1 } : { key, dir: key === 'province' ? 1 : -1 })}
        >
          {label}
          {on ? (sort.dir === 1 ? <ChevronUp className="h-3 w-3" /> : <ChevronDown className="h-3 w-3" />) : <ChevronsUpDown className="h-3 w-3 opacity-40" />}
        </button>
      </th>
    )
  }
  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <label className="mb-1.5 flex shrink-0 items-center gap-1.5 rounded-xl border border-[#E5E7EB] bg-[#F9FAFB] px-2.5 py-1 focus-within:border-[#0B3D2E]">
        <Search className="h-3.5 w-3.5 text-[#9CA3AF]" />
        <input
          value={q}
          onChange={(e) => setQ(e.target.value)}
          placeholder="Tìm tỉnh (gõ không dấu cũng được)…"
          className="w-full bg-transparent text-[12px] outline-none placeholder:text-[#9CA3AF]"
          aria-label="Tìm tỉnh"
        />
      </label>
      <div ref={fitRef} className="min-h-0 flex-1 overflow-hidden">
        <table className="w-full text-xs">
          <thead>
            <tr className="text-[11px] text-[#6B7280]">
              <th className="w-7 font-medium" title="Mức nguy cơ cao nhất trong 7 ngày" />
              {head('province', 'Tỉnh', false)}
              {head('alerts_7d', 'Cảnh báo', true, 'Tổng số ô cảnh báo của tỉnh trong 7 ngày (ô-ngày)')}
              {head('p_max', 'P cao nhất', true, 'Xác suất cháy cao nhất của một ô trong tỉnh, 7 ngày tới')}
              {head('nesterov_ge3', 'KL ≥III', true, 'Số ô có rừng Kiểm lâm mô phỏng (Nesterov, không phải bản tin chính thức) xếp cấp III trở lên, ngày phát bản tin')}
            </tr>
          </thead>
          <tbody>
            {pager.view.map((r) => (
              <tr
                key={r.province}
                onClick={() => onPick(r.province)}
                className={`cursor-pointer border-t border-[#F1F3F5] ${picked === r.province ? 'bg-[#ECF5F1]' : 'hover:bg-[#F9FAFB]'}`}
                title="Bấm để bản đồ bay tới tỉnh này"
              >
                <td className="py-[5px]">
                  <span className="block h-2.5 w-5 rounded-full" style={{ background: RISK_COLORS[r.level] }} title={`Cao nhất 7 ngày: ${RISK_LABELS[r.level]}`} />
                </td>
                <td className="max-w-[120px] truncate font-medium">{r.province}</td>
                <td className="text-right font-mono-num font-semibold">
                  {r.alerts_7d ? <span className="rounded-md bg-[#FFF1EB] px-1.5 text-[#C2410C]">{r.alerts_7d}</span> : <span className="text-[#9CA3AF]">0</span>}
                </td>
                <td className="text-right font-mono-num">{pct(r.p_max, 1)}</td>
                <td className="text-right font-mono-num text-[#6B7280]">{r.nesterov_ge3}</td>
              </tr>
            ))}
          </tbody>
        </table>
        {!items.length && <Empty>Không có tỉnh nào khớp “{q}”.</Empty>}
      </div>
      {pager.bar}
    </div>
  )
}

export function OverviewPage({ status, onGo }: { status: V4StatusResponse | null; onGo: (id: string) => void }) {
  const fc = useLoad(() => apiV4.forecast(1), [])
  const pm = useLoad(() => apiV4.provinceMatrix(), [])
  const hot = useLoad(() => apiV4.hotspots(24, true), [])
  const patrol = useMemo(() => patrolOf(fc.data), [fc.data])
  const patrolIds = useMemo(() => new Set(patrol.map((c) => c.grid_id)), [patrol])
  const cells = useMemo(() => forecastCells(fc.data, false, patrolIds), [fc.data, patrolIds])
  const points = useMemo(() => hotspotPoints(hot.data?.points ?? []), [hot.data])
  const totals = pm.data?.totals
  const asOf = status?.latest?.as_of
  const stale = (hot.data?.hours_since_last_detection ?? 0) > 30
  const [provRef, provRows] = useFitRows(21.5, 26, 4)
  const [focus, setFocus] = useState<{ lat: number; lon: number; zoom?: number } | null>(null)
  const [picked, setPicked] = useState<string | null>(null)
  const pickedProv = useMemo(() => (picked ? { name: picked } : null), [picked])
  const [sheet, setSheet] = useState<{ tab: 'week' | 'prov'; full: boolean }>({ tab: 'week', full: false })
  // Tâm mỗi tỉnh = trung bình tâm các ô 0,1° của tỉnh (để bấm tên tỉnh thì bản đồ bay tới).
  const centroids = useMemo(() => {
    const m = new Map<string, { lat: number; lon: number; n: number }>()
    fc.data?.cells.forEach((c) => {
      if (!c.province) return
      const r = m.get(c.province) ?? { lat: 0, lon: 0, n: 0 }
      r.lat += c.lat_center
      r.lon += c.lon_center
      r.n += 1
      m.set(c.province, r)
    })
    return m
  }, [fc.data])
  const pickProvince = (p: string) => {
    setPicked(p)
    const c = centroids.get(p)
    if (c) setFocus({ lat: c.lat / c.n, lon: c.lon / c.n, zoom: 8 })
    setSheet((s) => ({ ...s, full: false }))
  }
  const nCells = totals?.cells || fc.data?.n || 0
  const sum7 = totals ? totals.alerts_per_lead.reduce((a, b) => a + b, 0) : null
  const range = pm.data ? `${pm.data.dates[0].slice(8, 10)}–${pm.data.dates[pm.data.dates.length - 1].slice(8, 10)}/${pm.data.dates[pm.data.dates.length - 1].slice(5, 7)}` : undefined

  return (
    <div className="grid min-h-0 grid-cols-1 gap-3 max-lg:pb-[44dvh] lg:h-full lg:grid-cols-[minmax(0,1fr)_380px]">
      <div className="grid min-h-0 min-w-0 grid-rows-[auto_minmax(0,1fr)] gap-3">
        <div className="grid grid-cols-2 gap-2.5 xl:grid-cols-4">
          <StatCard icon={AlertTriangle} tint="red" loading={!fc.data && !fc.err}
            value={fc.data ? num(fc.data.alerts) : '—'} unit="ô"
            badge={fc.data && nCells ? pct(fc.data.alerts / nCells, fc.data.alerts / nCells < 0.01 ? 2 : 1) : undefined} badgeTitle="Tỉ lệ diện tích cả nước (số ô cảnh báo / số ô lưới)"
            label={<>Ô cảnh báo {fc.data ? dayLabel(fc.data.target_date) : 'ngày mai'} · thêm {patrol.length} ô tuần tra</>}
            help="Số ô lưới 0,1° (~11 km) mà xác suất cháy ngày mai vượt ngưỡng cảnh báo. Nhãn % = tỉ lệ so với cả nước. Ngoài ra luôn có danh sách tuần tra cố định = 1% ô rủi ro nhất (viền đen trên bản đồ), kể cả khi không ô nào vượt ngưỡng." />
          <StatCard icon={CalendarRange} tint="amber" loading={!pm.data && !pm.err}
            value={sum7 !== null ? num(sum7) : '—'} unit="ô-ngày" badge={range} badgeTitle="Khoảng ngày của bản tin 7 ngày"
            label="Ô-ngày cảnh báo, cộng 7 ngày tới"
            help={`Cộng số ô cảnh báo của 7 ngày tới${asOf ? ` (bản tin ngày ${asOf})` : ''}. Một ô cảnh báo 2 ngày được tính 2 lần, nên đơn vị là ô-ngày. Nhãn màu = khoảng ngày.`} />
          <StatCard icon={Flame} tint="fire" loading={!hot.data && !hot.err}
            value={hot.data ? num(hot.data.n) : '—'} unit="điểm"
            badge={hot.data ? (stale ? 'dữ liệu cũ' : `${hot.data.n_cells ?? 0} ô`) : undefined}
            badgeTitle={stale ? 'Dữ liệu vệ tinh ở máy chủ đã cũ hơn 30 giờ — xem trang Điểm nhiệt' : 'Số ô lưới 0,1° có điểm nhiệt'}
            label="Điểm nhiệt 24 giờ trên rừng, chưa xác minh"
            help="Số chỗ vệ tinh NASA đo thấy nóng bất thường trong 24 giờ qua, trên rừng/cây bụi. Đây là QUAN SÁT chưa xác minh, không phải dự báo; điểm nhỏ thường là đốt rẫy, đốt thực bì." />
          <StatCard icon={Scale} tint="green" loading={!pm.data && !pm.err}
            value={totals ? num(totals.nesterov_ge3) : '—'} unit="ô"
            badge={totals ? pct(totals.nesterov_ge3 / totals.cells, 0) : undefined} badgeTitle="Tỉ lệ diện tích cả nước"
            label="Ô KL mô phỏng cấp ≥ III"
            help="Để đối chiếu: số ô có rừng mà công thức cấp cháy truyền thống của Kiểm lâm (chỉ số Nesterov, cấp I–V), tái lập trên ô 0,1°, xếp từ cấp III trở lên. Đây là mô phỏng, không phải bản tin chính thức của Cục Kiểm lâm. Cách tính này cảnh báo diện rất rộng; mô hình chọn lọc hơn." />
        </div>
        <Card
          className="h-[58dvh] lg:h-auto"
          title={`Dự báo nguy cơ cháy ${fc.data ? dayLabel(fc.data.target_date) : ''} · ô viền đen = nên tuần tra`}
          right={fc.loading ? <span className="text-[11px] text-[#6B7280]">Đang tải dự báo…</span> : fc.err ? <span className="text-[11px] text-[#DC2626]">Lỗi tải dự báo</span> : undefined}
          bodyClass="!p-1.5 !pt-0"
          help="Ô vuông = DỰ BÁO nguy cơ cháy ngày mai trên lưới 0,1° (~11 km), màu theo dải xanh lá → hổ phách → đỏ → đỏ sẫm. Ô viền đen = 1% ô rủi ro nhất cả nước, nên tuần tra. Chấm tròn = điểm nhiệt vệ tinh 24 giờ qua (vệ tinh ĐÃ thấy, chưa xác minh): đen = 0–12 giờ, xám = 12–24 giờ, cam viền trắng = lửa mạnh."
        >
          <MapCanvas tools province={pickedProv} cells={cells} points={points} focus={focus} legend={<RiskLegend extra={<><CaptureTiers /><HotspotLegend maxHours={24} /></>} />} />
        </Card>
      </div>

      {/* Cột phải (màn rộng) · bottom sheet có tab (điện thoại) */}
      <div
        className={`fixed inset-x-0 bottom-0 z-[900] flex flex-col rounded-t-3xl border-t border-[#EEF0F3] bg-white px-2.5 pb-2.5 shadow-[0_-12px_32px_-14px_rgba(17,24,39,0.35)] transition-[height] duration-200 ${
          sheet.full ? 'h-[80dvh]' : 'h-[42dvh]'
        } lg:static lg:z-auto lg:grid lg:h-auto lg:min-h-0 lg:grid-rows-[auto_minmax(0,1fr)] lg:gap-3 lg:rounded-none lg:border-0 lg:bg-transparent lg:p-0 lg:shadow-none`}
      >
        <div className="shrink-0 lg:hidden">
          <button type="button" className="flex w-full justify-center py-2" onClick={() => setSheet((s) => ({ ...s, full: !s.full }))}
            aria-label={sheet.full ? 'Thu nhỏ bảng' : 'Mở rộng bảng'}>
            <span className="h-1.5 w-10 rounded-full bg-[#D1D5DB]" />
          </button>
          <div className="mb-2 flex">
            <Seg value={sheet.tab} onChange={(tab) => setSheet((s) => ({ ...s, tab }))} options={[{ v: 'week', label: '7 ngày' }, { v: 'prov', label: 'Tỉnh' }]} />
          </div>
        </div>
        <Card
          className={`${sheet.tab === 'prov' ? 'max-lg:hidden' : ''} max-lg:flex-1`}
          title="Nguy cơ 7 ngày tới"
          help="Mỗi cột là số ô lưới vượt ngưỡng cảnh báo của một ngày, từ ngày mai tới 7 ngày sau, chia theo mức Trung bình / Cao / Rất cao. Ngày càng xa thì dự báo càng kém chắc chắn."
          right={<button className="text-[11px] font-semibold text-[#0B3D2E] hover:underline" onClick={() => onGo('v4-forecast')}>xem bản đồ →</button>}
        >
          {pm.data ? <SevenDayChart pm={pm.data} /> : <LoadState err={pm.err} rows={4} />}
        </Card>
        <Card
          className={`${sheet.tab === 'week' ? 'max-lg:hidden' : ''} max-lg:flex-1`}
          title="Tỉnh nguy cơ nhất"
          bodyClass="flex flex-col"
          help="Cảnh báo = tổng số ô cảnh báo của tỉnh trong 7 ngày. P cao nhất = xác suất cháy cao nhất của một ô trong tỉnh. KL ≥III = số ô Kiểm lâm mô phỏng (Nesterov, không phải bản tin chính thức) xếp cấp III trở lên. Vạch màu = mức cao nhất trong 7 ngày. Bấm tiêu đề cột để sắp xếp, bấm một tỉnh để bản đồ bay tới."
          right={<button className="text-[11px] font-semibold text-[#0B3D2E] hover:underline" onClick={() => onGo('v4-provinces')}>tất cả tỉnh →</button>}
        >
          {pm.data ? <ProvinceRiskTable pm={pm.data} onPick={pickProvince} picked={picked} fitRef={provRef} rows={provRows} /> : <LoadState err={pm.err} rows={8} />}
        </Card>
      </div>
    </div>
  )
}

// ------------------------------------------------------------------------------------------------ Dự báo 7 ngày
export function ForecastPage({ status }: { status: V4StatusResponse | null }) {
  const [lead, setLead] = useState(1)
  const [grid, setGrid] = useState<'010' | '005'>('010')
  const [showLow, setShowLow] = useState(false)
  const [showPx, setShowPx] = useState(false)
  const [showHot, setShowHot] = useState(true)
  const [focus, setFocus] = useState<{ lat: number; lon: number } | null>(null)
  const fc = useLoad(() => apiV4.forecast(lead), [lead])
  const sub = useLoad<{ cells: V4SubCell[] } | null>(() => (grid === '005' ? apiV4.forecast005(lead) : Promise.resolve(null)), [lead, grid])
  const px = useLoad<{ pixels: V4Pixel[] } | null>(() => (showPx ? apiV4.pixels(lead) : Promise.resolve(null)), [lead, showPx])
  const hot = useLoad(() => apiV4.hotspots(24, true), [])
  const pm = useLoad(() => apiV4.provinceMatrix(), [])
  const patrol = useMemo(() => patrolOf(fc.data), [fc.data])
  const patrolIds = useMemo(() => new Set(patrol.map((c) => c.grid_id)), [patrol])

  const cells: MapCell[] = useMemo(() => {
    if (grid === '005') {
      return (sub.data?.cells ?? [])
        .filter((c) => c.risk_level >= (showLow ? 2 : 3))
        .map((c) => ({ id: c.sub_id, lat: c.lat, lon: c.lon, half: 0.025, level: c.risk_level, p: c.p_fire,
          tip: `${c.sub_id} (ô 0,05°)<br/>P ${pct(c.p_fire, 2)} · ngưỡng ${pct(c.threshold, 2)} · ${RISK_LABELS[c.risk_level]}` }))
    }
    return forecastCells(fc.data, showLow, patrolIds)
  }, [grid, sub.data, fc.data, showLow, patrolIds])
  const allCells = useMemo(() => {
    const p = (px.data?.pixels ?? []).slice(0, 3000)
    if (!p.length) return cells
    const pmax = Math.max(...p.map((x) => x.p_fire_1km))
    return [...cells, ...p.map((x) => ({ id: `${x.pix_r}_${x.pix_c}`, lat: x.lat, lon: x.lon, half: 0.005,
      level: x.p_fire_1km / pmax > 0.5 ? 5 : 4, p: x.p_fire_1km, tip: `Điểm ảnh ~1 km · P ${pct(x.p_fire_1km, 2)}` }))]
  }, [cells, px.data])
  const points = useMemo(() => (showHot ? hotspotPoints(hot.data?.points ?? []) : []), [showHot, hot.data])

  const list = useMemo(() => {
    if (!fc.data) return []
    return [...fc.data.cells].sort((a, b) => b.p_fire - a.p_fire).slice(0, 120)
  }, [fc.data])
  const [listRef, listRows] = useFitRows(23, 118, 5)
  const pager = usePager(list, listRows)
  const asOf = status?.latest?.as_of

  return (
    <div className="grid min-h-0 grid-rows-[auto_minmax(0,1fr)] gap-2 lg:h-full">
      <div className="flex flex-wrap items-center gap-2 rounded-2xl border border-[#EEF0F3] bg-white px-3 py-1.5 shadow-sm">
        <span className="text-xs font-semibold">Ngày dự báo:</span>
        {Array.from({ length: 7 }, (_, i) => i + 1).map((k) => (
          <button key={k} type="button" onClick={() => setLead(k)}
            className={`rounded-xl border px-2 py-0.5 text-left text-xs transition-colors ${lead === k ? 'border-[#0B3D2E] bg-[#0B3D2E] text-white' : 'border-[#E5E7EB] bg-white hover:bg-[#F6F7F9]'}`}>
            <div className="font-semibold">{asOf ? dayLabel(addDays(asOf, k)) : `+${k}`}</div>
            <div className={`text-[10px] ${lead === k ? 'text-white/75' : 'text-[#6B7280]'}`}>{pm.data ? `${pm.data.totals.alerts_per_lead[k - 1]} cảnh báo` : `+${k} ngày`}</div>
          </button>
        ))}
        <span className="mx-1 h-6 w-px bg-[#E2E8F0]" />
        <Seg value={grid} onChange={setGrid} options={[{ v: '010', label: 'Ô 0,1°' }, { v: '005', label: 'Ô 0,05°' }]} />
        <Check checked={showLow} onChange={setShowLow}>Hiện cả mức thấp</Check>
        <Check checked={showPx} onChange={setShowPx}>Điểm ảnh 1 km</Check>
        <Check checked={showHot} onChange={setShowHot}>Điểm nhiệt vệ tinh 24 giờ</Check>
      </div>
      <div className="grid min-h-0 grid-cols-1 gap-3 lg:grid-cols-[minmax(0,1fr)_360px]">
        <Card className="h-[60dvh] lg:h-auto" title={fc.data ? `${dayLabel(fc.data.target_date)} — ${fc.data.alerts} ô cảnh báo · ${patrol.length} ô tuần tra (viền đen) · mô hình ${fc.data.cells[0]?.model ?? ''}` : 'Đang tải…'}
          bodyClass="p-1"
          help="Dự báo nguy cơ cháy cho ngày đã chọn ở thanh trên. Mặc định chỉ hiện ô từ mức Trung bình (vượt ngưỡng cảnh báo) và ô tuần tra (viền đen). Rê chuột vào ô để xem xác suất, ngưỡng, khả năng mưa.">
          <MapCanvas tools cells={allCells} points={points} focus={focus}
            legend={<RiskLegend extra={<><CaptureTiers />{showHot ? <HotspotLegend maxHours={24} /> : null}</>} />} />
        </Card>
        <Card bodyRef={listRef} className="max-lg:h-[70dvh]" title="Ô rủi ro cao nhất (bấm để xem trên bản đồ)"
          help="P = xác suất có cháy rừng trong ô vào ngày đó. × khí hậu = P chia cho tần suất cháy bình thường của ô cùng thời điểm trong năm (2,0 = gấp đôi bình thường). Mức = màu nguy cơ. TT = nằm trong danh sách tuần tra.">
          {!fc.data ? <LoadState err={fc.err} rows={10} /> : <>
          <table className="w-full text-xs">
            <thead>
              <tr className="text-left text-[11px] text-[#64748B]">
                <th className="font-medium">#</th><th className="font-medium">Tỉnh</th><th className="text-right font-medium" title="Xác suất có cháy rừng trong ô">P (cháy)</th>
                <th className="text-right font-medium" title="Gấp bao nhiêu lần mức bình thường của ô">× bình thường</th><th className="font-medium">Mức</th>
              </tr>
            </thead>
            <tbody>
              {pager.view.map((c, i) => (
                <tr key={c.grid_id} className="cursor-pointer border-t border-[#EEF2F7] hover:bg-[#F1F5F9]"
                  onClick={() => setFocus({ lat: c.lat_center, lon: c.lon_center })} title={c.grid_id}>
                  <td className="py-[3px] font-mono-num text-[#64748B]">{pager.offset + i + 1}</td>
                  <td className="max-w-[120px] truncate">{c.province}</td>
                  <td className="text-right font-mono-num font-semibold">{pct(c.p_fire, 1)}</td>
                  <td className="text-right font-mono-num">{c.climatology > 0 ? dec(c.p_fire / c.climatology, 1) : '—'}</td>
                  <td><span className="inline-block h-2.5 w-2.5 rounded-sm align-middle" style={{ background: RISK_COLORS[c.risk_level] }} />
                    {patrolIds.has(c.grid_id) && <span className="ml-1 text-[10px] font-semibold">TT</span>}</td>
                </tr>
              ))}
            </tbody>
          </table>
          {pager.bar}
          </>}
          <p className="pt-1 text-[10px] leading-snug text-[#64748B]">
            TT = trong danh sách tuần tra (1% số ô rủi ro nhất trong ngày). Cảnh báo = P vượt ngưỡng F1 của tầm dự báo;
            ngày 1–7 dùng dự báo thời tiết Open-Meteo.
          </p>
        </Card>
      </div>
    </div>
  )
}

// ------------------------------------------------------------------------------------------------ Điểm nhiệt vệ tinh
export function HotspotsPage() {
  const [hours, setHours] = useState(24)
  const [forest, setForest] = useState(true)
  const [sensor, setSensor] = useState<'all' | 'VIIRS' | 'MODIS'>('all')
  const [focus, setFocus] = useState<{ lat: number; lon: number; zoom?: number } | null>(null)
  const hot = useLoad<V4HotspotsResponse>(() => apiV4.hotspots(hours, forest), [hours, forest])
  const pts = useMemo(() => (hot.data?.points ?? []).filter((p) => sensor === 'all' || p.sensor === sensor), [hot.data, sensor])
  const points = useMemo(() => hotspotPoints(pts), [pts])
  const passes = useMemo(() => {
    const m = new Map<string, { key: string; sat: string; time: string; n: number; alerted: number; lat: number; lon: number }>()
    pts.forEach((p) => {
      const key = `${p.satellite}|${p.vn_datetime.slice(0, 13)}`
      const r = m.get(key) ?? { key, sat: `${p.sensor} ${p.satellite}`, time: p.vn_datetime, n: 0, alerted: 0, lat: p.lat, lon: p.lon }
      r.n += 1
      r.alerted += p.forecast_alert ? 1 : 0
      m.set(key, r)
    })
    return [...m.values()].sort((a, b) => b.time.localeCompare(a.time))
  }, [pts])
  const byProv = useMemo(() => {
    const m = new Map<string, number>()
    pts.forEach((p) => m.set(p.province || '?', (m.get(p.province || '?') ?? 0) + 1))
    return [...m.entries()].sort((a, b) => b[1] - a[1])
  }, [pts])
  const [passRef, passRows] = useFitRows(44, 36, 2)
  const [hpRef, hpRows] = useFitRows(27, 36, 2)
  const passPager = usePager(passes, passRows)
  const provPager = usePager(byProv, hpRows)
  const cellsWithBulletin = pts.filter((p) => p.forecast_level >= 1)
  const levelHist = [2, 3, 4, 5].map((k) => cellsWithBulletin.filter((p) => p.forecast_level >= k).length)
  const stale = (hot.data?.hours_since_last_detection ?? 0) > 30

  return (
    <div className="grid min-h-0 grid-rows-[auto_minmax(0,1fr)] gap-2 lg:h-full">
      <div className="flex flex-wrap items-center gap-3 rounded-2xl border border-[#EEF0F3] bg-white px-3 py-1.5 shadow-sm">
        <span className="text-xs font-semibold">Thời gian:</span>
        <Seg value={hours} onChange={setHours} options={[12, 24, 48, 72].map((h) => ({ v: h, label: `${h} giờ` }))} />
        <Check checked={forest} onChange={setForest}>Chỉ điểm trên rừng / cây bụi (bỏ đồng ruộng, khu dân cư)</Check>
        <Seg value={sensor} onChange={setSensor} options={[{ v: 'all', label: 'Mọi vệ tinh' }, { v: 'VIIRS', label: 'VIIRS 375 m' }, { v: 'MODIS', label: 'MODIS 1 km' }]} />
        <span className="ml-auto text-[11px] text-[#64748B]">
          Nguồn: NASA FIRMS NRT · phát hiện mới nhất {hot.data?.last_detection_vn?.slice(0, 16) ?? '—'} (giờ VN)
        </span>
      </div>
      <div className="grid min-h-0 grid-cols-1 gap-3 lg:grid-cols-[minmax(0,1fr)_380px]">
        <Card className="h-[60dvh] lg:h-auto" title={`${hot.loading && !hot.data ? 'Đang tải…' : pts.length} điểm nhiệt trong ${new Set(pts.map((p) => p.grid_id)).size} ô 0,1° — vệ tinh ĐÃ đo thấy (không phải dự báo), chưa xác minh tại chỗ`}
          bodyClass="p-1"
          help="Mỗi chấm là một chỗ vệ tinh NASA (VIIRS/MODIS) đo thấy nóng bất thường. Đen = 0–12 giờ trước, xám = 12–24 giờ, xám nhạt = cũ hơn; chấm cam viền trắng = lửa mạnh (FRP ≥ 20 MW). Đây là QUAN SÁT, chưa xác minh tại chỗ; phần lớn điểm nhỏ là đốt rẫy, đốt thực bì.">
          <MapCanvas tools points={points} focus={focus} legend={<HotspotLegend maxHours={hours} />} />
        </Card>
        <div className="grid min-w-0 min-h-0 grid-rows-[auto_auto_minmax(0,1fr)] gap-2 max-lg:grid-rows-none">
          {stale && (
            <div className="rounded-lg border border-amber-200 bg-amber-50 px-3 py-1.5 text-[11px] text-[#B45309]">
              Dữ liệu vệ tinh ở máy đã cũ {Math.round((hot.data?.hours_since_last_detection ?? 0) / 24)} ngày — chạy đồng bộ
              (<code className="break-all">python -m vnfire.ops.sync_local</code>).
            </div>
          )}
          <Card title="Đã được dự báo chưa? (bản tin tối hôm trước)"
            help="Kiểm tra chất lượng dự báo: trong các điểm nhiệt đang xem, bao nhiêu % nằm trong ô mà bản tin tối hôm trước đã xếp từ mức đó trở lên. Thanh '≥ Trung bình (cảnh báo)' càng dài = dự báo càng trúng.">
            {cellsWithBulletin.length ? (
              <div className="space-y-1 text-xs">
                {[['Từ mức Thấp trở lên', 0], ['Đã cảnh báo (≥ Trung bình)', 1], ['Mức Cao trở lên', 2], ['Mức Rất cao', 3]].map(([lab, i]) => (
                  <div key={String(lab)} className="grid grid-cols-[150px_minmax(0,1fr)] items-center gap-2">
                    <span className={`truncate text-[11px] ${Number(i) === 1 ? 'font-semibold text-[#0F172A]' : 'text-[#475569]'}`}>{lab}</span>
                    <Bar value={levelHist[Number(i)]} max={cellsWithBulletin.length} color={RISK_COLORS[Number(i) + 2]}
                      label={`${levelHist[Number(i)]}/${cellsWithBulletin.length}`} />
                  </div>
                ))}
                <div className="text-[10px] leading-snug text-[#64748B]">
                  Trong {cellsWithBulletin.length} điểm nhiệt có bản tin tối hôm trước, bao nhiêu điểm rơi vào ô đã được dự báo ở mức đó.
                </div>
              </div>
            ) : (
              <Empty>Chưa có bản tin tối hôm trước cho các điểm này.</Empty>
            )}
          </Card>
          <div className="grid min-h-0 min-w-0 grid-cols-2 gap-2 max-lg:h-[60dvh]">
            <Card bodyRef={passRef} title="Theo lượt bay" help="Vệ tinh bay qua Việt Nam vài lần mỗi ngày. Mỗi dòng là một lần bay qua và số điểm nhiệt nó thấy. Bấm để bản đồ bay tới.">
              {passPager.view.map((r) => (
                <button key={r.key} type="button" onClick={() => setFocus({ lat: r.lat, lon: r.lon, zoom: 7 })}
                  className="block w-full border-t border-[#EEF2F7] py-1 text-left text-[11px] first:border-0 hover:bg-[#F1F5F9]">
                  <div className="font-semibold">{r.sat}</div>
                  <div className="text-[#64748B]">{r.time.slice(5, 16)} · <b className="text-[#0F172A]">{r.n}</b> điểm</div>
                </button>
              ))}
              {passPager.bar}
            </Card>
            <Card bodyRef={hpRef} title="Theo tỉnh" help="Số điểm nhiệt theo tỉnh trong khung giờ đang chọn.">
              {provPager.view.map(([p, n]) => (
                <div key={p} className="flex justify-between border-t border-[#EEF2F7] py-1 text-[11px] first:border-0">
                  <span className="truncate">{p}</span><b className="font-mono-num">{n}</b>
                </div>
              ))}
              {provPager.bar}
            </Card>
          </div>
        </div>
      </div>
    </div>
  )
}

// ------------------------------------------------------------------------------------------------ Theo tỉnh
function ProvinceTable({ rows, dates }: { rows: V4ProvinceMatrix['provinces']; dates: string[] }) {
  return (
    <table className="w-full table-fixed text-[11px]">
      <thead>
        <tr className="text-[#64748B]">
          <th className="w-[26%] text-left font-medium">Tỉnh</th>
          {dates.map((d) => <th key={d} className="font-medium">{dayLabel(d).split(' ')[1]}</th>)}
          <th className="font-medium">7 ngày</th>
          <th className="w-[13%] font-medium" title="Số ô cấp Nesterov ≥ III (Kiểm lâm mô phỏng, không phải bản tin chính thức) tại ngày as-of">KL ≥III</th>
        </tr>
      </thead>
      <tbody>
        {rows.map((r) => (
          <tr key={r.province} className="border-t border-[#EEF2F7]">
            <td className="truncate py-[1px] pr-1">{r.province}</td>
            {r.days.map((d) => (
              <td key={d.lead} className="px-[1px] text-center">
                <div className="h-[16px] rounded-sm font-mono-num leading-[16px]"
                  title={`P cao nhất ${pct(d.p_max, 1)} · ${RISK_LABELS[d.level]}`}
                  style={{ background: d.level >= 2 ? RISK_COLORS[d.level] : '#F1F5F9', color: d.level >= 4 ? 'white' : '#0F172A', opacity: d.level >= 2 ? 0.9 : 1 }}>
                  {d.alerts || ''}
                </div>
              </td>
            ))}
            <td className="text-center font-mono-num font-semibold">{r.alerts_7d}</td>
            <td className="text-center font-mono-num text-[#64748B]">{r.nesterov_ge3}</td>
          </tr>
        ))}
      </tbody>
    </table>
  )
}

export function ProvincesPage() {
  const pm = useLoad(() => apiV4.provinceMatrix(), [])
  const [q, setQ] = useState('')
  if (!pm.data) return <LoadState err={pm.err} rows={14} />
  const qq = fold(q.trim())
  const rows = pm.data.provinces.filter((r) => !qq || fold(r.province).includes(qq))
  const half = Math.ceil(rows.length / 2)
  return (
    <div className="grid min-h-0 grid-rows-[minmax(0,1fr)_auto] gap-2 lg:h-full">
      <div className="grid min-h-0 grid-cols-1 gap-3 lg:grid-cols-2">
        <Card title={`34 tỉnh × 7 ngày tới (bản tin ${pm.data.as_of}) — số trong ô = số ô 0,1° vượt ngưỡng cảnh báo; màu = mức cao nhất trong tỉnh`}
          help="Mỗi hàng là một tỉnh, mỗi cột là một ngày. Số = bao nhiêu ô lưới 0,1° của tỉnh vượt ngưỡng cảnh báo hôm đó (trống = 0). Màu = mức nguy cơ cao nhất trong tỉnh hôm đó. KL ≥III = số ô Kiểm lâm mô phỏng (Nesterov) xếp cấp III trở lên (để đối chiếu, không phải bản tin chính thức).">
          <ProvinceTable rows={rows.slice(0, half)} dates={pm.data.dates} />
        </Card>
        <Card title="(tiếp)">
          <ProvinceTable rows={rows.slice(half)} dates={pm.data.dates} />
        </Card>
      </div>
      <div className="flex flex-wrap items-center justify-between gap-2 rounded-2xl border border-[#EEF0F3] bg-white px-3 py-1.5 shadow-sm">
        <label className="flex items-center gap-1.5 rounded-xl border border-[#E5E7EB] bg-[#F9FAFB] px-2.5 py-1 focus-within:border-[#0B3D2E]">
          <Search className="h-3.5 w-3.5 text-[#9CA3AF]" />
          <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Tìm tỉnh…" aria-label="Tìm tỉnh"
            className="w-32 bg-transparent text-[12px] outline-none placeholder:text-[#9CA3AF]" />
        </label>
        <RiskLegend />
        <span className="text-[11px] text-[#64748B]">
          KL ≥III = số ô có rừng ở cấp nguy cơ Nesterov ≥ III (Kiểm lâm mô phỏng theo cách cảnh báo của pcccr.vn, không phải bản tin chính thức) để đối chiếu:
          toàn quốc {num(pm.data.totals.nesterov_ge3)} ô so với {pm.data.totals.alerts_per_lead[0]} ô mô hình cảnh báo ngày mai.
        </span>
      </div>
    </div>
  )
}
