// Bản đồ Leaflet lấp đầy khung cha (không cuộn trang). Các lớp được truyền qua props, vẽ lại khi props đổi.
import React, { useEffect, useRef, useState } from 'react'
import L from 'leaflet'
import { BASEMAP_ATTRIBUTION, BASEMAP_LIGHT_LABELS_URL, BASEMAP_LIGHT_URL, DATA_ATTRIBUTION, compactLabelsWhenFar } from '../lib/basemap'
import { RISK_COLORS, RISK_GRADIENT, RISK_LABELS, RISK_TEXT, type V4Hotspot } from '../lib/apiV4'
import { MapTools } from './mapLayers'
import { pct } from './ui'

export interface MapCell {
  id: string
  lat: number
  lon: number
  half: number // nửa cạnh ô (độ): 0,05 cho 0,1°; 0,025 cho 0,05°; 0,005 cho 1 km
  level: number // 1..5
  p?: number
  tip?: string
  ring?: boolean // viền đậm (danh sách tuần tra / top hindcast)
  /** Tuỳ chọn (trang Bản đồ đánh giá): ghi đè màu nền / viền / độ dày / độ đậm. Không truyền = như cũ theo mức. */
  fill?: string
  stroke?: string
  weight?: number
  fillOpacity?: number
}

export interface MapPoint {
  lat: number
  lon: number
  color: string
  radius?: number
  tip?: string
  /** Lửa mạnh: chấm cam viền trắng có quầng sáng. */
  strong?: boolean
  /** Tuỳ chọn: màu / độ dày viền (mặc định viền trắng). */
  stroke?: string
  weight?: number
}

/** Màu điểm nhiệt theo thời gian kể từ lúc phát hiện. Trung tính (đen/xám) để không lẫn với thang màu DỰ BÁO. */
export const HOTSPOT_AGE_COLORS = { h12: '#111827', h24: '#6B7280', older: '#A8AFBA' }
export const FIRE_STRONG_COLOR = '#FF6B35'
/** Ngưỡng "lửa mạnh" theo FRP (MW): từ mức "vừa" trở lên. */
export const STRONG_FRP_MW = 20

/** Loại thảm phủ tại vị trí điểm nhiệt (ESA WorldCover 10 m + Hansen tree cover). */
export const FIRE_CLASS_VI: Record<string, string> = {
  forest: 'rừng / cây bụi rậm',
  wildland: 'cỏ, cây bụi thưa (thảm thực vật tự nhiên, không hẳn là rừng)',
  agro: 'đất nông nghiệp',
  other: 'đất khác',
}

/** Cường độ lửa theo FRP (công suất bức xạ, MW) và bán kính chấm tương ứng. */
export function frpClass(frp: number | null | undefined): { label: string; radius: number } {
  if (frp == null || Number.isNaN(frp)) return { label: 'không rõ cường độ', radius: 4 }
  const radius = Math.max(3, Math.min(11, 3 + 2.6 * Math.log10(1 + frp)))
  const label = frp < 5 ? 'rất nhỏ' : frp < 20 ? 'nhỏ' : frp < 100 ? 'vừa' : 'lớn'
  return { label, radius }
}

export function hotspotPoints(points: V4Hotspot[]): MapPoint[] {
  // Vẽ điểm cũ trước, điểm mới và lửa mạnh sau cùng (nằm trên).
  const order = (h: V4Hotspot) => ((h.frp ?? 0) >= STRONG_FRP_MW ? 1e6 : 0) - h.age_hours
  return [...points].sort((a, b) => order(a) - order(b)).map((h) => {
    const f = frpClass(h.frp)
    const strong = (h.frp ?? 0) >= STRONG_FRP_MW
    return {
      lat: h.lat,
      lon: h.lon,
      radius: strong ? 5 : 3,
      strong,
      color: strong ? FIRE_STRONG_COLOR : h.age_hours <= 12 ? HOTSPOT_AGE_COLORS.h12 : h.age_hours <= 24 ? HOTSPOT_AGE_COLORS.h24 : HOTSPOT_AGE_COLORS.older,
      tip:
        `<b>Điểm nhiệt vệ tinh ${h.sensor}</b> (${h.satellite}) · ${h.vn_datetime} giờ VN<br/>` +
        `${h.province || ''} · nền: ${FIRE_CLASS_VI[h.fire_class] ?? 'chưa phân loại'}<br/>` +
        `Cường độ: <b>${f.label}</b>${h.frp != null ? ` (FRP ${h.frp} MW)` : ''} · cách đây ${Math.round(h.age_hours)} giờ<br/>` +
        (h.forecast_level >= 1
          ? `Bản tin tối hôm trước cho ô này: ${RISK_LABELS[h.forecast_level]}${h.forecast_alert ? ' — <b>đã cảnh báo</b>' : ''} (P ${pct(h.forecast_p, 1)})<br/>`
          : '') +
        `<span style="color:#B45309">Vệ tinh đo thấy chỗ nóng bất thường, CHƯA xác minh tại chỗ.<br/>` +
        `Điểm nhỏ thường là đốt rẫy, đốt thực bì; không phải điểm nào cũng là cháy rừng.</span>`,
    }
  })
}

const NO_CELLS: MapCell[] = []

export function MapCanvas({ cells = NO_CELLS, points = [], focus, height = '100%', legend, tools = false, bookmarksPage = false, province }: {
  /** Trang Điểm quan tâm: ghim và chế độ bấm chọn luôn bật khi mở trang. */
  bookmarksPage?: boolean
  /** Bản đồ chính: có công tắc lớp, bấm chọn tỉnh, lưu điểm quan tâm. */
  tools?: boolean
  /** Tỉnh chọn từ bảng bên cạnh (chỉ dùng khi có `tools`). */
  province?: { name: string } | null
  /** Chú giải nổi ở góc dưới trái bản đồ. */
  legend?: React.ReactNode
  cells?: MapCell[]
  points?: MapPoint[]
  focus?: { lat: number; lon: number; zoom?: number } | null
  height?: number | string
}) {
  const el = useRef<HTMLDivElement | null>(null)
  const map = useRef<L.Map | null>(null)
  const cellLayer = useRef<L.LayerGroup | null>(null)
  const pointLayer = useRef<L.LayerGroup | null>(null)
  const [ready, setReady] = useState<L.Map | null>(null)
  const [chipOpen, setChipOpen] = useState(false)

  useEffect(() => {
    if (!el.current || map.current) return
    const m = L.map(el.current, { center: [16.0, 106.3], zoom: 6, minZoom: 5, maxZoom: 14, preferCanvas: true, zoomSnap: 0.25 })
    L.tileLayer(BASEMAP_LIGHT_URL, { attribution: `${BASEMAP_ATTRIBUTION} | ${DATA_ATTRIBUTION}`, maxZoom: 16 }).addTo(m)
    // Nhãn địa danh nằm trên lớp ô dự báo để vẫn đọc được tên khi ô tô màu đậm.
    m.createPane('labels')
    const lp = m.getPane('labels')
    if (lp) {
      lp.style.zIndex = '450'
      lp.style.pointerEvents = 'none'
    }
    L.tileLayer(BASEMAP_LIGHT_LABELS_URL, { pane: 'labels', maxZoom: 16 }).addTo(m)
    const label = (text: string, lat: number, lon: number, anchorY = 19) =>
      L.marker([lat, lon], {
        icon: L.divIcon({ className: 'sovereignty-wrap', html: `<div class="sovereignty-label">${text}</div>`, iconSize: [170, 38], iconAnchor: [85, anchorY] }),
        interactive: false,
      }).addTo(m)
    // Nhãn cố định, không phụ thuộc lớp ranh giới tỉnh (dữ liệu OSM của Đà Nẵng không có đa giác Hoàng Sa).
    label('QĐ. Hoàng Sa<small>TP. Đà Nẵng, Việt Nam</small>', 16.5, 112.0)
    label('QĐ. Trường Sa<small>tỉnh Khánh Hòa, Việt Nam</small>', 10.4, 114.2, 38)
    compactLabelsWhenFar(m)
    cellLayer.current = L.layerGroup().addTo(m)
    pointLayer.current = L.layerGroup().addTo(m)
    map.current = m
    setReady(m)
    // không chạy hiệu ứng lúc khởi tạo: rời trang giữa chừng thì Leaflet báo lỗi trên bản đồ đã gỡ
    m.fitBounds([[8.4, 102.1], [23.4, 109.6]], { animate: false })
    const ro = new ResizeObserver(() => m.invalidateSize())
    ro.observe(el.current)
    return () => {
      ro.disconnect()
      setReady(null)
      m.remove()
      map.current = null
    }
  }, [])

  useEffect(() => {
    const lg = cellLayer.current
    if (!lg) return
    lg.clearLayers()
    cells.forEach((c) => {
      L.rectangle([[c.lat - c.half, c.lon - c.half], [c.lat + c.half, c.lon + c.half]], {
        color: c.stroke ?? (c.ring ? '#111827' : RISK_COLORS[c.level]),
        weight: c.weight ?? (c.ring ? 1.6 : 0.4),
        fillColor: c.fill ?? RISK_COLORS[c.level],
        fillOpacity: c.fillOpacity ?? (c.level >= 4 ? 0.7 : c.level === 3 ? 0.55 : 0.3),
      })
        .bindTooltip(c.tip ?? `${c.id}<br/>P ${pct(c.p, 1)} · ${RISK_LABELS[c.level]}`)
        .addTo(lg)
    })
    // Canvas vẽ theo thứ tự thêm: ô vẽ lại (vd. kéo thanh ngưỡng) không được đè lên điểm đã có.
    pointLayer.current?.eachLayer((l) => (l as L.Path).bringToFront?.())
  }, [cells])

  useEffect(() => {
    const lg = pointLayer.current
    if (!lg) return
    lg.clearLayers()
    points.forEach((p) => {
      if (p.strong) {
        // quầng sáng (canvas không có CSS filter nên vẽ hai vòng mờ)
        L.circleMarker([p.lat, p.lon], { radius: (p.radius ?? 5) + 6, stroke: false, fillColor: p.color, fillOpacity: 0.16, interactive: false }).addTo(lg)
        L.circleMarker([p.lat, p.lon], { radius: (p.radius ?? 5) + 3, stroke: false, fillColor: p.color, fillOpacity: 0.28, interactive: false }).addTo(lg)
      }
      L.circleMarker([p.lat, p.lon], {
        radius: p.radius ?? 3,
        color: p.stroke ?? '#FFFFFF',
        weight: p.weight ?? (p.strong ? 2 : 1),
        fillColor: p.color,
        fillOpacity: 1,
      })
        .bindTooltip(p.tip ?? '')
        .addTo(lg)
    })
  }, [points])

  useEffect(() => {
    if (focus && map.current) map.current.flyTo([focus.lat, focus.lon], focus.zoom ?? 9, { duration: 0.6 })
  }, [focus])

  return (
    <div className="relative w-full" style={{ height }}>
      <div ref={el} className="h-full w-full overflow-hidden rounded-xl" />
      {tools && ready && <MapTools map={ready} cells={cells} province={province} bookmarksPage={bookmarksPage} hasLegend={Boolean(legend)} onChip={setChipOpen} />}
      {legend && (
        // Thẻ tỉnh mở ngay phía trên chú giải: chú giải thu lại còn thang màu để hai khung không đè nhau.
        <div className={`pointer-events-auto absolute bottom-6 left-2.5 z-[500] flex w-max max-w-[260px] flex-col gap-1.5 overflow-hidden rounded-2xl border border-[#E5E7EB] bg-white/95 px-3 py-2.5 shadow-[0_8px_24px_-10px_rgba(17,24,39,0.25)] backdrop-blur-sm ${chipOpen ? 'max-h-[60px]' : ''}`}>
          {legend}
        </div>
      )}
    </div>
  )
}

/** Chú giải dạng dải màu liên tục: Thấp → Trung bình (ngưỡng cảnh báo) → Cao → Rất cao. */
export function RiskLegend({ extra }: { extra?: React.ReactNode }) {
  return (
    <div className="flex flex-col gap-1.5 text-[10px] text-[#64748B]">
      <div>
        <div className="mb-0.5 text-[10.5px] font-semibold text-[#1F2937]">Nguy cơ cháy dự báo (ô vuông)</div>
        <RiskScale />
      </div>
      {extra}
    </div>
  )
}

export function RiskScale({ width = 220 }: { width?: number }) {
  const ticks = [
    { k: 2, at: 0.12, t: 'Thấp' },
    { k: 3, at: 0.45, t: 'TB · cảnh báo' },
    { k: 4, at: 0.7, t: 'Cao' },
    { k: 5, at: 0.95, t: 'Rất cao' },
  ]
  return (
    <div className="flex flex-col" style={{ width }} title="Mức cảnh báo: từ ô Trung bình trở lên là vượt ngưỡng cảnh báo">
      <div className="relative h-2.5 rounded-full ring-1 ring-black/5" style={{ background: RISK_GRADIENT }}>
        {ticks.map((x) => (
          <span key={x.k} className="absolute top-1/2 h-3.5 w-[2px] -translate-y-1/2 rounded bg-white/90" style={{ left: `${x.at * 100}%` }} />
        ))}
      </div>
      <div className="relative h-3.5 leading-none">
        {ticks.map((x) => (
          <span key={x.k} className="absolute top-0.5 -translate-x-1/2 whitespace-nowrap font-medium" style={{ left: `${x.at * 100}%`, color: RISK_TEXT[x.k] }}>
            {x.t}
          </span>
        ))}
      </div>
    </div>
  )
}

/** Chú giải điểm nhiệt vệ tinh: màu xám đậm/nhạt = thời gian kể từ lúc phát hiện; chấm cam viền trắng = lửa mạnh (FRP cao). */
export function HotspotLegend({ maxHours = 72 }: { maxHours?: number }) {
  const items: Array<[string, string]> = [
    [HOTSPOT_AGE_COLORS.h12, '0–12 giờ'],
    [HOTSPOT_AGE_COLORS.h24, '12–24 giờ'],
  ]
  if (maxHours > 24) items.push([HOTSPOT_AGE_COLORS.older, `24–${maxHours} giờ`])
  return (
    <span className="flex flex-wrap items-center gap-x-2.5 gap-y-1 text-[10.5px] text-[#4B5563]"
      title="Điểm nhiệt = vệ tinh NASA đo thấy chỗ nóng bất thường, chưa xác minh tại chỗ. Màu = thời gian kể từ lúc phát hiện; chấm cam viền trắng = lửa mạnh.">
      <span className="w-full font-semibold text-[#1F2937]">Điểm nhiệt vệ tinh (chấm tròn, chưa xác minh)</span>
      {items.map(([c, t]) => (
        <span key={t} className="flex items-center gap-1">
          <span className="inline-block h-[7px] w-[7px] rounded-full ring-1 ring-white" style={{ background: c }} />
          {t}
        </span>
      ))}
      <span className="flex items-center gap-1" title={`Lửa mạnh: FRP (công suất bức xạ của lửa) từ ${STRONG_FRP_MW} MW`}>
        <span className="fire-glow inline-block h-2.5 w-2.5 rounded-full border-2 border-white" style={{ background: FIRE_STRONG_COLOR }} />
        lửa mạnh (FRP ≥ {STRONG_FRP_MW} MW)
      </span>
    </span>
  )
}
