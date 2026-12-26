// Lớp phụ của bản đồ chính: ranh giới 34 tỉnh/thành, khu bảo tồn, điểm quan tâm, và vùng có cây che phủ của tỉnh vừa bấm.
// Mọi lớp vẽ ở pane riêng không nhận chuột, nên rê và bấm vào ô dự báo vẫn chạy như cũ. Tỉnh được chọn bằng cách
// kiểm toạ độ bấm nằm trong đa giác nào, không đặt đa giác nào lên trên để bắt chuột.
import React, { useCallback, useEffect, useRef, useState } from 'react'
import L from 'leaflet'
import { Loader2, MapPin, MousePointerClick, X } from 'lucide-react'
import { findAt, loadForest, loadProtected, loadProvinces, type ForestProps, type OffshoreProps, type ProtectedProps, type ProvinceProps } from '../lib/layers'
import { RISK_LABELS } from '../lib/apiV4'
import { useAuth, useBookmarks } from './session'
import type { MapCell } from './MapCanvas'
import { num, pct } from './ui'

const STYLE = {
  border: { color: '#1F2937', weight: 0.9, opacity: 0.6, fill: false },
  offshore: { color: '#1F2937', weight: 0.9, opacity: 0.6, dashArray: '4 4', fill: false },
  halo: { color: '#FFFFFF', weight: 6, opacity: 0.9, fill: false },
  picked: { color: '#0B3D2E', weight: 2.6, opacity: 1, fill: false },
  // xanh ô-liu và viền xanh rêu: khác hẳn xanh ngọc của mức "Thấp" và cam/đỏ của nguy cơ cháy
  forest: { stroke: false, fillColor: '#5F7F1E', fillOpacity: 0.42 },
  protected: { color: '#14532D', weight: 1.5, opacity: 0.95, dashArray: '5 3', fillColor: '#166534', fillOpacity: 0.1 },
} satisfies Record<string, L.PathOptions>

const PIN_COLOR = '#1D4ED8'
const PANES: Array<[string, number]> = [['vnf-forest', 380], ['vnf-protected', 385], ['vnf-borders', 420], ['vnf-picked', 425]]
const renderers = new WeakMap<L.Map, Record<string, L.Renderer>>()
function rendererOf(map: L.Map, pane: string): L.Renderer {
  let r = renderers.get(map)
  if (!r) {
    r = {}
    PANES.forEach(([name, z]) => {
      const p = map.createPane(name)
      p.style.zIndex = String(z)
      p.style.pointerEvents = 'none'
      r![name] = L.canvas({ pane: name, padding: 0.3 })
    })
    renderers.set(map, r)
  }
  return r[pane]
}

/** Thêm một GeoJSON vào pane riêng; trả về hàm gỡ. */
function draw(map: L.Map, pane: string, data: GeoJSON.GeoJsonObject, style: L.PathOptions | L.StyleFunction) {
  const layer = L.geoJSON(data, { pane, renderer: rendererOf(map, pane), interactive: false, style } as L.GeoJSONOptions).addTo(map)
  return () => {
    layer.remove()
  }
}

/** Khung chữ cho tooltip/popup: gán bằng textContent nên tên do người dùng nhập hay lấy từ OSM không thể chèn mã HTML. */
function textBox(lines: Array<[string, 'b' | 'p' | 'small']>): HTMLElement {
  const box = document.createElement('div')
  box.style.width = 'max-content'
  box.style.maxWidth = '240px'
  box.style.whiteSpace = 'normal'
  lines.forEach(([t, kind]) => {
    if (!t) return
    const el = document.createElement('div')
    el.textContent = t
    if (kind === 'b') el.style.fontWeight = '700'
    if (kind === 'small') Object.assign(el.style, { color: '#4B5563', fontSize: '11px' })
    box.append(el)
  })
  return box
}

const protectedText = (p: ProtectedProps) => textBox([
  [p.name, 'b'],
  [`${p.category} · ${num(p.km2, p.km2 < 100 ? 1 : 0)} km² · ${p.provinces.join(', ')}`, 'p'],
  [`Tên và ranh giới theo OpenStreetMap${p.review ? '; thông tin này đang chờ soát lại' : ''}`, 'small'],
])

/** Dưới mức phóng to này một tỉnh chỉ còn vài chục điểm ảnh, khó thấy vùng cây che phủ. */
const FAR_ZOOM = 7.5
const PREF_KEY = 'vnfire_map_layers_v2'
interface Prefs { borders: boolean; protected: boolean; marks: boolean; pick: boolean }
// Ghim điểm quan tâm mặc định tắt ở các bản đồ dự báo; trang Điểm quan tâm luôn mở với ghim và chế độ chọn bật (không ghi nhớ).
const DEFAULT_PREFS: Prefs = { borders: true, protected: false, marks: false, pick: true }
function readPrefs(): Prefs {
  try {
    const x = JSON.parse(localStorage.getItem(PREF_KEY) ?? '{}') as Partial<Prefs>
    return { ...DEFAULT_PREFS, ...Object.fromEntries(Object.entries(x).filter(([k, v]) => k in DEFAULT_PREFS && typeof v === 'boolean')) }
  } catch {
    return DEFAULT_PREFS
  }
}

interface Picked {
  lat: number
  lon: number
  province: ProvinceProps | null
  /** Bấm vào vùng biển quanh Trường Sa. */
  offshore: OffshoreProps | null
  protectedArea: ProtectedProps | null
  cell: MapCell | null
}

export const coord = (v: number) => v.toFixed(4).replace('.', ',')

export function MapTools({ map, cells, province, bookmarksPage, hasLegend, onChip }: {
  map: L.Map
  cells: MapCell[]
  /** Tỉnh được chọn từ bên ngoài (vd. bấm một dòng của bảng tỉnh). */
  province?: { name: string } | null
  bookmarksPage: boolean
  /** Có chú giải ở góc dưới trái: thẻ tỉnh đứng ngay phía trên nó. */
  hasLegend: boolean
  /** Thẻ tỉnh đang mở hay không. */
  onChip: (open: boolean) => void
}) {
  const { bookmarksOn } = useAuth()
  const [prefs, setPrefs] = useState<Prefs>(() => (bookmarksPage ? { ...readPrefs(), marks: true, pick: true } : readPrefs()))
  const set = (p: Partial<Prefs>) => {
    setPrefs((x) => ({ ...x, ...p }))
    const keep = bookmarksPage ? { ...p, marks: undefined, pick: undefined } : p
    try {
      localStorage.setItem(PREF_KEY, JSON.stringify({ ...readPrefs(), ...JSON.parse(JSON.stringify(keep)) }))
    } catch {
      // chỉ mất phần ghi nhớ lựa chọn
    }
  }
  const showPins = bookmarksOn && prefs.marks
  const [err, setErr] = useState<string | null>(null)
  const [picked, setPicked] = useState<Picked | null>(null)
  const [forest, setForest] = useState<ForestProps | null>(null)
  const [forestErr, setForestErr] = useState<string | null>(null)
  const marks = useBookmarks()
  const cellsRef = useRef(cells)
  cellsRef.current = cells

  // ── ranh giới tỉnh
  useEffect(() => {
    if (!prefs.borders) return
    let off: (() => void) | null = null
    let alive = true
    loadProvinces().then((fc) => {
      if (alive) off = draw(map, 'vnf-borders', fc, (f) => (f?.properties.kind === 'offshore' ? STYLE.offshore : STYLE.border))
    }).catch(() => alive && setErr('Chưa tải được ranh giới tỉnh'))
    return () => {
      alive = false
      off?.()
    }
  }, [map, prefs.borders])

  // ── khu bảo tồn + tên khi rê chuột
  useEffect(() => {
    if (!prefs.protected) return
    let off: (() => void) | null = null
    let alive = true
    const tip = L.tooltip({ direction: 'bottom', offset: [0, 14], opacity: 1 })
    let frame = 0
    let shown = 0
    const hide = () => {
      cancelAnimationFrame(frame)
      tip.remove()
      shown = 0
    }
    let move: ((e: L.LeafletMouseEvent) => void) | null = null
    loadProtected().then((fc) => {
      if (!alive) return
      off = draw(map, 'vnf-protected', fc, STYLE.protected)
      move = (e) => {
        cancelAnimationFrame(frame)
        frame = requestAnimationFrame(() => {
          const f = findAt(fc, e.latlng.lat, e.latlng.lng)
          if (!f) return hide()
          tip.setLatLng(e.latlng)
          if (shown !== f.properties.osm_id) tip.setContent(protectedText(f.properties))
          if (!shown) tip.addTo(map)
          shown = f.properties.osm_id
        })
      }
      map.on('mousemove', move)
      map.on('mouseout', hide)
    }).catch(() => alive && setErr('Chưa tải được lớp khu bảo tồn'))
    return () => {
      alive = false
      if (move) map.off('mousemove', move)
      map.off('mouseout', hide)
      hide()
      off?.()
    }
  }, [map, prefs.protected])

  // ── bấm bản đồ: tìm tỉnh, khu bảo tồn và ô dự báo tại điểm bấm
  const showProtected = useRef(prefs.protected)
  showProtected.current = prefs.protected
  const canSave = useRef(bookmarksOn)
  canSave.current = bookmarksOn
  useEffect(() => {
    if (!prefs.pick) return
    let last = 0
    const onClick = async (e: L.LeafletMouseEvent) => {
      const { lat, lng: lon } = e.latlng
      const turn = ++last
      const cell = cellsRef.current.filter((c) => Math.abs(c.lat - lat) <= c.half && Math.abs(c.lon - lon) <= c.half).sort((a, b) => a.half - b.half)[0] ?? null
      try {
        const [pv, pa] = await Promise.all([loadProvinces(), showProtected.current ? loadProtected() : null])
        if (turn !== last) return
        const p = findAt(pv, lat, lon)?.properties ?? null
        const protectedArea = pa ? findAt(pa, lat, lon)?.properties ?? null : null
        // Bấm ngoài biển mà không lưu được điểm thì thẻ chẳng có gì để nói
        if (!p && !protectedArea && !cell && !canSave.current) return setPicked(null)
        setPicked({ lat, lon, cell, province: p?.kind === 'province' ? p : null, offshore: p?.kind === 'offshore' ? p : null, protectedArea })
      } catch {
        if (turn === last) setErr('Chưa tải được ranh giới tỉnh')
      }
    }
    map.on('click', onClick)
    return () => {
      last = -1
      map.off('click', onClick)
    }
  }, [map, prefs.pick])

  // ── chọn tỉnh từ bảng bên cạnh
  const pickOn = useRef(prefs.pick)
  pickOn.current = prefs.pick
  useEffect(() => {
    if (!province || !pickOn.current) return
    let alive = true
    loadProvinces().then((fc) => {
      const f = fc.features.find((x) => x.properties.kind === 'province' && x.properties.name === province.name)
      if (alive && f?.properties.kind === 'province') {
        const [lon, lat] = f.properties.centroid
        setPicked({ lat, lon, province: f.properties, offshore: null, protectedArea: null, cell: null })
      }
    }).catch(() => undefined)
    return () => {
      alive = false
    }
  }, [province])

  // ── tỉnh đang chọn: viền nổi + tải riêng lớp cây che phủ của tỉnh đó
  const slug = picked?.province?.slug ?? null
  useEffect(() => {
    setForest(null)
    setForestErr(null)
    if (!slug) return
    let alive = true
    const off: Array<() => void> = []
    loadProvinces().then((fc) => {
      const f = fc.features.find((x) => x.properties.kind === 'province' && x.properties.slug === slug)
      if (!alive || !f) return
      off.push(draw(map, 'vnf-picked', f, STYLE.halo), draw(map, 'vnf-picked', f, STYLE.picked))
    }).catch(() => undefined)
    loadForest(slug).then((fc) => {
      if (!alive) return
      off.push(draw(map, 'vnf-forest', fc, STYLE.forest))
      setForest(fc.features[0].properties)
    }).catch(() => alive && setForestErr('Chưa tải được vùng có cây che phủ, bạn bấm lại tỉnh để thử lại.'))
    return () => {
      alive = false
      off.forEach((f) => f())
    }
  }, [map, slug])

  // ── đưa tỉnh vừa chọn vào phần bản đồ không bị thẻ che, nếu đang xem quá xa; bỏ chọn thì về khung nhìn trước đó
  const before = useRef<{ center: L.LatLng; zoom: number } | null>(null)
  const bbox = picked?.province?.bbox ?? null
  useEffect(() => {
    if (!bbox) return
    const far = map.getZoom() < FAR_ZOOM
    if (far && !before.current) before.current = { center: map.getCenter(), zoom: map.getZoom() }
    if (!far && !province) return
    // chờ một nhịp để đè lên lệnh bay theo toạ độ của trang (khi chọn tỉnh từ bảng)
    const t = window.setTimeout(() => {
      map.eachLayer((l) => l.closeTooltip()) // chú thích của điểm vừa bấm không treo lại khi bản đồ bay đi
      const wide = map.getSize().x > 560
      map.flyToBounds([[bbox[1], bbox[0]], [bbox[3], bbox[2]]], { paddingTopLeft: wide ? [320, 48] : [12, 60], paddingBottomRight: [16, 24], maxZoom: 9, duration: 0.6 })
    }, 0)
    return () => window.clearTimeout(t)
  }, [map, bbox, province])
  const close = useCallback(() => {
    setPicked(null)
    const b = before.current
    before.current = null
    if (b) map.flyTo(b.center, b.zoom, { duration: 0.6 })
  }, [map])
  useEffect(() => {
    // người dùng tự kéo bản đồ đi chỗ khác rồi thì lúc bỏ chọn không kéo họ về nữa
    const moved = () => {
      before.current = null
    }
    map.on('dragstart', moved)
    return () => {
      map.off('dragstart', moved)
    }
  }, [map])
  const isPicked = picked !== null
  useEffect(() => {
    if (!isPicked) return
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && close()
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [isPicked, close])

  // ── chấm nhỏ ở đúng chỗ vừa bấm
  useEffect(() => {
    if (!picked) return
    const dot = L.circleMarker([picked.lat, picked.lon], { renderer: rendererOf(map, 'vnf-picked'), pane: 'vnf-picked', radius: 4, color: '#FFFFFF', weight: 2, fillColor: PIN_COLOR, fillOpacity: 1, interactive: false }).addTo(map)
    return () => {
      dot.remove()
    }
  }, [map, picked])

  // ── ghim điểm quan tâm
  const pins = useRef(new Map<string, L.Marker>())
  useEffect(() => {
    if (!showPins) return
    const group = L.layerGroup().addTo(map)
    marks.items.forEach((b) => {
      const m = L.marker([b.lat, b.lon], {
        title: b.label,
        alt: `Điểm quan tâm: ${b.label}`,
        icon: L.divIcon({
          className: '', iconSize: [22, 28], iconAnchor: [11, 27], popupAnchor: [0, -24],
          html: `<svg width="22" height="28" viewBox="0 0 22 28" aria-hidden="true"><path d="M11 27C11 27 20.5 17 20.5 10.5a9.5 9.5 0 1 0-19 0C1.5 17 11 27 11 27Z" fill="${PIN_COLOR}" stroke="#fff" stroke-width="1.5"/><circle cx="11" cy="10.5" r="3.6" fill="#fff"/></svg>`,
        }),
      })
      m.bindPopup(() => textBox([[b.label, 'b'], [[b.province, `${coord(b.lat)} ; ${coord(b.lon)}`].filter(Boolean).join(' · '), 'p'], [b.note, 'small']]), { autoPanPaddingTopLeft: [10, 52] })
      m.addTo(group)
      pins.current.set(b.id, m)
    })
    return () => {
      pins.current.clear()
      group.remove()
    }
  }, [map, marks.items, showPins])

  // ── mở thông tin điểm vừa bấm trong danh sách
  const { active } = marks
  useEffect(() => {
    if (!active || !bookmarksPage) return
    if (!prefs.marks) return set({ marks: true })
    const t = window.setTimeout(() => pins.current.get(active.id)?.openPopup(), 650) // chờ bản đồ bay tới nơi
    return () => window.clearTimeout(t)
  }, [active, prefs.marks])

  // bấm, cuộn trong khung công cụ không được lọt xuống bản đồ
  const guard = useCallback((el: HTMLDivElement | null) => {
    if (el) {
      L.DomEvent.disableClickPropagation(el)
      L.DomEvent.disableScrollPropagation(el)
    }
  }, [])

  useEffect(() => {
    onChip(isPicked)
    return () => onChip(false)
  }, [isPicked, onChip])

  return (
    <>
      <div ref={guard} role="group" aria-label="Lớp bản đồ" className="absolute right-2.5 top-2.5 z-[500] flex max-w-[calc(100%-64px)] flex-wrap items-center gap-x-2 sm:gap-x-3 gap-y-0.5 rounded-xl border border-[#E5E7EB] bg-white/95 px-2.5 py-1.5 text-[11.5px] font-medium text-[#1F2937] shadow-[0_8px_24px_-10px_rgba(17,24,39,0.25)] backdrop-blur-sm">
        <LayerCheck checked={prefs.borders} onChange={(borders) => set({ borders })} swatch={<span className="h-0 w-3.5 border-t-[1.5px] border-[#4B5563]" />}
          title="Ranh giới 34 tỉnh/thành sau sắp xếp 07/2025, theo OpenStreetMap; đường bờ biển lấy theo ảnh vệ tinh. Bấm vào một tỉnh để xem vùng có cây che phủ." short="34 tỉnh">34 tỉnh/thành</LayerCheck>
        <LayerCheck checked={prefs.protected} onChange={(v) => set({ protected: v })} swatch={<span className="h-3 w-3.5 rounded-[3px] border-[1.5px] border-dashed border-[#14532D] bg-[#166534]/10" />}
          title="Vườn quốc gia và khu bảo tồn có trên OpenStreetMap, từ 1 km². Rê chuột trên bản đồ để xem tên." short="Khu bảo tồn">Vườn quốc gia, khu bảo tồn</LayerCheck>
        {bookmarksOn && <LayerCheck checked={prefs.marks} onChange={(v) => set({ marks: v })} swatch={<MapPin className="h-3.5 w-3.5" style={{ color: PIN_COLOR }} />}
          title="Các điểm bạn đã lưu. Bấm bản đồ rồi chọn “Lưu điểm này” để thêm." short="Điểm lưu">Điểm quan tâm ({marks.items.length})</LayerCheck>}
        <span className="hidden h-4 w-px bg-[#D1D5DB] sm:block" aria-hidden />
        <LayerCheck checked={prefs.pick} onChange={(pick) => { set({ pick }); if (!pick) close() }} swatch={<MousePointerClick className="h-3.5 w-3.5 text-[#0B3D2E]" />}
          title={`Bật: bấm vào một tỉnh để xem vùng có cây che phủ${bookmarksOn ? ' và lưu điểm' : ''}; Esc để bỏ chọn. Tắt: bấm bản đồ không mở thẻ nào.`} short="Bấm chọn">Bấm chọn vùng</LayerCheck>
        {err && <div role="alert" className="w-full text-[11px] text-[#B45309]">{err}</div>}
      </div>
      {picked && prefs.pick && <PickedChip hasLegend={hasLegend} canSave={bookmarksOn} key={`${picked.lat}|${picked.lon}`} p={picked} forest={forest} forestErr={forestErr} onClose={close} />}
    </>
  )
}

function LayerCheck({ checked, onChange, swatch, title, short, children }: { checked: boolean; onChange: (v: boolean) => void; swatch: React.ReactNode; title: string; short: string; children: React.ReactNode }) {
  return (
    <label className="flex cursor-pointer items-center gap-1" title={title}>
      <input type="checkbox" className="accent-[#0B3D2E]" checked={checked} onChange={(e) => onChange(e.target.checked)} />
      <span className="hidden w-3.5 shrink-0 items-center justify-center sm:flex">{swatch}</span>
      <span className="sm:hidden" aria-hidden>{short}</span>
      <span className="sr-only sm:not-sr-only">{children}</span>
    </label>
  )
}

/** Thẻ của điểm vừa bấm: tỉnh, cây che phủ, khu bảo tồn, ô dự báo, và nút lưu điểm. */
function PickedChip({ p, hasLegend, canSave, forest, forestErr, onClose }: { p: Picked; hasLegend: boolean; canSave: boolean; forest: ForestProps | null; forestErr: string | null; onClose: () => void }) {
  const marks = useBookmarks()
  const [naming, setNaming] = useState(false)
  const [label, setLabel] = useState(p.protectedArea?.name ?? (p.province ? `Điểm ở ${p.province.name}` : 'Điểm đã chọn'))
  const [msg, setMsg] = useState<{ ok: boolean; text: string } | null>(null)
  const [busy, setBusy] = useState(false)
  const guard = useCallback((el: HTMLDivElement | null) => {
    if (el) {
      L.DomEvent.disableClickPropagation(el)
      L.DomEvent.disableScrollPropagation(el)
    }
  }, [])
  const save = async (e: React.FormEvent) => {
    e.preventDefault()
    if (!label.trim()) return
    setBusy(true)
    try {
      await marks.add({ label: label.trim(), lat: Number(p.lat.toFixed(5)), lon: Number(p.lon.toFixed(5)), province: p.province?.name ?? (p.offshore ? 'Khánh Hòa' : null), note: '' })
      setNaming(false)
      setMsg({ ok: true, text: marks.mode === 'account' ? 'Đã lưu vào tài khoản.' : 'Đã lưu trên trình duyệt này.' })
    } catch (x) {
      setMsg({ ok: false, text: (x as Error).message })
    } finally {
      setBusy(false)
    }
  }
  const title = p.province?.name ?? p.offshore?.name ?? 'Ngoài ranh giới tỉnh'
  return (
    <div ref={guard} className={`scroll-slim absolute left-14 top-[68px] z-[500] max-h-[calc(100%-76px)] w-[250px] max-w-[calc(100%-66px)] overflow-y-auto rounded-xl sm:top-auto sm:max-h-[calc(100%-140px)] ${hasLegend ? 'sm:bottom-[92px]' : 'sm:bottom-8'} border border-[#E5E7EB] bg-white/95 px-2.5 py-2 text-[11.5px] leading-snug text-[#1F2937] shadow-[0_8px_24px_-10px_rgba(17,24,39,0.3)] backdrop-blur-sm`} data-testid="province-chip">
      <div className="flex items-start gap-1.5">
        <b className="min-w-0 flex-1 text-[13px]">{title}</b>
        <button type="button" onClick={onClose} className="-mr-1 inline-flex shrink-0 items-center gap-0.5 rounded-md px-1 text-[11px] font-semibold text-[#4B5563] hover:bg-[#F3F4F6]"><X className="h-3 w-3" /> Bỏ chọn</button>
      </div>
      {p.province && (
        <div className="mt-1 rounded-lg bg-[#F4F7EC] px-2 py-1">
          {forest ? (
            <>
              <span className="mr-1 inline-block h-2.5 w-2.5 rounded-[3px] align-[-1px]" style={{ background: '#5F7F1E', opacity: 0.65 }} />
              Vùng có cây che phủ theo vệ tinh (ESA WorldCover 10 m): khoảng <b>{num(Math.round(forest.tree_km2 / 10) * 10)} km²</b>, {pct(forest.tree_share, 0)} diện tích đất.
              <div className="mt-0.5 text-[10.5px] text-[#4B5563]">Có thể gồm rừng trồng, cao su, cây ăn quả; không phải ranh giới rừng quy hoạch nhà nước.</div>
            </>
          ) : forestErr ? <span className="text-[#B45309]">{forestErr}</span> : <span className="flex items-center gap-1.5 text-[#4B5563]"><Loader2 className="h-3 w-3 animate-spin" /> Đang tải vùng có cây che phủ…</span>}
        </div>
      )}
      {p.offshore && <div className="mt-1 text-[10.5px] text-[#4B5563]">{p.offshore.note}</div>}
      {p.protectedArea && <div className="mt-1">Trong <b>{p.protectedArea.name}</b> ({num(p.protectedArea.km2, 0)} km²)</div>}
      {p.cell && <div className="mt-1">Ô dự báo: {p.cell.p !== undefined && <><b>{pct(p.cell.p, 1)}</b> · </>}{RISK_LABELS[p.cell.level]}</div>}
      {canSave && <div className="mt-1.5 flex items-center gap-1.5 border-t border-[#EEF0F3] pt-1.5">
        {naming ? (
          <form onSubmit={save} className="flex w-full items-center gap-1">
            <input autoFocus value={label} onChange={(e) => setLabel(e.target.value)} maxLength={80} aria-label="Tên điểm" className="min-w-0 flex-1 rounded-md border border-[#D1D5DB] px-1.5 py-1 outline-none focus:border-[#0B3D2E]" />
            <button type="submit" disabled={busy || !label.trim()} className="rounded-md bg-[#0B3D2E] px-2 py-1 font-semibold text-white disabled:opacity-50">Lưu</button>
          </form>
        ) : (
          <>
            <span className="font-mono-num text-[10.5px] text-[#4B5563]">{coord(p.lat)} ; {coord(p.lon)}</span>
            {!msg?.ok && (
              <button type="button" onClick={() => { setNaming(true); setMsg(null) }} className="ml-auto inline-flex items-center gap-1 rounded-md bg-[#0B3D2E] px-2 py-1 font-semibold text-white hover:bg-[#0F5640]">
                <MapPin className="h-3 w-3" /> Lưu điểm này
              </button>
            )}
          </>
        )}
      </div>}
      {msg && <div role="status" className={`mt-1 ${msg.ok ? 'text-[#047857]' : 'text-[#B91C1C]'}`}>{msg.text}</div>}
    </div>
  )
}
