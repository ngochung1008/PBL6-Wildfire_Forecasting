import React, { useEffect, useMemo, useRef, useState } from 'react'
import L from 'leaflet'
import {
  AlertOctagon,
  AlertTriangle,
  Bookmark,
  BookmarkCheck,
  CheckCircle2,
  Droplets,
  Eye,
  Factory,
  Flame,
  Layers,
  MapPin,
  Mountain,
  Satellite,
  ShieldAlert,
  ShieldCheck,
  Trees,
  Wind,
} from 'lucide-react'
import {
  ALERT_META,
  ECOREGION_GROUPS,
  fmtPct,
  getCellHorizonProb,
  getHorizonAlertLevel,
  matchesEcoregionFilter,
  translateTriggerReasons,
} from '../lib/api'
import type { CommercialAlertLevel, ForecastHorizon, GridForecastItem } from '../types/api'

interface TacticalMapTabProps {
  cells: GridForecastItem[]
  horizon: ForecastHorizon
  selectedGridId: string | null
  onSelectGridId: (gridId: string) => void
  watchlist: string[]
  onToggleWatchlist: (gridId: string) => void
  loading: boolean
}

type BaseMapStyle = 'topo' | 'satellite'

const ALERT_ORDER: CommercialAlertLevel[] = ['CRITICAL', 'WARNING', 'WATCH', 'NORMAL']

const KPI_ICON_MAP: Record<
  CommercialAlertLevel,
  {
    iconBg: string
    iconColor: string
    icon: React.ComponentType<{ className?: string }>
  }
> = {
  CRITICAL: {
    iconBg: 'bg-red-50 border border-red-200/80',
    iconColor: 'text-[#B91C1C]',
    icon: AlertOctagon,
  },
  WARNING: {
    iconBg: 'bg-orange-50 border border-orange-200/80',
    iconColor: 'text-[#C2410C]',
    icon: Flame,
  },
  WATCH: {
    iconBg: 'bg-amber-50 border border-amber-200/80',
    iconColor: 'text-[#B45309]',
    icon: Eye,
  },
  NORMAL: {
    iconBg: 'bg-emerald-50 border border-emerald-200/80',
    iconColor: 'text-[#15803D]',
    icon: ShieldCheck,
  },
}

const TILE_LAYERS: Record<BaseMapStyle, { url: string; attribution: string; label: string }> = {
  topo: {
    url: 'https://server.arcgisonline.com/ArcGIS/rest/services/World_Topo_Map/MapServer/tile/{z}/{y}/{x}',
    attribution: 'Tiles &copy; Esri — Địa hình & Thảm thực vật | VNF-AI FireGuard',
    label: 'Địa hình & Rừng',
  },
  satellite: {
    url: 'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}',
    attribution: 'Tiles &copy; Esri — Ảnh Vệ tinh Thực tế | VNF-AI FireGuard',
    label: 'Ảnh Vệ tinh',
  },
}

interface RadialRiskGaugeProps {
  probability: number
  level: CommercialAlertLevel
  horizonLabel: string
}

const RadialRiskGauge: React.FC<RadialRiskGaugeProps> = ({ probability, level, horizonLabel }) => {
  const clamped = Math.max(0, Math.min(1, probability))
  const radius = 46
  const circumference = 2 * Math.PI * radius
  const dashOffset = circumference * (1 - clamped)
  const meta = ALERT_META[level]

  return (
    <div className="flex items-center gap-4 rounded-2xl border border-[#E2E6DF] bg-[#F9FAF7] p-4">
      <div className="relative h-28 w-28 shrink-0">
        <svg className="h-full w-full -rotate-90" viewBox="0 0 112 112">
          <circle cx="56" cy="56" r={radius} fill="none" stroke="#E2E6DF" strokeWidth="10" />
          <circle
            cx="56"
            cy="56"
            r={radius}
            fill="none"
            stroke={meta.hex}
            strokeWidth="10"
            strokeLinecap="round"
            strokeDasharray={circumference}
            strokeDashoffset={dashOffset}
            className="transition-all duration-500 ease-out"
          />
        </svg>
        <div className="absolute inset-0 flex flex-col items-center justify-center text-center">
          <span className={`font-mono-num text-xl font-extrabold leading-none ${meta.text}`}>
            {(clamped * 100).toFixed(1)}%
          </span>
          <span className="mt-1 text-xs font-semibold text-slate-500">{horizonLabel}</span>
        </div>
      </div>

      <div className="min-w-0 flex-1 space-y-1">
        <div className="text-[13px] font-semibold text-slate-500">Điểm Rủi ro Hiệu chỉnh</div>
        <div className={`text-base font-bold leading-snug ${meta.text}`}>{meta.labelVi}</div>
        <p className="text-[13px] leading-relaxed text-slate-600">
          Đã hiệu chỉnh Isotonic và qua 3 cổng vật lý (Nhiên liệu, Mưa, Nhiệt công nghiệp).
        </p>
      </div>
    </div>
  )
}

export const TacticalMapTab: React.FC<TacticalMapTabProps> = ({
  cells,
  horizon,
  selectedGridId,
  onSelectGridId,
  watchlist,
  onToggleWatchlist,
  loading,
}) => {
  const [regionFilter, setRegionFilter] = useState<string>('Tất cả vùng sinh thái')
  const [alertFilter, setAlertFilter] = useState<'ALL' | CommercialAlertLevel>('ALL')
  const [baseMap, setBaseMap] = useState<BaseMapStyle>('topo')

  const mapContainerRef = useRef<HTMLDivElement | null>(null)
  const mapInstanceRef = useRef<L.Map | null>(null)
  const tileLayerRef = useRef<L.TileLayer | null>(null)
  const gridLayerRef = useRef<L.LayerGroup | null>(null)

  const filteredCells = useMemo(() => {
    return cells.filter((c) => {
      if (!matchesEcoregionFilter(c.region, regionFilter)) return false
      const lvl = getHorizonAlertLevel(c, horizon)
      if (alertFilter !== 'ALL' && lvl !== alertFilter) return false
      return true
    })
  }, [cells, regionFilter, alertFilter, horizon])

  const kpiCounts = useMemo(() => {
    const counts: Record<CommercialAlertLevel, number> = {
      CRITICAL: 0,
      WARNING: 0,
      WATCH: 0,
      NORMAL: 0,
    }
    for (const c of cells) {
      if (!matchesEcoregionFilter(c.region, regionFilter)) continue
      counts[getHorizonAlertLevel(c, horizon)] += 1
    }
    return counts
  }, [cells, regionFilter, horizon])

  const selectedCell = useMemo(() => {
    if (!cells.length) return null
    if (selectedGridId) {
      const found = cells.find((c) => c.grid_id === selectedGridId)
      if (found) return found
    }
    return [...cells].sort((a, b) => getCellHorizonProb(b, horizon) - getCellHorizonProb(a, horizon))[0]
  }, [cells, selectedGridId, horizon])

  // Initialize Leaflet map once with free Esri World Topo Map
  useEffect(() => {
    if (!mapContainerRef.current || mapInstanceRef.current) return

    const map = L.map(mapContainerRef.current, {
      center: [16.1, 106.8],
      zoom: 6,
      minZoom: 5,
      maxZoom: 13,
      zoomControl: true,
    })

    const initialLayer = L.tileLayer(TILE_LAYERS.topo.url, {
      attribution: TILE_LAYERS.topo.attribution,
      maxZoom: 18,
    }).addTo(map)
    tileLayerRef.current = initialLayer

    const hoangSaIcon = L.divIcon({
      className: '',
      html: '<div class="sovereignty-label">Quần đảo Hoàng Sa (Việt Nam)</div>',
      iconSize: [200, 26],
      iconAnchor: [100, 13],
    })
    L.marker([16.5, 112.0], { icon: hoangSaIcon, interactive: false }).addTo(map)

    const truongSaIcon = L.divIcon({
      className: '',
      html: '<div class="sovereignty-label">Quần đảo Trường Sa (Việt Nam)</div>',
      iconSize: [205, 26],
      iconAnchor: [102, 13],
    })
    L.marker([10.5, 114.4], { icon: truongSaIcon, interactive: false }).addTo(map)

    gridLayerRef.current = L.layerGroup().addTo(map)
    mapInstanceRef.current = map

    const timer = window.setTimeout(() => map.invalidateSize(), 120)
    const onResize = () => map.invalidateSize()
    window.addEventListener('resize', onResize)

    return () => {
      window.clearTimeout(timer)
      window.removeEventListener('resize', onResize)
      map.remove()
      mapInstanceRef.current = null
      tileLayerRef.current = null
      gridLayerRef.current = null
    }
  }, [])

  // Swap Esri Topo / Esri World Imagery
  useEffect(() => {
    const map = mapInstanceRef.current
    if (!map) return
    if (tileLayerRef.current) {
      map.removeLayer(tileLayerRef.current)
    }
    const cfg = TILE_LAYERS[baseMap]
    const nextTile = L.tileLayer(cfg.url, {
      attribution: cfg.attribution,
      maxZoom: 18,
    })
    nextTile.addTo(map)
    nextTile.bringToBack()
    tileLayerRef.current = nextTile
  }, [baseMap])

  // Render 460 GIS grid cells
  useEffect(() => {
    const layer = gridLayerRef.current
    if (!layer) return
    layer.clearLayers()

    const drawOrder: Record<CommercialAlertLevel, number> = {
      NORMAL: 0,
      WATCH: 1,
      WARNING: 2,
      CRITICAL: 3,
    }
    const sortedForDraw = [...filteredCells].sort(
      (a, b) => drawOrder[getHorizonAlertLevel(a, horizon)] - drawOrder[getHorizonAlertLevel(b, horizon)],
    )

    for (const cell of sortedForDraw) {
      const level = getHorizonAlertLevel(cell, horizon)
      const meta = ALERT_META[level]
      const prob = getCellHorizonProb(cell, horizon)
      const isSelected = selectedCell?.grid_id === cell.grid_id
      const half = 0.123
      const bounds: L.LatLngBoundsExpression = [
        [cell.lat_center - half, cell.lon_center - half],
        [cell.lat_center + half, cell.lon_center + half],
      ]

      const fillOpacity =
        level === 'CRITICAL'
          ? 0.82
          : level === 'WARNING'
            ? 0.65
            : level === 'WATCH'
              ? 0.48
              : 0.12

      const borderColor = isSelected
        ? '#163026'
        : level === 'CRITICAL'
          ? '#FDE68A'
          : level === 'NORMAL'
            ? baseMap === 'satellite'
              ? 'rgba(255,255,255,0.22)'
              : 'rgba(21,128,61,0.30)'
            : meta.hex

      const weight = isSelected
        ? 2.8
        : level === 'CRITICAL'
          ? 2.2
          : level === 'WARNING'
            ? 1.5
            : level === 'WATCH'
              ? 1.1
              : 0.35

      const rect = L.rectangle(bounds, {
        color: borderColor,
        weight,
        fillColor: meta.hex,
        fillOpacity: isSelected ? Math.min(0.92, fillOpacity + 0.18) : fillOpacity,
      })

      rect.bindTooltip(
        `<div style="font-family:'Be Vietnam Pro',sans-serif;font-size:13px;line-height:1.5">
          <div style="font-weight:700;color:#163026">${cell.province} <span style="font-family:'JetBrains Mono',monospace;color:#64748b">(${cell.grid_id})</span></div>
          <div style="color:${meta.hex};font-weight:700">${meta.labelVi} — ${(prob * 100).toFixed(1)}%</div>
          <div style="color:#475569;font-size:12.5px">Rừng: ${(cell.forest_fuel_fraction * 100).toFixed(0)}% · FWI: ${cell.fwi ?? '—'} · FFMC: ${cell.ffmc ?? '—'}</div>
        </div>`,
        { sticky: true, direction: 'top' },
      )

      rect.on('click', () => {
        onSelectGridId(cell.grid_id)
      })

      rect.addTo(layer)

      if (level === 'CRITICAL') {
        const beaconIcon = L.divIcon({
          className: '',
          html: '<div class="critical-beacon-wrap"><div class="critical-beacon-ring"></div><div class="critical-beacon-core"></div></div>',
          iconSize: [18, 18],
          iconAnchor: [9, 9],
        })
        L.marker([cell.lat_center, cell.lon_center], { icon: beaconIcon, interactive: false }).addTo(layer)
      }
    }
  }, [filteredCells, horizon, selectedCell?.grid_id, onSelectGridId, baseMap])

  const selectedLevel = selectedCell ? getHorizonAlertLevel(selectedCell, horizon) : 'NORMAL'
  const selectedProb = selectedCell ? getCellHorizonProb(selectedCell, horizon) : 0
  const isPinned = selectedCell ? watchlist.includes(selectedCell.grid_id) : false
  const triggerBadges = selectedCell ? translateTriggerReasons(selectedCell.trigger_reasons) : []

  const horizonLabel = horizon === 'active' ? 'Kênh A' : `Kênh B ${horizon}`

  const physicalBars = useMemo(() => {
    if (!selectedCell) return []
    const fwi = selectedCell.fwi ?? 0
    const ffmc = selectedCell.ffmc ?? 0
    const vpd = selectedCell.vpd_mean ?? 0
    const dryDays = selectedCell.consecutive_dry_days ?? 0
    const fuelPct = selectedCell.forest_fuel_fraction * 100

    return [
      {
        label: 'Chỉ số thời tiết cháy (FWI)',
        valueText: selectedCell.fwi !== null && selectedCell.fwi !== undefined ? `${fwi.toFixed(1)}` : '—',
        pct: Math.min(100, (fwi / 50) * 100),
        color: fwi >= 30 ? 'bg-[#B91C1C]' : fwi >= 18 ? 'bg-[#C2410C]' : 'bg-[#15803D]',
        icon: Flame,
      },
      {
        label: 'Độ ẩm vật liệu mịn (FFMC)',
        valueText: selectedCell.ffmc !== null && selectedCell.ffmc !== undefined ? `${ffmc.toFixed(1)}` : '—',
        pct: Math.min(100, (ffmc / 101) * 100),
        color: ffmc >= 88 ? 'bg-[#B91C1C]' : ffmc >= 80 ? 'bg-[#B45309]' : 'bg-sky-600',
        icon: Wind,
      },
      {
        label: 'Thâm hụt áp suất hơi (VPD)',
        valueText: selectedCell.vpd_mean !== null && selectedCell.vpd_mean !== undefined ? `${vpd.toFixed(2)} kPa` : '—',
        pct: Math.min(100, (vpd / 3.0) * 100),
        color: vpd >= 1.8 ? 'bg-[#B91C1C]' : vpd >= 1.1 ? 'bg-[#C2410C]' : 'bg-teal-600',
        icon: Droplets,
      },
      {
        label: 'Chuỗi ngày không mưa liên tiếp',
        valueText:
          selectedCell.consecutive_dry_days !== null && selectedCell.consecutive_dry_days !== undefined
            ? `${dryDays.toFixed(0)} ngày`
            : '—',
        pct: Math.min(100, (dryDays / 25) * 100),
        color: dryDays >= 14 ? 'bg-[#B91C1C]' : dryDays >= 7 ? 'bg-[#B45309]' : 'bg-[#15803D]',
        icon: AlertTriangle,
      },
      {
        label: 'Tỷ lệ độ che phủ rừng (Nhiên liệu)',
        valueText: `${fuelPct.toFixed(1)}%`,
        pct: Math.min(100, fuelPct),
        color: fuelPct >= 30 ? 'bg-[#15803D]' : fuelPct >= 15 ? 'bg-[#B45309]' : 'bg-slate-400',
        icon: Trees,
      },
    ]
  }, [selectedCell])

  return (
    <div className="space-y-5">
      {/* 4 Clean Editorial White KPI Cards with Subtle Status Dots & Muted Natural Badges */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        {ALERT_ORDER.map((lvl) => {
          const meta = ALERT_META[lvl]
          const iconCfg = KPI_ICON_MAP[lvl]
          const Icon = iconCfg.icon
          const count = kpiCounts[lvl]
          const active = alertFilter === lvl
          return (
            <button
              key={lvl}
              type="button"
              onClick={() => setAlertFilter(active ? 'ALL' : lvl)}
              className={`group flex items-center justify-between rounded-2xl border bg-white px-5 py-4 text-left shadow-[0_1px_3px_rgba(22,48,38,0.06)] transition-all hover:shadow-md ${
                active ? 'border-[#163026] ring-1 ring-[#163026]/20' : 'border-[#E2E6DF]'
              }`}
            >
              <div className="flex items-center gap-3.5 min-w-0">
                <div className={`flex h-11 w-11 shrink-0 items-center justify-center rounded-xl ${iconCfg.iconBg}`}>
                  <Icon className={`h-5 w-5 ${iconCfg.iconColor}`} />
                </div>
                <div className="min-w-0">
                  <div className="flex items-center gap-2">
                    <span className={`h-2.5 w-2.5 shrink-0 rounded-full ${meta.dot}`} />
                    <span className="truncate text-sm font-bold text-[#1A241F]">{meta.labelVi}</span>
                  </div>
                  <div className="mt-0.5 text-[13px] text-slate-500">Bấm để lọc trên bản đồ</div>
                </div>
              </div>
              <div className="text-right pl-3">
                <div className={`font-mono-num text-3xl font-extrabold leading-none ${meta.text}`}>
                  {loading ? '—' : count}
                </div>
                <div className="mt-1 text-[13px] font-medium text-slate-500">ô lưới</div>
              </div>
            </button>
          )
        })}
      </div>

      {/* Filter Bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-[#E2E6DF] bg-white px-5 py-3.5 shadow-[0_1px_3px_rgba(22,48,38,0.06)]">
        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center gap-2 text-sm font-semibold text-[#163026]">
            <Layers className="h-4 w-4 text-[#D97706]" />
            <span>Vùng sinh thái:</span>
          </div>
          <select
            value={regionFilter}
            onChange={(e) => setRegionFilter(e.target.value)}
            className="rounded-xl border border-[#E2E6DF] bg-[#F5F6F2] px-3.5 py-1.5 text-sm font-semibold text-[#163026] outline-none focus:border-[#1E3F32] focus:bg-white"
          >
            {ECOREGION_GROUPS.map((r) => (
              <option key={r} value={r}>
                {r}
              </option>
            ))}
          </select>

          <div className="flex flex-wrap items-center gap-1.5">
            {(['ALL', ...ALERT_ORDER] as const).map((lvl) => (
              <button
                key={lvl}
                type="button"
                onClick={() => setAlertFilter(lvl)}
                className={`rounded-xl px-3 py-1.5 text-[13px] font-semibold transition-colors ${
                  alertFilter === lvl
                    ? 'bg-[#163026] text-white'
                    : 'bg-[#F5F6F2] text-slate-700 hover:bg-[#E7EBE3]'
                }`}
              >
                {lvl === 'ALL' ? 'Tất cả mức' : ALERT_META[lvl].shortVi}
              </button>
            ))}
          </div>
        </div>

        <div className="font-mono-num text-[13px] font-medium text-slate-600">
          Đang hiển thị <strong className="text-[#163026]">{filteredCells.length}</strong> / {cells.length} ô lưới 0.25°
        </div>
      </div>

      {/* Main Tactical Workspace: Leaflet Map + Right Detail Panel */}
      <div className="grid grid-cols-1 gap-5 xl:grid-cols-[minmax(0,1fr)_420px]">
        {/* Interactive Map Card */}
        <div className="overflow-hidden rounded-2xl border border-[#E2E6DF] bg-white shadow-[0_1px_3px_rgba(22,48,38,0.06)]">
          <div className="relative h-[640px] w-full">
            <div ref={mapContainerRef} className="h-full w-full" />

            {/* Base Map Switcher */}
            <div className="pointer-events-auto absolute top-4 right-4 z-[400] inline-flex items-center gap-1 rounded-xl border border-[#E2E6DF] bg-white/95 p-1 shadow-md backdrop-blur-md">
              <button
                type="button"
                onClick={() => setBaseMap('topo')}
                className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-[13px] font-semibold transition-all ${
                  baseMap === 'topo'
                    ? 'bg-[#163026] text-white'
                    : 'text-slate-700 hover:bg-[#F5F6F2]'
                }`}
              >
                <Mountain className="h-4 w-4" />
                <span>Địa hình & Rừng</span>
              </button>
              <button
                type="button"
                onClick={() => setBaseMap('satellite')}
                className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-[13px] font-semibold transition-all ${
                  baseMap === 'satellite'
                    ? 'bg-[#D97706] text-white'
                    : 'text-slate-700 hover:bg-[#F5F6F2]'
                }`}
              >
                <Satellite className="h-4 w-4" />
                <span>Ảnh Vệ tinh</span>
              </button>
            </div>

            {/* Compact Map Legend */}
            <div className="pointer-events-auto absolute bottom-4 left-4 z-[400] rounded-xl border border-[#E2E6DF] bg-white/95 px-4 py-3 shadow-md backdrop-blur-md">
              <div className="mb-1.5 text-xs font-bold uppercase tracking-wider text-slate-500">
                Phễu Cảnh báo ({horizonLabel})
              </div>
              <div className="flex flex-wrap items-center gap-3.5 text-[13px] font-semibold text-[#1A241F]">
                {ALERT_ORDER.map((lvl) => (
                  <div key={lvl} className="flex items-center gap-1.5">
                    <span
                      className="h-3 w-3 rounded-sm"
                      style={{ backgroundColor: ALERT_META[lvl].hex }}
                    />
                    <span>{ALERT_META[lvl].shortVi}</span>
                  </div>
                ))}
              </div>
            </div>
          </div>
        </div>

        {/* Right Detail Panel */}
        <div className="flex flex-col rounded-2xl border border-[#E2E6DF] bg-white p-5 shadow-[0_1px_3px_rgba(22,48,38,0.06)]">
          {selectedCell ? (
            <div className="space-y-4">
              {/* Top identity */}
              <div className="flex items-start justify-between gap-3 border-b border-[#E2E6DF] pb-4">
                <div className="min-w-0">
                  <div className="flex flex-wrap items-center gap-2">
                    <span
                      className={`inline-flex items-center gap-1.5 rounded-full border px-3 py-1 text-[13px] font-bold ${ALERT_META[selectedLevel].bg} ${ALERT_META[selectedLevel].text} ${ALERT_META[selectedLevel].border}`}
                    >
                      <span className={`h-2 w-2 rounded-full ${ALERT_META[selectedLevel].dot}`} />
                      {ALERT_META[selectedLevel].shortVi}
                    </span>
                    <span className="font-mono-num rounded-lg bg-[#163026] px-2.5 py-1 text-[13px] font-bold text-white">
                      Hạng #{selectedCell.rank_daily || '—'}
                    </span>
                  </div>
                  <h2 className="mt-2.5 truncate text-lg font-bold text-[#163026]">
                    {selectedCell.province}
                  </h2>
                  <div className="mt-0.5 flex flex-wrap items-center gap-x-2 gap-y-0.5 text-[13px] text-slate-600">
                    <span className="font-medium">{selectedCell.region}</span>
                    <span>•</span>
                    <span className="font-mono-num">
                      {selectedCell.grid_id} ({selectedCell.lat_center.toFixed(2)}°N, {selectedCell.lon_center.toFixed(2)}°E)
                    </span>
                  </div>
                </div>

                <button
                  type="button"
                  onClick={() => onToggleWatchlist(selectedCell.grid_id)}
                  className={`inline-flex shrink-0 items-center gap-1.5 rounded-xl border px-3 py-1.5 text-[13px] font-semibold transition-colors ${
                    isPinned
                      ? 'border-amber-300 bg-amber-50 text-[#B45309]'
                      : 'border-[#E2E6DF] bg-white text-slate-700 hover:bg-[#F5F6F2]'
                  }`}
                >
                  {isPinned ? <BookmarkCheck className="h-4 w-4" /> : <Bookmark className="h-4 w-4" />}
                  <span>{isPinned ? 'Đã ghim' : 'Ghim'}</span>
                </button>
              </div>

              {/* Radial Risk Gauge */}
              <RadialRiskGauge
                probability={selectedProb}
                level={selectedLevel}
                horizonLabel={horizonLabel}
              />

              {/* Multi-Horizon Mini Strip */}
              <div className="grid grid-cols-4 gap-2">
                {[
                  { k: 'active', label: 'Kênh A', val: selectedCell.active_fire_prob },
                  { k: '24h', label: '+24h', val: selectedCell.forecast_risk_24h },
                  { k: '48h', label: '+48h', val: selectedCell.forecast_risk_48h },
                  { k: '72h', label: '+72h', val: selectedCell.forecast_risk_72h },
                ].map((item) => (
                  <div
                    key={item.k}
                    className={`rounded-xl border px-2.5 py-2 text-center ${
                      horizon === item.k
                        ? 'border-[#D97706] bg-amber-50/70'
                        : 'border-[#E2E6DF] bg-[#F9FAF7]'
                    }`}
                  >
                    <div className="text-xs font-semibold text-slate-500">{item.label}</div>
                    <div className="font-mono-num mt-0.5 text-sm font-bold text-[#163026]">
                      {fmtPct(item.val, 1)}
                    </div>
                  </div>
                ))}
              </div>

              {/* Physical Progress Bars */}
              <div className="space-y-3 rounded-xl border border-[#E2E6DF] bg-[#F9FAF7] p-4">
                <div className="text-[13px] font-bold uppercase tracking-wider text-slate-600">
                  Chỉ số Vật lý & Khí tượng Rừng
                </div>
                {physicalBars.map((bar) => {
                  const Icon = bar.icon
                  return (
                    <div key={bar.label}>
                      <div className="mb-1 flex items-center justify-between text-[13px]">
                        <span className="flex items-center gap-1.5 font-medium text-slate-700">
                          <Icon className="h-4 w-4 text-slate-500" />
                          {bar.label}
                        </span>
                        <span className="font-mono-num font-bold text-[#163026]">{bar.valueText}</span>
                      </div>
                      <div className="h-2 w-full overflow-hidden rounded-full bg-[#E2E6DF]">
                        <div
                          className={`h-full rounded-full transition-all duration-300 ${bar.color}`}
                          style={{ width: `${Math.max(4, bar.pct)}%` }}
                        />
                      </div>
                    </div>
                  )
                })}
              </div>

              {/* Industrial Heat Penalty Status */}
              <div
                className={`flex items-start gap-2.5 rounded-xl border p-3.5 text-sm leading-relaxed ${
                  selectedCell.industrial_heat_penalty > 0
                    ? 'border-amber-200 bg-amber-50/70 text-amber-950'
                    : 'border-emerald-200 bg-emerald-50/60 text-emerald-950'
                }`}
              >
                {selectedCell.industrial_heat_penalty > 0 ? (
                  <Factory className="mt-0.5 h-4 w-4 shrink-0 text-[#B45309]" />
                ) : (
                  <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-[#15803D]" />
                )}
                <div>
                  <div className="font-bold">
                    {selectedCell.industrial_heat_penalty > 0
                      ? `Mặt nạ Khử Nhiễu Nhiệt (Hệ số phạt: ${selectedCell.industrial_heat_penalty.toFixed(2)})`
                      : 'Mặt nạ Nhiệt Cố định: Sạch (0.00)'}
                  </div>
                  <p className="mt-0.5 text-[13px] opacity-90">
                    {selectedCell.industrial_heat_penalty > 0
                      ? 'Ô lưới có nguồn nhiệt công nghiệp/đốt rẫy cố định; điểm Kênh A đã tự động giảm nhiễu.'
                      : 'Không thuộc 37 ô công nghiệp gây báo động giả nhiệt nền quanh năm.'}
                  </p>
                </div>
              </div>

              {/* Trigger Reasons Badges */}
              <div>
                <div className="mb-2 flex items-center gap-1.5 text-[13px] font-bold uppercase tracking-wider text-slate-600">
                  <ShieldAlert className="h-4 w-4 text-[#C2410C]" />
                  <span>Lý do Kích hoạt / Cổng Vật lý</span>
                </div>
                <div className="flex flex-wrap gap-2">
                  {triggerBadges.map((reason, idx) => (
                    <span
                      key={idx}
                      className="rounded-lg border border-[#E2E6DF] bg-[#F5F6F2] px-3 py-1.5 text-[13px] font-medium text-[#1A241F]"
                    >
                      {reason}
                    </span>
                  ))}
                </div>
              </div>
            </div>
          ) : (
            <div className="flex flex-1 flex-col items-center justify-center py-16 text-center text-slate-500">
              <MapPin className="h-8 w-8 mb-2 opacity-60" />
              <p className="text-base font-semibold text-slate-700">Chưa có dữ liệu ô lưới</p>
              <p className="text-sm mt-1">Vui lòng chọn một ô lưới trên bản đồ để xem chi tiết.</p>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
