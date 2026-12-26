import React, { useEffect, useMemo, useRef, useState } from 'react'
import L from 'leaflet'
import { BASEMAP_ATTRIBUTION, BASEMAP_IMAGERY_URL, BASEMAP_TOPO_URL, compactLabelsWhenFar } from '../lib/basemap'
import {
  Activity,
  AlertOctagon,
  AlertTriangle,
  Bookmark,
  BookmarkCheck,
  CheckCircle2,
  Cpu,
  Droplets,
  Eye,
  Factory,
  Flame,
  Grid,
  Layers,
  MapPin,
  Mountain,
  Route,
  Satellite,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  Trees,
  Wind,
  X,
  ZoomIn,
} from 'lucide-react'
import {
  ALERT_META,
  CONFIDENCE_META,
  ECOREGION_GROUPS,
  api,
  fmtPct,
  formatUtcBadgeTime,
  getCellHorizonProb,
  getHorizonAlertLevel,
  matchesEcoregionFilter,
  translateTriggerReasons,
} from '../lib/api'
import type {
  CellDetailResponse,
  CellSubgridResponse,
  CommercialAlertLevel,
  ForecastHorizon,
  GridForecastItem,
} from '../types/api'

interface TacticalMapTabProps {
  cells: GridForecastItem[]
  issueDate: string
  isLiveMode: boolean
  lastUpdatedUtc?: string | null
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
    iconColor: 'text-[#DC2626]',
    icon: AlertOctagon,
  },
  WARNING: {
    iconBg: 'bg-orange-50 border border-orange-200/80',
    iconColor: 'text-[#EA580C]',
    icon: Flame,
  },
  WATCH: {
    iconBg: 'bg-amber-50 border border-amber-200/80',
    iconColor: 'text-[#D97706]',
    icon: Eye,
  },
  NORMAL: {
    iconBg: 'bg-emerald-50 border border-emerald-200/80',
    iconColor: 'text-[#059669]',
    icon: ShieldCheck,
  },
}

const TILE_LAYERS: Record<BaseMapStyle, { url: string; attribution: string; label: string }> = {
  topo: {
    url: BASEMAP_TOPO_URL,
    attribution: `${BASEMAP_ATTRIBUTION} — Địa hình & Thảm thực vật | VNF-AI FireGuard 0.10°`,
    label: 'Địa hình & Rừng',
  },
  satellite: {
    url: BASEMAP_IMAGERY_URL,
    attribution: `${BASEMAP_ATTRIBUTION} — Ảnh Vệ tinh Thực tế | VNF-AI FireGuard 0.10°`,
    label: 'Ảnh Vệ tinh',
  },
}

interface RadialRiskGaugeProps {
  probability: number
  level: CommercialAlertLevel
  horizonLabel: string
  uncertaintyScore: number
  conformalLower?: number
  conformalUpper?: number
}

const RadialRiskGauge: React.FC<RadialRiskGaugeProps> = ({
  probability,
  level,
  horizonLabel,
  uncertaintyScore,
  conformalLower,
  conformalUpper,
}) => {
  const clamped = Math.max(0, Math.min(1, probability))
  const radius = 44
  const circumference = 2 * Math.PI * radius
  const dashOffset = circumference * (1 - clamped)
  const meta = ALERT_META[level]

  return (
    <div className="flex items-center gap-4 rounded-2xl border border-[#E2E8F0] bg-[#F8FAFC] p-4">
      <div className="relative h-24 w-24 shrink-0">
        <svg className="h-full w-full -rotate-90" viewBox="0 0 108 108">
          <circle cx="54" cy="54" r={radius} fill="none" stroke="#E2E8F0" strokeWidth="9" />
          <circle
            cx="54"
            cy="54"
            r={radius}
            fill="none"
            stroke={meta.hex}
            strokeWidth="9"
            strokeLinecap="round"
            strokeDasharray={circumference}
            strokeDashoffset={dashOffset}
            className="transition-all duration-500 ease-out"
          />
        </svg>
        <div className="absolute inset-0 flex flex-col items-center justify-center text-center">
          <span className={`font-mono-num text-lg font-extrabold leading-none ${meta.text}`}>
            {(clamped * 100).toFixed(1)}%
          </span>
          <span className="mt-1 text-[11px] font-semibold text-slate-500">{horizonLabel}</span>
        </div>
      </div>

      <div className="min-w-0 flex-1 space-y-1">
        <div className="text-xs font-semibold text-slate-500">Xác suất Hiệu chỉnh (Isotonic + Conformal)</div>
        <div className={`text-base font-bold leading-snug ${meta.text}`}>{meta.labelVi}</div>
        <div className="font-mono-num text-xs text-slate-600">
          Khoảng tin cậy 90%: [{fmtPct(conformalLower ?? 0, 1)} – {fmtPct(conformalUpper ?? clamped, 1)}] · Bất định {(uncertaintyScore * 100).toFixed(1)}%
        </div>
      </div>
    </div>
  )
}

export const TacticalMapTab: React.FC<TacticalMapTabProps> = ({
  cells,
  issueDate,
  isLiveMode,
  lastUpdatedUtc,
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
  const [cellDetail, setCellDetail] = useState<CellDetailResponse | null>(null)
  const [detailLoading, setDetailLoading] = useState<boolean>(false)
  const [subgridData, setSubgridData] = useState<CellSubgridResponse | null>(null)
  const [subgridLoading, setSubgridLoading] = useState<boolean>(false)

  const mapContainerRef = useRef<HTMLDivElement | null>(null)
  const mapInstanceRef = useRef<L.Map | null>(null)
  const canvasRendererRef = useRef<L.Canvas | null>(null)
  const tileLayerRef = useRef<L.TileLayer | null>(null)
  const gridLayerRef = useRef<L.LayerGroup | null>(null)
  const subgridLayerRef = useRef<L.LayerGroup | null>(null)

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

  // Fetch Top 4 TreeSHAP drivers when selected cell or date/live mode changes
  useEffect(() => {
    if (!selectedCell?.grid_id) {
      setCellDetail(null)
      return
    }
    let cancelled = false
    setDetailLoading(true)
    api
      .getCellDetail(selectedCell.grid_id, issueDate, isLiveMode)
      .then((res) => {
        if (!cancelled) setCellDetail(res)
      })
      .catch(() => {
        if (!cancelled) setCellDetail(null)
      })
      .finally(() => {
        if (!cancelled) setDetailLoading(false)
      })
    return () => {
      cancelled = true
    }
  }, [selectedCell?.grid_id, issueDate, isLiveMode])

  // Clear active subgrid overlay if user switches away from the drilled-down parent cell
  useEffect(() => {
    if (subgridData && selectedCell && subgridData.parent_grid_id !== selectedCell.grid_id) {
      setSubgridData(null)
      subgridLayerRef.current?.clearLayers()
    }
  }, [selectedCell, subgridData])

  // Initialize Leaflet map with preferCanvas: true for smooth 60fps rendering of 2,793 cells
  useEffect(() => {
    if (!mapContainerRef.current || mapInstanceRef.current) return

    const canvasRenderer = L.canvas({ padding: 0.5 })
    canvasRendererRef.current = canvasRenderer

    const map = L.map(mapContainerRef.current, {
      center: [16.1, 106.8],
      zoom: 6,
      minZoom: 5,
      maxZoom: 15,
      zoomControl: true,
      preferCanvas: true,
      renderer: canvasRenderer,
    })

    const initialLayer = L.tileLayer(TILE_LAYERS.topo.url, {
      attribution: TILE_LAYERS.topo.attribution,
      maxZoom: 18,
    }).addTo(map)
    tileLayerRef.current = initialLayer

    const hoangSaIcon = L.divIcon({
      className: 'sovereignty-wrap',
      html: '<div class="sovereignty-label">Quần đảo Hoàng Sa<small>TP. Đà Nẵng, Việt Nam</small></div>',
      iconSize: [200, 40],
      iconAnchor: [100, 20],
    })
    L.marker([16.5, 112.0], { icon: hoangSaIcon, interactive: false }).addTo(map)

    const truongSaIcon = L.divIcon({
      className: 'sovereignty-wrap',
      html: '<div class="sovereignty-label">Quần đảo Trường Sa<small>tỉnh Khánh Hòa, Việt Nam</small></div>',
      iconSize: [205, 40],
      iconAnchor: [102, 20],
    })
    L.marker([10.5, 114.4], { icon: truongSaIcon, interactive: false }).addTo(map)

    compactLabelsWhenFar(map)
    gridLayerRef.current = L.layerGroup().addTo(map)
    subgridLayerRef.current = L.layerGroup().addTo(map)
    mapInstanceRef.current = map

    const timer = window.setTimeout(() => map.invalidateSize(), 120)
    const onResize = () => map.invalidateSize()
    window.addEventListener('resize', onResize)

    return () => {
      window.clearTimeout(timer)
      window.removeEventListener('resize', onResize)
      map.remove()
      mapInstanceRef.current = null
      canvasRendererRef.current = null
      tileLayerRef.current = null
      gridLayerRef.current = null
      subgridLayerRef.current = null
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

  // Render 2,793 0.10° GIS grid cells onto shared HTML5 Canvas renderer (60fps)
  useEffect(() => {
    const layer = gridLayerRef.current
    const canvasRenderer = canvasRendererRef.current
    if (!layer || !canvasRenderer) return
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

    const half = 0.049 // 0.10° canonical cell (~11 km × 11 km)
    let beaconCount = 0

    for (const cell of sortedForDraw) {
      // If subgrid 0.025° is currently open on this cell, hide parent fill so 16 subcells are crystal clear
      if (subgridData && subgridData.parent_grid_id === cell.grid_id) {
        continue
      }

      const level = getHorizonAlertLevel(cell, horizon)
      const meta = ALERT_META[level]
      const prob = getCellHorizonProb(cell, horizon)
      const isSelected = selectedCell?.grid_id === cell.grid_id
      const bounds: L.LatLngBoundsExpression = [
        [cell.lat_center - half, cell.lon_center - half],
        [cell.lat_center + half, cell.lon_center + half],
      ]

      const fillOpacity =
        level === 'CRITICAL'
          ? 0.84
          : level === 'WARNING'
            ? 0.68
            : level === 'WATCH'
              ? 0.50
              : 0.11

      const borderColor = isSelected
        ? '#0F172A'
        : level === 'CRITICAL'
          ? '#FDE68A'
          : level === 'NORMAL'
            ? baseMap === 'satellite'
              ? 'rgba(255,255,255,0.16)'
              : 'rgba(21,128,61,0.22)'
            : meta.hex

      const weight = isSelected
        ? 2.6
        : level === 'CRITICAL'
          ? 1.8
          : level === 'WARNING'
            ? 1.2
            : level === 'WATCH'
              ? 0.9
              : 0.25

      const rect = L.rectangle(bounds, {
        renderer: canvasRenderer,
        color: borderColor,
        weight,
        fillColor: meta.hex,
        fillOpacity: isSelected ? Math.min(0.92, fillOpacity + 0.2) : fillOpacity,
      })

      rect.bindTooltip(
        `<div style="font-family:'Be Vietnam Pro',sans-serif;font-size:12.5px;line-height:1.45">
          <div style="font-weight:700;color:#0F172A">${cell.province} <span style="font-family:'JetBrains Mono',monospace;color:#64748b">(${cell.grid_id})</span></div>
          <div style="color:${meta.hex};font-weight:700">${meta.labelVi} — ${(prob * 100).toFixed(1)}% · Tin cậy: ${cell.confidence_level}</div>
          <div style="color:#475569;font-size:12px">Rừng: ${(cell.forest_fuel_fraction * 100).toFixed(0)}% · PM2.5: ${cell.cams_pm25.toFixed(1)} · Đường rừng: ${cell.forest_edge_road_density.toFixed(2)} km/km²</div>
        </div>`,
        { sticky: true, direction: 'top' },
      )

      rect.on('click', () => {
        onSelectGridId(cell.grid_id)
      })

      rect.addTo(layer)

      if (level === 'CRITICAL' && beaconCount < 20) {
        beaconCount += 1
        const beaconIcon = L.divIcon({
          className: '',
          html: '<div class="critical-beacon-wrap"><div class="critical-beacon-ring"></div><div class="critical-beacon-core"></div></div>',
          iconSize: [16, 16],
          iconAnchor: [8, 8],
        })
        L.marker([cell.lat_center, cell.lon_center], { icon: beaconIcon, interactive: false }).addTo(layer)
      }
    }
  }, [filteredCells, horizon, selectedCell?.grid_id, onSelectGridId, baseMap, subgridData])

  // Render 16 0.025° (~2.7 km) drill-down sub-cells + VIIRS 375m hotspots onto subgridLayerRef
  useEffect(() => {
    const subLayer = subgridLayerRef.current
    const canvasRenderer = canvasRendererRef.current
    if (!subLayer || !canvasRenderer) return
    subLayer.clearLayers()
    if (!subgridData) return

    const minLats = subgridData.subcells.map((s) => s.min_lat)
    const maxLats = subgridData.subcells.map((s) => s.max_lat)
    const minLons = subgridData.subcells.map((s) => s.min_lon)
    const maxLons = subgridData.subcells.map((s) => s.max_lon)
    const pBounds: L.LatLngBoundsExpression = [
      [Math.min(...minLats), Math.min(...minLons)],
      [Math.max(...maxLats), Math.max(...maxLons)],
    ]

    // Parent 0.10° dashed tactical outline
    L.rectangle(pBounds, {
      renderer: canvasRenderer,
      color: '#0F172A',
      weight: 2.8,
      dashArray: '6 4',
      fill: false,
      interactive: false,
    }).addTo(subLayer)

    for (const sc of subgridData.subcells) {
      const meta = ALERT_META[sc.alert_level]
      const scBounds: L.LatLngBoundsExpression = [
        [sc.min_lat + 0.0003, sc.min_lon + 0.0003],
        [sc.max_lat - 0.0003, sc.max_lon - 0.0003],
      ]
      const fillOp =
        sc.alert_level === 'CRITICAL'
          ? 0.82
          : sc.alert_level === 'WARNING'
            ? 0.68
            : sc.alert_level === 'WATCH'
              ? 0.52
              : sc.fuel_prob_10m < 0.12
                ? 0.08
                : 0.24

      const subRect = L.rectangle(scBounds, {
        renderer: canvasRenderer,
        color: sc.alert_level === 'NORMAL' ? '#059669' : meta.hex,
        weight: 1.4,
        fillColor: sc.fuel_prob_10m < 0.12 ? '#64748B' : meta.hex,
        fillOpacity: fillOp,
      })

      subRect.bindTooltip(
        `<div style="font-family:'Be Vietnam Pro',sans-serif;font-size:12.5px;line-height:1.45">
          <div style="font-weight:700;color:#0F172A">Lưới con 2.7 km: <span style="font-family:'JetBrains Mono',monospace">${sc.subgrid_id}</span></div>
          <div style="color:${meta.hex};font-weight:700">${meta.labelVi} — Nguy cơ cục bộ ${(sc.local_probability * 100).toFixed(1)}%</div>
          <div style="color:#334155;font-size:12px">Rừng 10m: ${(sc.forest_ratio_10m * 100).toFixed(0)}% · Thực bì: ${(sc.surface_fuel_10m * 100).toFixed(0)}% · Nhiên liệu SegFormer: ${(sc.fuel_prob_10m * 100).toFixed(0)}%</div>
          <div style="color:#DC2626;font-size:12px;font-weight:600">Điểm nóng VIIRS 375m: ${sc.viirs_hotspot_count} điểm (FRP max: ${sc.frp_max_mw.toFixed(1)} MW)</div>
        </div>`,
        { sticky: true, direction: 'top' },
      )
      subRect.addTo(subLayer)
    }

    // Draw actual VIIRS 375m hotspot coordinates inside the 0.10° cell
    for (const hp of subgridData.hotspots) {
      const marker = L.circleMarker([hp.lat, hp.lon], {
        renderer: canvasRenderer,
        radius: 6,
        color: '#FEF08A',
        weight: 2,
        fillColor: '#DC2626',
        fillOpacity: 0.95,
      })
      marker.bindTooltip(
        `<div style="font-family:'Be Vietnam Pro',sans-serif;font-size:12px">
          <strong style="color:#DC2626">Điểm nóng ${hp.sensor}</strong><br/>
          Tọa độ: ${hp.lat.toFixed(4)}°N, ${hp.lon.toFixed(4)}°E<br/>
          FRP: <strong>${hp.frp_mw.toFixed(1)} MW</strong> · Ngày: ${hp.acq_date}
        </div>`,
        { direction: 'top' },
      )
      marker.addTo(subLayer)
    }
  }, [subgridData])

  const handleDrillDownSubgrid = async () => {
    if (!selectedCell) return
    if (subgridData && subgridData.parent_grid_id === selectedCell.grid_id) {
      setSubgridData(null)
      subgridLayerRef.current?.clearLayers()
      mapInstanceRef.current?.flyTo([selectedCell.lat_center, selectedCell.lon_center], 8, { duration: 0.6 })
      return
    }

    setSubgridLoading(true)
    try {
      const res = await api.getCellSubgrid(selectedCell.grid_id, issueDate, isLiveMode)
      setSubgridData(res)
      const map = mapInstanceRef.current
      if (map) {
        map.flyToBounds(
          [
            [selectedCell.lat_center - 0.075, selectedCell.lon_center - 0.075],
            [selectedCell.lat_center + 0.075, selectedCell.lon_center + 0.075],
          ],
          { duration: 0.75, maxZoom: 12 },
        )
      }
    } catch {
      // ignore transient error
    } finally {
      setSubgridLoading(false)
    }
  }

  const selectedLevel = selectedCell ? getHorizonAlertLevel(selectedCell, horizon) : 'NORMAL'
  const selectedProb = selectedCell ? getCellHorizonProb(selectedCell, horizon) : 0
  const isPinned = selectedCell ? watchlist.includes(selectedCell.grid_id) : false
  const triggerBadges = selectedCell ? translateTriggerReasons(selectedCell.trigger_reasons) : []
  const confMeta = selectedCell ? CONFIDENCE_META[selectedCell.confidence_level ?? 'HIGH'] : CONFIDENCE_META.HIGH
  const isSubgridOpen = Boolean(subgridData && selectedCell && subgridData.parent_grid_id === selectedCell.grid_id)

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
        color: fwi >= 30 ? 'bg-[#DC2626]' : fwi >= 18 ? 'bg-[#EA580C]' : 'bg-[#059669]',
        icon: Flame,
      },
      {
        label: 'Độ ẩm vật liệu mịn (FFMC)',
        valueText: selectedCell.ffmc !== null && selectedCell.ffmc !== undefined ? `${ffmc.toFixed(1)}` : '—',
        pct: Math.min(100, (ffmc / 101) * 100),
        color: ffmc >= 88 ? 'bg-[#DC2626]' : ffmc >= 80 ? 'bg-[#D97706]' : 'bg-sky-600',
        icon: Wind,
      },
      {
        label: 'Thâm hụt áp suất hơi (VPD)',
        valueText: selectedCell.vpd_mean !== null && selectedCell.vpd_mean !== undefined ? `${vpd.toFixed(2)} kPa` : '—',
        pct: Math.min(100, (vpd / 3.0) * 100),
        color: vpd >= 1.8 ? 'bg-[#DC2626]' : vpd >= 1.1 ? 'bg-[#EA580C]' : 'bg-teal-600',
        icon: Droplets,
      },
      {
        label: 'Chuỗi ngày không mưa liên tiếp',
        valueText:
          selectedCell.consecutive_dry_days !== null && selectedCell.consecutive_dry_days !== undefined
            ? `${dryDays.toFixed(0)} ngày`
            : '—',
        pct: Math.min(100, (dryDays / 25) * 100),
        color: dryDays >= 14 ? 'bg-[#DC2626]' : dryDays >= 7 ? 'bg-[#D97706]' : 'bg-[#059669]',
        icon: AlertTriangle,
      },
      {
        label: 'Tỷ lệ độ che phủ rừng 10m (Nhiên liệu)',
        valueText: `${fuelPct.toFixed(1)}%`,
        pct: Math.min(100, fuelPct),
        color: fuelPct >= 30 ? 'bg-[#059669]' : fuelPct >= 15 ? 'bg-[#D97706]' : 'bg-slate-400',
        icon: Trees,
      },
    ]
  }, [selectedCell])

  return (
    <div className="space-y-5">
      {/* 4 KPI Cards */}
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
                active ? 'border-[#0F172A] ring-1 ring-[#0F172A]/20' : 'border-[#E2E8F0]'
              }`}
            >
              <div className="flex items-center gap-3.5 min-w-0">
                <div className={`flex h-11 w-11 shrink-0 items-center justify-center rounded-xl ${iconCfg.iconBg}`}>
                  <Icon className={`h-5 w-5 ${iconCfg.iconColor}`} />
                </div>
                <div className="min-w-0">
                  <div className="flex items-center gap-2">
                    <span className={`h-2.5 w-2.5 shrink-0 rounded-full ${meta.dot}`} />
                    <span className="truncate text-sm font-bold text-[#0F172A]">{meta.labelVi}</span>
                  </div>
                  <div className="mt-0.5 text-[13px] text-slate-500">Bấm để lọc trên 2.793 ô 0.10°</div>
                </div>
              </div>
              <div className="text-right pl-3">
                <div className={`font-mono-num text-3xl font-extrabold leading-none ${meta.text}`}>
                  {loading ? '—' : count.toLocaleString('vi-VN')}
                </div>
                <div className="mt-1 text-[13px] font-medium text-slate-500">ô 0.10°</div>
              </div>
            </button>
          )
        })}
      </div>

      {/* Filter Bar */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-[#E2E8F0] bg-white px-5 py-3.5 shadow-[0_1px_3px_rgba(22,48,38,0.06)]">
        <div className="flex flex-wrap items-center gap-3">
          <div className="flex items-center gap-2 text-sm font-semibold text-[#0F172A]">
            <Layers className="h-4 w-4 text-[#D97706]" />
            <span>Vùng sinh thái:</span>
          </div>
          <select
            value={regionFilter}
            onChange={(e) => setRegionFilter(e.target.value)}
            className="rounded-xl border border-[#E2E8F0] bg-[#F1F5F9] px-3.5 py-1.5 text-sm font-semibold text-[#0F172A] outline-none focus:border-[#047857] focus:bg-white"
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
                    ? 'bg-[#059669] text-white'
                    : 'bg-[#F1F5F9] text-slate-700 hover:bg-[#E2E8F0]'
                }`}
              >
                {lvl === 'ALL' ? 'Tất cả mức' : ALERT_META[lvl].shortVi}
              </button>
            ))}
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-3 font-mono-num text-[13px] font-medium text-slate-600">
          {isLiveMode && (
            <span className="rounded-lg bg-emerald-50 border border-emerald-200 px-2.5 py-1 text-xs font-bold text-[#059669]">
              LIVE Open-Meteo + CAMS + FIRMS ({formatUtcBadgeTime(lastUpdatedUtc)})
            </span>
          )}
          <span>
            Đang hiển thị <strong className="text-[#0F172A]">{filteredCells.length.toLocaleString('vi-VN')}</strong> /{' '}
            {cells.length.toLocaleString('vi-VN')} ô lưới 0.10° (~11 km · 60fps Canvas)
          </span>
        </div>
      </div>

      {/* Main Tactical Workspace: Leaflet 60fps Canvas Map + Right Detail Panel */}
      <div className="grid grid-cols-1 gap-5 xl:grid-cols-[minmax(0,1fr)_445px]">
        {/* Interactive Map Card */}
        <div className="overflow-hidden rounded-2xl border border-[#E2E8F0] bg-white shadow-[0_1px_3px_rgba(22,48,38,0.06)]">
          <div className="relative h-[740px] w-full">
            <div ref={mapContainerRef} className="h-full w-full" />

            {/* Active Sub-Grid 0.025° Banner on Map */}
            {isSubgridOpen && subgridData && (
              <div className="pointer-events-auto absolute top-4 left-14 z-[400] flex items-center gap-3 rounded-xl border border-amber-300 bg-white/95 px-3.5 py-2 shadow-md backdrop-blur-md">
                <Grid className="h-4 w-4 text-[#D97706]" />
                <div className="text-xs leading-tight">
                  <div className="font-bold text-[#0F172A]">
                    Đang soi lưới con 0.025° (~2.7 km · 16 ô) — {subgridData.parent_grid_id}
                  </div>
                  <div className="text-slate-600">
                    Rừng WorldCover 10m + {subgridData.total_viirs_hotspots} điểm nóng VIIRS 375m thực tế
                  </div>
                </div>
                <button
                  type="button"
                  onClick={() => {
                    setSubgridData(null)
                    subgridLayerRef.current?.clearLayers()
                  }}
                  className="rounded-lg border border-slate-200 p-1 text-slate-600 hover:bg-slate-100"
                  title="Đóng chế độ lưới con 2.7 km"
                >
                  <X className="h-3.5 w-3.5" />
                </button>
              </div>
            )}

            {/* Base Map Switcher */}
            <div className="pointer-events-auto absolute top-4 right-4 z-[400] inline-flex items-center gap-1 rounded-xl border border-[#E2E8F0] bg-white/95 p-1 shadow-md backdrop-blur-md">
              <button
                type="button"
                onClick={() => setBaseMap('topo')}
                className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-[13px] font-semibold transition-all ${
                  baseMap === 'topo'
                    ? 'bg-[#059669] text-white'
                    : 'text-slate-700 hover:bg-[#F1F5F9]'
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
                    : 'text-slate-700 hover:bg-[#F1F5F9]'
                }`}
              >
                <Satellite className="h-4 w-4" />
                <span>Ảnh Vệ tinh</span>
              </button>
            </div>

            {/* Compact Map Legend */}
            <div className="pointer-events-auto absolute bottom-4 left-4 z-[400] rounded-xl border border-[#E2E8F0] bg-white/95 px-4 py-3 shadow-md backdrop-blur-md">
              <div className="mb-1.5 text-xs font-bold uppercase tracking-wider text-slate-500">
                Phễu Cảnh báo 0.10° ({horizonLabel})
              </div>
              <div className="flex flex-wrap items-center gap-3.5 text-[13px] font-semibold text-[#0F172A]">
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
        <div className="flex max-h-[740px] flex-col overflow-y-auto rounded-2xl border border-[#E2E8F0] bg-white p-5 shadow-[0_1px_3px_rgba(22,48,38,0.06)]">
          {selectedCell ? (
            <div className="space-y-4">
              {/* Top identity + Conformal Confidence Badge */}
              <div className="flex items-start justify-between gap-3 border-b border-[#E2E8F0] pb-3.5">
                <div className="min-w-0">
                  <div className="flex flex-wrap items-center gap-1.5">
                    <span
                      className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-bold ${ALERT_META[selectedLevel].bg} ${ALERT_META[selectedLevel].text} ${ALERT_META[selectedLevel].border}`}
                    >
                      <span className={`h-2 w-2 rounded-full ${ALERT_META[selectedLevel].dot}`} />
                      {ALERT_META[selectedLevel].shortVi}
                    </span>
                    <span className="font-mono-num rounded-lg bg-[#059669] px-2.5 py-0.5 text-xs font-bold text-white">
                      Hạng #{selectedCell.rank_daily || '—'}
                    </span>
                    <span
                      className={`inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 text-xs font-bold ${confMeta.bg} ${confMeta.text} ${confMeta.border}`}
                      title={confMeta.labelVi}
                    >
                      <ShieldCheck className="h-3.5 w-3.5" />
                      <span>Conformal: {selectedCell.confidence_level}</span>
                    </span>
                  </div>
                  <h2 className="mt-2 truncate text-lg font-bold text-[#0F172A]">
                    {selectedCell.province}
                  </h2>
                  <div className="mt-0.5 flex flex-wrap items-center gap-x-2 gap-y-0.5 text-[12.5px] text-slate-600">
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
                  className={`inline-flex shrink-0 items-center gap-1.5 rounded-xl border px-3 py-1.5 text-xs font-semibold transition-colors ${
                    isPinned
                      ? 'border-amber-300 bg-amber-50 text-[#D97706]'
                      : 'border-[#E2E8F0] bg-white text-slate-700 hover:bg-[#F1F5F9]'
                  }`}
                >
                  {isPinned ? <BookmarkCheck className="h-4 w-4" /> : <Bookmark className="h-4 w-4" />}
                  <span>{isPinned ? 'Đã ghim' : 'Ghim'}</span>
                </button>
              </div>

              {/* Drill-Down 0.025° (~2.7 km) Action Button */}
              <button
                type="button"
                onClick={() => void handleDrillDownSubgrid()}
                disabled={subgridLoading}
                className={`flex w-full items-center justify-center gap-2 rounded-xl border px-4 py-2.5 text-[13px] font-bold transition-all shadow-xs ${
                  isSubgridOpen
                    ? 'border-amber-300 bg-amber-50 text-[#D97706] hover:bg-amber-100'
                    : 'border-[#0F172A] bg-gradient-to-r from-[#0F172A] to-[#047857] text-white hover:opacity-95'
                }`}
              >
                <ZoomIn className="h-4 w-4" />
                <span>
                  {subgridLoading
                    ? 'Đang phân rã 16 ô con 0.025° (WorldCover 10m + VIIRS 375m)...'
                    : isSubgridOpen
                      ? 'Đóng chế độ soi lưới con 2.7 km (0.025°)'
                      : 'Soi chi tiết lưới con 2.7 km (0.025°)'}
                </span>
              </button>

              {isSubgridOpen && subgridData && (
                <div className="rounded-xl border border-amber-200 bg-amber-50/60 p-3 text-xs text-slate-700">
                  <div className="flex items-center justify-between font-bold text-[#0F172A]">
                    <span>Kết quả phân rã 4 × 4 (16 ô 0.025° ~ 2.7 km)</span>
                    <span className="font-mono-num text-[#DC2626]">
                      Max: {fmtPct(Math.max(...subgridData.subcells.map((s) => s.local_probability)), 1)}
                    </span>
                  </div>
                  <div className="mt-1 text-slate-600">
                    {subgridData.subcells.filter((s) => s.fuel_prob_10m >= 0.3).length}/16 ô con giàu thực bì rừng 10m ·{' '}
                    <strong>{subgridData.total_viirs_hotspots}</strong> điểm nóng VIIRS 375m trong vùng.
                  </div>
                </div>
              )}

              {/* Radial Risk Gauge */}
              <RadialRiskGauge
                probability={selectedProb}
                level={selectedLevel}
                horizonLabel={horizonLabel}
                uncertaintyScore={selectedCell.uncertainty_score ?? 0}
                conformalLower={selectedCell.conformal_lower_24h}
                conformalUpper={selectedCell.conformal_upper_24h}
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
                    className={`rounded-xl border px-2 py-2 text-center ${
                      horizon === item.k
                        ? 'border-[#D97706] bg-amber-50/70'
                        : 'border-[#E2E8F0] bg-[#F8FAFC]'
                    }`}
                  >
                    <div className="text-[11px] font-semibold text-slate-500">{item.label}</div>
                    <div className="font-mono-num mt-0.5 text-sm font-bold text-[#0F172A]">
                      {fmtPct(item.val, 1)}
                    </div>
                  </div>
                ))}
              </div>

              {/* New 0.10° Multimodal Indicators: Temporal DL, CAMS PM2.5/AOD, OSM Forest-Edge Roads */}
              <div className="grid grid-cols-2 gap-2.5">
                <div className="rounded-xl border border-[#E2E8F0] bg-[#F8FAFC] p-3">
                  <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-500">
                    <Cpu className="h-3.5 w-3.5 text-[#047857]" />
                    <span>Chuỗi DL (1D-CNN+BiGRU)</span>
                  </div>
                  <div className="font-mono-num mt-1 text-base font-extrabold text-[#0F172A]">
                    {fmtPct(selectedCell.dl_temporal_risk, 1)}
                  </div>
                </div>

                <div className="rounded-xl border border-[#E2E8F0] bg-[#F8FAFC] p-3">
                  <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-500">
                    <Activity className="h-3.5 w-3.5 text-[#D97706]" />
                    <span>Khí dung CAMS PM2.5 / AOD</span>
                  </div>
                  <div className="font-mono-num mt-1 text-base font-extrabold text-[#0F172A]">
                    {selectedCell.cams_pm25.toFixed(1)} <span className="text-xs font-medium text-slate-500">µg/m³</span> ·{' '}
                    {selectedCell.cams_aod.toFixed(2)}
                  </div>
                </div>

                <div className="rounded-xl border border-[#E2E8F0] bg-[#F8FAFC] p-3">
                  <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-500">
                    <Route className="h-3.5 w-3.5 text-[#EA580C]" />
                    <span>Đường sát bìa rừng OSM</span>
                  </div>
                  <div className="font-mono-num mt-1 text-base font-extrabold text-[#0F172A]">
                    {selectedCell.forest_edge_road_density.toFixed(2)}{' '}
                    <span className="text-xs font-medium text-slate-500">km/km²</span>
                  </div>
                </div>

                <div className="rounded-xl border border-[#E2E8F0] bg-[#F8FAFC] p-3">
                  <div className="flex items-center gap-1.5 text-xs font-semibold text-slate-500">
                    <ShieldCheck className="h-3.5 w-3.5 text-[#059669]" />
                    <span>Độ bất định Conformal</span>
                  </div>
                  <div className={`font-mono-num mt-1 text-base font-extrabold ${confMeta.text}`}>
                    {(selectedCell.uncertainty_score * 100).toFixed(1)}% ({selectedCell.confidence_level})
                  </div>
                </div>
              </div>

              {/* Top 4 TreeSHAP Drivers */}
              <div className="space-y-2.5 rounded-xl border border-[#E2E8F0] bg-[#F8FAFC] p-3.5">
                <div className="flex items-center justify-between">
                  <span className="flex items-center gap-1.5 text-xs font-bold uppercase tracking-wider text-slate-600">
                    <Sparkles className="h-3.5 w-3.5 text-[#D97706]" />
                    Top 4 Nguyên nhân Vật lý (TreeSHAP 87 biến)
                  </span>
                  {detailLoading && <span className="text-[11px] text-slate-400">Đang giải thích...</span>}
                </div>
                {cellDetail?.xai_top_drivers && cellDetail.xai_top_drivers.length > 0 ? (
                  <div className="space-y-2">
                    {cellDetail.xai_top_drivers.map((drv) => {
                      const up = drv.shap_contribution >= 0
                      return (
                        <div key={drv.feature} className="rounded-lg border border-[#E2E8F0] bg-white px-3 py-2 text-xs">
                          <div className="flex items-center justify-between gap-2">
                            <span className="font-bold text-[#0F172A]">{drv.label_vi}</span>
                            <span
                              className={`font-mono-num shrink-0 font-bold ${
                                up ? 'text-[#EA580C]' : 'text-[#059669]'
                              }`}
                            >
                              {drv.shap_contribution >= 0 ? '+' : ''}
                              {drv.shap_contribution.toFixed(3)}
                            </span>
                          </div>
                          <p className="mt-0.5 text-[11.5px] leading-snug text-slate-600">{drv.explanation_vi}</p>
                        </div>
                      )
                    })}
                  </div>
                ) : (
                  <div className="text-xs text-slate-500">Chọn ô lưới để tải giải thích TreeSHAP chi tiết.</div>
                )}
              </div>

              {/* Physical Progress Bars */}
              <div className="space-y-3 rounded-xl border border-[#E2E8F0] bg-[#F8FAFC] p-4">
                <div className="text-xs font-bold uppercase tracking-wider text-slate-600">
                  Chỉ số Vật lý & Khí tượng Rừng
                </div>
                {physicalBars.map((bar) => {
                  const Icon = bar.icon
                  return (
                    <div key={bar.label}>
                      <div className="mb-1 flex items-center justify-between text-[12.5px]">
                        <span className="flex items-center gap-1.5 font-medium text-slate-700">
                          <Icon className="h-3.5 w-3.5 text-slate-500" />
                          {bar.label}
                        </span>
                        <span className="font-mono-num font-bold text-[#0F172A]">{bar.valueText}</span>
                      </div>
                      <div className="h-2 w-full overflow-hidden rounded-full bg-[#E2E8F0]">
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
                className={`flex items-start gap-2.5 rounded-xl border p-3 text-xs leading-relaxed ${
                  selectedCell.industrial_heat_penalty > 0
                    ? 'border-amber-200 bg-amber-50/70 text-amber-950'
                    : 'border-emerald-200 bg-emerald-50/60 text-emerald-950'
                }`}
              >
                {selectedCell.industrial_heat_penalty > 0 ? (
                  <Factory className="mt-0.5 h-4 w-4 shrink-0 text-[#D97706]" />
                ) : (
                  <CheckCircle2 className="mt-0.5 h-4 w-4 shrink-0 text-[#059669]" />
                )}
                <div>
                  <div className="font-bold">
                    {selectedCell.industrial_heat_penalty > 0
                      ? `Mặt nạ Khử Nhiễu Nhiệt (Hệ số phạt: ${selectedCell.industrial_heat_penalty.toFixed(2)})`
                      : 'Mặt nạ Nhiệt Cố định 0.10°: Sạch (0.00)'}
                  </div>
                  <p className="mt-0.5 opacity-90">
                    {selectedCell.industrial_heat_penalty > 0
                      ? 'Ô lưới có nguồn nhiệt công nghiệp/lò gạch cố định; điểm Kênh A đã tự động giảm nhiễu.'
                      : 'Không thuộc 417 ô công nghiệp có nhiệt nền cố định quanh năm trên lưới 0.10°.'}
                  </p>
                </div>
              </div>

              {/* Trigger Reasons Badges */}
              <div>
                <div className="mb-2 flex items-center gap-1.5 text-xs font-bold uppercase tracking-wider text-slate-600">
                  <ShieldAlert className="h-4 w-4 text-[#EA580C]" />
                  <span>Lý do Kích hoạt / Cổng Vật lý</span>
                </div>
                <div className="flex flex-wrap gap-1.5">
                  {triggerBadges.map((reason, idx) => (
                    <span
                      key={idx}
                      className="rounded-lg border border-[#E2E8F0] bg-[#F1F5F9] px-2.5 py-1 text-xs font-medium text-[#0F172A]"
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
              <p className="text-sm mt-1">Vui lòng chọn một ô lưới 0.10° trên bản đồ để xem chi tiết.</p>
            </div>
          )}
        </div>
      </div>
    </div>
  )
}
