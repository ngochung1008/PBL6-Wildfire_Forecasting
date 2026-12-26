import { notifySessionLost } from './account'
import type {
  BacktestRealFiresResponse,
  CellDetailResponse,
  CellSubgridResponse,
  CommercialAlertLevel,
  ConfidenceLevel,
  DailyForecastResponse,
  ForecastHorizon,
  GridForecastItem,
  MetricsSummaryResponse,
  SmokeAnalyzeResponse,
  SmokeSampleItem,
  SystemHealthResponse,
} from '../types/api'

async function fetchJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init)
  if (!res.ok) {
    let detail = `HTTP ${res.status}`
    try {
      const errData = await res.json()
      if (errData?.detail) detail = String(errData.detail)
    } catch {
      // ignore json parse error
    }
    if (res.status === 401) notifySessionLost()
    throw new Error(detail)
  }
  return res.json() as Promise<T>
}

function buildForecastParams(date?: string, live?: boolean): string {
  const params = new URLSearchParams()
  if (live) {
    params.set('live', 'true')
  } else if (date) {
    params.set('date', date)
  }
  const qs = params.toString()
  return qs ? `?${qs}` : ''
}

export const api = {
  getSystemHealth: () => fetchJson<SystemHealthResponse>('/api/v1/system/health'),
  getDailyForecast: (date?: string, live?: boolean) =>
    fetchJson<DailyForecastResponse>(`/api/v1/forecast/daily${buildForecastParams(date, live)}`),
  getCellDetail: (gridId: string, date?: string, live?: boolean) =>
    fetchJson<CellDetailResponse>(
      `/api/v1/forecast/cell/${encodeURIComponent(gridId)}${buildForecastParams(date, live)}`,
    ),
  getCellSubgrid: (gridId: string, date?: string, live?: boolean) =>
    fetchJson<CellSubgridResponse>(
      `/api/v1/forecast/cell/${encodeURIComponent(gridId)}/subgrid${buildForecastParams(date, live)}`,
    ),
  getBacktestRealFires: () => fetchJson<BacktestRealFiresResponse>('/api/v1/backtest/real-fires'),
  getMetricsSummary: () => fetchJson<MetricsSummaryResponse>('/api/v1/metrics/summary'),
  getSmokeSamples: () => fetchJson<{ samples: SmokeSampleItem[] }>('/api/v1/smoke/samples'),
  analyzeSmokeFile: (file: File) => {
    const fd = new FormData()
    fd.append('file', file)
    return fetchJson<SmokeAnalyzeResponse>('/api/v1/smoke/analyze', {
      method: 'POST',
      body: fd,
    })
  },
  analyzeSmokeSample: (sampleId: string) =>
    fetchJson<SmokeAnalyzeResponse>(
      `/api/v1/smoke/analyze?sample_id=${encodeURIComponent(sampleId)}`,
      { method: 'POST' },
    ),
}

export function getCellHorizonProb(cell: GridForecastItem, horizon: ForecastHorizon): number {
  switch (horizon) {
    case 'active':
      return cell.active_fire_prob
    case '24h':
      return cell.forecast_risk_24h
    case '48h':
      return cell.forecast_risk_48h
    case '72h':
      return cell.forecast_risk_72h
  }
}

export function getHorizonAlertLevel(cell: GridForecastItem, horizon: ForecastHorizon): CommercialAlertLevel {
  if (horizon === 'active') return cell.alert_level
  const p = getCellHorizonProb(cell, horizon)
  if (!cell.spatial_veto_passed || cell.forest_fuel_fraction < 0.15) return 'NORMAL'
  if (p >= 0.45) return 'CRITICAL'
  if (p >= 0.15) return 'WARNING'
  if (p >= 0.07) return 'WATCH'
  return 'NORMAL'
}

export const ALERT_META: Record<
  CommercialAlertLevel,
  {
    labelVi: string
    shortVi: string
    hex: string
    bg: string
    text: string
    border: string
    dot: string
  }
> = {
  CRITICAL: {
    labelVi: 'Báo động Đỏ (Khẩn cấp)',
    shortVi: 'Báo động Đỏ',
    hex: '#DC2626',
    bg: 'bg-red-50/80',
    text: 'text-[#DC2626]',
    border: 'border-red-200/90',
    dot: 'bg-[#DC2626]',
  },
  WARNING: {
    labelVi: 'Cảnh báo Cao',
    shortVi: 'Cảnh báo Cao',
    hex: '#EA580C',
    bg: 'bg-orange-50/80',
    text: 'text-[#EA580C]',
    border: 'border-orange-200/90',
    dot: 'bg-[#EA580C]',
  },
  WATCH: {
    labelVi: 'Theo dõi Sớm',
    shortVi: 'Theo dõi Sớm',
    hex: '#D97706',
    bg: 'bg-amber-50/80',
    text: 'text-[#D97706]',
    border: 'border-amber-200/90',
    dot: 'bg-[#D97706]',
  },
  NORMAL: {
    labelVi: 'An toàn',
    shortVi: 'An toàn',
    hex: '#059669',
    bg: 'bg-emerald-50/80',
    text: 'text-[#059669]',
    border: 'border-emerald-200/90',
    dot: 'bg-[#059669]',
  },
}

export const CONFIDENCE_META: Record<
  ConfidenceLevel,
  {
    labelVi: string
    shortVi: string
    bg: string
    text: string
    border: string
  }
> = {
  HIGH: {
    labelVi: 'Độ tin cậy Cao (Conformal 90%)',
    shortVi: 'Tin cậy CAO',
    bg: 'bg-emerald-50',
    text: 'text-[#059669]',
    border: 'border-emerald-200',
  },
  MEDIUM: {
    labelVi: 'Độ tin cậy Trung bình (Conformal)',
    shortVi: 'Tin cậy VỪA',
    bg: 'bg-amber-50',
    text: 'text-[#D97706]',
    border: 'border-amber-200',
  },
  LOW: {
    labelVi: 'Bất định Cao — Cần tuần tra xác minh',
    shortVi: 'Bất định CAO',
    bg: 'bg-rose-50',
    text: 'text-[#DC2626]',
    border: 'border-rose-200',
  },
}

const TRIGGER_DICT: Record<string, string> = {
  CLEAR_LOW_RISK: 'Nguy cơ thấp — An toàn',
  NON_FOREST_FUEL_GATE_VETO: 'Cổng nhiên liệu (Rừng < 15%) — Khóa báo động',
  PHYSICAL_HEAVY_RAIN_SUPPRESSION: 'Cổng mưa lớn (>= 12mm/24h) — Khóa báo động',
  PHYSICAL_WET_FUEL_FFMC_SUPPRESSION: 'Thực bì ướt (FFMC < 72) — Giảm trừ vật lý',
  INDUSTRIAL_HEAT_FILTER_ATTENUATED: 'Đã khử nhiễu nguồn nhiệt công nghiệp cố định',
  AGRO_FOREST_FRINGE_DAMPENED: 'Vùng đệm nông-lâm xen kẽ — Đã giảm hệ số nhiên liệu',
  CRITICAL_ACTIVE_WILDFIRE: 'Xác suất cháy rừng thực tại vượt ngưỡng Báo động Đỏ',
  HIGH_FIRE_WARNING: 'Cảnh báo nguy cơ cháy rừng mức Cao',
  EARLY_WATCH_ADVISORY: 'Khuyến nghị theo dõi sớm nguy cơ bùng phát lửa',
  ACTIVE_FIRE_PROB_CRITICAL: 'Xác suất cháy thực tại vượt ngưỡng Báo động Đỏ',
  'THERMAL+SMOKE_CONFIRMED': 'Đồng xác thực Vệ tinh Nhiệt & Khí dung Khói CAMS',
  ACTIVE_FIRE_HIGH: 'Điểm nóng dị nhiệt hoạt động mạnh',
  ACTIVE_THERMAL_HOTSPOT: 'Phát hiện điểm nóng vệ tinh VIIRS 375m trong ô 0.10°',
  PERSISTENT_THERMAL_HOTSPOT_CONFIRMED: 'Điểm nóng nhiệt tồn lưu >= 24h liên tiếp',
  ELEVATED_WEATHER_RISK_24H_72H: 'Nguy cơ khí tượng hạn hán 24–72h tăng cao',
  TEMPORAL_DL_SURGE_DETECTED: 'Mạng 1D-CNN+BiGRU phát hiện xung khô hạn 14 ngày',
  CAMS_AEROSOL_SMOKE_ELEVATED: 'Khí dung vệ tinh CAMS (PM2.5/AOD) vượt nền sinh khối',
  FOREST_EDGE_ROAD_IGNITION_EXPOSURE: 'Mật độ đường sát bìa rừng OSM cao — Nhạy cảm nguồn lửa',
  THERMAL_ANOMALY_WARNING: 'Cảnh báo dị thường nhiệt vệ tinh FIRMS/VIIRS',
  DRY_FUEL_WEATHER_WATCH: 'Vật liệu cháy khô hạn — Cần theo dõi sớm',
  RAIN_SUPPRESSION_GATE: 'Cổng mưa dập tắt (>= 12mm hoặc FFMC < 72)',
  INDUSTRIAL_HEAT_MASK_PENALIZED: 'Đã khử nhiễu nguồn nhiệt công nghiệp cố định',
  PERSISTENT_HOTSPOT_CLUSTER: 'Cụm điểm nóng lặp lại liên tiếp trong vùng rừng',
  EXTREME_VPD_DROUGHT: 'Thâm hụt áp suất hơi VPD & khô hạn tích lũy cực đoan',
  HIGH_VPD_DROUGHT: 'Thâm hụt áp suất hơi VPD tăng cao & thiếu ẩm kéo dài',
  ECOREGION_THRESHOLD_HIT: 'Vượt ngưỡng cảnh báo hiệu chỉnh theo vùng sinh thái',
  NIGHT_THERMAL_ANOMALY_CONFIRMED: 'Xác thực dị thường nhiệt ban đêm trên nền rừng',
  DAY_THERMAL_ANOMALY_CONFIRMED: 'Xác thực dị thường nhiệt ban ngày từ vệ tinh',
  EXTREME_FWI_INDEX: 'Chỉ số thời tiết cháy FWI ở mức cực đoan',
  HIGH_FFMC_DRY_FUEL: 'Lớp thảm mục bề mặt khô kiệt (FFMC cao)',
  MULTI_DAY_DRY_SPELL: 'Chuỗi nhiều ngày liên tiếp không có mưa',
  FOREST_CANOPY_ELIGIBLE: 'Nằm trong vùng tán rừng đủ điều kiện nhiên liệu',
}

function fallbackTranslateToken(token: string): string {
  const upper = token.toUpperCase().replace(/[^A-Z0-9]+/g, '_')
  if (TRIGGER_DICT[upper]) return TRIGGER_DICT[upper]

  const parts: string[] = []
  if (upper.includes('NIGHT') && upper.includes('THERMAL')) {
    return 'Xác thực dị thường nhiệt ban đêm'
  }
  if (upper.includes('THERMAL') && upper.includes('SMOKE')) {
    return 'Đồng xác thực nhiệt vệ tinh & khói CAMS'
  }
  if (upper.includes('TEMPORAL_DL')) parts.push('xung chuỗi 14 ngày (1D-CNN+BiGRU)')
  if (upper.includes('CAMS')) parts.push('khí dung CAMS tăng cao')
  if (upper.includes('ROAD')) parts.push('tiếp xúc đường bìa rừng OSM')
  if (upper.includes('VPD')) parts.push('khô hạn VPD cao')
  if (upper.includes('FWI')) parts.push('chỉ số cháy FWI tăng')
  if (upper.includes('FFMC')) parts.push('thảm mục khô (FFMC)')
  if (upper.includes('RAIN')) parts.push('tác động mưa dập tắt')
  if (upper.includes('FUEL')) parts.push('kiểm tra cổng nhiên liệu rừng')
  if (upper.includes('INDUSTRIAL')) parts.push('lọc nguồn nhiệt công nghiệp')
  if (upper.includes('WEATHER')) parts.push('nguy cơ thời tiết 24–72h')
  if (upper.includes('THERMAL')) parts.push('dị thường nhiệt vệ tinh')
  if (upper.includes('SMOKE')) parts.push('tín hiệu khói sinh khối')
  if (upper.includes('ACTIVE_FIRE')) parts.push('xác suất cháy thực tại cao')

  if (parts.length > 0) {
    const joined = parts.join(', ')
    return joined.charAt(0).toUpperCase() + joined.slice(1)
  }
  return token.replace(/_/g, ' ')
}

export function translateTriggerReasons(raw: string): string[] {
  if (!raw || !raw.trim()) return ['Nguy cơ thấp — An toàn']
  return raw
    .split(/[|;,]+/)
    .map((s) => s.trim())
    .filter(Boolean)
    .map((token) => TRIGGER_DICT[token] ?? fallbackTranslateToken(token))
}

export const ECOREGION_GROUPS = [
  'Tất cả vùng sinh thái',
  'Tây Bắc',
  'Đông Bắc',
  'Bắc Trung Bộ',
  'Tây Nguyên',
  'Đông Nam Bộ & Nam Bộ',
] as const

export function matchesEcoregionFilter(region: string, filter: string): boolean {
  if (filter === 'Tất cả vùng sinh thái') return true
  const norm = region.toLowerCase()
  if (filter === 'Tây Bắc') return norm.includes('tây bắc')
  if (filter === 'Đông Bắc') return norm.includes('đông bắc') || norm.includes('đồng bằng sông hồng')
  if (filter === 'Bắc Trung Bộ') return norm.includes('bắc trung bộ') || norm.includes('nam trung bộ') || norm.includes('duyên hải')
  if (filter === 'Tây Nguyên') return norm.includes('tây nguyên')
  if (filter === 'Đông Nam Bộ & Nam Bộ') return norm.includes('nam bộ') || norm.includes('cửu long')
  return true
}

export function fmtPct(val: number | null | undefined, digits = 1): string {
  if (val === null || val === undefined || Number.isNaN(val)) return '—'
  return `${(val * 100).toFixed(digits)}%`
}

export function formatUtcBadgeTime(isoUtc?: string | null): string {
  if (!isoUtc) return 'Trực tuyến NRT'
  try {
    const d = new Date(isoUtc)
    if (Number.isNaN(d.getTime())) return isoUtc
    return `${d.toISOString().slice(11, 19)} UTC`
  } catch {
    return isoUtc
  }
}
