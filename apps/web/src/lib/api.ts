import type {
  BacktestRealFiresResponse,
  CommercialAlertLevel,
  DailyForecastResponse,
  ForecastHorizon,
  GridForecastItem,
  MetricsSummaryResponse,
  SmokeAnalyzeResponse,
  SmokeSampleItem,
  SystemHealthResponse,
  X5sCellHistory,
  X5sDailyResponse,
  X5sMeta,
  X5sOperatingPoint,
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
    throw new Error(detail)
  }
  return res.json() as Promise<T>
}

export const api = {
  getSystemHealth: () => fetchJson<SystemHealthResponse>('/api/v1/system/health'),
  getDailyForecast: (date?: string) =>
    fetchJson<DailyForecastResponse>(
      date ? `/api/v1/forecast/daily?date=${encodeURIComponent(date)}` : '/api/v1/forecast/daily',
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
  // X5s — lưới 0,1°
  getX5sMeta: () => fetchJson<X5sMeta>('/api/v1/x5s/meta'),
  getX5sDaily: (date: string | undefined, op: X5sOperatingPoint) => {
    const q = new URLSearchParams({ op })
    if (date) q.set('date', date)
    return fetchJson<X5sDailyResponse>(`/api/v1/x5s/daily?${q.toString()}`)
  },
  getX5sCell: (gridId: string, date: string) =>
    fetchJson<X5sCellHistory>(
      `/api/v1/x5s/cell/${encodeURIComponent(gridId)}?date=${encodeURIComponent(date)}`,
    ),
}

// Thang xác suất X5s: một tông cam, sáng -> tối (đã kiểm tra: đơn sắc, độ sáng giảm đều, bậc nhạt nhất >= 2:1).
// Dưới 2% thì không tô để nền bản đồ lộ ra.
export const X5S_PROB_BINS: Array<{ min: number; label: string; hex: string }> = [
  { min: 0.4, label: '≥ 40%', hex: '#6f260c' },
  { min: 0.2, label: '20–40%', hex: '#ad3f0e' },
  { min: 0.1, label: '10–20%', hex: '#d9571a' },
  { min: 0.05, label: '5–10%', hex: '#ee7a3c' },
  { min: 0.02, label: '2–5%', hex: '#f6a46c' },
]

export function x5sProbColor(p: number): string | null {
  for (const bin of X5S_PROB_BINS) if (p >= bin.min) return bin.hex
  return null
}

// Lớp phủ: tầng A = viền mực đậm, tầng B = viền xanh dương nét đứt, cháy thật = chấm xanh lục viền trắng.
export const X5S_OVERLAY = {
  tierA: '#163026',
  tierB: '#257de0',
  observed: '#00b894',
} as const

export const X5S_REGIONS = [
  'Tất cả vùng',
  'Tây Bắc',
  'Đông Bắc',
  'ĐB sông Hồng',
  'Bắc Trung Bộ',
  'Nam Trung Bộ',
  'Tây Nguyên',
  'Đông Nam Bộ',
  'ĐBSCL',
] as const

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
  if (cell.forest_fuel_fraction < 0.15) return 'NORMAL'
  if (p >= 0.45) return 'CRITICAL'
  if (p >= 0.27) return 'WARNING'
  if (p >= 0.135) return 'WATCH'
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
    hex: '#B91C1C',
    bg: 'bg-red-50/80',
    text: 'text-[#B91C1C]',
    border: 'border-red-200/90',
    dot: 'bg-[#B91C1C]',
  },
  WARNING: {
    labelVi: 'Cảnh báo Cao',
    shortVi: 'Cảnh báo Cao',
    hex: '#C2410C',
    bg: 'bg-orange-50/80',
    text: 'text-[#C2410C]',
    border: 'border-orange-200/90',
    dot: 'bg-[#C2410C]',
  },
  WATCH: {
    labelVi: 'Theo dõi Sớm',
    shortVi: 'Theo dõi Sớm',
    hex: '#B45309',
    bg: 'bg-amber-50/80',
    text: 'text-[#B45309]',
    border: 'border-amber-200/90',
    dot: 'bg-[#B45309]',
  },
  NORMAL: {
    labelVi: 'An toàn',
    shortVi: 'An toàn',
    hex: '#15803D',
    bg: 'bg-emerald-50/80',
    text: 'text-[#15803D]',
    border: 'border-emerald-200/90',
    dot: 'bg-[#15803D]',
  },
}

const TRIGGER_DICT: Record<string, string> = {
  CLEAR_LOW_RISK: 'Nguy cơ thấp — An toàn',
  NON_FOREST_FUEL_GATE_VETO: 'Cổng nhiên liệu (Rừng < 15%) — Khóa báo động',
  ACTIVE_FIRE_PROB_CRITICAL: 'Xác suất cháy thực tại vượt ngưỡng Báo động Đỏ',
  'THERMAL+SMOKE_CONFIRMED': 'Đồng xác thực Vệ tinh Nhiệt & Khói hiện trường',
  ACTIVE_FIRE_HIGH: 'Điểm nóng dị nhiệt hoạt động mạnh',
  ELEVATED_WEATHER_RISK_24H_72H: 'Nguy cơ khí tượng hạn hán 24–72h tăng cao',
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

  // Keyword-based natural Vietnamese fallback for any dynamic backend reason string
  const parts: string[] = []
  if (upper.includes('NIGHT') && upper.includes('THERMAL')) {
    return 'Xác thực dị thường nhiệt ban đêm'
  }
  if (upper.includes('THERMAL') && upper.includes('SMOKE')) {
    return 'Đồng xác thực nhiệt vệ tinh & khói hiện trường'
  }
  if (upper.includes('VPD')) parts.push('khô hạn VPD cao')
  if (upper.includes('FWI')) parts.push('chỉ số cháy FWI tăng')
  if (upper.includes('FFMC')) parts.push('thảm mục khô (FFMC)')
  if (upper.includes('RAIN')) parts.push('tác động mưa dập tắt')
  if (upper.includes('FUEL')) parts.push('kiểm tra cổng nhiên liệu rừng')
  if (upper.includes('INDUSTRIAL')) parts.push('lọc nguồn nhiệt công nghiệp')
  if (upper.includes('WEATHER')) parts.push('nguy cơ thời tiết 24–72h')
  if (upper.includes('THERMAL')) parts.push('dị thường nhiệt vệ tinh')
  if (upper.includes('SMOKE')) parts.push('tín hiệu khói hiện trường')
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
  if (filter === 'Bắc Trung Bộ') return norm.includes('bắc trung bộ') || norm.includes('duyên hải')
  if (filter === 'Tây Nguyên') return norm.includes('tây nguyên')
  if (filter === 'Đông Nam Bộ & Nam Bộ') return norm.includes('nam bộ') || norm.includes('cửu long')
  return true
}

export function fmtPct(val: number | null | undefined, digits = 1): string {
  if (val === null || val === undefined || Number.isNaN(val)) return '—'
  return `${(val * 100).toFixed(digits)}%`
}
