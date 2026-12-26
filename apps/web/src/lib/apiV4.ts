// Client for the v4 API (/api/v4/*): as-of forecasts for leads 1..7 days, 0.05°/1 km layers, hotspots, hindcast, verification.
import { notifySessionLost } from './account'

export interface V4Cell {
  grid_id: string
  province: string | null
  lat_center: number
  lon_center: number
  p_fire: number
  threshold: number
  alert: number
  risk_level: number
  p_rain_ge1mm: number | null
  climatology: number
  model: string
}

export interface V4ForecastResponse {
  as_of: string
  lead_days: number
  target_date: string
  n: number
  alerts: number
  note: string | null
  cells: V4Cell[]
}

export interface V4Pixel {
  lead: number
  pix_r: number
  pix_c: number
  lat: number
  lon: number
  cell_idx: number
  p_fire_1km: number
}

export interface V4Hotspot {
  lat: number
  lon: number
  vn_datetime: string
  age_hours: number
  sensor: 'VIIRS' | 'MODIS'
  satellite: string
  frp: number | null
  confidence: string
  fire_class: string
  grid_id: string
  province: string
  forecast_level: number
  forecast_alert: boolean
  forecast_p: number | null
}

export interface V4HotspotsResponse {
  n: number
  n_cells?: number
  hours?: number
  last_detection_vn?: string
  hours_since_last_detection?: number
  generated_at_vn?: string | null
  share_cells_forecast_alert?: number | null
  by_province?: { province: string; n: number }[]
  note?: string
  points: V4Hotspot[]
}

export interface V4ProvinceMatrix {
  as_of: string
  dates: string[]
  provinces: Array<{
    province: string
    cells: number
    days: Array<{ lead: number; alerts: number; level: number; p_max: number }>
    alerts_7d: number
    nesterov_ge3: number
    nesterov_ge4: number
    nesterov_5: number
  }>
  /** levels_per_lead: số ô cảnh báo theo mức ('3' TB, '4' Cao, '5' Rất cao) — API cũ có thể chưa có. */
  totals: { alerts_per_lead: number[]; levels_per_lead?: Array<Record<string, number>>; nesterov_ge3: number; nesterov_ge4: number; nesterov_5: number; cells: number }
}

export interface V4SubCell {
  sub_id: string
  lat: number
  lon: number
  p_fire: number
  threshold: number
  alert: number
  risk_level: number
}

export interface V4StatusResponse {
  latest: {
    issued_at_vn?: string
    as_of?: string
    data?: {
      era5_last_day?: string
      provisional_days?: string[]
      firms_nrt_last_day?: string | null
      nwp_forecast_available?: boolean
    }
    nesterov_class_counts_asof?: Record<string, number>
  } | null
  issued_as_of_days: string[]
  model_release?: string | null
  model_trained_at_vn?: string | null
  evaluation_available: boolean
  test_period: [string, string] | null
}

export interface V4LimitsEvent {
  event_name: string
  province_2025: string | null
  source_type: string
  start_date: string
  kind: 'press' | 'gfa'
  p_fire: number
  alert: number
  rank_pct_v4: number
  rank_pct_nesterov: number | null
  rank_pct_climatology: number | null
}

export interface V4RegionDiag {
  recall_alert?: number
  recall_top5_national?: number
  recall_top5_in_region?: number
  pr_auc_v4?: number
  pr_auc_climatology?: number
  share_of_cells?: number
  share_of_fires?: number
  alerts_per_day?: number
  share_new?: number
  recall_alert_new?: number
}

export interface V4LimitsResponse {
  events: V4LimitsEvent[]
  diagnosis: {
    test: [string, string]
    national: V4RegionDiag
    by_region: Record<string, V4RegionDiag>
    importance: Record<string, Record<string, number>>
    cloud: Record<string, { cloudy_share_jan_apr?: number; label_rate_2013_2024?: number }>
    press_events_summary?: Record<string, Record<string, number>>
  } | null
  /** Bản đang phục vụ ("v5.0"), từ models/v4/meta.json. */
  release?: string | null
  /** Mô hình đang phục vụ tầm 1–7 ngày (fire_nwp): "v4.2" / "v5.0" → vùng → recall, precision, cảnh báo/ngày. */
  by_region_compare?: Record<string, Record<string, { recall?: number | null; precision?: number | null; alerts_per_day?: number | null }>> | null
  by_region_compare_lead?: number
}

export interface V4ProvinceRow {
  province: string
  cells: number
  alerts: number
  max_p: number
  expected_fire_cells: number
}

export interface V4VerificationRow {
  lead: number
  forecasts: number
  fire_cells: number
  hits_top1pct: number
  recall_top1pct: number
  alerts: number
  alerts_hit: number
  precision_alerts: number
  pr_auc: number | null
  pr_auc_climatology: number | null
}

/** Báo cáo tính sẵn được chấm bằng mô hình nào (backend đối chiếu số của báo cáo với mô hình đang phục vụ). */
export interface ServedModel { release: string | null; label: string; verified: boolean; note: string }
export interface V4HindcastResponse {
  /** mô hình thật sự chạy (backend): hindcast luôn là bản đang phục vụ, phần LÕI (fire_core, không NWP) */
  model?: { release: string; component: string; nwp: boolean; label: string; note: string }
  as_of: string
  target: string
  lead_days: number
  note: string | null
  threshold: number
  top_cells: Array<{ grid_id: string; province: string | null; lat_center?: number; lon_center?: number; p_fire: number; climatology: number }>
  map_cells?: Array<{ grid_id: string; province?: string | null; lat_center: number; lon_center: number; p_fire: number; alert: number; rank: number; observed_fire?: number; kiemlam_ge3?: number }>
  truth: {
    observed_fire_cells: number
    fires_in_top_k: number
    top_k: number
    alerts: number
    alerts_correct: number
    /** số ô điểm nhiệt nằm trong vùng cảnh báo (recall = cái này / observed_fire_cells) */
    fires_detected_by_alerts?: number
    pr_auc_day: number | null
    climatology_pr_auc_day: number | null
    observed_rain_share: number
    mean_predicted_rain_prob: number
    kiemlam_ge3_cells?: number
    kiemlam_ge3_fires?: number
    v4_same_area_fires?: number
  } | null
}

type Report = { pr_auc?: number; f1?: number; brier_skill_vs_clim?: number; top1pct?: { recall: number } }
export interface V4SkillResponse {
  release?: string
  prev_release?: string
  test_period: [string, string]
  leads: Record<string, Record<string, Report | number>>
  rain: Record<string, { brier_skill_vs_clim?: number; pr_auc?: number }>
}


// ───────── v6: Tra cứu vụ cháy (/api/v4/lookup/*) ─────────
export interface LookupSource { status: 'link_ok' | 'auto' | 'unverified' | 'satellite'; label: string; url: string | null }
/** Nhóm độ tin cậy của danh mục: A nhập tay/catalog đủ ngày + vị trí + link mở được; B nhập tay/catalog còn thiếu;
 *  C tin Google News tự động chưa duyệt; GFA vệ tinh. */
export type LookupTier = 'A' | 'B' | 'C' | 'GFA'
export type LookupTierCounts = Record<LookupTier, number>
export interface LookupEvent {
  event_id: string; fire_date: string; kind: 'press' | 'satellite_gfa'; origin: string
  province: string | null; district: string | null; commune: string | null; place_text: string | null; title: string | null
  region: string | null; lat: number | null; lon: number | null; geo_level: string | null; geo_err_km: number | null
  area_ha: number | null; split: string; sat_detected: boolean | null; date_precision: string; flags: string
  source: LookupSource; grid_id: string | null; km?: number
  tier: LookupTier; tier_label: string | null
  /** pub_date = ngày trong danh mục là ngày đăng báo (nhóm C); estimated = ngày ước lượng */
  date_basis: 'fire_date' | 'pub_date' | 'estimated'; date_note: string | null; geo_note: string | null
  review_status: string | null; added_after_freeze: boolean; note: string | null
  /** no_data = ngày vụ sau ngày cuối có dữ liệu VIIRS/MODIS (không phải "bỏ sót") */
  sat_status: 'detected' | 'missed' | 'no_data' | 'unknown'; sat_note: string | null
}
export interface LookupMeta {
  t_start: string; t_end: string; leads: number[]; model_kind: string
  models: { key: string; label: string; release: string; trained_at_vn: string }[]
  splits: { train: [string, string]; val: [string, string]; test_from: string }
  n_events: number; n_press: number; note: string
  tier_counts?: LookupTierCounts; tier_labels?: Record<LookupTier, string>
  baseline: { exact_median_pct: number; best3x3_median_pct: number; best3x3_p_top5: number }
}
export interface LookupLead {
  lead: number; as_of: string; p: number; rank: number; pct: number; rank_prov: number; n_prov: number
  threshold: number; n_alerts_day: number; tier: 'alert' | 'watch5' | 'watch10' | 'none'
  best3x3_rank: number; best3x3_pct: number; best3x3_grid: string; n_3x3: number
}
export interface LookupSat {
  n: number | null; covered: boolean; coverage: string; nearest_km: number | null
  points: { lat: number; lon: number; date: string; km: number; fire_class: string }[]
}
export interface LookupResult {
  date: string; split: 'train' | 'val' | 'test'; split_note: string; available: boolean; unavailable_reason?: string
  baseline: LookupMeta['baseline']; model_kind: string
  cell: { grid_id: string; lat: number; lon: number; province: string | null; province_old: string | null; region: string
    snapped_km: number | null; query_lat: number; query_lon: number }
  event: LookupEvent | null
  redirected_from?: string | null
  /** chỉ nhóm C: điểm v5.0 trước 1 ngày cho ngày đăng − 3 … ngày đăng */
  alt_dates?: { model: string; lead: number; n_prov: number; note: string
    rows: { date: string; offset: number; p: number; pct: number; best3x3_pct: number; best_prov_pct: number; alert: boolean }[] }
  tiers: { watch5: number; watch10: number; n_cells: number }
  models?: { key: string; label: string; release: string; leads: LookupLead[] }[]
  sub005?: { model: string; lead: number; n_sub: number; note: string; cells: { sub_id: string; lat: number; lon: number; p: number; rank: number; pct: number }[] }
  weather_asof?: { as_of: string; fwi: number; fwi_pct_nat: number; nesterov: number; nesterov_class: number; dry_days: number
    rh_min: number; wind_max: number; t_max: number; rain24: number; ff_7d: number; nb1_ff_7d: number; days_since_ff: number
    clim_ff_T: number; clim_pct_nat: number } | null
  reasons?: { dir: 'up' | 'down'; text: string }[]
  satellite: { window: string; radius_km: number; viirs: LookupSat | null; modis: LookupSat | null; detected: boolean | null; note: string | null }
  events_near: LookupEvent[]
  press_note?: string
}
export interface LookupPlace { name: string; level: string; level_rank: number; label: string; lat: number; lon: number; r_km: number }


// ───────── Giai đoạn 3: Đánh giá mô hình (/api/v4/eval/*) — một nguồn số liệu chuẩn ─────────
export interface EvalPRF { thr?: number; P: number; R: number; F1: number; F2?: number; cells_day: number }
export interface EvalThrRow { t: number; P: number; R: number; F1: number; F2: number; cells_day: number }
export interface EvalTopkRow { K: number; P: number; R: number; F1: number }
export interface EvalOp { id: 'f1' | 'f2' | 'kl_recall' | 'kl_area'; label: string; mode: 'threshold' | 'topk'; value: number; desc: string; val: EvalPRF; test: EvalPRF }
export interface EvalHeadline {
  pr_auc_v50: number; roc_v50: number; pr_auc_clim: number; roc_clim: number; base_rate: number; n_days: number; n_pos: number
  brier_v50: number; op_F1: EvalPRF; op_F2: EvalPRF
}
export interface EvalKLRow { level: string; kl_cells_day: number; kl_R: number; kl_P: number; v50_R: number; v50_P: number; v50_need: number; core_v42_R?: number; core_v42_need?: number }
export interface EvalCandidate { key: string; label: string; pr_val: number; pr_test: number; roc_test: number; f1_test: number; cells_day_test: number; top5_test: number; weights: number[] | null; note?: string }
export interface EvalPressRow {
  event_id: string; grid_id: string; split: string; fire_date: string; origin: string; sat: boolean | null; province: string | null
  place: string | null; title: string | null; lat: number | null; lon: number | null; v50_cell: number; v50_3x3: number; prob3_3x3: number; v42_3x3: number
}
type PressStat = { median: number; top5: number; top10: number }
export interface EvalTolRow { a_P_celld: number; a_R_celld: number; a_F1: number; b_R_event_tol: number; b_P_alert_tol: number; b_F1_tol: number; alerts_day: number; [k: string]: number }
export interface EvalPreset { date: string; kind: 'press' | 'peak'; n_press: number; v50_best_3x3_pct: number | null; label: string; note: string; n_fire_cells: number; n_viirs: number }
export interface EvalSummary {
  schema: string; generated_by: string; sources: string[]
  model: Record<string, string | number | Record<string, string[]>> & { release: string; splits: { train: string[]; val: string[]; test: string[] } }
  protocol: { selection_on: string; test_note: string; why_pr_auc: string }
  headline: { val: EvalHeadline; test: EvalHeadline }
  headline_tiebreak: Record<'val' | 'test', { pr_auc_v50_tiebreak: number; ci90_delta: [number, number] }>
  operating_points: EvalOp[]
  kiemlam: { val: EvalKLRow[]; test: EvalKLRow[] }
  candidates: EvalCandidate[]
  region: Record<'val' | 'test', { n_pos: Record<string, number>; v50: Record<string, number>; delta: Record<string, Record<string, number>>; ci90: Record<string, Record<string, [number, number]>> }>
  press: { rows: EvalPressRow[]; random_baseline: Record<string, number>; summary: Record<'val_2024' | 'test_2025plus', Record<string, PressStat | number> & { n: number }>
    /** 25/12/2026: link nguồn của các vụ test (chỉ để minh bạch; bộ vụ và số chính không đổi) */
    link_check?: { split: string; n: number; origins: Record<string, number>; n_link_ok: number; median_v50_3x3_link_ok: number | null
      random_best3x3_median_pct: number
      broken: { event_id: string; fire_date: string; province: string; origin: string; http_status: number | null; v50_3x3: number }[] } }
  tolerant: Record<'val' | 'test', { events: Record<string, number>; rows: Record<'v50_f1' | 'v50_140' | 'persistence' | 'random52' | 'random140', EvalTolRow> }>
  curves: Record<'val' | 'test', { pr: [number, number][]; roc_v50: [number, number][]; roc_clim: [number, number][]; calibration: { lo: number; hi: number; n: number; p_mean: number; obs: number }[] }>
  sweeps: Record<'val' | 'test', { threshold: EvalThrRow[]; topk: EvalTopkRow[] }>
  presets: EvalPreset[]
  notes: Record<'recall_750' | 'prf_test' | 'kiemlam_sim' | 'pcccr' | 'tolerant' | 'tiebreak', string>
    & { press_links?: string }
}
export interface EvalDay {
  date: string; as_of: string; lead: number; model: string
  p: number[]; fire: number[]
  /** [lat, lon, frp, fire_class, cell_idx] */
  viirs: Array<[number, number, number | null, string, number]>
  press: EvalPressRow[]
  cells: { grid_id: string; lat: number; lon: number; province: string | null; region: string }[]
}

async function getJson<T>(url: string): Promise<T> {
  const res = await fetch(url)
  if (!res.ok) {
    let detail = `HTTP ${res.status}`
    try {
      const j = await res.json()
      if (j?.detail) detail = String(j.detail)
    } catch {
      // ignore
    }
    if (res.status === 401) notifySessionLost()
    throw new Error(detail)
  }
  return res.json() as Promise<T>
}

const q = (o: Record<string, string | number | undefined | null>) => {
  const p = new URLSearchParams()
  Object.entries(o).forEach(([k, v]) => {
    if (v !== undefined && v !== null && v !== '') p.set(k, String(v))
  })
  const s = p.toString()
  return s ? `?${s}` : ''
}

// ───────── Bộ chuyển đổi mô hình (/api/v4/shared2/*) ─────────
export type ModelKey = 'v5U' | 'X5s' | 'v50'
export type WindowKey = '24h' | '48h' | '72h'
export type LabelKey = 'L0' | 'LU'

export interface ModelInfo {
  key: ModelKey
  option: 1 | 2
  name: string
  detail: string
  label: LabelKey
  probability: 'cumulative' | 'daily'
  probability_vi: string
  fold: string | null
  limits: string[]
  live: { status: 'ready' | 'stale_data' | 'invalid_file' | 'no_bulletin'; last_date: string | null; as_of: string | null; reason: string | null }
}

export interface ModelsResponse {
  models: ModelInfo[]
  archive: { from: string; to: string; days: Record<WindowKey, number>; snpp_lost_from: string }
}

export interface DayScore {
  hits: number
  precision: number | null
  recall: number | null
  hits_k: number
  recall_k: number | null
}

/** Một mặt dự báo: mảng p / rank / level theo thứ tự ô của /shared2/grid. */
export interface ModelDay {
  source: 'archive' | 'live'
  model: ModelKey
  window: WindowKey
  date: string
  as_of: string
  target_dates: string[]
  label: LabelKey
  converted: boolean
  threshold: number
  level_cuts: Record<string, number | null>
  alerts: number
  p: number[]
  rank: number[]
  level: number[]
  truth: Record<LabelKey, number[]> | null
  snpp_lost_days: string[]
  budget_k: number
  scores: Record<ModelKey, { alerts: number } & Record<LabelKey, DayScore>> | null
}

export interface GridCell { grid_id: string; lat: number; lon: number; province: string | null; region: string }

export interface Diff { est: number; ci: [number, number] }
type Verdict = { verdict: string }
export type LadderKey = 'core' | 'v50' | 'L2' | 'v5U' | 'x5s' | 'u1' | 'v5U_pkl'
export interface LadderRow { key: LadderKey; name: string; ap: Record<LabelKey, Record<WindowKey, number>>; r143: Record<LabelKey, Record<WindowKey, number>> }
export interface UnionSet { key: string; name: string; cells_day: number; R: number; P: number; F1: number; R_new: number; P3x3: number; P_ci: [number, number] }
export interface UnionBlock {
  sets: UnionSet[]
  tier3_minus_next_dP: Diff
  matched: Record<'OR' | 'AND', { cells_day: number; R_set: number; R_A: number; dR: Diff; dP: Diff }>
  fixedK: Array<{ K: number; R_A: number; R_B: number; OR: Diff; AND: Diff; blend_logit: Diff & { w: number }; blend_rank: Diff & { w: number } }>
}
export interface Shared2Summary {
  period: { from: string; to: string; days: Record<WindowKey, number>; snpp_lost_from: string }
  seed: number
  ladder79: LadderRow[]
  ladder49: LadderRow[]
  main24: Array<{ key: LadderKey; name: string } & Record<LabelKey, { ap: number; roc: number; R143: number; R143_new: number }>>
  boot24: Array<{ pair: string; name: string; label: LabelKey; ap: Diff; roc: Diff; R143: Diff; R143_new: Diff } & Verdict>
  boot48_72: Array<{ pair: string; name: string; label: LabelKey; '48h': Diff & Verdict; '72h': Diff & Verdict }>
  label_counts24: Record<LabelKey, { n_pos: number; base: number; n_new: number; days_new: number }>
  snpp: {
    groups: Record<'con' | 'mat', { days: number; from: string; to: string; base: Record<LabelKey, number> }>
    rows: Array<{ key: LadderKey; name: string; ap: Record<LabelKey, { con: number; mat: number }> }>
    boot: Array<{ pair: string; name: string; label: LabelKey; con: Diff & Verdict; mat: Diff & Verdict }>
  }
  union: Record<WindowKey, Record<'v5U' | 'X5s', Record<LabelKey, UnionBlock>>>
  union_snpp: Array<{ model: 'v5U' | 'X5s'; group: 'con' | 'mat'; label: LabelKey; OR: Diff; AND: Diff; P_tier3: number; P_next: number; A_minus_B_143: Diff }>
  limits: Array<{ title: string; text: string }>
}

export const apiV4 = {
  models: () => getJson<ModelsResponse>('/api/v4/shared2/models'),
  modelGrid: () => getJson<{ n: number; cells: GridCell[] }>('/api/v4/shared2/grid'),
  modelDay: (model: ModelKey, date: string, window: WindowKey) => getJson<ModelDay>(`/api/v4/shared2/day${q({ model, date, window })}`),
  shared2Live: (model: 'v5U' | 'X5s', window: WindowKey) =>
    getJson<ModelInfo['live'] & { forecast: ModelDay | null }>(`/api/v4/shared2/live${q({ model, window })}`),
  shared2Summary: () => getJson<Shared2Summary>('/api/v4/shared2/summary'),
  status: () => getJson<V4StatusResponse>('/api/v4/status'),
  forecast: (lead: number, asOf?: string) => getJson<V4ForecastResponse>(`/api/v4/forecast${q({ lead, as_of: asOf })}`),
  forecast005: (lead: number, asOf?: string) =>
    getJson<{ as_of: string; lead_days: number; n: number; alerts: number; cells: V4SubCell[] }>(
      `/api/v4/forecast-005${q({ lead, as_of: asOf, min_level: 2 })}`,
    ),
  pixels: (lead: number, asOf?: string, top = 5000) =>
    getJson<{ as_of: string; lead_days: number; pixels: V4Pixel[] }>(`/api/v4/pixels${q({ lead, as_of: asOf, top })}`),
  provinces: (lead: number, asOf?: string) =>
    getJson<{ provinces: V4ProvinceRow[] }>(`/api/v4/province-summary${q({ lead, as_of: asOf })}`),
  hindcast: (asOf: string, target: string) => getJson<V4HindcastResponse>(`/api/v4/hindcast${q({ as_of: asOf, target })}`),
  verification: (lastDays = 90) =>
    getJson<{ rows: number; by_lead: V4VerificationRow[] }>(`/api/v4/verification${q({ last_days: lastDays })}`),
  skill: () => getJson<V4SkillResponse>('/api/v4/skill'),
  limits: () => getJson<V4LimitsResponse>('/api/v4/limits'),
  provinceMatrix: (asOf?: string) => getJson<V4ProvinceMatrix>(`/api/v4/province-matrix${q({ as_of: asOf })}`),
  report: <T,>(name: 'compare_kiemlam_nwp' | 'f1_explain' | 'fire_capture_check') => getJson<T & { served_model?: ServedModel }>(`/api/v4/reports/${name}`),
  lookupMeta: () => getJson<LookupMeta>('/api/v4/lookup/meta'),
  lookupEvents: (qs: string, year?: number, kind: 'press' | 'satellite_gfa' | 'all' = 'press', limit = 80, tier?: LookupTier | 'all') =>
    getJson<{ items: LookupEvent[]; total: number; tier?: string; tier_counts?: LookupTierCounts }>(
      `/api/v4/lookup/events${q({ q: qs, year, kind, limit, tier })}`),
  lookupPlaces: (qs: string) => getJson<{ items: LookupPlace[] }>(`/api/v4/lookup/places${q({ q: qs })}`),
  lookup: (o: { date?: string; lat?: number; lon?: number; grid_id?: string; event_id?: string }) =>
    getJson<LookupResult>(`/api/v4/lookup/query${q(o)}`),
  evalSummary: () => getJson<EvalSummary>('/api/v4/eval/summary'),
  evalDay: (date: string) => getJson<EvalDay>(`/api/v4/eval/day${q({ date })}`),
  hotspots: (hours = 48, forestOnly = false) =>
    getJson<V4HotspotsResponse>(`/api/v4/hotspots${q({ hours, forest_only: forestOnly ? 'true' : undefined })}`),
}

export const RISK_COLORS: Record<number, string> = {
  1: '#A7F3D0',
  2: '#10B981',
  3: '#F59E0B',
  4: '#EF4444',
  5: '#7F1D1D',
}

/** Dải màu liên tục xanh lá → hổ phách → đỏ → đỏ sẫm cho thang cảnh báo (dùng cho chú giải, thanh xác suất). */
export const RISK_GRADIENT = 'linear-gradient(90deg, #10B981 0%, #10B981 12%, #F59E0B 45%, #EF4444 70%, #7F1D1D 100%)'
/** Màu chữ đọc được trên nền trắng cho từng mức (màu ô mức Thấp/TB quá nhạt để làm chữ). */
export const RISK_TEXT: Record<number, string> = { 1: '#047857', 2: '#047857', 3: '#B45309', 4: '#DC2626', 5: '#7F1D1D' }

export const RISK_LABELS: Record<number, string> = {
  1: 'Rất thấp',
  2: 'Thấp',
  3: 'Trung bình (cảnh báo)',
  4: 'Cao',
  5: 'Rất cao',
}
