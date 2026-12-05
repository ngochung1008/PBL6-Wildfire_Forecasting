export type TabId =
  | 'tactical-map'
  | 'topk-watchlist'
  | 'smoke-verify'
  | 'real-fires'
  | 'metrics'
  | 'glossary'

export type ForecastHorizon = 'active' | '24h' | '48h' | '72h'

export type CommercialAlertLevel = 'NORMAL' | 'WATCH' | 'WARNING' | 'CRITICAL'

export interface SystemHealthResponse {
  status: 'healthy' | 'degraded'
  model_verified: boolean
  model_version: string
  smoke_model_enabled: boolean
  n_cells: number
  dataset_min_date: string
  dataset_max_date: string
  thresholds: Record<string, number>
  operational_modes: Record<string, Record<string, unknown>>
  artifacts: Array<{
    path: string
    kind: string
    required: boolean
    verified: boolean
    size_bytes: number
    sha256: string
  }>
}

export interface ModalityBreakdown {
  weather_risk: number
  thermal_anom: number
  forest_mask: number
  smoke_det: number
}

export interface GridForecastItem {
  grid_id: string
  lat_center: number
  lon_center: number
  province: string
  region: string
  forest_ratio: number
  probability: number
  raw_probability: number
  risk_tier: 'LOW' | 'WATCH' | 'HIGH' | 'CRITICAL'
  risk_label_vi: string
  neighbor_max_prob: number
  in_spatial_buffer_30km: boolean
  spatial_veto_passed: boolean
  data_quality: 'OK' | 'DEGRADED' | 'LIVE_METEO'
  modality_scores?: ModalityBreakdown | null
  modality_attribution?: ModalityBreakdown | null
  active_fire_prob: number
  forecast_risk_24h: number
  forecast_risk_48h: number
  forecast_risk_72h: number
  smoke_visual_prob: number
  smoke_sensor_prob: number
  alert_level: CommercialAlertLevel
  trigger_reasons: string
  forest_fuel_fraction: number
  industrial_heat_penalty: number
  rank_daily: number
  rh_min?: number | null
  ffmc?: number | null
  fwi?: number | null
  dmc?: number | null
  dc?: number | null
  vpd_mean?: number | null
  rain_mm?: number | null
  rain_3d?: number | null
  consecutive_dry_days?: number | null
  t2m_max?: number | null
  wind_kmh?: number | null
  fire_prev_30d?: number | null
  days_since_fire?: number | null
}

export interface DailyForecastResponse {
  issue_date: string
  target_date: string
  model_version: string
  data_quality: {
    status: string
    issue_date: string
    expected_cells: number
    present_cells: number
    degraded_cell_ids: string[]
    missing_feature_counts: Record<string, number>
    missing_satellite_obs_days_14d: number
    reasons: string[]
  }
  summary: {
    total_cells: number
    tier_counts: Record<string, number>
    alert_counts: Record<CommercialAlertLevel, number>
    spatial_buffer_cells: number
    max_probability: number
    mean_probability: number
    thresholds_used: Record<string, number>
  }
  top_hotspots: GridForecastItem[]
  cells: GridForecastItem[]
}

export interface SmokeSampleItem {
  id: string
  title: string
  category: 'SMOKE_POSITIVE' | 'FIRE_POSITIVE' | 'HARD_NEGATIVE'
  description: string
  available: boolean
  image_url: string
}

export interface SmokeAnalyzeBox {
  x: number
  y: number
  w: number
  h: number
  confidence: number
  label: string
}

export interface SmokeAnalyzeResponse {
  sample_id?: string
  filename?: string
  scenario_title?: string
  image_url?: string
  smoke_prob: number
  flame_prob: number
  forest_bg_fraction: number
  smoke_detected: boolean
  alert_level: CommercialAlertLevel
  confidence_tier: string
  model_used: string
  inference_ms: number
  image_size: [number, number]
  boxes: SmokeAnalyzeBox[]
  explanation_vi: string
  ranger_action_vi?: string
}

export interface BacktestEventItem {
  event_id: string
  source_type?: string
  name: string
  province: string
  province_display?: string
  region?: string
  grid_id: string
  lat: number
  lon: number
  fire_start_date: string
  fire_end_date?: string
  area_ha?: number
  gt_real_fire_positive?: boolean
  event_detected_window?: boolean
  event_detected_strict?: boolean
  early_warning_72h_hit?: boolean
  lead_time_days?: number
  max_active_fire_prob_window?: number
  max_forecast_24h_pre?: number
  max_forecast_48h_pre?: number
  max_forecast_72h_pre?: number
  alert_level_peak?: string
  [key: string]: unknown
}

export interface BacktestRealFiresResponse {
  catalog_summary: Record<string, unknown>
  overall_2023_2026: Record<string, number | string>
  press_verified_events: Record<string, number | string>
  gfa_major_events: Record<string, number | string>
  events: BacktestEventItem[]
}

export interface ModelBranchMetric {
  model_branch: string
  eval_source: string
  test_samples: number
  threshold: number
  accuracy: number
  balanced_accuracy: number
  precision: number
  recall: number
  specificity: number
  fpr: number
  f1: number
  roc_auc: number | null
  pr_auc: number | null
  brier: number | null
  ece: number | null
  notes?: string
}

export interface BaselineComparisonItem {
  model: string
  scope: string
  precision: number
  recall: number
  f1: number
  roc_auc: number
  highlight: boolean
}

export interface MetricsSummaryResponse {
  all_models: ModelBranchMetric[]
  fusion: Record<string, any>
  baselines_comparison: BaselineComparisonItem[]
}
