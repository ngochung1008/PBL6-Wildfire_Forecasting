export type TabId =
  | 'v4-overview'
  | 'v4-forecast'
  | 'v4-hotspots'
  | 'v4-provinces'
  | 'v4-kiemlam'
  | 'v4-verify'
  | 'v4-hindcast'
  | 'v4-lookup'
  | 'v4-limits'
  | 'v4-evaluation'
  | 'v4-evalmap'
  | 'v4-compare'
  | 'v4-shared2'
  | 'tactical-map'
  | 'topk-watchlist'
  | 'smoke-verify'
  | 'multi-verify'
  | 'real-fires'
  | 'metrics'
  | 'glossary'
  | 'bookmarks'
  | 'admin-users'

export type ForecastHorizon = 'active' | '24h' | '48h' | '72h'

export type CommercialAlertLevel = 'NORMAL' | 'WATCH' | 'WARNING' | 'CRITICAL'

export type ConfidenceLevel = 'HIGH' | 'MEDIUM' | 'LOW'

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
  dl_temporal_risk: number
  dl_temporal_risk_48h?: number
  dl_temporal_risk_72h?: number
  uncertainty_score: number
  confidence_level: ConfidenceLevel
  conformal_lower_24h?: number
  conformal_upper_24h?: number
  cams_pm25: number
  cams_aod: number
  cams_co?: number
  cams_smoke_index?: number
  forest_edge_road_density: number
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
  resolution_deg?: number
  is_live?: boolean
  last_updated_utc?: string | null
  cache_ttl_seconds?: number | null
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
    confidence_counts?: Record<ConfidenceLevel, number>
    spatial_buffer_cells: number
    max_probability: number
    mean_probability: number
    thresholds_used: Record<string, number>
  }
  top_hotspots: GridForecastItem[]
  cells: GridForecastItem[]
}

export interface RiskDriverItem {
  feature: string
  label_vi: string
  raw_value?: number | null
  shap_contribution: number
  direction: 'Tăng nguy cơ' | 'Giảm nguy cơ'
  explanation_vi: string
}

export interface CellDetailResponse {
  issue_date: string
  target_date: string
  is_live?: boolean
  last_updated_utc?: string | null
  cell: GridForecastItem
  weather_history_14d: Array<Record<string, number | string | null>>
  xai_top_drivers: RiskDriverItem[]
  base_log_odds: number
  predicted_log_odds: number
  neighbors_30km: Array<{
    grid_id: string
    province: string
    probability: number
    risk_tier: string
  }>
  data_quality?: DailyForecastResponse['data_quality']
}

export interface SubgridHotspotPoint {
  lat: number
  lon: number
  frp_mw: number
  acq_date: string
  sensor: string
  confidence: string
}

export interface SubgridCellItem {
  subgrid_id: string
  parent_grid_id: string
  sub_row: number
  sub_col: number
  min_lat: number
  min_lon: number
  max_lat: number
  max_lon: number
  lat_center: number
  lon_center: number
  forest_ratio_10m: number
  surface_fuel_10m: number
  fuel_prob_10m: number
  water_urban_10m: number
  viirs_hotspot_count: number
  frp_max_mw: number
  local_active_prob: number
  local_forecast_24h: number
  local_probability: number
  risk_tier: 'LOW' | 'WATCH' | 'HIGH' | 'CRITICAL'
  alert_level: CommercialAlertLevel
}

export interface CellSubgridResponse {
  parent_grid_id: string
  province: string
  region: string
  issue_date: string
  target_date: string
  is_live: boolean
  last_updated_utc?: string | null
  parent_resolution_deg: number
  subgrid_resolution_deg: number
  parent_probability: number
  parent_confidence_level: ConfidenceLevel
  parent_uncertainty_score: number
  total_viirs_hotspots: number
  subcells: SubgridCellItem[]
  hotspots: SubgridHotspotPoint[]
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
  grid_id_010?: string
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
  resolution_deg?: number
  catalog_summary: Record<string, unknown>
  overall_2023_2026: Record<string, number | string>
  grid010_backtest_summary?: Record<string, number | string>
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
  resolution_deg?: number
  n_cells?: number
  all_models: ModelBranchMetric[]
  fusion: Record<string, any>
  fusion_010?: Record<string, any>
  grid010_report?: Record<string, any>
  baselines_comparison: BaselineComparisonItem[]
}
