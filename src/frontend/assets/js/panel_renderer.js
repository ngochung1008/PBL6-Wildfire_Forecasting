// src/frontend/assets/js/panel_renderer.js
// Dựng DOM cho KPIs, cờ chất lượng OK/DEGRADED/LIVE_METEO, Top 15 điểm nóng và XAI TreeSHAP.

import { renderShapChart, renderWeatherChart } from "./charts.js";

const MODE_LABELS_SHORT = {
  safety_high_recall: "Quét sớm ≥ 2.5%",
  max_f1: "Cân bằng ≥ 17.6%",
  high_specificity: "Nghiêm ngặt ≥ 20.4%",
};

const MODE_DESCRIPTIONS = {
  safety_high_recall: "Chế độ Quét sớm (Recall ≥ 88% | Ngưỡng ≥ 2.49%): Bao phủ tối đa nguy cơ, giảm thiểu bỏ sót cháy rừng.",
  max_f1: "Chế độ Cân bằng Max F1* (Ngưỡng ≥ 17.55% | Vùng đệm 30km ≥ 9.71%): Tối ưu điều phối lực lượng kiểm lâm.",
  high_specificity: "Chế độ Xác minh nghiêm ngặt (Spec > 96% | Ngưỡng ≥ 20.36%): Lọc báo động giả, ưu tiên khẩn cấp.",
};

export function escapeHtml(text) {
  return String(text ?? "").replace(/[&<>"']/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", "\"": "&quot;", "'": "&#39;" }[ch]));
}

export function renderQualityBanner(quality) {
  const pill = document.getElementById("qualityBadge");
  const txt = document.getElementById("qualityText");
  const banner = document.getElementById("degradedAlertBanner");
  const status = quality?.status || "OK";

  if (status === "LIVE_METEO") {
    pill.className = "quality-pill status-live";
    txt.textContent = "LIVE METEO: Open-Meteo Real-time";
    const reasonsHtml = (quality.reasons || []).map((r) => `<li>${escapeHtml(r)}</li>`).join("");
    banner.className = "degraded-banner live-info-banner";
    banner.innerHTML = `<strong>CHẾ ĐỘ THỜI GIAN THỰC (${escapeHtml(quality.issue_date)}):</strong><ul style="margin:4px 0 0 16px">${reasonsHtml}</ul>`;
    banner.classList.remove("hidden");
    return;
  }

  if (status === "DEGRADED") {
    pill.className = "quality-pill status-degraded";
    txt.textContent = "DEGRADED: Thiếu dữ liệu vệ tinh";
    const reasonsHtml = (quality.reasons || []).map((r) => `<li>${escapeHtml(r)}</li>`).join("");
    banner.className = "degraded-banner";
    banner.innerHTML = `<strong>CẢNH BÁO AN TOÀN DỮ LIỆU (${escapeHtml(quality.issue_date)}):</strong><ul style="margin:4px 0 0 16px">${reasonsHtml}</ul>`;
    banner.classList.remove("hidden");
    return;
  }

  pill.className = "quality-pill status-ok";
  txt.textContent = "OK: Vệ tinh & Khí tượng đầy đủ";
  banner.className = "degraded-banner hidden";
  banner.innerHTML = "";
}

export function renderKpisAndMode(dailyData, auditData, mode) {
  if (!dailyData) return;
  const cells = dailyData.cells || [];
  const thr = dailyData.summary?.thresholds_used || {};
  const tCrit = thr.critical_high_specificity ?? 0.20362;
  const tHigh = thr.high_max_f1 ?? 0.175526;
  const tWatch = thr.watch_safety_high_recall ?? 0.024917;

  document.getElementById("kpiCritical").textContent = String(cells.filter((c) => c.probability >= tCrit).length);
  const highCount = cells.filter((c) => c.probability >= tHigh && c.probability < tCrit).length;
  const watchPlusCount = cells.filter((c) => c.probability >= tWatch).length;
  document.getElementById("kpiHigh").textContent = mode === "safety_high_recall" ? `${watchPlusCount} (≥WATCH)` : String(highCount);
  document.getElementById("kpiBuffer").textContent = String(dailyData.summary?.spatial_buffer_cells ?? 0);

  const spAuc = auditData?.models_telemetry?.lgbm?.test_spatial_metrics?.spatial_roc_auc;
  document.getElementById("kpiSpatialAuc").textContent = spAuc != null ? `${(spAuc * 100).toFixed(2)}%` : "--";
  document.getElementById("kpiModeHint").textContent = MODE_DESCRIPTIONS[mode] || "";
  document.getElementById("mapModeLegend").textContent = `(${MODE_LABELS_SHORT[mode] || mode})`;
}

export function renderHotspotItems({ dailyData, regionFilter, searchQuery, selectedGridId, onSelect }) {
  const listEl = document.getElementById("hotspotList");
  if (!listEl || !dailyData) return;

  const q = (searchQuery || "").trim().toLowerCase();
  const items = (dailyData.cells || [])
    .filter((c) => {
      if (regionFilter && c.region !== regionFilter) return false;
      if (q && !c.province.toLowerCase().includes(q) && !c.grid_id.toLowerCase().includes(q)) return false;
      return true;
    })
    .sort((a, b) => b.probability - a.probability)
    .slice(0, 15);

  if (items.length === 0) {
    listEl.innerHTML = `<div class="empty-state">Không tìm thấy ô lưới phù hợp bộ lọc.</div>`;
    return;
  }

  listEl.innerHTML = items
    .map((c, idx) => {
      const selCls = c.grid_id === selectedGridId ? "selected" : "";
      return `
        <div class="hotspot-item ${selCls}" data-hotspot-id="${escapeHtml(c.grid_id)}">
          <div>
            <div><b>#${idx + 1} ${escapeHtml(c.province)}</b> <span class="badge-subtle">${escapeHtml(c.region)}</span></div>
            <div class="brand-sub mono">${escapeHtml(c.grid_id)} • FFMC ${c.ffmc?.toFixed(1) ?? "--"} • RH ${c.rh_min?.toFixed(0) ?? "--"}%</div>
          </div>
          <div style="text-align:right">
            <div class="mono" style="font-weight:700">${(c.probability * 100).toFixed(2)}%</div>
            <span class="risk-pill tier-${escapeHtml(c.risk_tier)}">${escapeHtml(c.risk_tier)}</span>
          </div>
        </div>
      `;
    })
    .join("");

  listEl.querySelectorAll("[data-hotspot-id]").forEach((row) => {
    row.addEventListener("click", () => onSelect(row.dataset.hotspotId));
  });
}

export function renderCellDetailPanel(detail, onSelectNeighbor) {
  document.getElementById("cellEmptyState").classList.add("hidden");
  document.getElementById("cellDetailContent").classList.remove("hidden");

  const c = detail.cell;
  document.getElementById("cellTitle").textContent = `${c.province} • ${c.grid_id}`;
  document.getElementById("cellSubtitle").textContent = `${c.region} • (${c.lat_center}°N, ${c.lon_center}°E) • Tỷ lệ rừng ${(c.forest_ratio * 100).toFixed(0)}%`;

  const qBadge = document.getElementById("cellQualityBadge");
  qBadge.textContent = c.data_quality;
  qBadge.className = `mini-pill ${
    c.data_quality === "DEGRADED" ? "tier-HIGH" : c.data_quality === "LIVE_METEO" ? "tier-LIVE" : "tier-LOW"
  }`;

  document.getElementById("cellProbValue").textContent = `${(c.probability * 100).toFixed(2)}%`;
  const rBadge = document.getElementById("cellRiskBadge");
  rBadge.textContent = c.risk_tier;
  rBadge.className = `risk-pill tier-${c.risk_tier}`;

  const fireMissingTxt = c.data_quality === "LIVE_METEO" ? "NaN (Khí tượng)" : "NaN (Khuyết)";
  document.getElementById("cellMetricsRow").innerHTML = `
    <div class="metric-chip"><span>Độ ẩm RH min</span><strong class="mono">${c.rh_min != null ? `${c.rh_min.toFixed(1)}%` : "NaN"}</strong></div>
    <div class="metric-chip"><span>Khô hạn FFMC</span><strong class="mono">${c.ffmc != null ? c.ffmc.toFixed(1) : "NaN"}</strong></div>
    <div class="metric-chip"><span>Cháy 30d trước</span><strong class="mono">${c.fire_prev_30d != null ? c.fire_prev_30d.toFixed(0) : fireMissingTxt}</strong></div>
  `;
  document.getElementById("cellLogOdds").textContent = `margin ${detail.predicted_log_odds >= 0 ? "+" : ""}${detail.predicted_log_odds.toFixed(2)}`;
  document.getElementById("shapDriversList").innerHTML = (detail.xai_top_drivers || [])
    .map((d) => `<div class="xai-item ${d.shap_contribution < 0 ? "down" : ""}">${escapeHtml(d.explanation_vi)}</div>`)
    .join("");

  renderShapChart(document.getElementById("shapChart"), detail.xai_top_drivers);
  renderWeatherChart(document.getElementById("weatherChart"), detail.weather_history_14d);

  const nbrEl = document.getElementById("neighborsList");
  nbrEl.innerHTML = (detail.neighbors_30km || [])
    .map((n) => `<button type="button" class="nbr-chip risk-${escapeHtml(n.risk_tier)}" data-nbr-id="${escapeHtml(n.grid_id)}">${escapeHtml(n.province)} (${(n.probability * 100).toFixed(1)}%)</button>`)
    .join("");
  nbrEl.querySelectorAll("[data-nbr-id]").forEach((btn) => btn.addEventListener("click", () => onSelectNeighbor(btn.dataset.nbrId)));
}
