// apps/web/assets/js/panel_renderer.js
// Hiển thị KPIs, Bảng Top 10, Giải thích Lý do Kích hoạt Tiếng Việt, Thanh Đóng góp 5 Cảm biến & TreeSHAP.

const TRIGGER_REASON_DICTIONARY_VI = {
  ELEVATED_WEATHER_RISK_24H_72H: {
    label: "⚡ Cảnh báo thời tiết khô hạn & FWI 24h–72h cao",
    cls: "reason-warn",
  },
  NON_FOREST_FUEL_GATE_VETO: {
    label: "🛡️ Khóa lọc vùng không có rừng (<15% vật liệu cháy)",
    cls: "reason-veto",
  },
  "THERMAL+SMOKE_CONFIRMED": {
    label: "🔥 Xác thực chéo Dị thường Nhiệt FIRMS + Cột khói",
    cls: "reason-crit",
  },
  ACTIVE_FIRE_HIGH: {
    label: "🚨 Tín hiệu cháy thực tại vượt ngưỡng báo động đỏ",
    cls: "reason-crit",
  },
  ACTIVE_FIRE_PROB_CRITICAL: {
    label: "🚨 Xác suất cháy thực tại (Kênh A) ở mức Khẩn cấp",
    cls: "reason-crit",
  },
  THERMAL_ANOMALY_WARNING: {
    label: "🌡️ Điểm nóng bức xạ nhiệt vệ tinh VIIRS/MODIS cao",
    cls: "reason-warn",
  },
  DRY_FUEL_WEATHER_WATCH: {
    label: "🍂 Theo dõi nhiên liệu rừng khô & độ ẩm giảm thấp",
    cls: "reason-watch",
  },
  CLEAR_LOW_RISK: {
    label: "✅ An toàn — Chưa ghi nhận dị thường nhiệt/khói & FWI thấp",
    cls: "reason-safe",
  },
};

export function translateTriggerReasonsVi(rawReasons) {
  const parts = String(rawReasons || "CLEAR_LOW_RISK")
    .split(/[|,;]+/)
    .map((s) => s.trim())
    .filter(Boolean);
  if (!parts.length) {
    return [TRIGGER_REASON_DICTIONARY_VI.CLEAR_LOW_RISK];
  }
  return parts.map((code) => {
    if (TRIGGER_REASON_DICTIONARY_VI[code]) {
      return TRIGGER_REASON_DICTIONARY_VI[code];
    }
    return {
      label: `ℹ️ ${code.replace(/_/g, " ")}`,
      cls: "reason-watch",
    };
  });
}

export function getCellDisplayScore(cell, viewState = { channel: "forecast", horizon: "24h" }) {
  if (!cell) return 0;
  if (viewState.channel === "active") {
    return Number(cell.active_fire_prob ?? cell.probability ?? 0);
  }
  if (viewState.horizon === "48h") {
    return Number(cell.forecast_risk_48h ?? cell.forecast_risk_24h ?? cell.probability ?? 0);
  }
  if (viewState.horizon === "72h") {
    return Number(cell.forecast_risk_72h ?? cell.forecast_risk_48h ?? cell.probability ?? 0);
  }
  return Number(cell.forecast_risk_24h ?? cell.probability ?? 0);
}

export function getCellDisplayAlert(cell, viewState = { channel: "forecast", horizon: "24h" }) {
  if (!cell) return "NORMAL";
  const fuel = Number(cell.forest_fuel_fraction ?? cell.forest_ratio ?? 0);
  if (fuel < 0.15) return "NORMAL";

  const score = getCellDisplayScore(cell, viewState);
  if (viewState.channel === "active") {
    if (score >= 0.42) return "CRITICAL";
    if (score >= 0.20) return "WARNING";
    if (score >= 0.08) return "WATCH";
    return "NORMAL";
  }

  // Channel B forecast horizon alert mapping:
  // If user is on default 24h and alert_level is already CRITICAL/WARNING/WATCH, keep consistency or reflect horizon score
  if (score >= 0.82 || (viewState.horizon === "24h" && cell.alert_level === "CRITICAL")) return "CRITICAL";
  if (score >= 0.65 || (viewState.horizon === "24h" && cell.alert_level === "WARNING")) return "WARNING";
  if (score >= 0.40 || (viewState.horizon === "24h" && cell.alert_level === "WATCH")) return "WATCH";
  return "NORMAL";
}

function pct(val, digits = 1) {
  if (val == null || Number.isNaN(Number(val))) return "--";
  return `${(Number(val) * 100).toFixed(digits)}%`;
}

function escapeHtml(text) {
  return String(text ?? "").replace(/[&<>"']/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", "\"": "&quot;", "'": "&#39;" }[ch]));
}

export function renderTopKpisAndBanner(dailyData, viewState, filteredCells, onSelectCell, onFilterAlert) {
  const allCells = dailyData.cells || [];
  const counts = { CRITICAL: 0, WARNING: 0, WATCH: 0, NORMAL: 0 };

  for (const c of allCells) {
    const lvl = getCellDisplayAlert(c, viewState);
    counts[lvl] = (counts[lvl] || 0) + 1;
  }

  const critEl = document.getElementById("kpiCriticalCount");
  const warnEl = document.getElementById("kpiWarningCount");
  const watchEl = document.getElementById("kpiWatchCount");
  if (critEl) critEl.textContent = String(counts.CRITICAL);
  if (warnEl) warnEl.textContent = String(counts.WARNING);
  if (watchEl) watchEl.textContent = String(counts.WATCH);

  // Highest risk cell in current view
  const ranked = [...(filteredCells.length ? filteredCells : allCells)].sort(
    (a, b) => getCellDisplayScore(b, viewState) - getCellDisplayScore(a, viewState)
  );
  const topCell = ranked[0] || null;
  const topProbEl = document.getElementById("kpiTopCellProb");
  const topIdEl = document.getElementById("kpiTopCellId");
  const topCardEl = document.getElementById("kpiTopCellCard");

  if (topCell && topProbEl && topIdEl) {
    topProbEl.textContent = pct(getCellDisplayScore(topCell, viewState), 1);
    topIdEl.textContent = `${topCell.province} (${topCell.grid_id})`;
    if (topCardEl) {
      topCardEl.onclick = () => onSelectCell && onSelectCell(topCell.grid_id, true);
    }
  }

  // Click KPI cards to filter by alert level
  document.querySelectorAll(".kpi-card[data-filter-click]").forEach((card) => {
    card.onclick = () => {
      const targetLvl = card.dataset.filterClick;
      if (onFilterAlert) onFilterAlert(targetLvl);
    };
  });

  // Update status strip
  const chLabelEl = document.getElementById("activeChannelLabel");
  const countLabelEl = document.getElementById("filteredCellCountLabel");
  const thScoreCol = document.getElementById("thScoreCol");
  const targetBadge = document.getElementById("targetDateBadge");

  if (chLabelEl) {
    chLabelEl.textContent =
      viewState.channel === "active"
        ? "🔥 Kênh A: Giám sát Cháy Thực tại"
        : `⚡ Kênh B: Dự báo Nguy cơ +${viewState.horizon}`;
  }
  if (countLabelEl) {
    countLabelEl.textContent = `${filteredCells.length} / ${allCells.length} ô lưới`;
  }
  if (thScoreCol) {
    thScoreCol.textContent = viewState.channel === "active" ? "Kênh A" : `+${viewState.horizon}`;
  }
  if (targetBadge) {
    targetBadge.textContent = `Ngày ${dailyData.issue_date}`;
  }

  // Data quality banner
  const banner = document.getElementById("dataQualityBanner");
  const dq = dailyData.data_quality;
  if (!banner) return;
  if (dq && dq.status === "LIVE_METEO") {
    banner.classList.remove("hidden");
    banner.style.background = "var(--risk-low-bg)";
    banner.style.borderColor = "var(--risk-low)";
    document.getElementById("dqBannerTitle").textContent = "Dự báo Thời gian thực Open-Meteo NWP đang bật";
    document.getElementById("dqBannerDesc").textContent = (dq.reasons || []).join(" | ");
  } else {
    banner.classList.add("hidden");
  }
}

export function renderTopHotspotsTable(cells, selectedGridId, viewState, onSelectCell) {
  const tbody = document.getElementById("topHotspotsBody");
  if (!tbody) return;

  const top10 = [...(cells || [])]
    .sort((a, b) => getCellDisplayScore(b, viewState) - getCellDisplayScore(a, viewState))
    .slice(0, 10);

  if (!top10.length) {
    tbody.innerHTML = `<tr><td colspan="5" style="text-align:center;padding:14px;color:var(--text-muted)">Không có ô lưới nào khớp bộ lọc hiện tại.</td></tr>`;
    return;
  }

  tbody.innerHTML = top10
    .map((cell, idx) => {
      const isSelected = cell.grid_id === selectedGridId;
      const score = getCellDisplayScore(cell, viewState);
      const alertLvl = getCellDisplayAlert(cell, viewState);
      const fuelPct = Math.round(Number(cell.forest_fuel_fraction ?? cell.forest_ratio ?? 0) * 100);
      return `
        <tr data-grid-id="${escapeHtml(cell.grid_id)}" class="${isSelected ? "active-row" : ""}">
          <td class="mono" style="color:var(--text-muted);font-weight:700">${idx + 1}</td>
          <td>
            <div style="font-weight:700">${escapeHtml(cell.province)}</div>
            <div class="mono" style="font-size:10px;color:var(--text-muted)">${escapeHtml(cell.grid_id)}</div>
          </td>
          <td><span class="tier-badge tier-${escapeHtml(alertLvl)}">${escapeHtml(alertLvl)}</span></td>
          <td class="mono"><b>${pct(score, 1)}</b></td>
          <td class="mono" style="color:var(--risk-low);font-weight:600">${fuelPct}%</td>
        </tr>
      `;
    })
    .join("");

  tbody.querySelectorAll("tr[data-grid-id]").forEach((tr) => {
    tr.addEventListener("click", () => {
      onSelectCell(tr.dataset.gridId, true);
    });
  });
}

export function renderCellDetailPanel(detailData, viewState, onSelectCell) {
  document.getElementById("cellEmptyState")?.classList.add("hidden");
  const container = document.getElementById("cellDetailContainer");
  container?.classList.remove("hidden");

  const c = detailData.cell;
  const alertLvl = getCellDisplayAlert(c, viewState);
  const fuelFrac = Number(c.forest_fuel_fraction ?? c.forest_ratio ?? 0);

  document.getElementById("detailGridId").textContent = c.grid_id;
  document.getElementById("detailProvince").textContent = `${c.province}`;
  document.getElementById("detailCoords").textContent = `Lat ${c.lat_center.toFixed(3)}°, Lon ${c.lon_center.toFixed(3)}° • ${c.region}`;

  const badge = document.getElementById("detailRiskBadge");
  if (badge) {
    badge.className = `tier-badge tier-${alertLvl}`;
    badge.textContent = alertLvl;
  }

  const fuelBadge = document.getElementById("detailFuelBadge");
  if (fuelBadge) {
    fuelBadge.textContent = `🌲 Rừng: ${(fuelFrac * 100).toFixed(1)}%`;
  }

  // Trigger Reasons in Vietnamese
  const triggerBox = document.getElementById("detailTriggerBadges");
  if (triggerBox) {
    const reasons = translateTriggerReasonsVi(c.trigger_reasons);
    triggerBox.innerHTML = reasons
      .map((r) => `<span class="reason-pill ${escapeHtml(r.cls)}">${escapeHtml(r.label)}</span>`)
      .join("");
  }

  // 4 Horizon Scores
  document.getElementById("detailActiveFireProb").textContent = pct(c.active_fire_prob ?? 0, 1);
  document.getElementById("detailProb24h").textContent = pct(c.forecast_risk_24h ?? c.probability, 1);
  document.getElementById("detailProb48h").textContent = pct(c.forecast_risk_48h ?? c.probability, 1);
  document.getElementById("detailProb72h").textContent = pct(c.forecast_risk_72h ?? c.probability, 1);

  // Veto Gate Badge
  const vetoBadge = document.getElementById("detailVetoBadge");
  if (vetoBadge) {
    const passed = fuelFrac >= 0.15 && c.spatial_veto_passed !== false;
    vetoBadge.textContent = passed ? "✅ Cổng Rừng ≥15%: Đạt" : "🛡️ Cổng Rừng <15%: Khóa Veto";
    vetoBadge.style.color = passed ? "var(--risk-low)" : "var(--risk-crit)";
  }

  // 5-Sensor Modality Contribution Bars (01, 02a, 02b, 03, 04)
  const barsContainer = document.getElementById("modality5BarsContainer");
  if (barsContainer) {
    const mScores = c.modality_scores || {};
    const fiveSensors = [
      {
        name: "01. Độ phủ Nhiên liệu Rừng (SegFormer/U-Net)",
        val: fuelFrac,
        color: "#059669",
      },
      {
        name: "02a. Khói Ảnh Quang học (ConvNeXt + YOLOv8s)",
        val: Number(c.smoke_visual_prob ?? 0),
        color: "#8b5cf6",
      },
      {
        name: "02b. Khí dung Vệ tinh & Cảm biến Khói (TabNet/XGB)",
        val: Number(c.smoke_sensor_prob ?? mScores.smoke_det ?? 0),
        color: "#0284c7",
      },
      {
        name: "03. Dị thường Nhiệt Vệ tinh FIRMS (VIIRS/MODIS)",
        val: Number(mScores.thermal_anom ?? c.active_fire_prob ?? 0),
        color: "#dc2626",
      },
      {
        name: "04. Khí tượng Cháy rừng Đa chân trời (FWI/LGBM)",
        val: Number(c.forecast_risk_24h ?? mScores.weather_risk ?? c.probability ?? 0),
        color: "#ea580c",
      },
    ];

    barsContainer.innerHTML = fiveSensors
      .map((s) => {
        const w = Math.max(2, Math.min(100, Number((s.val * 100).toFixed(1))));
        return `
          <div class="mod-bar-item">
            <div class="mod-bar-head">
              <span class="mod-bar-name">${escapeHtml(s.name)}</span>
              <span class="mod-bar-val mono">${pct(s.val, 1)}</span>
            </div>
            <div class="mod-bar-track">
              <div class="mod-bar-fill" style="width:${w}%;background:${s.color}"></div>
            </div>
          </div>
        `;
      })
      .join("");
  }

  // TreeSHAP Top 4
  const shapContainer = document.getElementById("shapDriversContainer");
  if (shapContainer) {
    shapContainer.innerHTML = (detailData.xai_top_drivers || [])
      .map((d) => {
        const isUp = d.shap_contribution >= 0;
        const sign = isUp ? "+" : "";
        const rawStr = d.raw_value != null ? `(${d.raw_value})` : "";
        return `
          <div class="shap-item ${isUp ? "shap-up" : "shap-down"}">
            <div class="shap-item-head">
              <span>${escapeHtml(d.label_vi)} <small class="mono">${escapeHtml(rawStr)}</small></span>
              <span class="mono ${isUp ? "shap-val-up" : "shap-val-down"}">${sign}${d.shap_contribution.toFixed(3)}</span>
            </div>
            <div class="shap-expl">${escapeHtml(d.explanation_vi)}</div>
          </div>
        `;
      })
      .join("");
  }

  // Neighbors (~30km Queen-8)
  const nbrContainer = document.getElementById("neighborCellsContainer");
  if (nbrContainer) {
    nbrContainer.innerHTML = (detailData.neighbors_30km || [])
      .map(
        (n) => `
        <div class="neighbor-chip" data-grid-id="${escapeHtml(n.grid_id)}">
          <span class="tier-badge tier-${escapeHtml(n.risk_tier)}">${escapeHtml(n.risk_tier)}</span>
          <span><b>${escapeHtml(n.province)}</b></span>
          <span class="mono">${pct(n.probability, 1)}</span>
        </div>
      `
      )
      .join("");

    nbrContainer.querySelectorAll(".neighbor-chip").forEach((chip) => {
      chip.addEventListener("click", () => onSelectCell(chip.dataset.gridId, true));
    });
  }
}

export function renderAssetIntersectSummary(result, onSelectCell) {
  const box = document.getElementById("assetIntersectResult");
  if (!box) return;
  box.classList.remove("hidden");
  const alertText = result.alert_triggered
    ? `<span class="tier-badge tier-CRITICAL">CẢNH BÁO KÍCH HOẠT</span>`
    : `<span class="tier-badge tier-NORMAL">TRONG NGƯỠNG AN TOÀN</span>`;

  const topBufferChips = (result.buffer_30km_cells || [])
    .slice(0, 4)
    .map(
      (c) =>
        `<span class="neighbor-chip" data-grid-id="${escapeHtml(c.grid_id)}"><b>${escapeHtml(c.province)}</b> <span class="mono">${pct(c.probability, 1)}</span></span>`
    )
    .join("");

  box.innerHTML = `
    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:6px;">
      <b>${escapeHtml(result.asset_name)}</b>
      ${alertText}
    </div>
    <div>• Ô lõi cắt trực tiếp: <b class="mono">${result.core_cell_count}</b> ô (Max: <b class="mono">${pct(result.max_core_probability, 1)}</b>)</div>
    <div>• Vùng đệm ~30km: <b class="mono">${result.buffer_30km_cell_count}</b> ô (Max: <b class="mono">${pct(result.max_buffer_probability, 1)}</b>)</div>
    <div style="margin-top:6px; display:flex; flex-wrap:wrap; gap:4px;">${topBufferChips}</div>
  `;

  box.querySelectorAll(".neighbor-chip").forEach((el) => {
    el.addEventListener("click", () => onSelectCell(el.dataset.gridId, true));
  });
}
