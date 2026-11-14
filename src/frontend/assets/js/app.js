// src/frontend/assets/js/app.js
// Điều phối trạng thái ứng dụng B2B, dự báo Live Open-Meteo ngày mai, chuyển lớp bản đồ & bộ lọc.

import { fetchCellDetail, fetchDailyForecast, fetchSystemAudit, fetchSystemHealth } from "./api.js";
import { AssetMonitorController } from "./asset_monitor.js";
import { renderAuditModalContent } from "./audit_modal.js";
import { WildfireMapController } from "./map.js";
import {
  renderCellDetailPanel,
  renderHotspotItems,
  renderKpisAndMode,
  renderQualityBanner,
} from "./panel_renderer.js";

const state = {
  issueDate: "",
  isLive: false,
  mode: "max_f1",
  regionFilter: "",
  searchQuery: "",
  selectedGridId: null,
  dailyData: null,
  auditData: null,
  healthData: null,
};

const mapCtrl = new WildfireMapController("map", (gridId) => selectCell(gridId, false));
const assetCtrl = new AssetMonitorController({
  mapController: mapCtrl,
  getIssueDate: () => (state.isLive ? "" : state.issueDate || state.dailyData?.issue_date || ""),
  getIsLive: () => state.isLive,
  onSelectCell: (gridId) => selectCell(gridId, true),
});

function populateRegionFilter(cells) {
  const sel = document.getElementById("regionFilter");
  if (!sel || sel.options.length > 1) return;
  for (const reg of [...new Set(cells.map((c) => c.region))].sort()) {
    const opt = document.createElement("option");
    opt.value = reg;
    opt.textContent = reg;
    sel.appendChild(opt);
  }
}

function refreshHotspots() {
  renderHotspotItems({
    dailyData: state.dailyData,
    regionFilter: state.regionFilter,
    searchQuery: state.searchQuery,
    selectedGridId: state.selectedGridId,
    onSelect: (gid) => selectCell(gid, true),
  });
}

async function selectCell(gridId, shouldZoom = true) {
  if (!gridId || !state.dailyData) return;
  state.selectedGridId = gridId;
  refreshHotspots();
  if (shouldZoom) {
    mapCtrl.focusCell(gridId, 8);
  } else {
    mapCtrl.updateVisualMode(state.mode, state.dailyData.summary.thresholds_used, gridId, state.regionFilter);
  }

  const emptyEl = document.getElementById("cellEmptyState");
  try {
    const detail = await fetchCellDetail(gridId, state.isLive ? "" : state.issueDate, state.isLive);
    if (state.selectedGridId !== gridId) return;
    renderCellDetailPanel(detail, (nbrId) => selectCell(nbrId, true));
  } catch (err) {
    emptyEl.classList.remove("hidden");
    emptyEl.textContent = `Không tải được chi tiết ô lưới: ${err.message}`;
  }
}

async function loadForecast(dateStr, live = false) {
  const liveBtn = document.getElementById("btnLiveForecast");
  if (live && liveBtn) {
    liveBtn.disabled = true;
    liveBtn.textContent = "Đang tải Open-Meteo...";
  }
  try {
    const daily = await fetchDailyForecast(live ? "" : dateStr, live);
    state.isLive = Boolean(live || daily?.data_quality?.status === "LIVE_METEO");
    state.dailyData = daily;
    state.issueDate = daily.issue_date;

    document.getElementById("datePicker").value = daily.issue_date;
    document.getElementById("targetDateLabel").textContent = state.isLive
      ? `LIVE ngày mai ${daily.target_date} (phát tin Open-Meteo ${daily.issue_date})`
      : `Dự báo cho ngày ${daily.target_date} (phát tin ${daily.issue_date})`;

    document.querySelectorAll(".preset-date-btn").forEach((b) => {
      b.classList.toggle("active", !state.isLive && b.dataset.date === daily.issue_date);
    });
    liveBtn?.classList.toggle("active", state.isLive);

    populateRegionFilter(daily.cells || []);
    renderQualityBanner(daily.data_quality);
    renderKpisAndMode(state.dailyData, state.auditData, state.mode);

    const defaultCellId = state.selectedGridId && daily.cells.some((c) => c.grid_id === state.selectedGridId)
      ? state.selectedGridId
      : daily.top_hotspots?.[0]?.grid_id;

    mapCtrl.renderCells(daily.cells, {
      mode: state.mode,
      thresholds: daily.summary.thresholds_used,
      selectedGridId: defaultCellId,
      regionFilter: state.regionFilter,
    });

    if (defaultCellId) await selectCell(defaultCellId, false);
    await assetCtrl.refreshIfActive();
  } catch (err) {
    const banner = document.getElementById("degradedAlertBanner");
    if (banner) {
      banner.className = "degraded-banner";
      banner.textContent = `Không tải được bản tin (${live ? "Live Open-Meteo" : dateStr}): ${err.message}`;
      banner.classList.remove("hidden");
    }
    throw err;
  } finally {
    if (liveBtn) {
      liveBtn.disabled = false;
      liveBtn.textContent = "● Dự báo ngày mai (Live)";
    }
  }
}

function wireEvents() {
  document.getElementById("datePicker")?.addEventListener("change", (e) => {
    if (e.target.value) loadForecast(e.target.value, false);
  });
  document.querySelectorAll(".preset-date-btn").forEach((b) => {
    b.addEventListener("click", () => loadForecast(b.dataset.date, false));
  });
  document.getElementById("btnLiveForecast")?.addEventListener("click", () => loadForecast("", true));

  document.querySelectorAll(".basemap-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".basemap-btn").forEach((b) => b.classList.toggle("active", b === btn));
      mapCtrl.setBaseLayer(btn.dataset.basemap);
    });
  });

  document.querySelectorAll(".mode-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.mode = btn.dataset.mode;
      document.querySelectorAll(".mode-btn").forEach((b) => b.classList.toggle("active", b === btn));
      renderKpisAndMode(state.dailyData, state.auditData, state.mode);
      if (state.dailyData) {
        mapCtrl.updateVisualMode(state.mode, state.dailyData.summary.thresholds_used, state.selectedGridId, state.regionFilter);
      }
    });
  });

  document.getElementById("regionFilter")?.addEventListener("change", (e) => {
    state.regionFilter = e.target.value;
    refreshHotspots();
    if (state.dailyData) mapCtrl.updateVisualMode(state.mode, state.dailyData.summary.thresholds_used, state.selectedGridId, state.regionFilter);
  });
  document.getElementById("searchCellInput")?.addEventListener("input", (e) => {
    state.searchQuery = e.target.value;
    refreshHotspots();
  });
  document.getElementById("qualityBadge")?.addEventListener("click", () => {
    const banner = document.getElementById("degradedAlertBanner");
    const st = state.dailyData?.data_quality?.status;
    if (st === "DEGRADED" || st === "LIVE_METEO") banner?.classList.toggle("hidden");
  });

  const modal = document.getElementById("auditModal");
  document.getElementById("openAuditBtn")?.addEventListener("click", async () => {
    if (!state.auditData) state.auditData = await fetchSystemAudit();
    if (!state.healthData) state.healthData = await fetchSystemHealth();
    renderAuditModalContent(document.getElementById("auditModalBody"), state.auditData, state.healthData);
    modal?.classList.remove("hidden");
  });
  document.getElementById("closeAuditBtn")?.addEventListener("click", () => modal?.classList.add("hidden"));
  modal?.querySelector("[data-close-modal='true']")?.addEventListener("click", () => modal.classList.add("hidden"));
  document.addEventListener("keydown", (e) => e.key === "Escape" && modal?.classList.add("hidden"));
}

async function initApp() {
  wireEvents();
  const [audit, health] = await Promise.all([fetchSystemAudit(), fetchSystemHealth(), loadForecast("2024-03-15", false)]);
  state.auditData = audit;
  state.healthData = health;
  renderKpisAndMode(state.dailyData, state.auditData, state.mode);
}

initApp().catch((err) => {
  document.getElementById("cellEmptyState").textContent = `Lỗi khởi tạo ứng dụng: ${err.message}`;
});
