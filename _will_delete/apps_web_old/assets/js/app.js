// apps/web/assets/js/app.js
// Bộ điều phối Trung tâm Chỉ huy Cảnh báo Sớm Cháy rừng Quốc gia (VNF-AI Command Center)

import {
  fetchBacktestEvents,
  fetchCellDetail,
  fetchDailyForecast,
  fetchNrtFireStatus,
  fetchSystemAudit,
  fetchSystemHealth,
  postSimulateNrtFire,
  postSmokeDetectFile,
  postSmokeDetectSample,
} from "./api.js";
import { AssetMonitorController } from "./asset_monitor.js";
import { renderAuditModalContent } from "./audit_modal.js";
import { renderHorizonTrendChart, renderWeatherHistoryChart } from "./charts.js";
import { WildfireMapController } from "./map.js";
import {
  getCellDisplayAlert,
  getCellDisplayScore,
  renderCellDetailPanel,
  renderTopHotspotsTable,
  renderTopKpisAndBanner,
} from "./panel_renderer.js";
import { SaasPanelController } from "./saas_panel.js";

const state = {
  health: null,
  audit: null,
  dailyData: null,
  backtestData: null,
  currentDate: null,
  selectedGridId: null,
  liveMeteo: false,
  theme: "light",
  viewState: {
    channel: "forecast", // "active" (Channel A) | "forecast" (Channel B)
    horizon: "24h",      // "24h" | "48h" | "72h"
    alertFilter: "ALL",  // "ALL" | "CRITICAL" | "WARNING" | "WATCH" | "NORMAL"
    regionFilter: "ALL", // "ALL" | region or province
    showForestLayer: false,
    showBacktestLayer: true,
  },
};

let mapCtrl = null;
let assetCtrl = null;
let saasCtrl = null;
let uploadedSmokeImageObj = null;

async function initApp() {
  mapCtrl = new WildfireMapController("map", handleSelectCell);
  assetCtrl = new AssetMonitorController(
    mapCtrl,
    () => state.currentDate,
    handleSelectCell,
    () => state.liveMeteo
  );
  saasCtrl = new SaasPanelController("saasConfigContainer");
  saasCtrl.init();

  bindTopbarEvents();
  bindMapToolbarEvents();
  bindModalEvents();
  bindSmokeDemoEvents();
  bindNrtMonitorEvents();

  try {
    const [health, audit, backtestData] = await Promise.all([
      fetchSystemHealth(),
      fetchSystemAudit(),
      fetchBacktestEvents().catch(() => null),
    ]);
    state.health = health;
    state.audit = audit;
    state.backtestData = backtestData;

    updateHealthPill(health);
    configureDatePicker(health);
    renderAuditModalContent(document.getElementById("auditModalBody"), audit, health, backtestData);

    await loadDailyForecast(health.dataset_max_date);
    if (backtestData?.events) {
      mapCtrl.renderBacktestEvents(backtestData.events, state.viewState.showBacktestLayer, handleJumpToBacktestEvent);
    }
    await refreshNrtStatus();
  } catch (err) {
    const healthText = document.getElementById("healthText");
    if (healthText) healthText.textContent = `Lỗi kết nối API: ${err.message}`;
  }
}

function updateHealthPill(health) {
  const badge = document.getElementById("healthBadge");
  const text = document.getElementById("healthText");
  if (!badge || !text) return;
  const verifiedCount = (health.artifacts || []).filter((a) => a.verified).length;
  if (health.model_verified) {
    text.textContent = `6 Models Verified (${verifiedCount}/${health.artifacts.length}) • ${health.n_cells} Ô VN_025`;
  } else {
    badge.style.background = "var(--risk-high-bg)";
    badge.style.color = "var(--risk-high)";
    text.textContent = `Degraded (${verifiedCount}/${health.artifacts.length} artifacts)`;
  }
}

function configureDatePicker(health) {
  const input = document.getElementById("issueDateSelect");
  if (!input) return;
  input.min = health.dataset_min_date;
  input.max = health.dataset_max_date;
  input.value = health.dataset_max_date;
}

function populateRegionFilter(cells) {
  const select = document.getElementById("regionFilter");
  if (!select || select.options.length > 1) return;

  const regions = Array.from(new Set(cells.map((c) => c.region).filter(Boolean))).sort();
  const provinces = Array.from(new Set(cells.map((c) => c.province).filter(Boolean))).sort();

  const optGroupReg = document.createElement("optgroup");
  optGroupReg.label = "Vùng Sinh thái";
  for (const r of regions) {
    const opt = document.createElement("option");
    opt.value = `REGION:${r}`;
    opt.textContent = `Vùng: ${r}`;
    optGroupReg.appendChild(opt);
  }
  select.appendChild(optGroupReg);

  const optGroupProv = document.createElement("optgroup");
  optGroupProv.label = "Tỉnh / Thành phố";
  for (const p of provinces) {
    const opt = document.createElement("option");
    opt.value = `PROV:${p}`;
    opt.textContent = p;
    optGroupProv.appendChild(opt);
  }
  select.appendChild(optGroupProv);
}

function getFilteredCells() {
  if (!state.dailyData?.cells) return [];
  return state.dailyData.cells.filter((cell) => {
    if (state.viewState.alertFilter !== "ALL") {
      const lvl = getCellDisplayAlert(cell, state.viewState);
      if (lvl !== state.viewState.alertFilter) return false;
    }
    if (state.viewState.regionFilter !== "ALL") {
      if (state.viewState.regionFilter.startsWith("REGION:")) {
        const reg = state.viewState.regionFilter.slice(7);
        if (cell.region !== reg) return false;
      } else if (state.viewState.regionFilter.startsWith("PROV:")) {
        const prov = state.viewState.regionFilter.slice(5);
        if (cell.province !== prov) return false;
      }
    }
    return true;
  });
}

function refreshActiveViews() {
  if (!state.dailyData) return;
  const filteredCells = getFilteredCells();

  renderTopKpisAndBanner(
    state.dailyData,
    state.viewState,
    filteredCells,
    handleSelectCell,
    (targetAlertLvl) => {
      const sel = document.getElementById("alertLevelFilter");
      const nextVal = state.viewState.alertFilter === targetAlertLvl ? "ALL" : targetAlertLvl;
      state.viewState.alertFilter = nextVal;
      if (sel) sel.value = nextVal;
      refreshActiveViews();
    }
  );

  mapCtrl.renderDailyCells(filteredCells, state.selectedGridId, state.viewState);
  renderTopHotspotsTable(filteredCells, state.selectedGridId, state.viewState, handleSelectCell);
}

export async function loadDailyForecast(dateStr) {
  state.currentDate = dateStr;
  const dailyData = await fetchDailyForecast(dateStr, state.liveMeteo);
  state.dailyData = dailyData;

  populateRegionFilter(dailyData.cells || []);

  const ranked = [...(dailyData.cells || [])].sort(
    (a, b) => getCellDisplayScore(b, state.viewState) - getCellDisplayScore(a, state.viewState)
  );
  const defaultCellId = state.selectedGridId || ranked[0]?.grid_id;

  refreshActiveViews();

  if (defaultCellId) {
    await handleSelectCell(defaultCellId, false);
  }
}

async function handleSelectCell(gridId, flyTo = false) {
  state.selectedGridId = gridId;
  mapCtrl.highlightCell(gridId, flyTo);
  renderTopHotspotsTable(getFilteredCells(), gridId, state.viewState, handleSelectCell);

  const detail = await fetchCellDetail(gridId, state.currentDate, state.liveMeteo);
  renderCellDetailPanel(detail, state.viewState, handleSelectCell);
  renderHorizonTrendChart("horizonTrendChart", detail.cell);
  renderWeatherHistoryChart("weatherHistoryChart", detail.weather_history_14d);
}

async function handleJumpToBacktestEvent(eventStartDate, eventGridId) {
  const dateInput = document.getElementById("issueDateSelect");
  if (dateInput && state.health) {
    const clampedDate =
      eventStartDate < state.health.dataset_min_date
        ? state.health.dataset_min_date
        : eventStartDate > state.health.dataset_max_date
          ? state.health.dataset_max_date
          : eventStartDate;
    dateInput.value = clampedDate;
    state.selectedGridId = eventGridId;
    await loadDailyForecast(clampedDate);
    mapCtrl.highlightCell(eventGridId, true);
  }
}

function bindTopbarEvents() {
  // Date Picker
  document.getElementById("issueDateSelect")?.addEventListener("change", async (e) => {
    if (e.target.value) {
      await loadDailyForecast(e.target.value);
    }
  });

  // 2-Channel View Switcher (Channel A vs Channel B)
  const btnActive = document.getElementById("btnChannelActive");
  const btnForecast = document.getElementById("btnChannelForecast");
  const forecastGroup = document.getElementById("channelForecastGroup");

  btnActive?.addEventListener("click", () => {
    state.viewState.channel = "active";
    btnActive.classList.add("active");
    btnForecast?.classList.remove("active");
    forecastGroup?.classList.remove("active");
    refreshActiveViews();
  });

  btnForecast?.addEventListener("click", () => {
    state.viewState.channel = "forecast";
    btnForecast.classList.add("active");
    forecastGroup?.classList.add("active");
    btnActive?.classList.remove("active");
    refreshActiveViews();
  });

  // Horizon Pills (+24h | +48h | +72h)
  document.querySelectorAll("#horizonSwitcher .hz-pill").forEach((pill) => {
    pill.addEventListener("click", () => {
      state.viewState.channel = "forecast";
      state.viewState.horizon = pill.dataset.horizon;
      btnForecast?.classList.add("active");
      forecastGroup?.classList.add("active");
      btnActive?.classList.remove("active");

      document.querySelectorAll("#horizonSwitcher .hz-pill").forEach((p) => p.classList.remove("active"));
      pill.classList.add("active");
      refreshActiveViews();
    });
  });

  // Alert Level Filter
  document.getElementById("alertLevelFilter")?.addEventListener("change", (e) => {
    state.viewState.alertFilter = e.target.value;
    refreshActiveViews();
  });

  // Region / Province Filter
  document.getElementById("regionFilter")?.addEventListener("change", (e) => {
    state.viewState.regionFilter = e.target.value;
    const filtered = getFilteredCells();
    refreshActiveViews();
    if (filtered.length > 0 && state.viewState.regionFilter !== "ALL") {
      mapCtrl.highlightCell(filtered[0].grid_id, true);
    }
  });

  // Live Meteo NWP Toggle
  document.getElementById("liveMeteoToggle")?.addEventListener("change", async (e) => {
    state.liveMeteo = Boolean(e.target.checked);
    await loadDailyForecast(state.currentDate);
  });

  // CSV & JSON Export
  document.getElementById("btnExportCsv")?.addEventListener("click", () => exportCurrentGrid("csv"));
  document.getElementById("btnExportJson")?.addEventListener("click", () => exportCurrentGrid("json"));

  // Theme Toggle (Light / Dark Mode)
  document.getElementById("btnThemeToggle")?.addEventListener("click", () => {
    const nextTheme = state.theme === "light" ? "dark" : "light";
    state.theme = nextTheme;
    document.documentElement.setAttribute("data-theme", nextTheme);
    const btn = document.getElementById("btnThemeToggle");
    if (btn) btn.textContent = nextTheme === "dark" ? "☀️" : "🌙";

    // Sync default map basemap with theme
    const baseSel = document.getElementById("basemapSelect");
    if (nextTheme === "dark" && mapCtrl.activeBaseKey === "carto_light") {
      mapCtrl.setBasemap("carto_dark");
      if (baseSel) baseSel.value = "carto_dark";
    } else if (nextTheme === "light" && mapCtrl.activeBaseKey === "carto_dark") {
      mapCtrl.setBasemap("carto_light");
      if (baseSel) baseSel.value = "carto_light";
    }
  });
}

function bindMapToolbarEvents() {
  document.getElementById("toggleForestLayer")?.addEventListener("change", (e) => {
    state.viewState.showForestLayer = Boolean(e.target.checked);
    refreshActiveViews();
  });

  document.getElementById("toggleBacktestLayer")?.addEventListener("change", (e) => {
    state.viewState.showBacktestLayer = Boolean(e.target.checked);
    if (state.backtestData?.events) {
      mapCtrl.renderBacktestEvents(
        state.backtestData.events,
        state.viewState.showBacktestLayer,
        handleJumpToBacktestEvent
      );
    }
  });

  document.getElementById("btnJumpVietnam")?.addEventListener("click", () => mapCtrl.jumpToRegion("vietnam"));
  document.getElementById("btnJumpHoangSa")?.addEventListener("click", () => mapCtrl.jumpToRegion("hoang_sa"));
  document.getElementById("btnJumpTruongSa")?.addEventListener("click", () => mapCtrl.jumpToRegion("truong_sa"));

  document.getElementById("basemapSelect")?.addEventListener("change", (e) => {
    mapCtrl.setBasemap(e.target.value);
  });
}

function exportCurrentGrid(format = "csv") {
  const cells = getFilteredCells();
  if (!cells.length) return;
  const dateTag = state.currentDate || "latest";

  if (format === "json") {
    const blob = new Blob([JSON.stringify(cells, null, 2)], { type: "application/json;charset=utf-8" });
    triggerDownload(blob, `vietnam_wildfire_alerts_${dateTag}.json`);
    return;
  }

  const headers = [
    "grid_id",
    "province",
    "region",
    "lat_center",
    "lon_center",
    "alert_level",
    "active_fire_prob",
    "forecast_risk_24h",
    "forecast_risk_48h",
    "forecast_risk_72h",
    "forest_fuel_fraction",
    "trigger_reasons",
  ];
  const rows = cells.map((c) =>
    headers
      .map((h) => {
        const val = c[h] ?? "";
        return `"${String(val).replace(/"/g, '""')}"`;
      })
      .join(",")
  );
  const csvContent = "\uFEFF" + [headers.join(","), ...rows].join("\n");
  const blob = new Blob([csvContent], { type: "text/csv;charset=utf-8" });
  triggerDownload(blob, `vietnam_wildfire_alerts_${dateTag}.csv`);
}

function triggerDownload(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

function bindModalEvents() {
  const auditModal = document.getElementById("auditModal");
  document.getElementById("btnOpenAuditModal")?.addEventListener("click", () => {
    auditModal?.classList.remove("hidden");
  });
  document.getElementById("btnCloseAuditModal")?.addEventListener("click", () => {
    auditModal?.classList.add("hidden");
  });
  auditModal?.addEventListener("click", (e) => {
    if (e.target === auditModal) auditModal.classList.add("hidden");
  });
}

function bindSmokeDemoEvents() {
  const smokeModal = document.getElementById("smokeDemoModal");
  document.getElementById("btnOpenSmokeModal")?.addEventListener("click", async () => {
    smokeModal?.classList.remove("hidden");
    await runSmokePresetScenario("forest_smoke_plume");
  });
  document.getElementById("btnCloseSmokeModal")?.addEventListener("click", () => {
    smokeModal?.classList.add("hidden");
  });
  smokeModal?.addEventListener("click", (e) => {
    if (e.target === smokeModal) smokeModal.classList.add("hidden");
  });

  document.querySelectorAll(".smoke-preset-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      document.querySelectorAll(".smoke-preset-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      uploadedSmokeImageObj = null;
      await runSmokePresetScenario(btn.dataset.sample);
    });
  });

  const fileInput = document.getElementById("smokeImageInput");
  fileInput?.addEventListener("change", async (e) => {
    const file = e.target.files?.[0];
    if (file) {
      await handleUploadedSmokeFile(file);
    }
  });
}

async function runSmokePresetScenario(sampleId) {
  try {
    const res = await postSmokeDetectSample(sampleId);
    updateSmokeModalUi(res, sampleId, null);
  } catch (err) {
    console.error("Smoke preset error:", err);
  }
}

async function handleUploadedSmokeFile(file) {
  try {
    const imgUrl = URL.createObjectURL(file);
    const img = new Image();
    img.onload = async () => {
      uploadedSmokeImageObj = img;
      const res = await postSmokeDetectFile(file);
      updateSmokeModalUi(res, null, img);
      URL.revokeObjectURL(imgUrl);
    };
    img.src = imgUrl;
  } catch (err) {
    console.error("Smoke upload error:", err);
  }
}

function updateSmokeModalUi(res, sampleId, uploadedImg) {
  const badge = document.getElementById("smokeAlertBadge");
  if (badge) {
    badge.className = `tier-badge tier-${res.alert_level}`;
    badge.textContent = res.alert_level;
  }

  const sp = Math.round((res.smoke_prob || 0) * 1000) / 10;
  const fp = Math.round((res.flame_prob || 0) * 1000) / 10;
  const bg = Math.round((res.forest_bg_fraction || 0) * 1000) / 10;

  document.getElementById("smokeProbVal").textContent = `${sp}%`;
  document.getElementById("smokeProbBar").style.width = `${Math.min(100, sp)}%`;
  document.getElementById("flameProbVal").textContent = `${fp}%`;
  document.getElementById("flameProbBar").style.width = `${Math.min(100, fp)}%`;
  document.getElementById("forestBgVal").textContent = `${bg}%`;
  document.getElementById("forestBgBar").style.width = `${Math.min(100, bg)}%`;

  document.getElementById("smokeExplanationText").textContent = res.explanation_vi || "";
  document.getElementById("smokeMetaInfo").textContent = `${res.model_used} • Latency: ${res.inference_ms} ms`;

  renderSmokeSceneOnCanvas(res, sampleId, uploadedImg);
}

function renderSmokeSceneOnCanvas(res, sampleId, uploadedImg) {
  const canvas = document.getElementById("smokePreviewCanvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const W = canvas.width;
  const H = canvas.height;
  ctx.clearRect(0, 0, W, H);

  if (uploadedImg) {
    ctx.drawImage(uploadedImg, 0, 0, W, H);
  } else {
    // Vẽ khung cảnh trực quan cho kịch bản mẫu để hiển thị ROI bounding boxes
    const skyGrad = ctx.createLinearGradient(0, 0, 0, H * 0.55);
    if (sampleId === "intense_crown_fire") {
      skyGrad.addColorStop(0, "#1e293b");
      skyGrad.addColorStop(1, "#7c2d12");
    } else if (sampleId === "morning_fog_false_alarm") {
      skyGrad.addColorStop(0, "#cbd5e1");
      skyGrad.addColorStop(1, "#94a3b8");
    } else {
      skyGrad.addColorStop(0, "#38bdf8");
      skyGrad.addColorStop(1, "#bae6fd");
    }
    ctx.fillStyle = skyGrad;
    ctx.fillRect(0, 0, W, H);

    // Dãy núi rừng phía xa
    ctx.fillStyle = sampleId === "morning_fog_false_alarm" ? "#64748b" : "#14532d";
    ctx.beginPath();
    ctx.moveTo(0, H * 0.58);
    ctx.lineTo(W * 0.25, H * 0.42);
    ctx.lineTo(W * 0.55, H * 0.52);
    ctx.lineTo(W * 0.82, H * 0.38);
    ctx.lineTo(W, H * 0.54);
    ctx.lineTo(W, H);
    ctx.lineTo(0, H);
    ctx.closePath();
    ctx.fill();

    // Tán rừng tiền cảnh
    ctx.fillStyle = "#166534";
    ctx.fillRect(0, H * 0.64, W, H * 0.36);

    if (sampleId === "forest_smoke_plume" || sampleId === "intense_crown_fire") {
      // Vẽ cột khói bốc lên
      for (let i = 0; i < 9; i++) {
        const cx = W * (0.42 + i * 0.018);
        const cy = H * (0.58 - i * 0.048);
        const rad = 24 + i * 9;
        const g = ctx.createRadialGradient(cx, cy, 4, cx, cy, rad);
        g.addColorStop(0, sampleId === "intense_crown_fire" ? "rgba(203,213,225,0.88)" : "rgba(241,245,249,0.85)");
        g.addColorStop(1, "rgba(148,163,184,0)");
        ctx.fillStyle = g;
        ctx.beginPath();
        ctx.arc(cx, cy, rad, 0, Math.PI * 2);
        ctx.fill();
      }
    }
    if (sampleId === "intense_crown_fire") {
      // Vẽ lõi lửa đỏ cam
      const fg = ctx.createRadialGradient(W * 0.46, H * 0.64, 5, W * 0.46, H * 0.64, 55);
      fg.addColorStop(0, "rgba(254, 240, 138, 0.95)");
      fg.addColorStop(0.5, "rgba(234, 88, 12, 0.85)");
      fg.addColorStop(1, "rgba(220, 38, 38, 0)");
      ctx.fillStyle = fg;
      ctx.beginPath();
      ctx.arc(W * 0.46, H * 0.64, 55, 0, Math.PI * 2);
      ctx.fill();
    }
    if (sampleId === "morning_fog_false_alarm") {
      // Vẽ dải sương mù ngang đồng nhất
      ctx.fillStyle = "rgba(241, 245, 249, 0.62)";
      ctx.fillRect(0, H * 0.34, W, H * 0.32);
    }
  }

  // Vẽ Bounding Boxes YOLOv8s
  for (const box of res.boxes || []) {
    const bx = box.x * W;
    const by = box.y * H;
    const bw = box.w * W;
    const bh = box.h * H;

    ctx.strokeStyle = "#ef4444";
    ctx.lineWidth = 3;
    ctx.strokeRect(bx, by, bw, bh);

    const labelText = `${box.label} (${(box.confidence * 100).toFixed(1)}%)`;
    ctx.font = "bold 12px 'Be Vietnam Pro', sans-serif";
    const textW = ctx.measureText(labelText).width + 12;
    ctx.fillStyle = "#dc2626";
    ctx.fillRect(bx, Math.max(0, by - 22), textW, 22);
    ctx.fillStyle = "#ffffff";
    ctx.fillText(labelText, bx + 6, Math.max(15, by - 6));
  }

  // HUD Overlay góc trên trái
  ctx.fillStyle = "rgba(15, 23, 42, 0.78)";
  ctx.fillRect(10, 10, 295, 44);
  ctx.fillStyle = "#38bdf8";
  ctx.font = "bold 11.5px 'JetBrains Mono', monospace";
  ctx.fillText(`STAGE 02a SMOKE AI • ${res.alert_level}`, 18, 28);
  ctx.fillStyle = "#e2e8f0";
  ctx.font = "11px 'JetBrains Mono', monospace";
  ctx.fillText(`Smoke P=${((res.smoke_prob || 0) * 100).toFixed(1)}% | Flame P=${((res.flame_prob || 0) * 100).toFixed(1)}%`, 18, 45);
}

function bindNrtMonitorEvents() {
  document.getElementById("btnRefreshNrt")?.addEventListener("click", async () => {
    await refreshNrtStatus();
  });
  document.getElementById("btnSimulateFire")?.addEventListener("click", async () => {
    try {
      await postSimulateNrtFire();
      await refreshNrtStatus();
    } catch (err) {
      console.error("Lỗi mô phỏng điểm cháy NRT:", err);
    }
  });
}

async function refreshNrtStatus() {
  try {
    const status = await fetchNrtFireStatus();
    const banner = document.getElementById("nrtStatusBanner");
    const listEl = document.getElementById("nrtEventsList");
    if (!banner || !listEl) return;

    mapCtrl.renderNrtHotspots(status.events || []);

    if (status.active_count > 0) {
      banner.textContent = `🚨 PHÁT HIỆN ${status.active_count} ĐIỂM NÓNG NHIỆT VỆ TINH (${status.last_scan_utc})`;
      listEl.innerHTML = (status.events || [])
        .map(
          (ev) => `
          <div class="nrt-event-item" data-grid-id="${ev.grid_id}">
            <div>
              <b>🔥 ${ev.province}</b> <span class="mono">(${ev.grid_id})</span>
              <div style="font-size:10px;color:var(--text-secondary)">${ev.satellite} • FRP ${ev.frp_mw} MW</div>
            </div>
            <span class="tier-badge tier-CRITICAL">HOTSPOT</span>
          </div>
        `
        )
        .join("");

      listEl.querySelectorAll(".nrt-event-item").forEach((item) => {
        item.addEventListener("click", () => {
          if (item.dataset.gridId) handleSelectCell(item.dataset.gridId, true);
        });
      });
    } else {
      banner.textContent = `✅ Chưa ghi nhận điểm nóng FRP vượt ngưỡng (${status.last_scan_utc || "NRT Ready"})`;
      listEl.innerHTML = "";
    }
  } catch (_) {
    // ignore NRT polling error
  }
}

window.addEventListener("DOMContentLoaded", initApp);
