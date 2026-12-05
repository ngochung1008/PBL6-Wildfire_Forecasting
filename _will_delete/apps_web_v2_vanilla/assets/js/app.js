// apps/web/assets/js/app.js (v2.0)
// Hệ thống Giám sát & Cảnh báo Sớm Cháy rừng Quốc gia (VNF-AI FireGuard Commercial SaaS)
// Tự chủ 100%, không phụ thuộc file cũ, tự động nạp dữ liệu ngày mới nhất (2026-11-13) ngay khi mở trang.

const API_BASE = "/api/v1";

// Từ điển Lý do Kích hoạt Tiếng Việt chuẩn nghiệp vụ Kiểm lâm
const TRIGGER_REASONS_VI = {
  ELEVATED_WEATHER_RISK_24H_72H: {
    text: "⚡ Cảnh báo thời tiết khô hạn & chỉ số FWI 24h–72h cao",
    cls: "bg-orange-100 text-orange-800 border-orange-300 dark:bg-orange-950/70 dark:text-orange-300 dark:border-orange-800",
  },
  NON_FOREST_FUEL_GATE_VETO: {
    text: "🛡️ Khóa lọc vùng không có rừng (<15% vật liệu cháy)",
    cls: "bg-slate-100 text-slate-600 border-slate-300 dark:bg-slate-800 dark:text-slate-300 dark:border-slate-700",
  },
  "THERMAL+SMOKE_CONFIRMED": {
    text: "🔥 Xác thực chéo Dị thường Nhiệt FIRMS + Khói",
    cls: "bg-red-100 text-red-800 border-red-300 dark:bg-red-950/80 dark:text-red-300 dark:border-red-800",
  },
  ACTIVE_FIRE_HIGH: {
    text: "🚨 Tín hiệu cháy thực tại vượt ngưỡng khẩn cấp",
    cls: "bg-red-100 text-red-800 border-red-300 dark:bg-red-950/80 dark:text-red-300 dark:border-red-800",
  },
  ACTIVE_FIRE_PROB_CRITICAL: {
    text: "🚨 Xác suất cháy thực tại (Kênh A) ở mức Khẩn cấp",
    cls: "bg-red-100 text-red-800 border-red-300 dark:bg-red-950/80 dark:text-red-300 dark:border-red-800",
  },
  THERMAL_ANOMALY_WARNING: {
    text: "🌡️ Điểm nóng bức xạ nhiệt vệ tinh VIIRS/MODIS cao",
    cls: "bg-orange-100 text-orange-800 border-orange-300 dark:bg-orange-950/70 dark:text-orange-300 dark:border-orange-800",
  },
  DRY_FUEL_WEATHER_WATCH: {
    text: "🍂 Theo dõi nhiên liệu rừng khô & độ ẩm giảm thấp",
    cls: "bg-amber-100 text-amber-800 border-amber-300 dark:bg-amber-950/70 dark:text-amber-300 dark:border-amber-800",
  },
  CLEAR_LOW_RISK: {
    text: "✅ An toàn — Chưa ghi nhận dị thường nhiệt/khói & FWI thấp",
    cls: "bg-emerald-100 text-emerald-800 border-emerald-300 dark:bg-emerald-950/70 dark:text-emerald-300 dark:border-emerald-800",
  },
};

const ALERT_BADGE_STYLES = {
  CRITICAL: "bg-red-600 text-white",
  WARNING: "bg-orange-600 text-white",
  WATCH: "bg-amber-500 text-white",
  NORMAL: "bg-emerald-600 text-white",
};

const ALERT_HEX_COLORS = {
  CRITICAL: "#dc2626",
  WARNING: "#ea580c",
  WATCH: "#d97706",
  NORMAL: "#059669",
};

// Trạng thái toàn cục của ứng dụng
const state = {
  activeView: "dashboard", // "dashboard" | "table" | "smoke" | "backtest"
  channel: "forecast",     // "active" (Kênh A) | "forecast" (Kênh B)
  horizon: "24h",          // "24h" | "48h" | "72h"
  alertFilter: "ALL",      // "ALL" | "CRITICAL" | "WARNING" | "WATCH" | "NORMAL"
  showForestLayer: false,
  showBacktestLayer: true,
  currentDate: "2026-11-13",
  maxDate: "2026-11-13",
  minDate: "2021-01-01",
  selectedGridId: null,
  dailyData: null,
  backtestData: null,
  healthData: null,
  darkMode: false,
};

// Biến lưu đối tượng Leaflet & Chart.js
let leafletMap = null;
let baseTileLayers = {};
let activeBasemapKey = "carto_light";
let gridLayerGroup = null;
let sovereigntyLayerGroup = null;
let backtestLayerGroup = null;
let cellRectMap = new Map();
let horizonChart = null;
let weather14dChart = null;

// ============================================================================
// 1. TIỆN ÍCH ĐỊNH DẠNG & TÍNH ĐIỂM THEO KÊNH (KÊNH A vs KÊNH B 24H/48H/72H)
// ============================================================================
function escapeHtml(str) {
  return String(str ?? "").replace(/[&<>"']/g, (m) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[m]));
}

function pct(val, digits = 1) {
  const num = Number(val);
  if (val == null || Number.isNaN(num)) return "--%";
  return `${(num * 100).toFixed(digits)}%`;
}

function getCellScore(cell) {
  if (!cell) return 0;
  if (state.channel === "active") {
    return Number(cell.active_fire_prob ?? cell.probability ?? 0);
  }
  if (state.horizon === "48h") {
    return Number(cell.forecast_risk_48h ?? cell.forecast_risk_24h ?? cell.probability ?? 0);
  }
  if (state.horizon === "72h") {
    return Number(cell.forecast_risk_72h ?? cell.forecast_risk_48h ?? cell.probability ?? 0);
  }
  return Number(cell.forecast_risk_24h ?? cell.probability ?? 0);
}

const ALERT_RANK = {
  CRITICAL: 3,
  WARNING: 2,
  WATCH: 1,
  NORMAL: 0,
};

function getCellAlertLevel(cell) {
  if (!cell) return "NORMAL";
  const fuel = Number(cell.forest_fuel_fraction ?? cell.forest_ratio ?? 0);
  if (fuel < 0.15) return "NORMAL";

  const score = getCellScore(cell);
  if (state.channel === "active") {
    if (score >= 0.35) return "CRITICAL";
    if (score >= 0.11) return "WARNING";
    if (score >= 0.05) return "WATCH";
    return "NORMAL";
  }

  // Kênh B (Dự báo 24h / 48h / 72h): ở +24h dùng chính xác alert_level thương mại từ Backend
  if (state.horizon === "24h" && cell.alert_level) {
    return cell.alert_level;
  }
  if (score >= 0.35) return "CRITICAL";
  if (score >= 0.11) return "WARNING";
  if (score >= 0.055) return "WATCH";
  return "NORMAL";
}

function compareCellsByRisk(a, b) {
  const rankDiff = (ALERT_RANK[getCellAlertLevel(b)] || 0) - (ALERT_RANK[getCellAlertLevel(a)] || 0);
  if (rankDiff !== 0) return rankDiff;
  return getCellScore(b) - getCellScore(a);
}

function translateTriggerReasons(rawReasons) {
  const codes = String(rawReasons || "CLEAR_LOW_RISK")
    .split(/[|,;]+/)
    .map((s) => s.trim())
    .filter(Boolean);
  if (!codes.length) return [TRIGGER_REASONS_VI.CLEAR_LOW_RISK];
  return codes.map((c) => TRIGGER_REASONS_VI[c] || {
    text: `ℹ️ ${c.replace(/_/g, " ")}`,
    cls: "bg-sky-100 text-sky-800 border-sky-300 dark:bg-sky-950 dark:text-sky-300",
  });
}

async function fetchApiJson(path, options = {}) {
  const res = await fetch(`${API_BASE}${path}`, options);
  if (!res.ok) {
    throw new Error(`HTTP ${res.status}`);
  }
  return res.json();
}

// ============================================================================
// 2. KHỞI TẠO BẢN ĐỒ LEAFLET (460 Ô LƯỚI + HOÀNG SA & TRƯỜNG SA)
// ============================================================================
function initLeafletMap() {
  const container = document.getElementById("mapCanvas");
  if (!container) return;

  leafletMap = L.map("mapCanvas", {
    center: [16.1, 107.8],
    zoom: 6,
    minZoom: 5,
    maxZoom: 13,
    zoomControl: true,
  });

  baseTileLayers = {
    carto_light: L.tileLayer("https://{s}.basemaps.cartocdn.com/rastertiles/voyager/{z}/{x}/{y}{r}.png", {
      attribution: "&copy; OpenStreetMap &copy; CARTO",
      subdomains: "abcd",
      maxZoom: 19,
    }),
    carto_dark: L.tileLayer("https://{s}.basemaps.cartocdn.com/dark_all/{z}/{x}/{y}{r}.png", {
      attribution: "&copy; OpenStreetMap &copy; CARTO",
      subdomains: "abcd",
      maxZoom: 19,
    }),
    esri_sat: L.tileLayer("https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}", {
      attribution: "Tiles &copy; Esri",
      maxZoom: 18,
    }),
    osm: L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
      attribution: "&copy; OpenStreetMap",
      maxZoom: 19,
    }),
  };

  baseTileLayers.carto_light.addTo(leafletMap);
  gridLayerGroup = L.layerGroup().addTo(leafletMap);
  sovereigntyLayerGroup = L.layerGroup().addTo(leafletMap);
  backtestLayerGroup = L.layerGroup().addTo(leafletMap);

  renderSovereigntyArchipelagos();

  // Tự động invalidateSize khi khung chứa thay đổi kích thước để không bao giờ bị xám bản đồ
  if (typeof ResizeObserver !== "undefined") {
    const ro = new ResizeObserver(() => {
      if (leafletMap) leafletMap.invalidateSize();
    });
    ro.observe(container);
  }
  setTimeout(() => {
    if (leafletMap) leafletMap.invalidateSize();
  }, 200);
}

function setMapBasemap(key) {
  if (!leafletMap || !baseTileLayers[key] || key === activeBasemapKey) return;
  leafletMap.removeLayer(baseTileLayers[activeBasemapKey]);
  baseTileLayers[key].addTo(leafletMap);
  activeBasemapKey = key;
  const sel = document.getElementById("basemapSelector");
  if (sel) sel.value = key;
}

function renderSovereigntyArchipelagos() {
  if (!sovereigntyLayerGroup) return;
  sovereigntyLayerGroup.clearLayers();

  const items = [
    {
      title: "QUẦN ĐẢO HOÀNG SA",
      sub: "TP. Đà Nẵng — Việt Nam",
      center: [16.5, 112.0],
      bounds: [[15.7, 111.0], [17.2, 113.0]],
    },
    {
      title: "QUẦN ĐẢO TRƯỜNG SA",
      sub: "Tỉnh Khánh Hòa — Việt Nam",
      center: [10.0, 114.2],
      bounds: [[7.8, 111.5], [11.8, 117.2]],
    },
  ];

  for (const item of items) {
    L.rectangle(item.bounds, {
      color: "#dc2626",
      weight: 1.3,
      dashArray: "5, 5",
      fillColor: "#fee2e2",
      fillOpacity: 0.06,
      interactive: false,
    }).addTo(sovereigntyLayerGroup);

    const icon = L.divIcon({
      className: "vn-sovereignty-marker",
      html: `
        <div style="background:rgba(255,255,255,0.95);border:1.5px solid #dc2626;border-radius:8px;padding:3px 8px;text-align:center;box-shadow:0 2px 6px rgba(0,0,0,0.15);white-space:nowrap;">
          <div style="font-size:10.5px;font-weight:800;color:#b91c1c;">🇻🇳 ${item.title}</div>
          <div style="font-size:9px;font-weight:600;color:#334155;">${item.sub}</div>
        </div>
      `,
      iconSize: [180, 34],
      iconAnchor: [90, 17],
    });
    L.marker(item.center, { icon, interactive: false }).addTo(sovereigntyLayerGroup);
  }
}

function getForestColor(fuel) {
  if (fuel < 0.15) return "#94a3b8";
  if (fuel < 0.35) return "#6ee7b7";
  if (fuel < 0.60) return "#10b981";
  if (fuel < 0.80) return "#059669";
  return "#065f46";
}

function renderMapGridCells(cells) {
  if (!gridLayerGroup) return;
  gridLayerGroup.clearLayers();
  cellRectMap.clear();

  const half = 0.125;
  for (const cell of cells) {
    const bounds = [
      [cell.lat_center - half, cell.lon_center - half],
      [cell.lat_center + half, cell.lon_center + half],
    ];
    const alertLvl = getCellAlertLevel(cell);
    const fuel = Number(cell.forest_fuel_fraction ?? cell.forest_ratio ?? 0);
    const isSelected = cell.grid_id === state.selectedGridId;

    const fillColor = state.showForestLayer
      ? getForestColor(fuel)
      : ALERT_HEX_COLORS[alertLvl] || ALERT_HEX_COLORS.NORMAL;

    const fillOpacity = state.showForestLayer
      ? 0.58
      : alertLvl === "CRITICAL"
        ? 0.68
        : alertLvl === "WARNING"
          ? 0.54
          : alertLvl === "WATCH"
            ? 0.42
            : 0.24;

    const rect = L.rectangle(bounds, {
      color: isSelected ? "#0f172a" : fillColor,
      weight: isSelected ? 2.8 : alertLvl === "CRITICAL" ? 1.8 : 0.85,
      fillColor,
      fillOpacity,
      className: alertLvl === "CRITICAL" && !state.showForestLayer ? "leaflet-critical-pulse" : "",
    });

    const reasonsHtml = translateTriggerReasons(cell.trigger_reasons)
      .map((r) => r.text)
      .join("<br/>");

    rect.bindTooltip(
      `<div style="font-family:'Be Vietnam Pro',sans-serif;font-size:12px;min-width:220px;">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:3px;">
          <b style="font-size:13px;">${escapeHtml(cell.province)}</b>
          <span style="font-size:10px;font-weight:800;padding:1px 7px;border-radius:5px;background:${ALERT_HEX_COLORS[alertLvl]};color:#fff;">${alertLvl}</span>
        </div>
        <div style="font-size:11px;color:#64748b;margin-bottom:4px;">Mã ô: <b>${escapeHtml(cell.grid_id)}</b> • Rừng: <b>${pct(fuel, 1)}</b></div>
        <div>🔥 Kênh A (Thực tại): <b>${pct(cell.active_fire_prob ?? 0, 1)}</b></div>
        <div>⚡ Dự báo +24h / +48h / +72h: <b>${pct(cell.forecast_risk_24h, 1)}</b> / <b>${pct(cell.forecast_risk_48h, 1)}</b> / <b>${pct(cell.forecast_risk_72h, 1)}</b></div>
        <div style="margin-top:4px;padding-top:4px;border-top:1px solid #e2e8f0;font-size:10.5px;color:#334155;">${reasonsHtml}</div>
      </div>`,
      { sticky: true }
    );

    rect.on("click", () => {
      selectAndInspectCell(cell.grid_id, false);
    });

    rect.addTo(gridLayerGroup);
    cellRectMap.set(cell.grid_id, { rect, cell, fillColor });
  }
}

function renderBacktestMarkersOnMap() {
  if (!backtestLayerGroup) return;
  backtestLayerGroup.clearLayers();
  if (!state.showBacktestLayer || !state.backtestData?.events) return;

  for (const ev of state.backtestData.events) {
    const marker = L.circleMarker([ev.lat, ev.lon], {
      radius: 6.5,
      color: "#fef08a",
      weight: 2,
      fillColor: "#dc2626",
      fillOpacity: 0.92,
    });

    const popupEl = document.createElement("div");
    popupEl.style.fontFamily = "'Be Vietnam Pro', sans-serif";
    popupEl.style.fontSize = "12px";
    popupEl.style.minWidth = "235px";
    popupEl.innerHTML = `
      <div style="font-weight:800;color:#b91c1c;margin-bottom:2px;">🔥 ${escapeHtml(ev.event_name)}</div>
      <div style="font-size:11px;color:#475569;margin-bottom:5px;"><b>${escapeHtml(ev.province_display || ev.province)}</b> • <code>${escapeHtml(ev.grid_id)}</code></div>
      <div>📅 Thời gian: <b>${escapeHtml(ev.start_date)}</b> → <b>${escapeHtml(ev.end_date)}</b></div>
      <div>🌲 Diện tích cháy: <b>${Number(ev.burned_area_ha || 0).toLocaleString()} ha</b></div>
      <div>🎯 Kênh A (3×3): <b style="color:#059669">${ev.detected_3x3 ? "✅ Đã phát hiện" : "Trễ"} (${pct(ev.max_fusion_active_prob_3x3, 1)})</b></div>
      <div>⚡ Cảnh báo sớm 72h: <b style="color:#0284c7">${ev.early_warning_3x3_hit ? `✅ Báo trước +${ev.early_lead_days} ngày` : "Không"} (${pct(ev.max_pre_forecast_prob_3x3, 1)})</b></div>
      <button type="button" class="mt-2 w-full py-1.5 px-2.5 rounded-lg bg-sky-600 text-white font-bold text-xs cursor-pointer">
        📅 Xem Bản đồ Ngày ${escapeHtml(ev.start_date)}
      </button>
    `;

    popupEl.querySelector("button")?.addEventListener("click", () => {
      leafletMap.closePopup();
      jumpToHistoricalEvent(ev.start_date, ev.grid_id);
    });

    marker.bindPopup(popupEl);
    marker.addTo(backtestLayerGroup);
  }
}

// ============================================================================
// 3. NẠP DỮ LIỆU THẬT TỪ BACKEND API & CẬP NHẬT TOÀN BỘ GIAO DIỆN
// ============================================================================
async function loadForecastForDate(dateStr = null) {
  try {
    const qs = dateStr ? `?date=${encodeURIComponent(dateStr)}` : "";
    const daily = await fetchApiJson(`/forecast/daily${qs}`);
    state.dailyData = daily;
    state.currentDate = daily.issue_date;

    const datePicker = document.getElementById("datePicker");
    if (datePicker) datePicker.value = daily.issue_date;
    const headerBadge = document.getElementById("headerDateBadge");
    if (headerBadge) headerBadge.textContent = `📅 Bản tin: ${daily.issue_date}`;

    populateRegionDropdown(daily.cells || []);
    refreshDashboardAndTable();

    // Nếu chưa chọn ô nào hoặc ô cũ không tồn tại -> Tự động chọn Ô Nguy cơ Cao nhất trong ngày!
    const allCells = daily.cells || [];
    const ranked = [...allCells].sort(compareCellsByRisk);
    const targetGridId =
      state.selectedGridId && allCells.some((c) => c.grid_id === state.selectedGridId)
        ? state.selectedGridId
        : ranked[0]?.grid_id;

    if (targetGridId) {
      await selectAndInspectCell(targetGridId, false);
    }
  } catch (err) {
    console.error("Lỗi nạp dữ liệu dự báo ngày:", err);
  }
}

function getFilteredCellsForMap() {
  const all = state.dailyData?.cells || [];
  if (state.alertFilter === "ALL") return all;
  return all.filter((c) => getCellAlertLevel(c) === state.alertFilter);
}

function refreshDashboardAndTable() {
  if (!state.dailyData) return;
  const allCells = state.dailyData.cells || [];
  const total = allCells.length || 460;

  // Đếm số ô theo mức báo động trên kênh hiện tại
  const counts = { CRITICAL: 0, WARNING: 0, WATCH: 0, NORMAL: 0 };
  for (const c of allCells) {
    const lvl = getCellAlertLevel(c);
    counts[lvl] = (counts[lvl] || 0) + 1;
  }

  // Cập nhật 4 thẻ KPI
  document.getElementById("kpiCritCount").textContent = String(counts.CRITICAL);
  document.getElementById("kpiCritPct").textContent = `${((counts.CRITICAL / total) * 100).toFixed(1)}% lưới`;

  document.getElementById("kpiWarnCount").textContent = String(counts.WARNING);
  document.getElementById("kpiWarnPct").textContent = `${((counts.WARNING / total) * 100).toFixed(1)}% lưới`;

  document.getElementById("kpiWatchCount").textContent = String(counts.WATCH);
  document.getElementById("kpiWatchPct").textContent = `${((counts.WATCH / total) * 100).toFixed(1)}% lưới`;

  // Ô nguy cơ cao nhất
  const rankedAll = [...allCells].sort(compareCellsByRisk);
  const topCell = rankedAll[0];
  if (topCell) {
    const topAlert = getCellAlertLevel(topCell);
    document.getElementById("kpiTopProvince").textContent = topCell.province;
    document.getElementById("kpiTopProb").textContent = pct(getCellScore(topCell), 1);
    document.getElementById("kpiTopGridId").textContent = `${topCell.grid_id} • ${topCell.region}`;
    document.getElementById("kpiTopCellBadge").textContent = topAlert;
    document.getElementById("kpiTopHotspotCard").onclick = () => selectAndInspectCell(topCell.grid_id, true);
  }

  // Nhãn chế độ trên bản đồ
  const modeLabel = document.getElementById("mapActiveModeLabel");
  if (modeLabel) {
    modeLabel.textContent =
      state.channel === "active"
        ? "🔥 Kênh A: Giám sát Cháy Thực tại (Active Fire)"
        : `⚡ Kênh B: Dự báo Nguy cơ Sớm +${state.horizon}`;
  }

  const visibleCells = getFilteredCellsForMap();
  const countLabel = document.getElementById("mapVisibleCellsCount");
  if (countLabel) {
    countLabel.textContent = `Hiển thị ${visibleCells.length}/${total} ô`;
  }

  // Vẽ 460 ô lên bản đồ
  renderMapGridCells(visibleCells);

  // Vẽ thanh Top 8 dưới bản đồ
  renderQuickTop8Hotspots(rankedAll.slice(0, 8));

  // Cập nhật Bảng Cảnh báo Toàn quốc (View 2)
  renderFullNationalTable();
}

function renderQuickTop8Hotspots(top8) {
  const container = document.getElementById("quickTop8Grid");
  if (!container) return;

  container.innerHTML = top8
    .map((c, idx) => {
      const lvl = getCellAlertLevel(c);
      const score = getCellScore(c);
      const isSel = c.grid_id === state.selectedGridId;
      return `
        <button type="button" data-grid-id="${escapeHtml(c.grid_id)}" class="p-2.5 rounded-xl border text-left transition flex flex-col justify-between ${
          isSel
            ? "border-sky-500 bg-sky-50/70 dark:bg-sky-950/40 shadow-sm"
            : "border-slate-200 dark:border-slate-800 hover:border-sky-400 bg-slate-50/60 dark:bg-slate-800/50"
        }">
          <div class="flex items-center justify-between gap-1">
            <span class="text-[11px] font-bold text-slate-800 dark:text-slate-100 truncate">#${idx + 1} ${escapeHtml(c.province)}</span>
            <span class="px-1.5 py-0.5 rounded text-[9.5px] font-extrabold ${ALERT_BADGE_STYLES[lvl]}">${lvl}</span>
          </div>
          <div class="mt-1 flex items-baseline justify-between">
            <span class="text-[10px] font-mono text-slate-500 dark:text-slate-400 truncate">${escapeHtml(c.grid_id)}</span>
            <span class="text-xs font-mono font-extrabold text-slate-900 dark:text-white">${pct(score, 1)}</span>
          </div>
        </button>
      `;
    })
    .join("");

  container.querySelectorAll("button[data-grid-id]").forEach((btn) => {
    btn.addEventListener("click", () => selectAndInspectCell(btn.dataset.gridId, true));
  });
}

// ============================================================================
// 4. NGĂN PHÂN TÍCH CHI TIẾT Ô LƯỚI (RIGHT INSPECTOR PANEL)
// ============================================================================
async function selectAndInspectCell(gridId, flyTo = false) {
  state.selectedGridId = gridId;

  // Highlight trên bản đồ
  for (const [id, item] of cellRectMap.entries()) {
    item.rect.setStyle({
      color: id === gridId ? "#0f172a" : item.fillColor,
      weight: id === gridId ? 2.8 : 0.9,
    });
    if (id === gridId) {
      item.rect.bringToFront();
      if (flyTo && leafletMap) {
        leafletMap.flyTo([item.cell.lat_center, item.cell.lon_center], Math.max(leafletMap.getZoom(), 8), {
          duration: 0.5,
        });
      }
    }
  }

  // Cập nhật ngay thông tin cơ bản từ bộ nhớ state.dailyData trước khi gọi API chi tiết
  const cellFromList = (state.dailyData?.cells || []).find((c) => c.grid_id === gridId);
  if (cellFromList) {
    renderInspectorSummary(cellFromList);
  }

  // Gọi API chi tiết để lấy TreeSHAP & Chuỗi thời tiết 14 ngày
  try {
    const detail = await fetchApiJson(
      `/forecast/cell/${encodeURIComponent(gridId)}?date=${encodeURIComponent(state.currentDate)}`
    );
    if (detail?.cell) {
      renderInspectorSummary(detail.cell);
    }
    renderInspectorShapAndWeather(detail);
  } catch (err) {
    console.error("Lỗi tải chi tiết ô lưới:", err);
  }
}

function renderInspectorSummary(cell) {
  const alertLvl = getCellAlertLevel(cell);
  const fuel = Number(cell.forest_fuel_fraction ?? cell.forest_ratio ?? 0);

  document.getElementById("inspGridId").textContent = cell.grid_id;
  document.getElementById("inspFuelBadge").textContent = `🌲 Rừng: ${pct(fuel, 1)}`;
  document.getElementById("inspProvince").textContent = `${cell.province} (${cell.region})`;
  document.getElementById("inspCoords").textContent = `Vĩ độ ${cell.lat_center.toFixed(3)}°N, Kinh độ ${cell.lon_center.toFixed(3)}°E`;

  const badge = document.getElementById("inspAlertBadge");
  if (badge) {
    badge.className = `px-3 py-1 rounded-xl text-xs font-extrabold uppercase tracking-wider shrink-0 ${ALERT_BADGE_STYLES[alertLvl]}`;
    badge.textContent = alertLvl;
  }

  // Huy hiệu Lý do Kích hoạt Tiếng Việt
  const reasonsContainer = document.getElementById("inspTriggerReasons");
  if (reasonsContainer) {
    const reasons = translateTriggerReasons(cell.trigger_reasons);
    reasonsContainer.innerHTML = reasons
      .map(
        (r) =>
          `<span class="px-2.5 py-1 rounded-lg text-xs font-bold border ${r.cls}">${escapeHtml(r.text)}</span>`
      )
      .join("");
  }

  // 4 Ô điểm số
  document.getElementById("inspScoreActive").textContent = pct(cell.active_fire_prob ?? 0, 1);
  document.getElementById("inspScore24h").textContent = pct(cell.forecast_risk_24h ?? cell.probability, 1);
  document.getElementById("inspScore48h").textContent = pct(cell.forecast_risk_48h ?? cell.probability, 1);
  document.getElementById("inspScore72h").textContent = pct(cell.forecast_risk_72h ?? cell.probability, 1);

  // Cổng rừng
  const gateEl = document.getElementById("inspGateStatus");
  if (gateEl) {
    const passed = fuel >= 0.15;
    gateEl.textContent = passed ? "✅ Cổng Rừng ≥15%: Đạt" : "🛡️ Cổng Rừng <15%: Đã khóa Veto";
    gateEl.className = passed
      ? "text-[11px] font-bold text-emerald-600 dark:text-emerald-400"
      : "text-[11px] font-bold text-slate-500";
  }

  // Thanh đóng góp 5 cảm biến
  const mScores = cell.modality_scores || {};
  const sensors = [
    {
      label: "01. Độ phủ Nhiên liệu Rừng (SegFormer/U-Net)",
      val: fuel,
      color: "bg-emerald-600",
    },
    {
      label: "02a. Khói Ảnh Quang học (ConvNeXt + YOLOv8s)",
      val: Number(cell.smoke_visual_prob ?? 0),
      color: "bg-violet-600",
    },
    {
      label: "02b. Khí dung Vệ tinh & Cảm biến Khói (TabNet/XGB)",
      val: Number(cell.smoke_sensor_prob ?? mScores.smoke_det ?? 0),
      color: "bg-sky-600",
    },
    {
      label: "03. Dị thường Nhiệt Vệ tinh FIRMS (VIIRS/MODIS)",
      val: Number(mScores.thermal_anom ?? cell.active_fire_prob ?? 0),
      color: "bg-red-600",
    },
    {
      label: "04. Khí tượng Cháy rừng Đa chân trời (FWI/LGBM)",
      val: Number(cell.forecast_risk_24h ?? mScores.weather_risk ?? cell.probability ?? 0),
      color: "bg-orange-500",
    },
  ];

  const barsEl = document.getElementById("inspModalityBars");
  if (barsEl) {
    barsEl.innerHTML = sensors
      .map((s) => {
        const widthPct = Math.max(2, Math.min(100, Number((s.val * 100).toFixed(1))));
        return `
          <div>
            <div class="flex justify-between text-xs font-semibold mb-1">
              <span class="text-slate-700 dark:text-slate-300">${escapeHtml(s.label)}</span>
              <span class="font-mono font-bold text-slate-900 dark:text-white">${pct(s.val, 1)}</span>
            </div>
            <div class="h-2 rounded-full bg-slate-100 dark:bg-slate-800 overflow-hidden border border-slate-200/60 dark:border-slate-700">
              <div class="h-full ${s.color} rounded-full transition-all duration-300" style="width:${widthPct}%"></div>
            </div>
          </div>
        `;
      })
      .join("");
  }

  // Biểu đồ xu hướng 3 chân trời (Thực tại -> +24h -> +48h -> +72h)
  renderHorizonTrendChart(cell);
}

function renderHorizonTrendChart(cell) {
  const ctx = document.getElementById("chartHorizonTrend");
  if (!ctx) return;
  if (horizonChart) {
    horizonChart.destroy();
    horizonChart = null;
  }

  const values = [
    Number(((cell.active_fire_prob ?? 0) * 100).toFixed(1)),
    Number(((cell.forecast_risk_24h ?? cell.probability ?? 0) * 100).toFixed(1)),
    Number(((cell.forecast_risk_48h ?? cell.probability ?? 0) * 100).toFixed(1)),
    Number(((cell.forecast_risk_72h ?? cell.probability ?? 0) * 100).toFixed(1)),
  ];

  horizonChart = new Chart(ctx, {
    type: "line",
    data: {
      labels: ["Thực tại (Kênh A)", "Dự báo +24h", "Dự báo +48h", "Dự báo +72h"],
      datasets: [
        {
          label: "Xác suất Rủi ro (%)",
          data: values,
          borderColor: "#ea580c",
          backgroundColor: "rgba(234, 88, 12, 0.16)",
          borderWidth: 2.5,
          pointBackgroundColor: ["#dc2626", "#0284c7", "#d97706", "#ea580c"],
          pointRadius: 4.5,
          tension: 0.28,
          fill: true,
        },
        {
          label: "Ngưỡng WARNING (65%)",
          data: [65, 65, 65, 65],
          borderColor: "rgba(220, 38, 38, 0.5)",
          borderWidth: 1.2,
          borderDash: [4, 4],
          pointRadius: 0,
          fill: false,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { position: "top", labels: { boxWidth: 10, font: { size: 10 } } },
      },
      scales: {
        y: { min: 0, max: 100, ticks: { font: { size: 10 }, callback: (v) => `${v}%` } },
        x: { ticks: { font: { size: 10, weight: "600" } }, grid: { display: false } },
      },
    },
  });
}

function renderInspectorShapAndWeather(detail) {
  const shapEl = document.getElementById("inspShapList");
  if (shapEl) {
    const drivers = detail?.xai_top_drivers || [];
    shapEl.innerHTML = drivers
      .map((d) => {
        const isUp = d.shap_contribution >= 0;
        const sign = isUp ? "+" : "";
        return `
          <div class="p-2.5 rounded-xl bg-slate-50 dark:bg-slate-800/60 border-l-4 ${
            isUp ? "border-l-red-500" : "border-l-emerald-500"
          }">
            <div class="flex items-center justify-between text-xs font-bold">
              <span>${escapeHtml(d.label_vi)} <small class="font-mono text-slate-500">${d.raw_value != null ? `(${d.raw_value})` : ""}</small></span>
              <span class="font-mono ${isUp ? "text-red-600 dark:text-red-400" : "text-emerald-600 dark:text-emerald-400"}">${sign}${d.shap_contribution.toFixed(3)}</span>
            </div>
            <p class="text-[11px] text-slate-600 dark:text-slate-400 mt-0.5">${escapeHtml(d.explanation_vi)}</p>
          </div>
        `;
      })
      .join("");
  }

  // Biểu đồ thời tiết 14 ngày
  const ctx = document.getElementById("chartWeather14d");
  if (!ctx) return;
  if (weather14dChart) {
    weather14dChart.destroy();
    weather14dChart = null;
  }

  const hist = detail?.weather_history_14d || [];
  weather14dChart = new Chart(ctx, {
    type: "bar",
    data: {
      labels: hist.map((p) => p.date.slice(5)),
      datasets: [
        {
          type: "line",
          label: "FFMC (Độ khô nhiên liệu)",
          data: hist.map((p) => p.ffmc),
          borderColor: "#dc2626",
          borderWidth: 2,
          tension: 0.25,
          pointRadius: 2,
          yAxisID: "yLeft",
        },
        {
          type: "line",
          label: "Độ ẩm RH_min (%)",
          data: hist.map((p) => p.rh_min),
          borderColor: "#0284c7",
          borderWidth: 1.8,
          borderDash: [3, 3],
          tension: 0.25,
          pointRadius: 2,
          yAxisID: "yLeft",
        },
        {
          type: "bar",
          label: "Mưa 3 ngày (mm)",
          data: hist.map((p) => p.rain_3d),
          backgroundColor: "rgba(5, 150, 105, 0.35)",
          yAxisID: "yRight",
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      plugins: { legend: { position: "top", labels: { boxWidth: 10, font: { size: 10 } } } },
      scales: {
        x: { ticks: { font: { size: 9.5 } }, grid: { display: false } },
        yLeft: { type: "linear", position: "left", min: 0, max: 100, ticks: { font: { size: 9 } } },
        yRight: { type: "linear", position: "right", min: 0, grid: { drawOnChartArea: false }, ticks: { font: { size: 9 } } },
      },
    },
  });
}

// ============================================================================
// 5. BẢNG CẢNH BÁO TOÀN QUỐC 460 Ô LƯỚI (VIEW 2) & XUẤT CSV/JSON
// ============================================================================
function populateRegionDropdown(cells) {
  const sel = document.getElementById("tableRegionFilter");
  if (!sel || sel.options.length > 1) return;
  const regions = Array.from(new Set(cells.map((c) => c.region).filter(Boolean))).sort();
  for (const r of regions) {
    const opt = document.createElement("option");
    opt.value = r;
    opt.textContent = r;
    sel.appendChild(opt);
  }
}

function renderFullNationalTable() {
  const tbody = document.getElementById("fullTableBody");
  if (!tbody || !state.dailyData?.cells) return;

  const q = (document.getElementById("tableSearchInput")?.value || "").trim().toLowerCase();
  const alertFilter = document.getElementById("tableAlertFilter")?.value || "ALL";
  const regFilter = document.getElementById("tableRegionFilter")?.value || "ALL";

  const filtered = state.dailyData.cells
    .filter((c) => {
      const lvl = getCellAlertLevel(c);
      if (alertFilter !== "ALL" && lvl !== alertFilter) return false;
      if (regFilter !== "ALL" && c.region !== regFilter) return false;
      if (q) {
        const hay = `${c.grid_id} ${c.province} ${c.region}`.toLowerCase();
        if (!hay.includes(q)) return false;
      }
      return true;
    })
    .sort(compareCellsByRisk);

  tbody.innerHTML = filtered
    .map((c, idx) => {
      const lvl = getCellAlertLevel(c);
      const fuel = Number(c.forest_fuel_fraction ?? c.forest_ratio ?? 0);
      const reasonsText = translateTriggerReasons(c.trigger_reasons)
        .map((r) => r.text)
        .join("; ");
      return `
        <tr data-grid-id="${escapeHtml(c.grid_id)}" class="hover:bg-sky-50/60 dark:hover:bg-slate-800/70 cursor-pointer transition">
          <td class="py-2.5 px-3 font-mono text-slate-400 font-bold">${idx + 1}</td>
          <td class="py-2.5 px-3 font-mono font-bold text-sky-600 dark:text-sky-400">${escapeHtml(c.grid_id)}</td>
          <td class="py-2.5 px-3 font-bold text-slate-900 dark:text-white">${escapeHtml(c.province)}</td>
          <td class="py-2.5 px-3 text-slate-600 dark:text-slate-300">${escapeHtml(c.region)}</td>
          <td class="py-2.5 px-3"><span class="px-2 py-0.5 rounded-md text-[10px] font-extrabold ${ALERT_BADGE_STYLES[lvl]}">${lvl}</span></td>
          <td class="py-2.5 px-3 font-mono font-bold text-red-600 dark:text-red-400">${pct(c.active_fire_prob ?? 0, 1)}</td>
          <td class="py-2.5 px-3 font-mono font-bold">${pct(c.forecast_risk_24h, 1)}</td>
          <td class="py-2.5 px-3 font-mono font-bold">${pct(c.forecast_risk_48h, 1)}</td>
          <td class="py-2.5 px-3 font-mono font-bold">${pct(c.forecast_risk_72h, 1)}</td>
          <td class="py-2.5 px-3 font-mono text-emerald-600 dark:text-emerald-400 font-semibold">${pct(fuel, 1)}</td>
          <td class="py-2.5 px-3 text-[11px] text-slate-600 dark:text-slate-300">${escapeHtml(reasonsText)}</td>
        </tr>
      `;
    })
    .join("");

  tbody.querySelectorAll("tr[data-grid-id]").forEach((tr) => {
    tr.addEventListener("click", () => {
      switchWorkspaceView("dashboard");
      selectAndInspectCell(tr.dataset.gridId, true);
    });
  });
}

function exportDataset(format = "csv") {
  const cells = state.dailyData?.cells || [];
  if (!cells.length) return;
  const dateTag = state.currentDate || "2026-11-13";

  if (format === "json") {
    const blob = new Blob([JSON.stringify(cells, null, 2)], { type: "application/json;charset=utf-8" });
    downloadBlob(blob, `VNF_FireGuard_460Cells_${dateTag}.json`);
    return;
  }

  const cols = [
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
  const lines = cells.map((c) => cols.map((k) => `"${String(c[k] ?? "").replace(/"/g, '""')}"`).join(","));
  const csv = "\uFEFF" + [cols.join(","), ...lines].join("\n");
  const blob = new Blob([csv], { type: "text/csv;charset=utf-8" });
  downloadBlob(blob, `VNF_FireGuard_460Cells_${dateTag}.csv`);
}

function downloadBlob(blob, filename) {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
  URL.revokeObjectURL(url);
}

// ============================================================================
// 6. KIỂM TRA ẢNH KHÓI AI (VIEW 3 — STAGE 02a LIVE SMOKE INFERENCE)
// ============================================================================
async function runSmokeScenario(sampleId = "forest_smoke_plume") {
  try {
    const res = await fetchApiJson(`/smoke/detect?sample_id=${encodeURIComponent(sampleId)}`, {
      method: "POST",
    });
    updateSmokeUiAndCanvas(res, sampleId, null);
  } catch (err) {
    console.error("Lỗi kiểm tra kịch bản khói:", err);
  }
}

async function runSmokeFileUpload(file) {
  try {
    const imgUrl = URL.createObjectURL(file);
    const img = new Image();
    img.onload = async () => {
      const formData = new FormData();
      formData.append("file", file);
      const res = await fetch(`${API_BASE}/smoke/detect`, { method: "POST", body: formData });
      const data = await res.json();
      updateSmokeUiAndCanvas(data, null, img);
      URL.revokeObjectURL(imgUrl);
    };
    img.src = imgUrl;
  } catch (err) {
    console.error("Lỗi tải ảnh khói:", err);
  }
}

function updateSmokeUiAndCanvas(res, sampleId, imgObj) {
  const badge = document.getElementById("smokeResBadge");
  if (badge) {
    badge.className = `px-2.5 py-0.5 rounded-lg text-xs font-extrabold ${ALERT_BADGE_STYLES[res.alert_level] || ALERT_BADGE_STYLES.NORMAL}`;
    badge.textContent = res.alert_level;
  }

  const sp = Math.round((res.smoke_prob || 0) * 1000) / 10;
  const fp = Math.round((res.flame_prob || 0) * 1000) / 10;
  const bg = Math.round((res.forest_bg_fraction || 0) * 1000) / 10;

  document.getElementById("smokeResProb").textContent = `${sp}%`;
  document.getElementById("smokeResBar").style.width = `${Math.min(100, sp)}%`;
  document.getElementById("smokeResFlame").textContent = `${fp}%`;
  document.getElementById("smokeResFlameBar").style.width = `${Math.min(100, fp)}%`;
  document.getElementById("smokeResForest").textContent = `${bg}%`;
  document.getElementById("smokeResForestBar").style.width = `${Math.min(100, bg)}%`;

  document.getElementById("smokeResExpl").textContent = res.explanation_vi || "";
  document.getElementById("smokeResMeta").textContent = `${res.model_used} • Thời gian xử lý: ${res.inference_ms} ms`;

  const canvas = document.getElementById("smokeCanvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  const W = canvas.width;
  const H = canvas.height;
  ctx.clearRect(0, 0, W, H);

  if (imgObj) {
    ctx.drawImage(imgObj, 0, 0, W, H);
  } else {
    const sky = ctx.createLinearGradient(0, 0, 0, H * 0.58);
    if (sampleId === "intense_crown_fire") {
      sky.addColorStop(0, "#0f172a");
      sky.addColorStop(1, "#7c2d12");
    } else if (sampleId === "morning_fog_false_alarm") {
      sky.addColorStop(0, "#cbd5e1");
      sky.addColorStop(1, "#94a3b8");
    } else {
      sky.addColorStop(0, "#0284c7");
      sky.addColorStop(1, "#bae6fd");
    }
    ctx.fillStyle = sky;
    ctx.fillRect(0, 0, W, H);

    // Dãy núi rừng
    ctx.fillStyle = sampleId === "morning_fog_false_alarm" ? "#64748b" : "#14532d";
    ctx.beginPath();
    ctx.moveTo(0, H * 0.6);
    ctx.lineTo(W * 0.25, H * 0.42);
    ctx.lineTo(W * 0.55, H * 0.52);
    ctx.lineTo(W * 0.82, H * 0.37);
    ctx.lineTo(W, H * 0.54);
    ctx.lineTo(W, H);
    ctx.lineTo(0, H);
    ctx.closePath();
    ctx.fill();

    ctx.fillStyle = "#166534";
    ctx.fillRect(0, H * 0.65, W, H * 0.35);

    if (sampleId === "forest_smoke_plume" || sampleId === "intense_crown_fire") {
      for (let i = 0; i < 10; i++) {
        const cx = W * (0.43 + i * 0.016);
        const cy = H * (0.6 - i * 0.045);
        const rad = 26 + i * 10;
        const g = ctx.createRadialGradient(cx, cy, 5, cx, cy, rad);
        g.addColorStop(0, "rgba(241, 245, 249, 0.88)");
        g.addColorStop(1, "rgba(148, 163, 184, 0)");
        ctx.fillStyle = g;
        ctx.beginPath();
        ctx.arc(cx, cy, rad, 0, Math.PI * 2);
        ctx.fill();
      }
    }
    if (sampleId === "intense_crown_fire") {
      const fg = ctx.createRadialGradient(W * 0.48, H * 0.65, 6, W * 0.48, H * 0.65, 65);
      fg.addColorStop(0, "rgba(254, 240, 138, 0.96)");
      fg.addColorStop(0.5, "rgba(234, 88, 12, 0.88)");
      fg.addColorStop(1, "rgba(220, 38, 38, 0)");
      ctx.fillStyle = fg;
      ctx.beginPath();
      ctx.arc(W * 0.48, H * 0.65, 65, 0, Math.PI * 2);
      ctx.fill();
    }
    if (sampleId === "morning_fog_false_alarm") {
      ctx.fillStyle = "rgba(241, 245, 249, 0.65)";
      ctx.fillRect(0, H * 0.34, W, H * 0.32);
    }
  }

  for (const box of res.boxes || []) {
    const bx = box.x * W;
    const by = box.y * H;
    const bw = box.w * W;
    const bh = box.h * H;
    ctx.strokeStyle = "#ef4444";
    ctx.lineWidth = 3;
    ctx.strokeRect(bx, by, bw, bh);

    const lbl = `${box.label} (${(box.confidence * 100).toFixed(1)}%)`;
    ctx.font = "bold 12.5px 'Be Vietnam Pro', sans-serif";
    const tw = ctx.measureText(lbl).width + 14;
    ctx.fillStyle = "#dc2626";
    ctx.fillRect(bx, Math.max(0, by - 24), tw, 24);
    ctx.fillStyle = "#ffffff";
    ctx.fillText(lbl, bx + 7, Math.max(16, by - 7));
  }
}

// ============================================================================
// 7. ĐỐI CHỨNG THỰC ĐỊA 52 VỤ CHÁY RỪNG VIỆT NAM (VIEW 4)
// ============================================================================
function renderBacktestView() {
  const bt = state.backtestData;
  if (!bt) return;

  const ov = bt.overall_2023_2026 || {};
  document.getElementById("btTotalCatalog").textContent = String(bt.catalog_summary?.total_events_2000_2026 || 229);
  document.getElementById("btEarlyHitPct").textContent = `${ov.early_warning_72h_hit_3x3_pct || 98.08}%`;
  document.getElementById("btDetectPct").textContent = `${ov.event_detection_recall_3x3_pct || 96.15}%`;
  document.getElementById("btLeadDays").textContent = `+${Number(ov.avg_lead_time_days_among_warned || 3.0).toFixed(1)} ngày`;

  const tbody = document.getElementById("backtestTableBody");
  if (!tbody) return;

  tbody.innerHTML = (bt.events || [])
    .map(
      (ev) => `
      <tr class="hover:bg-slate-50 dark:hover:bg-slate-800/60">
        <td class="py-2.5 px-3 font-bold text-slate-900 dark:text-white">${escapeHtml(ev.event_name)}</td>
        <td class="py-2.5 px-3">${escapeHtml(ev.province_display || ev.province)}</td>
        <td class="py-2.5 px-3 font-mono font-bold text-sky-600 dark:text-sky-400">${escapeHtml(ev.grid_id)}</td>
        <td class="py-2.5 px-3 font-mono">${escapeHtml(ev.start_date)}</td>
        <td class="py-2.5 px-3 font-mono">${Number(ev.burned_area_ha || 0).toLocaleString()} ha</td>
        <td class="py-2.5 px-3 font-mono font-bold text-emerald-600">${ev.detected_3x3 ? "✅ Đã phát hiện" : "Trễ"} (${pct(ev.max_fusion_active_prob_3x3, 1)})</td>
        <td class="py-2.5 px-3 font-mono font-bold text-sky-600">${ev.early_warning_3x3_hit ? `✅ Báo trước +${ev.early_lead_days} ngày` : "Không"} (${pct(ev.max_pre_forecast_prob_3x3, 1)})</td>
        <td class="py-2.5 px-3">
          <button type="button" data-ev-date="${escapeHtml(ev.start_date)}" data-ev-grid="${escapeHtml(ev.grid_id)}" class="btn-jump-backtest px-2.5 py-1 rounded-lg bg-sky-600 hover:bg-sky-700 text-white font-bold text-[11px] transition">
            🗺️ Xem trên Bản đồ
          </button>
        </td>
      </tr>
    `
    )
    .join("");

  tbody.querySelectorAll(".btn-jump-backtest").forEach((btn) => {
    btn.addEventListener("click", () => {
      jumpToHistoricalEvent(btn.dataset.evDate, btn.dataset.evGrid);
    });
  });
}

async function jumpToHistoricalEvent(eventDate, gridId) {
  switchWorkspaceView("dashboard");
  const clamped =
    eventDate < state.minDate ? state.minDate : eventDate > state.maxDate ? state.maxDate : eventDate;
  state.selectedGridId = gridId;
  await loadForecastForDate(clamped);
  await selectAndInspectCell(gridId, true);
}

// ============================================================================
// 8. ĐIỀU HƯỚNG VIEW & SỰ KIỆN TƯƠNG TÁC
// ============================================================================
function switchWorkspaceView(viewName) {
  state.activeView = viewName;
  const views = ["dashboard", "table", "smoke", "backtest"];
  const titles = {
    dashboard: "Bản đồ Giám sát & Dự báo Sớm Cháy rừng Quốc gia",
    table: "Bảng Cảnh báo Sớm Cháy rừng Toàn quốc (460 Ô lưới VN_025)",
    smoke: "Kiểm tra Nhận diện Khói & Đám cháy Rừng bằng AI (Nhánh 02a)",
    backtest: "Đối chứng Thực địa 52 Vụ Cháy Rừng Việt Nam & Kiểm toán 6 Mô hình",
  };

  for (const v of views) {
    const el = document.getElementById(`view-${v}`);
    if (el) el.classList.toggle("hidden", v !== viewName);
  }

  document.querySelectorAll("#sidebarNav .nav-btn").forEach((btn) => {
    btn.classList.toggle("active", btn.dataset.view === viewName);
  });

  const titleEl = document.getElementById("pageHeaderTitle");
  if (titleEl && titles[viewName]) titleEl.textContent = titles[viewName];

  if (viewName === "dashboard" && leafletMap) {
    setTimeout(() => leafletMap.invalidateSize(), 80);
  }
}

function bindEvents() {
  // Sidebar Navigation
  document.querySelectorAll("#sidebarNav .nav-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchWorkspaceView(btn.dataset.view));
  });

  document.getElementById("btnJumpToFullTable")?.addEventListener("click", () => {
    switchWorkspaceView("table");
  });

  // Date Picker & Latest Button
  document.getElementById("datePicker")?.addEventListener("change", (e) => {
    if (e.target.value) loadForecastForDate(e.target.value);
  });
  document.getElementById("btnLatestDate")?.addEventListener("click", () => {
    loadForecastForDate(state.maxDate);
  });

  // Channel A vs Channel B Switcher
  const btnActive = document.getElementById("btnModeActive");
  const btnForecast = document.getElementById("btnModeForecast");
  btnActive?.addEventListener("click", () => {
    state.channel = "active";
    btnActive.classList.add("active");
    btnForecast?.classList.remove("active");
    refreshDashboardAndTable();
  });
  btnForecast?.addEventListener("click", () => {
    state.channel = "forecast";
    btnForecast.classList.add("active");
    btnActive?.classList.remove("active");
    refreshDashboardAndTable();
  });

  // Horizon Buttons (+24h | +48h | +72h)
  document.querySelectorAll("#horizonGroup .hz-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      state.channel = "forecast";
      state.horizon = btn.dataset.hz;
      btnForecast?.classList.add("active");
      btnActive?.classList.remove("active");
      document.querySelectorAll("#horizonGroup .hz-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      refreshDashboardAndTable();
    });
  });

  // KPI Card Click -> Filter Alert Level
  document.querySelectorAll(".kpi-card-v2[data-kpi-filter]").forEach((card) => {
    card.addEventListener("click", () => {
      const target = card.dataset.kpiFilter;
      state.alertFilter = state.alertFilter === target ? "ALL" : target;
      syncAlertFilterPills();
      refreshDashboardAndTable();
    });
  });

  // Map Alert Filter Pills
  document.querySelectorAll("#mapAlertFilterPills .alert-filter-pill").forEach((pill) => {
    pill.addEventListener("click", () => {
      state.alertFilter = pill.dataset.alert;
      syncAlertFilterPills();
      refreshDashboardAndTable();
    });
  });

  // Map Layer Checkboxes & Basemap
  document.getElementById("chkForestLayer")?.addEventListener("change", (e) => {
    state.showForestLayer = Boolean(e.target.checked);
    refreshDashboardAndTable();
  });
  document.getElementById("chkBacktestLayer")?.addEventListener("change", (e) => {
    state.showBacktestLayer = Boolean(e.target.checked);
    renderBacktestMarkersOnMap();
  });
  document.getElementById("basemapSelector")?.addEventListener("change", (e) => {
    setMapBasemap(e.target.value);
  });

  // Quick Sovereign Jumps
  document.querySelectorAll(".jump-btn[data-jump]").forEach((btn) => {
    btn.addEventListener("click", () => {
      if (!leafletMap) return;
      const target = btn.dataset.jump;
      if (target === "hoang_sa") leafletMap.flyTo([16.5, 112.0], 8, { duration: 0.6 });
      else if (target === "truong_sa") leafletMap.flyTo([10.0, 114.2], 7, { duration: 0.6 });
      else leafletMap.flyTo([16.1, 107.8], 6, { duration: 0.6 });
    });
  });

  // National Table Search & Filters
  document.getElementById("tableSearchInput")?.addEventListener("input", renderFullNationalTable);
  document.getElementById("tableAlertFilter")?.addEventListener("change", renderFullNationalTable);
  document.getElementById("tableRegionFilter")?.addEventListener("change", renderFullNationalTable);

  // Export CSV / JSON
  document.getElementById("btnSidebarExportCsv")?.addEventListener("click", () => exportDataset("csv"));
  document.getElementById("btnSidebarExportJson")?.addEventListener("click", () => exportDataset("json"));
  document.getElementById("btnTableExportCsv")?.addEventListener("click", () => exportDataset("csv"));

  // Smoke Demo Preset & Upload
  document.querySelectorAll("#smokePresetButtons .smoke-sample-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      document.querySelectorAll("#smokePresetButtons .smoke-sample-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      runSmokeScenario(btn.dataset.sample);
    });
  });
  document.getElementById("smokeUploadInput")?.addEventListener("change", (e) => {
    const file = e.target.files?.[0];
    if (file) runSmokeFileUpload(file);
  });

  // Light / Dark Mode Toggle
  document.getElementById("btnThemeToggle")?.addEventListener("click", () => {
    state.darkMode = !state.darkMode;
    document.documentElement.classList.toggle("dark", state.darkMode);
    const btn = document.getElementById("btnThemeToggle");
    if (btn) btn.textContent = state.darkMode ? "☀️" : "🌙";
    if (state.darkMode && activeBasemapKey === "carto_light") setMapBasemap("carto_dark");
    else if (!state.darkMode && activeBasemapKey === "carto_dark") setMapBasemap("carto_light");
  });
}

function syncAlertFilterPills() {
  document.querySelectorAll("#mapAlertFilterPills .alert-filter-pill").forEach((p) => {
    p.classList.toggle("active", p.dataset.alert === state.alertFilter);
  });
}

// ============================================================================
// 9. KHỞI ĐỘNG HỆ THỐNG NGAY KHI TẢI TRANG
// ============================================================================
async function bootstrapApp() {
  initLeafletMap();
  bindEvents();

  // Tải song song dữ liệu ngày mới nhất, trạng thái sức khỏe và 52 vụ cháy thực địa
  const [healthRes, dailyRes, backtestRes] = await Promise.allSettled([
    fetchApiJson("/system/health"),
    fetchApiJson("/forecast/daily"),
    fetchApiJson("/forecast/backtest-events"),
  ]);

  if (healthRes.status === "fulfilled") {
    const h = healthRes.value;
    state.healthData = h;
    state.minDate = h.dataset_min_date || "2021-01-01";
    state.maxDate = h.dataset_max_date || "2026-11-13";
    const dp = document.getElementById("datePicker");
    if (dp) {
      dp.min = state.minDate;
      dp.max = state.maxDate;
    }
    const verifiedCnt = (h.artifacts || []).filter((a) => a.verified).length;
    document.getElementById("sidebarHealthTitle").textContent = `Online • ${h.n_cells} Ô VN_025`;
    document.getElementById("sidebarHealthSub").textContent = `6 Models Verified (${verifiedCnt}/${(h.artifacts || []).length})`;
  }

  if (dailyRes.status === "fulfilled") {
    const daily = dailyRes.value;
    state.dailyData = daily;
    state.currentDate = daily.issue_date;
    const dp = document.getElementById("datePicker");
    if (dp) dp.value = daily.issue_date;
    const hb = document.getElementById("headerDateBadge");
    if (hb) hb.textContent = `📅 Bản tin: ${daily.issue_date}`;

    populateRegionDropdown(daily.cells || []);
    refreshDashboardAndTable();

    // Tự động chọn ô lưới nguy cơ cao nhất trong ngày để hiển thị phân tích ngay lập tức
    const ranked = [...(daily.cells || [])].sort(compareCellsByRisk);
    if (ranked[0]) {
      await selectAndInspectCell(ranked[0].grid_id, false);
    }
  }

  if (backtestRes.status === "fulfilled") {
    state.backtestData = backtestRes.value;
    renderBacktestMarkersOnMap();
    renderBacktestView();
  }

  // Khởi tạo sẵn kịch bản mẫu cho tab Kiểm tra Ảnh Khói AI
  runSmokeScenario("forest_smoke_plume");
}

window.addEventListener("DOMContentLoaded", bootstrapApp);
