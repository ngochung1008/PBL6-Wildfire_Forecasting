// apps/web/assets/js/map.js
// Bản đồ Địa không gian Tương tác 460 Ô lưới VN_025, Quần đảo Hoàng Sa & Trường Sa, Lớp Rừng 01 & 52 Vụ cháy Thực địa.

import { getCellDisplayAlert, getCellDisplayScore, translateTriggerReasonsVi } from "./panel_renderer.js";

const ALERT_COLORS = {
  NORMAL: "#059669",
  LOW: "#059669",
  WATCH: "#d97706",
  WARNING: "#ea580c",
  HIGH: "#ea580c",
  CRITICAL: "#dc2626",
};

function getForestFuelColor(fuelFrac) {
  if (fuelFrac < 0.15) return "#94a3b8"; // Veto Gate (<15% non-forest)
  if (fuelFrac < 0.35) return "#6ee7b7";
  if (fuelFrac < 0.60) return "#10b981";
  if (fuelFrac < 0.80) return "#059669";
  return "#065f46";
}

export class WildfireMapController {
  constructor(containerId, onSelectCell) {
    this.onSelectCell = onSelectCell;
    this.cellRectangles = new Map();
    this.selectedGridId = null;

    this.map = L.map(containerId, {
      center: [16.1, 107.8],
      zoom: 6,
      minZoom: 5,
      maxZoom: 13,
      zoomControl: true,
    });

    this.baseLayers = {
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
      esri_sat: L.tileLayer(
        "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
        {
          attribution: "Tiles &copy; Esri",
          maxZoom: 18,
        }
      ),
      osm: L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
        attribution: "&copy; OpenStreetMap contributors",
        maxZoom: 19,
      }),
    };

    this.activeBaseKey = "carto_light";
    this.baseLayers.carto_light.addTo(this.map);

    this.gridLayerGroup = L.layerGroup().addTo(this.map);
    this.sovereigntyLayer = L.layerGroup().addTo(this.map);
    this.backtestLayer = L.layerGroup().addTo(this.map);
    this.assetGeoJsonLayer = L.layerGroup().addTo(this.map);
    this.nrtHotspotLayer = L.layerGroup().addTo(this.map);

    this._renderSovereigntyMarkers();
  }

  setBasemap(key) {
    if (!this.baseLayers[key] || key === this.activeBaseKey) return;
    this.map.removeLayer(this.baseLayers[this.activeBaseKey]);
    this.baseLayers[key].addTo(this.map);
    this.activeBaseKey = key;
  }

  jumpToRegion(target) {
    if (target === "hoang_sa") {
      this.map.flyTo([16.5, 112.0], 8, { duration: 0.7 });
    } else if (target === "truong_sa") {
      this.map.flyTo([10.0, 114.2], 7, { duration: 0.7 });
    } else {
      this.map.flyTo([16.1, 107.8], 6, { duration: 0.7 });
    }
  }

  _renderSovereigntyMarkers() {
    this.sovereigntyLayer.clearLayers();
    const archipelagos = [
      {
        name: "QUẦN ĐẢO HOÀNG SA",
        sub: "(TP. Đà Nẵng — Chủ quyền Việt Nam)",
        coords: [16.5, 112.0],
        bounds: [
          [15.7, 111.0],
          [17.2, 113.0],
        ],
      },
      {
        name: "QUẦN ĐẢO TRƯỜNG SA",
        sub: "(Tỉnh Khánh Hòa — Chủ quyền Việt Nam)",
        coords: [10.0, 114.2],
        bounds: [
          [7.8, 111.5],
          [11.8, 117.2],
        ],
      },
    ];

    for (const item of archipelagos) {
      L.rectangle(item.bounds, {
        color: "#dc2626",
        weight: 1.4,
        dashArray: "5, 5",
        fillColor: "#fee2e2",
        fillOpacity: 0.08,
        interactive: false,
      }).addTo(this.sovereigntyLayer);

      const icon = L.divIcon({
        className: "sovereignty-label",
        html: `
          <div style="
            background: rgba(255, 255, 255, 0.94);
            border: 1.5px solid #dc2626;
            border-radius: 6px;
            padding: 4px 8px;
            text-align: center;
            box-shadow: 0 2px 6px rgba(15, 23, 42, 0.16);
            white-space: nowrap;
            pointer-events: none;
          ">
            <div style="font-size: 11px; font-weight: 800; color: #b91c1c; letter-spacing: 0.03em;">
              🇻🇳 ${item.name}
            </div>
            <div style="font-size: 9.5px; font-weight: 600; color: #334155;">
              ${item.sub}
            </div>
          </div>
        `,
        iconSize: [200, 38],
        iconAnchor: [100, 19],
      });

      L.marker(item.coords, { icon, interactive: false }).addTo(this.sovereigntyLayer);
    }
  }

  renderDailyCells(cells, selectedGridId = null, viewState = {}) {
    this.gridLayerGroup.clearLayers();
    this.cellRectangles.clear();
    this.selectedGridId = selectedGridId;
    const half = 0.125; // Ô lưới chuẩn 0.25° x 0.25°
    const showForest = Boolean(viewState.showForestLayer);

    for (const cell of cells) {
      const bounds = [
        [cell.lat_center - half, cell.lon_center - half],
        [cell.lat_center + half, cell.lon_center + half],
      ];
      const isSelected = cell.grid_id === selectedGridId;
      const alertLvl = getCellDisplayAlert(cell, viewState);
      const score = getCellDisplayScore(cell, viewState);
      const fuelFrac = Number(cell.forest_fuel_fraction ?? cell.forest_ratio ?? 0);

      let color = showForest ? getForestFuelColor(fuelFrac) : ALERT_COLORS[alertLvl] || ALERT_COLORS.NORMAL;
      let fillOpacity = showForest
        ? 0.55
        : alertLvl === "CRITICAL"
          ? 0.68
          : alertLvl === "WARNING"
            ? 0.54
            : alertLvl === "WATCH"
              ? 0.42
              : 0.24;

      const rect = L.rectangle(bounds, {
        color: isSelected ? "#0f172a" : color,
        weight: isSelected ? 2.6 : alertLvl === "CRITICAL" ? 1.8 : 0.85,
        fillColor: color,
        fillOpacity,
        className: alertLvl === "CRITICAL" && !showForest ? "leaflet-critical-pulse" : "",
      });

      const reasonsVi = translateTriggerReasonsVi(cell.trigger_reasons)
        .map((r) => r.label)
        .join("<br/>");

      rect.bindTooltip(
        `<div style="font-family:'Be Vietnam Pro',sans-serif; font-size:12px; min-width:210px;">
          <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;margin-bottom:3px;">
            <b>${cell.province}</b>
            <span style="font-size:10px;font-weight:800;padding:1px 6px;border-radius:4px;background:${ALERT_COLORS[alertLvl]};color:#fff;">${alertLvl}</span>
          </div>
          <div style="font-size:10.5px;color:#64748b;margin-bottom:4px;">Mã ô: <b>${cell.grid_id}</b> • Rừng: <b>${(fuelFrac * 100).toFixed(1)}%</b></div>
          <div>🔥 Kênh A (Thực tại): <b>${((cell.active_fire_prob ?? 0) * 100).toFixed(1)}%</b></div>
          <div>⚡ Dự báo +24h / +48h / +72h: <b>${((cell.forecast_risk_24h ?? cell.probability) * 100).toFixed(1)}%</b> / <b>${((cell.forecast_risk_48h ?? 0) * 100).toFixed(1)}%</b> / <b>${((cell.forecast_risk_72h ?? 0) * 100).toFixed(1)}%</b></div>
          <div style="margin-top:4px;padding-top:4px;border-top:1px solid #e2e8f0;font-size:10.5px;color:#334155;">${reasonsVi}</div>
        </div>`,
        { sticky: true }
      );

      rect.on("click", () => {
        if (this.onSelectCell) this.onSelectCell(cell.grid_id, false);
      });

      rect.addTo(this.gridLayerGroup);
      this.cellRectangles.set(cell.grid_id, { rect, cell, color });
    }
  }

  renderBacktestEvents(events = [], visible = true, onJumpToEvent = null) {
    this.backtestLayer.clearLayers();
    if (!visible || !events.length) return;

    for (const ev of events) {
      const isDetected = Boolean(ev.detected_3x3 || ev.early_warning_3x3_hit);
      const marker = L.circleMarker([ev.lat, ev.lon], {
        radius: 6.5,
        color: "#fef08a",
        weight: 2,
        fillColor: isDetected ? "#dc2626" : "#64748b",
        fillOpacity: 0.92,
      });

      const popupDiv = document.createElement("div");
      popupDiv.style.fontFamily = "'Be Vietnam Pro', sans-serif";
      popupDiv.style.fontSize = "12px";
      popupDiv.style.minWidth = "240px";
      popupDiv.innerHTML = `
        <div style="font-weight:800;color:#b91c1c;margin-bottom:3px;">🔥 ${ev.event_name}</div>
        <div style="font-size:11px;color:#475569;margin-bottom:6px;">
          <b>${ev.province_display || ev.province}</b> • Ô lưới: <code>${ev.grid_id}</code>
        </div>
        <div>📅 Thời gian cháy: <b>${ev.start_date}</b> → <b>${ev.end_date}</b></div>
        <div>🌲 Diện tích cháy: <b>${Number(ev.burned_area_ha || 0).toLocaleString()} ha</b></div>
        <div>🎯 Phát hiện cháy (Kênh A 3×3): <b style="color:#059669">${ev.detected_3x3 ? "✅ Đã phát hiện" : "⚠️ Trễ"} (${((ev.max_fusion_active_prob_3x3 || 0) * 100).toFixed(1)}%)</b></div>
        <div>⚡ Cảnh báo sớm trước 72h (Kênh B): <b style="color:#0284c7">${ev.early_warning_3x3_hit ? `✅ Báo trước +${ev.early_lead_days} ngày` : "Không"} (${((ev.max_pre_forecast_prob_3x3 || 0) * 100).toFixed(1)}%)</b></div>
        <div style="margin-top:8px;">
          <button type="button" class="btn-jump-ev" style="
            width:100%;padding:5px 8px;border:none;border-radius:6px;
            background:#0284c7;color:#fff;font-weight:700;font-size:11.5px;cursor:pointer;
          ">📅 Xem Bản đồ Ngày ${ev.start_date} & Ô ${ev.grid_id}</button>
        </div>
      `;

      const btn = popupDiv.querySelector(".btn-jump-ev");
      if (btn && onJumpToEvent) {
        btn.addEventListener("click", () => {
          this.map.closePopup();
          onJumpToEvent(ev.start_date, ev.grid_id);
        });
      }

      marker.bindPopup(popupDiv);
      marker.addTo(this.backtestLayer);
    }
  }

  highlightCell(gridId, fly = false) {
    if (this.selectedGridId && this.cellRectangles.has(this.selectedGridId)) {
      const prev = this.cellRectangles.get(this.selectedGridId);
      prev.rect.setStyle({
        color: prev.color,
        weight: 0.9,
      });
    }

    this.selectedGridId = gridId;
    if (this.cellRectangles.has(gridId)) {
      const curr = this.cellRectangles.get(gridId);
      curr.rect.setStyle({
        color: "#0f172a",
        weight: 2.8,
      });
      curr.rect.bringToFront();
      if (fly) {
        this.map.flyTo([curr.cell.lat_center, curr.cell.lon_center], Math.max(this.map.getZoom(), 8), {
          duration: 0.55,
        });
      }
    }
  }

  renderAssetOverlay(geojsonObj, intersectRes) {
    this.assetGeoJsonLayer.clearLayers();
    const half = 0.125;

    for (const c of intersectRes.buffer_30km_cells || []) {
      const bounds = [
        [c.lat_center - half, c.lon_center - half],
        [c.lat_center + half, c.lon_center + half],
      ];
      L.rectangle(bounds, {
        color: "#0284c7",
        weight: 1.5,
        dashArray: "4, 4",
        fillColor: "#38bdf8",
        fillOpacity: 0.15,
      }).addTo(this.assetGeoJsonLayer);
    }

    const geoLayer = L.geoJSON(geojsonObj, {
      style: {
        color: "#1d4ed8",
        weight: 3,
        fillColor: "#2563eb",
        fillOpacity: 0.25,
      },
    }).addTo(this.assetGeoJsonLayer);

    try {
      this.map.fitBounds(geoLayer.getBounds().pad(0.35));
    } catch (_) {
      // ignore invalid bounds
    }
  }

  clearAssetOverlay() {
    this.assetGeoJsonLayer.clearLayers();
  }

  renderNrtHotspots(events = []) {
    this.nrtHotspotLayer.clearLayers();
    for (const ev of events) {
      const marker = L.circleMarker([ev.lat, ev.lon], {
        radius: 8,
        color: "#7f1d1d",
        weight: 2,
        fillColor: "#ef4444",
        fillOpacity: 0.9,
      });
      marker.bindPopup(
        `<div style="font-family:'Be Vietnam Pro',sans-serif; font-size:12px;">
          <b style="color:#dc2626;">🔥 ĐIỂM NÓNG VỆ TINH NRT</b><br/>
          Tỉnh: <b>${ev.province}</b> (${ev.grid_id})<br/>
          FRP: <b>${ev.frp_mw} MW</b> | Độ tin cậy: <b>${ev.confidence}</b>
        </div>`
      );
      marker.on("click", () => {
        if (this.onSelectCell && ev.grid_id) {
          this.onSelectCell(ev.grid_id, true);
        }
      });
      marker.addTo(this.nrtHotspotLayer);
    }
  }
}
