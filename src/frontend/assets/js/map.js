// src/frontend/assets/js/map.js
// Bản đồ Leaflet sạch watermark (Esri Light Gray / OSM / Esri Satellite) + Canvas renderer 60fps.

const TIER_COLORS = {
  CRITICAL: "#dc2626",
  HIGH: "#ea580c",
  WATCH: "#d97706",
  LOW: "#059669",
};

function createBasemaps() {
  const esriLight = L.layerGroup([
    L.tileLayer(
      "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}",
      { attribution: "Tiles &copy; Esri — World Light Gray", maxZoom: 16 }
    ),
    L.tileLayer(
      "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Reference/MapServer/tile/{z}/{y}/{x}",
      { attribution: "", maxZoom: 16, zIndex: 250, opacity: 0.85 }
    ),
  ]);

  const osm = L.tileLayer("https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png", {
    attribution: "&copy; OpenStreetMap contributors",
    maxZoom: 18,
  });

  const esriSatellite = L.layerGroup([
    L.tileLayer(
      "https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}",
      { attribution: "Tiles &copy; Esri — World Imagery", maxZoom: 17 }
    ),
    L.tileLayer(
      "https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Reference/MapServer/tile/{z}/{y}/{x}",
      { attribution: "", maxZoom: 16, zIndex: 250, opacity: 0.65 }
    ),
  ]);

  return { esri_light: esriLight, osm, esri_satellite: esriSatellite };
}

function computeCellStyle(cell, mode, thresholds, isSelected, regionFilter) {
  const dimByRegion = Boolean(regionFilter && cell.region !== regionFilter);
  const p = Number(cell.probability || 0);
  const fillColor = TIER_COLORS[cell.risk_tier] || TIER_COLORS.LOW;
  let fillOpacity = 0.16;
  let color = "rgba(100, 116, 139, 0.34)";
  let weight = 0.75;
  let dashArray = null;

  if (mode === "safety_high_recall") {
    const active = p >= thresholds.watch_safety_high_recall;
    fillOpacity = cell.risk_tier === "CRITICAL" ? 0.72 : cell.risk_tier === "HIGH" ? 0.62 : active ? 0.42 : 0.12;
    weight = active ? 1.15 : 0.65;
    color = active ? fillColor : color;
  } else if (mode === "high_specificity") {
    const active = p >= thresholds.critical_high_specificity;
    fillOpacity = active ? 0.78 : cell.risk_tier === "HIGH" ? 0.24 : 0.08;
    weight = active ? 1.65 : 0.55;
    color = active ? "#991b1b" : color;
  } else {
    fillOpacity = cell.risk_tier === "CRITICAL" ? 0.72 : cell.risk_tier === "HIGH" ? 0.56 : cell.risk_tier === "WATCH" ? 0.28 : 0.12;
    weight = cell.risk_tier === "CRITICAL" || cell.risk_tier === "HIGH" ? 1.2 : 0.65;
    color = cell.risk_tier === "CRITICAL" || cell.risk_tier === "HIGH" ? fillColor : color;
  }

  if (cell.in_spatial_buffer_30km && !dimByRegion) {
    color = "#0284c7";
    weight = Math.max(weight, 1.5);
    dashArray = "4 3";
  }
  if (dimByRegion) {
    fillOpacity = 0.05;
    weight = 0.45;
    dashArray = null;
  }
  if (isSelected) {
    color = "#0f172a";
    weight = 2.8;
    dashArray = null;
    fillOpacity = Math.min(0.86, fillOpacity + 0.18);
  }
  return { fillColor, fillOpacity, color, weight, opacity: dimByRegion ? 0.28 : 0.92, dashArray };
}

export class WildfireMapController {
  constructor(containerId, onSelectCell) {
    this.onSelectCell = onSelectCell;
    this.map = L.map(containerId, {
      center: [16.1, 106.5],
      zoom: 6,
      minZoom: 5,
      maxZoom: 13,
      preferCanvas: true,
      zoomControl: true,
    });
    this.renderer = L.canvas({ padding: 0.5 });

    this.basemaps = createBasemaps();
    this.activeBasemapKey = "esri_light";
    this.basemaps.esri_light.addTo(this.map);

    this.gridLayer = L.layerGroup().addTo(this.map);
    this.assetOverlayGroup = L.layerGroup().addTo(this.map);
    this.rectByGridId = new Map();
    this.cellsById = new Map();
    this.currentMode = "max_f1";
    this.currentThresholds = { watch_safety_high_recall: 0.024917, high_max_f1: 0.175526, critical_high_specificity: 0.20362 };
    this.selectedGridId = null;
    this.regionFilter = "";
  }

  setBaseLayer(layerKey) {
    if (!this.basemaps[layerKey] || layerKey === this.activeBasemapKey) return;
    this.map.removeLayer(this.basemaps[this.activeBasemapKey]);
    this.basemaps[layerKey].addTo(this.map);
    this.activeBasemapKey = layerKey;
  }

  renderCells(cells, { mode, thresholds, selectedGridId, regionFilter }) {
    this.currentMode = mode;
    this.currentThresholds = thresholds;
    this.selectedGridId = selectedGridId;
    this.regionFilter = regionFilter || "";

    const firstInit = this.rectByGridId.size === 0;
    for (const cell of cells) {
      this.cellsById.set(cell.grid_id, cell);
      const style = computeCellStyle(cell, mode, thresholds, cell.grid_id === selectedGridId, this.regionFilter);
      const qualTag =
        cell.data_quality === "DEGRADED"
          ? "<br><span style='color:#ea580c;font-weight:600'>DEGRADED: Thiếu dữ liệu vệ tinh</span>"
          : cell.data_quality === "LIVE_METEO"
            ? "<br><span style='color:#0284c7;font-weight:600'>LIVE METEO: Chế độ khí tượng thực</span>"
            : "";

      const tooltipHtml =
        `<strong>${cell.province}</strong> (${cell.grid_id})<br>` +
        `Xác suất: <b>${(cell.probability * 100).toFixed(2)}%</b> • ${cell.risk_tier}` +
        (cell.in_spatial_buffer_30km ? "<br><span style='color:#0284c7'>Trong vùng đệm ~30km</span>" : "") +
        qualTag;

      if (firstInit) {
        const bounds = [
          [cell.lat_center - 0.125, cell.lon_center - 0.125],
          [cell.lat_center + 0.125, cell.lon_center + 0.125],
        ];
        const rect = L.rectangle(bounds, { ...style, renderer: this.renderer });
        rect.bindTooltip(tooltipHtml, { sticky: true, direction: "top" });
        rect.on("click", () => this.onSelectCell(cell.grid_id));
        rect.addTo(this.gridLayer);
        this.rectByGridId.set(cell.grid_id, rect);
      } else {
        const rect = this.rectByGridId.get(cell.grid_id);
        if (rect) {
          rect.setStyle(style);
          rect.setTooltipContent(tooltipHtml);
        }
      }
    }
  }

  updateVisualMode(mode, thresholds, selectedGridId, regionFilter) {
    this.currentMode = mode;
    this.currentThresholds = thresholds;
    this.selectedGridId = selectedGridId;
    this.regionFilter = regionFilter || "";
    for (const [gid, rect] of this.rectByGridId.entries()) {
      const cell = this.cellsById.get(gid);
      if (cell) {
        rect.setStyle(computeCellStyle(cell, mode, thresholds, gid === selectedGridId, this.regionFilter));
      }
    }
  }

  focusCell(gridId, zoomLevel = 8) {
    const cell = this.cellsById.get(gridId);
    this.selectedGridId = gridId;
    this.updateVisualMode(this.currentMode, this.currentThresholds, gridId, this.regionFilter);
    if (cell) {
      this.map.flyTo([cell.lat_center, cell.lon_center], Math.max(this.map.getZoom(), zoomLevel), { duration: 0.45 });
    }
  }

  showAssetOverlay(geojson, intersectRes) {
    this.clearAssetOverlay();
    for (const cell of intersectRes.buffer_30km_cells || []) {
      L.rectangle(
        [[cell.lat_center - 0.125, cell.lon_center - 0.125], [cell.lat_center + 0.125, cell.lon_center + 0.125]],
        { renderer: this.renderer, color: "#0284c7", weight: 2, dashArray: "5 4", fillColor: "#38bdf8", fillOpacity: 0.18, interactive: false }
      ).addTo(this.assetOverlayGroup);
    }
    for (const cell of intersectRes.core_cells || []) {
      L.rectangle(
        [[cell.lat_center - 0.125, cell.lon_center - 0.125], [cell.lat_center + 0.125, cell.lon_center + 0.125]],
        { renderer: this.renderer, color: "#e11d48", weight: 2.5, fillColor: "#f43f5e", fillOpacity: 0.24, interactive: false }
      ).addTo(this.assetOverlayGroup);
    }
    const geoLayer = L.geoJSON(geojson, {
      style: { color: "#1d4ed8", weight: 3, fillColor: "#3b82f6", fillOpacity: 0.22 },
      pointToLayer: (_, latlng) => L.circleMarker(latlng, { radius: 7, color: "#1d4ed8", fillColor: "#3b82f6", fillOpacity: 0.9 }),
    }).addTo(this.assetOverlayGroup);

    const bounds = geoLayer.getBounds();
    if (bounds && bounds.isValid()) {
      this.map.fitBounds(bounds.pad(0.6), { maxZoom: 9 });
    }
  }

  clearAssetOverlay() {
    this.assetOverlayGroup.clearLayers();
  }
}
