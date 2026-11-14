// src/frontend/assets/js/asset_monitor.js
// Giám sát Tài sản Doanh nghiệp (Rừng trồng / Đường dây 500kV) gọi POST /api/v1/assets/intersect.

import { postAssetIntersect } from "./api.js";

const PRESET_ASSETS = {
  forest_tay_nguyen: {
    name: "Rừng Tây Nguyên (50.000 ha)",
    geojson: {
      type: "FeatureCollection",
      features: [
        {
          type: "Feature",
          properties: { name: "Cụm rừng Đắk Lắk - Gia Lai" },
          geometry: {
            type: "Polygon",
            coordinates: [[[107.72, 12.88], [108.32, 12.88], [108.32, 13.42], [107.72, 13.42], [107.72, 12.88]]],
          },
        },
      ],
    },
  },
  powerline_500kv: {
    name: "Tuyến 500kV Nghệ An - Quảng Bình",
    geojson: {
      type: "Feature",
      properties: { name: "Hành lang tuyến 500kV Bắc - Nam" },
      geometry: {
        type: "LineString",
        coordinates: [[105.45, 19.05], [105.78, 18.42], [106.22, 17.75]],
      },
    },
  },
};

function escapeHtml(text) {
  return String(text ?? "").replace(/[&<>"']/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", "\"": "&quot;", "'": "&#39;" }[ch]));
}

export class AssetMonitorController {
  constructor({ mapController, getIssueDate, getIsLive, onSelectCell }) {
    this.mapController = mapController;
    this.getIssueDate = getIssueDate;
    this.getIsLive = getIsLive || (() => false);
    this.onSelectCell = onSelectCell;

    this.textarea = document.getElementById("assetGeojsonInput");
    this.fileInput = document.getElementById("assetFileInput");
    this.resultBox = document.getElementById("assetResultBox");
    this.lastAssetName = "Tài sản khách hàng";
    this.lastGeojson = null;

    this._bindEvents();
  }

  _bindEvents() {
    document.getElementById("btnPresetForest")?.addEventListener("click", () => {
      this._loadPreset(PRESET_ASSETS.forest_tay_nguyen);
    });
    document.getElementById("btnPresetPowerline")?.addEventListener("click", () => {
      this._loadPreset(PRESET_ASSETS.powerline_500kv);
    });
    document.getElementById("btnRunAsset")?.addEventListener("click", () => {
      this.runFromTextarea();
    });
    document.getElementById("btnClearAsset")?.addEventListener("click", () => {
      this.clear();
    });
    this.fileInput?.addEventListener("change", (ev) => this._handleFileUpload(ev));
  }

  _loadPreset(preset) {
    this.lastAssetName = preset.name;
    this.lastGeojson = preset.geojson;
    if (this.textarea) {
      this.textarea.value = JSON.stringify(preset.geojson);
    }
    this.analyze(preset.geojson, preset.name);
  }

  _handleFileUpload(ev) {
    const file = ev.target?.files?.[0];
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => {
      const content = String(reader.result || "");
      if (this.textarea) this.textarea.value = content;
      this.lastAssetName = file.name.replace(/\.(geo)?json$/i, "");
      this.runFromTextarea(this.lastAssetName);
    };
    reader.readAsText(file, "utf-8");
  }

  async runFromTextarea(explicitName = null) {
    const raw = (this.textarea?.value || "").trim();
    if (!raw) {
      this._renderError("Vui lòng dán GeoJSON hợp lệ hoặc chọn một nút demo nhanh.");
      return;
    }
    try {
      const parsed = JSON.parse(raw);
      const name = explicitName || this.lastAssetName || "Tài sản GeoJSON tùy chỉnh";
      await this.analyze(parsed, name);
    } catch (err) {
      this._renderError(`GeoJSON không hợp lệ: ${err.message}`);
    }
  }

  async refreshIfActive() {
    if (this.lastGeojson) {
      await this.analyze(this.lastGeojson, this.lastAssetName);
    }
  }

  async analyze(geojson, assetName) {
    this.lastGeojson = geojson;
    this.lastAssetName = assetName;
    if (this.resultBox) {
      this.resultBox.classList.remove("hidden");
      this.resultBox.innerHTML = `<span class="brand-sub">Đang tính giao cắt không gian &amp; vùng đệm 30km...</span>`;
    }

    try {
      const res = await postAssetIntersect({
        geojson,
        date: this.getIssueDate(),
        assetName,
        live: this.getIsLive(),
      });
      this.mapController.showAssetOverlay(geojson, res);
      this._renderResult(res);
    } catch (err) {
      this._renderError(err.message);
    }
  }

  _renderResult(res) {
    if (!this.resultBox) return;
    const alertBadge = res.alert_triggered
      ? `<span class="risk-pill tier-${escapeHtml(res.highest_risk_tier)}">CẢNH BÁO (${escapeHtml(res.highest_risk_tier)})</span>`
      : `<span class="risk-pill tier-LOW">AN TOÀN (LOW)</span>`;

    const chips = [...(res.core_cells || []).slice(0, 4), ...(res.buffer_30km_cells || []).slice(0, 4)]
      .map(
        (c) =>
          `<button type="button" class="nbr-chip risk-${escapeHtml(c.risk_tier)}" data-asset-cell="${escapeHtml(c.grid_id)}">${escapeHtml(c.province)} (${(c.probability * 100).toFixed(1)}%)</button>`
      )
      .join("");

    this.resultBox.innerHTML = `
      <div class="section-head" style="margin-bottom:5px">
        <strong>${escapeHtml(res.asset_name)}</strong>
        ${alertBadge}
      </div>
      <div>Ô cắt trực tiếp: <b class="mono">${res.core_cell_count}</b> (Max <b class="mono">${(res.max_core_probability * 100).toFixed(2)}%</b>)</div>
      <div>Vùng đệm ~30km: <b class="mono">${res.buffer_30km_cell_count}</b> (Max <b class="mono">${(res.max_buffer_probability * 100).toFixed(2)}%</b>)</div>
      ${chips ? `<div class="neighbor-chips" style="margin-top:6px">${chips}</div>` : ""}
    `;
    this.resultBox.querySelectorAll("[data-asset-cell]").forEach((btn) => {
      btn.addEventListener("click", () => this.onSelectCell(btn.dataset.assetCell));
    });
  }

  _renderError(msg) {
    if (!this.resultBox) return;
    this.resultBox.classList.remove("hidden");
    this.resultBox.innerHTML = `<span style="color:#dc2626">${escapeHtml(msg)}</span>`;
  }

  clear() {
    this.lastGeojson = null;
    if (this.textarea) this.textarea.value = "";
    if (this.fileInput) this.fileInput.value = "";
    if (this.resultBox) {
      this.resultBox.innerHTML = "";
      this.resultBox.classList.add("hidden");
    }
    this.mapController.clearAssetOverlay();
  }
}

