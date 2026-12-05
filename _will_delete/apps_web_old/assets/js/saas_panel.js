// apps/web/assets/js/saas_panel.js
// Quản lý Auth/Tenant (Demo mode), Lưu trữ Tài sản GeoJSON, Cấu hình Kênh Cảnh báo & Tab Hotspot 10 phút.

import {
  deleteMonitoredAsset,
  fetchAuthMe,
  fetchMonitoredAssets,
  fetchRealtimeHotspots,
  getAuthToken,
  patchAssetChannels,
  postAuthLogin,
  postAuthRegister,
  postCreateMonitoredAsset,
  postRotateApiKey,
  setAuthToken,
} from "./api.js";

function esc(val) {
  return String(val ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", "\"": "&quot;", "'": "&#39;" }[c]));
}

export class SaasPanelController {
  constructor({ mapController, assetController }) {
    this.mapCtrl = mapController;
    this.assetCtrl = assetController;
    this.me = null;
    this.assets = [];
    this.hotspots = [];
    this.activeFeedTab = "daily"; // "daily" | "realtime"
    this.isDrawing = false;
    this.editingAssetId = null;

    this._bindEvents();
  }

  async init() {
    await this.refreshTenantAndAssets();
    await this.refreshRealtimeHotspots();
  }

  async refreshTenantAndAssets() {
    try {
      this.me = await fetchAuthMe();
      this._renderTenantBadge();
      this.assets = await fetchMonitoredAssets();
      this._renderSavedAssets();
    } catch (err) {
      const badge = document.getElementById("tenantStatusText");
      if (badge) badge.textContent = "Chế độ Khách";
    }
  }

  async refreshRealtimeHotspots() {
    try {
      const data = await fetchRealtimeHotspots(true);
      this.hotspots = data?.items || [];
      this.mapCtrl.renderRealtimeHotspots(this.hotspots);
      this._renderRealtimeList();
    } catch {
      this.hotspots = [];
      this._renderRealtimeList();
    }
  }

  _renderTenantBadge() {
    const badge = document.getElementById("tenantStatusText");
    const btn = document.getElementById("openAuthModalBtn");
    if (!badge || !this.me) return;
    const prefix = this.me.demo_mode ? "Demo" : this.me.user.role;
    badge.textContent = `${prefix}: ${this.me.organization.name}`;
    if (btn) btn.textContent = getAuthToken() ? "Tài khoản & API Key" : "Đăng nhập B2B";
  }

  _renderSavedAssets() {
    const listEl = document.getElementById("savedAssetsList");
    if (!listEl) return;
    if (!this.assets.length) {
      listEl.innerHTML = `<div class="brand-sub">Chưa có tài sản nào được lưu.</div>`;
      return;
    }
    listEl.innerHTML = this.assets
      .map(
        (a) => `
      <div class="saved-asset-item">
        <div class="saved-asset-main" data-asset-id="${a.id}">
          <strong>${esc(a.name)}</strong>
          <div class="brand-sub">${esc(a.province)} • ${Number(a.area_ha).toLocaleString("vi-VN")} ha • Ngưỡng ≥ ${(a.alert_threshold * 100).toFixed(0)}%</div>
        </div>
        <div class="saved-asset-actions">
          <button class="btn-chip btn-mini" data-action="inspect-asset" data-id="${a.id}" type="button">Xem</button>
          <button class="btn-chip btn-mini" data-action="config-channels" data-id="${a.id}" type="button">Kênh CB</button>
          <button class="btn-chip btn-mini" data-action="delete-asset" data-id="${a.id}" type="button">Xóa</button>
        </div>
      </div>`
      )
      .join("");

    listEl.querySelectorAll("[data-action='inspect-asset']").forEach((btn) => {
      btn.addEventListener("click", async () => {
        const asset = this.assets.find((x) => x.id === Number(btn.dataset.id));
        if (!asset) return;
        const ta = document.getElementById("assetGeojsonInput");
        if (ta) ta.value = JSON.stringify(asset.geojson);
        await this.assetCtrl.analyze(asset.geojson, asset.name);
      });
    });

    listEl.querySelectorAll("[data-action='config-channels']").forEach((btn) => {
      btn.addEventListener("click", () => {
        const asset = this.assets.find((x) => x.id === Number(btn.dataset.id));
        if (asset) this._openChannelModal(asset);
      });
    });

    listEl.querySelectorAll("[data-action='delete-asset']").forEach((btn) => {
      btn.addEventListener("click", async () => {
        if (!getAuthToken()) {
          this._openAuthModal("Vui lòng đăng nhập để xóa tài sản.");
          return;
        }
        try {
          await deleteMonitoredAsset(Number(btn.dataset.id));
          await this.refreshTenantAndAssets();
        } catch (err) {
          alert(`Không thể xóa tài sản: ${err.message}`);
        }
      });
    });
  }

  _renderRealtimeList() {
    const el = document.getElementById("realtimeHotspotList");
    const summaryEl = document.getElementById("realtimeSummaryBadge");
    if (!el) return;
    const verified = this.hotspots.filter((h) => h.status === "verified_multi_frame").length;
    const noise = this.hotspots.filter((h) => h.is_industrial_noise).length;
    if (summaryEl) {
      summaryEl.textContent = `${this.hotspots.length} điểm (${verified} xác thực • ${noise} lọc nhiễu)`;
    }
    if (!this.hotspots.length) {
      el.innerHTML = `<div class="empty-state">Chưa ghi nhận điểm dị nhiệt 10 phút mới trong DB.</div>`;
      return;
    }
    el.innerHTML = this.hotspots
      .map((hs) => {
        const badge = hs.is_industrial_noise
          ? `<span class="mini-pill nrt-noise">Nhiễu công nghiệp đã lọc (${esc(hs.noise_source_id || "")})</span>`
          : hs.status === "verified_multi_frame"
            ? `<span class="mini-pill nrt-verified">Đã xác thực đa khung hình (${hs.persistence_count}x)</span>`
            : `<span class="mini-pill nrt-single">Theo dõi 1 khung</span>`;
        return `
        <div class="hotspot-item nrt-item" data-lat="${hs.lat}" data-lon="${hs.lon}">
          <div>
            <div><strong>${esc(hs.source)}</strong> <span class="mono">${hs.lat.toFixed(3)}, ${hs.lon.toFixed(3)}</span></div>
            <div class="brand-sub">FRP ${hs.frp_mw} MW • ${esc(hs.slot_utc)} • ${esc(hs.grid_id)}</div>
            <div style="margin-top:3px;">${badge}</div>
          </div>
        </div>`;
      })
      .join("");

    el.querySelectorAll(".nrt-item").forEach((node) => {
      node.addEventListener("click", () => {
        this.mapCtrl.map.flyTo([Number(node.dataset.lat), Number(node.dataset.lon)], 9, { duration: 0.4 });
      });
    });
  }

  _openAuthModal(notice = "") {
    const modal = document.getElementById("authModal");
    const noteEl = document.getElementById("authNotice");
    const keyBox = document.getElementById("apiKeyResultBox");
    if (noteEl) noteEl.textContent = notice;
    if (keyBox) keyBox.textContent = this.me?.user?.api_key_prefix ? `Key hiện tại: ${this.me.user.api_key_prefix}...` : "";
    modal?.classList.remove("hidden");
  }

  _openChannelModal(asset) {
    this.editingAssetId = asset.id;
    document.getElementById("channelAssetTitle").textContent = asset.name;
    document.getElementById("chanThresholdInput").value = String(asset.alert_threshold ?? 0.21);
    document.getElementById("chanTelegramInput").value = asset.alert_channels?.telegram_chat_id || "";
    document.getElementById("chanWebhookInput").value = asset.alert_channels?.webhook_url || "";
    document.getElementById("chanEmailInput").value = asset.alert_channels?.email || "";
    document.getElementById("channelModal")?.classList.remove("hidden");
  }

  _bindEvents() {
    // Tab switching: Daily Forecast vs Realtime 10m
    document.querySelectorAll("[data-feed-tab]").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.activeFeedTab = btn.dataset.feedTab;
        document.querySelectorAll("[data-feed-tab]").forEach((b) => b.classList.toggle("active", b === btn));
        document.getElementById("dailyFeedPanel")?.classList.toggle("hidden", this.activeFeedTab !== "daily");
        document.getElementById("realtimeFeedPanel")?.classList.toggle("hidden", this.activeFeedTab !== "realtime");
        if (this.activeFeedTab === "realtime") this.refreshRealtimeHotspots();
      });
    });

    // Draw Polygon on Map
    const drawBtn = document.getElementById("btnDrawAssetPolygon");
    drawBtn?.addEventListener("click", () => {
      if (!this.isDrawing) {
        this.isDrawing = true;
        drawBtn.textContent = "Hoàn tất vẽ";
        drawBtn.classList.add("active");
        this.mapCtrl.startPolygonDraw((geojson) => {
          const ta = document.getElementById("assetGeojsonInput");
          if (ta) ta.value = JSON.stringify(geojson);
          this.assetCtrl.analyze(geojson, document.getElementById("assetNameInput")?.value || "Vùng rừng mới vẽ");
        });
      } else {
        this.isDrawing = false;
        drawBtn.textContent = "Vẽ trên bản đồ";
        drawBtn.classList.remove("active");
        this.mapCtrl.finishPolygonDraw();
      }
    });

    // Save Asset to DB
    document.getElementById("btnSaveAsset")?.addEventListener("click", async () => {
      if (!getAuthToken()) {
        this._openAuthModal("Đăng nhập hoặc dùng tài khoản Demo Kiểm lâm để lưu tài sản vào DB.");
        return;
      }
      const raw = (document.getElementById("assetGeojsonInput")?.value || "").trim();
      const name = (document.getElementById("assetNameInput")?.value || "").trim() || "Lô rừng giám sát mới";
      if (!raw) {
        alert("Vui lòng vẽ vùng trên bản đồ, tải file .geojson hoặc chọn preset trước khi lưu.");
        return;
      }
      try {
        const geojson = JSON.parse(raw);
        await postCreateMonitoredAsset({ name, asset_type: "forest", geojson, alert_threshold: 0.21 });
        await this.refreshTenantAndAssets();
      } catch (err) {
        alert(`Lỗi lưu tài sản: ${err.message}`);
      }
    });

    // Auth Modal
    const authModal = document.getElementById("authModal");
    document.getElementById("openAuthModalBtn")?.addEventListener("click", () => this._openAuthModal());
    document.getElementById("closeAuthModalBtn")?.addEventListener("click", () => authModal?.classList.add("hidden"));
    authModal?.querySelector("[data-close-auth='true']")?.addEventListener("click", () => authModal.classList.add("hidden"));

    document.getElementById("btnDemoLogin")?.addEventListener("click", async () => {
      try {
        await postAuthLogin({ email: "demo@pyrosentinel.vn", password: "PyroSentinel@2026" });
        await this.refreshTenantAndAssets();
        authModal?.classList.add("hidden");
      } catch (err) {
        document.getElementById("authNotice").textContent = err.message;
      }
    });

    document.getElementById("btnSubmitLogin")?.addEventListener("click", async () => {
      const email = document.getElementById("loginEmailInput").value.trim();
      const password = document.getElementById("loginPassInput").value;
      try {
        await postAuthLogin({ email, password });
        await this.refreshTenantAndAssets();
        authModal?.classList.add("hidden");
      } catch (err) {
        document.getElementById("authNotice").textContent = err.message;
      }
    });

    document.getElementById("btnSubmitRegister")?.addEventListener("click", async () => {
      try {
        await postAuthRegister({
          org_name: document.getElementById("regOrgInput").value.trim(),
          full_name: document.getElementById("regNameInput").value.trim(),
          email: document.getElementById("regEmailInput").value.trim(),
          password: document.getElementById("regPassInput").value,
        });
        await this.refreshTenantAndAssets();
        authModal?.classList.add("hidden");
      } catch (err) {
        document.getElementById("authNotice").textContent = err.message;
      }
    });

    document.getElementById("btnRotateApiKey")?.addEventListener("click", async () => {
      try {
        const res = await postRotateApiKey();
        document.getElementById("apiKeyResultBox").textContent = `API Key mới (chỉ hiện 1 lần): ${res.api_key}`;
      } catch (err) {
        document.getElementById("authNotice").textContent = err.message;
      }
    });

    document.getElementById("btnLogout")?.addEventListener("click", async () => {
      setAuthToken("");
      await this.refreshTenantAndAssets();
      authModal?.classList.add("hidden");
    });

    // Channel Settings Modal
    const chanModal = document.getElementById("channelModal");
    document.getElementById("closeChannelModalBtn")?.addEventListener("click", () => chanModal?.classList.add("hidden"));
    chanModal?.querySelector("[data-close-channel='true']")?.addEventListener("click", () => chanModal.classList.add("hidden"));
    document.getElementById("btnSaveChannels")?.addEventListener("click", async () => {
      if (!this.editingAssetId) return;
      if (!getAuthToken()) {
        chanModal?.classList.add("hidden");
        this._openAuthModal("Vui lòng đăng nhập để lưu cấu hình kênh cảnh báo.");
        return;
      }
      try {
        await patchAssetChannels(this.editingAssetId, {
          alert_threshold: Number(document.getElementById("chanThresholdInput").value || 0.21),
          alert_channels: {
            telegram_chat_id: document.getElementById("chanTelegramInput").value.trim(),
            webhook_url: document.getElementById("chanWebhookInput").value.trim(),
            email: document.getElementById("chanEmailInput").value.trim(),
          },
        });
        chanModal?.classList.add("hidden");
        await this.refreshTenantAndAssets();
      } catch (err) {
        alert(`Lỗi lưu kênh cảnh báo: ${err.message}`);
      }
    });
  }
}
