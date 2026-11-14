// src/frontend/assets/js/api.js
// Lớp giao tiếp REST API hỗ trợ cả lịch sử 2021-2025 và chế độ Live Open-Meteo ngày mai.

const dailyCache = new Map();
const cellCache = new Map();
let auditCache = null;
let healthCache = null;

async function fetchJson(url, options = {}) {
  const response = await fetch(url, options);
  const payload = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = payload.detail || `HTTP ${response.status}`;
    throw new Error(detail);
  }
  return payload;
}

function buildQueryParams(dateStr, live) {
  const params = new URLSearchParams();
  if (dateStr) params.set("date", dateStr);
  if (live) params.set("live", "true");
  const qs = params.toString();
  return qs ? `?${qs}` : "";
}

/**
 * Lấy dự báo toàn quốc 460 ô lưới từ `GET /api/v1/forecast/daily`.
 */
export async function fetchDailyForecast(dateStr = "", live = false) {
  const key = live ? "__LIVE__" : (dateStr || "__LATEST__");
  if (dailyCache.has(key)) {
    return dailyCache.get(key);
  }
  const data = await fetchJson(`/api/v1/forecast/daily${buildQueryParams(dateStr, live)}`);
  dailyCache.set(key, data);
  if (data.issue_date && !live) {
    dailyCache.set(data.issue_date, data);
  }
  return data;
}

/**
 * Lấy diễn biến 14 ngày & giải thích TreeSHAP Top 4 từ `GET /api/v1/forecast/cell/{grid_id}`.
 */
export async function fetchCellDetail(gridId, dateStr = "", live = false) {
  const scope = live ? "__LIVE__" : (dateStr || "__LATEST__");
  const key = `${scope}::${gridId}`;
  if (cellCache.has(key)) {
    return cellCache.get(key);
  }
  const data = await fetchJson(
    `/api/v1/forecast/cell/${encodeURIComponent(gridId)}${buildQueryParams(dateStr, live)}`
  );
  cellCache.set(key, data);
  return data;
}

/**
 * Phân tích giao cắt tài sản GeoJSON với bản đồ nguy cơ & vùng đệm 30km qua `POST /api/v1/assets/intersect`.
 */
export async function postAssetIntersect({ geojson, date = null, assetName = "Tài sản khách hàng", live = false }) {
  return fetchJson("/api/v1/assets/intersect", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      geojson,
      date: date || null,
      asset_name: assetName,
      live: Boolean(live),
    }),
  });
}

/**
 * Lấy báo cáo kiểm toán mô hình & ngưỡng vận hành từ `GET /api/v1/system/audit`.
 */
export async function fetchSystemAudit() {
  if (auditCache) return auditCache;
  auditCache = await fetchJson("/api/v1/system/audit");
  return auditCache;
}

/**
 * Lấy trạng thái xác thực SHA-256 và dải ngày dữ liệu từ `GET /api/v1/system/health`.
 */
export async function fetchSystemHealth() {
  if (healthCache) return healthCache;
  healthCache = await fetchJson("/api/v1/system/health");
  return healthCache;
}
