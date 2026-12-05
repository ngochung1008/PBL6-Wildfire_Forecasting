// apps/web/assets/js/api.js
// Lớp giao tiếp HTTP với Backend FastAPI Production (/api/v1/*)

const API_BASE = "/api/v1";

async function requestJson(url, options = {}) {
  const response = await fetch(url, {
    headers: { "Content-Type": "application/json", ...(options.headers || {}) },
    ...options,
  });
  if (!response.ok) {
    let errMsg = `HTTP ${response.status}`;
    try {
      const errBody = await response.json();
      if (errBody.detail) errMsg = errBody.detail;
    } catch (_) {
      // ignore parse errors
    }
    throw new Error(errMsg);
  }
  return response.json();
}

export async function fetchSystemHealth() {
  return requestJson(`${API_BASE}/system/health`);
}

export async function fetchSystemAudit() {
  return requestJson(`${API_BASE}/system/audit`);
}

export async function fetchDailyForecast(date = null, live = false) {
  const params = new URLSearchParams();
  if (date) params.set("date", date);
  if (live) params.set("live", "true");
  const qs = params.toString();
  return requestJson(`${API_BASE}/forecast/daily${qs ? `?${qs}` : ""}`);
}

export async function fetchCellDetail(gridId, date = null, live = false) {
  const params = new URLSearchParams();
  if (date) params.set("date", date);
  if (live) params.set("live", "true");
  const qs = params.toString();
  return requestJson(`${API_BASE}/forecast/cell/${encodeURIComponent(gridId)}${qs ? `?${qs}` : ""}`);
}

export async function fetchBacktestEvents() {
  return requestJson(`${API_BASE}/forecast/backtest-events`);
}

export async function postSmokeDetectSample(sampleId = "forest_smoke_plume") {
  const params = new URLSearchParams({ sample_id: sampleId });
  return requestJson(`${API_BASE}/smoke/detect?${params.toString()}`, {
    method: "POST",
  });
}

export async function postSmokeDetectFile(file) {
  const formData = new FormData();
  formData.append("file", file);
  const response = await fetch(`${API_BASE}/smoke/detect`, {
    method: "POST",
    body: formData,
  });
  if (!response.ok) {
    let errMsg = `HTTP ${response.status}`;
    try {
      const errBody = await response.json();
      if (errBody.detail) errMsg = errBody.detail;
    } catch (_) {
      // ignore
    }
    throw new Error(errMsg);
  }
  return response.json();
}

export async function postAssetIntersect(payload, date = null, live = false) {
  const params = new URLSearchParams();
  if (date) params.set("date", date);
  if (live) params.set("live", "true");
  const qs = params.toString();
  return requestJson(`${API_BASE}/assets/intersect${qs ? `?${qs}` : ""}`, {
    method: "POST",
    body: JSON.stringify({ ...payload, live }),
  });
}

export async function fetchNrtFireStatus() {
  return requestJson(`${API_BASE}/realtime/fire-status`);
}

export async function postSimulateNrtFire() {
  return requestJson(`${API_BASE}/realtime/simulate-fire`, {
    method: "POST",
  });
}

export async function fetchSaasAlertConfig() {
  return requestJson(`${API_BASE}/alerts/config`);
}

export async function postSaasAlertConfig(payload) {
  return requestJson(`${API_BASE}/alerts/config`, {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export async function postTestEmailAlert() {
  return requestJson(`${API_BASE}/alerts/test-email`, {
    method: "POST",
  });
}
