// src/frontend/assets/js/charts.js
// Vẽ biểu đồ TreeSHAP Top 4 yếu tố tác động và chuỗi khí tượng 14 ngày trên Light Theme Chart.js 4.

let shapChartInstance = null;
let weatherChartInstance = null;

function truncateLabel(text, maxLen = 28) {
  if (!text || text.length <= maxLen) return text || "";
  return `${text.slice(0, maxLen - 1)}…`;
}

const LIGHT_TOOLTIP = {
  backgroundColor: "#ffffff",
  titleColor: "#0f172a",
  bodyColor: "#334155",
  borderColor: "#cbd5e1",
  borderWidth: 1,
};

/**
 * Vẽ biểu đồ thanh ngang đóng góp xác suất (SHAP log-odds) của Top 4 đặc trưng.
 */
export function renderShapChart(canvasEl, drivers) {
  if (!canvasEl || typeof Chart === "undefined") return;
  if (shapChartInstance) {
    shapChartInstance.destroy();
    shapChartInstance = null;
  }

  const ordered = [...(drivers || [])].reverse();
  const labels = ordered.map((d) => truncateLabel(d.label_vi || d.feature, 26));
  const values = ordered.map((d) => Number(d.shap_contribution || 0));
  const colors = values.map((v) => (v >= 0 ? "rgba(220, 38, 38, 0.84)" : "rgba(5, 150, 105, 0.84)"));

  shapChartInstance = new Chart(canvasEl.getContext("2d"), {
    type: "bar",
    data: {
      labels,
      datasets: [
        {
          label: "Đóng góp SHAP (log-odds)",
          data: values,
          backgroundColor: colors,
          borderRadius: 4,
          barThickness: 18,
        },
      ],
    },
    options: {
      indexAxis: "y",
      responsive: true,
      maintainAspectRatio: false,
      plugins: {
        legend: { display: false },
        tooltip: {
          ...LIGHT_TOOLTIP,
          callbacks: {
            title: (items) => ordered[items[0].dataIndex]?.label_vi || "",
            label: (ctx) => {
              const drv = ordered[ctx.dataIndex];
              const rawStr = drv.raw_value !== null && drv.raw_value !== undefined ? drv.raw_value : "NaN";
              return ` SHAP: ${drv.shap_contribution >= 0 ? "+" : ""}${drv.shap_contribution.toFixed(4)} | Giá trị: ${rawStr}`;
            },
          },
        },
      },
      scales: {
        x: {
          grid: { color: "rgba(15, 23, 42, 0.08)" },
          ticks: { color: "#475569", font: { size: 10 } },
        },
        y: {
          grid: { display: false },
          ticks: { color: "#0f172a", font: { size: 10.5 } },
        },
      },
    },
  });
}

/**
 * Vẽ chuỗi 14 ngày gần nhất gồm Độ ẩm min (%), FFMC và Nhiệt độ tối đa 7d (°C).
 */
export function renderWeatherChart(canvasEl, history14d) {
  if (!canvasEl || typeof Chart === "undefined") return;
  if (weatherChartInstance) {
    weatherChartInstance.destroy();
    weatherChartInstance = null;
  }

  const pts = history14d || [];
  const labels = pts.map((p) => (p.date ? p.date.slice(5) : ""));

  weatherChartInstance = new Chart(canvasEl.getContext("2d"), {
    type: "line",
    data: {
      labels,
      datasets: [
        {
          label: "RH min (%)",
          data: pts.map((p) => p.rh_min),
          borderColor: "#0284c7",
          backgroundColor: "rgba(2, 132, 199, 0.12)",
          borderWidth: 2,
          pointRadius: 2.2,
          tension: 0.25,
          yAxisID: "y",
        },
        {
          label: "FFMC",
          data: pts.map((p) => p.ffmc),
          borderColor: "#d97706",
          borderWidth: 2,
          pointRadius: 2.2,
          tension: 0.25,
          yAxisID: "y",
        },
        {
          label: "Tmax 7d (°C)",
          data: pts.map((p) => p.t2m_max_7d),
          borderColor: "#dc2626",
          borderDash: [4, 3],
          borderWidth: 1.8,
          pointRadius: 2.2,
          tension: 0.25,
          yAxisID: "y1",
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: "index", intersect: false },
      plugins: {
        legend: {
          labels: { color: "#1e293b", boxWidth: 12, font: { size: 10.5 } },
        },
        tooltip: {
          ...LIGHT_TOOLTIP,
          callbacks: {
            afterBody: (items) => {
              const p = pts[items[0].dataIndex];
              if (!p) return "";
              const rain = p.rain_3d != null ? `${p.rain_3d.toFixed(1)} mm` : "NaN";
              const vpd = p.vpd_mean != null ? `${p.vpd_mean.toFixed(2)} kPa` : "NaN";
              return `Mưa 3d: ${rain} • VPD: ${vpd}`;
            },
          },
        },
      },
      scales: {
        x: {
          grid: { color: "rgba(15, 23, 42, 0.06)" },
          ticks: { color: "#475569", font: { size: 10 }, maxRotation: 0 },
        },
        y: {
          type: "linear",
          position: "left",
          min: 0,
          max: 105,
          grid: { color: "rgba(15, 23, 42, 0.08)" },
          ticks: { color: "#475569", font: { size: 10 } },
        },
        y1: {
          type: "linear",
          position: "right",
          grid: { drawOnChartArea: false },
          ticks: { color: "#dc2626", font: { size: 10 } },
        },
      },
    },
  });
}
