// apps/web/assets/js/charts.js
// Biểu đồ Xu hướng Đa chân trời (Hiện tại -> 24h -> 48h -> 72h) & Chuỗi Khí tượng 14 Ngày (Chart.js 4.4)

let horizonChartInstance = null;
let weatherChartInstance = null;

export function renderHorizonTrendChart(canvasId, cell) {
  const ctx = document.getElementById(canvasId);
  if (!ctx || !cell) return;

  if (horizonChartInstance) {
    horizonChartInstance.destroy();
    horizonChartInstance = null;
  }

  const pActive = Number(((cell.active_fire_prob ?? 0) * 100).toFixed(1));
  const p24 = Number(((cell.forecast_risk_24h ?? cell.probability ?? 0) * 100).toFixed(1));
  const p48 = Number(((cell.forecast_risk_48h ?? p24 / 100) * 100).toFixed(1));
  const p72 = Number(((cell.forecast_risk_72h ?? p48 / 100) * 100).toFixed(1));

  const labels = ["Thực tại (Kênh A)", "Dự báo +24h", "Dự báo +48h", "Dự báo +72h"];
  const values = [pActive, p24, p48, p72];

  horizonChartInstance = new Chart(ctx, {
    type: "line",
    data: {
      labels,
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
          label: "Ngưỡng WARNING (68%)",
          data: [68, 68, 68, 68],
          borderColor: "rgba(220, 38, 38, 0.55)",
          borderWidth: 1.2,
          borderDash: [4, 4],
          pointRadius: 0,
          fill: false,
        },
        {
          label: "Ngưỡng WATCH (42%)",
          data: [42, 42, 42, 42],
          borderColor: "rgba(217, 119, 6, 0.55)",
          borderWidth: 1.2,
          borderDash: [3, 3],
          pointRadius: 0,
          fill: false,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: "index", intersect: false },
      plugins: {
        legend: {
          position: "top",
          labels: { boxWidth: 10, font: { size: 10 } },
        },
        tooltip: {
          callbacks: {
            label: (context) => `${context.dataset.label}: ${context.parsed.y}%`,
          },
        },
      },
      scales: {
        x: {
          ticks: { font: { size: 10, weight: "600" } },
          grid: { display: false },
        },
        y: {
          min: 0,
          max: 100,
          ticks: {
            font: { size: 10 },
            callback: (val) => `${val}%`,
          },
        },
      },
    },
  });
}

export function renderWeatherHistoryChart(canvasId, history14d) {
  const ctx = document.getElementById(canvasId);
  if (!ctx) return;

  if (weatherChartInstance) {
    weatherChartInstance.destroy();
    weatherChartInstance = null;
  }

  const labels = (history14d || []).map((p) => p.date.slice(5)); // MM-DD
  const ffmcData = (history14d || []).map((p) => p.ffmc);
  const rhMinData = (history14d || []).map((p) => p.rh_min);
  const rain3dData = (history14d || []).map((p) => p.rain_3d);

  weatherChartInstance = new Chart(ctx, {
    type: "bar",
    data: {
      labels,
      datasets: [
        {
          type: "line",
          label: "FFMC (Nhiên liệu khô)",
          data: ffmcData,
          borderColor: "#dc2626",
          backgroundColor: "rgba(220, 38, 38, 0.12)",
          borderWidth: 2,
          tension: 0.25,
          yAxisID: "yLeft",
          pointRadius: 2.5,
        },
        {
          type: "line",
          label: "Độ ẩm RH_min (%)",
          data: rhMinData,
          borderColor: "#0284c7",
          backgroundColor: "rgba(2, 132, 199, 0.1)",
          borderWidth: 2,
          borderDash: [4, 3],
          tension: 0.25,
          yAxisID: "yLeft",
          pointRadius: 2,
        },
        {
          type: "bar",
          label: "Mưa 3 ngày (mm)",
          data: rain3dData,
          backgroundColor: "rgba(5, 150, 105, 0.35)",
          borderColor: "#059669",
          borderWidth: 1,
          yAxisID: "yRight",
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: "index", intersect: false },
      plugins: {
        legend: {
          position: "top",
          labels: { boxWidth: 10, font: { size: 10 } },
        },
      },
      scales: {
        x: {
          ticks: { font: { size: 10 } },
          grid: { display: false },
        },
        yLeft: {
          type: "linear",
          position: "left",
          min: 0,
          max: 100,
          title: { display: true, text: "FFMC / RH (%)", font: { size: 10 } },
          ticks: { font: { size: 9 } },
        },
        yRight: {
          type: "linear",
          position: "right",
          min: 0,
          grid: { drawOnChartArea: false },
          title: { display: true, text: "Mưa (mm)", font: { size: 10 } },
          ticks: { font: { size: 9 } },
        },
      },
    },
  });
}
