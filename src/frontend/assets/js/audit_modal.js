// src/frontend/assets/js/audit_modal.js
// Hiển thị Modal Báo cáo Kiểm toán AI & Dữ liệu từ GET /api/v1/system/audit và GET /api/v1/system/health.

function pct(val) {
  return val == null ? "--" : `${(Number(val) * 100).toFixed(2)}%`;
}

function escapeHtml(text) {
  return String(text ?? "").replace(/[&<>"']/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", "\"": "&quot;", "'": "&#39;" }[ch]));
}

export function renderAuditModalContent(containerEl, audit, health) {
  if (!containerEl || !audit) return;

  const models = audit.models_telemetry || {};
  const modelRows = ["lgbm", "hybrid_ensemble", "st_cnn_bilstm"]
    .filter((k) => models[k])
    .map((key) => {
      const m = models[key];
      const pt = m.test_metrics || {};
      const sp = m.test_spatial_metrics || {};
      const activeTag = key === audit.active_model ? `<span class="tag-b2b">ACTIVE API</span>` : "";
      return `
        <tr>
          <td><b>${escapeHtml(key)}</b> ${activeTag}</td>
          <td class="mono">${pct(pt.roc_auc)}</td>
          <td class="mono">${pct(pt.pr_auc)}</td>
          <td class="mono">${pct(pt.f1_pos)}</td>
          <td class="mono" style="color:#0284c7"><b>${pct(sp.spatial_roc_auc)}</b></td>
          <td class="mono">${pct(sp.spatial_pr_auc)}</td>
          <td class="mono"><b>${pct(sp.spatial_f1)}</b></td>
        </tr>
      `;
    })
    .join("");

  const thrRows = ["safety_high_recall", "max_f1", "high_specificity"]
    .map((k) => {
      const p = audit.thresholds?.[k] || {};
      const s = audit.spatial_thresholds?.[k] || {};
      return `
        <tr>
          <td>${escapeHtml(p.label || k)}</td>
          <td class="mono">${p.threshold != null ? Number(p.threshold).toFixed(6) : "--"}</td>
          <td class="mono">${s.threshold != null ? Number(s.threshold).toFixed(6) : "--"}</td>
        </tr>
      `;
    })
    .join("");

  const da = audit.data_audit || {};
  const fc = audit.feature_contract || {};
  const platt = audit.platt_calibration || {};
  const verifiedCount = (health?.artifacts || []).filter((a) => a.verified).length;
  const totalArtifacts = (health?.artifacts || []).length;

  containerEl.innerHTML = `
    <section class="kpi-grid" style="grid-template-columns: repeat(4, 1fr);">
      <div class="kpi-card kpi-auc"><div class="kpi-lbl">Xác thực SHA-256</div><div class="kpi-val mono">${verifiedCount}/${totalArtifacts}</div><div class="kpi-sub">${health?.model_verified ? "Tất cả artifact hợp lệ" : "Cảnh báo chữ ký"}</div></div>
      <div class="kpi-card kpi-buffer"><div class="kpi-lbl">Hợp đồng đặc trưng</div><div class="kpi-val mono">${fc.lightgbm_feature_count || 51}</div><div class="kpi-sub">${fc.static_feature_count || 41} tĩnh + ${fc.dynamic_feature_count || 10} động học</div></div>
      <div class="kpi-card kpi-high"><div class="kpi-lbl">Độ trễ vệ tinh chuẩn</div><div class="kpi-val mono">${fc.satellite_observation_lag_days ?? 2}d</div><div class="kpi-sub">Zero Future Leakage</div></div>
      <div class="kpi-card"><div class="kpi-lbl">Hiệu chuẩn Platt</div><div class="kpi-val mono" style="font-size:14px">a=${Number(platt.a || 1).toFixed(3)}, b=${Number(platt.b || 0).toFixed(3)}</div><div class="kpi-sub">Khớp tập Val 2024</div></div>
    </section>

    <section class="card-section">
      <div class="section-head">
        <h2>Đánh giá Out-of-Time trên tập Test 2025 (Điểm đơn lẻ vs Không gian r=1 ~30km)</h2>
        <span class="badge-subtle">Dự báo: ${escapeHtml(audit.target_type)}</span>
      </div>
      <table class="audit-table">
        <thead>
          <tr><th>Mô hình</th><th>ROC-AUC</th><th>PR-AUC</th><th>F1*</th><th>Sp.ROC-AUC</th><th>Sp.PR-AUC</th><th>Sp.F1 (r=1)</th></tr>
        </thead>
        <tbody>${modelRows}</tbody>
      </table>
    </section>

    <section class="card-section">
      <div class="section-head"><h2>3 Ngưỡng Vận hành Hiệu chuẩn trên Validation 2024</h2></div>
      <table class="audit-table">
        <thead><tr><th>Chế độ tác chiến</th><th>Ngưỡng Điểm đơn (Point)</th><th>Ngưỡng Vùng đệm 30km (Spatial)</th></tr></thead>
        <tbody>${thrRows}</tbody>
      </table>
    </section>

    <section class="card-section">
      <div class="section-head"><h2>Kiểm toán Tập dữ liệu Lịch sử (2021–2025)</h2></div>
      <div style="font-size:12px; color:#334155; display:grid; grid-template-columns:repeat(2,1fr); gap:6px;">
        <div>• Tổng quan sát panel: <b class="mono">${Number(da.total_rows || 0).toLocaleString()}</b> dòng (${da.n_cells || 460} ô × ${da.n_days || 1794} ngày)</div>
        <div>• Mất cân bằng nhãn dương: <b class="mono">${da.positive_rate_pct || 0}%</b> (tỷ lệ 1 : ${da.imbalance_neg_per_pos || "--"})</div>
        <div>• Khuyết nhãn vệ tinh (&lt;2 vệ tinh): <b class="mono">${Number(da.unlabeled_missing_satellite_rows || 0).toLocaleString()}</b> dòng</div>
        <div>• Cảnh báo Test 2025: <b class="mono">fire_prev_30d</b> khuyết <b class="mono">31.51%</b> (2025-08..11)</div>
      </div>
    </section>
  `;
}

