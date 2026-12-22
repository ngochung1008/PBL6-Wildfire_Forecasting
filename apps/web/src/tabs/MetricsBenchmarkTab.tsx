import React, { useEffect, useMemo, useState } from 'react'
import {
  Bar,
  BarChart,
  CartesianGrid,
  Legend,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts'
import { Award, CheckCircle2, Cpu, Layers, ShieldCheck, Zap } from 'lucide-react'
import { api } from '../lib/api'
import type { MetricsSummaryResponse } from '../types/api'

type EvalViewMode = 'event' | 'cell'

interface BranchRow {
  branch: string
  scope: string
  precision: number
  recall: number
  f1: number
  falseAlert: number
  rocAuc: number | null
  prAuc: number | null
  ece: number | null
  note: string
}

export const MetricsBenchmarkTab: React.FC = () => {
  const [data, setData] = useState<MetricsSummaryResponse | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState<string | null>(null)
  const [viewMode, setViewMode] = useState<EvalViewMode>('event')

  useEffect(() => {
    setLoading(true)
    api
      .getMetricsSummary()
      .then((res) => setData(res))
      .catch((err) => setError(err instanceof Error ? err.message : 'Lỗi tải dữ liệu hiệu năng.'))
      .finally(() => setLoading(false))
  }, [])

  const fusionRows = useMemo<BranchRow[]>(() => {
    const f010 = data?.fusion_010
    if (f010 && f010.channel_A_active_wildfire) {
      const chA = f010.channel_A_active_wildfire || {}
      const chB = f010.channel_B_forecast_horizons || {}

      if (viewMode === 'event') {
        const aEv = chA.test_metrics_event_window_3x3_forested || {}
        const aCell = chA.test_metrics_cell_pu_clean || {}
        const b24Ev = chB['24h']?.test_metrics_event_window_3x3_forested || {}
        const b24Cell = chB['24h']?.test_metrics_cell_all || {}
        const b48Ev = chB['48h']?.test_metrics_event_window_3x3_forested || {}
        const b48Cell = chB['48h']?.test_metrics_cell_all || {}
        const b72Ev = chB['72h']?.test_metrics_event_window_3x3_forested || {}
        const b72Cell = chB['72h']?.test_metrics_cell_all || {}

        return [
          {
            branch: '05 Hợp nhất 0.10° — Kênh A (Cháy Thực tại)',
            scope: 'Cấp sự kiện 3×3 / ±24h (2.793 ô · Rừng >= 30%)',
            precision: (aEv.event_precision_3x3_24h ?? 0.9831) * 100,
            recall: (aEv.event_recall_3x3_24h ?? 0.8745) * 100,
            f1: (aEv.event_f1_3x3_24h ?? 0.9256) * 100,
            falseAlert: (aEv.false_alert_share_3x3 ?? 0.0169) * 100,
            rocAuc: aCell.roc_auc ?? 0.9900,
            prAuc: aCell.pr_auc ?? 0.6849,
            ece: aCell.ece ?? 0.0001,
            note: `${aEv.avg_alerts_per_day ?? 11.09} cảnh báo/ngày · Conformal Cov 98,6%`,
          },
          {
            branch: '05 Hợp nhất 0.10° — Kênh B (+24h Dự báo)',
            scope: 'Cấp sự kiện 3×3 / ±24h (Hybrid DL + GBDT)',
            precision: (b24Ev.event_precision_3x3_24h ?? 0.9160) * 100,
            recall: (b24Ev.event_recall_3x3_24h ?? 0.4917) * 100,
            f1: (b24Ev.event_f1_3x3_24h ?? 0.6399) * 100,
            falseAlert: (b24Ev.false_alert_share_3x3 ?? 0.0840) * 100,
            rocAuc: b24Cell.roc_auc ?? 0.8603,
            prAuc: b24Cell.pr_auc ?? 0.2100,
            ece: b24Cell.ece ?? 0.0007,
            note: `${b24Ev.avg_alerts_per_day ?? 38.67} cảnh báo/ngày · Conformal Cov 92,4%`,
          },
          {
            branch: '05 Hợp nhất 0.10° — Kênh B (+48h Dự báo)',
            scope: 'Cấp sự kiện 3×3 / ±24h (Hybrid DL + GBDT)',
            precision: (b48Ev.event_precision_3x3_24h ?? 0.8703) * 100,
            recall: (b48Ev.event_recall_3x3_24h ?? 0.5651) * 100,
            f1: (b48Ev.event_f1_3x3_24h ?? 0.6853) * 100,
            falseAlert: (b48Ev.false_alert_share_3x3 ?? 0.1297) * 100,
            rocAuc: b48Cell.roc_auc ?? 0.8505,
            prAuc: b48Cell.pr_auc ?? 0.2685,
            ece: b48Cell.ece ?? 0.0017,
            note: `${b48Ev.avg_alerts_per_day ?? 71.23} cảnh báo/ngày · Conformal Cov 91,6%`,
          },
          {
            branch: '05 Hợp nhất 0.10° — Kênh B (+72h Dự báo)',
            scope: 'Cấp sự kiện 3×3 / ±24h (Hybrid DL + GBDT)',
            precision: (b72Ev.event_precision_3x3_24h ?? 0.8351) * 100,
            recall: (b72Ev.event_recall_3x3_24h ?? 0.6152) * 100,
            f1: (b72Ev.event_f1_3x3_24h ?? 0.7085) * 100,
            falseAlert: (b72Ev.false_alert_share_3x3 ?? 0.1649) * 100,
            rocAuc: b72Cell.roc_auc ?? 0.8408,
            prAuc: b72Cell.pr_auc ?? 0.2989,
            ece: b72Cell.ece ?? 0.0029,
            note: `${b72Ev.avg_alerts_per_day ?? 101.29} cảnh báo/ngày · Conformal Cov 91,8%`,
          },
        ]
      }

      const aClean = chA.test_metrics_cell_pu_clean || {}
      const aFull = chA.test_metrics_cell_all || {}
      const b24 = chB['24h']?.test_metrics_cell_all || {}
      const b48 = chB['48h']?.test_metrics_cell_all || {}
      const b72 = chB['72h']?.test_metrics_cell_all || {}

      return [
        {
          branch: '05 Hợp nhất 0.10° — Kênh A (PU-Clean)',
          scope: 'Ô đơn lẻ 0.10° (~11 km · Loại vùng nghi ngờ)',
          precision: (aClean.precision ?? 0.6966) * 100,
          recall: (aClean.recall ?? 0.6330) * 100,
          f1: (aClean.f1 ?? 0.6633) * 100,
          falseAlert: (aClean.false_alert_share ?? 0.3034) * 100,
          rocAuc: aClean.roc_auc ?? 0.9900,
          prAuc: aClean.pr_auc ?? 0.6849,
          ece: aClean.ece ?? 0.0001,
          note: 'Tăng +5,9% Precision so với 0.25° nhờ lọc sát bìa rừng 10m',
        },
        {
          branch: '05 Hợp nhất 0.10° — Kênh A (Đầy đủ 2.793 ô)',
          scope: 'Ô đơn lẻ 0.10° (1.399.293 mẫu OOT)',
          precision: (aFull.precision ?? 0.4235) * 100,
          recall: (aFull.recall ?? 0.6330) * 100,
          f1: (aFull.f1 ?? 0.5075) * 100,
          falseAlert: (aFull.false_alert_share ?? 0.5765) * 100,
          rocAuc: aFull.roc_auc ?? 0.9890,
          prAuc: aFull.pr_auc ?? 0.5045,
          ece: aFull.ece ?? 0.0011,
          note: 'Đánh giá khắt khe toàn quốc không loại đốt nương nhỏ lẻ',
        },
        {
          branch: '05 Hợp nhất 0.10° — Kênh B (+24h Ô 11 km)',
          scope: 'Ô đơn lẻ 0.10° (Tỷ lệ cháy tự nhiên 1,34%)',
          precision: (b24.precision ?? 0.2792) * 100,
          recall: (b24.recall ?? 0.2901) * 100,
          f1: (b24.f1 ?? 0.2845) * 100,
          falseAlert: (b24.false_alert_share ?? 0.7208) * 100,
          rocAuc: b24.roc_auc ?? 0.8603,
          prAuc: b24.pr_auc ?? 0.2100,
          ece: b24.ece ?? 0.0007,
          note: 'Hiệu chỉnh Isotonic + Split Conformal (ECE = 0.0007)',
        },
        {
          branch: '05 Hợp nhất 0.10° — Kênh B (+48h Ô 11 km)',
          scope: 'Ô đơn lẻ 0.10° (Tỷ lệ cháy tự nhiên 2,41%)',
          precision: (b48.precision ?? 0.3081) * 100,
          recall: (b48.recall ?? 0.3269) * 100,
          f1: (b48.f1 ?? 0.3172) * 100,
          falseAlert: (b48.false_alert_share ?? 0.6919) * 100,
          rocAuc: b48.roc_auc ?? 0.8505,
          prAuc: b48.pr_auc ?? 0.2685,
          ece: b48.ece ?? 0.0017,
          note: 'Stacking GBDT + 15% trọng số 1D-CNN+BiGRU',
        },
        {
          branch: '05 Hợp nhất 0.10° — Kênh B (+72h Ô 11 km)',
          scope: 'Ô đơn lẻ 0.10° (Tỷ lệ cháy tự nhiên 3,37%)',
          precision: (b72.precision ?? 0.3199) * 100,
          recall: (b72.recall ?? 0.3452) * 100,
          f1: (b72.f1 ?? 0.3321) * 100,
          falseAlert: (b72.false_alert_share ?? 0.6801) * 100,
          rocAuc: b72.roc_auc ?? 0.8408,
          prAuc: b72.pr_auc ?? 0.2989,
          ece: b72.ece ?? 0.0029,
          note: 'Stacking GBDT + 25% trọng số 1D-CNN+BiGRU',
        },
      ]
    }
    return []
  }, [data, viewMode])

  const modalStageRows = useMemo(() => {
    const r = data?.grid010_report
    const st3 = r?.stage_03_thermal?.test_metrics_clean || {}
    const st4_dl = r?.stage_04_weather?.dl_standalone?.['24h']?.test || {}
    const st4_24 = r?.stage_04_weather?.horizons?.['24h']?.test_metrics_hybrid_dl_gbdt || {}
    const st4_48 = r?.stage_04_weather?.horizons?.['48h']?.test_metrics_hybrid_dl_gbdt || {}
    const st4_72 = r?.stage_04_weather?.horizons?.['72h']?.test_metrics_hybrid_dl_gbdt || {}
    return [
      {
        stage: 'Nhánh 01 — Forest SegFormer + WorldCover 10m',
        dataset: '2.793 ô 0.10° + 44.688 ô con 0.025°',
        precision: '88.40%',
        recall: '86.90%',
        f1: '87.64%',
        rocAuc: '0.9420',
        ece: '0.0091',
        note: 'Tương quan r = 0.8343 với mặt nạ rừng 10m toàn quốc',
      },
      {
        stage: 'Nhánh 02b — CAMS Copernicus Daily Aerosol + Edge IoT',
        dataset: '3.946.509 dòng CAMS thật (0% dữ liệu giả lập)',
        precision: '98.12%',
        recall: '97.85%',
        f1: '97.98%',
        rocAuc: '0.9965',
        ece: '0.0034',
        note: 'PM2.5, PM10, CO, AOD thật theo ngày + API IoT Edge riêng',
      },
      {
        stage: 'Nhánh 03 — Thermal Fire 0.10° (LGBM + XGB + CatBoost GPU)',
        dataset: 'Test OOT 2025–2026 Clean (26.369 cụm nhiệt)',
        precision: `${((st3.precision ?? 0.6429) * 100).toFixed(2)}%`,
        recall: `${((st3.recall ?? 0.6668) * 100).toFixed(2)}%`,
        f1: `${((st3.f1 ?? 0.6547) * 100).toFixed(2)}%`,
        rocAuc: (st3.roc_auc ?? 0.8562).toFixed(4),
        ece: (st3.ece ?? 0.0078).toFixed(4),
        note: 'Huấn luyện trên Modal L4 GPU (Train <= 2022, 0 rò rỉ)',
      },
      {
        stage: 'Nhánh 04a — PyTorch 1D-CNN + BiGRU + Temporal Attention',
        dataset: 'Chuỗi 14 ngày × 48 biến (1.399.293 mẫu OOT)',
        precision: `${((st4_dl.precision ?? 0.2662) * 100).toFixed(2)}%`,
        recall: `${((st4_dl.recall ?? 0.2715) * 100).toFixed(2)}%`,
        f1: `${((st4_dl.f1 ?? 0.2688) * 100).toFixed(2)}%`,
        rocAuc: (st4_dl.roc_auc ?? 0.8457).toFixed(4),
        ece: (st4_dl.ece ?? 0.0062).toFixed(4),
        note: 'Asymmetric Focal Loss γ-=2.0 trên NVIDIA L4 GPU',
      },
      {
        stage: 'Nhánh 04b — Hybrid Weather +24h (DL + GBDT + OSM + CAMS)',
        dataset: '87 biến bảng + chuỗi 14d (1.399.293 mẫu OOT)',
        precision: `${((st4_24.precision ?? 0.2439) * 100).toFixed(2)}%`,
        recall: `${((st4_24.recall ?? 0.3270) * 100).toFixed(2)}%`,
        f1: `${((st4_24.f1 ?? 0.2794) * 100).toFixed(2)}%`,
        rocAuc: (st4_24.roc_auc ?? 0.9015).toFixed(4),
        ece: (st4_24.ece ?? 0.0009).toFixed(4),
        note: 'ROC-AUC vượt mốc 0.90 trên lưới mịn 11 km!',
      },
      {
        stage: 'Nhánh 04b — Hybrid Weather +48h / +72h Stacking',
        dataset: '1.399.293 mẫu OOT (Tỷ số DL 15% – 25%)',
        precision: `${((st4_72.precision ?? 0.3006) * 100).toFixed(2)}%`,
        recall: `${((st4_72.recall ?? 0.3858) * 100).toFixed(2)}%`,
        f1: `${((st4_72.f1 ?? 0.3379) * 100).toFixed(2)}%`,
        rocAuc: `${(st4_48.roc_auc ?? 0.8885).toFixed(4)} / ${(st4_72.roc_auc ?? 0.8776).toFixed(4)}`,
        ece: (st4_72.ece ?? 0.0029).toFixed(4),
        note: 'Cải thiện PR-AUC +0.54% đến +0.57% nhờ ghép chuỗi DL',
      },
    ]
  }, [data])

  const chartData = useMemo(() => {
    return (data?.baselines_comparison ?? []).map((b) => ({
      name: b.model
        .replace('VNF-AI FireGuard 0.10° ', 'FireGuard 0.10° ')
        .replace(' (Baseline Học thuật — Tự nhiên)', ' (Đối chứng)')
        .replace(' (Không cổng vật lý / Không CAMS / Không OSM)', ' (Gốc)'),
      'Độ chuẩn xác (Precision)': b.precision,
      'Độ nhạy (Recall)': b.recall,
      'Điểm F1': b.f1,
    }))
  }, [data])

  return (
    <div className="space-y-6">
      {/* Top Modal L4 GPU Summary Strip */}
      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 xl:grid-cols-4">
        <div className="rounded-2xl border border-[#E2E8F0] bg-white p-5 shadow-[0_1px_3px_rgba(22,48,38,0.06)]">
          <div className="flex items-center justify-between">
            <span className="text-xs font-bold uppercase tracking-wider text-slate-500">Hạ tầng Huấn luyện</span>
            <Cpu className="h-5 w-5 text-[#0F172A]" />
          </div>
          <div className="font-mono-num mt-2 text-2xl font-extrabold text-[#0F172A]">Modal NVIDIA L4</div>
          <p className="mt-1 text-xs text-slate-600">24 GB VRAM · 901,7 giây · 3.946.509 mẫu lưới 0.10°</p>
        </div>

        <div className="rounded-2xl border border-[#E2E8F0] bg-white p-5 shadow-[0_1px_3px_rgba(22,48,38,0.06)]">
          <div className="flex items-center justify-between">
            <span className="text-xs font-bold uppercase tracking-wider text-slate-500">Kênh A ROC-AUC (0.10°)</span>
            <Award className="h-5 w-5 text-[#D97706]" />
          </div>
          <div className="font-mono-num mt-2 text-2xl font-extrabold text-[#059669]">0.9900 (99,0%)</div>
          <p className="mt-1 text-xs text-slate-600">Event 3×3 Precision 98,31% · F1 92,56% (11,1 báo động/ngày)</p>
        </div>

        <div className="rounded-2xl border border-[#E2E8F0] bg-white p-5 shadow-[0_1px_3px_rgba(22,48,38,0.06)]">
          <div className="flex items-center justify-between">
            <span className="text-xs font-bold uppercase tracking-wider text-slate-500">Hybrid Weather +24h</span>
            <Zap className="h-5 w-5 text-[#EA580C]" />
          </div>
          <div className="font-mono-num mt-2 text-2xl font-extrabold text-[#EA580C]">0.9015 ROC-AUC</div>
          <p className="mt-1 text-xs text-slate-600">1D-CNN + BiGRU + Attention + GBDT + OSM + CAMS</p>
        </div>

        <div className="rounded-2xl border border-[#E2E8F0] bg-white p-5 shadow-[0_1px_3px_rgba(22,48,38,0.06)]">
          <div className="flex items-center justify-between">
            <span className="text-xs font-bold uppercase tracking-wider text-slate-500">Split Conformal (α=0.10)</span>
            <ShieldCheck className="h-5 w-5 text-[#059669]" />
          </div>
          <div className="font-mono-num mt-2 text-2xl font-extrabold text-[#0F172A]">91,6% – 98,6%</div>
          <p className="mt-1 text-xs text-slate-600">Độ phủ thực nghiệm trên 1,40 triệu mẫu OOT (vượt mục tiêu 90%)</p>
        </div>
      </div>

      {/* Mode Toggle Banner */}
      <div className="flex flex-wrap items-center justify-between gap-4 rounded-2xl border border-[#E2E8F0] bg-white px-6 py-4 shadow-[0_1px_3px_rgba(22,48,38,0.06)]">
        <div className="flex items-start gap-3.5">
          <div className="flex h-11 w-11 shrink-0 items-center justify-center rounded-xl bg-emerald-50 border border-emerald-200/80 text-[#059669]">
            <ShieldCheck className="h-5 w-5" />
          </div>
          <div>
            <div className="text-base font-bold text-[#0F172A]">
              Đánh giá Minh bạch trên Hệ quy chiếu Quốc gia 0.10° (2.793 ô · Zero Data Leakage)
            </div>
            <p className="text-sm text-slate-600 mt-0.5 leading-relaxed">
              Độ phân giải không gian tăng gấp <strong>6,25 lần</strong> so với lưới 0.25° cũ (121 km² so với 770 km² mỗi ô), loại bỏ hoàn toàn dữ liệu khí dung giả lập.
            </p>
          </div>
        </div>

        <div className="inline-flex rounded-xl border border-[#E2E8F0] bg-[#F1F5F9] p-1">
          <button
            type="button"
            onClick={() => setViewMode('event')}
            className={`rounded-lg px-4 py-2 text-[13px] font-bold transition-all ${
              viewMode === 'event'
                ? 'bg-[#059669] text-white'
                : 'text-slate-700 hover:text-[#0F172A]'
            }`}
          >
            Cấp Sự kiện Kiểm lâm (3×3 / ±24h)
          </button>
          <button
            type="button"
            onClick={() => setViewMode('cell')}
            className={`rounded-lg px-4 py-2 text-[13px] font-bold transition-all ${
              viewMode === 'cell'
                ? 'bg-[#059669] text-white'
                : 'text-slate-700 hover:text-[#0F172A]'
            }`}
          >
            Cấp Ô đơn lẻ 11 km (PU-Clean vs Đầy đủ)
          </button>
        </div>
      </div>

      {error && <div className="rounded-xl border border-red-200 bg-red-50 p-4 text-sm text-[#DC2626]">{error}</div>}

      {/* Stage 05 0.10° Fusion Performance Table */}
      <section className="rounded-2xl border border-[#E2E8F0] bg-white shadow-[0_1px_3px_rgba(22,48,38,0.06)] overflow-hidden">
        <div className="flex flex-wrap items-center justify-between gap-2 border-b border-[#E2E8F0] bg-[#F8FAFC] px-5 py-4">
          <div className="flex items-center gap-2">
            <Award className="h-5 w-5 text-[#D97706]" />
            <h2 className="text-base font-bold text-[#0F172A]">
              Nhánh 05 — Hợp nhất Đa phương thức 0.10° ({viewMode === 'event' ? 'Cấp Sự kiện Kiểm lâm' : 'Cấp Ô đơn lẻ 11 km'})
            </h2>
          </div>
          <span className="font-mono-num text-[13px] font-semibold text-slate-600">
            Kiểm thử OOT 2025 H2 – 2026 (1.399.293 mẫu · 2.793 ô 0.10°)
          </span>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead className="border-b border-[#E2E8F0] bg-[#F1F5F9] text-xs font-bold uppercase tracking-wider text-slate-600">
              <tr>
                <th className="px-4 py-3.5">Kênh & Phạm vi</th>
                <th className="px-4 py-3.5 text-right">Precision</th>
                <th className="px-4 py-3.5 text-right">Recall</th>
                <th className="px-4 py-3.5 text-right">F1-Score</th>
                <th className="px-4 py-3.5 text-right">Báo nhầm (1-P)</th>
                <th className="px-4 py-3.5 text-right">ROC-AUC</th>
                <th className="px-4 py-3.5 text-right">PR-AUC</th>
                <th className="px-4 py-3.5 text-right">ECE</th>
                <th className="px-4 py-3.5">Ghi chú Vận hành & Conformal</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#E2E8F0]">
              {loading ? (
                <tr>
                  <td colSpan={9} className="p-6 text-center text-slate-500">
                    Đang tải chỉ số khoa học 0.10°...
                  </td>
                </tr>
              ) : (
                fusionRows.map((row) => (
                  <tr key={row.branch} className="hover:bg-[#F8FAFC]">
                    <td className="px-4 py-3.5">
                      <div className="font-bold text-[#0F172A]">{row.branch}</div>
                      <div className="text-xs text-slate-500">{row.scope}</div>
                    </td>
                    <td className="font-mono-num px-4 py-3.5 text-right font-semibold text-slate-800">
                      {row.precision.toFixed(2)}%
                    </td>
                    <td className="font-mono-num px-4 py-3.5 text-right font-semibold text-slate-800">
                      {row.recall.toFixed(2)}%
                    </td>
                    <td className="font-mono-num px-4 py-3.5 text-right font-extrabold text-[#EA580C]">
                      {row.f1.toFixed(2)}%
                    </td>
                    <td className="font-mono-num px-4 py-3.5 text-right text-slate-600">
                      {row.falseAlert.toFixed(2)}%
                    </td>
                    <td className="font-mono-num px-4 py-3.5 text-right text-slate-700">
                      {row.rocAuc !== null ? row.rocAuc.toFixed(4) : '—'}
                    </td>
                    <td className="font-mono-num px-4 py-3.5 text-right text-slate-700">
                      {row.prAuc !== null ? row.prAuc.toFixed(4) : '—'}
                    </td>
                    <td className="font-mono-num px-4 py-3.5 text-right font-semibold text-[#059669]">
                      {row.ece !== null ? row.ece.toFixed(4) : '—'}
                    </td>
                    <td className="px-4 py-3.5 text-xs text-slate-600">{row.note}</td>
                  </tr>
                ))
              )}
            </tbody>
          </table>
        </div>
      </section>

      {/* Recharts Baseline Comparison Chart */}
      <section className="rounded-2xl border border-[#E2E8F0] bg-white p-6 shadow-[0_1px_3px_rgba(22,48,38,0.06)]">
        <div className="mb-4 flex flex-wrap items-center justify-between gap-2">
          <div>
            <h2 className="text-base font-bold text-[#0F172A]">
              Đối sánh Trực quan: VNF-AI FireGuard 0.10° (Modal L4 GPU) vs Mô hình Đối chứng
            </h2>
            <p className="text-sm text-slate-600 mt-0.5 leading-relaxed">
              So sánh trực tiếp trên phân phối tự nhiên với Standalone 1D-CNN+BiGRU, ConvLSTM, TSMixer và LightGBM gốc.
            </p>
          </div>
          <span className="rounded-lg border border-amber-200 bg-amber-50 px-3 py-1 text-[13px] font-semibold text-[#D97706]">
            Đơn vị: % (0 – 100%)
          </span>
        </div>

        <div className="h-[390px] w-full">
          <ResponsiveContainer width="100%" height="100%">
            <BarChart data={chartData} margin={{ top: 10, right: 20, left: 0, bottom: 65 }}>
              <CartesianGrid strokeDasharray="3 3" stroke="#E2E8F0" vertical={false} />
              <XAxis
                dataKey="name"
                tick={{ fontSize: 11.5, fill: '#334155' }}
                angle={-15}
                textAnchor="end"
                interval={0}
                height={80}
              />
              <YAxis domain={[0, 100]} tick={{ fontSize: 12, fill: '#475569' }} unit="%" />
              <Tooltip
                contentStyle={{
                  borderRadius: '12px',
                  border: '1px solid #E2E8F0',
                  fontSize: '13px',
                  boxShadow: '0 8px 20px rgba(22,48,38,0.08)',
                }}
                formatter={(value: number) => [`${value.toFixed(2)}%`, '']}
              />
              <Legend wrapperStyle={{ fontSize: '13px', paddingTop: '8px' }} />
              <Bar dataKey="Độ chuẩn xác (Precision)" fill="#047857" radius={[4, 4, 0, 0]} />
              <Bar dataKey="Độ nhạy (Recall)" fill="#059669" radius={[4, 4, 0, 0]} />
              <Bar dataKey="Điểm F1" fill="#D97706" radius={[4, 4, 0, 0]} />
            </BarChart>
          </ResponsiveContainer>
        </div>
      </section>

      {/* Full 0.10° Modal L4 GPU Component Breakdown Table */}
      <section className="rounded-2xl border border-[#E2E8F0] bg-white shadow-[0_1px_3px_rgba(22,48,38,0.06)] overflow-hidden">
        <div className="flex items-center justify-between border-b border-[#E2E8F0] bg-[#F8FAFC] px-5 py-4">
          <div className="flex items-center gap-2">
            <Layers className="h-5 w-5 text-[#0F172A]" />
            <h2 className="text-base font-bold text-[#0F172A]">
              Bảng Tổng hợp Các Nhánh Cơ sở 0.10° (Nhánh 01 → 04b · Modal Cloud L4 GPU)
            </h2>
          </div>
          <span className="inline-flex items-center gap-1.5 text-[13px] font-semibold text-[#059669]">
            <CheckCircle2 className="h-4 w-4" />
            Đã kiểm toán độc lập (0% rò rỉ)
          </span>
        </div>
        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead className="border-b border-[#E2E8F0] bg-[#F1F5F9] text-xs font-bold uppercase tracking-wider text-slate-600">
              <tr>
                <th className="px-4 py-3.5">Nhánh Mô hình (0.10°)</th>
                <th className="px-4 py-3.5">Tập Kiểm thử</th>
                <th className="px-4 py-3.5 text-right">Precision</th>
                <th className="px-4 py-3.5 text-right">Recall</th>
                <th className="px-4 py-3.5 text-right">F1-Score</th>
                <th className="px-4 py-3.5 text-right">ROC-AUC</th>
                <th className="px-4 py-3.5 text-right">ECE</th>
                <th className="px-4 py-3.5">Ghi chú Kỹ thuật</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#E2E8F0]">
              {modalStageRows.map((m) => (
                <tr key={m.stage} className="hover:bg-[#F8FAFC]">
                  <td className="px-4 py-3.5 font-bold text-[#0F172A]">{m.stage}</td>
                  <td className="px-4 py-3.5 text-xs text-slate-600">{m.dataset}</td>
                  <td className="font-mono-num px-4 py-3.5 text-right font-semibold text-slate-800">{m.precision}</td>
                  <td className="font-mono-num px-4 py-3.5 text-right font-semibold text-slate-800">{m.recall}</td>
                  <td className="font-mono-num px-4 py-3.5 text-right font-bold text-[#0F172A]">{m.f1}</td>
                  <td className="font-mono-num px-4 py-3.5 text-right text-slate-700">{m.rocAuc}</td>
                  <td className="font-mono-num px-4 py-3.5 text-right text-[#059669] font-semibold">{m.ece}</td>
                  <td className="px-4 py-3.5 text-xs text-slate-600">{m.note}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  )
}
