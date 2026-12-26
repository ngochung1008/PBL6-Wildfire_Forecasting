import React from 'react'
import { Calendar, History, Radio, RefreshCw } from 'lucide-react'
import { formatUtcBadgeTime } from '../lib/api'
import type { ForecastHorizon, TabId } from '../types/api'

interface HeaderProps {
  activeTab: TabId
  selectedDate: string
  minDate: string
  maxDate: string
  onDateChange: (date: string) => void
  isLiveMode: boolean
  onLiveModeChange: (live: boolean) => void
  lastUpdatedUtc?: string | null
  horizon: ForecastHorizon
  onHorizonChange: (horizon: ForecastHorizon) => void
  loading: boolean
  onRefresh: () => void
  /** Chỉ vẽ dải điều khiển (ngày/chế độ/tầm dự báo), tiêu đề đã có ở thanh đầu trang chung. */
  controlsOnly?: boolean
}

// Header cũ chỉ dùng cho các trang v3 (lưu trữ) và trang xác minh; trang v4 có thanh trên riêng trong App.tsx
const TAB_TITLES: Partial<Record<TabId, { title: string; subtitle: string }>> = {
  'tactical-map': {
    title: 'Bản đồ Tác chiến Cháy rừng Toàn quốc (0.10°)',
    subtitle:
      'Giám sát Kênh A & Dự báo Lai (1D-CNN+BiGRU + GBDT + Conformal) trên 2.793 ô 0.10° (~11 km) & soi lưới con 0.025° (~2.7 km)',
  },
  'topk-watchlist': {
    title: 'Điều phối Top-K & Danh sách Theo dõi Riêng (2.793 ô)',
    subtitle: 'Phân bổ tuần tra kiểm lâm theo xếp hạng rủi ro 0.10°, độ tin cậy Conformal & khí dung CAMS',
  },
  'smoke-verify': {
    title: 'Xác thực AI Khói — Camera & Flycam Hiện trường',
    subtitle: 'Kiểm chứng cột khói & lõi lửa bằng tổ hợp YOLO11s + ConvNeXt-Small (Nhánh 02a)',
  },
  'multi-verify': {
    title: 'Xác minh Đa nguồn — Ảnh/Webcam + Vệ tinh + Khí dung + Dự báo v5.0 + NWP',
    subtitle: 'Mỗi nguồn chạy độc lập, ghi rõ nguồn thiếu dữ liệu; ≥2 nguồn phát hiện độc lập mới kết luận xác nhận cháy',
  },
  'real-fires': {
    title: 'Đối chứng Thực địa — Các Vụ Cháy Rừng Lớn Việt Nam (2023–2026)',
    subtitle: 'Kiểm chứng hồi cứu độc lập trên sự kiện báo chí/VQG và đa giác vệ tinh GFA ánh xạ lên lưới 0.10°',
  },
  metrics: {
    title: 'Hiệu năng Khoa học Lưới 0.10° & Đối chứng Modal NVIDIA L4 GPU',
    subtitle: 'Báo cáo minh bạch trên 1.399.293 mẫu OOT — Hybrid Temporal DL + GBDT + Split Conformal (0.10° vs 0.25°)',
  },
  glossary: {
    title: 'Giải thích Thông số, Công thức & Quy chuẩn Vận hành',
    subtitle: 'Từ điển tra cứu chỉ số đánh giá AI, vật lý khí tượng rừng, khí dung CAMS và bất định Split Conformal',
  },
}

const HORIZON_OPTIONS: Array<{ id: ForecastHorizon; label: string }> = [
  { id: 'active', label: 'Thực tại (Kênh A)' },
  { id: '24h', label: '+24 giờ' },
  { id: '48h', label: '+48 giờ' },
  { id: '72h', label: '+72 giờ' },
]

export const Header: React.FC<HeaderProps> = ({
  activeTab,
  selectedDate,
  minDate,
  maxDate,
  onDateChange,
  isLiveMode,
  onLiveModeChange,
  lastUpdatedUtc,
  horizon,
  onHorizonChange,
  loading,
  onRefresh,
  controlsOnly = false,
}) => {
  const meta = TAB_TITLES[activeTab] ?? { title: '', subtitle: '' }
  const showForecastControls = activeTab === 'tactical-map' || activeTab === 'topk-watchlist'
  // Tab v4 có bộ chọn ngày as-of và tầm dự báo riêng; ẩn bộ chọn ngày/chế độ của v3 để tránh nhầm khi demo.
  const usesV3Controls = !activeTab.startsWith('v4-') && activeTab !== 'multi-verify' && activeTab !== 'smoke-verify'

  return (
    <header className={controlsOnly ? 'shrink-0 border-b border-[#EEF0F3] bg-white' : 'sticky top-0 z-20 border-b border-[#E2E8F0] bg-white/95 shadow-[0_1px_3px_rgba(22,48,38,0.05)] backdrop-blur-md'}>
      <div className={controlsOnly ? 'flex flex-wrap items-center justify-end gap-3 px-4 py-1.5 [&_button]:py-1 [&_div.rounded-xl]:py-0.5' : 'flex flex-wrap items-center justify-between gap-4 px-7 py-4'}>
        {!controlsOnly && <div className="min-w-0">
          <div className="flex flex-wrap items-center gap-2.5">
            <h1 className="truncate text-2xl font-bold tracking-tight text-[#0F172A]">
              {meta.title}
            </h1>
            {isLiveMode && (
              <span className="inline-flex items-center gap-1.5 rounded-full border border-emerald-300 bg-emerald-50 px-3 py-0.5 text-xs font-extrabold text-[#059669]">
                <span className="relative flex h-2 w-2">
                  <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-emerald-500 opacity-75" />
                  <span className="relative inline-flex h-2 w-2 rounded-full bg-emerald-600" />
                </span>
                <span>TRỰC TUYẾN · {formatUtcBadgeTime(lastUpdatedUtc)}</span>
              </span>
            )}
          </div>
          <p className="truncate text-sm text-slate-600 mt-0.5 leading-relaxed">{meta.subtitle}</p>
        </div>}

        {usesV3Controls && (
        <div className="flex flex-wrap items-center gap-2.5">
          {controlsOnly && isLiveMode && (
            <span className="rounded-full bg-emerald-50 px-2.5 py-0.5 text-[11px] font-bold text-[#059669] ring-1 ring-emerald-200">
              TRỰC TUYẾN · {formatUtcBadgeTime(lastUpdatedUtc)}
            </span>
          )}
          {/* Mode Switcher: Historical (2023-2026) vs Live Real-Time */}
          <div className="inline-flex items-center rounded-xl border border-[#E2E8F0] bg-[#F1F5F9] p-1">
            <button
              type="button"
              onClick={() => onLiveModeChange(false)}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-[13px] font-semibold transition-all ${
                !isLiveMode
                  ? 'bg-[#0B3D2E] text-white shadow-sm'
                  : 'text-slate-700 hover:text-[#0F172A]'
              }`}
            >
              <History className="h-3.5 w-3.5" />
              <span>Dữ liệu lịch sử (2023–2026)</span>
            </button>
            <button
              type="button"
              onClick={() => onLiveModeChange(true)}
              className={`inline-flex items-center gap-1.5 rounded-lg px-3 py-1.5 text-[13px] font-semibold transition-all ${
                isLiveMode
                  ? 'bg-[#0B3D2E] text-white shadow-sm'
                  : 'text-slate-700 hover:text-[#059669]'
              }`}
            >
              <Radio className={`h-3.5 w-3.5 ${isLiveMode ? 'animate-pulse' : ''}`} />
              <span>Trực tuyến (LIVE)</span>
            </button>
          </div>

          {showForecastControls && (
            <div className="inline-flex items-center rounded-xl border border-[#E2E8F0] bg-[#F1F5F9] p-1">
              {HORIZON_OPTIONS.map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  onClick={() => onHorizonChange(opt.id)}
                  className={`rounded-lg px-3 py-1.5 text-[13px] font-semibold transition-all ${
                    horizon === opt.id
                      ? 'bg-[#0B3D2E] text-white shadow-sm'
                      : 'text-slate-700 hover:text-[#0F172A]'
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          )}

          {!isLiveMode ? (
            <div className="flex items-center gap-2 rounded-xl border border-[#E2E8F0] bg-white px-3.5 py-1.5">
              <Calendar className="h-4 w-4 text-[#047857]" />
              <span className="text-[13px] font-medium text-slate-600">Ngày bản tin:</span>
              <input
                type="date"
                value={selectedDate}
                min={minDate}
                max={maxDate}
                onChange={(e) => {
                  if (e.target.value) onDateChange(e.target.value)
                }}
                className="font-mono-num bg-transparent text-[13px] font-semibold text-[#0F172A] outline-none cursor-pointer"
              />
            </div>
          ) : (
            <div className="flex items-center gap-2 rounded-xl border border-emerald-200 bg-emerald-50/70 px-3.5 py-1.5 text-[13px] font-semibold text-[#059669]">
              <Calendar className="h-4 w-4" />
              <span className="font-mono-num">Hôm nay ({selectedDate}) · TTL 30p</span>
            </div>
          )}

          <button
            type="button"
            onClick={onRefresh}
            disabled={loading}
            title="Tải lại dữ liệu từ máy chủ"
            className="inline-flex items-center gap-2 rounded-xl border border-[#E2E8F0] bg-white px-3.5 py-1.5 text-[13px] font-semibold text-[#0F172A] hover:bg-[#F1F5F9] disabled:opacity-50"
          >
            <RefreshCw className={`h-4 w-4 ${loading ? 'animate-spin text-[#EA580C]' : ''}`} />
            <span>Làm mới</span>
          </button>
        </div>
        )}
      </div>
    </header>
  )
}
