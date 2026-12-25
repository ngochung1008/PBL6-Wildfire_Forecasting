import React from 'react'
import { Calendar, RefreshCw } from 'lucide-react'
import type { ForecastHorizon, TabId } from '../types/api'

interface HeaderProps {
  activeTab: TabId
  selectedDate: string
  minDate: string
  maxDate: string
  onDateChange: (date: string) => void
  horizon: ForecastHorizon
  onHorizonChange: (horizon: ForecastHorizon) => void
  loading: boolean
  onRefresh: () => void
}

const TAB_TITLES: Record<TabId, { title: string; subtitle: string }> = {
  'x5s-forecast': {
    title: 'Dự báo Cháy rừng X5s — Lưới 0,1°',
    subtitle: 'Mô hình mới nhất: 6 LightGBM + 9 CNN + 3 GNN, xác suất cháy 24/48/72 giờ cho 2.793 ô đất liền',
  },
  'tactical-map': {
    title: 'Bản đồ Tác chiến Cháy rừng Toàn quốc',
    subtitle: 'Giám sát thực tại Kênh A & Dự báo sớm Kênh B trên 460 ô lưới 0.25° Việt Nam',
  },
  'topk-watchlist': {
    title: 'Điều phối Top-K & Danh sách Theo dõi Riêng',
    subtitle: 'Phân bổ ngân sách tuần tra kiểm lâm theo xếp hạng rủi ro hằng ngày & ghim Vườn Quốc gia',
  },
  'smoke-verify': {
    title: 'Xác thực AI Khói — Camera & Flycam Hiện trường',
    subtitle: 'Kiểm chứng cột khói & lõi lửa bằng tổ hợp YOLO11s + ConvNeXt-Small (Nhánh 02a)',
  },
  'real-fires': {
    title: 'Đối chứng Thực địa — 52 Vụ Cháy Rừng Việt Nam (2023–2026)',
    subtitle: 'Kiểm chứng hồi cứu độc lập trên sự kiện báo chí/VQG và đa giác vệ tinh GFA >= 150 ha',
  },
  metrics: {
    title: 'Hiệu năng Khoa học & Đối sánh Thực nghiệm',
    subtitle: 'Báo cáo minh bạch 6 nhánh AI Production — Cấp ô đơn lẻ vs Cấp sự kiện Kiểm lâm 3×3 / ±24h',
  },
  glossary: {
    title: 'Giải thích Thông số, Công thức & Quy chuẩn Vận hành',
    subtitle: 'Từ điển tra cứu chỉ số đánh giá AI, vật lý khí tượng rừng và quy trình phễu 4 cấp cảnh báo',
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
  horizon,
  onHorizonChange,
  loading,
  onRefresh,
}) => {
  const meta = TAB_TITLES[activeTab]
  const showForecastControls = activeTab === 'tactical-map' || activeTab === 'topk-watchlist'

  return (
    <header className="sticky top-0 z-20 border-b border-[#E2E6DF] bg-white/95 shadow-[0_1px_3px_rgba(22,48,38,0.05)] backdrop-blur-md">
      <div className="flex flex-wrap items-center justify-between gap-4 px-7 py-4">
        <div className="min-w-0">
          <h1 className="truncate text-2xl font-bold tracking-tight text-[#163026]">
            {meta.title}
          </h1>
          <p className="truncate text-sm text-slate-600 mt-0.5 leading-relaxed">{meta.subtitle}</p>
        </div>

        <div className="flex flex-wrap items-center gap-3">
          {showForecastControls && (
            <div className="inline-flex items-center rounded-xl border border-[#E2E6DF] bg-[#F5F6F2] p-1">
              {HORIZON_OPTIONS.map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  onClick={() => onHorizonChange(opt.id)}
                  className={`rounded-lg px-3 py-1.5 text-[13px] font-semibold transition-all ${
                    horizon === opt.id
                      ? 'bg-[#163026] text-white shadow-xs'
                      : 'text-slate-700 hover:text-[#163026]'
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          )}

          <div className="flex items-center gap-2 rounded-xl border border-[#E2E6DF] bg-white px-3.5 py-1.5">
            <Calendar className="h-4 w-4 text-[#1E3F32]" />
            <span className="text-[13px] font-medium text-slate-600">Ngày bản tin:</span>
            <input
              type="date"
              value={selectedDate}
              min={minDate}
              max={maxDate}
              onChange={(e) => {
                if (e.target.value) onDateChange(e.target.value)
              }}
              className="font-mono-num bg-transparent text-[13px] font-semibold text-[#163026] outline-none cursor-pointer"
            />
          </div>

          <button
            type="button"
            onClick={onRefresh}
            disabled={loading}
            title="Tải lại dữ liệu từ máy chủ"
            className="inline-flex items-center gap-2 rounded-xl border border-[#E2E6DF] bg-white px-3.5 py-1.5 text-[13px] font-semibold text-[#163026] hover:bg-[#F5F6F2] disabled:opacity-50"
          >
            <RefreshCw className={`h-4 w-4 ${loading ? 'animate-spin text-[#EA580C]' : ''}`} />
            <span>Làm mới</span>
          </button>
        </div>
      </div>
    </header>
  )
}
