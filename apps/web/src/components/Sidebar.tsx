import React from 'react'
import {
  Activity,
  BarChart3,
  BookOpen,
  Camera,
  Flame,
  History,
  ListChecks,
  Map as MapIcon,
  ShieldCheck,
  Sparkles,
} from 'lucide-react'
import type { SystemHealthResponse, TabId } from '../types/api'

interface SidebarProps {
  activeTab: TabId
  onSelectTab: (tab: TabId) => void
  health: SystemHealthResponse | null
  watchlistCount: number
  x5sCells?: number | null
}

const NAV_ITEMS: Array<{
  id: TabId
  label: string
  subtitle: string
  icon: React.ComponentType<{ className?: string }>
}> = [
  {
    id: 'x5s-forecast',
    label: 'Dự báo X5s (0,1°)',
    subtitle: 'Mô hình mới · 2.793 ô · 24–72h',
    icon: Sparkles,
  },
  {
    id: 'tactical-map',
    label: 'Bản đồ Tác chiến',
    subtitle: 'Hệ thống cũ · 460 ô 0,25°',
    icon: MapIcon,
  },
  {
    id: 'topk-watchlist',
    label: 'Điều phối Top-K & Watchlist',
    subtitle: 'Ngân sách tuần tra kiểm lâm',
    icon: ListChecks,
  },
  {
    id: 'smoke-verify',
    label: 'Xác thực AI Khói',
    subtitle: 'Camera & Flycam hiện trường',
    icon: Camera,
  },
  {
    id: 'real-fires',
    label: 'Đối chứng Thực địa',
    subtitle: '52 vụ cháy rừng 2023–2026',
    icon: History,
  },
  {
    id: 'metrics',
    label: 'Hiệu năng & Đối sánh',
    subtitle: '6 nhánh AI & Đối chứng',
    icon: BarChart3,
  },
  {
    id: 'glossary',
    label: 'Giải thích Thông số',
    subtitle: 'Từ điển công thức & SOP',
    icon: BookOpen,
  },
]

export const Sidebar: React.FC<SidebarProps> = ({
  activeTab,
  onSelectTab,
  health,
  watchlistCount,
  x5sCells,
}) => {
  const isHealthy = health?.status === 'healthy'
  const gridCount = health?.n_cells ?? 460

  return (
    <aside className="fixed inset-y-0 left-0 z-30 flex w-[272px] flex-col border-r border-[#12261E] bg-gradient-to-b from-[#163026] to-[#1E3F32] text-[#F4F7F5] shadow-lg">
      {/* Brand Header */}
      <div className="flex items-center gap-3.5 border-b border-white/10 px-5 py-4.5">
        <div className="flex h-11 w-11 shrink-0 items-center justify-center rounded-xl bg-gradient-to-br from-[#D97706] to-[#EA580C] text-white shadow-md shadow-black/20 ring-1 ring-amber-300/30">
          <Flame className="h-5 w-5" />
        </div>
        <div className="min-w-0">
          <div className="truncate text-base font-bold tracking-tight text-[#F4F7F5]">
            VNF-AI FireGuard
          </div>
          <p className="truncate text-[13px] font-medium text-[#B8CEC4]">
            Giám sát Cháy rừng Quốc gia
          </p>
        </div>
      </div>

      {/* Live API Status Pill */}
      <div className="px-4 pt-4 pb-2">
        <div
          className={`flex items-center justify-between rounded-xl border px-3.5 py-2.5 text-[13px] ${
            isHealthy
              ? 'border-emerald-300/25 bg-emerald-950/45 text-emerald-100'
              : 'border-amber-300/25 bg-amber-950/45 text-amber-100'
          }`}
        >
          <div className="flex items-center gap-2.5 min-w-0">
            <span className="relative flex h-2.5 w-2.5 shrink-0">
              <span
                className={`absolute inline-flex h-full w-full animate-ping rounded-full opacity-75 ${
                  isHealthy ? 'bg-emerald-400' : 'bg-amber-400'
                }`}
              />
              <span
                className={`relative inline-flex h-2.5 w-2.5 rounded-full ${
                  isHealthy ? 'bg-emerald-400' : 'bg-amber-400'
                }`}
              />
            </span>
            <div className="min-w-0">
              <div className="font-semibold leading-snug text-[#F4F7F5]">
                {isHealthy ? 'Hệ thống Trực tuyến' : 'Đang kết nối máy chủ...'}
              </div>
              <div className="font-mono-num text-[13px] text-emerald-200/90">
                {x5sCells ? `X5s ${x5sCells.toLocaleString('vi-VN')} ô · cũ ${gridCount} ô` : `${gridCount} Ô lưới Hoạt động`}
              </div>
            </div>
          </div>
          <Activity className="h-4 w-4 shrink-0 text-emerald-300" />
        </div>
      </div>

      {/* 6 Independent Navigation Tabs */}
      <nav className="flex-1 space-y-1.5 overflow-y-auto px-3 py-3">
        <div className="px-2.5 pb-1 text-xs font-bold uppercase tracking-wider text-[#8FB0A2]">
          Phân hệ Điều hành
        </div>
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon
          const active = activeTab === item.id
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => onSelectTab(item.id)}
              className={`group relative flex w-full items-center gap-3 rounded-xl px-3 py-2.5 text-left transition-all duration-150 ${
                active
                  ? 'bg-white/12 text-[#F4F7F5] ring-1 ring-[#D97706]/50 shadow-sm'
                  : 'text-[#CFE0D8] hover:bg-white/8 hover:text-white'
              }`}
            >
              {active && (
                <span className="absolute left-0 top-2 bottom-2 w-1 rounded-r-full bg-gradient-to-b from-[#D97706] to-[#EA580C]" />
              )}
              <div
                className={`flex h-9 w-9 shrink-0 items-center justify-center rounded-lg transition-all ${
                  active
                    ? 'bg-gradient-to-br from-[#D97706] to-[#EA580C] text-white shadow-sm'
                    : 'bg-white/10 text-[#B8CEC4] group-hover:bg-white/15 group-hover:text-amber-200'
                }`}
              >
                <Icon className="h-4 w-4" />
              </div>
              <div className="min-w-0 flex-1">
                <div className="flex items-center justify-between gap-1.5">
                  <span className="truncate text-sm font-semibold leading-snug">
                    {item.label}
                  </span>
                  {item.id === 'topk-watchlist' && watchlistCount > 0 && (
                    <span className="font-mono-num rounded-full bg-[#EA580C] px-2 py-0.5 text-xs font-bold text-white">
                      {watchlistCount}
                    </span>
                  )}
                </div>
                <div
                  className={`truncate text-[12.5px] leading-snug mt-0.5 ${
                    active ? 'text-amber-200/90' : 'text-[#9DB9AD] group-hover:text-[#CFE0D8]'
                  }`}
                >
                  {item.subtitle}
                </div>
              </div>
            </button>
          )
        })}
      </nav>

      {/* Footer Verification Badge */}
      <div className="border-t border-white/10 p-4">
        <div className="rounded-xl border border-white/10 bg-black/15 px-3.5 py-3">
          <div className="flex items-center gap-2 text-[13px] font-bold text-emerald-200">
            <ShieldCheck className="h-4 w-4 text-emerald-300 shrink-0" />
            <span className="truncate">Dữ liệu Thực tế v2</span>
          </div>
          <p className="mt-1 text-[12.5px] leading-relaxed text-[#B8CEC4]">
            100% vệ tinh & khí tượng thật. Xác thực SHA-256 trên 6 nhánh mô hình.
          </p>
        </div>
      </div>
    </aside>
  )
}
