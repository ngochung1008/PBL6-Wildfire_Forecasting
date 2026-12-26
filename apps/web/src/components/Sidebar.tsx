import React from 'react'
import {
  BookOpen,
  Camera,
  CalendarRange,
  ClipboardCheck,
  EyeOff,
  Flame,
  Gauge,
  Layers,
  LayoutDashboard,
  Map as MapIcon,
  MapPinned,
  PanelLeftClose,
  PanelLeftOpen,
  Scale,
  Search,
  ShieldCheck,
  Table2,
  TriangleAlert,
  X,
} from 'lucide-react'
import type { TabId } from '../types/api'

type Item = { id: TabId; label: string; icon: React.ComponentType<{ className?: string }> }

/** Phiên bản mô hình. v3 không còn là mục riêng ở thanh bên: trang nào có bản v3 cùng chức năng thì chọn ở thanh đầu trang. */
export type ModelVersion = 'v4' | 'v3'

/** Trang v4 → trang v3 cùng chủ đề (cùng chức năng, mô hình cũ). */
export const V3_EQUIVALENT: Partial<Record<TabId, TabId>> = {
  'v4-overview': 'topk-watchlist',
  'v4-forecast': 'tactical-map',
  'v4-verify': 'metrics',
  'v4-hindcast': 'real-fires',
}

export const VERSION_INFO: Record<ModelVersion, { label: string; desc: string }> = {
  v4: { label: 'v5.0', desc: 'Mô hình hiện hành: dự báo 1–7 ngày, lưới 0,1° · 0,05° · 1 km, hiệu chỉnh xác suất' },
  v3: { label: 'v3', desc: 'Mô hình cũ (lưu trữ): Multi-Modal Fusion 0,1°, Kênh A + 24/48/72 giờ, Conformal' },
}

/** Nhãn phiên bản: bản v4-API lấy số phát hành thật từ /api/v4/status (models/v4/meta.json), mặc định nhãn đóng gói sẵn. */
export const versionLabel = (v: ModelVersion, release?: string | null) => (v === 'v4' && release ? release : VERSION_INFO[v].label)

const GROUPS: Array<{ title: string; items: Item[] }> = [
  {
    title: 'Cảnh báo cháy rừng',
    items: [
      { id: 'v4-overview', label: 'Tổng quan hôm nay', icon: LayoutDashboard },
      { id: 'v4-forecast', label: 'Dự báo 7 ngày', icon: CalendarRange },
      { id: 'v4-hotspots', label: 'Điểm nhiệt vệ tinh', icon: Flame },
      { id: 'v4-provinces', label: 'Theo tỉnh', icon: Table2 },
    ],
  },
  {
    title: 'Hai lựa chọn mô hình',
    items: [
      { id: 'v4-compare', label: 'Bản đồ đối chiếu 79 ngày', icon: MapIcon },
      { id: 'v4-shared2', label: 'Đối chiếu shared2 & Kết hợp', icon: Layers },
    ],
  },
  {
    title: 'Kiểm định',
    items: [
      { id: 'v4-evaluation', label: 'Đánh giá mô hình', icon: ClipboardCheck },
      { id: 'v4-evalmap', label: 'Bản đồ đánh giá', icon: MapPinned },
      { id: 'v4-kiemlam', label: 'So với Kiểm lâm', icon: Scale },
      { id: 'v4-verify', label: 'Kiểm chứng số liệu', icon: Gauge },
      { id: 'v4-hindcast', label: 'Che dữ liệu (hindcast)', icon: EyeOff },
      { id: 'v4-lookup', label: 'Tra cứu vụ cháy', icon: Search },
      { id: 'v4-limits', label: 'Giới hạn của mô hình', icon: TriangleAlert },
    ],
  },
  {
    title: 'Xác minh hiện trường',
    items: [
      { id: 'multi-verify', label: 'Xác minh đa nguồn', icon: ShieldCheck },
      { id: 'smoke-verify', label: 'Nhận diện khói (ảnh)', icon: Camera },
    ],
  },
  {
    title: 'Tham khảo',
    items: [{ id: 'glossary', label: 'Giải thích thông số', icon: BookOpen }],
  },
]

/** Phụ đề hiển thị dưới tiêu đề trang. */
export const TAB_SUBTITLES: Partial<Record<TabId, string>> = {
  'v4-overview': 'Bức tranh nguy cơ cháy rừng toàn quốc cho ngày mai và 7 ngày tới',
  'v4-forecast': 'Bản đồ dự báo từng ngày, lưới 0,1° / 0,05° và điểm ảnh 1 km',
  'v4-compare': 'Xem v5U, X5s và v5.0 + NWP trên cùng ngày, cạnh ô cháy thật',
  'v4-shared2': 'Bảng so shared2 với v5.0 + NWP, và vì sao không gộp hai mô hình',
  'v4-hotspots': 'Điểm cháy vệ tinh NASA VIIRS/MODIS 12–72 giờ qua',
  'v4-provinces': '34 tỉnh × 7 ngày: số ô cảnh báo và cấp Nesterov (Kiểm lâm mô phỏng)',
  'v4-kiemlam': 'Cùng diện tích cảnh báo: mô hình bắt được bao nhiêu ô điểm nhiệt so với Kiểm lâm mô phỏng (Nesterov)',
  'v4-verify': 'Bắt ô điểm nhiệt rừng theo cỡ đám cháy, F1, PR-AUC theo tầm dự báo',
  'v4-hindcast': 'Che dữ liệu tương lai, dự báo lại một ngày đã qua (mô hình lõi, không NWP) và đối chiếu điểm nhiệt rừng VIIRS',
  'v4-lookup': 'Một vụ cháy (hay một nơi + ngày bất kỳ): mô hình đã nói gì 1–3 ngày trước, vệ tinh thấy gì, có tin báo không',
  'v4-evaluation': 'Bằng chứng cho hội đồng: kiến trúc, PR/ROC/hiệu chuẩn, so với Kiểm lâm mô phỏng, vì sao giữ v5.0, chấm có dung sai',
  'v4-evalmap': 'Ngày thật trong test: cảnh báo VNFire, điểm nhiệt VIIRS và vụ báo chí trên cùng bản đồ, kéo ngưỡng để thấy đánh đổi',
  'v4-limits': 'Mô hình yếu ở đâu: vụ cháy báo chí, miền Bắc, cháy mới bùng — và v5.0 đã sửa được gì',
  'multi-verify': 'Ảnh/webcam + vệ tinh + khí dung + dự báo: ≥ 2 nguồn độc lập mới kết luận',
  'smoke-verify': 'Nhận diện cột khói và lõi lửa trong ảnh camera/flycam',
  glossary: 'Từ điển chỉ số đánh giá, vật lý khí tượng rừng và quy chuẩn vận hành',
  'tactical-map': 'Mô hình v3: Kênh A thực tại + 24/48/72 giờ trên 2.793 ô 0,1°',
  'topk-watchlist': 'Mô hình v3: xếp hạng ô rủi ro, độ tin cậy Conformal, danh sách theo dõi riêng',
  metrics: 'Mô hình v3: hiệu năng trên 1.399.293 mẫu ngoài thời gian huấn luyện',
  'real-fires': 'Mô hình v3: đối chứng hồi cứu với các vụ cháy rừng lớn 2023–2026',
}

const V3_LABELS: Partial<Record<TabId, string>> = {
  'tactical-map': 'Bản đồ tác chiến',
  'topk-watchlist': 'Điều phối Top-K & theo dõi',
  metrics: 'Hiệu năng mô hình',
  'real-fires': 'Đối chứng thực địa',
}

export function tabLabel(id: TabId): string {
  for (const g of GROUPS) for (const it of g.items) if (it.id === id) return it.label
  return V3_LABELS[id] ?? ''
}

export const Sidebar: React.FC<{
  activeTab: TabId
  onSelectTab: (tab: TabId) => void
  version: ModelVersion
  release?: string | null
  /** Thu gọn còn cột biểu tượng 64 px (màn hình rộng). */
  collapsed: boolean
  onToggleCollapsed: () => void
  /** Điện thoại: thanh bên là ngăn kéo phủ lên trang. */
  mobileOpen: boolean
  onCloseMobile: () => void
}> = ({ activeTab, onSelectTab, version, release, collapsed, onToggleCollapsed, mobileOpen, onCloseMobile }) => {
  // Trên điện thoại luôn hiện đủ chữ (ngăn kéo rộng 260 px); thu gọn chỉ áp dụng từ md trở lên.
  const mini = collapsed && !mobileOpen
  return (
    <>
      {mobileOpen && <div className="fixed inset-0 z-[1090] bg-[#1F2937]/40 md:hidden" onClick={onCloseMobile} aria-hidden />}
      <aside
        className={`fixed inset-y-0 left-0 z-[1100] flex w-[260px] shrink-0 flex-col border-r border-[#EEF0F3] bg-white transition-[transform,width] duration-200 md:static md:z-auto md:translate-x-0 ${
          mobileOpen ? 'translate-x-0 shadow-2xl' : '-translate-x-full'
        } ${collapsed ? 'md:w-16' : 'md:w-60'}`}
        aria-label="Điều hướng"
      >
        <div className={`flex h-16 shrink-0 items-center gap-2.5 ${mini ? 'md:justify-center md:px-0' : ''} px-4`}>
          <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-[#FF6B35] shadow-[0_6px_14px_-6px_rgba(255,107,53,0.8)]">
            <Flame className="h-5 w-5 text-white" />
          </div>
          <div className={`min-w-0 leading-tight ${mini ? 'md:hidden' : ''}`}>
            <div className="text-[16px] font-extrabold tracking-tight text-[#0B3D2E]">VNFire</div>
            <div className="truncate text-[10.5px] text-[#6B7280]">Cảnh báo cháy rừng Việt Nam</div>
          </div>
          <button type="button" onClick={onCloseMobile} className="ml-auto rounded-lg p-1.5 text-[#6B7280] hover:bg-[#F3F4F6] md:hidden" aria-label="Đóng menu">
            <X className="h-5 w-5" />
          </button>
        </div>
        <nav className="scroll-slim min-h-0 flex-1 overflow-y-auto px-2.5 py-1">
          {GROUPS.map((g) => (
            <div key={g.title} className="mb-3">
              <div className={`px-2.5 pb-1 text-[10px] font-semibold uppercase tracking-[0.12em] text-[#9CA3AF] ${mini ? 'md:hidden' : ''}`}>{g.title}</div>
              {mini && <div className="mx-auto mb-1 hidden h-px w-6 bg-[#EEF0F3] md:block" />}
              {g.items.map((it) => {
                const Icon = it.icon
                const active = it.id === activeTab
                return (
                  <button
                    key={it.id}
                    type="button"
                    onClick={() => {
                      onSelectTab(it.id)
                      onCloseMobile()
                    }}
                    title={mini ? it.label : undefined}
                    aria-current={active ? 'page' : undefined}
                    className={`group relative flex w-full items-center gap-2.5 rounded-xl py-[7px] text-left text-[13px] transition-colors ${
                      mini ? 'md:justify-center md:px-0' : ''
                    } px-2.5 ${
                      active ? 'bg-[#ECF5F1] font-semibold text-[#0B3D2E]' : 'text-[#4B5563] hover:bg-[#F6F7F9] hover:text-[#1F2937]'
                    }`}
                  >
                    {active && <span className="absolute -left-2.5 top-1.5 bottom-1.5 w-[3px] rounded-r-full bg-[#0B3D2E]" />}
                    <Icon className={`h-[18px] w-[18px] shrink-0 ${active ? 'text-[#FF6B35]' : 'text-[#9CA3AF] group-hover:text-[#4B5563]'}`} />
                    <span className={`leading-tight ${mini ? 'md:hidden' : ''}`}>{it.label}</span>
                    {version === 'v3' && V3_EQUIVALENT[it.id] && (
                      <span
                        title="Trang này có bản xem lại của mô hình v3 (lưu trữ, không phải mô hình đang dùng)"
                        className={`ml-auto shrink-0 rounded-md px-1 text-[9px] font-bold leading-4 ${mini ? 'md:hidden' : ''} ${
                          active ? 'bg-white text-[#0B3D2E]' : 'bg-[#F3F4F6] text-[#9CA3AF]'
                        }`}
                      >
                        v3
                      </span>
                    )}
                  </button>
                )
              })}
            </div>
          ))}
        </nav>
        <div className={`m-2.5 shrink-0 rounded-2xl bg-[#F6F7F9] px-3 py-2 text-[10.5px] leading-snug text-[#6B7280] ${mini ? 'md:hidden' : ''}`}>
          <div className="flex items-center gap-1.5 font-semibold text-[#0B3D2E]">
            <span className="relative flex h-2 w-2">
              <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-[#10B981] opacity-60 motion-reduce:hidden" />
              <span className="relative inline-flex h-2 w-2 rounded-full bg-[#10B981]" />
            </span>
            Đang dùng mô hình {versionLabel(version, release)}
          </div>
          Bản tin 18:30 hằng ngày (giờ VN)
        </div>
        <button
          type="button"
          onClick={onToggleCollapsed}
          className="mx-2.5 mb-2.5 hidden shrink-0 items-center justify-center gap-2 rounded-xl py-1.5 text-[12px] font-medium text-[#6B7280] hover:bg-[#F6F7F9] md:flex"
          title={collapsed ? 'Mở rộng thanh bên' : 'Thu gọn thanh bên'}
          aria-label={collapsed ? 'Mở rộng thanh bên' : 'Thu gọn thanh bên'}
        >
          {collapsed ? <PanelLeftOpen className="h-4 w-4" /> : <><PanelLeftClose className="h-4 w-4" /> Thu gọn</>}
        </button>
      </aside>
    </>
  )
}
