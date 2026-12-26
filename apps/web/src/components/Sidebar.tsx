import React, { useEffect, useState } from 'react'
import {
  BookOpen,
  Camera,
  CalendarRange,
  ChevronDown,
  ChevronRight,
  ClipboardCheck,
  EyeOff,
  Flame,
  Gauge,
  Layers,
  LayoutDashboard,
  ListOrdered,
  Lock,
  Map as MapIcon,
  MapPin,
  MapPinned,
  MessageCircle,
  PanelLeftClose,
  PanelLeftOpen,
  Scale,
  Search,
  ShieldCheck,
  Table2,
  TriangleAlert,
  Users,
  X,
} from 'lucide-react'
import type { TabId } from '../types/api'

type Item = { id: TabId; label: string; icon: React.ComponentType<{ className?: string }> }

const OPS: Item[] = [
  { id: 'v4-overview', label: 'Tổng quan hôm nay', icon: LayoutDashboard },
  { id: 'v4-forecast', label: 'Dự báo 7 ngày', icon: CalendarRange },
  { id: 'v4-hotspots', label: 'Điểm nhiệt vệ tinh', icon: Flame },
  { id: 'v4-provinces', label: 'Theo tỉnh', icon: Table2 },
  { id: 'bookmarks', label: 'Điểm quan tâm', icon: MapPin },
  { id: 'multi-verify', label: 'Xác minh đa nguồn', icon: ShieldCheck },
  { id: 'smoke-verify', label: 'Nhận diện khói (ảnh)', icon: Camera },
  { id: 'v4-lookup', label: 'Tra cứu vụ cháy', icon: Search },
  { id: 'v4-limits', label: 'Giới hạn của mô hình', icon: TriangleAlert },
  { id: 'glossary', label: 'Giải thích thông số', icon: BookOpen },
]
const AUDIT: Item[] = [
  { id: 'v4-evaluation', label: 'Đánh giá mô hình', icon: ClipboardCheck },
  { id: 'v4-evalmap', label: 'Bản đồ đánh giá', icon: MapPinned },
  { id: 'v4-kiemlam', label: 'So với Kiểm lâm', icon: Scale },
  { id: 'v4-verify', label: 'Kiểm chứng số liệu', icon: Gauge },
  { id: 'v4-hindcast', label: 'Che dữ liệu (hindcast)', icon: EyeOff },
  { id: 'v4-compare', label: 'Bản đồ đối chiếu 79 ngày', icon: MapIcon },
  { id: 'v4-shared2', label: 'Đối chiếu shared2 & Kết hợp', icon: Layers },
  { id: 'admin-users', label: 'Quản trị tài khoản', icon: Users },
]
/** Mô hình cũ, giữ lại để đối chiếu. */
const ARCHIVE: Item[] = [
  { id: 'tactical-map', label: 'Bản đồ tác chiến', icon: MapIcon },
  { id: 'topk-watchlist', label: 'Điều phối Top-K & theo dõi', icon: ListOrdered },
  { id: 'metrics', label: 'Hiệu năng mô hình', icon: Gauge },
  { id: 'real-fires', label: 'Đối chứng thực địa', icon: Flame },
]
const ADMIN_TABS = new Set<TabId>([...AUDIT, ...ARCHIVE].map((x) => x.id))
/** Trang thuộc khu Kiểm định & Quản trị (backend chặn khi admin_gate = "required"). */
export const isAdminTab = (id: TabId) => ADMIN_TABS.has(id)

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
  bookmarks: 'Những nơi bạn muốn theo dõi, xem lại trên bản đồ',
  'admin-users': 'Tài khoản, vai trò, mật khẩu và công tắc tính năng',
  glossary: 'Từ điển chỉ số đánh giá, vật lý khí tượng rừng và quy chuẩn vận hành',
  'tactical-map': 'Mô hình v3: Kênh A thực tại + 24/48/72 giờ trên 2.793 ô 0,1°',
  'topk-watchlist': 'Mô hình v3: xếp hạng ô rủi ro, độ tin cậy Conformal, danh sách theo dõi riêng',
  metrics: 'Mô hình v3: hiệu năng trên 1.399.293 mẫu ngoài thời gian huấn luyện',
  'real-fires': 'Mô hình v3: đối chứng hồi cứu với các vụ cháy rừng lớn 2023–2026',
}

export const tabLabel = (id: TabId) => [...OPS, ...AUDIT, ...ARCHIVE].find((x) => x.id === id)?.label ?? ''

export const Sidebar: React.FC<{
  activeTab: TabId
  onSelectTab: (tab: TabId) => void
  onOpenChat: () => void
  /** Tính năng Điểm quan tâm đang bật. */
  bookmarksOn: boolean
  /** Khu Kiểm định & Quản trị đang cần đăng nhập Admin. */
  locked: boolean
  release?: string | null
  /** Thu gọn còn cột biểu tượng 64 px (màn hình rộng). */
  collapsed: boolean
  onToggleCollapsed: () => void
  /** Điện thoại: thanh bên là ngăn kéo phủ lên trang. */
  mobileOpen: boolean
  onCloseMobile: () => void
}> = ({ activeTab, onSelectTab, onOpenChat, bookmarksOn, locked, release, collapsed, onToggleCollapsed, mobileOpen, onCloseMobile }) => {
  // Trên điện thoại luôn hiện đủ chữ (ngăn kéo rộng 260 px); thu gọn chỉ áp dụng từ md trở lên.
  const mini = collapsed && !mobileOpen
  const inAdmin = isAdminTab(activeTab)
  const [adminOpen, setAdminOpen] = useState(!locked)
  useEffect(() => {
    if (!locked || inAdmin) setAdminOpen(true)
  }, [locked, inAdmin])
  // Nhóm v3 chỉ mở khi đang xem một trang v3, hoặc khi người dùng tự mở
  const inArchive = ARCHIVE.some((x) => x.id === activeTab)
  const [archiveOpen, setArchiveOpen] = useState(inArchive)
  useEffect(() => setArchiveOpen(inArchive), [inArchive])

  const row = (id: string, label: string, Icon: Item['icon'], active: boolean, onClick: () => void) => (
    <button
      key={id}
      type="button"
      onClick={() => {
        onClick()
        onCloseMobile()
      }}
      title={mini ? label : undefined}
      aria-current={active ? 'page' : undefined}
      className={`group relative flex w-full items-center gap-2.5 rounded-xl px-2.5 py-[6px] text-left text-[13px] transition-colors ${mini ? 'md:justify-center md:px-0' : ''} ${
        active ? 'bg-[#ECF5F1] font-semibold text-[#0B3D2E]' : 'text-[#4B5563] hover:bg-[#F6F7F9] hover:text-[#1F2937]'
      }`}
    >
      {active && <span className="absolute -left-2.5 bottom-1.5 top-1.5 w-[3px] rounded-r-full bg-[#0B3D2E]" />}
      <Icon className={`h-[18px] w-[18px] shrink-0 ${active ? 'text-[#FF6B35]' : 'text-[#6B7280] group-hover:text-[#4B5563]'}`} />
      <span className={`leading-tight ${mini ? 'md:hidden' : ''}`}>{label}</span>
    </button>
  )
  const items = (list: Item[]) => list.map((it) => row(it.id, it.label, it.icon, it.id === activeTab, () => onSelectTab(it.id)))
  const heading = `px-2.5 pb-1 text-[10.5px] font-semibold uppercase tracking-[0.1em] text-[#6B7280] ${mini ? 'md:hidden' : ''}`
  const toggle = (label: React.ReactNode, open: boolean, onClick: () => void) => (
    <button
      type="button"
      onClick={(e) => {
        onClick()
        const el = e.currentTarget
        // các mục vừa mở có thể nằm dưới mép menu: cuộn cho thấy ngay
        if (!open) window.setTimeout(() => el.scrollIntoView({ block: 'start', behavior: 'smooth' }), 0)
      }}
      aria-expanded={open}
      title={open ? 'Thu gọn nhóm này' : 'Mở rộng nhóm này'}
      className={`mb-0.5 mt-2.5 flex w-full items-center gap-1.5 rounded-lg px-2.5 py-1 text-left text-[10.5px] font-semibold uppercase tracking-[0.06em] text-[#4B5563] hover:bg-[#F6F7F9] ${mini ? 'md:hidden' : ''}`}
    >
      {label}
      {open ? <ChevronDown className="ml-auto h-3.5 w-3.5" /> : <ChevronRight className="ml-auto h-3.5 w-3.5" />}
    </button>
  )
  const rule = mini && <div className="mx-auto my-1.5 hidden h-px w-6 bg-[#E5E7EB] md:block" />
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
          <div className={heading}>Vận hành</div>
          {items(bookmarksOn ? OPS : OPS.filter((x) => x.id !== 'bookmarks'))}
          {row('chat', 'Hỏi đáp', MessageCircle, false, onOpenChat)}
          {rule}
          {toggle(<>{locked && <Lock className="h-3 w-3 shrink-0" aria-label="Cần đăng nhập Admin" />}Kiểm định &amp; Quản trị</>, adminOpen, () => setAdminOpen(!adminOpen))}
          {(adminOpen || mini) && (
            <>
              {items(AUDIT)}
              {rule}
              {toggle('v3 lưu trữ', archiveOpen, () => setArchiveOpen(!archiveOpen))}
              {(archiveOpen || mini) && items(ARCHIVE)}
            </>
          )}
        </nav>
        <div className={`m-2.5 shrink-0 rounded-2xl bg-[#F6F7F9] px-3 py-2 text-[10.5px] leading-snug text-[#6B7280] ${mini ? 'md:hidden' : ''}`}>
          <div className="flex items-center gap-1.5 font-semibold text-[#0B3D2E]">
            <span className="relative flex h-2 w-2">
              <span className="absolute inline-flex h-full w-full animate-ping rounded-full bg-[#10B981] opacity-60 motion-reduce:hidden" />
              <span className="relative inline-flex h-2 w-2 rounded-full bg-[#10B981]" />
            </span>
            Đang dùng mô hình {release ?? 'v5.0'}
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
