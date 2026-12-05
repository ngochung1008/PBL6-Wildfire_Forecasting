import React, { useMemo, useState } from 'react'
import { BookOpen, Flame, Search, ShieldAlert, Sigma } from 'lucide-react'
import { ALERT_META } from '../lib/api'
import type { CommercialAlertLevel } from '../types/api'

type GlossaryGroup = 'ALL' | 'AI_METRICS' | 'PHYSICS_GATES' | 'ALERT_SOP'

interface GlossaryItem {
  id: string
  group: 'AI_METRICS' | 'PHYSICS_GATES'
  term: string
  shortLabel: string
  formula: string
  meaning: string
  projectExample: string
}

const GLOSSARY_ITEMS: GlossaryItem[] = [
  {
    id: 'precision',
    group: 'AI_METRICS',
    term: 'Precision (Độ chuẩn xác Cảnh báo)',
    shortLabel: 'Tỷ lệ báo trúng trong tổng số lần phát còi',
    formula: 'Precision = TP / (TP + FP)',
    meaning:
      'Cho biết trong 100 lần hệ thống phát cảnh báo cháy rừng, có bao nhiêu lần thực sự xảy ra cháy (tránh làm kiểm lâm đi tuần tra vô ích).',
    projectExample:
      'Kênh A (ô đơn lẻ sạch vùng rừng >=30%): 4.877 / (4.877 + 2.770) = 63.78%. Ở cấp sự kiện kiểm lâm 3×3 / ±24h đạt 93.51%.',
  },
  {
    id: 'recall',
    group: 'AI_METRICS',
    term: 'Recall (Độ nhạy / Tỷ lệ Bắt trúng Cháy)',
    shortLabel: 'Khả năng không bỏ sót đám cháy thật',
    formula: 'Recall = TP / (TP + FN)',
    meaning:
      'Cho biết trong 100 đám cháy rừng thật xảy ra ngoài thực tế, hệ thống đã kịp thời phát hiện hoặc cảnh báo được bao nhiêu đám cháy.',
    projectExample:
      'Kênh A bắt trúng 76.47% ô cháy đơn lẻ và 92.18% sự kiện cháy trong vùng bán kính kiểm lâm 3×3 / ±24h (5.879 / 6.378 sự kiện).',
  },
  {
    id: 'f1',
    group: 'AI_METRICS',
    term: 'F1-Score (Trung bình Điều hòa P & R)',
    shortLabel: 'Cân bằng giữa Bắt trúng và Giảm báo nhầm',
    formula: 'F1 = 2 × (Precision × Recall) / (Precision + Recall)',
    meaning:
      'Thước đo nghiêm khắc cho bài toán mất cân bằng lớp tự nhiên (cháy rừng chỉ chiếm ~3–5% tổng số ô-ngày). Không thể gian lận F1 bằng cách đoán tất cả là An toàn.',
    projectExample:
      'Kênh A đạt Cell F1 = 69.55% (sạch) và Event-Window F1 = 92.84%. Kênh B +24h đạt Event-Window F1 = 88.54%.',
  },
  {
    id: 'false-alert-share',
    group: 'AI_METRICS',
    term: 'Tỷ lệ Báo nhầm (False-Alert Share)',
    shortLabel: 'Phần bù trực diện của Độ chuẩn xác Precision',
    formula: 'Báo nhầm = 1 − Precision = FP / (TP + FP)',
    meaning:
      'Đo trực tiếp gánh nặng báo động giả mà trực ban kiểm lâm phải xử lý mỗi ngày. Càng thấp, niềm tin vận hành càng cao.',
    projectExample:
      'Kênh A cấp sự kiện 3×3 / ±24h chỉ còn 6.49% báo nhầm (trung bình chỉ 15.26 cảnh báo/ngày trên toàn quốc 460 ô lưới).',
  },
  {
    id: 'roc-auc',
    group: 'AI_METRICS',
    term: 'ROC-AUC (Khả năng Xếp hạng Tách lớp)',
    shortLabel: 'Xác suất ô cháy được chấm điểm cao hơn ô an toàn',
    formula: 'AUC = P(score(Cháy) > score(Không cháy))',
    meaning:
      'Đánh giá chất lượng sắp xếp thứ tự ưu tiên trên mọi ngưỡng cắt (0 → 1). Giá trị 0.5 là ngẫu nhiên, >= 0.85 là rất mạnh cho dự báo tự nhiên.',
    projectExample:
      'Kênh A đạt ROC-AUC = 0.9690; Kênh B dự báo sớm đạt 0.8850 (+24h), 0.8709 (+48h) và 0.8588 (+72h).',
  },
  {
    id: 'pr-auc',
    group: 'AI_METRICS',
    term: 'PR-AUC (Diện tích Đường cong Precision–Recall)',
    shortLabel: 'Tiêu chuẩn vàng cho dữ liệu cháy hiếm',
    formula: 'PR-AUC = ∫ Precision(r) dr',
    meaning:
      'Khắc khe hơn nhiều so với ROC-AUC khi số mẫu âm tính (ngày không cháy) lớn gấp 20–30 lần mẫu dương tính.',
    projectExample:
      'Kênh A đạt PR-AUC = 0.7458 (gấp hơn 25 lần tỷ lệ nền tự nhiên ~2.8%), Kênh B +72h đạt PR-AUC = 0.5287.',
  },
  {
    id: 'ece',
    group: 'AI_METRICS',
    term: 'ECE (Sai số Hiệu chỉnh Xác suất)',
    shortLabel: 'Độ trung thực của con số phần trăm xác suất',
    formula: 'ECE = Σ (|B_m| / N) × |acc(B_m) − conf(B_m)|',
    meaning:
      'Đảm bảo nếu hệ thống báo "xác suất cháy 40%", thì thực tế xấp xỉ đúng 40% các trường hợp đó sẽ cháy — rất quan trọng cho ra quyết định điều phối.',
    projectExample:
      'Nhờ hiệu chỉnh Isotonic/Platt hậu xử lý, toàn bộ Kênh A (ECE = 0.0085) và Kênh B (+24h ECE = 0.0048) đều đạt mức cực chuẩn (< 0.01).',
  },
  {
    id: 'pu-learning',
    group: 'AI_METRICS',
    term: 'PU-Learning (Tách vùng Nghi ngờ = −1)',
    shortLabel: 'Loại nhiễu đốt rẫy nhỏ chưa xác minh khỏi mẫu âm',
    formula: 'y ∈ {+1 (Cháy xác thực), 0 (Sạch nhiệt), −1 (Nghi ngờ)}',
    meaning:
      'Trong ảnh vệ tinh FIRMS, có những điểm nhiệt đơn lẻ chưa được xác nhận là cháy rừng lớn nhưng cũng không phải nền sạch. Chuẩn PU-Learning loại nhãn −1 khi đánh giá sạch để không phạt oan mô hình.',
    projectExample:
      'Trên tập Kiểm thử 230.460 mẫu Kênh A, loại đúng 2.152 mẫu nghi ngờ (−1) giúp phản ánh trung thực Precision = 63.78% và F1 = 69.55%.',
  },
  {
    id: 'event-window',
    group: 'AI_METRICS',
    term: 'Đánh giá Sự kiện Kiểm lâm (3×3 Ô / ±24h)',
    shortLabel: 'Đánh giá theo sự kiện thực tế không gian–thời gian',
    formula: 'Trúng(i, t) = 1 nếu ∃ (i\' ∈ Lân cận 3×3(i), t\' ∈ [t−1, t+1]) có cháy thật',
    meaning:
      'Đám cháy rừng thực tế không đứng yên trong ranh giới vuông 0.25° (~27 km) và vệ tinh có độ trễ quỹ đạo/mây ±1 ngày. Chuẩn kiểm lâm đánh giá báo trúng theo vùng lân cận 3×3 và cửa sổ ±24h.',
    projectExample:
      'Kênh A đạt Độ chuẩn xác sự kiện = 93.51%, Độ nhạy = 92.18%, F1 sự kiện = 92.84% với 15.26 cảnh báo/ngày.',
  },
  {
    id: 'fwi',
    group: 'PHYSICS_GATES',
    term: 'FWI (Chỉ số Thời tiết Cháy Canada)',
    shortLabel: 'Chỉ số cường độ lan truyền đám cháy tổng hợp',
    formula: 'FWI = f(ISI, BUI) — tổng hợp từ tốc độ gió, độ ẩm và hạn tích lũy',
    meaning:
      'Thang chuẩn quốc tế phản ánh cường độ ngọn lửa tiềm năng nếu phát sinh mồi lửa. FWI > 18 là cao, FWI > 30 là nguy hiểm cực đoan.',
    projectExample:
      'Tổ hợp đặc trưng FWI cực đại 7 ngày nằm trong Top 6 yếu tố quan trọng nhất của Kênh A (đóng góp 5.98%).',
  },
  {
    id: 'ffmc',
    group: 'PHYSICS_GATES',
    term: 'FFMC (Độ ẩm Vật liệu Mịn)',
    shortLabel: 'Độ khô của lớp lá khô, cỏ mục bề mặt (thang 0–101)',
    formula: 'FFMC ↑ khi T_max ↑, RH_min ↓ và không mưa trong 24–72h',
    meaning:
      'Biến nhạy nhất với khả năng bắt lửa tức thời từ tàn thuốc, đốt thực bì. Khi FFMC < 72, lớp thảm mục ẩm ướt rất khó bén lửa.',
    projectExample:
      'Hệ thống dùng ngưỡng FFMC < 72 làm một nhánh của Cổng Mưa Dập Tắt.',
  },
  {
    id: 'dmc-dc',
    group: 'PHYSICS_GATES',
    term: 'DMC & DC (Độ khô Lớp Mùn & Hạn Sâu)',
    shortLabel: 'Độ khô lớp mùn trung bình (15 ngày) & hạn sâu (52 ngày)',
    formula: 'DMC(t) = DMC(t−1) + Δ_bốc hơi − Δ_mưa ; DC theo chu kỳ hạn mùa khô',
    meaning:
      'Đo mức độ cạn kiệt độ ẩm ở tầng đất sâu và gỗ mục lớn. Khi DMC và DC cùng cao, cháy rừng dễ bùng phát thành cháy lớn khó dập tắt.',
    projectExample:
      'Chỉ số DMC trung bình 14 ngày góp phần quyết định dự báo Kênh B 48h–72h tại Tây Bắc và Tây Nguyên mùa khô tháng 2–4.',
  },
  {
    id: 'vpd',
    group: 'PHYSICS_GATES',
    term: 'VPD (Thâm hụt Áp suất Hơi — Tetens)',
    shortLabel: 'Sức hút ẩm của không khí làm khô kiệt thực vật (kPa)',
    formula: 'e_s(T) = 0.6108 × exp(17.27·T / (T + 237.3)) ; VPD = e_s × (1 − RH/100)',
    meaning:
      'Cho biết không khí đang hút nước khỏi tán lá mạnh đến mức nào. VPD > 1.8 kPa khiến lá rừng mất nước nhanh chóng.',
    projectExample:
      'Tương tác thời tiết 24h × VPD đứng thứ 4 về độ quan trọng (9.14%) trong dự báo Kênh B +24h.',
  },
  {
    id: 'fuel-gate',
    group: 'PHYSICS_GATES',
    term: 'Cổng Nhiên liệu Rừng (Fuel Gate)',
    shortLabel: 'Khóa tuyệt đối khu vực đô thị / đồng bằng không có rừng',
    formula: 'Gate = 0 nếu tỷ lệ rừng < 15% ; tăng tuyến tính [15% → 30%] ; = 1 nếu >= 30%',
    meaning:
      'Loại bỏ triệt để báo động giả cháy rừng ở vùng đất trống, khu đô thị, đồng lúa nơi tỷ lệ rừng thực tế từ Sentinel-2 dưới 15%.',
    projectExample:
      'Các ô lưới đô thị (Hà Nội, TP.HCM, đồng bằng ven biển) luôn được khóa về trạng thái An toàn.',
  },
  {
    id: 'rain-gate',
    group: 'PHYSICS_GATES',
    term: 'Cổng Mưa Dập Tắt (Rain-Suppression Gate)',
    shortLabel: 'Hạ nhiệt cảnh báo khi có mưa rào lớn >= 12mm/24h',
    formula: 'Áp dụng suy giảm xác suất nếu lượng mưa 24h >= 12.0 mm hoặc FFMC < 72.0',
    meaning:
      'Ngăn tình trạng mô hình tiếp tục báo động đỏ do quán tính khô hạn của các ngày trước khi thực tế trời vừa đổ mưa lớn dập tắt nguy cơ cháy.',
    projectExample:
      'Giúp giảm mạnh báo động giả ở giai đoạn chuyển mùa (tháng 5 và tháng 10) tại miền Trung và Tây Nguyên.',
  },
  {
    id: 'heat-mask',
    group: 'PHYSICS_GATES',
    term: 'Mặt nạ Khử Nhiễu Nhiệt Cố định',
    shortLabel: 'Tự động học 37/460 ô có nguồn nhiệt nhà máy / đốt rẫy cố định',
    formula: 'Hệ số phạt ∈ [0, 1] học từ tần suất dị nhiệt lặp lại quanh năm ngoài ranh rừng',
    meaning:
      'Phát hiện tự động các nhà máy thép, lò xi măng, khu công nghiệp hay bãi đốt rác thường xuyên tạo điểm nóng giả trên ảnh vệ tinh VIIRS/MODIS.',
    projectExample:
      'Đã nhận diện 37/460 ô lưới nhiễu nhiệt cố định; hệ số phạt này đứng Top 4 đặc trưng Kênh A (7.30%).',
  },
]

const SOP_LEVELS: Array<{
  level: CommercialAlertLevel
  threshold: string
  condition: string
  action: string
}> = [
  {
    level: 'NORMAL',
    threshold: 'Kênh A < 14% & Kênh B < 13.5%',
    condition: 'Nguy cơ thấp, trời mưa (>= 12mm), FFMC < 72 hoặc bị khóa bởi Cổng Nhiên liệu (rừng < 15%).',
    action: 'Giám sát tự động định kỳ 24h/lần qua vệ tinh; không cần điều động tuần tra bổ sung.',
  },
  {
    level: 'WATCH',
    threshold: 'Kênh A [14% – 29%) hoặc Kênh B [13.5% – 27%)',
    condition: 'Khí tượng bắt đầu khô hạn (FWI/VPD tăng) hoặc xuất hiện cảnh báo sớm trước 48–72h.',
    action: 'Cảnh báo sớm cấp Hạt Kiểm lâm; rà soát danh sách Watchlist VQG, nhắc nhở người dân hạn chế đốt thực bì.',
  },
  {
    level: 'WARNING',
    threshold: 'Kênh A [29% – 45%) hoặc Kênh B [27% – 45%)',
    condition: 'Nguy cơ cháy cao vượt ngưỡng tối ưu vùng sinh thái hoặc phát hiện dị thường nhiệt vệ tinh nghi ngờ.',
    action: 'Kích hoạt lịch tuần tra Top-K trong ngày, kiểm tra chéo Camera tháp canh / Flycam tại Tab Xác thực AI Khói.',
  },
  {
    level: 'CRITICAL',
    threshold: 'Kênh A >= 45% hoặc Đồng xác thực Nhiệt + Khói',
    condition: 'Xác suất cháy thực tại rất cao trên nền rừng giàu nhiên liệu, hoặc xác thực đồng thời vệ tinh + camera khói.',
    action: 'Báo động Đỏ khẩn cấp: In Lệnh Trực ban, điều động lực lượng PCCCR tiếp cận tọa độ ô lưới ngay lập tức.',
  },
]

export const GlossaryTab: React.FC = () => {
  const [group, setGroup] = useState<GlossaryGroup>('ALL')
  const [search, setSearch] = useState('')

  const filteredItems = useMemo(() => {
    return GLOSSARY_ITEMS.filter((item) => {
      if (group === 'AI_METRICS' && item.group !== 'AI_METRICS') return false
      if (group === 'PHYSICS_GATES' && item.group !== 'PHYSICS_GATES') return false
      if (group === 'ALERT_SOP') return false
      if (search.trim()) {
        const q = search.trim().toLowerCase()
        return (
          item.term.toLowerCase().includes(q) ||
          item.shortLabel.toLowerCase().includes(q) ||
          item.meaning.toLowerCase().includes(q) ||
          item.formula.toLowerCase().includes(q)
        )
      }
      return true
    })
  }, [group, search])

  const showSop = group === 'ALL' || group === 'ALERT_SOP'

  return (
    <div className="space-y-6">
      {/* Search & Category Pills */}
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-2xl border border-[#E2E6DF] bg-white px-5 py-4 shadow-[0_1px_3px_rgba(22,48,38,0.06)]">
        <div className="flex flex-wrap items-center gap-2">
          {(
            [
              {
                id: 'ALL',
                label: 'Tất cả (3 Nhóm)',
                icon: BookOpen,
                activeCls: 'bg-[#163026] text-white',
                idleCls: 'bg-[#F5F6F2] text-slate-700 hover:bg-[#E7EBE3]',
              },
              {
                id: 'AI_METRICS',
                label: '1. Chỉ số AI & Thống kê',
                icon: Sigma,
                activeCls: 'bg-indigo-700 text-white',
                idleCls: 'bg-indigo-50 text-indigo-800 border border-indigo-200/80 hover:bg-indigo-100',
              },
              {
                id: 'PHYSICS_GATES',
                label: '2. Vật lý Rừng & Cổng Lọc',
                icon: Flame,
                activeCls: 'bg-[#15803D] text-white',
                idleCls: 'bg-emerald-50 text-[#15803D] border border-emerald-200/80 hover:bg-emerald-100',
              },
              {
                id: 'ALERT_SOP',
                label: '3. Phễu 4 Cấp Cảnh báo SOP',
                icon: ShieldAlert,
                activeCls: 'bg-[#C2410C] text-white',
                idleCls: 'bg-orange-50 text-[#C2410C] border border-orange-200/80 hover:bg-orange-100',
              },
            ] as const
          ).map((tab) => {
            const Icon = tab.icon
            const active = group === tab.id
            return (
              <button
                key={tab.id}
                type="button"
                onClick={() => setGroup(tab.id)}
                className={`inline-flex items-center gap-2 rounded-xl px-3.5 py-2 text-[13px] font-bold transition-all ${
                  active ? tab.activeCls : tab.idleCls
                }`}
              >
                <Icon className="h-4 w-4" />
                <span>{tab.label}</span>
              </button>
            )
          })}
        </div>

        <div className="relative">
          <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-400" />
          <input
            type="text"
            value={search}
            onChange={(e) => setSearch(e.target.value)}
            placeholder="Tra cứu F1, ECE, VPD, FFMC, Fuel Gate..."
            className="w-72 rounded-xl border border-[#E2E6DF] bg-[#F5F6F2] py-2 pl-9 pr-3 text-sm text-[#1A241F] outline-none focus:border-[#1E3F32] focus:bg-white"
          />
        </div>
      </div>

      {/* Glossary Cards Grid */}
      {filteredItems.length > 0 && (
        <div className="grid grid-cols-1 gap-5 lg:grid-cols-2">
          {filteredItems.map((item) => {
            const isAi = item.group === 'AI_METRICS'
            return (
              <article
                key={item.id}
                className={`flex flex-col justify-between rounded-2xl border border-[#E2E6DF] border-t-4 bg-white p-6 shadow-[0_1px_3px_rgba(22,48,38,0.06)] ${
                  isAi ? 'border-t-indigo-600' : 'border-t-[#15803D]'
                }`}
              >
                <div>
                  <span
                    className={`inline-block rounded-full px-3 py-0.5 text-xs font-bold ${
                      isAi
                        ? 'bg-indigo-50 text-indigo-800 border border-indigo-200'
                        : 'bg-emerald-50 text-[#15803D] border border-emerald-200'
                    }`}
                  >
                    {isAi ? 'Nhóm 1 · Đánh giá AI & Thống kê' : 'Nhóm 2 · Vật lý Rừng & Cổng Lọc'}
                  </span>
                  <h3 className="mt-2.5 text-base font-bold text-[#163026]">{item.term}</h3>
                  <p className="mt-0.5 text-sm font-medium text-slate-500">{item.shortLabel}</p>

                  {/* Formula Box */}
                  <div
                    className={`font-mono-num mt-3.5 rounded-xl border px-4 py-3 text-sm font-semibold ${
                      isAi
                        ? 'border-indigo-200/80 bg-indigo-50/50 text-indigo-950'
                        : 'border-emerald-200/80 bg-emerald-50/50 text-emerald-950'
                    }`}
                  >
                    {item.formula}
                  </div>

                  <p className="mt-3.5 text-sm leading-relaxed text-slate-700">{item.meaning}</p>
                </div>

                <div className="mt-4 rounded-xl border border-[#E2E6DF] bg-[#F9FAF7] px-4 py-3 text-[13px] leading-relaxed text-slate-700">
                  <strong className={isAi ? 'text-indigo-800' : 'text-[#15803D]'}>
                    Số liệu thực tế dự án PBL6:{' '}
                  </strong>
                  {item.projectExample}
                </div>
              </article>
            )
          })}
        </div>
      )}

      {/* Group 3: 4-Level Commercial Alert SOP Table */}
      {showSop && (
        <section className="rounded-2xl border border-[#E2E6DF] border-t-4 border-t-[#C2410C] bg-white shadow-[0_1px_3px_rgba(22,48,38,0.06)] overflow-hidden">
          <div className="border-b border-[#E2E6DF] bg-orange-50/40 px-6 py-4">
            <span className="inline-block rounded-full border border-orange-200 bg-orange-50 px-3 py-0.5 text-xs font-bold text-[#C2410C]">
              Nhóm 3 · Quy trình Vận hành Thương mại (SOP)
            </span>
            <h2 className="mt-2 text-lg font-bold text-[#163026]">
              Quy trình Phễu 4 Cấp độ Cảnh báo Thương mại & Điều phối Kiểm lâm
            </h2>
            <p className="mt-1 text-sm text-slate-600 leading-relaxed">
              Chuẩn hóa ngưỡng xác suất đã hiệu chỉnh kết hợp 3 Cổng Vật lý (Nhiên liệu, Mưa, Nhiệt công nghiệp).
            </p>
          </div>
          <div className="overflow-x-auto">
            <table className="w-full text-left text-sm">
              <thead className="border-b border-[#E2E6DF] bg-[#F5F6F2] text-[13px] font-bold uppercase tracking-wider text-slate-600">
                <tr>
                  <th className="px-5 py-3.5">Cấp Cảnh báo</th>
                  <th className="px-5 py-3.5">Ngưỡng Xác suất Hiệu chỉnh</th>
                  <th className="px-5 py-3.5">Điều kiện Vật lý Kích hoạt</th>
                  <th className="px-5 py-3.5">Hành động Trực ban Kiểm lâm (SOP)</th>
                </tr>
              </thead>
              <tbody className="divide-y divide-[#ECEFE9]">
                {SOP_LEVELS.map((row) => {
                  const meta = ALERT_META[row.level]
                  return (
                    <tr key={row.level} className="hover:bg-[#F9FAF7]">
                      <td className="px-5 py-4">
                        <span
                          className={`inline-flex items-center gap-1.5 whitespace-nowrap rounded-full border px-3 py-1 text-[13px] font-bold ${meta.bg} ${meta.text} ${meta.border}`}
                        >
                          <span className={`h-2 w-2 rounded-full ${meta.dot}`} />
                          {meta.labelVi}
                        </span>
                      </td>
                      <td className="font-mono-num px-5 py-4 font-semibold text-[#163026]">
                        {row.threshold}
                      </td>
                      <td className="px-5 py-4 text-slate-700 leading-relaxed">{row.condition}</td>
                      <td className="px-5 py-4 font-medium text-[#163026] leading-relaxed">
                        {row.action}
                      </td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </div>
        </section>
      )}
    </div>
  )
}
