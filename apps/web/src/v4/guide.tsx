// Hướng dẫn từng trang cho người mới (hội đồng, khách hàng): trang này để làm gì, mỗi khu vực là gì,
// đọc màu thế nào, và những điều KHÔNG nên hiểu nhầm. Mở bằng nút "Hướng dẫn trang" ở thanh đầu trang.
import React, { useEffect } from 'react'
import { AlertTriangle, BookOpenCheck, Info, Target, X } from 'lucide-react'
import type { TabId } from '../types/api'

export interface PageGuideContent {
  /** Một câu: trang này giúp ai làm việc gì. */
  purpose: string
  /** Ai dùng, dùng lúc nào. */
  who: string
  /** Các khu vực trên trang, theo thứ tự nhìn từ trái sang phải, trên xuống dưới. */
  areas: Array<{ name: string; text: string }>
  /** Những điều dễ hiểu nhầm. */
  cautions: string[]
}

const RISK_SCALE =
  'Dải màu xanh lá → hổ phách → đỏ → đỏ sẫm là mức nguy cơ cháy do MÔ HÌNH DỰ BÁO. Từ "Trung bình" (hổ phách) trở lên là ô vượt ngưỡng cảnh báo.'
const HOTSPOT_NOTE =
  'Điểm nhiệt vệ tinh (chấm tròn) là chỗ vệ tinh NASA ĐÃ đo thấy nóng bất thường: chấm đen = 0–12 giờ trước, xám = 12–24 giờ, xám nhạt = cũ hơn, chấm cam viền trắng = lửa mạnh (FRP ≥ 20 MW). Đây là quan sát, không phải dự báo, và chưa ai xác minh tại chỗ.'

const MAP_LAYERS = {
  name: 'Lớp bản đồ và bấm chọn tỉnh',
  text: 'Thanh công tắc phía trên bản đồ bật tắt ranh giới 34 tỉnh/thành, vườn quốc gia và khu bảo tồn (viền xanh rêu, rê chuột để xem tên), điểm quan tâm. Khi "Bấm chọn vùng" bật, bấm vào một tỉnh để xem vùng có cây che phủ của tỉnh đó; nhấn Esc hoặc "Bỏ chọn" để đóng. Tắt đi thì bấm bản đồ không mở thẻ nào.',
}
const TREE_NOTE =
  'Vùng có cây che phủ lấy từ ảnh vệ tinh (ESA WorldCover 10 m), có thể gồm rừng trồng, cao su, cây ăn quả; không phải ranh giới rừng quy hoạch nhà nước. Tên khu bảo tồn theo OpenStreetMap.'

export const PAGE_GUIDES: Partial<Record<TabId, PageGuideContent>> = {
  bookmarks: {
    purpose: 'Lưu những nơi bạn muốn theo dõi (khu rừng, trạm, xã) để lần sau mở lại ngay trên bản đồ.',
    who: 'Bất kỳ ai; cán bộ phụ trách một địa bàn cố định dùng nhiều nhất.',
    areas: [
      { name: 'Danh sách điểm', text: 'Bấm một điểm để bản đồ bay tới và mở thông tin. Nút bút chì sửa tên và ghi chú, nút thùng rác xóa điểm.' },
      { name: 'Xuất / Nhập JSON', text: 'Sao lưu danh sách ra file, hoặc chuyển sang trình duyệt khác mà không cần tài khoản.' },
      { name: 'Bản đồ', text: 'Bấm một chỗ bất kỳ rồi chọn "Lưu điểm này". Các bản đồ ở Tổng quan, Dự báo 7 ngày và Điểm nhiệt cũng lưu được theo cách đó.' },
    ],
    cautions: [
      'Chưa đăng nhập thì điểm chỉ nằm trên trình duyệt này; xóa dữ liệu trình duyệt là mất.',
      'Đăng nhập rồi, điểm lưu theo tài khoản. Nếu trước đó đã lưu trên máy, sẽ có nút nhập vào tài khoản.',
      TREE_NOTE,
    ],
  },
  'admin-users': {
    purpose: 'Quản lý tài khoản (tạo, khóa, đổi vai trò, đặt lại mật khẩu, xóa) và bật/tắt hai tính năng của web.',
    who: 'Quản trị viên.',
    areas: [
      { name: '4 thẻ số liệu', text: 'Tổng số tài khoản, số đang hoạt động, số bị khóa, số Admin.' },
      { name: 'Cài đặt tính năng', text: 'Hai công tắc có hiệu lực ngay, không cần triển khai lại web: có bắt buộc đăng nhập Admin để xem các trang Kiểm định hay không, và bật hay tắt Điểm quan tâm.' },
      { name: 'Danh sách tài khoản', text: 'Tìm theo tên hoặc email, lọc theo vai trò và trạng thái. Khóa, đổi vai trò, đặt lại mật khẩu và xóa có hiệu lực ngay với phiên đang mở của người đó. Xóa thì mất luôn các điểm đã lưu.' },
    ],
    cautions: ['Mật khẩu không hiển thị ở đây: hệ thống chỉ lưu bản mã hoá một chiều.', 'Bạn không thể tự khóa, tự hạ quyền hay tự xóa tài khoản đang dùng; luôn phải còn ít nhất một Admin hoạt động.', 'Trang này luôn cần đăng nhập Admin, kể cả khi khu Kiểm định đang mở cho mọi người.'],
  },
  'v4-compare': {
    purpose: 'Xem shared2 (Lựa chọn 1) và v5.0 + NWP (Lựa chọn 2) dự báo gì cho cùng một ngày, rồi đối chiếu với ô cháy thật.',
    who: 'Hội đồng và nhóm phát triển muốn so hai mô hình trên cùng dữ liệu.',
    areas: [
      { name: 'Bộ chuyển đổi mô hình', text: 'Lựa chọn 1 là shared2: v5U (nhẹ) hoặc X5s (18 mô hình con: 2 LightGBM cho mỗi khung giờ, 9 CNN và 3 GNN dùng chung). Lựa chọn 2 là v5.0 + NWP. Đổi lựa chọn thì bản đồ, thang màu, danh sách ô và điểm số đổi theo.' },
      { name: 'Thanh chọn ngày', text: '79 ngày từ 23/09 đến 10/12/2026, là các ngày cả hai mô hình đều chưa từng học. Phần màu vàng là 38 ngày mất vệ tinh S-NPP. Khung 24, 48, 72 giờ tính từ ngày đã chọn.' },
      { name: 'Bản đồ', text: 'Ô vuông là dự báo, màu theo ngưỡng riêng của mô hình đang xem. Chấm đen là ô cháy thật theo nhãn L0, chấm trắng viền đen là ô chỉ có ở nhãn LU.' },
      { name: 'Điểm số và danh sách ô', text: 'Ba mô hình được chấm bằng cùng một nhãn (L0 hoặc LU). Cột "Recall 143 ô" cho mỗi mô hình báo cùng số ô nên so được ngang nhau. Danh sách là 143 ô rủi ro cao nhất.' },
    ],
    cautions: [
      'Đây là ngày đã qua, không phải dự báo hôm nay. Thời tiết dự báo được mô phỏng từ thời tiết thật cộng sai số dự báo.',
      'Hai mô hình có nhãn và ngưỡng khác nhau: cùng màu không có nghĩa là cùng xác suất.',
      'Kết quả một ngày dao động mạnh. Muốn kết luận hãy xem bảng 79 ngày ở trang "Đối chiếu shared2 & Kết hợp".',
    ],
  },
  'v4-shared2': {
    purpose: 'Cho biết shared2 hơn v5.0 + NWP bao nhiêu, phần nào chắc chắn, và vì sao web không gộp hai mô hình thành một cảnh báo chung.',
    who: 'Hội đồng và nhóm phát triển.',
    areas: [
      { name: '1. Bậc thang mô hình', text: 'PR-AUC và recall từ v5.0 lõi, v5.0 + NWP, L2, v5U đến X5s; kèm mức tăng của từng bước và khoảng tin cậy 95 %.' },
      { name: '2. Trước và sau khi mất S-NPP', text: 'Tách 41 ngày còn đủ hai vệ tinh và 38 ngày chỉ còn NOAA-20.' },
      { name: '3. Hợp, Giao, ba tầng', text: 'Thử gộp cảnh báo của hai mô hình. Khi cho hai bên báo cùng số ô, gộp không tốt hơn shared2 đứng một mình.' },
      { name: '4. Giới hạn của phép so', text: 'Những điểm hai mô hình không ngang nhau: dữ liệu học, nhãn, mùa, vệ tinh.' },
    ],
    cautions: ['79 ngày này rơi vào tháng 9–12, chưa có cao điểm tháng 3–4.', 'Không dùng các bảng này để chọn hay chỉnh mô hình: đây là dữ liệu kiểm tra.'],
  },
  'v4-overview': {
    purpose: 'Cho biết trong một màn hình: ngày mai ở đâu nguy cơ cháy rừng cao, 7 ngày tới ra sao, và vệ tinh đang thấy gì.',
    who: 'Lãnh đạo, cán bộ trực PCCCR xem mỗi sáng hoặc sau bản tin 18:30 hằng ngày.',
    areas: [
      { name: '4 thẻ số liệu (trên cùng)', text: 'Số ô cảnh báo ngày mai (nhãn % = tỉ lệ diện tích cả nước); tổng ô cảnh báo 7 ngày tới; số điểm nhiệt vệ tinh 24 giờ qua trên rừng/cây bụi; số ô mà cách tính của Kiểm lâm (chỉ số Nesterov, mô phỏng, không phải bản tin chính thức) xếp cấp III trở lên, để đối chiếu.' },
      { name: 'Bản đồ (trái)', text: `Các ô lưới 0,1° (~11 km) tô màu theo nguy cơ ngày mai. Ô viền đen là 1% ô rủi ro nhất cả nước, nên ưu tiên tuần tra. ${HOTSPOT_NOTE}` },
      MAP_LAYERS,
      { name: 'Nguy cơ 7 ngày tới (phải, trên)', text: 'Mỗi cột là số ô vượt ngưỡng cảnh báo của một ngày, chia theo mức Trung bình / Cao / Rất cao. Cột cao = ngày cần chú ý. Rê chuột lên cột để xem số ô từng mức.' },
      { name: 'Tỉnh nguy cơ nhất (phải, dưới)', text: 'Xếp tỉnh theo số ô cảnh báo trong 7 ngày tới, kèm xác suất cao nhất trong tỉnh. Gõ tên tỉnh để tìm (không dấu cũng được), bấm tiêu đề cột để sắp xếp, bấm một tỉnh để bản đồ bay tới. Trên điện thoại, hai khung này nằm trong ngăn kéo dưới đáy màn hình.' },
    ],
    cautions: [
      RISK_SCALE,
      'Xác suất 10–20% đã là CAO với cháy rừng: cháy là sự kiện hiếm, phần lớn ô trong phần lớn ngày không có cháy. Hãy so với "× khí hậu" (gấp bao nhiêu lần mức bình thường của ô đó cùng thời điểm trong năm).',
      TREE_NOTE,
      'Ít ô cảnh báo vào mùa mưa là bình thường. Mô hình không cố "báo cho có".',
      'Cảnh báo chỉ phủ khoảng 1,9% diện tích nên chỉ bắt được khoảng 28% số ô có điểm nhiệt rừng. Bảng "Diện tích theo dõi" trong chú giải bản đồ cho biết: theo dõi 5% ô rủi ro nhất thì bắt khoảng 38%, bằng diện tích Kiểm lâm mô phỏng báo cấp ≥ III (~27%) thì bắt khoảng 82%. Không có cảnh báo KHÔNG có nghĩa là an toàn.',
    ],
  },
  'v4-forecast': {
    purpose: 'Xem chi tiết dự báo nguy cơ cháy từng ngày trong 7 ngày tới, tới mức ô 0,05° (~5,5 km) hoặc điểm ảnh 1 km.',
    who: 'Cán bộ kỹ thuật, kiểm lâm địa bàn lập kế hoạch tuần tra.',
    areas: [
      { name: 'Bộ chuyển đổi mô hình', text: 'Trang này hiển thị v5.0 + NWP (Lựa chọn 2). Lựa chọn 1 (shared2) chỉ hiện dự báo khi có bản tin mới; hiện dữ liệu của nó dừng ở 10/12/2026 và chỉ xem được ở trang Bản đồ đối chiếu 79 ngày.' },
      { name: 'Thanh chọn ngày', text: 'Bấm một ngày để xem dự báo ngày đó. Số dưới mỗi ngày là số ô cảnh báo.' },
      MAP_LAYERS,
      { name: 'Ô 0,1° / Ô 0,05°', text: 'Đổi độ mịn lưới. Lưới 0,05° chi tiết hơn nhưng bất định hơn.' },
      { name: 'Hiện cả mức thấp / Điểm ảnh 1 km', text: 'Hiện thêm ô mức Thấp; hoặc các điểm ảnh 1 km rủi ro nhất bên trong ô, để biết nên đi tới đâu.' },
      { name: 'Bảng "Ô rủi ro cao nhất"', text: 'Xếp ô theo xác suất cháy P. "× khí hậu" = P chia cho tần suất cháy bình thường của ô cùng thời điểm trong năm. TT = nằm trong danh sách tuần tra. Bấm một dòng để bản đồ bay tới ô đó.' },
    ],
    cautions: [
      RISK_SCALE,
      'Càng xa ngày phát bản tin, dự báo càng kém chính xác (dựa vào dự báo thời tiết). Ngày 1–2 đáng tin hơn ngày 6–7.',
      'Cảnh báo = xác suất vượt ngưỡng đã chọn để cân bằng giữa báo sót và báo nhầm (ngưỡng F1), không phải "chắc chắn sẽ cháy".',
    ],
  },
  'v4-hotspots': {
    purpose: 'Xem những chỗ vệ tinh NASA vừa đo thấy nóng bất thường (12–72 giờ qua), và kiểm tra bản tin tối hôm trước có cảnh báo trúng chỗ đó không.',
    who: 'Cán bộ trực theo dõi diễn biến; dùng để kiểm chứng chất lượng dự báo.',
    areas: [
      { name: 'Thanh lọc', text: 'Chọn khung giờ, chỉ lấy điểm trên rừng/cây bụi, chọn vệ tinh. VIIRS (375 m) thấy được đám lửa nhỏ hơn MODIS (1 km).' },
      { name: 'Bản đồ', text: 'Mỗi chấm là một điểm nhiệt. Đen = 0–12 giờ trước, xám = 12–24 giờ, xám nhạt = cũ hơn; chấm cam viền trắng có quầng sáng = lửa mạnh (FRP ≥ 20 MW). Rê chuột để xem giờ, tỉnh, loại thảm phủ và cường độ.' },
      MAP_LAYERS,
      { name: '"Đã được dự báo chưa?"', text: 'Trong các điểm nhiệt, bao nhiêu % rơi vào ô mà bản tin tối hôm trước xếp mức Thấp / Cảnh báo / Cao / Rất cao.' },
      { name: 'Theo lượt bay / Theo tỉnh', text: 'Gom điểm theo từng lần vệ tinh bay qua và theo tỉnh. Bấm một lượt bay để bản đồ bay tới.' },
    ],
    cautions: [
      HOTSPOT_NOTE,
      'Phần lớn điểm nhỏ (FRP dưới 5 MW) là đốt rẫy, đốt thực bì, đốt cỏ có chủ đích; nên báo chí thường không đưa tin. Chỉ đám cháy lớn, gây thiệt hại mới lên báo.',
      '"Cỏ, cây bụi thưa" là loại thảm phủ tại vị trí điểm, không có nghĩa rừng đã bị cháy. Vệ tinh cũng có thể báo nhầm (đất trống bị nung nóng, mái tôn, lò đốt).',
      'Mây dày che thì vệ tinh không thấy lửa: không có điểm nhiệt không có nghĩa là không có cháy.',
      'Muốn xác minh một điểm: dùng trang "Xác minh đa nguồn", hoặc mục Điểm cháy của Kiểm lâm (v2.pcccr.vn), hoặc bản đồ NASA FIRMS.',
    ],
  },
  'v4-provinces': {
    purpose: 'Bảng 34 tỉnh × 7 ngày tới, để biết tỉnh nào, ngày nào cần chuẩn bị lực lượng.',
    who: 'Lãnh đạo cấp tỉnh/vùng, điều phối lực lượng.',
    areas: [
      { name: 'Mỗi ô của bảng', text: 'Số trong ô = số ô lưới 0,1° của tỉnh vượt ngưỡng cảnh báo ngày đó. Màu = mức nguy cơ cao nhất trong tỉnh ngày đó (dù có thể chưa tới ngưỡng).' },
      { name: 'Cột "7 ngày"', text: 'Tổng số ô cảnh báo cả tuần.' },
      { name: 'Cột "KL ≥III"', text: 'Số ô có rừng mà cách tính truyền thống của Kiểm lâm (chỉ số Nesterov, mô phỏng, không phải bản tin chính thức) xếp cấp III trở lên, để đối chiếu.' },
    ],
    cautions: [
      RISK_SCALE,
      'Kiểm lâm thường xếp rất nhiều ô ở cấp ≥ III (hàng trăm ô); mô hình chọn lọc hơn nhiều. Trang "So với Kiểm lâm" chứng minh cách nào bắt cháy tốt hơn trên cùng diện tích.',
    ],
  },
  'v4-kiemlam': {
    purpose: 'Chứng minh bằng số liệu: nếu cùng cảnh báo một diện tích như nhau, mô hình bắt được nhiều ô điểm nhiệt rừng (VIIRS) hơn cách tính cấp cháy của Kiểm lâm (mô phỏng Nesterov) hay không.',
    who: 'Hội đồng đánh giá, cơ quan quản lý cân nhắc áp dụng.',
    areas: [
      { name: '3 chỉ số đầu trang', text: 'Bắt được nhiều hơn bao nhiêu khi cùng diện tích; cần bao nhiêu diện tích để bắt bằng Kiểm lâm; tỉ lệ cảnh báo đúng của mỗi bên.' },
      { name: 'Biểu đồ so sánh', text: 'Cho hai bên cảnh báo cùng số ô mỗi ngày, rồi đếm bao nhiêu % ô-ngày có cháy rừng thật (theo vệ tinh) nằm trong vùng cảnh báo.' },
      { name: 'Bảng theo tháng', text: 'Tháng nào Kiểm lâm mô phỏng báo nhiều mà ít ô có điểm nhiệt, tháng nào mô hình hơn/kém.' },
    ],
    cautions: [
      'So sánh trên dữ liệu kiểm tra (năm mô hình chưa từng thấy khi huấn luyện), điểm nhiệt rừng lấy từ vệ tinh VIIRS.',
      'Cấp Kiểm lâm ở đây được tính lại theo đúng công thức Nesterov (cấp I–V) mà Kiểm lâm dùng, trên các ô có rừng; không phải lấy bản tin đã phát hành của Kiểm lâm. Đã đối chiếu: danh sách tỉnh trùng gần như hoàn toàn với bản đồ cấp cháy của pcccr.vn.',
    ],
  },
  'v4-verify': {
    purpose: 'Trả lời câu hỏi "mô hình có đáng tin không?" bằng các phép đo trên dữ liệu mô hình chưa từng thấy và trên bản tin đã phát hành thật.',
    who: 'Hội đồng, chuyên gia đánh giá kỹ thuật.',
    areas: [
      { name: 'Cháy thật có được bắt không', text: 'Với các đám cháy đã xảy ra, dự báo trước 1 ngày có xếp ô đó vào vùng cảnh báo không, chia theo cỡ đám cháy.' },
      { name: 'Vì sao F1 thấp hơn bản cũ', text: 'Cùng một mô hình nhưng cách chấm khác (chấm nghiêm hơn, không rò rỉ tương lai) cho ra con số khác. Giải thích để không hiểu nhầm là mô hình kém đi.' },
      { name: 'PR-AUC theo tầm dự báo', text: 'Độ chính xác khi dự báo trước 1, 2, …, 7 ngày. Cao hơn = tốt hơn; so với đường "khí hậu" (đoán theo tần suất bình thường).' },
      { name: 'Vận hành thật', text: 'Các bản tin đã thực sự phát hành, mỗi sáng được chấm lại bằng vệ tinh. Đây là bằng chứng chạy thật, không phải thử nghiệm.' },
    ],
    cautions: [
      'F1, PR-AUC nhỏ (0,2–0,4) là bình thường với sự kiện hiếm như cháy rừng; điều quan trọng là cao hơn rõ so với mức "khí hậu" và so với cách của Kiểm lâm.',
    ],
  },
  'v4-hindcast': {
    purpose: 'Thử lại mô hình trên một ngày đã qua: che hết dữ liệu sau ngày đó, dự báo lại bằng mô hình lõi (không NWP), rồi so với điểm nhiệt rừng VIIRS. Để ai cũng tự kiểm chứng được, không phải tin lời.',
    who: 'Hội đồng, khách hàng muốn tự kiểm tra.',
    areas: [
      { name: 'Chọn ngày', text: 'Chọn ngày phát bản tin (as-of) và ngày cần dự báo, hoặc bấm một ví dụ có sẵn rồi bấm "Dự báo lại".' },
      { name: 'Bản đồ kết quả', text: 'Ô đỏ = mô hình cảnh báo; viền đen = 30 ô rủi ro nhất; chấm đen = nơi thật sự có cháy hôm đó.' },
      { name: 'Chỉ số', text: 'Số ô điểm nhiệt rừng VIIRS (ô 0,1° có ≥ 1 điểm nhiệt trên đất rừng, có thể gồm đốt thực bì; không phải số vụ báo chí); bao nhiêu nằm trong top 30; số ô cảnh báo trúng với P (precision) và R (recall); PR-AUC của ngày đó so với mức khí hậu.' },
      { name: 'So với Kiểm lâm (mô phỏng) cùng ngày', text: 'Cùng ngày đó, công thức Nesterov tái lập (không phải bản tin chính thức của Cục Kiểm lâm) bắt được bao nhiêu ô điểm nhiệt.' },
    ],
    cautions: [
      '"Che dữ liệu" nghĩa là mọi thông tin sau ngày as-of bị cắt bỏ thật sự trước khi dự báo, nên kết quả giống như dự báo được phát hành đúng ngày đó.',
      'Lần chạy đầu trên máy chủ có thể mất tới 1 phút.',
    ],
  },
  'v4-evaluation': {
    purpose: 'Trình bày bằng chứng đánh giá mô hình v5.0 + NWP cho hội đồng: kiến trúc thật, đường PR/ROC/hiệu chuẩn, so sánh công bằng với Kiểm lâm, vì sao không đổi sang bản trộn, và cách chấm có dung sai.',
    who: 'Hội đồng, người phản biện; bấm lần lượt 5 mục như các trang chiếu.',
    areas: [
      { name: '1. Mô hình & quy trình', text: 'Một LightGBM cho mỗi tầm dự báo + hiệu chuẩn isotonic, không phải ensemble. Cách chia dữ liệu, ghi chú tập test đã từng mở ở v6, các chỉ số chính và mốc so sánh.' },
      { name: '2. Đường cong', text: 'Precision–Recall có đánh dấu 4 điểm vận hành và Kiểm lâm; ROC so với khí hậu cháy; hiệu chuẩn xác suất. Nút Test/Val đổi tập.' },
      { name: '3. So với Kiểm lâm (mô phỏng)', text: 'Cùng lưới, cùng ngày, cùng nhãn, cùng số ô cảnh báo mỗi ngày với phương pháp Nesterov mô phỏng.' },
      { name: '4. Vì sao giữ v5.0', text: 'Các bản trộn tăng PR-AUC toàn quốc nhưng làm tụt ĐB sông Hồng, ĐBSCL, Đông Nam Bộ; vụ cháy báo chí có mốc ngẫu nhiên đặt cạnh.' },
      { name: '5. Chấm có dung sai', text: 'Tỷ lệ cảnh báo rơi gần đám cháy thật, luôn đặt cạnh mốc ngẫu nhiên và mốc lặp lại ô cháy hôm qua.' },
    ],
    cautions: [
      'Mọi số đọc từ một file chuẩn (reports/v6/stage2/eval_summary_canonical.json), trùng với báo cáo STAGE2_D0_D2.md.',
      'Kiểm lâm ở đây là mô phỏng phương pháp Nesterov, không phải bản tin chính thức của Cục Kiểm lâm.',
      'Thời tiết dự báo trong đánh giá là mô phỏng (ERA5 + sai số Open-Meteo), vì không lưu được bản dự báo của quá khứ.',
    ],
  },
  'v4-evalmap': {
    purpose: 'Cho xem trên một ngày thật trong test: VNFire đã cảnh báo ô nào trước 1 ngày, vệ tinh thấy cháy ở đâu, báo chí đưa tin vụ nào — và kéo ngưỡng để thấy đánh đổi giữa bắt nhiều và bắt đúng.',
    who: 'Người trình bày trước hội đồng; bấm một ngày minh hoạ là hiện ngay.',
    areas: [
      { name: 'Bản đồ', text: 'Đỏ viền đen = cảnh báo trúng; cam = cảnh báo nhưng vệ tinh không thấy cháy; viền xanh = bỏ sót; vàng nhạt = dưới ngưỡng. Chấm đen/xám = điểm VIIRS; chấm tím = vụ báo chí. Ba hộp chọn phía trên bật/tắt từng lớp.' },
      { name: 'Ngày minh hoạ', text: 'Mọi ngày test có vụ báo chí đã định vị và ngày nhiều cháy nhất mỗi năm (chọn theo quy tắc, không theo kết quả).' },
      { name: 'Ngưỡng cảnh báo', text: 'Kéo theo xác suất hoặc theo số ô/ngày; 4 nút là các điểm vận hành. Precision/Recall/F1 tính trên toàn tập đã chọn (test hoặc val), không chỉ một ngày.' },
      { name: 'Ngày đang xem', text: 'Số ô trúng / không thấy cháy / bỏ sót của riêng ngày đó, và vụ báo chí có nằm trong vùng cảnh báo không.' },
    ],
    cautions: [
      'Một ngày không đại diện cho cả năm: xem số trên toàn tập ở khung Ngưỡng cảnh báo.',
      '"Không thấy cháy" chưa chắc là báo nhầm: mây che, cháy nhỏ dưới tầm VIIRS, hoặc cháy ngoài lớp rừng.',
    ],
  },
  'v4-lookup': {
    purpose: 'Tra một vụ cháy cụ thể (trong danh mục, hoặc bất kỳ nơi + ngày nào): mô hình đã xếp nơi đó ở đâu 1, 2, 3 ngày trước, so với mốc chọn ngẫu nhiên; vệ tinh có thấy không; có tin báo không.',
    who: 'Hội đồng, khách hàng muốn tự kiểm tra một vụ mà họ biết.',
    areas: [
      { name: 'Danh mục / Nhập tự do', text: 'Chọn vụ trong danh mục (tin báo, vụ vệ tinh GFA), hoặc nhập xã/huyện/tỉnh, toạ độ, mã ô và một ngày.' },
      { name: 'Mô hình đã nói gì', text: 'Xác suất, hạng cả nước (1 = rủi ro nhất trong 2.793 ô), hạng trong tỉnh, tầng hiển thị (cảnh báo chính / top 5 % / top 10 %), và ô tốt nhất trong 9 ô quanh đó, cho v4.2 và v5.0.' },
      { name: 'Vì sao', text: 'Thời tiết, cấp Nesterov (Kiểm lâm mô phỏng) và lịch sử cháy của ô tại ngày as-of, kèm vài dòng lý do đơn giản.' },
      { name: 'Vệ tinh và tin báo', text: 'Điểm VIIRS/MODIS trong 10 km ± 1 ngày; ghi rõ khi vệ tinh không thấy. Vụ khác trong danh mục gần đó.' },
    ],
    cautions: [
      'Điểm là hindcast "che dữ liệu": chỉ dùng thông tin tới ngày as-of, không dùng dự báo thời tiết. Kết quả trùng với trang Che dữ liệu.',
      'Ngày trong 2012–2023 là năm mô hình đã học (trong mẫu) nên điểm lạc quan; 2024 dùng để chọn mô hình; từ 2025 là ngoài mẫu.',
      'Ô tốt nhất trong 9 ô luôn trông khá hơn ô chính xác: chọn bừa cũng được trung vị 7,4 % và 37 % khả năng lọt top 5 %.',
      'Link báo của catalog cũ chưa kiểm chứng được ẩn đi; tin Google News là tự động, chưa duyệt tay.',
      'Không có dữ liệu trước 01/03/2012 (vệ tinh VIIRS bắt đầu 20/01/2012).',
    ],
  },
  'v4-limits': {
    purpose: 'Nói thẳng mô hình yếu ở đâu, trên dữ liệu kiểm tra mà mô hình chưa từng thấy (2025 trở đi), và bản v5.0 đã sửa được gì, chưa sửa được gì.',
    who: 'Hội đồng, khách hàng muốn biết khi nào không nên dựa vào cảnh báo.',
    areas: [
      { name: 'Vụ cháy có hồ sơ (trái)', text: 'Từng vụ cháy lên báo hoặc được vệ tinh GFA khoanh vùng. "Top x%" = ô của vụ cháy đứng trong x% ô rủi ro nhất cả nước theo dự báo trước 1 ngày; số nhỏ là tốt. So cùng cách xếp hạng với cấp cháy Kiểm lâm và với tần suất cháy bình thường (khí hậu).' },
      { name: 'Theo vùng (phải, trên)', text: 'So bản cũ v4.2 với bản hiện hành trên cùng dữ liệu kiểm tra. % cháy = phần của vùng trong tổng số ô-ngày cháy. Bắt được = % ô-ngày cháy của vùng nằm trong vùng cảnh báo (xanh: tăng, cam: giảm). Đúng/cảnh báo = trong các ô được cảnh báo, bao nhiêu % có điểm nhiệt rừng. Dòng tô đỏ: vùng nhiều cháy nhưng bắt được dưới 10%.' },
      { name: 'Vì sao (phải, dưới)', text: 'Bốn nguyên nhân chính rút từ báo cáo chẩn đoán reports/v5/DIAGNOSIS.md; khung xám tóm tắt v5.0 đã sửa được gì, đổi lại mất gì và còn gì chưa sửa (reports/v5/RELEASE_V5.md).' },
    ],
    cautions: [
      'Vụ báo chí có vị trí cấp xã/huyện, không phải toạ độ đám cháy, nên hạng tính trên ô chứa vị trí đó.',
      'Mô hình học từ điểm nhiệt vệ tinh; nơi mây che nhiều (miền Bắc mùa xuân) thì cả nhãn huấn luyện lẫn cảnh báo đều kém tin cậy hơn.',
    ],
  },
  'multi-verify': {
    purpose: 'Khi có tin báo cháy (ảnh, vị trí), kiểm tra chéo bằng nhiều nguồn độc lập để kết luận có cháy thật không.',
    who: 'Cán bộ trực nhận tin báo từ người dân, camera, flycam.',
    areas: [
      { name: 'Ô nhập liệu', text: 'Tải ảnh (lấy vị trí, giờ chụp từ ảnh nếu có) hoặc nhập vĩ độ/kinh độ và giờ. Có thể thêm số đo cảm biến.' },
      { name: 'Kết luận chung', text: 'Chỉ kết luận "xác nhận cháy" khi ít nhất 2 nguồn độc lập cùng phát hiện.' },
      { name: 'Thẻ từng nguồn', text: 'Mỗi nguồn (ảnh, điểm nhiệt vệ tinh, khí dung khói, dự báo nguy cơ…) chạy riêng, ghi rõ kết quả, độ tin cậy và khi nào thiếu dữ liệu.' },
    ],
    cautions: [
      '"Chưa có bằng chứng" không có nghĩa là chắc chắn không cháy (ví dụ mây che vệ tinh, cháy quá nhỏ).',
    ],
  },
  'smoke-verify': {
    purpose: 'Nhận diện cột khói và ngọn lửa trong ảnh camera/flycam bằng AI, để lọc tin báo nhầm (sương mù, mây thấp).',
    who: 'Cán bộ xem ảnh từ camera giám sát hoặc ảnh người dân gửi.',
    areas: [
      { name: 'Ảnh mẫu / tải ảnh', text: 'Bấm một ảnh minh hoạ hoặc tải ảnh của bạn.' },
      { name: 'Kết quả', text: 'Xác suất có khói, có lửa, tỉ lệ nền rừng trong ảnh, mức cảnh báo và việc nên làm.' },
    ],
    cautions: [
      'Ảnh mẫu là ảnh minh hoạ tổng hợp để thử luồng xử lý, không phải ảnh vụ cháy thật.',
      'Lần đầu cần khoảng 2 phút để nạp mô hình.',
    ],
  },
  glossary: {
    purpose: 'Tra cứu ý nghĩa các thuật ngữ, chỉ số và công thức dùng trong hệ thống.',
    who: 'Bất kỳ ai gặp thuật ngữ lạ.',
    areas: [{ name: 'Danh mục', text: 'Chỉ số đánh giá mô hình, chỉ số thời tiết cháy rừng (FWI, Nesterov…), khí dung, độ bất định.' }],
    cautions: [],
  },
  'tactical-map': {
    purpose: 'Phiên bản mô hình cũ (v3): bản đồ nguy cơ cháy hiện tại và +24/48/72 giờ, giữ lại để đối chiếu với mô hình hiện hành v5.0.',
    who: 'Người muốn so sánh hai thế hệ mô hình.',
    areas: [
      { name: 'Dải điều khiển', text: 'Dữ liệu lịch sử (chọn ngày cũ) hoặc Trực tuyến; chọn tầm dự báo Kênh A (hiện tại) / +24 / +48 / +72 giờ.' },
      { name: '4 thẻ mức cảnh báo', text: 'Số ô ở từng mức; bấm để lọc bản đồ.' },
      { name: 'Bản đồ và bảng chi tiết ô', text: 'Bấm một ô để xem xác suất, khoảng tin cậy (Conformal) và lý do chính.' },
    ],
    cautions: ['Đây là mô hình cũ, chỉ dùng để đối chiếu. Số liệu vận hành chính thức là của v5.0.'],
  },
  'topk-watchlist': {
    purpose: 'Phiên bản mô hình cũ (v3): xếp hạng ô rủi ro để phân bổ tuần tra, kèm danh sách theo dõi riêng.',
    who: 'Người muốn so sánh hai thế hệ mô hình.',
    areas: [
      { name: 'Danh sách theo dõi riêng', text: 'Các ô bạn ghim (lưu trên trình duyệt).' },
      { name: 'Bảng Top-K', text: 'Xếp ô theo xác suất cháy, kèm độ tin cậy Conformal, khí dung CAMS, tỉ lệ rừng và lý do chính.' },
    ],
    cautions: ['Đây là mô hình cũ, chỉ dùng để đối chiếu. Số liệu vận hành chính thức là của v5.0.'],
  },
  metrics: {
    purpose: 'Phiên bản mô hình cũ (v3): các chỉ số hiệu năng đã báo cáo trước đây.',
    who: 'Người muốn so sánh hai thế hệ mô hình.',
    areas: [{ name: 'Bảng và biểu đồ', text: 'Hiệu năng trên dữ liệu ngoài thời gian huấn luyện.' }],
    cautions: ['Cách chấm của v3 dễ dãi hơn mô hình hiện hành, nên con số v3 trông cao hơn. Xem giải thích ở trang "Kiểm chứng số liệu" (v5.0).'],
  },
  'real-fires': {
    purpose: 'Phiên bản mô hình cũ (v3): đối chứng với các vụ cháy rừng lớn có báo chí đưa tin.',
    who: 'Người muốn so sánh hai thế hệ mô hình.',
    areas: [{ name: 'Danh sách vụ cháy', text: 'Mỗi vụ cháy lớn: mô hình v3 có xếp vùng đó vào nguy cơ cao không.' }],
    cautions: ['Đây là mô hình cũ, chỉ dùng để đối chiếu.'],
  },
}

export function PageGuideDrawer({ tab, title, open, onClose }: { tab: TabId; title: string; open: boolean; onClose: () => void }) {
  const g = PAGE_GUIDES[tab]
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && onClose()
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])
  if (!open || !g) return null
  return (
    <div className="fixed inset-0 z-[1000] flex justify-end bg-slate-900/30 backdrop-blur-[2px]" onClick={onClose}>
      <aside
        className="flex h-full w-[440px] max-w-[92vw] flex-col bg-white shadow-2xl"
        onClick={(e) => e.stopPropagation()}
        role="dialog"
        aria-label={`Hướng dẫn trang ${title}`}
      >
        <header className="flex items-start justify-between gap-3 bg-gradient-to-r from-[#065F46] to-[#0F766E] px-5 py-4 text-white">
          <div>
            <div className="text-[11px] font-semibold uppercase tracking-wider text-emerald-100/90">Hướng dẫn trang</div>
            <h2 className="text-lg font-extrabold leading-tight">{title}</h2>
          </div>
          <button type="button" onClick={onClose} className="rounded-lg p-1 hover:bg-white/15" aria-label="Đóng">
            <X className="h-5 w-5" />
          </button>
        </header>
        <div className="min-h-0 flex-1 space-y-4 overflow-y-auto px-5 py-4 text-[13px] leading-relaxed text-[#1E293B]">
          <section className="rounded-xl bg-emerald-50 px-3.5 py-3 ring-1 ring-emerald-100">
            <h3 className="mb-1 flex items-center gap-1.5 text-xs font-bold uppercase tracking-wide text-emerald-700">
              <Target className="h-4 w-4" /> Trang này để làm gì
            </h3>
            <p className="font-medium">{g.purpose}</p>
            <p className="mt-1 text-[12px] text-[#475569]">Dành cho: {g.who}</p>
          </section>
          <section>
            <h3 className="mb-1.5 flex items-center gap-1.5 text-xs font-bold uppercase tracking-wide text-sky-700">
              <BookOpenCheck className="h-4 w-4" /> Các khu vực trên trang
            </h3>
            <ol className="space-y-2">
              {g.areas.map((a, i) => (
                <li key={a.name} className="flex gap-2.5">
                  <span className="mt-0.5 flex h-5 w-5 shrink-0 items-center justify-center rounded-full bg-sky-100 text-[11px] font-bold text-sky-700">{i + 1}</span>
                  <div>
                    <div className="font-semibold">{a.name}</div>
                    <div className="text-[#475569]">{a.text}</div>
                  </div>
                </li>
              ))}
            </ol>
          </section>
          {g.cautions.length > 0 && (
            <section className="rounded-xl bg-amber-50 px-3.5 py-3 ring-1 ring-amber-200">
              <h3 className="mb-1 flex items-center gap-1.5 text-xs font-bold uppercase tracking-wide text-amber-700">
                <AlertTriangle className="h-4 w-4" /> Lưu ý để không hiểu nhầm
              </h3>
              <ul className="list-disc space-y-1 pl-4 text-[#78350F]">
                {g.cautions.map((c) => <li key={c}>{c}</li>)}
              </ul>
            </section>
          )}
        </div>
        <footer className="border-t border-[#E2E8F0] px-5 py-2.5 text-[11px] text-[#64748B]">
          Rê chuột vào biểu tượng <Info className="inline h-3 w-3" /> cạnh tiêu đề mỗi khung để xem giải thích ngắn. Nhấn Esc để đóng.
        </footer>
      </aside>
    </div>
  )
}
