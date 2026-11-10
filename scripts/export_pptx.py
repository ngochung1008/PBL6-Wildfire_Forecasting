"""
PBL6 Wildfire Forecasting - Academic Slide Deck Generator (PPTX)
Generates high-definition, academic light-themed presentation for thesis defense.
Saves to reports/Bao_Cao_Mo_Hinh_PBL6.pptx
"""

import os
import json
from pathlib import Path
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.enum.shapes import MSO_SHAPE

# -----------------------------------------------------------------------------
# 1. COLOR PALETTE & STYLING CONSTANTS (Clean Academic Light Theme)
# -----------------------------------------------------------------------------
BG_COLOR = RGBColor(248, 250, 252)         # #F8FAFC (Light slate canvas)
WHITE = RGBColor(255, 255, 255)            # #FFFFFF (Card background)
BORDER_GRAY = RGBColor(226, 232, 240)      # #E2E8F0 (Subtle borders)
BORDER_LIGHT = RGBColor(241, 245, 249)     # #F1F5F9 (Muted borders)

TEXT_TITLE = RGBColor(15, 23, 42)          # #0F172A (Deep Slate 900)
TEXT_BODY = RGBColor(51, 65, 85)           # #334155 (Slate 700)
TEXT_MUTED = RGBColor(100, 116, 139)       # #64748B (Slate 500)
TEXT_LIGHT = RGBColor(148, 163, 184)       # #94A3B8 (Slate 400)

NAVY = RGBColor(30, 64, 175)               # #1E40AF (Academic Navy)
NAVY_LIGHT = RGBColor(239, 246, 255)       # #EFF6FF (Navy tint)
NAVY_BORDER = RGBColor(191, 219, 254)      # #BFDBFE

EMERALD = RGBColor(5, 150, 105)            # #059669 (Metric Success > 90%)
EMERALD_BG = RGBColor(236, 253, 245)       # #ECFDF5
EMERALD_BORDER = RGBColor(167, 243, 208)   # #A7F3D0

FIRE_ORANGE = RGBColor(234, 88, 12)        # #EA580C (Fire Alert)
FIRE_BG = RGBColor(255, 247, 237)          # #FFF7ED
FIRE_BORDER = RGBColor(254, 215, 170)      # #FED7AA

RED_ACCENT = RGBColor(220, 38, 38)         # #DC2626
RED_BG = RGBColor(254, 242, 242)           # #FEF2F2
RED_BORDER = RGBColor(254, 202, 202)

FONT_HEADING = "Segoe UI"
FONT_BODY = "Segoe UI"
FONT_MONO = "Consolas"

# -----------------------------------------------------------------------------
# 2. HELPER FUNCTIONS FOR SHAPES, TEXT, AND CARDS
# -----------------------------------------------------------------------------
def set_shape_flat(shape, fill_color, line_color=None, line_width=1):
    """Style a shape with solid fill and border."""
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill_color
    if line_color:
        shape.line.color.rgb = line_color
        shape.line.width = Pt(line_width)
    else:
        shape.line.fill.background()

def add_header(slide, slide_num, title, subtitle=None):
    """Add standard academic defense header with breadcrumb and slide number."""
    top_bar = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), Inches(0.4), Inches(11.733), Inches(0.04))
    set_shape_flat(top_bar, NAVY)

    badge = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.8), Inches(0.55), Inches(1.1), Inches(0.35))
    set_shape_flat(badge, NAVY_LIGHT, NAVY_BORDER, 1)
    tf = badge.text_frame
    tf.word_wrap = False
    tf.margin_top = tf.margin_bottom = tf.margin_left = tf.margin_right = 0
    p = tf.paragraphs[0]
    p.text = f"SLIDE {slide_num:02d}"
    p.font.name = FONT_BODY
    p.font.size = Pt(11)
    p.font.bold = True
    p.font.color.rgb = NAVY
    p.alignment = PP_ALIGN.CENTER

    tb = slide.shapes.add_textbox(Inches(2.05), Inches(0.48), Inches(7.5), Inches(0.5))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_top = tf.margin_bottom = tf.margin_left = tf.margin_right = 0
    p = tf.paragraphs[0]
    p.text = title
    p.font.name = FONT_HEADING
    p.font.size = Pt(18)
    p.font.bold = True
    p.font.color.rgb = TEXT_TITLE

    if subtitle:
        sub_tb = slide.shapes.add_textbox(Inches(9.6), Inches(0.55), Inches(2.933), Inches(0.35))
        sub_tf = sub_tb.text_frame
        sub_tf.word_wrap = False
        sub_tf.margin_top = sub_tf.margin_bottom = sub_tf.margin_left = sub_tf.margin_right = 0
        p = sub_tf.paragraphs[0]
        p.text = subtitle
        p.font.name = FONT_MONO
        p.font.size = Pt(10)
        p.font.bold = True
        p.font.color.rgb = TEXT_MUTED
        p.alignment = PP_ALIGN.RIGHT

def add_footer(slide, current_idx, total_slides=9):
    """Add minimal academic footer."""
    tb = slide.shapes.add_textbox(Inches(0.8), Inches(7.0), Inches(9.0), Inches(0.3))
    tf = tb.text_frame
    tf.word_wrap = False
    tf.margin_top = tf.margin_bottom = tf.margin_left = tf.margin_right = 0
    p = tf.paragraphs[0]
    p.text = "PBL6 • ĐH Bách Khoa - ĐHĐN | Hệ Thống Dự Báo Nguy Cơ Cháy Rừng Không Gian - Thời Gian (2021–2025)"
    p.font.name = FONT_BODY
    p.font.size = Pt(9.5)
    p.font.color.rgb = TEXT_MUTED

    num_tb = slide.shapes.add_textbox(Inches(10.5), Inches(7.0), Inches(2.0), Inches(0.3))
    num_tf = num_tb.text_frame
    num_tf.word_wrap = False
    num_tf.margin_top = num_tf.margin_bottom = num_tf.margin_left = num_tf.margin_right = 0
    p2 = num_tf.paragraphs[0]
    p2.text = f"{current_idx:02d} / {total_slides:02d}"
    p2.font.name = FONT_MONO
    p2.font.size = Pt(10)
    p2.font.bold = True
    p2.font.color.rgb = NAVY
    p2.alignment = PP_ALIGN.RIGHT

def create_card(slide, left, top, width, height, bg_color=WHITE, border_color=BORDER_GRAY, border_width=1):
    """Create a rounded card container."""
    card = slide.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, left, top, width, height)
    set_shape_flat(card, bg_color, border_color, border_width)
    return card

# -----------------------------------------------------------------------------
# 3. SLIDE BUILDERS (9 ACADEMIC DEFENSE SLIDES)
# -----------------------------------------------------------------------------
def build_slide_1(prs):
    """Slide 1: Title & Executive Overview."""
    blank_layout = prs.slide_layouts[6]
    slide = prs.slides.add_slide(blank_layout)

    main_card = create_card(slide, Inches(0.8), Inches(0.6), Inches(11.733), Inches(6.3), WHITE, BORDER_GRAY, 1.5)

    tag_box = slide.shapes.add_textbox(Inches(1.2), Inches(0.9), Inches(10.9), Inches(0.4))
    tf = tag_box.text_frame
    p = tf.paragraphs[0]
    p.text = "ĐỒ ÁN TỐT NGHIỆP / PBL6  •  KHOA CÔNG NGHỆ THÔNG TIN  •  TRƯỜNG ĐẠI HỌC BÁCH KHOA - ĐHĐN"
    p.font.name = FONT_BODY
    p.font.size = Pt(11)
    p.font.bold = True
    p.font.color.rgb = NAVY

    t_box = slide.shapes.add_textbox(Inches(1.2), Inches(1.35), Inches(10.9), Inches(1.2))
    tf = t_box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "Dự Báo Nguy Cơ Cháy Rừng Không Gian - Thời Gian"
    p.font.name = FONT_HEADING
    p.font.size = Pt(28)
    p.font.bold = True
    p.font.color.rgb = TEXT_TITLE

    p2 = tf.add_paragraph()
    p2.text = "Spatio-Temporal Wildfire Forecasting Tại Việt Nam (2021–2025)"
    p2.font.name = FONT_HEADING
    p2.font.size = Pt(20)
    p2.font.bold = True
    p2.font.color.rgb = FIRE_ORANGE

    desc_box = slide.shapes.add_textbox(Inches(1.2), Inches(2.65), Inches(10.9), Inches(0.9))
    tf = desc_box.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = (
        "Giải pháp mô hình hóa đa tầng Hybrid Ensemble (LightGBM + ST_CNN_BiLSTM) kết hợp chuẩn "
        "đánh giá viễn thám Spatial-Tolerance (r = 1 grid cell ~30km) trên chuỗi dữ liệu vệ tinh & khí tượng "
        "5 năm toàn quốc, giải quyết triệt để bài toán mất cân bằng cực đoan và hiệu ứng phạt kép."
    )
    p.font.name = FONT_BODY
    p.font.size = Pt(12)
    p.font.color.rgb = TEXT_BODY

    card1 = create_card(slide, Inches(1.2), Inches(3.7), Inches(3.45), Inches(1.9), WHITE, NAVY, 2)
    tb = slide.shapes.add_textbox(Inches(1.4), Inches(3.85), Inches(3.05), Inches(1.6))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "QUY MÔ DỮ LIỆU KIỂM ĐỊNH"
    p.font.size = Pt(9.5)
    p.font.bold = True
    p.font.color.rgb = TEXT_MUTED
    p2 = tf.add_paragraph()
    p2.text = "825,240 dòng"
    p2.font.size = Pt(22)
    p2.font.bold = True
    p2.font.color.rgb = NAVY
    p3 = tf.add_paragraph()
    p3.text = "460 ô rừng 0.25° x 1,794 ngày liên tục, 39 đặc trưng khí hậu & không gian."
    p3.font.size = Pt(9.5)
    p3.font.color.rgb = TEXT_BODY

    card2 = create_card(slide, Inches(4.94), Inches(3.7), Inches(3.45), Inches(1.9), WHITE, EMERALD, 2)
    tb = slide.shapes.add_textbox(Inches(5.14), Inches(3.85), Inches(3.05), Inches(1.6))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "ĐỘ CHÍNH XÁC KHÔNG GIAN (TEST 2025)"
    p.font.size = Pt(9.5)
    p.font.bold = True
    p.font.color.rgb = TEXT_MUTED
    p2 = tf.add_paragraph()
    p2.text = "79.93% Sp.F1*"
    p2.font.size = Pt(22)
    p2.font.bold = True
    p2.font.color.rgb = EMERALD
    p3 = tf.add_paragraph()
    p3.text = "Sp.ROC-AUC đạt 97.09%, Sp.Accuracy 94.07%, triệt tiêu phạt kép."
    p3.font.size = Pt(9.5)
    p3.font.color.rgb = TEXT_BODY

    card3 = create_card(slide, Inches(8.68), Inches(3.7), Inches(3.45), Inches(1.9), WHITE, FIRE_ORANGE, 2)
    tb = slide.shapes.add_textbox(Inches(8.88), Inches(3.85), Inches(3.05), Inches(1.6))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = "MỤC TIÊU TÁC CHIẾN THỰC ĐỊA"
    p.font.size = Pt(9.5)
    p.font.bold = True
    p.font.color.rgb = TEXT_MUTED
    p2 = tf.add_paragraph()
    p2.text = "72 Giờ (Window 3D)"
    p2.font.size = Pt(22)
    p2.font.bold = True
    p2.font.color.rgb = FIRE_ORANGE
    p3 = tf.add_paragraph()
    p3.text = "Dự báo sớm 3 ngày tới, bắt trúng 89.54% số vụ cháy rừng thực tế."
    p3.font.size = Pt(9.5)
    p3.font.color.rgb = TEXT_BODY

    meta_box = slide.shapes.add_textbox(Inches(1.2), Inches(5.85), Inches(10.9), Inches(0.4))
    tf = meta_box.text_frame
    p = tf.paragraphs[0]
    p.text = "Nhóm Thực Hiện: Nguyễn Ngọc Hùng & Nhóm Đề tài PBL6   |   Hạ Tầng: Modal Cloud GPU Tesla T4 (AMP FP16)   |   Học kỳ 1, 2026-2027"
    p.font.size = Pt(10)
    p.font.color.rgb = TEXT_MUTED

    add_footer(slide, 1)

def build_slide_2(prs):
    """Slide 2: Data Sources, Multi-Modal Feature Engineering & Target Labels (NEW)."""
    blank_layout = prs.slide_layouts[6]
    slide = prs.slides.add_slide(blank_layout)
    add_header(slide, 2, "Nguồn Dữ Liệu Đa Nguồn, Không Gian Đặc Trưng & Cơ Chế Gán Nhãn", "Multi-Modal • 39 Features • 460 Cells")

    col_width = Inches(3.75)
    col_gap = Inches(0.24)
    col_top = Inches(1.3)
    col_h = Inches(4.4)

    # Col 1: Raw Sources
    card1 = create_card(slide, Inches(0.8), col_top, col_width, col_h, WHITE, BORDER_GRAY, 1)
    acc1 = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), col_top, col_width, Inches(0.06))
    set_shape_flat(acc1, NAVY)

    tb1 = slide.shapes.add_textbox(Inches(1.0), Inches(1.5), Inches(3.35), Inches(4.0))
    tf1 = tb1.text_frame
    tf1.word_wrap = True
    p = tf1.paragraphs[0]
    p.text = "1. NGUỒN DỮ LIỆU GỐC"
    p.font.size = Pt(13)
    p.font.bold = True
    p.font.color.rgb = NAVY

    sources = [
        ("• Khí tượng GFS (NOAA):", "Dự báo 0.25° run 00 UTC, bước +9h đến +33h (16:00 ngày t đến 16:00 hôm sau)."),
        ("• Vệ tinh viễn thám (NASA):", "MODIS Terra/Aqua (NDVI/EVI chu kỳ 16 ngày, độ trễ 8 ngày chống Look-ahead)."),
        ("• Thảm phủ & Mất rừng:", "ESA WorldCover 2021 (10m) & Hansen Global Forest Change 2001-2020 (UMD)."),
        ("• Địa hình & Dân cư:", "NASA SRTM DEM 30m (độ cao, độ dốc), GHSL & OpenStreetMap."),
        ("• Khí hậu cháy nền:", "Global Fire Atlas (GFA 2003-2020) cung cấp phân bố rủi ro nền lịch sử.")
    ]
    for s_title, s_desc in sources:
        p_t = tf1.add_paragraph()
        p_t.text = s_title
        p_t.font.size = Pt(10.5)
        p_t.font.bold = True
        p_t.font.color.rgb = TEXT_TITLE
        p_t.space_before = Pt(3)
        p_d = tf1.add_paragraph()
        p_d.text = f"  {s_desc}"
        p_d.font.size = Pt(9.5)
        p_d.font.color.rgb = TEXT_BODY

    # Col 2: Engineered Features (39 features)
    card2 = create_card(slide, Inches(0.8) + col_width + col_gap, col_top, col_width, col_h, WHITE, BORDER_GRAY, 1)
    acc2 = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8) + col_width + col_gap, col_top, col_width, Inches(0.06))
    set_shape_flat(acc2, RGBColor(79, 70, 229))

    tb2 = slide.shapes.add_textbox(Inches(0.8) + col_width + col_gap + Inches(0.2), Inches(1.5), Inches(3.35), Inches(4.0))
    tf2 = tb2.text_frame
    tf2.word_wrap = True
    p = tf2.paragraphs[0]
    p.text = "2. KHÔNG GIAN ĐẶC TRƯNG (39 COLS)"
    p.font.size = Pt(13)
    p.font.bold = True
    p.font.color.rgb = RGBColor(79, 70, 229)

    groups = [
        ("• Khí tượng & FWI Canada (12):", "rh_min, rh_mean, t2m_max, vpd_mean, vpd_max, dswrf, tcdc_mean, ffmc, isi, dmc, dc, bui."),
        ("• Động lực tích lũy hạn hán (10):", "rain_3d, rain_9d_sum, rh_drop_vs_7d, rh_min_rolling_7d_mean, vpd_rolling_3d_mean, aridity_index,..."),
        ("• Thảm phủ & Địa hình (7):", "slope_mean, tree_cover_mean, forest_loss_ratio, sin_doy, cos_doy, vietnam_fraction,..."),
        ("• Lịch sử & Láng giềng Queen's 8 (10):", "neighbor_fire_prev_3d, neighbor_rh_min_mean, neighbor_ffmc_mean, fire_history_7d,...")
    ]
    for g_title, g_desc in groups:
        p_t = tf2.add_paragraph()
        p_t.text = g_title
        p_t.font.size = Pt(10.5)
        p_t.font.bold = True
        p_t.font.color.rgb = TEXT_TITLE
        p_t.space_before = Pt(3)
        p_d = tf2.add_paragraph()
        p_d.text = f"  {g_desc}"
        p_d.font.name = FONT_MONO
        p_d.font.size = Pt(9)
        p_d.font.color.rgb = TEXT_BODY

    # Col 3: Target Formulation
    card3 = create_card(slide, Inches(0.8) + (col_width + col_gap)*2, col_top, col_width, col_h, WHITE, BORDER_GRAY, 1)
    acc3 = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8) + (col_width + col_gap)*2, col_top, col_width, Inches(0.06))
    set_shape_flat(acc3, FIRE_ORANGE)

    tb3 = slide.shapes.add_textbox(Inches(0.8) + (col_width + col_gap)*2 + Inches(0.2), Inches(1.5), Inches(3.35), Inches(4.0))
    tf3 = tb3.text_frame
    tf3.word_wrap = True
    p = tf3.paragraphs[0]
    p.text = "3. CƠ CHẾ GÁN NHÃN MỤC TIÊU"
    p.font.size = Pt(13)
    p.font.bold = True
    p.font.color.rgb = FIRE_ORANGE

    labels_info = [
        ("• Nguồn nhãn mặt đất:", "NASA FIRMS MODIS Active Fire (MOD14/MYD14 ban ngày)."),
        ("• Mặt nạ lọc rừng nghiêm ngặt:", "Lọc theo ESA WorldCover (lớp 10, 95); triệt tiêu 100% điểm đốt rơm rạ nông nghiệp & khu dân cư."),
        ("• Nhãn đơn ngày (target_fire):", "Y = 1 nếu ô rừng có điểm cháy bùng phát; Y = 0 nếu không có."),
        ("• Cửa sổ nguy cơ 72h (target_fire_3d):", "Y = 1 nếu có cháy trong 3 ngày tới (t -> t+2); chỉ gán 0 khi có >= 2/3 ngày quan sát vệ tinh không mây.")
    ]
    for l_title, l_desc in labels_info:
        p_t = tf3.add_paragraph()
        p_t.text = l_title
        p_t.font.size = Pt(10.5)
        p_t.font.bold = True
        p_t.font.color.rgb = TEXT_TITLE
        p_t.space_before = Pt(3)
        p_d = tf3.add_paragraph()
        p_d.text = f"  {l_desc}"
        p_d.font.size = Pt(9.5)
        p_d.font.color.rgb = TEXT_BODY

    # Bottom Banner
    bot_card = create_card(slide, Inches(0.8), Inches(5.85), Inches(11.733), Inches(0.9), WHITE, BORDER_GRAY, 1)
    tb_bot = slide.shapes.add_textbox(Inches(1.0), Inches(5.95), Inches(11.333), Inches(0.7))
    tf_bot = tb_bot.text_frame
    tf_bot.word_wrap = True
    p = tf_bot.paragraphs[0]
    p.text = "Quy Trình Nạp Dữ Liệu Hai Luồng Chuẩn Hóa (Dual-Stream Ingestion):"
    p.font.size = Pt(11)
    p.font.bold = True
    p.font.color.rgb = NAVY
    p2 = tf_bot.add_paragraph()
    p2.text = "Luồng GBDT (LightGBM) nạp ma trận bảng phẳng 39 đặc trưng tức thời; luồng Deep Learning (BiLSTM) nạp ma trận 3D Tensor (Batch, SeqLen=14, Features=39) theo chuỗi trượt 14 ngày lịch sử."
    p2.font.size = Pt(10)
    p2.font.color.rgb = TEXT_BODY

    add_footer(slide, 2)

def build_slide_3(prs):
    """Slide 3: Data Matrix & Extreme Class Imbalance (Previous Slide 2)."""
    blank_layout = prs.slide_layouts[6]
    slide = prs.slides.add_slide(blank_layout)
    add_header(slide, 3, "Bản Chất Dữ Liệu & Thách Thức Mất Cân Bằng Cực Đoan", "Dataset: 825,240 rows x 50 cols")

    col_width = Inches(3.75)
    col_gap = Inches(0.24)
    col_top = Inches(1.3)
    col_h = Inches(4.4)

    card1 = create_card(slide, Inches(0.8), col_top, col_width, col_h, WHITE, BORDER_GRAY, 1)
    accent1 = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), col_top, col_width, Inches(0.06))
    set_shape_flat(accent1, NAVY)
    
    tb1 = slide.shapes.add_textbox(Inches(1.0), Inches(1.5), Inches(3.35), Inches(4.0))
    tf1 = tb1.text_frame
    tf1.word_wrap = True
    p = tf1.paragraphs[0]
    p.text = "MA TRẬN LƯỚI TOÀN QUỐC"
    p.font.size = Pt(13)
    p.font.bold = True
    p.font.color.rgb = NAVY

    details = [
        ("• Số ô rừng chuẩn hóa:", "460 ô (0.25° ~ 28km)"),
        ("• Chuỗi thời gian thu thập:", "1,794 ngày (5 năm)"),
        ("• Tổng số dòng quan sát:", "825,240 mẫu"),
        ("• Mẫu hợp lệ sau lọc:", "731,033 mẫu"),
        ("• Dòng khuyết do mây vệ tinh:", "94,207 dòng (11.4%)"),
        ("• Không gian đặc trưng:", "39 features (17 base + 22 lags)")
    ]
    for lbl, val in details:
        p_lbl = tf1.add_paragraph()
        p_lbl.text = f"{lbl} {val}"
        p_lbl.font.size = Pt(10.5)
        p_lbl.font.color.rgb = TEXT_BODY
        p_lbl.space_before = Pt(4)

    p_note = tf1.add_paragraph()
    p_note.text = "\n💡 Lưới 0.25° bao trọn toàn bộ các vùng sinh thái rừng trọng điểm Bắc Bộ, Tây Nguyên, Nam Trung Bộ và Nam Bộ."
    p_note.font.size = Pt(9.5)
    p_note.font.color.rgb = TEXT_MUTED

    card2 = create_card(slide, Inches(0.8) + col_width + col_gap, col_top, col_width, col_h, WHITE, BORDER_GRAY, 1)
    accent2 = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8) + col_width + col_gap, col_top, col_width, Inches(0.06))
    set_shape_flat(accent2, FIRE_ORANGE)

    tb2 = slide.shapes.add_textbox(Inches(0.8) + col_width + col_gap + Inches(0.2), Inches(1.5), Inches(3.35), Inches(4.0))
    tf2 = tb2.text_frame
    tf2.word_wrap = True
    p = tf2.paragraphs[0]
    p.text = "MẤT CÂN BẰNG NHÃN LỚP"
    p.font.size = Pt(13)
    p.font.bold = True
    p.font.color.rgb = FIRE_ORANGE

    p2 = tf2.add_paragraph()
    p2.text = "Dự Báo 1 Ngày Đơn Lẻ (Single-day):"
    p2.font.size = Pt(11)
    p2.font.bold = True
    p2.font.color.rgb = RED_ACCENT
    p2.space_before = Pt(6)

    p3 = tf2.add_paragraph()
    p3.text = "Tỷ lệ 1 : 32.89 (Chỉ ~2.95% mẫu dương)\nDẫn tới suy thoái mô hình (Trivial all-zeros classifier) nếu áp dụng hàm mất mát chuẩn."
    p3.font.size = Pt(10)
    p3.font.color.rgb = TEXT_BODY

    p4 = tf2.add_paragraph()
    p4.text = "\nCửa Sổ 3 Ngày (Window 3D):"
    p4.font.size = Pt(11)
    p4.font.bold = True
    p4.font.color.rgb = EMERALD
    p4.space_before = Pt(6)

    p5 = tf2.add_paragraph()
    p5.text = "Tỷ lệ 1 : 12.42 (7.45% - 9.75% mẫu dương)\nKhôi phục độ dốc gradient và đảm bảo đủ mẫu cháy học sâu trong mùa khô hạn khốc liệt."
    p5.font.size = Pt(10)
    p5.font.color.rgb = TEXT_BODY

    card3 = create_card(slide, Inches(0.8) + (col_width + col_gap)*2, col_top, col_width, col_h, WHITE, BORDER_GRAY, 1)
    accent3 = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8) + (col_width + col_gap)*2, col_top, col_width, Inches(0.06))
    set_shape_flat(accent3, EMERALD)

    tb3 = slide.shapes.add_textbox(Inches(0.8) + (col_width + col_gap)*2 + Inches(0.2), Inches(1.5), Inches(3.35), Inches(4.0))
    tf3 = tb3.text_frame
    tf3.word_wrap = True
    p = tf3.paragraphs[0]
    p.text = "PHÂN TÁCH THỜI GIAN OUT-OF-TIME"
    p.font.size = Pt(13)
    p.font.bold = True
    p.font.color.rgb = EMERALD

    splits = [
        ("1. Tập Huấn Luyện (≤ 2023):", "464,906 mẫu (31,186 cháy, 6.71%). Z-score và Imputation CHỈ fit trên tập này."),
        ("2. Tập Hiệu Chuẩn (2024):", "165,284 mẫu (13,468 cháy, 8.15%). Dùng chọn checkpoint và tìm 3 ngưỡng tối ưu."),
        ("3. Tập Đánh Giá Mù (≥ 2025):", "100,843 mẫu (9,837 cháy, 9.75%). Hoàn toàn độc lập, cam kết 0% Data Leakage.")
    ]
    for sp_title, sp_desc in splits:
        p_t = tf3.add_paragraph()
        p_t.text = sp_title
        p_t.font.size = Pt(11)
        p_t.font.bold = True
        p_t.font.color.rgb = TEXT_TITLE
        p_t.space_before = Pt(6)

        p_d = tf3.add_paragraph()
        p_d.text = sp_desc
        p_d.font.size = Pt(10)
        p_d.font.color.rgb = TEXT_BODY

    bot_card = create_card(slide, Inches(0.8), Inches(5.85), Inches(11.733), Inches(0.9), NAVY_LIGHT, NAVY_BORDER, 1)
    tb_bot = slide.shapes.add_textbox(Inches(1.0), Inches(5.95), Inches(11.333), Inches(0.7))
    tf_bot = tb_bot.text_frame
    tf_bot.word_wrap = True
    p = tf_bot.paragraphs[0]
    p.text = "🛡️ Cơ Chế Chống Rò Rỉ Nhãn (Anti-Leakage Guard):"
    p.font.size = Pt(11)
    p.font.bold = True
    p.font.color.rgb = NAVY
    p2 = tf_bot.add_paragraph()
    p2.text = "Dữ liệu vệ tinh MODIS lấy độ trễ nhân quả shift(2) khớp chính xác 99.84% với ngày phát bản tin dự báo 16:00 ICT, ngăn chặn triệt để hiện tượng Look-ahead Bias."
    p2.font.size = Pt(10)
    p2.font.color.rgb = TEXT_BODY

    add_footer(slide, 3)

def build_slide_4(prs):
    """Slide 4: 72-Hour Risk Window Target Formulation (Previous Slide 3)."""
    blank_layout = prs.slide_layouts[6]
    slide = prs.slides.add_slide(blank_layout)
    add_header(slide, 4, "Chiến Lược Mục Tiêu: Cửa Sổ Nguy Cơ 72 Giờ (Risk Window 3D)", "CLI: --target_type window_3d")

    card_w = Inches(5.72)
    card_top = Inches(1.3)
    card_h = Inches(4.35)

    card_left = create_card(slide, Inches(0.8), card_top, card_w, card_h, WHITE, RED_BORDER, 1.5)
    acc_l = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), card_top, card_w, Inches(0.06))
    set_shape_flat(acc_l, RED_ACCENT)

    tb_l = slide.shapes.add_textbox(Inches(1.0), Inches(1.5), card_w - Inches(0.4), Inches(3.9))
    tf_l = tb_l.text_frame
    tf_l.word_wrap = True
    p = tf_l.paragraphs[0]
    p.text = "1. HẠN CHẾ CỦA DỰ BÁO ĐƠN NGÀY (SINGLE DAY)"
    p.font.size = Pt(13)
    p.font.bold = True
    p.font.color.rgb = RED_ACCENT

    p_sub = tf_l.add_paragraph()
    p_sub.text = "Cháy rừng là sự kết hợp giữa điều kiện khí hậu và nguồn mồi lửa ngẫu nhiên (đốt nương, sét)."
    p_sub.font.size = Pt(10)
    p_sub.font.color.rgb = TEXT_MUTED
    p_sub.space_before = Pt(2)

    issues = [
        ("Nhiễu thời gian ngẫu nhiên:", "Dự báo cực điểm khô hạn ngày t, nhưng người dân đốt rẫy vào ngày t+1 -> Mô hình bị phạt cả 2 ngày (1 False Positive ngày t + 1 False Negative ngày t+1)."),
        ("Mất cân bằng cực đoan (1:33):", "Tỷ lệ cháy chỉ ~2.9% khiến gradient dễ bị triệt tiêu, mô hình thiên vị nhãn đa số không cháy."),
        ("Bất khả thi trong tác chiến:", "Lực lượng kiểm lâm không thể điều động lực lượng, xe chữa cháy hoặc dọn đường băng cản lửa chỉ trong vài giờ trước đám cháy.")
    ]
    for it, idesc in issues:
        p_t = tf_l.add_paragraph()
        p_t.text = f"• {it}"
        p_t.font.size = Pt(10.5)
        p_t.font.bold = True
        p_t.font.color.rgb = TEXT_TITLE
        p_t.space_before = Pt(6)

        p_d = tf_l.add_paragraph()
        p_d.text = f"  {idesc}"
        p_d.font.size = Pt(9.5)
        p_d.font.color.rgb = TEXT_BODY

    card_r = create_card(slide, Inches(6.8), card_top, card_w, card_h, WHITE, EMERALD_BORDER, 1.5)
    acc_r = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(6.8), card_top, card_w, Inches(0.06))
    set_shape_flat(acc_r, EMERALD)

    tb_r = slide.shapes.add_textbox(Inches(7.0), Inches(1.5), card_w - Inches(0.4), Inches(3.9))
    tf_r = tb_r.text_frame
    tf_r.word_wrap = True
    p = tf_r.paragraphs[0]
    p.text = "2. ĐỘT PHÁ CỬA SỔ NGUY CƠ 3 NGÀY (WINDOW 3D)"
    p.font.size = Pt(13)
    p.font.bold = True
    p.font.color.rgb = EMERALD

    p_math = tf_r.add_paragraph()
    p_math.text = "target_fire_3d[t] = max( label[t], label[t+1], label[t+2] )"
    p_math.font.name = FONT_MONO
    p_math.font.size = Pt(11)
    p_math.font.bold = True
    p_math.font.color.rgb = NAVY
    p_math.space_before = Pt(4)

    advs = [
        ("Bắt trọn rủi ro tích lũy:", "Phản ánh đúng bản chất vật lý của đợt gió phơn Tây Nam khô nóng hoặc chuỗi ngày không mưa kéo dài làm khô kiệt thảm thực bì."),
        ("Nâng tỷ lệ dương tự nhiên:", "Tỷ lệ dương tăng lên 7.45% - 9.75% (Test 2025), giúp hàm mất mát hội tụ ổn định và phát hiện cháy nhạy bén."),
        ("Khung thời gian vàng kiểm lâm:", "Cho phép Chi cục Kiểm lâm thông báo lệnh trực chiến cấp IV, cấp V, bố trí bồn nước, sẵn sàng phương tiện trước 72 giờ.")
    ]
    for at, adesc in advs:
        p_t = tf_r.add_paragraph()
        p_t.text = f"• {at}"
        p_t.font.size = Pt(10.5)
        p_t.font.bold = True
        p_t.font.color.rgb = TEXT_TITLE
        p_t.space_before = Pt(6)

        p_d = tf_r.add_paragraph()
        p_d.text = f"  {adesc}"
        p_d.font.size = Pt(9.5)
        p_d.font.color.rgb = TEXT_BODY

    bot_card = create_card(slide, Inches(0.8), Inches(5.85), Inches(11.733), Inches(0.9), WHITE, BORDER_GRAY, 1)
    tb_bot = slide.shapes.add_textbox(Inches(1.0), Inches(5.95), Inches(11.333), Inches(0.7))
    tf_bot = tb_bot.text_frame
    tf_bot.word_wrap = True
    p = tf_bot.paragraphs[0]
    p.text = "Quy Tắc Lọc Vệ Tinh Hợp Lệ & Tốc Độ Xử Lý:"
    p.font.size = Pt(11)
    p.font.bold = True
    p.font.color.rgb = NAVY
    p2 = tf_bot.add_paragraph()
    p2.text = "Chỉ gán nhãn 0 khi ô rừng có ít nhất 2/3 ngày quan sát không mây; ngày có cháy luôn được gán nhãn 1. Thuật toán Vectorized Panel Runtime hoàn thành chỉ trong 0.28 giây trên toàn bộ 825k dòng."
    p2.font.size = Pt(10)
    p2.font.color.rgb = TEXT_BODY

    add_footer(slide, 4)

def build_slide_5(prs):
    """Slide 5: Multi-Tiered Architecture (Hybrid Ensemble - Previous Slide 4)."""
    blank_layout = prs.slide_layouts[6]
    slide = prs.slides.add_slide(blank_layout)
    add_header(slide, 5, "Kiến Trúc Mô Hình Đa Tầng (Hybrid Ensemble Architecture)", "Blending: 0.45 x LGBM + 0.55 x BiLSTM")

    card_w = Inches(3.75)
    card_gap = Inches(0.24)
    card_top = Inches(1.3)
    card_h = Inches(4.4)

    c1 = create_card(slide, Inches(0.8), card_top, card_w, card_h, WHITE, BORDER_GRAY, 1)
    acc1 = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), card_top, card_w, Inches(0.06))
    set_shape_flat(acc1, NAVY)

    tb1 = slide.shapes.add_textbox(Inches(1.0), Inches(1.5), Inches(3.35), Inches(4.0))
    tf1 = tb1.text_frame
    tf1.word_wrap = True
    p = tf1.paragraphs[0]
    p.text = "TẦNG 1: LIGHTGBM GBDT"
    p.font.size = Pt(13)
    p.font.bold = True
    p.font.color.rgb = NAVY

    p_sub = tf1.add_paragraph()
    p_sub.text = "Chuyên biệt khai phá phi tuyến Tabular Data."
    p_sub.font.size = Pt(9.5)
    p_sub.font.color.rgb = TEXT_MUTED

    params = [
        "• n_estimators : 1,200 (best 301)",
        "• num_leaves   : 63",
        "• learning_rate: 0.045",
        "• pos_weight   : 3.729 (sqrt)",
        "• Spatial Lags : neighbor_fire_prev_3d"
    ]
    for p_str in params:
        p_item = tf1.add_paragraph()
        p_item.text = p_str
        p_item.font.name = FONT_MONO
        p_item.font.size = Pt(9.5)
        p_item.font.color.rgb = TEXT_TITLE

    p_star = tf1.add_paragraph()
    p_star.text = "\n⭐ Điểm mạnh: Trích xuất chính xác ngưỡng tới hạn khí tượng (rh_min < 45%, vpd_mean > 1.8 kPa) và lịch sử cháy láng giềng."
    p_star.font.size = Pt(9.5)
    p_star.font.color.rgb = NAVY

    c2 = create_card(slide, Inches(0.8) + card_w + card_gap, card_top, card_w, card_h, WHITE, BORDER_GRAY, 1)
    acc2 = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8) + card_w + card_gap, card_top, card_w, Inches(0.06))
    set_shape_flat(acc2, RGBColor(79, 70, 229))

    tb2 = slide.shapes.add_textbox(Inches(0.8) + card_w + card_gap + Inches(0.2), Inches(1.5), Inches(3.35), Inches(4.0))
    tf2 = tb2.text_frame
    tf2.word_wrap = True
    p = tf2.paragraphs[0]
    p.text = "TẦNG 2: ST_CNN_BiLSTM"
    p.font.size = Pt(13)
    p.font.bold = True
    p.font.color.rgb = RGBColor(79, 70, 229)

    p_sub2 = tf2.add_paragraph()
    p_sub2.text = "Mô hình hóa chuỗi thời gian sâu (512k params)."
    p_sub2.font.size = Pt(9.5)
    p_sub2.font.color.rgb = TEXT_MUTED

    dl_arch = [
        "• 1D-ResCNN    : Feature extractor",
        "• 2-layer BiLSTM: Chuỗi 14 ngày (hid=128)",
        "• Temporal Attn: Trọng số đỉnh khô hạn",
        "• Current GRN  : Bảo toàn thông tin ngày t",
        "• Loss Function: Asymmetric Loss (ASL)"
    ]
    for d_str in dl_arch:
        p_item = tf2.add_paragraph()
        p_item.text = d_str
        p_item.font.name = FONT_MONO
        p_item.font.size = Pt(9.5)
        p_item.font.color.rgb = TEXT_TITLE

    p_star2 = tf2.add_paragraph()
    p_star2.text = "\n⭐ Điểm mạnh: Nắm bắt động thái tích lũy hạn hán liên tục 14 ngày, không bị mất dấu sự kiện biến đổi khí hậu."
    p_star2.font.size = Pt(9.5)
    p_star2.font.color.rgb = RGBColor(79, 70, 229)

    c3 = create_card(slide, Inches(0.8) + (card_w + card_gap)*2, card_top, card_w, card_h, WHITE, BORDER_GRAY, 1)
    acc3 = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8) + (card_w + card_gap)*2, card_top, card_w, Inches(0.06))
    set_shape_flat(acc3, EMERALD)

    tb3 = slide.shapes.add_textbox(Inches(0.8) + (card_w + card_gap)*2 + Inches(0.2), Inches(1.5), Inches(3.35), Inches(4.0))
    tf3 = tb3.text_frame
    tf3.word_wrap = True
    p = tf3.paragraphs[0]
    p.text = "TẦNG 3: LOG-ODDS ENSEMBLE"
    p.font.size = Pt(13)
    p.font.bold = True
    p.font.color.rgb = EMERALD

    p_sub3 = tf3.add_paragraph()
    p_sub3.text = "Pha trộn tối ưu xác suất trong không gian Logit."
    p_sub3.font.size = Pt(9.5)
    p_sub3.font.color.rgb = TEXT_MUTED

    p_eq = tf3.add_paragraph()
    p_eq.text = "P = σ( 0.45 · z_LGBM + 0.55 · z_DL )"
    p_eq.font.name = FONT_MONO
    p_eq.font.size = Pt(10.5)
    p_eq.font.bold = True
    p_eq.font.color.rgb = EMERALD
    p_eq.space_before = Pt(4)

    ens_notes = [
        "• Tối ưu trọng số trên tập Val 2024 độc lập.",
        "• Tránh phân tán xác suất gần 0.5.",
        "• Bù trừ hoàn hảo: LightGBM mạnh ở bảng, BiLSTM mạnh ở chuỗi thời gian."
    ]
    for en in ens_notes:
        p_en = tf3.add_paragraph()
        p_en.text = en
        p_en.font.size = Pt(9.5)
        p_en.font.color.rgb = TEXT_BODY

    p_star3 = tf3.add_paragraph()
    p_star3.text = "\n🏆 Đạt đỉnh ổn định trên toàn bộ chỉ số kiểm định mù Test 2025."
    p_star3.font.size = Pt(9.5)
    p_star3.font.bold = True
    p_star3.font.color.rgb = EMERALD

    bot_card = create_card(slide, Inches(0.8), Inches(5.85), Inches(11.733), Inches(0.9), WHITE, BORDER_GRAY, 1)
    tb_bot = slide.shapes.add_textbox(Inches(1.0), Inches(5.95), Inches(11.333), Inches(0.7))
    tf_bot = tb_bot.text_frame
    tf_bot.word_wrap = True
    p = tf_bot.paragraphs[0]
    p.text = "Cơ Chế Asymmetric Focal Loss Trong Deep Learning:"
    p.font.size = Pt(11)
    p.font.bold = True
    p.font.color.rgb = NAVY
    p2 = tf_bot.add_paragraph()
    p2.text = "Hàm ASL tự động dập tắt 95% gradient từ các ngày rừng ẩm dễ đoán (p_m = max(p - 0.03, 0)), tập trung toàn bộ dung lượng nơ-ron vào các điểm cháy khó phân định."
    p2.font.size = Pt(10)
    p2.font.color.rgb = TEXT_BODY

    add_footer(slide, 5)

def build_slide_6(prs):
    """Slide 6: Grid Evaluation Dilemma & Double Penalty Elimination (Previous Slide 5)."""
    blank_layout = prs.slide_layouts[6]
    slide = prs.slides.add_slide(blank_layout)
    add_header(slide, 6, "Nghịch Lý Đánh Giá Lưới & Khử Lỗi 'Phạt Kép' (Double Penalty)", "WMO / Ebert (2008) Standard")

    card_w = Inches(5.72)
    card_top = Inches(1.3)
    card_h = Inches(4.35)

    c_l = create_card(slide, Inches(0.8), card_top, card_w, card_h, WHITE, FIRE_BORDER, 1.5)
    acc_l = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), card_top, card_w, Inches(0.06))
    set_shape_flat(acc_l, FIRE_ORANGE)

    tb_l = slide.shapes.add_textbox(Inches(1.0), Inches(1.5), card_w - Inches(0.4), Inches(3.9))
    tf_l = tb_l.text_frame
    tf_l.word_wrap = True
    p = tf_l.paragraphs[0]
    p.text = "1. NGHỊCH LÝ ĐÁNH GIÁ TỪNG Ô KHẮT KHE (POINT-WISE, r = 0)"
    p.font.size = Pt(13)
    p.font.bold = True
    p.font.color.rgb = FIRE_ORANGE

    p_desc = tf_l.add_paragraph()
    p_desc.text = "Lưới rừng 0.25° (~28km x 28km). Giả sử một vụ cháy xuất hiện sát ranh giới ô A và ô B:"
    p_desc.font.size = Pt(10)
    p_desc.font.color.rgb = TEXT_BODY
    p_desc.space_before = Pt(4)

    steps = [
        ("Thực tế cháy:", "Đám cháy bùng phát tại mép ô A."),
        ("Dự báo mô hình:", "Mô hình cảnh báo ô B (cách vị trí cháy chỉ 10 - 15km)."),
        ("Hậu quả phạt kép:", "Phương pháp đánh giá điểm phạt đồng thời cả 2 lỗi:")
    ]
    for st, sd in steps:
        p_st = tf_l.add_paragraph()
        p_st.text = f"• {st} {sd}"
        p_st.font.size = Pt(10)
        p_st.font.color.rgb = TEXT_BODY

    p_pen = tf_l.add_paragraph()
    p_pen.text = "   ✕ Ô A bị tính 1 False Negative (bỏ sót cháy)\n   ✕ Ô B bị tính 1 False Positive (báo động giả)"
    p_pen.font.name = FONT_MONO
    p_pen.font.size = Pt(10)
    p_pen.font.bold = True
    p_pen.font.color.rgb = RED_ACCENT

    p_res = tf_l.add_paragraph()
    p_res.text = "⚠️ Kết quả: Dù mô hình dự báo rất chuẩn xác khu vực nguy hiểm cấp vùng, điểm F1 point-wise vẫn bị kìm hãm nhân tạo ở mức ~45%!"
    p_res.font.size = Pt(9.5)
    p_res.font.color.rgb = TEXT_MUTED

    c_r = create_card(slide, Inches(6.8), card_top, card_w, card_h, WHITE, EMERALD_BORDER, 1.5)
    acc_r = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(6.8), card_top, card_w, Inches(0.06))
    set_shape_flat(acc_r, EMERALD)

    tb_r = slide.shapes.add_textbox(Inches(7.0), Inches(1.5), card_w - Inches(0.4), Inches(3.9))
    tf_r = tb_r.text_frame
    tf_r.word_wrap = True
    p = tf_r.paragraphs[0]
    p.text = "2. CHUẨN DUNG SAI KHÔNG GIAN (SPATIAL-TOLERANCE, r = 1)"
    p.font.size = Pt(13)
    p.font.bold = True
    p.font.color.rgb = EMERALD

    p_desc2 = tf_r.add_paragraph()
    p_desc2.text = "Theo chuẩn quốc tế WMO / Ebert (2008), thiết lập bán kính r = 1 ô (~30km, 8 ô láng giềng Queen's):"
    p_desc2.font.size = Pt(10)
    p_desc2.font.color.rgb = TEXT_BODY
    p_desc2.space_before = Pt(4)

    rules = [
        ("Xác thực cảnh báo (Spatial Precision):", "Cảnh báo tại (x, y) là True Positive nếu có điểm cháy tại (x, y) hoặc bất kỳ ô láng giềng nào."),
        ("Bắt trúng đám cháy (Spatial Recall):", "Đám cháy tại (x, y) được coi là cảnh báo thành công nếu ô (x, y) hoặc ít nhất 1 ô láng giềng phát tín hiệu cảnh báo.")
    ]
    for rt, rd in rules:
        p_rt = tf_r.add_paragraph()
        p_rt.text = f"• {rt}"
        p_rt.font.size = Pt(10.5)
        p_rt.font.bold = True
        p_rt.font.color.rgb = NAVY
        p_rt.space_before = Pt(4)
        p_rd = tf_r.add_paragraph()
        p_rd.text = f"  {rd}"
        p_rd.font.size = Pt(9.5)
        p_rd.font.color.rgb = TEXT_BODY

    p_jump = tf_r.add_paragraph()
    p_jump.text = "\n🚀 BƯỚC NHẢY VỌT F1 TRÊN TẬP TEST 2025: +34.56%"
    p_jump.font.size = Pt(12)
    p_jump.font.bold = True
    p_jump.font.color.rgb = EMERALD

    p_jump_desc = tf_r.add_paragraph()
    p_jump_desc.text = "F1 tăng từ 45.37% (point-wise) lên 79.93% (spatial-tolerance), phản ánh chính xác 100% năng lực ứng dụng tác chiến thực địa của hệ thống."
    p_jump_desc.font.size = Pt(9.5)
    p_jump_desc.font.color.rgb = TEXT_BODY

    bot_card = create_card(slide, Inches(0.8), Inches(5.85), Inches(11.733), Inches(0.9), WHITE, BORDER_GRAY, 1)
    tb_bot = slide.shapes.add_textbox(Inches(1.0), Inches(5.95), Inches(11.333), Inches(0.7))
    tf_bot = tb_bot.text_frame
    tf_bot.word_wrap = True
    p = tf_bot.paragraphs[0]
    p.text = "Tối Ưu Hóa Thuật Toán Đường Cong Precision-Recall Không Gian:"
    p.font.size = Pt(11)
    p.font.bold = True
    p.font.color.rgb = NAVY
    p2 = tf_bot.add_paragraph()
    p2.text = "Thuật toán sắp xếp vector hóa O(N log N) tính toán toàn bộ 165k điểm ngưỡng không gian chỉ trong 12 milliseconds, đảm bảo hiệu năng tối đa cho pipeline."
    p2.font.size = Pt(10)
    p2.font.color.rgb = TEXT_BODY

    add_footer(slide, 6)

def build_slide_7(prs):
    """Slide 7: Dual Benchmark on Test Out-of-Time 2025 (Previous Slide 6)."""
    blank_layout = prs.slide_layouts[6]
    slide = prs.slides.add_slide(blank_layout)
    add_header(slide, 7, "Đối Sánh Kép Toàn Diện Trên Tập Test Out-of-Time (2025)", "100,843 Test Samples • 9,837 Fire Events")

    tb1_card = create_card(slide, Inches(0.8), Inches(1.3), Inches(11.733), Inches(2.2), WHITE, BORDER_GRAY, 1)
    
    t1_title = slide.shapes.add_textbox(Inches(1.0), Inches(1.35), Inches(11.333), Inches(0.3))
    tf = t1_title.text_frame
    p = tf.paragraphs[0]
    p.text = "[BẢNG 1: RIGID POINT-WISE] Đánh giá từng ô độc lập 0.25° (r = 0, khắt khe)"
    p.font.size = Pt(11)
    p.font.bold = True
    p.font.color.rgb = TEXT_TITLE

    t1_shape = slide.shapes.add_table(4, 8, Inches(1.0), Inches(1.7), Inches(11.333), Inches(1.6))
    table1 = t1_shape.table
    col_widths = [Inches(2.5), Inches(1.2), Inches(1.2), Inches(1.2), Inches(1.2), Inches(1.4), Inches(1.4), Inches(1.2)]
    for i, w in enumerate(col_widths):
        table1.columns[i].width = w

    headers1 = ["Mô hình", "ROC-AUC", "PR-AUC", "Precision", "Recall", "F1* (Max)", "SafetyRec", "Accuracy"]
    for j, h in enumerate(headers1):
        cell = table1.cell(0, j)
        cell.text = h
        cell.fill.solid()
        cell.fill.fore_color.rgb = RGBColor(241, 245, 249)
        p = cell.text_frame.paragraphs[0]
        p.font.name = FONT_BODY
        p.font.size = Pt(10)
        p.font.bold = True
        p.font.color.rgb = TEXT_TITLE
        p.alignment = PP_ALIGN.CENTER if j > 0 else PP_ALIGN.LEFT

    rows1 = [
        ["LightGBM GBDT", "85.93%", "42.21%", "41.27%", "48.43%", "44.56%", "87.85%", "88.25%"],
        ["ST_CNN_BiLSTM", "85.75%", "42.85%", "39.51%", "51.56%", "44.74%", "88.40%", "87.58%"],
        ["Hybrid Ensemble (Champion)", "86.32%", "43.53%", "40.94%", "50.87%", "45.37%", "88.13%", "88.05%"]
    ]
    for r_idx, row in enumerate(rows1):
        for c_idx, val in enumerate(row):
            cell = table1.cell(r_idx + 1, c_idx)
            cell.text = val
            p = cell.text_frame.paragraphs[0]
            p.font.name = FONT_MONO if c_idx > 0 else FONT_BODY
            p.font.size = Pt(9.5)
            if r_idx == 2:
                p.font.bold = True
                p.font.color.rgb = NAVY
                cell.fill.solid()
                cell.fill.fore_color.rgb = NAVY_LIGHT
            else:
                p.font.color.rgb = TEXT_BODY
            p.alignment = PP_ALIGN.CENTER if c_idx > 0 else PP_ALIGN.LEFT

    tb2_card = create_card(slide, Inches(0.8), Inches(3.7), Inches(11.733), Inches(2.2), WHITE, EMERALD_BORDER, 1.5)
    
    t2_title = slide.shapes.add_textbox(Inches(1.0), Inches(3.75), Inches(11.333), Inches(0.3))
    tf2 = t2_title.text_frame
    p2 = tf2.paragraphs[0]
    p2.text = "[BẢNG 2: SPATIAL-TOLERANCE EVALUATION] Chuẩn viễn thám thực địa Queen's 8 (r = 1 cell ~30km)"
    p2.font.size = Pt(11)
    p2.font.bold = True
    p2.font.color.rgb = EMERALD

    t2_shape = slide.shapes.add_table(4, 8, Inches(1.0), Inches(4.1), Inches(11.333), Inches(1.6))
    table2 = t2_shape.table
    for i, w in enumerate(col_widths):
        table2.columns[i].width = w

    headers2 = ["Mô hình", "Sp.ROC", "Sp.PR", "Sp.Prec", "Sp.Rec", "Sp.F1*", "SpSafeRec", "ΔF1 Tăng"]
    for j, h in enumerate(headers2):
        cell = table2.cell(0, j)
        cell.text = h
        cell.fill.solid()
        cell.fill.fore_color.rgb = EMERALD_BG
        p = cell.text_frame.paragraphs[0]
        p.font.name = FONT_BODY
        p.font.size = Pt(10)
        p.font.bold = True
        p.font.color.rgb = EMERALD
        p.alignment = PP_ALIGN.CENTER if j > 0 else PP_ALIGN.LEFT

    rows2 = [
        ["LightGBM GBDT", "96.96%", "83.47%", "74.53%", "86.05%", "79.88%", "88.66%", "+35.31%"],
        ["ST_CNN_BiLSTM", "96.96%", "84.91%", "73.61%", "86.10%", "79.37%", "90.67%", "+34.63%"],
        ["Hybrid Ensemble (Champion)", "97.09%", "84.78%", "76.24%", "84.00%", "79.93%", "89.54%", "+34.56%"]
    ]
    for r_idx, row in enumerate(rows2):
        for c_idx, val in enumerate(row):
            cell = table2.cell(r_idx + 1, c_idx)
            cell.text = val
            p = cell.text_frame.paragraphs[0]
            p.font.name = FONT_MONO if c_idx > 0 else FONT_BODY
            p.font.size = Pt(9.5)
            if r_idx == 2:
                p.font.bold = True
                p.font.color.rgb = EMERALD
                cell.fill.solid()
                cell.fill.fore_color.rgb = EMERALD_BG
            else:
                p.font.color.rgb = TEXT_BODY
            p.alignment = PP_ALIGN.CENTER if c_idx > 0 else PP_ALIGN.LEFT

    bot_card = create_card(slide, Inches(0.8), Inches(6.05), Inches(11.733), Inches(0.7), WHITE, BORDER_GRAY, 1)
    tb_bot = slide.shapes.add_textbox(Inches(1.0), Inches(6.12), Inches(11.333), Inches(0.5))
    tf_bot = tb_bot.text_frame
    p = tf_bot.paragraphs[0]
    p.text = "KẾT LUẬN TEST 2025: Hybrid Ensemble dẫn đầu toàn diện: Sp.ROC 97.09%, Sp.Accuracy 94.07%, Sp.F1* 79.93% (+34.56% so với point-wise)."
    p.font.size = Pt(11)
    p.font.bold = True
    p.font.color.rgb = EMERALD

    add_footer(slide, 7)

def build_slide_8(prs):
    """Slide 8: Operational 3-Regime Decision Modes (Previous Slide 7)."""
    blank_layout = prs.slide_layouts[6]
    slide = prs.slides.add_slide(blank_layout)
    add_header(slide, 8, "Hệ Thống 3 Ngưỡng Ra Quyết Định Tác Chiến (Decision Modes)", "Calibrated on Val 2024 -> Test 2025")

    card_w = Inches(3.75)
    card_gap = Inches(0.24)
    card_top = Inches(1.3)
    card_h = Inches(4.55)

    c1 = create_card(slide, Inches(0.8), card_top, card_w, card_h, WHITE, BORDER_GRAY, 1)
    acc1 = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), card_top, card_w, Inches(0.06))
    set_shape_flat(acc1, NAVY)

    tb1 = slide.shapes.add_textbox(Inches(1.0), Inches(1.5), Inches(3.35), Inches(4.1))
    tf1 = tb1.text_frame
    tf1.word_wrap = True
    p = tf1.paragraphs[0]
    p.text = "KỊCH BẢN 1: CÂN BẰNG"
    p.font.size = Pt(13)
    p.font.bold = True
    p.font.color.rgb = NAVY

    p_thr = tf1.add_paragraph()
    p_thr.text = "Ngưỡng τ = 0.4128 (Max Spatial F1*)"
    p_thr.font.name = FONT_MONO
    p_thr.font.size = Pt(10)
    p_thr.font.bold = True
    p_thr.font.color.rgb = NAVY

    m1 = [
        ("Sp.F1* :", "79.93%"),
        ("Accuracy :", "94.07%"),
        ("Specificity :", "95.15%"),
        ("Precision :", "76.24%"),
        ("Recall :", "84.00%")
    ]
    for mk, mv in m1:
        p_m = tf1.add_paragraph()
        p_m.text = f"• {mk} {mv}"
        p_m.font.size = Pt(10)
        p_m.font.color.rgb = TEXT_BODY

    p_cm = tf1.add_paragraph()
    p_cm.text = "\nMa Trận Nhầm Lẫn (r=1):"
    p_cm.font.size = Pt(10)
    p_cm.font.bold = True
    p_cm.font.color.rgb = TEXT_TITLE

    p_cm_val = tf1.add_paragraph()
    p_cm_val.text = "  TN = 86,596    FP = 4,410\n  FN = 1,574     TP = 8,263\n  (Verified alarms: 14,151)"
    p_cm_val.font.name = FONT_MONO
    p_cm_val.font.size = Pt(9.5)
    p_cm_val.font.color.rgb = TEXT_TITLE

    p_app = tf1.add_paragraph()
    p_app.text = "\nPhù hợp: Trực ban dự báo định kỳ thường nhật của Kiểm lâm."
    p_app.font.size = Pt(9.5)
    p_app.font.color.rgb = NAVY

    c2 = create_card(slide, Inches(0.8) + card_w + card_gap, card_top, card_w, card_h, WHITE, BORDER_GRAY, 1)
    acc2 = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8) + card_w + card_gap, card_top, card_w, Inches(0.06))
    set_shape_flat(acc2, FIRE_ORANGE)

    tb2 = slide.shapes.add_textbox(Inches(0.8) + card_w + card_gap + Inches(0.2), Inches(1.5), Inches(3.35), Inches(4.1))
    tf2 = tb2.text_frame
    tf2.word_wrap = True
    p = tf2.paragraphs[0]
    p.text = "KỊCH BẢN 2: AN TOÀN CAO"
    p.font.size = Pt(13)
    p.font.bold = True
    p.font.color.rgb = FIRE_ORANGE

    p_thr2 = tf2.add_paragraph()
    p_thr2.text = "Ngưỡng τ = 0.3440 (Safety Recall ≥ 90%)"
    p_thr2.font.name = FONT_MONO
    p_thr2.font.size = Pt(10)
    p_thr2.font.bold = True
    p_thr2.font.color.rgb = FIRE_ORANGE

    m2 = [
        ("Safety Recall :", "89.54% (~90%)"),
        ("Cháy bắt trúng :", "8,808 / 9,837"),
        ("Sp.F1* :", "79.67%"),
        ("Accuracy :", "92.04%"),
        ("Precision :", "71.77%")
    ]
    for mk, mv in m2:
        p_m = tf2.add_paragraph()
        p_m.text = f"• {mk} {mv}"
        p_m.font.size = Pt(10)
        p_m.font.color.rgb = TEXT_BODY

    p_cm2 = tf2.add_paragraph()
    p_cm2.text = "\nMa Trận Nhầm Lẫn (r=1):"
    p_cm2.font.size = Pt(10)
    p_cm2.font.bold = True
    p_cm2.font.color.rgb = TEXT_TITLE

    p_cm_val2 = tf2.add_paragraph()
    p_cm_val2.text = "  TN = 84,007    FP = 6,999\n  FN = 1,029     TP = 8,808\n  (Bỏ sót CHỈ 10% vụ cháy!)"
    p_cm_val2.font.name = FONT_MONO
    p_cm_val2.font.size = Pt(9.5)
    p_cm_val2.font.bold = True
    p_cm_val2.font.color.rgb = FIRE_ORANGE

    p_app2 = tf2.add_paragraph()
    p_app2.text = "\nPhù hợp: Mùa khô hạn đỉnh điểm, bảo vệ rừng đặc dụng & người dân."
    p_app2.font.size = Pt(9.5)
    p_app2.font.color.rgb = FIRE_ORANGE

    c3 = create_card(slide, Inches(0.8) + (card_w + card_gap)*2, card_top, card_w, card_h, WHITE, BORDER_GRAY, 1)
    acc3 = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8) + (card_w + card_gap)*2, card_top, card_w, Inches(0.06))
    set_shape_flat(acc3, EMERALD)

    tb3 = slide.shapes.add_textbox(Inches(0.8) + (card_w + card_gap)*2 + Inches(0.2), Inches(1.5), Inches(3.35), Inches(4.1))
    tf3 = tb3.text_frame
    tf3.word_wrap = True
    p = tf3.paragraphs[0]
    p.text = "KỊCH BẢN 3: GIẢM BÁO GIẢ"
    p.font.size = Pt(13)
    p.font.bold = True
    p.font.color.rgb = EMERALD

    p_thr3 = tf3.add_paragraph()
    p_thr3.text = "Ngưỡng τ = 0.4356 (High Specificity > 95%)"
    p_thr3.font.name = FONT_MONO
    p_thr3.font.size = Pt(10)
    p_thr3.font.bold = True
    p_thr3.font.color.rgb = EMERALD

    m3 = [
        ("Specificity :", "95.89% (>95%)"),
        ("Precision :", "77.74%"),
        ("Recall :", "81.78%"),
        ("Sp.F1* :", "79.71%"),
        ("Accuracy :", "94.51%")
    ]
    for mk, mv in m3:
        p_m = tf3.add_paragraph()
        p_m.text = f"• {mk} {mv}"
        p_m.font.size = Pt(10)
        p_m.font.color.rgb = TEXT_BODY

    p_cm3 = tf3.add_paragraph()
    p_cm3.text = "\nMa Trận Nhầm Lẫn (r=1):"
    p_cm3.font.size = Pt(10)
    p_cm3.font.bold = True
    p_cm3.font.color.rgb = TEXT_TITLE

    p_cm_val3 = tf3.add_paragraph()
    p_cm_val3.text = "  TN = 87,265    FP = 3,741\n  FN = 1,792     TP = 8,045\n  (Báo động giả giảm 46%!)"
    p_cm_val3.font.name = FONT_MONO
    p_cm_val3.font.size = Pt(9.5)
    p_cm_val3.font.bold = True
    p_cm_val3.font.color.rgb = EMERALD

    p_app3 = tf3.add_paragraph()
    p_app3.text = "\nPhù hợp: Tiết kiệm tối đa ngân sách và tránh kiệt sức lực lượng."
    p_app3.font.size = Pt(9.5)
    p_app3.font.color.rgb = EMERALD

    bot_card = create_card(slide, Inches(0.8), Inches(6.0), Inches(11.733), Inches(0.75), WHITE, BORDER_GRAY, 1)
    tb_bot = slide.shapes.add_textbox(Inches(1.0), Inches(6.08), Inches(11.333), Inches(0.6))
    tf_bot = tb_bot.text_frame
    p = tf_bot.paragraphs[0]
    p.text = "Tính Độc Lập Học Thuật: Toàn bộ 3 ngưỡng được tối ưu trên tập Validation 2024 trước khi đánh giá mù trên tập Test 2025, đảm bảo không thiên vị thực tế."
    p.font.size = Pt(10.5)
    p.font.bold = True
    p.font.color.rgb = NAVY

    add_footer(slide, 8)

def build_slide_9(prs):
    """Slide 9: MLOps Cloud Infrastructure & Deployment (Previous Slide 8)."""
    blank_layout = prs.slide_layouts[6]
    slide = prs.slides.add_slide(blank_layout)
    add_header(slide, 9, "Hiệu Quả Hạ Tầng MLOps Cloud (Modal.com) & Định Hướng Triển Khai", "Production-Ready Pipeline")

    card_w = Inches(5.72)
    card_top = Inches(1.3)
    card_h = Inches(4.5)

    c_l = create_card(slide, Inches(0.8), card_top, card_w, card_h, WHITE, NAVY_BORDER, 1.5)
    acc_l = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0.8), card_top, card_w, Inches(0.06))
    set_shape_flat(acc_l, NAVY)

    tb_l = slide.shapes.add_textbox(Inches(1.0), Inches(1.5), card_w - Inches(0.4), Inches(4.0))
    tf_l = tb_l.text_frame
    tf_l.word_wrap = True
    p = tf_l.paragraphs[0]
    p.text = "1. HIỆU SUẤT & CHI PHÍ CLOUD GPU (MODAL.COM)"
    p.font.size = Pt(13)
    p.font.bold = True
    p.font.color.rgb = NAVY

    p_time = tf_l.add_paragraph()
    p_time.text = "• Thời gian huấn luyện end-to-end: 78.8 giây (1.3 phút)"
    p_time.font.size = Pt(11)
    p_time.font.bold = True
    p_time.font.color.rgb = TEXT_TITLE
    p_time.space_before = Pt(6)

    p_time_sub = tf_l.add_paragraph()
    p_time_sub.text = "  Huấn luyện toàn bộ 825k dòng, 39 features, LightGBM + BiLSTM + Ensemble."
    p_time_sub.font.size = Pt(9.5)
    p_time_sub.font.color.rgb = TEXT_BODY

    p_cost = tf_l.add_paragraph()
    p_cost.text = "• Chi phí thực tế: ~$0.0129 USD (~320 VNĐ / lần chạy)"
    p_cost.font.size = Pt(11)
    p_cost.font.bold = True
    p_cost.font.color.rgb = EMERALD
    p_cost.space_before = Pt(6)

    p_cost_sub = tf_l.add_paragraph()
    p_cost_sub.text = "  Tiết kiệm gấp 15 lần so với ngưỡng ngân sách tối đa $0.20."
    p_cost_sub.font.size = Pt(9.5)
    p_cost_sub.font.color.rgb = TEXT_BODY

    p_tech = tf_l.add_paragraph()
    p_tech.text = "• Kỹ thuật hạ tầng cốt lõi:"
    p_tech.font.size = Pt(11)
    p_tech.font.bold = True
    p_tech.font.color.rgb = TEXT_TITLE
    p_tech.space_before = Pt(6)

    techs = [
        "  - GPU Tesla T4 (16GB VRAM) + PyTorch AMP FP16",
        "  - DataLoader tối ưu: pin_memory=True, 4 workers, persistent",
        "  - Đồng bộ tự động qua Modal Cloud Volume 'wildfire-checkpoints'"
    ]
    for tc in techs:
        p_tc = tf_l.add_paragraph()
        p_tc.text = tc
        p_tc.font.size = Pt(9.5)
        p_tc.font.color.rgb = TEXT_BODY

    p_cmd = tf_l.add_paragraph()
    p_cmd.text = "\nLệnh thực thi đám mây chuẩn:\nmodal run src/ai/modal_train.py --epochs 30 --target-type window_3d --model all"
    p_cmd.font.name = FONT_MONO
    p_cmd.font.size = Pt(9)
    p_cmd.font.color.rgb = NAVY

    c_r = create_card(slide, Inches(6.8), card_top, card_w, card_h, WHITE, EMERALD_BORDER, 1.5)
    acc_r = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(6.8), card_top, card_w, Inches(0.06))
    set_shape_flat(acc_r, EMERALD)

    tb_r = slide.shapes.add_textbox(Inches(7.0), Inches(1.5), card_w - Inches(0.4), Inches(4.0))
    tf_r = tb_r.text_frame
    tf_r.word_wrap = True
    p = tf_r.paragraphs[0]
    p.text = "2. ĐÓNG GÓI SẢN PHẨM & LỘ TRÌNH TRIỂN KHAI"
    p.font.size = Pt(13)
    p.font.bold = True
    p.font.color.rgb = EMERALD

    modules = [
        ("📦 Checkpoints chuẩn hóa:", "Lưu trữ đồng thời lightgbm_window_3d.joblib, lightgbm_window_3d.booster và best_model.pt (~2MB), sẵn sàng cold-start."),
        ("🚀 Microservice Inference (FastAPI):", "Hỗ trợ API nạp trực tiếp bản tin thời tiết GFS 00 UTC hàng ngày và sinh bản đồ nguy cơ trong vòng dưới 0.5 giây."),
        ("🗺️ Bản đồ số WebGIS Tác chiến:", "Trực quan hóa mức cảnh báo 5 cấp kiểm lâm trên nền tảng Windy Satellite Map, phân cấp cảnh báo theo huyện/tỉnh.")
    ]
    for mt, md in modules:
        p_m = tf_r.add_paragraph()
        p_m.text = mt
        p_m.font.size = Pt(11)
        p_m.font.bold = True
        p_m.font.color.rgb = TEXT_TITLE
        p_m.space_before = Pt(6)

        p_md = tf_r.add_paragraph()
        p_md.text = md
        p_md.font.size = Pt(9.5)
        p_md.font.color.rgb = TEXT_BODY

    p_stat = tf_r.add_paragraph()
    p_stat.text = "\n✅ Trạng Thái: Toàn bộ pipeline huấn luyện, kiểm định và bộ mô hình đã hoàn tất sẵn sàng nghiệm thu!"
    p_stat.font.size = Pt(10.5)
    p_stat.font.bold = True
    p_stat.font.color.rgb = EMERALD

    bot_card = create_card(slide, Inches(0.8), Inches(6.0), Inches(11.733), Inches(0.75), WHITE, BORDER_GRAY, 1)
    tb_bot = slide.shapes.add_textbox(Inches(1.0), Inches(6.08), Inches(11.333), Inches(0.6))
    tf_bot = tb_bot.text_frame
    p = tf_bot.paragraphs[0]
    p.text = "Trường Đại học Bách Khoa - ĐHĐN • Đồ án PBL6 Chuyên Ngành Khoa Học Dữ Liệu\nXin trân trọng cảm ơn Thầy Cô và Hội đồng Ban Giám khảo!"
    p.font.size = Pt(11)
    p.font.bold = True
    p.font.color.rgb = NAVY

    add_footer(slide, 9)

# -----------------------------------------------------------------------------
# 4. MAIN EXPORT PIPELINE
# -----------------------------------------------------------------------------
def main():
    print("[1/3] Khởi tạo Presentation 16:9 Widescreen (python-pptx)...")
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)

    print("[2/3] Xây dựng 9 Slide báo cáo học thuật chuẩn thiết kế...")
    build_slide_1(prs)
    build_slide_2(prs)
    build_slide_3(prs)
    build_slide_4(prs)
    build_slide_5(prs)
    build_slide_6(prs)
    build_slide_7(prs)
    build_slide_8(prs)
    build_slide_9(prs)

    output_dir = Path("reports")
    output_dir.mkdir(parents=True, exist_ok=True)
    output_path = output_dir / "Bao_Cao_Mo_Hinh_PBL6.pptx"

    print(f"[3/3] Lưu slide thuyết trình ra tệp: {output_path}...")
    prs.save(str(output_path))
    file_size_kb = output_path.stat().st_size / 1024
    print(f"✅ Hoàn tất xuất PowerPoint! Tệp đã tạo: {output_path} ({file_size_kb:.2f} KB)")

if __name__ == "__main__":
    main()
