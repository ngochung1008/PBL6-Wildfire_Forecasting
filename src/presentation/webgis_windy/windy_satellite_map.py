"""
visualization/windy_satellite_map.py
------------------------------------
[Cụm 4: Trực quan hóa & Bản đồ số]
Trình tạo bản đồ vệ tinh tương tác cao cấp theo phong cách Windy.com:
- Nền ảnh vệ tinh độ phân giải cao (Google Satellite / Esri World Imagery).
- Lớp điểm nhiệt phát sáng (Glowing Embers) và bản đồ nhiệt bức xạ (Heatmap).
- Thanh trượt thời gian Glassmorphism (Timeline Playback Bar) với nút Play/Pause.
- Bảng hiển thị thông số viễn thám (Telemetry HUD Card) thời gian thực.
- Hộp chọn lớp bản đồ đa tầng (Vệ tinh màu thực, Hồng ngoại nhiệt, Cụm điểm cháy).
- Tích hợp ranh giới hành chính và chủ quyền tại Quần đảo Hoàng Sa & Trường Sa.
"""

import json
from pathlib import Path
from typing import Optional
import pandas as pd
import numpy as np

from src.core.config.settings import WINDY_OUTPUT_DIR, VIETNAM_BBOX, SOVEREIGN_ISLANDS


class WindySatelliteMapBuilder:
    """Xây dựng ứng dụng WebGIS vệ tinh chuẩn phong cách Windy.com."""

    def __init__(self, df: pd.DataFrame):
        self.df = df.copy()
        self.output_dir = WINDY_OUTPUT_DIR
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate_html_app(
        self,
        max_points: int = 12000,
        output_filename: str = "windy_satellite_vietnam.html"
    ) -> Path:
        """Sinh mã nguồn HTML/JS/CSS hoàn chỉnh cho ứng dụng Windy Satellite."""
        dest_path = self.output_dir / output_filename

        # Chuẩn bị dữ liệu hiển thị (Lấy mẫu ngẫu nhiên có trọng số nếu quá lớn)
        sample_df = self.df.copy()
        if len(sample_df) > max_points:
            # Ưu tiên giữ lại các điểm có FRP lớn
            top_frp = sample_df.nlargest(int(max_points * 0.4), "frp")
            remaining = sample_df.drop(top_frp.index).sample(n=int(max_points * 0.6), random_state=42)
            sample_df = pd.concat([top_frp, remaining]).sort_values("acq_date")

        # Chuyển đổi dữ liệu sang định dạng JSON gọn nhẹ cho Frontend
        fire_points_json = []
        for _, r in sample_df.iterrows():
            date_str = str(r["acq_date"])[:10]
            time_str = f"{int(r.get('acq_time', 0)):04d}" if pd.notnull(r.get("acq_time")) else "1200"
            fire_points_json.append({
                "lat": round(float(r["latitude"]), 4),
                "lng": round(float(r["longitude"]), 4),
                "frp": round(float(r.get("frp", 0.0)), 2),
                "bright": round(float(r.get("brightness_temp", 300.0)), 1),
                "date": date_str,
                "time": time_str,
                "sensor": str(r.get("sensor", "viirs-snpp")).upper(),
                "province": str(r.get("province", "Việt Nam")),
                "daynight": str(r.get("daynight", "D")),
                "year": int(r.get("year", 2024)),
                "month": int(r.get("month", 1)),
                "month_key": date_str[:7],
            })

        points_js_str = json.dumps(fire_points_json, ensure_ascii=False)
        islands_js_str = json.dumps(SOVEREIGN_ISLANDS, ensure_ascii=False)

        # Tính toán thống kê ban đầu
        total_hotspots = len(self.df)
        max_frp = float(self.df["frp"].max()) if not self.df.empty else 0.0
        avg_frp = float(self.df["frp"].mean()) if not self.df.empty else 0.0
        years_span = f"{self.df['year'].min()} - {self.df['year'].max()}" if not self.df.empty else "2012 - 2025"

        html_template = f"""<!DOCTYPE html>
<html lang="vi">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Vietnam Wildfire Satellite Radar | Giám Sát Cháy Rừng Vệ Tinh (Windy Style)</title>

    <!-- Leaflet CSS & Plugins -->
    <link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css" />
    <link rel="stylesheet" href="https://unpkg.com/leaflet.markercluster@1.5.3/dist/MarkerCluster.css" />
    <link rel="stylesheet" href="https://unpkg.com/leaflet.markercluster@1.5.3/dist/MarkerCluster.Default.css" />
    <!-- Google Fonts: Inter & Outfit -->
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Outfit:wght@500;700&display=swap" rel="stylesheet">

    <style>
        * {{ margin: 0; padding: 0; box-sizing: border-box; }}
        body, html {{ width: 100%; height: 100%; overflow: hidden; font-family: 'Inter', sans-serif; background: #0b0f19; color: #f1f5f9; }}
        #map {{ width: 100%; height: 100%; position: absolute; top: 0; left: 0; z-index: 1; }}

        /* Glassmorphism Common Style */
        .glass-panel {{
            background: rgba(15, 23, 42, 0.78);
            backdrop-filter: blur(14px);
            -webkit-backdrop-filter: blur(14px);
            border: 1px solid rgba(255, 255, 255, 0.12);
            border-radius: 12px;
            box-shadow: 0 16px 36px rgba(0, 0, 0, 0.55);
            z-index: 1000;
        }}

        /* Header / Brand HUD */
        .brand-hud {{
            position: absolute;
            top: 20px;
            left: 20px;
            padding: 16px 22px;
            max-width: 380px;
            pointer-events: auto;
        }}
        .brand-title {{
            font-family: 'Outfit', sans-serif;
            font-size: 20px;
            font-weight: 700;
            letter-spacing: -0.5px;
            display: flex;
            align-items: center;
            gap: 10px;
            color: #ffffff;
        }}
        .brand-title span.badge {{
            background: linear-gradient(135deg, #ef4444, #f97316);
            font-size: 11px;
            font-weight: 700;
            padding: 2px 8px;
            border-radius: 6px;
            text-transform: uppercase;
            letter-spacing: 0.5px;
        }}
        .brand-sub {{
            font-size: 12px;
            color: #94a3b8;
            margin-top: 6px;
            line-height: 1.4;
        }}
        .stats-grid {{
            display: grid;
            grid-template-columns: 1fr 1fr;
            gap: 10px;
            margin-top: 14px;
            padding-top: 12px;
            border-top: 1px solid rgba(255, 255, 255, 0.08);
        }}
        .stat-item {{
            background: rgba(255, 255, 255, 0.04);
            padding: 8px 12px;
            border-radius: 8px;
            border-left: 3px solid #ef4444;
        }}
        .stat-val {{ font-size: 16px; font-weight: 700; color: #f8fafc; font-family: 'Outfit', sans-serif; }}
        .stat-lbl {{ font-size: 10px; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.5px; }}

        /* Top Right Layer Controls */
        .layer-hud {{
            position: absolute;
            top: 20px;
            right: 20px;
            padding: 12px 16px;
            display: flex;
            flex-direction: column;
            gap: 8px;
            min-width: 220px;
        }}
        .layer-hud h4 {{
            font-size: 11px;
            text-transform: uppercase;
            letter-spacing: 0.8px;
            color: #94a3b8;
            margin-bottom: 4px;
        }}
        .layer-btn {{
            background: rgba(255, 255, 255, 0.06);
            border: 1px solid rgba(255, 255, 255, 0.1);
            color: #e2e8f0;
            padding: 8px 12px;
            border-radius: 8px;
            font-size: 12px;
            font-weight: 500;
            cursor: pointer;
            display: flex;
            align-items: center;
            justify-content: space-between;
            transition: all 0.2s ease;
        }}
        .layer-btn:hover, .layer-btn.active {{
            background: rgba(239, 68, 68, 0.25);
            border-color: #ef4444;
            color: #ffffff;
        }}

        /* Windy-Style Bottom Timeline Controller */
        .timeline-hud {{
            position: absolute;
            bottom: 24px;
            left: 50%;
            transform: translateX(-50%);
            width: calc(100% - 60px);
            max-width: 1050px;
            padding: 16px 24px;
            display: flex;
            flex-direction: column;
            gap: 12px;
            z-index: 1000;
        }}
        .timeline-top-row {{
            display: flex;
            align-items: center;
            justify-content: space-between;
        }}
        .player-controls {{
            display: flex;
            align-items: center;
            gap: 12px;
        }}
        .btn-play {{
            background: linear-gradient(135deg, #ef4444, #dc2626);
            border: none;
            color: white;
            width: 40px;
            height: 40px;
            border-radius: 50%;
            display: flex;
            align-items: center;
            justify-content: center;
            cursor: pointer;
            box-shadow: 0 4px 14px rgba(239, 68, 68, 0.5);
            transition: transform 0.2s ease;
        }}
        .btn-play:hover {{ transform: scale(1.08); }}
        .btn-step {{
            background: rgba(255, 255, 255, 0.08);
            border: 1px solid rgba(255, 255, 255, 0.12);
            color: white;
            width: 32px;
            height: 32px;
            border-radius: 50%;
            cursor: pointer;
            display: flex;
            align-items: center;
            justify-content: center;
            font-size: 13px;
        }}
        .current-time-display {{
            font-family: 'Outfit', sans-serif;
            font-size: 18px;
            font-weight: 700;
            color: #f8fafc;
            display: flex;
            align-items: baseline;
            gap: 8px;
        }}
        .current-time-display span.sub {{
            font-size: 12px;
            color: #94a3b8;
            font-weight: 400;
        }}
        .slider-wrapper {{
            width: 100%;
            position: relative;
        }}
        .time-slider {{
            -webkit-appearance: none;
            width: 100%;
            height: 6px;
            border-radius: 3px;
            background: rgba(255, 255, 255, 0.18);
            outline: none;
            cursor: pointer;
        }}
        .time-slider::-webkit-slider-thumb {{
            -webkit-appearance: none;
            width: 18px;
            height: 18px;
            border-radius: 50%;
            background: #ef4444;
            border: 2px solid #ffffff;
            cursor: pointer;
            box-shadow: 0 0 10px rgba(239, 68, 68, 0.8);
            transition: transform 0.15s ease;
        }}
        .time-slider::-webkit-slider-thumb:hover {{ transform: scale(1.25); }}

        /* Ticks on slider */
        .slider-ticks {{
            display: flex;
            justify-content: space-between;
            margin-top: 6px;
            font-size: 10px;
            color: #64748b;
        }}

        /* Windy Glowing Pulsing Fire Hotspot CSS Animation */
        @keyframes firePulse {{
            0% {{ transform: scale(0.9); opacity: 0.9; box-shadow: 0 0 4px #ef4444; }}
            50% {{ transform: scale(1.3); opacity: 1; box-shadow: 0 0 14px #f97316, 0 0 22px #ef4444; }}
            100% {{ transform: scale(0.9); opacity: 0.9; box-shadow: 0 0 4px #ef4444; }}
        }}
        .fire-marker-pulse {{
            width: 12px;
            height: 12px;
            border-radius: 50%;
            background: radial-gradient(circle, #fef08a 10%, #f97316 60%, #ef4444 100%);
            border: 1.5px solid #ffffff;
            animation: firePulse 1.8s infinite ease-in-out;
        }}

        /* Sovereignty Island Banner */
        .sovereignty-badge {{
            position: absolute;
            bottom: 110px;
            left: 20px;
            padding: 8px 14px;
            font-size: 11px;
            display: flex;
            align-items: center;
            gap: 8px;
            color: #fca5a5;
            border-left: 3px solid #ef4444;
        }}

        /* Leaflet Popups Dark Styling */
        .leaflet-popup-content-wrapper {{
            background: rgba(15, 23, 42, 0.94);
            backdrop-filter: blur(12px);
            color: #f8fafc;
            border-radius: 10px;
            border: 1px solid rgba(255, 255, 255, 0.15);
            box-shadow: 0 14px 28px rgba(0, 0, 0, 0.6);
        }}
        .leaflet-popup-tip {{ background: rgba(15, 23, 42, 0.94); }}
        .hud-popup {{ font-family: 'Inter', sans-serif; font-size: 12px; line-height: 1.5; }}
        .hud-popup h3 {{
            color: #ef4444;
            font-size: 14px;
            font-weight: 700;
            margin-bottom: 6px;
            display: flex;
            align-items: center;
            gap: 6px;
            border-bottom: 1px solid rgba(255,255,255,0.1);
            padding-bottom: 4px;
        }}
    </style>
</head>
<body>

    <!-- Bản đồ nền Leaflet -->
    <div id="map"></div>

    <!-- Khối HUD Thông tin Thương hiệu & Số liệu Tổng quan -->
    <div class="glass-panel brand-hud">
        <div class="brand-title">
            🔥 WILDFIRE RADAR <span class="badge">SATELLITE AI</span>
        </div>
        <div class="brand-sub">
            Hệ thống Giám sát Điểm nhiệt Cháy rừng Vệ tinh Viễn thám Việt Nam (Phong cách Windy.com).
        </div>
        <div class="stats-grid">
            <div class="stat-item">
                <div class="stat-val" id="hud-total-points">{total_hotspots:,}</div>
                <div class="stat-lbl">Tổng điểm nhiệt</div>
            </div>
            <div class="stat-item" style="border-left-color: #f97316;">
                <div class="stat-val" id="hud-max-frp">{max_frp:.1f} MW</div>
                <div class="stat-lbl">Bức xạ cực đại (FRP)</div>
            </div>
            <div class="stat-item" style="border-left-color: #38bdf8;">
                <div class="stat-val">{years_span}</div>
                <div class="stat-lbl">Giai đoạn lưu trữ</div>
            </div>
            <div class="stat-item" style="border-left-color: #22c55e;">
                <div class="stat-val" id="hud-active-display">Đang hiển thị</div>
                <div class="stat-lbl">Trạng thái phát sóng</div>
            </div>
        </div>
    </div>

    <!-- Hộp chọn Lớp Bản Đồ Vệ Tinh (Top Right) -->
    <div class="glass-panel layer-hud">
        <h4>CHẾ ĐỘ XEM (VIEW MODE)</h4>
        <button class="layer-btn active" id="btn-mode-all">🔥 Toàn Bộ (2018 - 2025)</button>
        <button class="layer-btn" id="btn-mode-timeline">⏱️ Tua Dòng Thời Gian</button>

        <h4 style="margin-top: 8px;">LỚP VỆ TINH (SATELLITE)</h4>
        <button class="layer-btn active" id="btn-layer-google">🛰️ Vệ Tinh Google Hybrid</button>
        <button class="layer-btn" id="btn-layer-esri">🌍 Vệ Tinh Esri HD</button>
        <button class="layer-btn" id="btn-layer-dark">🌑 Nền Tối Radar</button>
        <button class="layer-btn" id="btn-layer-osm">🗺️ Bản Đồ Đường Phố</button>

        <h4 style="margin-top: 8px;">DỮ LIỆU CHÁY (FIRE OVERLAY)</h4>
        <button class="layer-btn active" id="btn-toggle-hotspots">🔥 Điểm Cháy (Hotspots)</button>
        <button class="layer-btn active" id="btn-toggle-heatmap">🌡️ Bản Đồ Nhiệt (Heatmap)</button>
        <button class="layer-btn active" id="btn-toggle-islands">🇻🇳 Hải Đảo Chủ Quyền</button>
    </div>

    <!-- Huy hiệu Khẳng định Chủ quyền Lãnh thổ -->
    <div class="glass-panel sovereignty-badge">
        <span>🇻🇳</span> <b>Việt Nam:</b> Bao gồm trọn vẹn Quần đảo Hoàng Sa & Quần đảo Trường Sa
    </div>

    <!-- Thanh Trượt Thời Gian & Bộ Điều Khiển Windy (Bottom) -->
    <div class="glass-panel timeline-hud">
        <div class="timeline-top-row">
            <div class="player-controls">
                <button class="btn-play" id="btn-play-pause" title="Phát / Dừng">▶</button>
                <button class="btn-step" id="btn-prev-step" title="Lùi 1 tháng">⏮</button>
                <button class="btn-step" id="btn-next-step" title="Tiến 1 tháng">⏭</button>
                <button class="layer-btn" id="btn-speed" style="padding: 4px 10px; font-size: 11px;">1x</button>
            </div>
            <div class="current-time-display">
                <span id="display-date">ĐANG TẢI DỮ LIỆU...</span>
                <span class="sub" id="display-count">(0 điểm nhiệt)</span>
            </div>
        </div>
        <div class="slider-wrapper">
            <input type="range" min="0" max="100" value="0" class="time-slider" id="timeline-slider">
            <div class="slider-ticks" id="slider-ticks-container">
                <!-- Sẽ được điền tự động bằng Javascript -->
            </div>
        </div>
    </div>

    <!-- Scripts: Leaflet, Heatmap, MarkerCluster -->
    <script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
    <script src="https://unpkg.com/leaflet.heat@0.2.0/dist/leaflet-heat.js"></script>
    <script src="https://unpkg.com/leaflet.markercluster@1.5.3/dist/leaflet.markercluster.js"></script>

    <script>
        // 1. Nhúng Dữ Liệu từ Python
        const rawPoints = {points_js_str};
        const islandsData = {islands_js_str};

        // 2. Khởi tạo Bản đồ Leaflet trung tâm Việt Nam
        const map = L.map('map', {{
            center: [16.0, 107.5],
            zoom: 6,
            zoomControl: false,
            attributionControl: false
        }});

        // Leaflet Zoom Control sửa đúng phương thức addTo
        L.control.zoom({{ position: 'bottomright' }}).addTo(map);

        // Đảm bảo map tự động fit đúng kích thước sau khi load
        setTimeout(() => {{ map.invalidateSize(); }}, 250);
        window.addEventListener('resize', () => {{ map.invalidateSize(); }});

        // 3. Khai báo các Layer Bản đồ Vệ tinh
        const tileGoogle = L.tileLayer('https://mt1.google.com/vt/lyrs=y&x={{x}}&y={{y}}&z={{z}}', {{ maxZoom: 19 }});
        const tileEsri = L.tileLayer('https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{{z}}/{{y}}/{{x}}', {{ maxZoom: 18, attribution: 'Esri World Imagery' }});
        const tileDark = L.tileLayer('https://{{s}}.basemaps.cartocdn.com/dark_all/{{z}}/{{x}}/{{y}}{{r}}.png', {{ subdomains: 'abcd', maxZoom: 19 }});
        const tileOsm = L.tileLayer('https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png', {{ maxZoom: 19 }});

        // Mặc định nạp tileGoogle
        tileGoogle.addTo(map);
        let currentBaseTile = tileGoogle;

        // 4. Nhóm điểm cháy và Lớp Heatmap
        let heatmapLayer = null;
        let markersClusterGroup = (typeof L.markerClusterGroup === 'function') ? L.markerClusterGroup({{
            chunkedLoading: true,
            maxClusterRadius: 40,
            spiderfyOnMaxZoom: true,
            showCoverageOnHover: false
        }}) : L.layerGroup();

        let islandsLayerGroup = L.layerGroup().addTo(map);

        // 5. Thêm Quần đảo Hoàng Sa & Trường Sa khẳng định chủ quyền
        if (islandsData) {{
            Object.keys(islandsData).forEach(key => {{
                const isl = islandsData[key];
                if (isl && isl.center) {{
                    const marker = L.marker(isl.center, {{
                        icon: L.divIcon({{
                            className: 'custom-island-icon',
                            html: `<div style="background: rgba(239,68,68,0.9); color: white; padding: 4px 8px; border-radius: 6px; font-size: 11px; font-weight: bold; border: 1px solid #fff; box-shadow: 0 4px 10px rgba(0,0,0,0.5); white-space: nowrap;">🇻🇳 ${{isl.name}}</div>`
                        }})
                    }});
                    marker.bindPopup(`<b>${{isl.name}}</b><br>${{isl.administrative}}<br><i>Chủ quyền thiêng liêng không thể tách rời của Việt Nam</i>`);
                    islandsLayerGroup.addLayer(marker);
                }}
            }});
        }}

        // 6. Nhóm dữ liệu theo Tháng cho Dòng Thời Gian
        const monthsMap = new Map();
        rawPoints.forEach(p => {{
            const mKey = p.month_key || (p.date ? p.date.substring(0, 7) : '2024-01');
            if (!monthsMap.has(mKey)) monthsMap.set(mKey, []);
            monthsMap.get(mKey).push(p);
        }});
        const sortedMonths = Array.from(monthsMap.keys()).sort();

        let activeViewMode = 'all'; // 'all' hoặc 'timeline'

        const slider = document.getElementById('timeline-slider');
        slider.min = 0;
        slider.max = Math.max(0, sortedMonths.length - 1);

        // Tìm tháng mùa khô đỉnh điểm gần nhất (tháng 3 hoặc 4)
        let defaultIdx = Math.max(0, sortedMonths.length - 1);
        for (let i = sortedMonths.length - 1; i >= 0; i--) {{
            if (sortedMonths[i].endsWith('-03') || sortedMonths[i].endsWith('-04')) {{
                defaultIdx = i;
                break;
            }}
        }}
        slider.value = defaultIdx;

        // Điền Ticks cho Slider
        const ticksContainer = document.getElementById('slider-ticks-container');
        ticksContainer.innerHTML = '';
        const numTicks = 6;
        for (let i = 0; i < numTicks; i++) {{
            const idx = Math.floor((sortedMonths.length - 1) * (i / (numTicks - 1)));
            const span = document.createElement('span');
            span.innerText = sortedMonths[idx] || '';
            ticksContainer.appendChild(span);
        }}

        // Hàm render tập điểm lên bản đồ
        function renderPointsSet(points, labelTitle, labelCount) {{
            document.getElementById('display-date').innerText = labelTitle;
            document.getElementById('display-count').innerText = `(${{labelCount.toLocaleString()}} điểm nhiệt)`;
            document.getElementById('hud-active-display').innerText = `${{labelCount.toLocaleString()}} điểm`;

            // Cập nhật Heatmap
            if (heatmapLayer) map.removeLayer(heatmapLayer);
            if (typeof L.heatLayer === 'function') {{
                const heatData = points.map(p => [p.lat, p.lng, Math.min(Math.max(p.frp, 2.0), 60.0)]);
                heatmapLayer = L.heatLayer(heatData, {{
                    radius: 14,
                    blur: 12,
                    maxZoom: 14,
                    gradient: {{ 0.2: '#3b82f6', 0.4: '#22c55e', 0.6: '#eab308', 0.8: '#f97316', 1.0: '#ef4444' }}
                }});
                if (document.getElementById('btn-toggle-heatmap').classList.contains('active')) {{
                    heatmapLayer.addTo(map);
                }}
            }}

            // Cập nhật Marker Clusters
            markersClusterGroup.clearLayers();
            const pulseIcon = L.divIcon({{
                className: 'fire-marker-pulse-wrapper',
                html: '<div class="fire-marker-pulse"></div>',
                iconSize: [12, 12],
                iconAnchor: [6, 6]
            }});

            // Hàm tạo nội dung popup chuẩn HUD
            function buildPopupContent(p) {{
                return `
                    <div class="hud-popup">
                        <h3>🔥 ĐIỂM NHIỆT VIỄN THÁM</h3>
                        <b>Tỉnh/Thành:</b> ${{p.province}}<br>
                        <b>Tọa độ:</b> ${{p.lat}}°N, ${{p.lng}}°E<br>
                        <b>Thời gian:</b> ${{p.date}} ${{p.time}} UTC<br>
                        <b>Cảm biến:</b> ${{p.sensor}}<br>
                        <b>Bức xạ nhiệt (FRP):</b> <span style="color: #ef4444; font-weight: bold;">${{p.frp}} MW</span><br>
                        <b>Nhiệt độ sáng:</b> ${{p.bright}} K (${{(p.bright - 273.15).toFixed(1)}}°C)<br>
                        <b>Thời điểm:</b> ${{p.daynight === 'D' ? 'Ban ngày' : 'Ban đêm'}}
                    </div>
                `;
            }}

            // Tối ưu hóa hiệu năng 60 FPS: Top 50 điểm cực đại dùng icon phát sáng, các điểm còn lại dùng CircleMarker Canvas siêu nhẹ
            const sortedByFrp = [...points].sort((a, b) => b.frp - a.frp);
            const topEmbers = sortedByFrp.slice(0, 50);
            const standardPoints = sortedByFrp.slice(50, 1800);

            topEmbers.forEach(p => {{
                const m = L.marker([p.lat, p.lng], {{ icon: pulseIcon }});
                m.bindPopup(buildPopupContent(p));
                markersClusterGroup.addLayer(m);
            }});

            standardPoints.forEach(p => {{
                const r = Math.min(8, Math.max(3.5, p.frp / 8.0));
                const cm = L.circleMarker([p.lat, p.lng], {{
                    radius: r,
                    fillColor: '#f97316',
                    color: '#ffffff',
                    weight: 1,
                    opacity: 0.9,
                    fillOpacity: 0.8
                }});
                cm.bindPopup(buildPopupContent(p));
                markersClusterGroup.addLayer(cm);
            }});

            if (document.getElementById('btn-toggle-hotspots').classList.contains('active')) {{
                map.addLayer(markersClusterGroup);
            }}
        }}

        // Cập nhật theo tháng (Timeline Mode)
        function updateTimelineForIndex(idx) {{
            const curMonth = sortedMonths[idx];
            if (!curMonth) return;
            const pointsInMonth = monthsMap.get(curMonth) || [];
            renderPointsSet(pointsInMonth, `THÁNG ${{curMonth}}`, pointsInMonth.length);
        }}

        // Cập nhật chế độ Toàn bộ (All Mode)
        function showAllData() {{
            renderPointsSet(rawPoints, 'TOÀN BỘ GIAI ĐOẠN 2018 - 2025', rawPoints.length);
        }}

        // Khởi động hiển thị ban đầu: Mặc định hiển thị TOÀN BỘ dữ liệu rực rỡ
        showAllData();

        // Lắng nghe sự kiện chuyển đổi View Mode
        const btnModeAll = document.getElementById('btn-mode-all');
        const btnModeTimeline = document.getElementById('btn-mode-timeline');

        btnModeAll.addEventListener('click', () => {{
            activeViewMode = 'all';
            btnModeAll.classList.add('active');
            btnModeTimeline.classList.remove('active');
            if (isPlaying) togglePlay();
            showAllData();
        }});

        btnModeTimeline.addEventListener('click', () => {{
            activeViewMode = 'timeline';
            btnModeTimeline.classList.add('active');
            btnModeAll.classList.remove('active');
            updateTimelineForIndex(parseInt(slider.value));
        }});

        // Lắng nghe sự kiện kéo thanh trượt
        slider.addEventListener('input', (e) => {{
            if (activeViewMode !== 'timeline') {{
                activeViewMode = 'timeline';
                btnModeTimeline.classList.add('active');
                btnModeAll.classList.remove('active');
            }}
            updateTimelineForIndex(parseInt(e.target.value));
        }});

        // 7. Xử lý Playback Tự Động (Animation Loop)
        let isPlaying = false;
        let playInterval = null;
        let playSpeed = 1;

        const playBtn = document.getElementById('btn-play-pause');
        function togglePlay() {{
            if (activeViewMode !== 'timeline') {{
                activeViewMode = 'timeline';
                btnModeTimeline.classList.add('active');
                btnModeAll.classList.remove('active');
            }}
            isPlaying = !isPlaying;
            if (isPlaying) {{
                playBtn.innerText = '⏸';
                playInterval = setInterval(() => {{
                    let cur = parseInt(slider.value);
                    cur = (cur + 1) % sortedMonths.length;
                    slider.value = cur;
                    updateTimelineForIndex(cur);
                }}, 750 / playSpeed);
            }} else {{
                playBtn.innerText = '▶';
                clearInterval(playInterval);
            }}
        }}
        playBtn.addEventListener('click', togglePlay);

        document.getElementById('btn-prev-step').addEventListener('click', () => {{
            if (activeViewMode !== 'timeline') {{
                activeViewMode = 'timeline';
                btnModeTimeline.classList.add('active');
                btnModeAll.classList.remove('active');
            }}
            let cur = Math.max(0, parseInt(slider.value) - 1);
            slider.value = cur;
            updateTimelineForIndex(cur);
        }});
        document.getElementById('btn-next-step').addEventListener('click', () => {{
            if (activeViewMode !== 'timeline') {{
                activeViewMode = 'timeline';
                btnModeTimeline.classList.add('active');
                btnModeAll.classList.remove('active');
            }}
            let cur = Math.min(sortedMonths.length - 1, parseInt(slider.value) + 1);
            slider.value = cur;
            updateTimelineForIndex(cur);
        }});

        const speedBtn = document.getElementById('btn-speed');
        speedBtn.addEventListener('click', () => {{
            if (playSpeed === 1) playSpeed = 2;
            else if (playSpeed === 2) playSpeed = 4;
            else playSpeed = 1;
            speedBtn.innerText = `${{playSpeed}}x`;
            if (isPlaying) {{
                clearInterval(playInterval);
                playInterval = setInterval(() => {{
                    let cur = parseInt(slider.value);
                    cur = (cur + 1) % sortedMonths.length;
                    slider.value = cur;
                    updateTimelineForIndex(cur);
                }}, 750 / playSpeed);
            }}
        }});

        // 8. Chuyển đổi Lớp Nền Vệ Tinh (Tile Switching)
        function switchBaseTile(newTile, activeBtnId) {{
            map.removeLayer(currentBaseTile);
            newTile.addTo(map);
            currentBaseTile = newTile;
            ['btn-layer-google', 'btn-layer-esri', 'btn-layer-dark', 'btn-layer-osm'].forEach(id => {{
                const el = document.getElementById(id);
                if (el) el.classList.remove('active');
            }});
            const activeEl = document.getElementById(activeBtnId);
            if (activeEl) activeEl.classList.add('active');
        }}

        document.getElementById('btn-layer-google').addEventListener('click', () => switchBaseTile(tileGoogle, 'btn-layer-google'));
        document.getElementById('btn-layer-esri').addEventListener('click', () => switchBaseTile(tileEsri, 'btn-layer-esri'));
        document.getElementById('btn-layer-dark').addEventListener('click', () => switchBaseTile(tileDark, 'btn-layer-dark'));
        document.getElementById('btn-layer-osm').addEventListener('click', () => switchBaseTile(tileOsm, 'btn-layer-osm'));

        // Toggle Lớp Điểm Cháy
        document.getElementById('btn-toggle-hotspots').addEventListener('click', (e) => {{
            const btn = e.currentTarget;
            btn.classList.toggle('active');
            if (btn.classList.contains('active')) map.addLayer(markersClusterGroup);
            else map.removeLayer(markersClusterGroup);
        }});

        // Toggle Lớp Heatmap
        document.getElementById('btn-toggle-heatmap').addEventListener('click', (e) => {{
            const btn = e.currentTarget;
            btn.classList.toggle('active');
            if (btn.classList.contains('active')) {{
                if (heatmapLayer) map.addLayer(heatmapLayer);
            }} else {{
                if (heatmapLayer) map.removeLayer(heatmapLayer);
            }}
        }});

        // Toggle Hải đảo
        document.getElementById('btn-toggle-islands').addEventListener('click', (e) => {{
            const btn = e.currentTarget;
            btn.classList.toggle('active');
            if (btn.classList.contains('active')) map.addLayer(islandsLayerGroup);
            else map.removeLayer(islandsLayerGroup);
        }});
    </script>
</body>
</html>
"""

        dest_path.write_text(html_template, encoding="utf-8")
        print(f"[OK] Generated Windy Satellite Map successfully: {dest_path}")
        return dest_path
