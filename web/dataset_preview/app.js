/* Real local datasets only. No credentials or synthetic observations. */
'use strict';
const D = window.ATLAS_DATA;
const $ = id => document.getElementById(id);
const names = ['forests', 'gfs', 'snpp', 'noaa20', 'worldcover', 'boundary'];
const state = {day: 9, variable: 'temp', focus: 'forests', selected: null, allFires: false, playing: null};
const palettes = {
  temp: {label: 'Nhiệt độ trung bình', unit: '°C', min: 12, max: 34, colors: ['#e5f0ce', '#edc66a', '#bd533a']},
  rh: {label: 'Độ ẩm tương đối', unit: '%', min: 30, max: 100, colors: ['#f3d99f', '#8fc2b4', '#287b87']},
  wind: {label: 'Tốc độ gió trung bình', unit: 'm/s', min: 0, max: 16, colors: ['#e3eced', '#85aaa9', '#315a6c']},
  rain: {label: 'Mưa tích lũy 24 giờ', unit: 'mm', min: 0, max: 60, colors: ['#f0f2df', '#8ac9bd', '#286389']}
};
const land = {
  10: ['Cây gỗ', '#196a41'], 20: ['Cây bụi', '#d29d3a'], 30: ['Đồng cỏ', '#d8d560'],
  40: ['Đất canh tác', '#efaf97'], 50: ['Khu xây dựng', '#ca433a'], 60: ['Đất trống / thưa cây', '#b9b8b2'],
  70: ['Băng tuyết', '#ebf1f5'], 80: ['Mặt nước', '#3987c5'], 90: ['Đất ngập nước', '#45acac'],
  95: ['Rừng ngập mặn', '#49a075'], 100: ['Rêu / địa y', '#cab27c']
};
const descriptions = {
  forests: ['Từng khu rừng có tên', 'Rê chuột vào đa giác có viền để làm nổi vùng và xem tên, tỉnh. Bấm khu đó hoặc kết quả tìm kiếm để phóng tới. Đây là các khu bảo tồn có cây gỗ trong nguồn Open Development Vietnam, mốc tham chiếu 2016; chưa phải danh mục tất cả rừng.'],
  gfs: ['Ô lưới khí tượng', 'Mỗi ô vuông là dữ liệu GFS 0,25° — cỡ vài chục km. Đổi biến để xem màu của nhiệt độ, độ ẩm, gió hoặc mưa. Đây là dự báo thời tiết được phát từ run 00 UTC.'],
  snpp: ['Điểm nhiệt từ S-NPP', 'Mỗi chấm đỏ là một quan sát VIIRS trên vệ tinh S-NPP. Kích thước chấm biểu thị FRP tương đối; không phải diện tích cháy. Bấm điểm để đọc thời gian, độ tin cậy và nhiệt độ sáng.'],
  noaa20: ['Điểm nhiệt từ NOAA-20', 'Mỗi chấm tím là một quan sát VIIRS trên vệ tinh NOAA-20. Hai vệ tinh có thể nhìn thấy cùng một khu vực; không được cộng số điểm thành số vụ cháy.'],
  worldcover: ['Ảnh phân loại lớp phủ', 'Mỗi màu là một loại bề mặt theo WorldCover 2021. Đã lưu 14 tile gốc ở 10 m; ảnh trên bản đồ được giảm mẫu để mở nhanh. Bấm ảnh để đọc lớp phủ tại pixel xem trước.'],
  boundary: ['Đa giác ranh giới', 'Đây là đường bao Việt Nam (ADM0) từ geoBoundaries, dùng giới hạn dữ liệu. Nó là hình học GeoJSON, không phải điểm cháy hay biến thời tiết.']
};
const map = L.map('map', {preferCanvas: true, zoomControl: true, zoomSnap: .25, minZoom: 4, maxZoom: 14}).setView([16, 106], 5);
map.createPane('landcover'); map.getPane('landcover').style.zIndex = 250;
map.createPane('weather'); map.getPane('weather').style.zIndex = 350;
map.createPane('outline'); map.getPane('outline').style.zIndex = 450;
map.createPane('forests'); map.getPane('forests').style.zIndex = 475;
map.createPane('observations'); map.getPane('observations').style.zIndex = 500;
const layers = Object.fromEntries(names.map(name => [name, L.layerGroup()]));
const base = L.tileLayer('https://tile.openstreetmap.org/{z}/{x}/{y}.png', {maxZoom: 18, attribution: '&copy; OpenStreetMap contributors'});
const boundaryLayer = L.geoJSON(D.boundary, {pane: 'outline', style: {color: '#155b45', weight: 1.6, fillColor: '#d5e5d9', fillOpacity: .12}});
boundaryLayer.on('click', e => {if (!$('layer-gfs').checked && !$('layer-worldcover').checked) inspectBoundary(e.latlng);});
map.on('resize', () => map.fitBounds(boundaryLayer.getBounds(), {padding: [20,20]}));
layers.boundary.addLayer(boundaryLayer);
const forestLayers = new Map();
const forestRenderer = L.svg({pane: 'forests'});
const observationsRenderer = L.svg({pane: 'observations'});
function forestStyle(highlight = false, selected = false) {
  return {color: selected ? '#b36d19' : highlight ? '#e5a32f' : '#224f47', weight: highlight || selected ? 3 : 1.3,
    opacity: .95, fillColor: highlight || selected ? '#f2b73e' : '#2d7960', fillOpacity: highlight || selected ? .35 : .06};
}
const forestGeometry = L.geoJSON(D.forests, {
  pane: 'forests', renderer: forestRenderer, bubblingMouseEvents: false, style: () => forestStyle(),
  onEachFeature(feature, layer) {
    const p = feature.properties;
    forestLayers.set(p.id, layer);
    layer.bindTooltip(`<strong>${escapeHtml(p.designation)} ${escapeHtml(p.name)}</strong><span>${escapeHtml(p.provinces.join(' · ') || 'Chưa xác định tỉnh')}</span><small>Ranh giới nguồn 2016 · Bấm để phóng tới</small>`, {sticky: true, className: 'forest-tooltip', direction: 'top'});
    layer.on('mouseover', () => {layer.setStyle(forestStyle(true, state.selected?.id === p.id)); layer.bringToFront(); if(!state.selected) inspectForest(feature, false);});
    layer.on('mouseout', () => layer.setStyle(forestStyle(false, state.selected?.id === p.id)));
    layer.on('click', () => selectForest(p.id));
    layer.on('add', () => {const element = layer.getElement(); if(element) {element.dataset.forestId = p.id; element.setAttribute('aria-label', `${p.designation} ${p.name}`);}});
  }
});
layers.forests.addLayer(forestGeometry);
let imageCanvas = null;
if (D.worldcover.image) {
  const overlay = L.imageOverlay(D.worldcover.image, D.worldcover.bounds, {pane: 'landcover', opacity: .92, interactive: true});
  layers.worldcover.addLayer(overlay);
  const preview = new Image();
  preview.onload = () => {const canvas = document.createElement('canvas'); canvas.width = preview.width; canvas.height = preview.height; canvas.getContext('2d', {willReadFrequently: true}).drawImage(preview, 0, 0); imageCanvas = canvas;};
  preview.src = D.worldcover.image;
}
map.on('click', e => {if ($('layer-worldcover').checked && !$('layer-gfs').checked) inspectLand(e.latlng);});

function escapeHtml(value) {return String(value ?? '').replace(/[&<>"']/g, char => ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[char]));}
function number(value, digits = 1) {return Number(value).toLocaleString('vi-VN', {maximumFractionDigits: digits});}
function vnDate(day) {return new Date(day + 'T00:00:00Z').toLocaleDateString('vi-VN', {day: '2-digit', month: '2-digit', year: 'numeric', timeZone: 'UTC'});}
function formatTime(iso) {return new Date(iso).toLocaleString('vi-VN', {timeZone: 'Asia/Ho_Chi_Minh', hour: '2-digit', minute: '2-digit', day: '2-digit', month: '2-digit'});}
function interpolateColor(value, config) {
  const t = Math.max(0, Math.min(1, (value - config.min) / (config.max - config.min))) * 2;
  const segment = Math.min(1, Math.floor(t)), f = t - segment;
  const a = config.colors[segment].match(/\w\w/g).map(x => parseInt(x, 16));
  const b = config.colors[segment + 1].match(/\w\w/g).map(x => parseInt(x, 16));
  return '#' + a.map((x, i) => Math.round(x + (b[i] - x) * f).toString(16).padStart(2, '0')).join('');
}
function weatherDay() {return D.gfs.days?.find(day => day.date === D.dates[state.day]);}
function pointsFor(sensor) {const points = D.firms.sensors?.[sensor]?.points || []; return state.allFires ? points : points.filter(point => point.date === D.dates[state.day]);}
function setFocus(name) {state.focus = name; $('explain-title').textContent = descriptions[name][0]; $('explain-text').textContent = descriptions[name][1];}
function clearForestSelection() {
  if(state.selected?.type === 'forests') forestLayers.get(state.selected.id)?.setStyle(forestStyle());
  state.selected = null;
}
function inspectForest(feature, selected = true) {
  const p = feature.properties;
  setFocus('forests');
  if(selected) {clearForestSelection(); state.selected = {type: 'forests', id: p.id}; forestLayers.get(p.id).setStyle(forestStyle(false, true));}
  inspector(selected ? 'Rừng / Đang chọn' : 'Rừng / Xem nhanh', [
    ['Tên trong nguồn', p.name], ['Loại khu', p.designation], ['Tỉnh / thành giao ranh giới', p.provinces.join('; ') || 'Chưa xác định'],
    ['Diện tích đa giác', number(p.area_km2) + ' km²'], ['Cây gỗ / ngập mặn ước tính', number(p.tree_preview_percent) + ' % mẫu xem trước'],
    ['Điểm bên trong / vĩ, kinh độ', p.label_point.join(', ')], ['Trạng thái trong nguồn', p.source_statuses.join('; ')], ['Mốc ranh giới', '28/07/2016']
  ], 'Vị trí tỉnh được suy ra bằng giao đa giác với bộ tinhthanhpho.com, phiên bản 2026.10.8. Diện tích là đa giác khu bảo tồn; tỷ lệ cây gỗ chỉ ước tính từ ảnh WorldCover xem trước ~550 m, không phải kiểm kê diện tích rừng.');
  const actions = document.createElement('div'); actions.className = 'forest-record-actions';
  const zoom = document.createElement('button'); zoom.className = 'small-button'; zoom.textContent = 'Phóng tới khu này'; zoom.addEventListener('click', () => selectForest(p.id)); actions.append(zoom);
  const source = document.createElement('a'); source.href = D.forests.source.url; source.target = '_blank'; source.rel = 'noopener'; source.textContent = 'Nguồn ranh giới ↗'; actions.append(source);
  $('inspector').append(actions);
}
function selectForest(id) {
  const layer = forestLayers.get(id); if(!layer) return;
  if(!$('layer-forests').checked) {$('layer-forests').checked = true; refresh();}
  inspectForest(layer.feature); layer.bringToFront();
  map.fitBounds(layer.getBounds(), {padding: [45,45], maxZoom: 10, animate: false});
  layer.openTooltip(L.latLng(layer.feature.properties.label_point));
  if(innerWidth <= 720) document.querySelector('.map-area').scrollIntoView({block: 'center'});
}
function activateForestMode() {
  for(const name of ['forests','worldcover','boundary']) $('layer-'+name).checked = true;
  setFocus('forests'); refresh();
}
function normalizeSearch(value) {return value.normalize('NFD').replace(/[\u0300-\u036f]/g,'').replace(/đ/g,'d').replace(/Đ/g,'D').toLowerCase();}
function renderForestSearch() {
  const query = normalizeSearch($('forest-search').value.trim()), province = $('forest-province').value;
  const results = D.forests.features.filter(({properties:p}) => (!province || p.provinces.includes(province)) && normalizeSearch(p.name + ' ' + p.provinces.join(' ') + ' ' + p.designation).includes(query));
  const featured = ['Cúc Phương', 'Bạch Mã', 'Cát Tiên'];
  const visible = query || province ? results.slice(0,6) : featured.map(name => results.find(f => f.properties.name === name)).filter(Boolean);
  $('forest-results').replaceChildren();
  for(const {properties:p} of visible) {
    const button = document.createElement('button'); button.className = 'forest-result'; button.dataset.forestResult = p.id;
    button.innerHTML = `<strong>${escapeHtml(p.name)}</strong><span>${escapeHtml(p.provinces.join(' · ') || p.designation)}</span>`;
    button.addEventListener('click', () => selectForest(p.id)); $('forest-results').append(button);
  }
  $('forest-search-status').textContent = query || province ? `${results.length} khu phù hợp${results.length > 6 ? ' · Hiện 6 kết quả đầu, nhập cụ thể hơn' : ''}` : `${D.forests.features.length} khu có tên · Gợi ý để bắt đầu`;
}
function inspector(kind, rows, note = '') {
  $('record-kind').textContent = kind;
  $('inspector').innerHTML = '<table class="record-table"><tbody>' + rows.map(([a,b]) => `<tr><td>${escapeHtml(a)}</td><td>${escapeHtml(b)}</td></tr>`).join('') + '</tbody></table>' + (note ? `<p class="record-note">${escapeHtml(note)}</p>` : '');
}
function inspectGrid(index) {
  const day = weatherDay(), grid = D.gfs.grid[index];
  if (!day) return;
  clearForestSelection(); state.selected = {type: 'gfs', index}; setFocus('gfs');
  inspector('GFS / Ô lưới', [['Vĩ độ, kinh độ', grid.join(', ')], ['Ngày run / UTC', day.date + ' / 00:00'], ['Khoảng dự báo VN', formatTime(day.valid_from) + ' → ' + formatTime(day.valid_to)], ['Nhiệt độ TB', number(day.temp[index]) + ' °C'], ['Nhiệt độ cao nhất', number(day.temp_max[index]) + ' °C'], ['Độ ẩm TB', number(day.rh[index]) + ' %'], ['Tốc độ gió TB', number(day.wind[index]) + ' m/s'], ['Mưa 24 giờ', number(day.rain[index]) + ' mm']], 'Giá trị giải mã từ GRIB GFS thực. Màu ô không biểu thị nguy cơ cháy và không phải kết quả AI.');
}
function inspectPoint(point, sensor) {
  clearForestSelection(); state.selected = {type: sensor, point}; setFocus(sensor);
  const iso = `${point.date}T${point.time.slice(0,2)}:${point.time.slice(2,4)}:00Z`;
  inspector(sensor === 'snpp' ? 'VIIRS / S-NPP' : 'VIIRS / NOAA-20', [['Vĩ độ, kinh độ', `${point.lat}, ${point.lon}`], ['Quan sát UTC', point.date + ' ' + point.time.slice(0,2) + ':' + point.time.slice(2,4)], ['Giờ Việt Nam', formatTime(iso)], ['FRP', number(point.frp) + ' MW'], ['Độ tin cậy gốc', point.confidence], ['Nhiệt độ sáng I4', number(point.bright) + ' K'], ['Ngày / đêm', point.daynight === 'D' ? 'Ngày' : 'Đêm'], ['Nguồn', point.source]], 'Một quan sát điểm nhiệt vệ tinh. Chưa xác minh là cháy rừng; FRP không phải diện tích hay nhiệt độ ngọn lửa.');
}
function inspectBoundary(latlng) {clearForestSelection(); setFocus('boundary'); inspector('GeoJSON / ADM0', [['Tên', 'Việt Nam'], ['Hình học', D.boundary.features[0].geometry.type], ['Số feature', D.boundary.features.length], ['Vị trí bấm', `${latlng.lat.toFixed(4)}, ${latlng.lng.toFixed(4)}`]], 'Ranh giới quốc gia được giữ cố định trong bản xem dữ liệu này.');}
function inspectLand(latlng) {
  clearForestSelection(); setFocus('worldcover');
  const [[south,west],[north,east]] = D.worldcover.bounds;
  let code = null;
  if (imageCanvas && latlng.lat >= south && latlng.lat <= north && latlng.lng >= west && latlng.lng <= east) {
    const x = Math.min(imageCanvas.width-1, Math.floor((latlng.lng-west)/(east-west)*imageCanvas.width));
    const y = Math.min(imageCanvas.height-1, Math.floor((north-latlng.lat)/(north-south)*imageCanvas.height));
    try {const pixel = imageCanvas.getContext('2d').getImageData(x,y,1,1).data; if (pixel[3]) code = Object.keys(land).find(c => land[c][1].toLowerCase() === '#' + [...pixel.slice(0,3)].map(v => v.toString(16).padStart(2,'0')).join(''));} catch { /* file:// canvas restrictions; local HTTP preview supports pixel lookup */ }
  }
  inspector('Raster / WorldCover', [['Vị trí bấm', `${latlng.lat.toFixed(4)}, ${latlng.lng.toFixed(4)}`], ['Mã lớp xem trước', code || 'Không có giá trị'], ['Loại lớp phủ', code ? land[code][0] : 'Ngoài mask / không đọc được pixel'], ['Năm / phiên bản', '2021 / v200'], ['Độ phân giải gốc', '10 m'], ['Lớp xem trước', '0,005° (~550 m)']], 'Pixel xem trước dùng lấy mẫu gần nhất từ tile gốc, không phải phân loại mới. Muốn đọc chính xác ở 10 m cần truy xuất GeoTIFF gốc.');
}
function renderWeather() {
  layers.gfs.clearLayers(); const day = weatherDay(); if (!day || !$('layer-gfs').checked) return;
  const config = palettes[state.variable];
  D.gfs.grid.forEach(([lat,lon], index) => {
    const value = day[state.variable][index];
    L.rectangle([[lat-.125,lon-.125],[lat+.125,lon+.125]], {pane: 'weather', color: '#ffffff', weight: .45, opacity: .65, fillColor: interpolateColor(value,config), fillOpacity: .82}).on('click', e => {L.DomEvent.stopPropagation(e); inspectGrid(index);}).bindTooltip(`${config.label}: ${number(value)} ${config.unit}`).addTo(layers.gfs);
  });
}
function renderFires(sensor) {
  layers[sensor].clearLayers();
  if (!$('layer-' + sensor).checked) return;
  pointsFor(sensor).forEach(point => {
    L.circleMarker([point.lat,point.lon], {pane: 'observations', renderer: observationsRenderer, bubblingMouseEvents: false, radius: Math.min(10,3.7+Math.sqrt(Math.max(0,point.frp))*.35), color: '#fff', weight: .8, fillColor: sensor === 'snpp' ? '#d34b3a' : '#92529d', fillOpacity: .85}).on('click', e => {L.DomEvent.stopPropagation(e); inspectPoint(point,sensor);}).bindTooltip(`${sensor === 'snpp' ? 'S-NPP' : 'NOAA-20'} · FRP ${number(point.frp)} MW`).addTo(layers[sensor]);
  });
}
function updateLegend() {
  const html = [];
  if ($('layer-gfs').checked) {const c=palettes[state.variable]; html.push(`<strong>GFS · ${c.label} (${c.unit})</strong><div class="legend-gradient" style="background:linear-gradient(90deg,${c.colors.join(',')})"></div><div class="legend-limits"><span>${c.min}</span><span>≥ ${c.max}</span></div>`);}
  if ($('layer-worldcover').checked) {html.push('<strong style="margin-top:10px">WorldCover 2021</strong>'); for(const [code,[name,color]] of Object.entries(land)) if(D.worldcover.class_counts_preview?.[code]) html.push(`<div class="legend-line"><i class="swatch" style="background:${color}"></i>${name}</div>`);}
  for(const [sensor,title,color] of [['snpp','VIIRS S-NPP','#d34b3a'],['noaa20','VIIRS NOAA-20','#92529d']]) if($('layer-'+sensor).checked) html.push(`<div class="legend-line"><i class="swatch" style="background:${color};border-radius:50%"></i>${title} · Điểm nhiệt</div>`);
  if($('layer-boundary').checked) html.push('<div class="legend-line"><i class="swatch" style="border:1px solid #155b45"></i>Ranh giới Việt Nam</div>');
  if($('layer-forests').checked) html.unshift('<div class="legend-line"><i class="swatch forest-swatch"></i>Khu rừng có tên · Nguồn 2016</div>');
  $('legend').innerHTML = html.length ? html.join('') : 'Chọn một lớp dữ liệu ở bên trái.';
}
function refresh() {
  if(state.selected && !$('layer-'+state.selected.type).checked) clearForestSelection();
  $('count-forests').textContent = D.forests.features.length + ' khu có tên';
  $('forest-hint').hidden = !$('layer-forests').checked;
  $('forest-hint').textContent = $('layer-snpp').checked || $('layer-noaa20').checked ? 'Bấm chấm để xem điểm nhiệt · Bấm vùng có viền để xem rừng' : 'Rê chuột vào vùng có viền để xem tên · Bấm để phóng tới';
  $('map-caption').textContent = $('layer-forests').checked ? 'Ranh giới khu bảo tồn: nguồn 2016 · Cây gỗ: WorldCover 2021 · Chưa phủ toàn bộ rừng.' : 'Bấm một ô hoặc điểm để xem bản ghi. Nền đường phố cần internet.';
  $('selected-date').textContent = vnDate(D.dates[state.day]); $('day-slider').value=state.day;
  $('previous').disabled=state.day===0; $('next').disabled=state.day===9;
  $('count-gfs').textContent=number(D.gfs.grid?.length||0,0)+' ô / ngày';
  $('count-worldcover').textContent=`10 m · ${D.worldcover.tiles?.length||0} tile gốc`;
  for(const sensor of ['snpp','noaa20']) $('count-'+sensor).textContent=D.firms.sensors?.[sensor]?.status==='ready' ? number(pointsFor(sensor).length,0)+' điểm đang chọn' : 'Chưa có dữ liệu';
  for(const name of names) {const active=$('layer-'+name).checked; document.querySelector(`[data-card="${name}"]`).classList.toggle('active',active); if(active) layers[name].addTo(map); else map.removeLayer(layers[name]);}
  renderWeather(); renderFires('snpp'); renderFires('noaa20'); updateLegend();
  const day=weatherDay();
  $('time-description').textContent=day ? `GFS run 00 UTC (07:00 VN), dự báo ${formatTime(day.valid_from)} → ${formatTime(day.valid_to)} giờ VN. Điểm VIIRS lọc theo ngày quan sát UTC${state.allFires?' — đang xem cả 10 ngày':''}.` : 'GFS chưa sẵn sàng cho ngày này.';
  const c=palettes[state.variable], values=day?.[state.variable]||[];
  $('day-summary').innerHTML=`<div><span class="summary-number">${number(D.gfs.grid?.length||0,0)}</span><span class="summary-label">ô GFS giao Việt Nam</span></div><div><span class="summary-number">${number(pointsFor('snpp').length+pointsFor('noaa20').length,0)}</span><span class="summary-label">quan sát VIIRS được chọn</span></div>${values.length?`<div style="grid-column:1/-1"><span class="summary-label">${c.label}: ${number(Math.min(...values))} – ${number(Math.max(...values))} ${c.unit}</span></div>`:''}`;
  if($('layer-forests').checked && !$('layer-gfs').checked) {
    const parks = D.forests.features.filter(f => f.properties.designation === 'Vườn quốc gia').length;
    $('day-summary').innerHTML = `<div><span class="summary-number">${D.forests.features.length}</span><span class="summary-label">khu có tên trong bộ dữ liệu</span></div><div><span class="summary-number">${parks}</span><span class="summary-label">vườn quốc gia trong bộ dữ liệu</span></div><div style="grid-column:1/-1"><span class="summary-label">Ranh giới nguồn 2016 · Không đổi theo thanh ngày</span></div>`;
  }
  const total=(D.firms.sensors?.snpp?.count||0)+(D.firms.sensors?.noaa20?.count||0);
  $('status-line').textContent=D.firms.status==='ready'?`10 ngày · ${D.gfs.files||0} tệp GFS · ${number(total,0)} quan sát VIIRS · 14 tile WorldCover`:'FIRMS chưa đầy đủ. Xem trạng thái trong manifest.json.';
  if(state.selected?.type==='gfs') inspectGrid(state.selected.index);
}
for(const name of names) $('layer-'+name).addEventListener('change',()=>{setFocus(name);refresh();});
document.querySelectorAll('[data-solo]').forEach(button=>button.addEventListener('click',()=>{const name=button.dataset.solo; for(const other of names) $('layer-'+other).checked=other===name; setFocus(name); refresh();}));
$('variable').addEventListener('change',()=>{state.variable=$('variable').value; $('layer-gfs').checked=true; setFocus('gfs');refresh();});
$('day-slider').addEventListener('input',()=>{state.day=Number($('day-slider').value);refresh();});
$('all-fires').addEventListener('change',()=>{state.allFires=$('all-fires').checked;refresh();});
$('previous').addEventListener('click',()=>{state.day=Math.max(0,state.day-1);refresh();});
$('next').addEventListener('click',()=>{state.day=Math.min(9,state.day+1);refresh();});
$('play').addEventListener('click',()=>{if(state.playing){clearInterval(state.playing);state.playing=null;$('play').textContent='Phát';}else{$('play').textContent='Dừng';state.playing=setInterval(()=>{state.day=(state.day+1)%10;refresh();},1500);}});
$('basemap').addEventListener('change',()=>{$('basemap').checked?base.addTo(map):map.removeLayer(base);});
$('fit-map').addEventListener('click',()=>map.fitBounds(boundaryLayer.getBounds(),{padding:[20,20]}));
$('reset').addEventListener('click',()=>{for(const name of names) $('layer-'+name).checked=['forests','worldcover','boundary'].includes(name);state.variable='temp';$('variable').value='temp';state.day=9;state.allFires=false;clearForestSelection();$('forest-search').value='';$('forest-province').value='';renderForestSearch();$('all-fires').checked=false;setFocus('forests');$('record-kind').textContent='Chưa chọn';$('inspector').innerHTML='<div class="empty-state"><span class="crosshair" aria-hidden="true">＋</span><p>Rê chuột vào vùng có viền hoặc tìm tên khu rừng bên trái. Bấm để phóng tới và giữ thông tin.</p></div>';if(state.playing){clearInterval(state.playing);state.playing=null;$('play').textContent='Phát';}refresh();map.fitBounds(boundaryLayer.getBounds(),{padding:[20,20]});});
const forestProvinces = [...new Set(D.forests.features.flatMap(f => f.properties.provinces))].sort((a,b) => a.localeCompare(b, 'vi'));
for(const province of forestProvinces) $('forest-province').add(new Option(province, province));
$('forest-search').addEventListener('input', renderForestSearch);
$('forest-search').addEventListener('keydown', event => {if(event.key === 'Enter') {$('forest-results').querySelector('button')?.click();}});
$('forest-province').addEventListener('change', renderForestSearch);
$('forest-mode').addEventListener('click', activateForestMode);
renderForestSearch();
setFocus('forests'); refresh(); map.fitBounds(boundaryLayer.getBounds(),{padding:[20,20]});
window.ATLAS_TEST={state,layers,map,forestLayers,inspectGrid,inspectPoint,pointsFor,refresh};
