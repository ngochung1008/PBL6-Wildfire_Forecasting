/// <reference types="vite/client" />
import type { Map as LeafletMap } from 'leaflet'

// Bản đồ nền cấu hình được qua biến môi trường Vite (apps/web/.env.production), để triển khai thương mại dùng nhà
// cung cấp có hợp đồng/API key. Mặc định (phát triển, demo): Esri World Topo/Imagery không kèm key; điều khoản Esri
// yêu cầu tài khoản ArcGIS Location Platform (API key) khi dùng trong sản phẩm thương mại.
//   VITE_BASEMAP_TOPO_URL, VITE_BASEMAP_IMAGERY_URL : mẫu URL tile {z}/{x}/{y}
//   VITE_BASEMAP_ATTRIBUTION                         : dòng ghi nguồn bắt buộc của nhà cung cấp
const env = import.meta.env as Record<string, string | undefined>

export const BASEMAP_TOPO_URL =
  env.VITE_BASEMAP_TOPO_URL ?? 'https://server.arcgisonline.com/ArcGIS/rest/services/World_Topo_Map/MapServer/tile/{z}/{y}/{x}'
// Nền sáng (mặc định của giao diện v4): Esri World Light Gray Canvas, kèm lớp nhãn địa danh riêng.
export const BASEMAP_LIGHT_URL =
  env.VITE_BASEMAP_LIGHT_URL ?? 'https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Base/MapServer/tile/{z}/{y}/{x}'
export const BASEMAP_LIGHT_LABELS_URL =
  env.VITE_BASEMAP_LIGHT_LABELS_URL ??
  'https://server.arcgisonline.com/ArcGIS/rest/services/Canvas/World_Light_Gray_Reference/MapServer/tile/{z}/{y}/{x}'
export const BASEMAP_IMAGERY_URL =
  env.VITE_BASEMAP_IMAGERY_URL ?? 'https://server.arcgisonline.com/ArcGIS/rest/services/World_Imagery/MapServer/tile/{z}/{y}/{x}'
export const BASEMAP_ATTRIBUTION = env.VITE_BASEMAP_ATTRIBUTION ?? 'Tiles &copy; Esri'
/** Xem từ xa thì hai nhãn chủ quyền nhỏ lại cho khỏi che bản đồ; chữ vẫn đủ và không bao giờ bị ẩn. */
export function compactLabelsWhenFar(map: LeafletMap) {
  const update = () => map.getContainer().classList.toggle('map-far', map.getZoom() < 7)
  map.on('zoomend', update)
  update()
}

// Ranh giới tỉnh, khu bảo tồn lấy từ OpenStreetMap (ODbL); lớp cây che phủ và đường bờ từ ESA WorldCover → luôn ghi nguồn.
export const DATA_ATTRIBUTION = '&copy; OpenStreetMap contributors (ODbL) | &copy; ESA WorldCover 10 m (CC BY 4.0)'
