// Dữ liệu lớp bản đồ tĩnh (apps/web/public/layers, dựng bằng scripts/build_map_layers.py). Chỉ tải khi cần, mỗi file một lần.
import type { Feature, FeatureCollection, MultiPolygon } from 'geojson'

export interface ProvinceProps { kind: 'province'; id: string; slug: string; name: string; area_km2: number; bbox: Bbox; centroid: [number, number] }
export interface OffshoreProps { kind: 'offshore'; slug: string; name: string; note: string; bbox: Bbox }
export interface ProtectedProps {
  osm_id: number; category: string; name: string; name_source: string; km2: number; provinces: string[]
  /** Khác rỗng = thông tin OSM còn điểm cần người soát lại. */
  review: string
}
export interface ForestProps { slug: string; name: string; tree_km2: number; land_km2: number; tree_share: number; drawn_km2: number }
export type Bbox = [number, number, number, number]
export type ProvinceFeature = Feature<MultiPolygon, ProvinceProps>
type Ring = number[][]

const cache = new Map<string, Promise<unknown>>()
function load<T>(path: string): Promise<T> {
  let p = cache.get(path) as Promise<T> | undefined
  if (!p) {
    p = fetch(`${import.meta.env.BASE_URL}layers/${path}`).then((r) => {
      if (!r.ok) throw new Error('Không tải được lớp bản đồ')
      return r.json() as Promise<T>
    })
    p.catch(() => cache.delete(path)) // lỗi mạng thì lần bật sau tải lại
    cache.set(path, p)
  }
  return p
}

export const loadProvinces = () => load<FeatureCollection<MultiPolygon, ProvinceProps | OffshoreProps>>('provinces_34.geojson')
export const loadProtected = () => load<FeatureCollection<MultiPolygon, ProtectedProps>>('protected_areas.geojson')
export const loadForest = (slug: string) =>
  load<FeatureCollection<MultiPolygon, ForestProps> & { label: string; note: string }>(`forest/${slug}.geojson`)

// ───────── điểm nằm trong đa giác (lọc khung bao trước, rồi đếm số lần cắt cạnh) ─────────
function inRing(x: number, y: number, r: Ring): boolean {
  let inside = false
  for (let i = 0, j = r.length - 1; i < r.length; j = i++) {
    const [xi, yi] = r[i], [xj, yj] = r[j]
    if (yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside
  }
  return inside
}

const boxes = new WeakMap<object, Bbox[]>()
function partBoxes(g: MultiPolygon): Bbox[] {
  let b = boxes.get(g)
  if (!b) {
    b = g.coordinates.map(([outer]) => {
      const xs = outer.map((p) => p[0]), ys = outer.map((p) => p[1])
      return [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)]
    })
    boxes.set(g, b)
  }
  return b
}

export function contains(g: MultiPolygon, lat: number, lon: number): boolean {
  return partBoxes(g).some(([w, s, e, n], i) => {
    if (lon < w || lon > e || lat < s || lat > n) return false
    const [outer, ...holes] = g.coordinates[i]
    return inRing(lon, lat, outer) && !holes.some((h) => inRing(lon, lat, h))
  })
}

export function findAt<P>(fc: FeatureCollection<MultiPolygon, P>, lat: number, lon: number): Feature<MultiPolygon, P> | null {
  return fc.features.find((f) => contains(f.geometry, lat, lon)) ?? null
}
