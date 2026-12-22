// v6 Chặng D — Tra cứu vụ cháy: chọn một vụ trong danh mục, hoặc nhập địa phương / toạ độ / ô + ngày bất kỳ.
// Hiển thị: mô hình đã nói gì 1–3 ngày trước (hindcast strict, tính sẵn), hạng cả nước / trong tỉnh kèm mốc ngẫu nhiên,
// vệ tinh thấy gì quanh đó, tin báo (link đã kiểm / chưa kiểm chứng), thời tiết và cấp Nesterov tại ngày as-of.
import React, { useEffect, useMemo, useState } from 'react'
import { ArrowDownRight, ArrowUpRight, ExternalLink, MapPin, Search, Satellite } from 'lucide-react'
import { apiV4, type LookupEvent, type LookupMeta, type LookupPlace, type LookupResult } from '../lib/apiV4'
import { MapCanvas, type MapCell, type MapPoint } from './MapCanvas'
import { Card, Empty, LoadState, Seg, num, useFitRows, usePager } from './ui'

const ROMAN = ['', 'I', 'II', 'III', 'IV', 'V']
const TIER: Record<string, { t: string; cls: string; help: string }> = {
  alert: { t: 'Cảnh báo chính', cls: 'bg-red-50 text-red-700 ring-red-200', help: 'Xác suất vượt ngưỡng cảnh báo riêng của ô này (ngưỡng theo ô và theo số ngày báo trước; cả nước ~52 ô/ngày)' },
  watch5: { t: 'Top 5 %', cls: 'bg-orange-50 text-orange-700 ring-orange-200', help: 'Trong 140 ô rủi ro nhất cả nước nhưng xác suất chưa vượt ngưỡng cảnh báo riêng của ô, nên không phát cảnh báo chính' },
  watch10: { t: 'Top 10 %', cls: 'bg-amber-50 text-amber-700 ring-amber-200', help: 'Trong 279 ô rủi ro nhất (1/10 diện tích, bắt khoảng 1/2 ô cháy) nhưng chưa vượt ngưỡng cảnh báo' },
  none: { t: 'Ngoài top 10 %', cls: 'bg-slate-50 text-slate-600 ring-slate-200', help: 'Mô hình không xếp ô này vào nhóm cần chú ý' },
}
const SPLIT: Record<string, { t: string; cls: string }> = {
  train: { t: 'Năm huấn luyện · trong mẫu', cls: 'bg-amber-50 text-amber-800 ring-amber-200' },
  val: { t: 'Val 2024 · dùng chọn mô hình', cls: 'bg-sky-50 text-sky-800 ring-sky-200' },
  test: { t: 'Test · ngoài mẫu', cls: 'bg-emerald-50 text-emerald-800 ring-emerald-200' },
}
const SRC: Record<string, string> = {
  link_ok: 'text-emerald-700', auto: 'text-sky-700', unverified: 'text-rose-700', satellite: 'text-slate-600',
}

function Chip({ cls, children, title }: { cls: string; children: React.ReactNode; title?: string }) {
  return <span title={title} className={`inline-flex items-center whitespace-nowrap rounded-full px-1.5 py-[1px] text-[10.5px] font-semibold ring-1 ${cls}`}>{children}</span>
}

function place(e: LookupEvent): string {
  const parts = [e.commune, e.district, e.province].filter(Boolean)
  return parts.length ? parts.join(', ') : e.place_text ?? e.event_id
}

function parseFree(s: string): { lat: number; lon: number } | { grid: string } | null {
  const m = s.trim().match(/^(-?\d+(?:\.\d+)?)\s*[,; ]\s*(-?\d+(?:\.\d+)?)$/)
  if (m) return { lat: Number(m[1]), lon: Number(m[2]) }
  if (/^VN_010_\d{4}_\d{5}$/.test(s.trim())) return { grid: s.trim() }
  return null
}

export function LookupPage() {
  const [meta, setMeta] = useState<LookupMeta | null>(null)
  const [metaErr, setMetaErr] = useState<string | null>(null)
  const [mode, setMode] = useState<'catalog' | 'free'>('catalog')
  const [qs, setQs] = useState('')
  const [kind, setKind] = useState<'press' | 'satellite_gfa'>('press')
  const [list, setList] = useState<LookupEvent[] | null>(null)
  const [total, setTotal] = useState(0)
  const [sel, setSel] = useState<string | null>(null)
  const [free, setFree] = useState('')
  const [sugg, setSugg] = useState<LookupPlace[]>([])
  const [pt, setPt] = useState<{ lat: number; lon: number; label: string } | { grid: string; label: string } | null>(null)
  const [date, setDate] = useState('2025-03-15')
  const [res, setRes] = useState<LookupResult | null>(null)
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState<string | null>(null)

  useEffect(() => { apiV4.lookupMeta().then(setMeta).catch((e) => setMetaErr(String(e.message ?? e))) }, [])
  useEffect(() => {
    const t = setTimeout(() => {
      apiV4.lookupEvents(qs, undefined, kind, 400).then((r) => { setList(r.items); setTotal(r.total) }).catch((e) => setErr(String(e.message ?? e)))
    }, 250)
    return () => clearTimeout(t)
  }, [qs, kind])
  useEffect(() => {  // tự mở vụ đầu tiên có toạ độ để trang không trống
    if (list && !sel && !res && mode === 'catalog') {
      const first = list.find((e) => e.grid_id && e.fire_date >= '2012-03-01')
      if (first) runEvent(first)
    }
  }, [list]) // eslint-disable-line react-hooks/exhaustive-deps
  useEffect(() => {
    if (mode !== 'free' || free.trim().length < 2 || parseFree(free)) { setSugg([]); return }
    const t = setTimeout(() => apiV4.lookupPlaces(free).then((r) => setSugg(r.items)).catch(() => setSugg([])), 250)
    return () => clearTimeout(t)
  }, [free, mode])

  const runEvent = (e: LookupEvent) => {
    setSel(e.event_id)
    setBusy(true); setErr(null)
    apiV4.lookup({ event_id: e.event_id }).then(setRes).catch((x) => { setErr(String(x.message ?? x)); setRes(null) }).finally(() => setBusy(false))
  }
  const runFree = (p = pt, d = date) => {
    const parsed = parseFree(free)
    const target = parsed ? ('grid' in parsed ? { grid: parsed.grid, label: parsed.grid } : { ...parsed, label: free.trim() }) : p
    if (!target) { setErr('Nhập tên xã/huyện/tỉnh rồi chọn gợi ý, hoặc toạ độ "vĩ độ, kinh độ", hoặc mã ô VN_010_…'); return }
    setPt(target); setSel(null); setBusy(true); setErr(null)
    const o = 'grid' in target ? { grid_id: target.grid, date: d } : { lat: target.lat, lon: target.lon, date: d }
    apiV4.lookup(o).then(setRes).catch((x) => { setErr(String(x.message ?? x)); setRes(null) }).finally(() => setBusy(false))
  }

  const [listRef, listRows] = useFitRows(38, 30, 4)
  const pager = usePager(list ?? [], listRows)

  const cells: MapCell[] = useMemo(() => {
    if (!res) return []
    const l1 = res.models?.find((m) => m.key === 'v50')?.leads[0] ?? res.models?.[0]?.leads[0]
    const lvl = l1 ? ({ alert: 4, watch5: 3, watch10: 2, none: 1 } as const)[l1.tier] : 1
    return [{ id: res.cell.grid_id, lat: res.cell.lat, lon: res.cell.lon, half: 0.05, level: lvl, ring: true,
      tip: `${res.cell.grid_id}<br/>${res.cell.province ?? ''}${l1 ? `<br/>trước 1 ngày: hạng ${num(l1.rank)} / ${res.tiers.n_cells}` : ''}` }]
  }, [res])
  const points: MapPoint[] = useMemo(() => {
    if (!res) return []
    const p: MapPoint[] = []
    for (const k of ['viirs', 'modis'] as const) {
      for (const s of res.satellite[k]?.points ?? []) p.push({ lat: s.lat, lon: s.lon, color: k === 'viirs' ? '#0F172A' : '#64748B', radius: 3, tip: `${k.toUpperCase()} ${s.date} · ${s.km} km` })
    }
    p.push({ lat: res.cell.query_lat, lon: res.cell.query_lon, color: '#FF6B35', radius: 5, strong: true, tip: res.event ? 'Vị trí vụ cháy (theo geocode)' : 'Điểm tra cứu' })
    return p
  }, [res])

  if (metaErr) return <LoadState err={metaErr} hint="Máy chủ chưa có dữ liệu tra cứu tính sẵn (data/v4/lookup)." />

  return (
    <div className="grid min-h-0 grid-rows-[auto_minmax(0,1fr)] gap-2 lg:h-full">
      <div className="flex flex-wrap items-center gap-2 rounded-2xl border border-[#EEF0F3] bg-white px-3 py-1.5 text-xs shadow-sm">
        <Seg value={mode} onChange={setMode} options={[{ v: 'catalog', label: 'Vụ trong danh mục' }, { v: 'free', label: 'Nhập tự do' }]} />
        {mode === 'free' ? (
          <>
            <div className="relative">
              <input value={free} onChange={(e) => { setFree(e.target.value); setPt(null) }} placeholder="Xã/huyện/tỉnh · hoặc 21.43, 105.85 · hoặc VN_010_…"
                className="w-[300px] rounded border px-2 py-0.5" />
              {sugg.length > 0 && !pt && (
                <div className="absolute left-0 top-full z-[1000] mt-1 max-h-[260px] w-[360px] overflow-y-auto rounded-lg border bg-white shadow-lg">
                  {sugg.map((s) => (
                    <button key={`${s.label}${s.lat}`} type="button" className="block w-full truncate px-2 py-1 text-left hover:bg-[#F1F5F9]"
                      onClick={() => { setPt({ lat: s.lat, lon: s.lon, label: s.label }); setFree(s.label); setSugg([]) }}>
                      <span className="mr-1 text-[10px] uppercase text-[#94A3B8]">{s.level}</span>{s.label}
                    </button>
                  ))}
                </div>
              )}
            </div>
            <span>ngày cháy</span>
            <input type="date" value={date} min={meta?.t_start} max={meta?.t_end} onChange={(e) => setDate(e.target.value)} className="rounded border px-1.5 py-0.5" />
            <button type="button" onClick={() => runFree()} disabled={busy} className="rounded-lg bg-[#FF6B35] px-3 py-1 font-semibold text-white shadow-sm hover:bg-[#F25A22] disabled:opacity-50">
              {busy ? 'Đang tra…' : 'Tra cứu'}
            </button>
          </>
        ) : (
          <>
            <div className="flex items-center gap-1 rounded border px-1.5">
              <Search className="h-3.5 w-3.5 text-[#94A3B8]" />
              <input value={qs} onChange={(e) => setQs(e.target.value)} placeholder="Tìm tỉnh, huyện, xã, tên vụ…" className="w-[220px] py-0.5 outline-none" />
            </div>
            <Seg size="xs" value={kind} onChange={setKind} options={[{ v: 'press', label: 'Tin báo' }, { v: 'satellite_gfa', label: 'Vệ tinh GFA' }]} />
            <span className="text-[#64748B]">{num(total)} vụ</span>
          </>
        )}
        <span className="ml-auto text-[10.5px] text-[#64748B]">
          {meta ? `Dữ liệu ${meta.t_start} → ${meta.t_end} · mô hình ${meta.models.map((m) => m.release).join(', ')} · v6 chưa phát hành` : ''}
        </span>
      </div>

      <div className="grid min-h-0 grid-cols-1 gap-2 lg:grid-cols-[280px_minmax(0,1fr)_300px]">
        <Card title={mode === 'catalog' ? 'Danh mục vụ cháy' : 'Cách dùng'} bodyRef={listRef} bodyClass="pr-2"
          help="Danh mục hợp nhất: 50 + 23 vụ người dùng tuyển (link mở được), vụ trong catalog cũ, tin Google News, và vụ vệ tinh GFA. Link catalog cũ chưa kiểm chứng bị ẩn.">
          {mode === 'catalog' ? (
            list === null ? <LoadState rows={8} /> : !list.length ? <Empty>Không có vụ nào khớp.</Empty> : (
              <>
                {pager.view.map((e) => (
                  <button key={e.event_id} type="button" onClick={() => runEvent(e)}
                    className={`mb-0.5 block w-full rounded-lg px-2 py-1 text-left text-[11.5px] ring-1 ${sel === e.event_id ? 'bg-[#FFF7ED] ring-[#FDBA74]' : 'ring-transparent hover:bg-[#F8FAFC]'}`}>
                    <div className="flex items-center gap-1">
                      <span className="font-mono-num font-semibold">{e.fire_date}</span>
                      {e.sat_detected === false && <Chip cls="bg-rose-50 text-rose-700 ring-rose-200" title="Vệ tinh không thấy điểm cháy trong 10 km ± 1 ngày">vệ tinh bỏ sót</Chip>}
                      {e.source.status === 'unverified' && <Chip cls="bg-slate-50 text-slate-500 ring-slate-200" title={e.source.label}>link chưa kiểm</Chip>}
                    </div>
                    <div className="truncate text-[#475569]">{place(e)}</div>
                  </button>
                ))}
                {pager.bar}
              </>
            )
          ) : (
            <div className="space-y-1.5 text-[11.5px] leading-snug text-[#475569]">
              <p>Nhập <b>tên xã / huyện / tỉnh</b> (ranh giới trước 7/2025) rồi chọn gợi ý, hoặc <b>toạ độ</b> “vĩ độ, kinh độ”, hoặc <b>mã ô</b> 0,1°. Chọn ngày rồi bấm <b>Tra cứu</b>.</p>
              <p>Không cần có tin báo: trang vẫn cho biết mô hình đã nói gì 1–3 ngày trước, vệ tinh thấy gì quanh đó, và thời tiết hôm ấy.</p>
              <p className="rounded-lg bg-[#F8FAFC] p-2 ring-1 ring-[#EEF2F7]">{meta?.note}</p>
              {pt && <p className="flex items-center gap-1"><MapPin className="h-3.5 w-3.5 text-[#FF6B35]" />{pt.label}</p>}
            </div>
          )}
        </Card>

        <div className="flex min-h-0 min-w-0 flex-col gap-2 overflow-y-auto">
          {err && <div className="shrink-0 rounded-lg border border-red-200 bg-red-50 px-3 py-1.5 text-xs text-[#DC2626]">{err}</div>}
          {!res ? <Card className="flex-1"><LoadState rows={8} hint={busy ? 'Đang tra cứu…' : 'Chọn một vụ hoặc nhập địa điểm + ngày'} /></Card> : <Result r={res} />}
        </div>

        <div className="flex min-h-0 min-w-0 flex-col gap-2">
          <Card className="h-[220px] shrink-0" bodyClass="p-1" title="Vị trí" help="Ô 0,1° đang tra (viền đậm, màu = tầng hiển thị trước 1 ngày của v5.0); chấm cam = vị trí vụ/điểm tra; chấm đen = điểm VIIRS, xám = MODIS trong 10 km ± 1 ngày.">
            {res ? <MapCanvas cells={cells} points={points} focus={{ lat: res.cell.query_lat, lon: res.cell.query_lon, zoom: 10 }} /> : <Empty>—</Empty>}
          </Card>
          {res && <SatCard r={res} />}
        </div>
      </div>
    </div>
  )
}

function Result({ r }: { r: LookupResult }) {
  const e = r.event
  const sp = SPLIT[r.split]
  return (
    <>
      <Card className="shrink-0" title={
        <span className="flex items-center gap-1.5">
          <span>{e ? place(e) : `${r.cell.province ?? ''} · ô ${r.cell.grid_id}`}</span>
          <span className="font-mono-num text-[#64748B]">{r.date}</span>
          {sp && <Chip cls={sp.cls} title={r.split_note}>{sp.t}</Chip>}
        </span>
      } help={r.split_note}>
        <div className="space-y-0.5 text-[11.5px] leading-snug text-[#475569]">
          {e ? (
            <>
              {e.title && <div className="truncate font-medium text-[#1F2937]" title={e.title}>{e.title}</div>}
              <div className="flex flex-wrap items-center gap-x-2">
                <span className={SRC[e.source.status]}>{e.source.label}</span>
                {e.source.url && <a href={e.source.url} target="_blank" rel="noreferrer" className="inline-flex items-center gap-0.5 text-[#0369A1] underline">mở bài <ExternalLink className="h-3 w-3" /></a>}
                {e.area_ha != null && <span>· {num(e.area_ha, 1)} ha</span>}
                {e.flags.includes('multi_site') && <Chip cls="bg-violet-50 text-violet-700 ring-violet-200" title="Bài nêu nhiều điểm cháy / cả cụm vụ: toạ độ chỉ đại diện">nhiều điểm cháy</Chip>}
                {e.date_precision === 'month' && <Chip cls="bg-violet-50 text-violet-700 ring-violet-200">chỉ biết tháng</Chip>}
                {e.geo_level && <span title="Mức chính xác của toạ độ">· vị trí theo {({ commune: 'xã', district: 'huyện', province: 'tỉnh', catalog_coords: 'catalog', given_coords: 'toạ độ' } as Record<string, string>)[e.geo_level] ?? e.geo_level}{e.geo_err_km ? ` (±${num(e.geo_err_km, 0)} km)` : ''}</span>}
              </div>
            </>
          ) : (
            <div>{r.press_note ?? (r.events_near.length ? `Có ${r.events_near.length} vụ trong danh mục gần đó (xem bên phải).` : '')}</div>
          )}
          <div className="text-[10.5px] text-[#64748B]">Ô {r.cell.grid_id} · {r.cell.province}{r.cell.province_old && r.cell.province_old !== r.cell.province ? ` (cũ: ${r.cell.province_old})` : ''} · vùng {r.cell.region}{r.cell.snapped_km != null ? ` · điểm tra cách tâm ô ${r.cell.snapped_km} km` : ''}</div>
        </div>
      </Card>
      {!r.available ? (
        <Card className="flex-1"><Empty>{r.unavailable_reason}</Empty></Card>
      ) : (
        <>
          <ModelTable r={r} />
          <WeatherCard r={r} />
        </>
      )}
    </>
  )
}

function ModelTable({ r }: { r: LookupResult }) {
  const n = r.tiers.n_cells
  return (
    <Card className="shrink-0" title="Mô hình đã nói gì trước ngày cháy" help={
      <>Điểm “che dữ liệu” (hindcast strict): mô hình lõi, chỉ dùng dữ liệu tới ngày as-of, không dùng dự báo thời tiết (không có lưu trữ dự báo trước 2024). Hạng 1 = rủi ro nhất trong {num(n)} ô cả nước. Mốc ngẫu nhiên: ô chính xác trung vị 50 %; ô tốt nhất trong 9 ô quanh đó trung vị {r.baseline.best3x3_median_pct} % ({Math.round(r.baseline.best3x3_p_top5 * 100)} % khả năng lọt top 5 % dù chọn bừa).</>
    }>
      <table className="w-full text-[11.5px] [&_td]:pr-2 [&_th]:pr-2">
        <thead className="text-left text-[10px] uppercase tracking-wide text-[#64748B]">
          <tr className="whitespace-nowrap"><th className="py-0.5">Mô hình</th><th>Trước</th><th>Xác suất</th><th title="Hạng trong 2.793 ô cả nước · phân vị (top %)">Hạng cả nước</th><th>Hạng tỉnh</th><th>Tầng</th><th title="Phân vị (top %) của ô xếp hạng tốt nhất trong 9 ô quanh vị trí (bù sai số vị trí)">Ô 3×3</th></tr>
        </thead>
        <tbody>
          {r.models?.map((m) => m.leads.map((l, i) => (
            <tr key={`${m.key}${l.lead}`} className={`whitespace-nowrap ${i === 0 ? 'border-t border-[#EEF2F7]' : ''}`}>
              <td className="py-[1px] font-semibold">{i === 0 ? m.release : ''}</td>
              <td title={`as-of ${l.as_of}`}>{l.lead} ngày</td>
              <td className="font-mono-num">{(l.p * 100).toFixed(1)}%</td>
              <td className="font-mono-num">{num(l.rank)} <span className="text-[10.5px] text-[#64748B]">({l.pct}%)</span></td>
              <td className="font-mono-num">{num(l.rank_prov)}/{l.n_prov}</td>
              <td><Chip cls={TIER[l.tier].cls} title={`${TIER[l.tier].help}. Ngưỡng của ô: ${(l.threshold * 100).toFixed(1)} %. Hôm đó cả nước có ${l.n_alerts_day} ô vượt ngưỡng.`}>{TIER[l.tier].t}</Chip></td>
              <td className="font-mono-num">{l.best3x3_pct}%</td>
            </tr>
          )))}
        </tbody>
      </table>
      <div className="mt-1 text-[10.5px] leading-snug text-[#64748B]">
        “Top 5 %/10 %” = trong 140/279 ô rủi ro nhất nhưng chưa vượt ngưỡng cảnh báo riêng của ô. Chọn bừa: ô chính xác ~top 50 %, ô tốt nhất 3×3 ~top {r.baseline.best3x3_median_pct} %. v6 không đạt tiêu chí val 2024, chưa có ở đây.
        {r.sub005 && r.sub005.cells.length > 0 && <> · Lớp 0,05° ({r.sub005.model}, trước 1 ngày): ô con tốt nhất top {Math.min(...r.sub005.cells.map((c) => c.pct))}% / {num(r.sub005.n_sub)} (tham khảo, không strict).</>}
      </div>
    </Card>
  )
}

function WeatherCard({ r }: { r: LookupResult }) {
  const w = r.weather_asof
  if (!w) return null
  const items: Array<[string, string, string?]> = [
    ['FWI', `${w.fwi}`, `cao hơn ${w.fwi_pct_nat}% ô cả nước`],
    ['Nesterov', `cấp ${ROMAN[w.nesterov_class]}`, `${num(w.nesterov)} (cách Kiểm lâm)`],
    ['Ngày không mưa', `${w.dry_days}`, `mưa as-of ${w.rain24} mm`],
    ['Ẩm thấp nhất', `${w.rh_min}%`, `gió ${w.wind_max} km/h · ${w.t_max}°C`],
    ['Lịch sử cháy', `${w.clim_pct_nat}%`, 'phân vị cả nước, mùa này'],
  ]
  return (
    <Card className="min-h-0 flex-1" title={`Vì sao mô hình xếp như vậy (thời tiết ngày ${w.as_of})`} help="Thời tiết ERA5-Land và điểm cháy vệ tinh tại ngày as-of (trước 1 ngày). Lịch sử cháy = tần suất cháy của ô vào thời điểm này trong năm (2012–2023), xếp phân vị cả nước. Các dòng lý do là quy tắc đơn giản đọc từ các số này, không phải giải thích nội bộ của mô hình.">
      <div className="grid grid-cols-5 gap-1.5 text-center">
        {items.map(([l, v, h]) => (
          <div key={l} className="rounded-lg bg-[#F8FAFC] px-1 py-1 ring-1 ring-[#EEF2F7]">
            <div className="truncate text-[9.5px] font-semibold uppercase tracking-wide text-[#64748B]">{l}</div>
            <div className="font-mono-num text-[14px] font-bold leading-tight text-[#0F172A]">{v}</div>
            <div className="truncate text-[9.5px] text-[#64748B]" title={h}>{h}</div>
          </div>
        ))}
      </div>
      <ul className="mt-1.5 space-y-0.5 text-[11.5px] leading-snug">
        {(r.reasons ?? []).map((x) => (
          <li key={x.text} className="flex items-start gap-1">
            {x.dir === 'up' ? <ArrowUpRight className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#DC2626]" /> : <ArrowDownRight className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#047857]" />}
            <span>{x.text}</span>
          </li>
        ))}
        {!r.reasons?.length && <li className="text-[#64748B]">Không có yếu tố nổi bật: thời tiết và lịch sử cháy đều ở mức trung bình.</li>}
      </ul>
    </Card>
  )
}

function SatCard({ r }: { r: LookupResult }) {
  const s = r.satellite
  const line = (k: 'viirs' | 'modis', name: string) => {
    const v = s[k]
    if (!v) return <div>{name}: không có dữ liệu</div>
    if (!v.covered) return <div>{name}: ngoài thời gian có dữ liệu ({v.coverage})</div>
    return <div><b className="font-mono-num">{v.n}</b> điểm {name}{v.n ? '' : v.nearest_km != null ? ` (gần nhất ${v.nearest_km} km)` : ''}</div>
  }
  return (
    <Card className="min-h-0 flex-1" title={<span className="flex items-center gap-1"><Satellite className="h-4 w-4" />Vệ tinh và tin báo quanh đó</span>}
      help={`Điểm cháy VIIRS 375 m và MODIS 1 km trong ${s.radius_km} km quanh vị trí, từ ${s.window}. Tin báo: vụ khác trong danh mục cách ≤ 15 km, ± 3 ngày.`}>
      <div className="space-y-0.5 text-[11.5px] text-[#475569]">
        {line('viirs', 'VIIRS')}
        {line('modis', 'MODIS')}
        {s.detected === false && <div className="rounded-lg bg-rose-50 px-2 py-1 text-[11px] text-rose-800 ring-1 ring-rose-200">{s.note}</div>}
        {s.detected === true && <div className="text-[11px] text-emerald-700">Vệ tinh có thấy cháy quanh đây trong khoảng thời gian này.</div>}
        <div className="pt-1 text-[10.5px] font-semibold uppercase tracking-wide text-[#64748B]">Vụ khác gần đó</div>
        {r.events_near.length ? r.events_near.slice(0, 4).map((e) => (
          <div key={e.event_id} className="truncate" title={`${e.title ?? ''} · ${e.source.label}`}>
            <span className="font-mono-num">{e.fire_date}</span> · {e.km} km · {place(e)}
          </div>
        )) : <div className="text-[11px]">{r.press_note ?? 'Không có vụ nào khác trong danh mục.'}</div>}
      </div>
    </Card>
  )
}
