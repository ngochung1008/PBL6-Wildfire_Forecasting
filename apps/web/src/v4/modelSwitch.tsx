// Bộ chuyển đổi mô hình và các phần vẽ chung cho một "mặt dự báo" (bản đồ 79 ngày và bản tin shared2 khi có nguồn mới).
// Lựa chọn 1 = shared2 (v5U hoặc X5s), Lựa chọn 2 = v5.0 + NWP. Mỗi mô hình có nhãn và ngưỡng riêng, luôn ghi kèm.
import React, { useMemo, useState } from 'react'
import { ArrowRight, Check as CheckIcon, PauseCircle } from 'lucide-react'
import {
  apiV4, RISK_COLORS, RISK_LABELS, RISK_TEXT,
  type GridCell, type LabelKey, type ModelDay, type ModelKey, type ModelsResponse, type WindowKey,
} from '../lib/apiV4'
import { MapCanvas, type MapCell, type MapPoint } from './MapCanvas'
import { Card, HelpTip, Seg, useFitRows, usePager } from './ui'

export const MODEL_SHORT: Record<ModelKey, string> = { v5U: 'v5U', X5s: 'X5s', v50: 'v5.0 + NWP' }
export const WINDOW_VI: Record<WindowKey, string> = { '24h': '24 giờ', '48h': '48 giờ', '72h': '72 giờ' }
export const LABEL_HELP: Record<LabelKey, string> = {
  L0: 'Nhãn L0 của VNFire: ô có điểm nhiệt VIIRS trên rừng, mỗi ngày lấy một vệ tinh.',
  LU: 'Nhãn LU của shared2: gộp hai vệ tinh S-NPP và NOAA-20, tính cả rừng và đất hoang, nên có nhiều ô cháy hơn L0.',
}
export const p100 = (v: number | null | undefined, d = 1) => (v == null ? '—' : `${(v * 100).toFixed(d).replace('.', ',')} %`)
export const dm = (iso: string) => `${iso.slice(8, 10)}/${iso.slice(5, 7)}`
export const dmy = (iso: string) => `${dm(iso)}/${iso.slice(0, 4)}`

let gridP: Promise<GridCell[]> | null = null
export function loadGrid(): Promise<GridCell[]> {
  if (!gridP) {
    gridP = apiV4.modelGrid().then((g) => g.cells).catch((e) => {
      gridP = null
      throw e
    })
  }
  return gridP
}

export function LabelTag({ label }: { label: LabelKey }) {
  const cls = label === 'LU' ? 'bg-[#EDE9FE] text-[#5B21B6]' : 'bg-[#D1FAE5] text-[#065F46]'
  return <span className={`whitespace-nowrap rounded-md px-1.5 py-px text-[11px] font-bold ${cls}`} title={LABEL_HELP[label]}>Nhãn {label}</span>
}

function Fact({ children, title }: { children: React.ReactNode; title?: string }) {
  return <span className="whitespace-nowrap rounded-md bg-[#F3F4F6] px-1.5 py-px text-[11px] font-semibold text-[#374151]" title={title}>{children}</span>
}

/** `selected` = lựa chọn của người dùng; `shown` = mô hình thực sự đang hiển thị (có thể khác khi Lựa chọn 1 chưa có bản tin). */
export function ModelSwitcher({ selected, shown, onChange, info, place, onOpenArchive }: {
  selected: ModelKey
  shown: ModelKey
  onChange: (m: ModelKey) => void
  info: ModelsResponse
  place: 'archive' | 'live'
  onOpenArchive?: () => void
}) {
  // Nhớ bản shared2 vừa dùng, để từ Lựa chọn 2 quay lại đúng bản đó.
  const [sub, setSub] = useState<'v5U' | 'X5s'>(selected === 'X5s' ? 'X5s' : 'v5U')
  const variant = selected === 'v50' ? sub : selected
  const pick = (m: ModelKey) => {
    if (m !== 'v50') setSub(m)
    onChange(m)
  }
  const s2 = info.models.find((m) => m.key === variant)!
  const v5 = info.models.find((m) => m.key === 'v50')!
  const paused = place === 'live' && s2.live.status !== 'ready'
  const box = (on: boolean) =>
    `flex min-w-0 flex-wrap items-center gap-x-2 gap-y-1 rounded-2xl border-2 bg-white px-2.5 py-1.5 ${on ? 'border-[#0B3D2E]' : 'border-[#E5E7EB]'}`
  const head = (n: 1 | 2, on: boolean, title: string, onClick: () => void) => (
    <button type="button" role="radio" aria-checked={on} onClick={onClick} className="group flex shrink-0 items-center gap-2 text-left">
      <span className={`flex h-5 w-5 items-center justify-center rounded-full border-2 ${on ? 'border-[#0B3D2E] bg-[#0B3D2E] text-white' : 'border-[#9CA3AF] bg-white group-hover:border-[#0B3D2E]'}`}>
        {on && <CheckIcon className="h-3 w-3" strokeWidth={4} />}
      </span>
      <span className="leading-tight">
        <span className="block text-[10.5px] font-semibold text-[#6B7280]">Lựa chọn {n}</span>
        <span className="block whitespace-nowrap text-[13.5px] font-extrabold text-[#1F2937]">{title}</span>
      </span>
    </button>
  )
  return (
    <div role="radiogroup" aria-label="Chọn mô hình" className="grid grid-cols-1 gap-2 lg:grid-cols-[minmax(0,1.45fr)_minmax(0,1fr)]">
      <div className={box(shown !== 'v50')}>
        {head(1, shown !== 'v50', 'shared2', () => pick(variant))}
        <Seg<'v5U' | 'X5s'> size="xs" value={variant} onChange={pick}
          options={[{ v: 'v5U', label: 'v5U · nhẹ', title: '6 LightGBM (2 cho mỗi khung 24/48/72 giờ) và 1 U-Net dùng chung cả 3 khung' }, { v: 'X5s', label: 'X5s · 18 mô hình', title: '18 mô hình con: 6 LightGBM (2 cho mỗi khung 24/48/72 giờ), 9 CNN và 3 GNN dùng chung cả 3 khung' }]} />
        {paused ? (
          <span className="flex min-w-0 flex-1 items-center gap-2">
            <span className="flex min-w-0 items-center gap-1 text-[12px] font-semibold leading-tight text-[#92400E]">
              <PauseCircle className="h-4 w-4 shrink-0" />
              <span>Tạm ngừng cập nhật sau {dmy(s2.live.last_date ?? info.archive.to)}</span>
              <HelpTip text={s2.live.reason ?? 'Chưa có dự báo mới.'} />
            </span>
            {onOpenArchive && (
              <button type="button" onClick={onOpenArchive} className="ml-auto inline-flex shrink-0 items-center gap-1 rounded-lg bg-[#FEF3C7] px-2 py-1 text-[12px] font-bold text-[#92400E] hover:bg-[#FDE68A]">
                Xem {dm(info.archive.from)}–{dm(info.archive.to)} <ArrowRight className="h-3.5 w-3.5" />
              </button>
            )}
          </span>
        ) : (
          <span className="flex flex-wrap items-center gap-1">
            <LabelTag label="LU" />
            <Fact title="Xác suất có ít nhất một lần cháy trong 24, 48 hoặc 72 giờ tới">Cộng dồn 24/48/72 giờ</Fact>
            <Fact title={s2.limits[0]}>Fold F5</Fact>
          </span>
        )}
      </div>
      <div className={box(shown === 'v50')}>
        {head(2, shown === 'v50', 'v5.0 + NWP', () => pick('v50'))}
        <span className="flex flex-wrap items-center gap-1">
          <LabelTag label="L0" />
          <Fact title="Xác suất cháy của từng ngày riêng, từ ngày mai đến 7 ngày sau">Ngày đơn 1–7 ngày</Fact>
          {place === 'archive' && <Fact title="Khung 48 và 72 giờ ghép từ các ngày đơn bằng công thức 1 − ∏(1 − p), để đứng cạnh shared2">48/72 giờ: quy đổi</Fact>}
          {place === 'live' && v5.live.as_of && <Fact title="Ngày phát hành bản tin đang hiển thị">Bản tin {dmy(v5.live.as_of)}</Fact>}
        </span>
      </div>
    </div>
  )
}

/** Thang màu của MỘT mô hình: mốc xác suất thật và tên nhãn, vì hai mô hình không chung ngưỡng. */
export function ModelScale({ d }: { d: ModelDay }) {
  return (
    <div className="w-[236px] text-[#1F2937]">
      <div className="flex items-center justify-between gap-1 text-[12px] font-bold">
        <span>{MODEL_SHORT[d.model]} · {WINDOW_VI[d.window]}</span>
        <LabelTag label={d.label} />
      </div>
      <div className="mt-1 grid grid-cols-4 gap-[2px]">
        {[2, 3, 4, 5].map((k) => {
          const cut = d.level_cuts[String(k)]
          return (
            <div key={k} className={cut == null ? 'opacity-45' : ''} title={cut == null ? 'Không có mức này: 4 lần ngưỡng đã vượt 100 %' : undefined}>
              <div className="h-2.5 rounded-[3px]" style={{ background: RISK_COLORS[k] }} />
              <div className="text-[10.5px] font-semibold leading-tight" style={{ color: RISK_TEXT[k] }}>{k === 3 ? 'Cảnh báo' : RISK_LABELS[k]}</div>
              <div className="font-mono-num text-[10px] leading-tight text-[#374151]">{cut == null ? 'không có' : `≥ ${p100(cut)}`}</div>
            </div>
          )
        })}
      </div>
      <div className="mt-1 text-[10.5px] leading-snug text-[#4B5563]">
        {d.converted ? 'Quy đổi cộng dồn từ các ngày đơn. ' : ''}Ngưỡng riêng của mô hình này: cùng màu ở hai mô hình không phải cùng xác suất.
      </div>
    </div>
  )
}

/** Bản đồ + danh sách ô đứng đầu của một mặt dự báo. `side` là phần chèn phía trên danh sách (điểm số ngày). */
export function ModelDayView({ d, grid, side, loading, showTruth, showLow }: {
  d: ModelDay
  grid: GridCell[]
  side?: React.ReactNode
  loading?: boolean
  showTruth: boolean
  showLow: boolean
}) {
  const [focus, setFocus] = useState<{ lat: number; lon: number; zoom?: number } | null>(null)
  const sets = useMemo(() => (d.truth ? { L0: new Set(d.truth.L0), LU: new Set(d.truth.LU) } : null), [d])
  const fireText = (i: number) => {
    if (!sets) return ''
    const a = sets.L0.has(i), b = sets.LU.has(i)
    return a && b ? 'có cháy theo L0 và LU' : b ? 'có cháy chỉ theo LU' : a ? 'có cháy chỉ theo L0' : 'không thấy cháy'
  }
  const span = d.target_dates.length > 1 ? `${dm(d.target_dates[0])}–${dm(d.target_dates[d.target_dates.length - 1])}` : dm(d.date)
  const cells: MapCell[] = useMemo(
    () => grid.flatMap((c, i) => {
      const lv = d.level[i]
      if (lv < (showLow ? 2 : 3)) return []
      return [{ id: c.grid_id, lat: c.lat, lon: c.lon, half: 0.05, level: lv, p: d.p[i],
        tip: `<b>${c.province ?? ''}</b> · ${c.grid_id}<br/>${MODEL_SHORT[d.model]}, ${WINDOW_VI[d.window]}, nhãn ${d.label}: <b>${p100(d.p[i])}</b> (ngưỡng ${p100(d.threshold)})<br/>Hạng ${d.rank[i]} trong 2.793 ô · ${lv >= 3 ? 'vượt ngưỡng cảnh báo' : 'dưới ngưỡng'}${sets ? `<br/>Thực tế: ${fireText(i)}` : ''}` }]
    }),
    // eslint-disable-next-line react-hooks/exhaustive-deps
    [d, grid, showLow, sets],
  )
  const points: MapPoint[] = useMemo(() => {
    if (!sets || !showTruth) return []
    return [...new Set([...sets.LU, ...sets.L0])].map((i) => {
      const both = sets.L0.has(i)
      return { lat: grid[i].lat, lon: grid[i].lon, radius: 3, color: both ? '#111827' : '#FFFFFF', stroke: both ? '#FFFFFF' : '#111827', weight: both ? 0.8 : 1.6,
        tip: `<b>Ô ${fireText(i)}</b> · ${grid[i].province ?? ''}<br/>${MODEL_SHORT[d.model]} xếp hạng ${d.rank[i]}, xác suất ${p100(d.p[i])}${d.level[i] >= 3 ? ', đã cảnh báo' : ', không cảnh báo'}` }
    })
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [sets, showTruth, grid, d])
  const top = useMemo(() => d.rank.map((r, i) => [r, i] as const).filter(([r]) => r <= d.budget_k).sort((a, b) => a[0] - b[0]).map(([, i]) => i), [d])
  const [ref, rows] = useFitRows(24.5, 58, 3)
  const pager = usePager(top, rows)
  return (
    <div className="grid min-h-0 grid-cols-1 gap-2.5 lg:h-full lg:grid-cols-[minmax(0,1fr)_390px]">
      <Card className="h-[60dvh] lg:h-auto" bodyClass="!overflow-hidden !p-1.5 !pt-0"
        title={`${MODEL_SHORT[d.model]} · ${d.target_dates.length > 1 ? `có cháy trong ${span}` : `ngày ${span}`} · ${d.alerts} ô vượt ngưỡng`}
        right={<span className="text-[11.5px] text-[#4B5563]">{loading ? 'Đang tải…' : `Dự báo từ tối ${dmy(d.as_of)}`}</span>}>
        <MapCanvas cells={cells} points={points} focus={focus}
          legend={<>
            <ModelScale d={d} />
            {sets && showTruth && (
              <div className="flex flex-col gap-0.5 border-t border-[#E5E7EB] pt-1 text-[11px] text-[#1F2937]">
                <span className="flex items-center gap-1.5"><span className="h-2.5 w-2.5 rounded-full bg-[#111827]" />Ô cháy thật theo L0 ({d.truth!.L0.length})</span>
                <span className="flex items-center gap-1.5"><span className="h-2.5 w-2.5 rounded-full border-2 border-[#111827] bg-white" />Chỉ có theo LU ({d.truth!.LU.filter((i) => !sets.L0.has(i)).length})</span>
              </div>
            )}
          </>} />
      </Card>
      <div className="flex min-h-0 min-w-0 flex-col gap-2.5">
        {side}
        <Card className="min-h-[220px] lg:min-h-0 lg:flex-1" bodyRef={ref} bodyClass="!overflow-hidden" title={`${d.budget_k} ô rủi ro cao nhất`}
          right={<LabelTag label={d.label} />} help={`Xếp theo điểm của ${MODEL_SHORT[d.model]}. Bấm một dòng để bản đồ bay tới ô đó.`}>
          <table className="w-full text-[12px]">
            <thead>
              <tr className="text-left text-[11px] text-[#4B5563]">
                <th className="w-8 font-semibold">#</th><th className="font-semibold">Tỉnh</th><th className="text-right font-semibold">Xác suất</th>
                <th className="pl-3 font-semibold">Mức</th>{sets && <th className="text-right font-semibold">Cháy thật</th>}
              </tr>
            </thead>
            <tbody>
              {pager.view.map((i, j) => (
                <tr key={i} onClick={() => setFocus({ lat: grid[i].lat, lon: grid[i].lon, zoom: 9 })} title={grid[i].grid_id}
                  className="cursor-pointer border-t border-[#EEF0F3] hover:bg-[#F6F7F9]">
                  <td className="py-[2px] font-mono-num text-[#6B7280]">{pager.offset + j + 1}</td>
                  <td className="max-w-[110px] truncate font-medium">{grid[i].province ?? '—'}</td>
                  <td className="text-right font-mono-num font-semibold">{p100(d.p[i])}</td>
                  <td className="whitespace-nowrap pl-3" style={{ color: RISK_TEXT[d.level[i]] }}>
                    <span className="mr-1 inline-block h-2.5 w-2.5 rounded-sm align-middle" style={{ background: RISK_COLORS[d.level[i]] }} />
                    {d.level[i] === 3 ? 'Cảnh báo' : RISK_LABELS[d.level[i]]}
                  </td>
                  {sets && <td className="text-right font-semibold">{sets.L0.has(i) ? (sets.LU.has(i) ? 'L0, LU' : 'L0') : sets.LU.has(i) ? 'LU' : <span className="font-normal text-[#9CA3AF]">không</span>}</td>}
                </tr>
              ))}
            </tbody>
          </table>
          {pager.bar}
        </Card>
      </div>
    </div>
  )
}
