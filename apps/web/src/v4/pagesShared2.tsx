// Ba màn hình của bộ chuyển đổi mô hình: Dự báo (có chọn mô hình) · Bản đồ đối chiếu 79 ngày · Đối chiếu shared2 & kết hợp.
// Mọi con số đọc từ /api/v4/shared2/* = reports/shared2/ (scripts/shared2_build_web_pack.py); không viết cứng số ở đây.
import React, { useState } from 'react'
import { ChevronLeft, ChevronRight, SatelliteDish } from 'lucide-react'
import {
  apiV4, type Diff, type LabelKey, type LadderKey, type ModelDay, type ModelKey, type ModelsResponse, type Shared2Summary, type V4StatusResponse, type WindowKey,
} from '../lib/apiV4'
import { LABEL_HELP, LabelTag, MODEL_SHORT, ModelDayView, ModelSwitcher, WINDOW_VI, dm, dmy, loadGrid, p100 } from './modelSwitch'
import { ForecastPage, useLoad } from './pagesMain'
import { Card, Check, HelpTip, LoadState, Seg, addDays } from './ui'

const WINDOWS: WindowKey[] = ['24h', '48h', '72h']
const REBUILD_HINT = 'chạy: python -X utf8 scripts/shared2_build_web_pack.py'

export interface ModelChoiceProps {
  /** null = người dùng chưa chọn gì. */
  choice: ModelKey | null
  onChoice: (m: ModelKey) => void
  models: ModelsResponse | null
}

const windowSeg = (value: WindowKey, onChange: (w: WindowKey) => void) => (
  <Seg<WindowKey> value={value} onChange={onChange} options={WINDOWS.map((w) => ({ v: w, label: WINDOW_VI[w] }))} />
)
const labelSeg = (value: LabelKey, onChange: (l: LabelKey) => void) => (
  <Seg<LabelKey> size="xs" value={value} onChange={onChange} options={(['L0', 'LU'] as LabelKey[]).map((l) => ({ v: l, label: `Nhãn ${l}`, title: LABEL_HELP[l] }))} />
)

// ═════════════════════════ DỰ BÁO: Lựa chọn 1 chỉ hiện khi có bản tin mới, không thì v5.0 + NWP ═════════════════════════
export function liveModel(choice: ModelKey | null, models: ModelsResponse | null): ModelKey {
  const want = choice ?? 'v5U'
  return want !== 'v50' && models?.models.find((m) => m.key === want)?.live.status === 'ready' ? want : 'v50'
}

export function ForecastWithSwitcher({ status, choice, onChoice, models, onOpenArchive }: ModelChoiceProps & { status: V4StatusResponse | null; onOpenArchive: () => void }) {
  const shown = liveModel(choice, models)
  if (!models) return <ForecastPage status={status} />
  return (
    <div className="grid min-h-0 grid-rows-[auto_minmax(0,1fr)] gap-2 lg:h-full">
      <ModelSwitcher place="live" info={models} selected={choice ?? 'v5U'} shown={shown} onChange={onChoice} onOpenArchive={onOpenArchive} />
      {shown === 'v50' ? <ForecastPage status={status} /> : <Shared2Live model={shown} onUseV50={() => onChoice('v50')} />}
    </div>
  )
}

function Shared2Live({ model, onUseV50 }: { model: 'v5U' | 'X5s'; onUseV50: () => void }) {
  const [w, setW] = useState<WindowKey>('24h')
  const [low, setLow] = useState(false)
  const r = useLoad(async () => ({ live: await apiV4.shared2Live(model, w), grid: await loadGrid() }), [model, w])
  const d = r.data?.live.forecast
  return (
    <div className="grid min-h-0 grid-rows-[auto_minmax(0,1fr)] gap-2 lg:h-full">
      <div className="flex flex-wrap items-center gap-3 rounded-2xl border border-[#EEF0F3] bg-white px-3 py-1.5 text-[12px]">
        {windowSeg(w, setW)}
        <Check checked={low} onChange={setLow}>Hiện cả mức thấp</Check>
        <button type="button" onClick={onUseV50} className="ml-auto font-semibold text-[#0B3D2E] underline underline-offset-2">Ngày thứ 4–7 chỉ có ở v5.0 + NWP</button>
      </div>
      {r.err || (r.data && !d) ? <LoadState err={r.err ?? r.data?.live.reason ?? 'Chưa có bản tin shared2'} /> : d && r.data ? (
        <ModelDayView d={d} grid={r.data.grid} loading={r.loading} showTruth={false} showLow={low} />
      ) : <LoadState rows={10} />}
    </div>
  )
}

// ═════════════════════════ BẢN ĐỒ ĐỐI CHIẾU 79 NGÀY ═════════════════════════
const dayCount = (a: string, b: string) => Math.round((Date.parse(b) - Date.parse(a)) / 86_400_000)

export function CompareMapPage({ choice, onChoice, models, modelsErr, onGoTables }: ModelChoiceProps & { modelsErr: string | null; onGoTables: () => void }) {
  if (!models) return <LoadState err={modelsErr} hint={REBUILD_HINT} rows={12} />
  return <CompareMap choice={choice} onChoice={onChoice} models={models} onGoTables={onGoTables} />
}

function CompareMap({ choice, onChoice, models, onGoTables }: { choice: ModelKey | null; onChoice: (m: ModelKey) => void; models: ModelsResponse; onGoTables: () => void }) {
  const model = choice ?? 'v5U'
  const { from, to, days, snpp_lost_from } = models.archive
  const [w, setW] = useState<WindowKey>('24h')
  const [picked, setPicked] = useState('2026-10-15')
  const [truth, setTruth] = useState(true)
  const [low, setLow] = useState(false)
  const last = addDays(from, days[w] - 1)
  const date = picked > last ? last : picked
  const idx = dayCount(from, date)
  const r = useLoad(async () => {
    const [d, grid] = await Promise.all([apiV4.modelDay(model, date, w), loadGrid()])
    return { d, grid }
  }, [model, date, w])
  const step = (n: number) => setPicked(addDays(from, Math.max(0, Math.min(days[w] - 1, idx + n))))
  const cut = (dayCount(from, snpp_lost_from) / (days[w] - 1)) * 100
  const nav = 'rounded-lg border border-[#D1D5DB] bg-white p-1 text-[#1F2937] hover:bg-[#F3F4F6] disabled:opacity-35'
  return (
    <div className="grid min-h-0 grid-rows-[auto_auto_minmax(0,1fr)] gap-2 lg:h-full">
      <ModelSwitcher place="archive" info={models} selected={model} shown={model} onChange={onChoice} />
      <div className="flex flex-wrap items-center gap-x-3 gap-y-1 rounded-2xl border border-[#EEF0F3] bg-white px-3 py-1 text-[12px]">
        <div className="flex items-center gap-1">
          <button type="button" className={nav} disabled={idx <= 0} onClick={() => step(-1)} aria-label="Ngày trước"><ChevronLeft className="h-4 w-4" /></button>
          <input type="date" value={date} min={from} max={last} aria-label="Ngày bắt đầu dự báo"
            onChange={(e) => { const v = e.target.value; if (v >= from && v <= to) setPicked(v) }}
            className="rounded-lg border border-[#D1D5DB] px-1.5 py-0.5 font-mono-num text-[12.5px] font-semibold" />
          <button type="button" className={nav} disabled={idx >= days[w] - 1} onClick={() => step(1)} aria-label="Ngày sau"><ChevronRight className="h-4 w-4" /></button>
        </div>
        <div className="min-w-[200px] flex-1">
          <input type="range" min={0} max={days[w] - 1} value={idx} onChange={(e) => setPicked(addDays(from, Number(e.target.value)))} aria-label={`Chọn ngày trong ${days[w]} ngày`}
            className="block h-4 w-full accent-[#0B3D2E]" />
          <div className="flex h-[15px] overflow-hidden rounded text-[10.5px] font-semibold leading-[15px]">
            <span className="truncate bg-[#ECF5F1] pl-1.5 text-[#065F46]" style={{ width: `${cut}%` }}>Còn S-NPP, từ {dm(from)}</span>
            <span className="flex-1 truncate bg-[#FEF3C7] pl-1.5 text-[#92400E]">Mất S-NPP, từ {dm(snpp_lost_from)}</span>
          </div>
        </div>
        {windowSeg(w, setW)}
        <Check checked={truth} onChange={setTruth}>Ô cháy thật</Check>
        <Check checked={low} onChange={setLow}>Mức thấp</Check>
      </div>
      {r.err ? <LoadState err={r.err} hint={REBUILD_HINT} /> : r.data ? (
        <ModelDayView d={r.data.d} grid={r.data.grid} loading={r.loading} showTruth={truth} showLow={low} side={<DayScores d={r.data.d} onGoTables={onGoTables} />} />
      ) : <LoadState rows={12} />}
    </div>
  )
}

function DayScores({ d, onGoTables }: { d: ModelDay; onGoTables: () => void }) {
  const [label, setLabel] = useState<LabelKey>('L0')
  if (!d.scores || !d.truth) return null
  const n = d.truth[label].length
  const lost = d.snpp_lost_days
  return (
    <Card title="Điểm số của khung này" right={labelSeg(label, setLabel)} bodyClass="!overflow-visible"
      help={`Chấm cả ba mô hình bằng cùng một nhãn trên cùng ngày. Precision: tỷ lệ ô cảnh báo có cháy. Recall: tỷ lệ ô cháy được cảnh báo. Cột cuối cho mỗi mô hình báo đúng ${d.budget_k} ô, nên so được ngang nhau.`}>
      <table className="w-full text-[12px]">
        <thead>
          <tr className="text-right text-[11px] text-[#4B5563]">
            <th className="text-left font-semibold">{n} ô cháy ({label})</th><th className="font-semibold">Ô báo</th><th className="font-semibold">Trúng</th>
            <th className="font-semibold">Precision</th><th className="font-semibold">Recall</th><th className="font-semibold">Recall {d.budget_k} ô</th>
          </tr>
        </thead>
        <tbody>
          {(['v5U', 'X5s', 'v50'] as ModelKey[]).map((m) => {
            const s = d.scores![m]
            return (
              <tr key={m} className={`border-t border-[#EEF0F3] text-right font-mono-num ${m === d.model ? 'bg-[#ECF5F1] font-bold' : ''}`}>
                <td className="whitespace-nowrap py-[3px] pl-1 text-left font-sans">{MODEL_SHORT[m]}</td>
                <td>{s.alerts}</td><td>{s[label].hits}</td><td>{p100(s[label].precision)}</td><td>{p100(s[label].recall)}</td><td>{p100(s[label].recall_k)}</td>
              </tr>
            )
          })}
        </tbody>
      </table>
      {lost.length > 0 && (
        <div className="mt-1 flex items-start gap-1.5 rounded-lg bg-[#FEF3C7] px-2 py-1 text-[11.5px] font-medium leading-snug text-[#78350F]">
          <SatelliteDish className="mt-px h-3.5 w-3.5 shrink-0" />
          <span>{d.target_dates.length === 1 ? 'Ngày này' : `${lost.length}/${d.target_dates.length} ngày của khung`} mất vệ tinh S-NPP (từ 03/11/2026): LU chỉ còn một vệ tinh, có thể sót ô cháy.</span>
        </div>
      )}
      <div className="mt-1 text-[11.5px] leading-snug text-[#4B5563]">
        Một ngày chưa đủ để kết luận. <button type="button" onClick={onGoTables} className="font-semibold text-[#0B3D2E] underline underline-offset-2">Xem bảng cả 79 ngày</button>
      </div>
    </Card>
  )
}

// ═════════════════════════ ĐỐI CHIẾU SHARED2 & KẾT HỢP ═════════════════════════
const num = (v: number, d: number) => v.toFixed(d).replace('.', ',')
const sgn = (v: number, d: number) => {
  const r = Number(v.toFixed(d))
  return `${r > 0 ? '+' : r < 0 ? '−' : ''}${num(Math.abs(r), d)}`
}
const diffAp = (x: Diff) => <><b>{sgn(x.est, 3)}</b> <span className="text-[#4B5563]">[{sgn(x.ci[0], 3)}; {sgn(x.ci[1], 3)}]</span></>
/** Hai dòng: mức chênh ở trên, khoảng tin cậy ở dưới (cho bảng có nhiều cột). */
const diffAp2 = (x: Diff) => <span className="block leading-[1.25]"><b>{sgn(x.est, 3)}</b><br /><span className="text-[11px] text-[#4B5563]">[{sgn(x.ci[0], 3)}; {sgn(x.ci[1], 3)}]</span></span>
const diffPt = (x: Diff) => <><b>{sgn(100 * x.est, 1)}</b> <span className="text-[#4B5563]">[{sgn(100 * x.ci[0], 1)}; {sgn(100 * x.ci[1], 1)}]</span></>
const isDown = (x: Diff) => x.ci[1] < 0
const isUp = (x: Diff) => x.ci[0] > 0
const tone = (x: Diff) => (isUp(x) ? 'text-[#065F46]' : isDown(x) ? 'text-[#B91C1C]' : 'text-[#374151]')

const TH = 'whitespace-nowrap pb-1 pl-2 text-right text-[11.5px] font-semibold text-[#4B5563]'
const TD = 'whitespace-nowrap py-[4px] pl-2 text-right font-mono-num text-[12.5px]'
const barColor = (k: LadderKey) => (k === 'v5U' || k === 'x5s' ? '#0B3D2E' : k === 'v50' ? '#C2410C' : '#9CA3AF')

type View = 'ladder' | 'snpp' | 'union' | 'limits'

export function Shared2Page() {
  const s = useLoad(() => apiV4.shared2Summary(), [])
  const [v, setV] = useState<View>('ladder')
  const [label, setLabel] = useState<LabelKey>('L0')
  if (!s.data) return <LoadState err={s.err} hint={REBUILD_HINT} rows={12} />
  const d = s.data
  return (
    <div className="flex min-h-0 flex-col gap-2 lg:h-full">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <Seg<View> value={v} onChange={setV} options={[
          { v: 'ladder', label: '1. Bậc thang mô hình' }, { v: 'snpp', label: '2. Trước và sau khi mất S-NPP' },
          { v: 'union', label: '3. Hợp, Giao, ba tầng' }, { v: 'limits', label: '4. Giới hạn của phép so' }]} />
        {v !== 'limits' && labelSeg(label, setLabel)}
      </div>
      <div className="min-h-0 flex-1">
        {v === 'ladder' && <LadderView d={d} label={label} />}
        {v === 'snpp' && <SnppView d={d} label={label} />}
        {v === 'union' && <UnionView d={d} label={label} />}
        {v === 'limits' && <LimitsView d={d} />}
      </div>
    </div>
  )
}

function LadderView({ d, label }: { d: Shared2Summary; label: LabelKey }) {
  const [period, setPeriod] = useState<'79' | '49'>('79')
  const [metric, setMetric] = useState<'ap' | 'r143'>('ap')
  const m = period === '49' ? 'ap' : metric // báo cáo gốc chỉ công bố PR-AUC cho cửa sổ 49 ngày
  const rows = period === '79' ? d.ladder79 : d.ladder49
  const f = (x: number) => (m === 'ap' ? num(x, 3) : p100(x))
  const max = Math.max(...rows.flatMap((r) => WINDOWS.map((w) => r[m][label][w])))
  const v50raw = d.main24.find((r) => r.key === 'v50')![label].ap
  const pairs = d.boot24.filter((b) => b.label === label && b.pair !== 'u1-L2')
  return (
    <div className="grid min-h-0 grid-cols-1 gap-2.5 lg:h-full lg:grid-cols-2">
      <Card title={m === 'ap' ? 'PR-AUC theo từng bậc (cao hơn là tốt hơn)' : 'Recall khi mỗi mô hình báo đúng 143 ô/ngày'}
        right={<div className="flex gap-1.5">
          <Seg<'ap' | 'r143'> size="xs" value={m} onChange={setMetric} options={period === '79' ? [{ v: 'ap', label: 'PR-AUC' }, { v: 'r143', label: 'Recall 143 ô' }] : [{ v: 'ap', label: 'PR-AUC' }]} />
          <Seg<'79' | '49'> size="xs" value={period} onChange={setPeriod} options={[{ v: '79', label: '79 ngày', title: '23/09–10/12/2026' }, { v: '49', label: '49 ngày', title: '23/10–10/12/2026, cửa sổ đánh giá của gói shared2' }]} />
        </div>}>
        <table className="w-full">
          <thead><tr><th className={`${TH} !text-left`}>Mô hình</th><th className="w-[30%]" />{WINDOWS.map((w) => <th key={w} className={TH}>{WINDOW_VI[w]}</th>)}</tr></thead>
          <tbody>
            {rows.map((r) => {
              const ref = r.key === 'u1' || r.key === 'v5U_pkl'
              return (
                <tr key={r.key} className={`border-t border-[#EEF0F3] ${ref ? 'text-[#6B7280]' : ''}`}>
                  <td className={`py-[5px] pr-2 text-[12.5px] ${ref ? '' : 'font-semibold'}`}>{r.name}</td>
                  <td><div className="h-3 rounded-full bg-[#F1F3F5]"><div className="h-3 rounded-full" style={{ width: `${(r[m][label]['24h'] / max) * 100}%`, background: barColor(r.key) }} /></div></td>
                  {WINDOWS.map((w) => <td key={w} className={TD}>{f(r[m][label][w])}</td>)}
                </tr>
              )
            })}
          </tbody>
        </table>
        <p className="mt-1.5 text-[12px] leading-snug text-[#374151]">
          Thanh màu là khung 24 giờ. v5.0 dự báo từng ngày nên khung 48 và 72 giờ được ghép bằng 1 − ∏(1 − p).
          {m === 'ap' && period === '79' && ` Chấm bằng điểm thô trước hiệu chuẩn, v5.0 + NWP ở 24 giờ là ${num(v50raw, 3)}.`}
        </p>
        <p className="mt-1 text-[12px] leading-snug text-[#374151]">
          L2 là 2 LightGBM <b>cho mỗi khung giờ</b>, tức 6 LightGBM cho cả ba khung. Mỗi CNN hoặc GNN cho ra cả ba khung cùng lúc. X5s vì vậy có 18 mô hình con (6 LightGBM, 9 CNN, 3 GNN), mỗi khung dùng 14.
        </p>
      </Card>
      <Card title="Mỗi bậc tăng bao nhiêu PR-AUC, 79 ngày" right={<LabelTag label={label} />}
        help="Trong ngoặc là khoảng tin cậy 95 %: bootstrap khối 7 ngày, 1.000 lần, ghép cặp theo ngày, chưa hiệu chỉnh cho nhiều phép so. Xanh: khoảng nằm hẳn trên 0. Đỏ: hẳn dưới 0. Xám: chưa phân biệt được với 0.">
        <table className="w-full">
          <thead><tr><th className={`${TH} !text-left`}>So sánh</th>{WINDOWS.map((w) => <th key={w} className={TH}>{WINDOW_VI[w]}</th>)}</tr></thead>
          <tbody>
            {pairs.map((b) => {
              const x = d.boot48_72.find((y) => y.pair === b.pair && y.label === label)
              return (
                <tr key={b.pair} className="border-t border-[#EEF0F3]">
                  <td className="whitespace-nowrap py-[3px] pr-2 text-[12.5px] font-semibold">{b.name}</td>
                  {[b.ap, x?.['48h'], x?.['72h']].map((y, i) => <td key={i} className={`${TD} !py-[2px] ${y ? tone(y) : ''}`}>{y ? diffAp2(y) : '—'}</td>)}
                </tr>
              )
            })}
          </tbody>
        </table>
        <ul className="mt-1.5 list-disc space-y-0.5 pl-4 text-[12px] leading-snug text-[#1F2937]">
          <li><b>Thêm một U-Net (L2 lên v5U)</b> là bước tăng rõ nhất và đo sạch nhất: hai bên cùng dữ liệu học, cùng nhãn, cùng thời tiết.</li>
          <li><b>Từ v5U lên X5s</b> thêm rất ít. Vì vậy v5U được đặt làm bản mặc định của Lựa chọn 1.</li>
          <li><b>L2 hơn v5.0 + NWP</b>, nhưng mức này gộp cả 33 đặc trưng thêm, hai năm học 2024–2025 và nhãn khác, nên không phải lợi thế riêng của kiến trúc.</li>
        </ul>
      </Card>
    </div>
  )
}

function SnppView({ d, label }: { d: Shared2Summary; label: LabelKey }) {
  const { con, mat } = d.snpp.groups
  const head = (g: typeof con, t: string) => <th className={TH}>{t}<br /><span className="font-normal">{g.days} ngày, {dm(g.from)}–{dm(g.to)}</span></th>
  return (
    <div className="grid min-h-0 grid-cols-1 gap-2.5 lg:h-full lg:grid-cols-[minmax(0,1fr)_minmax(0,1.15fr)]">
      <Card title="PR-AUC 24 giờ, tách theo ngày đích" right={<LabelTag label={label} />}>
        <table className="w-full">
          <thead><tr><th className={`${TH} !text-left`}>Mô hình</th>{head(con, 'Còn S-NPP')}{head(mat, 'Mất S-NPP')}</tr></thead>
          <tbody>
            {d.snpp.rows.map((r) => (
              <tr key={r.key} className={`border-t border-[#EEF0F3] ${r.key === 'u1' ? 'text-[#6B7280]' : ''}`}>
                <td className="py-[5px] text-[12.5px] font-semibold">{r.name}</td><td className={TD}>{num(r.ap[label].con, 3)}</td><td className={TD}>{num(r.ap[label].mat, 3)}</td>
              </tr>
            ))}
            <tr className="border-t-2 border-[#E5E7EB] text-[#374151]"><td className="py-[5px] text-[12.5px]">Tỷ lệ ô có cháy</td><td className={TD}>{p100(con.base[label], 2)}</td><td className={TD}>{p100(mat.base[label], 2)}</td></tr>
          </tbody>
        </table>
        <p className="mt-2 rounded-xl bg-[#FFFBEB] px-3 py-2 text-[12.5px] leading-snug text-[#1F2937] ring-1 ring-[#FCD34D]">
          Mọi mô hình đều thấp hơn sau {dmy(d.period.snpp_lost_from)}. Hai nhóm cũng khác mùa và khác tỷ lệ cháy nền, nên không thể quy riêng mức giảm cho việc mất vệ tinh.
        </p>
      </Card>
      <div className="grid min-h-0 gap-2.5 lg:grid-rows-2">
        <Card title="Mức tăng từng bậc trong mỗi nhóm (PR-AUC)" right={<LabelTag label={label} />} help="Khoảng tin cậy 95 %. Xanh: khoảng nằm hẳn trên 0. Xám: chưa phân biệt được với 0.">
          <table className="w-full">
            <thead><tr><th className={`${TH} !text-left`}>So sánh</th><th className={TH}>Còn S-NPP</th><th className={TH}>Mất S-NPP</th></tr></thead>
            <tbody>
              {d.snpp.boot.filter((b) => b.label === label).map((b) => (
                <tr key={b.pair} className="border-t border-[#EEF0F3]">
                  <td className="py-[4px] text-[12.5px] font-semibold">{b.name}</td><td className={`${TD} ${tone(b.con)}`}>{diffAp(b.con)}</td><td className={`${TD} ${tone(b.mat)}`}>{diffAp(b.mat)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </Card>
        <Card title="Kết hợp với v5.0 + NWP trong mỗi nhóm, cùng số ô" right={<LabelTag label={label} />}
          help="Chênh recall (điểm %) của phép Hợp và Giao so với chính bản shared2 khi báo cùng tổng số ô, khung 24 giờ. Cột cuối: shared2 trừ v5.0 + NWP khi mỗi bên báo 143 ô/ngày.">
          <table className="w-full">
            <thead><tr><th className={`${TH} !text-left`}>Bản chính, nhóm</th><th className={TH}>Hợp</th><th className={TH}>Giao</th><th className={TH}>Hơn v5.0, 143 ô</th></tr></thead>
            <tbody>
              {d.union_snpp.filter((x) => x.label === label).map((x) => (
                <tr key={x.model + x.group} className="border-t border-[#EEF0F3]">
                  <td className="whitespace-nowrap py-[4px] text-[12.5px] font-semibold">{x.model}, {x.group === 'con' ? 'còn' : 'mất'} S-NPP</td>
                  {[x.OR, x.AND, x.A_minus_B_143].map((y, i) => <td key={i} className={`${TD} !text-[11.5px] ${tone(y)}`}>{diffPt(y)}</td>)}
                </tr>
              ))}
            </tbody>
          </table>
        </Card>
      </div>
    </div>
  )
}

const TIER: Record<string, string> = { AND: 'Tầng 1', AonlyB: 'Tầng 2', BonlyA: 'Tầng 3' }

function UnionView({ d, label }: { d: Shared2Summary; label: LabelKey }) {
  const [m, setM] = useState<'v5U' | 'X5s'>('v5U')
  const [w, setW] = useState<WindowKey>('24h')
  const b = d.union[w][m][label]
  const all = b.fixedK.flatMap((k) => [k.OR, k.AND])
  const down = all.filter(isDown).length
  const up = all.filter(isUp).length
  const t3 = b.sets.find((x) => x.key === 'BonlyA')!
  const nx = b.sets.find((x) => x.key === 'A_next')!
  return (
    <div className="grid min-h-0 grid-cols-1 gap-2.5 lg:h-full lg:grid-cols-[minmax(0,1.08fr)_minmax(0,1fr)]">
      <Card title="Khi mỗi mô hình giữ ngưỡng gốc" right={<div className="flex gap-1.5">
        <Seg<'v5U' | 'X5s'> size="xs" value={m} onChange={setM} options={[{ v: 'v5U', label: 'v5U' }, { v: 'X5s', label: 'X5s' }]} />
        <Seg<WindowKey> size="xs" value={w} onChange={setW} options={WINDOWS.map((x) => ({ v: x, label: WINDOW_VI[x] }))} />
      </div>} help="Tầng 1: cả hai mô hình cùng báo. Tầng 2: chỉ shared2 báo. Tầng 3: chỉ v5.0 + NWP báo. Cháy mới: ô cháy mà hôm trước không cháy.">
        <table className="w-full">
          <thead><tr><th className={`${TH} !text-left`}>Tập cảnh báo</th><th className={TH}>Ô/ngày</th><th className={TH}>Recall</th><th className={TH}>Precision</th><th className={TH}>F1</th><th className={TH}>Cháy mới</th></tr></thead>
          <tbody>
            {b.sets.map((x) => (
              <tr key={x.key} className={`border-t border-[#EEF0F3] ${x.key === 'A' || x.key === 'B' ? 'bg-[#F9FAFB]' : ''}`}>
                <td className="py-[4px] pr-2 text-[12.5px] font-semibold leading-tight">{x.key === 'A_next' ? <span className="font-normal">{m} hạ ngưỡng, thêm số ô bằng tầng 3</span> : x.name}
                  {TIER[x.key] && <span className="ml-1.5 rounded bg-[#E5E7EB] px-1 text-[10.5px] font-semibold text-[#374151]">{TIER[x.key]}</span>}</td>
                <td className={TD}>{num(x.cells_day, 1)}</td><td className={TD}>{p100(x.R)}</td><td className={TD}>{p100(x.P)}</td><td className={TD}>{num(x.F1, 3)}</td><td className={TD}>{p100(x.R_new)}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="mt-2 text-[12.5px] leading-snug text-[#1F2937]">
          <b>Tầng 3 không đáng thêm.</b> Các ô chỉ v5.0 báo có precision {p100(t3.P)}. Hạ ngưỡng {m} để thêm đúng số ô đó được {p100(nx.P)}. Chênh {diffPt(b.tier3_minus_next_dP)} điểm %{isDown(b.tier3_minus_next_dP) ? '.' : ', khoảng tin cậy còn chứa 0.'}
        </p>
      </Card>
      <Card title={`So với ${m} đứng một mình khi báo cùng số ô`} right={<LabelTag label={label} />}
        help={`Chênh recall, đơn vị điểm %, trong ngoặc là khoảng tin cậy 95 %. Hợp lấy K ô có hạng tốt nhất ở một trong hai mô hình; Giao lấy K ô mà cả hai cùng xếp cao. Đỏ: kém hẳn ${m}. Xám: chưa phân biệt được.`}>
        <table className="w-full">
          <thead><tr><th className={`${TH} !text-left`}>Ngân sách K</th><th className={TH}>Recall {m}</th><th className={TH}>Hợp</th><th className={TH}>Giao</th></tr></thead>
          <tbody>
            {b.fixedK.map((k) => (
              <tr key={k.K} className="border-t border-[#EEF0F3]">
                <td className="py-[4px] text-[12.5px] font-semibold">{k.K} ô/ngày</td><td className={TD}>{p100(k.R_A)}</td>
                <td className={`${TD} ${tone(k.OR)}`}>{diffPt(k.OR)}</td><td className={`${TD} ${tone(k.AND)}`}>{diffPt(k.AND)}</td>
              </tr>
            ))}
            <tr className="border-t-2 border-[#E5E7EB]">
              <td className="py-[4px] text-[12.5px] font-semibold">Bằng số ô ở ngưỡng gốc <HelpTip text={`Hợp ở ngưỡng gốc báo ${num(b.matched.OR.cells_day, 1)} ô/ngày, Giao báo ${num(b.matched.AND.cells_day, 1)} ô/ngày. ${m} được chỉnh ngưỡng để báo đúng bằng từng con số đó.`} /></td><td className={TD}>—</td>
              <td className={`${TD} ${tone(b.matched.OR.dR)}`}>{diffPt(b.matched.OR.dR)}</td><td className={`${TD} ${tone(b.matched.AND.dR)}`}>{diffPt(b.matched.AND.dR)}</td>
            </tr>
          </tbody>
        </table>
        <div className="mt-2 rounded-xl bg-[#FEF2F2] px-3 py-2 text-[12.5px] leading-snug text-[#1F2937] ring-1 ring-[#FECACA]">
          <b>Vì sao web không có nút gộp hai mô hình.</b> Ở bốn mức ngân sách trên, {down}/{all.length} phép so cho thấy gộp kém hẳn {m}, {up === 0 ? 'không phép nào tốt hơn hẳn' : `${up} phép tốt hơn hẳn`}.
          Hợp ở ngưỡng gốc trông bắt được nhiều hơn chỉ vì báo nhiều ô hơn; cho {m} báo từng ấy ô thì lợi thế đó không còn.
        </div>
      </Card>
    </div>
  )
}

function LimitsView({ d }: { d: Shared2Summary }) {
  return (
    <div className="grid grid-cols-1 content-start gap-2.5 lg:h-full lg:grid-cols-2 lg:overflow-y-auto">
      {d.limits.map((x, i) => (
        <div key={x.title} className="flex gap-2.5 rounded-2xl border border-[#E5E7EB] bg-white px-3.5 py-2.5">
          <span className="flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-[#FEF3C7] text-[12px] font-bold text-[#92400E]">{i + 1}</span>
          <div className="text-[13px] leading-snug"><div className="font-bold text-[#1F2937]">{x.title}</div><div className="text-[#374151]">{x.text}</div></div>
        </div>
      ))}
    </div>
  )
}
