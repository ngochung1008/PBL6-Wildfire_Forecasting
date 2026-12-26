// Các trang kiểm định: So với Kiểm lâm · Kiểm chứng · Che dữ liệu (hindcast). Mỗi trang vừa một màn hình.
import React, { useMemo, useState } from 'react'
import { apiV4, RISK_COLORS, type V4HindcastResponse, type V4LimitsEvent, type V4LimitsResponse, type V4SkillResponse, type V4VerificationRow } from '../lib/apiV4'
import { MapCanvas, type MapCell, type MapPoint } from './MapCanvas'
import { useLoad } from './pagesMain'
import { Bar, Card, Empty, Kpi, LoadState, Seg, addDays, dec, num, pct, useFitRows, usePager } from './ui'

const FIRE_CELL_HELP = 'Số ô lưới 0,1° (~11 km) có ≥ 1 điểm nhiệt VIIRS trên đất rừng trong ngày; có thể gồm đốt thực bì, không phải số vụ cháy báo chí'
const KL_NOTE = 'Kiểm lâm (mô phỏng) = công thức Nesterov cấp I–V tái lập trên ô 0,1°, không phải bản tin chính thức của Cục Kiểm lâm'

type Score = { o_canh_bao_moi_ngay: number; ty_le_dien_tich: number; bat_duoc: number; recall: number; precision: number; f1: number }
// reports/v6/stage2/compare_kiemlam_nwp.json: khoá 'v4_*' là tên cũ, số là của v5.0 + NWP (khớp eval_summary_canonical.json).
interface CompareKL {
  test: [string, string]
  o_ngay_chay: number
  so_ngay: number
  rows: Record<string, { kiem_lam_nesterov: Score; v4_cung_dien_tich: Score; v4_bat_them: string; v4_bat_bang_chi_can_o_moi_ngay: number; v4_bat_bang_dien_tich_bang: number }>
  v4_nguong_F1: Score & { threshold: number }
  theo_thang_cap3: Record<string, { kl_o_canh_bao_ngay: number; kl_precision: number; o_chay_ngay: number; v4_o_canh_bao_ngay: number; v4_precision: number }>
}
interface F1Explain { rows: Record<string, { positive_rate: number; f1: number; precision: number; recall: number; f1_random_all_alert: number; pr_auc: number }> }
type Cap = { n: number; alert: number; top5: number; alert3x3: number }
interface Capture { all: Cap; by_size: Record<string, Cap>; by_state: Record<string, Cap>; alerts_per_day: number; precision_alert: number }

const KL = '#8C8C8C'
const V4 = '#EF4444'

// ------------------------------------------------------------------------------------------------ So với Kiểm lâm
export function KiemLamPage() {
  const r = useLoad(() => apiV4.report<CompareKL>('compare_kiemlam_nwp'), [])
  if (!r.data) return <LoadState err={r.err} hint="chạy: python -X utf8 scripts/stage3_build_compare_kiemlam.py" rows={12} />
  const d = r.data
  const levels = Object.entries(d.rows)
  const months = Object.entries(d.theo_thang_cap3)
  const maxKL = Math.max(...months.map(([, m]) => m.kl_o_canh_bao_ngay))
  const g3 = d.rows['≥ cấp III']
  const quiet = months.filter(([, m]) => m.v4_o_canh_bao_ngay < 10).map(([m]) => m)
  // Tên mô hình lấy từ backend (đối chiếu ngưỡng của báo cáo với mô hình đang phục vụ), không ghi cứng "v4".
  const M = d.served_model?.label ?? 'Mô hình'
  return (
    <div className="grid min-h-0 grid-cols-1 gap-3 lg:h-full lg:grid-cols-[minmax(0,1.05fr)_minmax(0,1fr)]">
      <div className="grid min-h-0 min-w-0 grid-rows-[auto_minmax(0,1fr)_auto] gap-3">
        <div className="grid grid-cols-3 gap-2">
          <Kpi label="Cùng diện tích" value={`${g3?.v4_bat_them ?? '—'}`.replace('.', ',')} tone="red" hint="so với KL mô phỏng ≥ III" help="Cho mô hình cảnh báo đúng bằng số ô mà Kiểm lâm mô phỏng (Nesterov) xếp cấp ≥ III mỗi ngày, rồi đếm số ô-ngày có điểm nhiệt rừng VIIRS mà mỗi bên bắt được. Con số = mô hình bắt nhiều hơn bao nhiêu." />
          <Kpi help="Để bắt được số ô điểm nhiệt bằng Kiểm lâm mô phỏng, mô hình chỉ cần cảnh báo bấy nhiêu phần trăm diện tích so với Kiểm lâm. Ít diện tích hơn = lực lượng tuần tra tập trung hơn." label="Bắt bằng, chỉ cần" value={`${pct(g3?.v4_bat_bang_dien_tich_bang, 0)} diện tích`} tone="green"
            hint={`${g3?.v4_bat_bang_chi_can_o_moi_ngay} so với ${num(g3?.kiem_lam_nesterov.o_canh_bao_moi_ngay, 1)} ô/ngày`} />
          <Kpi help="Trong các ô được cảnh báo, bao nhiêu % có điểm nhiệt rừng VIIRS (precision). Số trước: mô hình (ở ngưỡng cảnh báo); số sau: Kiểm lâm mô phỏng cấp ≥ III." label="Cảnh báo đúng (P)" value={`${pct(d.v4_nguong_F1.precision, 1)} / ${pct(g3?.kiem_lam_nesterov.precision, 1)}`}
            hint={`${M} / KL mô phỏng`} />
        </div>
        <Card title="Cùng số ô cảnh báo mỗi ngày, mỗi bên bắt được bao nhiêu % ô-ngày có điểm nhiệt rừng?" help="So sánh công bằng: hai bên cảnh báo cùng một diện tích. Thanh dài hơn = bắt được nhiều ô điểm nhiệt rừng hơn. Tính trên dữ liệu kiểm tra từ 2025 (mô hình chưa từng thấy khi huấn luyện), điểm nhiệt lấy từ vệ tinh VIIRS. Kiểm lâm ở đây là công thức Nesterov tái lập, không phải bản tin chính thức của Cục Kiểm lâm.">
          <div className="space-y-3 pt-1">
            {levels.map(([name, row]) => (
              <div key={name}>
                <div className="flex justify-between text-xs">
                  <b>KL mô phỏng {name}</b>
                  <span className="truncate pl-2 text-[#64748B]">{num(row.kiem_lam_nesterov.o_canh_bao_moi_ngay, 1)} ô/ngày ({pct(row.kiem_lam_nesterov.ty_le_dien_tich, 0)} diện tích)</span>
                </div>
                <div className="mt-1 space-y-1">
                  <div className="grid grid-cols-[132px_1fr] items-center gap-2 text-[11px]"><span title={KL_NOTE}>KL (mô phỏng)</span>
                    <Bar value={row.kiem_lam_nesterov.recall} max={1} color={KL} label={pct(row.kiem_lam_nesterov.recall, 1)} /></div>
                  <div className="grid grid-cols-[132px_1fr] items-center gap-2 text-[11px]"><span className="font-semibold" title={d.served_model?.note}>{M} (cùng số ô)</span>
                    <Bar value={row.v4_cung_dien_tich.recall} max={1} color={V4} label={pct(row.v4_cung_dien_tich.recall, 1)} /></div>
                </div>
              </div>
            ))}
          </div>
        </Card>
        <div className="rounded-lg border border-[#E2E8F0] bg-white px-3 py-2 text-[11px] leading-snug text-[#64748B]">
          <b className="text-[#0F172A]">Cách so (Kiểm lâm mô phỏng, không phải bản tin chính thức của Cục Kiểm lâm):</b> pcccr.vn (Cục Lâm nghiệp và Kiểm lâm) cảnh báo cấp III–V theo xã. Bản tin của họ
          viết "nhiều ngày không mưa, khô hanh kéo dài", tức chỉ số Nesterov. Danh sách tỉnh cấp IV của họ ngày 21/12/2026 trùng
          với Nesterov tái lập ở đây. Tái lập trên ô 0,1° có rừng, cùng ngày as-of với {M} (thời tiết dự báo khi đánh giá là mô phỏng: ERA5 + sai số
          Open-Meteo). Kiểm tra {d.test[0]} → {d.test[1]} ({num(d.so_ngay)} ngày, {num(d.o_ngay_chay)} ô-ngày cháy VIIRS), dự báo cho ngày mai.
          Nguồn: <code>compare_kiemlam_nwp.json</code>.
        </div>
      </div>
      <Card title="Theo tháng: KL mô phỏng (cấp ≥ III) cảnh báo rất nhiều ô nhưng ít ô có điểm nhiệt" help={`Từng tháng: Kiểm lâm mô phỏng (Nesterov) cảnh báo bao nhiêu ô, bao nhiêu ô có điểm nhiệt rừng VIIRS, và mô hình ${M} cảnh báo/đúng bao nhiêu ở ngưỡng cảnh báo của nó. ${KL_NOTE}.`}>
        <table className="w-full text-[11px]">
          <thead>
            <tr className="text-[#64748B]">
              <th className="text-left font-medium">Tháng</th><th className="text-left font-medium">Ô cảnh báo / ngày (KL mô phỏng)</th>
              <th className="text-right font-medium" title={FIRE_CELL_HELP}>Ô điểm nhiệt / ngày</th><th className="text-right font-medium">KL đúng</th>
              <th className="text-right font-medium">{M} cảnh báo</th><th className="text-right font-medium">{M} đúng</th>
            </tr>
          </thead>
          <tbody>
            {months.map(([m, x]) => (
              <tr key={m} className="border-t border-[#EEF2F7]">
                <td className="py-[5px]">T{m}</td>
                <td className="pr-2"><Bar value={x.kl_o_canh_bao_ngay} max={maxKL} color={KL} label={num(x.kl_o_canh_bao_ngay)} /></td>
                <td className="text-right font-mono-num">{num(x.o_chay_ngay, 0)}</td>
                <td className="text-right font-mono-num">{pct(x.kl_precision, 1)}</td>
                <td className="text-right font-mono-num">{num(x.v4_o_canh_bao_ngay, 0)}</td>
                <td className="text-right font-mono-num font-semibold text-[#EF4444]">{pct(x.v4_precision, 0)}</td>
              </tr>
            ))}
          </tbody>
        </table>
        <p className="pt-2 text-[11px] leading-snug text-[#64748B]">
          "Đúng" = tỉ lệ ô cảnh báo có điểm nhiệt rừng VIIRS. {quiet.length > 0 && <>Tháng {quiet.join(', ')}: {M} cảnh báo dưới 10 ô/ngày (ít cháy). Khi đó dùng
          <b> danh sách tuần tra</b> (1% ô rủi ro nhất mỗi ngày) ở tab Dự báo 7 ngày.</>}
        </p>
      </Card>
    </div>
  )
}

// ------------------------------------------------------------------------------------------------ Kiểm chứng
// Khoá 'v4_*' trong evaluation_v4.json là tên cũ: số thật của mô hình đang phục vụ (release lấy từ file).
const SKILL_ROWS: Array<{ key: string; label: (rel: string) => string; tip?: string }> = [
  { key: 'v4_fire_nwp_sim', label: (r) => `${r} + NWP (sai số mô phỏng)`, tip: 'Thời tiết dự báo = ERA5 thật cộng sai số Open-Meteo thực nghiệm (mô phỏng), vì 2025 chưa có lưu trữ dự báo thời tiết' },
  { key: 'v4_fire_core', label: (r) => `${r} lõi (không NWP)` },
  { key: 'nesterov_P', label: () => 'Nesterov (KL mô phỏng)', tip: 'Kiểm lâm mô phỏng = công thức Nesterov tái lập, không phải bản tin chính thức của Cục Kiểm lâm' },
  { key: 'fwi', label: () => 'FWI Canada' },
  { key: 'climatology', label: () => 'Khí hậu cháy' },
  { key: 'persistence', label: () => 'Quán tính' },
]

export function VerifyPage() {
  const f1 = useLoad(() => apiV4.report<F1Explain>('f1_explain'), [])
  const cap = useLoad(() => apiV4.report<Capture>('fire_capture_check'), [])
  const sk = useLoad<V4SkillResponse>(() => apiV4.skill(), [])
  const ver = useLoad<{ rows: number; by_lead: V4VerificationRow[] }>(() => apiV4.verification(120), [])
  const leads = sk.data ? Object.keys(sk.data.leads).filter((k) => Number(k) <= 7) : []
  const rel = sk.data?.release ?? f1.data?.served_model?.release ?? 'Mô hình'
  const capM = cap.data?.served_model?.label ?? `${rel} lõi`
  const f1M = f1.data?.served_model?.label ?? `${rel} lõi`
  const f1A = f1.data ? Object.values(f1.data.rows)[0]?.f1 : undefined
  const capRows: Array<[string, Cap]> = cap.data
    ? [['Tất cả', cap.data.all], ...Object.entries(cap.data.by_size), ...Object.entries(cap.data.by_state)]
    : []
  return (
    <div className="grid min-h-0 grid-cols-1 gap-3 lg:h-full lg:grid-cols-2 lg:grid-rows-2">
      <Card className="max-lg:max-h-[75dvh]" title={`Ô điểm nhiệt rừng: dự báo trước 1 ngày có bắt được không? (${capM}, test 2025→)`} help={`Lấy các ô-ngày có điểm nhiệt rừng VIIRS từ 2025, xem bản dự báo trước đó 1 ngày của mô hình ${capM} (không NWP) có xếp ô đó vào vùng cảnh báo không. Chia theo cỡ đám cháy: đám càng lớn càng quan trọng. ${FIRE_CELL_HELP}.`}>
        {cap.data ? (
          <table className="w-full text-[11px]">
            <thead><tr className="text-[#64748B]"><th className="text-left font-medium">Loại</th><th className="text-right font-medium">Số ô-ngày</th>
              <th className="text-right font-medium">Được cảnh báo</th><th className="text-right font-medium">Trong top 5%</th><th className="text-right font-medium" title="Cảnh báo ở ô đó hoặc 8 ô xung quanh">Vùng 3×3</th></tr></thead>
            <tbody>
              {capRows.map(([k, v]) => (
                <tr key={k} className="border-t border-[#EEF2F7]">
                  <td className="py-[2px] leading-tight">{k}</td><td className="text-right font-mono-num">{num(v.n)}</td>
                  <td className="text-right font-mono-num font-semibold">{pct(v.alert, 0)}</td>
                  <td className="text-right font-mono-num">{pct(v.top5, 0)}</td><td className="text-right font-mono-num">{pct(v.alert3x3, 0)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        ) : <LoadState err={cap.err} />}
      </Card>
      <Card className="max-lg:max-h-[75dvh]" title={`Vì sao F1 ${dec(f1A)} mà bản cũ ghi 0,44–0,53? Cùng mô hình ${f1M}, đổi cách chấm`} help="F1 là điểm cân bằng giữa báo sót và báo nhầm (0–1). Con số phụ thuộc rất nhiều vào cách chấm. Bảng này chấm CÙNG một mô hình theo nhiều cách để thấy con số cũ cao vì cách chấm dễ hơn, không phải vì mô hình tốt hơn.">
        {f1.data ? (
          <>
            <table className="w-full text-[11px]">
              <thead><tr className="text-[#64748B]"><th className="text-left font-medium">Cách chấm</th><th className="text-right font-medium">Tỉ lệ cháy</th>
                <th className="text-right font-medium">Ngẫu nhiên</th><th className="text-right font-medium">F1 {f1M}</th><th className="text-right font-medium">Bản cũ</th></tr></thead>
              <tbody>
                {Object.entries(f1.data.rows).map(([k, v], i) => (
                  <tr key={k} className="border-t border-[#EEF2F7]">
                    <td className="py-[3px]">{k}</td><td className="text-right font-mono-num">{pct(v.positive_rate, 1)}</td>
                    <td className="text-right font-mono-num">{dec(v.f1_random_all_alert)}</td>
                    <td className="text-right font-mono-num font-semibold">{dec(v.f1)}</td>
                    <td className="text-right font-mono-num text-[#64748B]">{['—', '—', '0,442', '0,526'][i] ?? '—'}</td>
                  </tr>
                ))}
              </tbody>
            </table>
            <p className="pt-1 text-[11px] leading-snug text-[#64748B]">
              Bản cũ chấm trên ô 0,25° (~27 km) với nhãn "cháy trong 2–3 ngày tới". Chấm {f1M} đúng như vậy thì ngang bản cũ.
              Số chính của {f1M} chấm khắt khe nhất: ô 11 km, đúng từng ngày.
            </p>
          </>
        ) : <LoadState err={f1.err} />}
      </Card>
      <Card className="max-lg:max-h-[75dvh]" help="PR-AUC đo khả năng xếp ô sắp cháy lên trên ô không cháy (0–1, cao hơn = tốt hơn). Đường khí hậu = chỉ đoán theo tần suất cháy bình thường; mô hình phải cao hơn rõ mới có ích. Dự báo càng xa ngày thì càng giảm." title={`PR-AUC theo tầm dự báo, tập kiểm tra ${sk.data?.test_period?.join(' → ') ?? ''} (cao hơn = tốt hơn)`}>
        {sk.data ? (
          <table className="w-full text-[11px]">
            <thead><tr className="text-[#64748B]"><th className="text-left font-medium">Phương pháp</th>{leads.map((k) => <th key={k} className="text-right font-medium">+{k} ngày</th>)}</tr></thead>
            <tbody>
              {SKILL_ROWS.map(({ key, label, tip }) => (
                <tr key={key} className="border-t border-[#EEF2F7]" title={tip}>
                  <td className={`py-[3px] ${key.startsWith('v4') ? 'font-semibold' : ''}`}>{label(rel)}</td>
                  {leads.map((k) => {
                    const v = sk.data!.leads[k][key] as { pr_auc?: number } | undefined
                    return <td key={k} className={`text-right font-mono-num ${key.startsWith('v4') ? 'font-semibold' : ''}`}>{dec(v?.pr_auc)}</td>
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        ) : <LoadState err={sk.err} />}
      </Card>
      <Card className="max-lg:max-h-[75dvh]" title="Vận hành thật: bản tin đã phát hành, chấm bằng vệ tinh mỗi sáng" help="Không phải thử nghiệm: đây là các bản tin hệ thống đã tự phát hành lúc 18:30 mỗi ngày, sáng hôm sau được chấm tự động bằng điểm nhiệt vệ tinh.">
        {ver.data?.by_lead?.length ? (
          <table className="w-full text-[11px]">
            <thead><tr className="text-[#64748B]"><th className="text-left font-medium">Tầm</th><th className="text-right font-medium">Số bản tin</th>
              <th className="text-right font-medium" title={FIRE_CELL_HELP}>Ô điểm nhiệt</th><th className="text-right font-medium">Cảnh báo đúng</th>
              <th className="text-right font-medium">PR-AUC</th><th className="text-right font-medium">Khí hậu</th></tr></thead>
            <tbody>
              {ver.data.by_lead.filter((v) => v.lead <= 7).map((v) => (
                <tr key={v.lead} className="border-t border-[#EEF2F7]">
                  <td className="py-[3px]">+{v.lead}</td><td className="text-right font-mono-num">{v.forecasts}</td>
                  <td className="text-right font-mono-num">{v.fire_cells}</td>
                  <td className="text-right font-mono-num">{v.alerts_hit}/{v.alerts}</td>
                  <td className="text-right font-mono-num font-semibold">{dec(v.pr_auc)}</td>
                  <td className="text-right font-mono-num">{dec(v.pr_auc_climatology)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        ) : <Empty>Chưa có bản tin nào đến hạn chấm điểm.</Empty>}
        <p className="pt-1 text-[11px] text-[#64748B]">Bản tin chạy từ 15/12/2026, đang mùa ít cháy. Cần qua mùa khô 2–4/2027 mới đủ số liệu.</p>
      </Card>
    </div>
  )
}

// ------------------------------------------------------------------------------------------------ Che dữ liệu
const PRESETS = [
  { asOf: '2026-03-14', target: '2026-03-15', label: '14→15/03/26 · trước 1 ngày' },
  { asOf: '2026-04-11', target: '2026-04-14', label: '11→14/04/26 · trước 3 ngày' },
  { asOf: '2025-02-20', target: '2025-02-27', label: '20→27/02/25 · trước 7 ngày' },
  { asOf: '2026-06-21', target: '2026-06-22', label: '21→22/06/26 · cháy núi Thiên Nhẫn (giáp Nghệ An–Hà Tĩnh) — ca mô hình bỏ sót' },
]

export function HindcastPage() {
  const [asOf, setAsOf] = useState(PRESETS[0].asOf)
  const [target, setTarget] = useState(PRESETS[0].target)
  const [hc, setHc] = useState<V4HindcastResponse | null>(null)
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState<string | null>(null)
  const run = (a = asOf, t = target) => {
    setBusy(true)
    setErr(null)
    apiV4.hindcast(a, t).then(setHc).catch((e) => setErr(String(e.message ?? e))).finally(() => setBusy(false))
  }
  const cells: MapCell[] = useMemo(() => (hc?.map_cells ?? []).filter((c) => c.alert || c.rank <= 30).map((c) => ({
    id: c.grid_id, lat: c.lat_center, lon: c.lon_center, half: 0.05, level: c.alert ? 4 : 3, p: c.p_fire, ring: c.rank <= 30,
    tip: `${c.province ?? ''} · ${c.grid_id} · hạng ${c.rank}<br/>P ${pct(c.p_fire, 1)}${c.alert ? ' · cảnh báo' : ''}${c.observed_fire ? '<br/><b>Có điểm nhiệt rừng (VIIRS)</b>' : ''}`,
  })), [hc])
  const fires: MapPoint[] = useMemo(() => (hc?.map_cells ?? []).filter((c) => c.observed_fire).map((c) => ({
    lat: c.lat_center, lon: c.lon_center, color: '#0F172A', radius: 3, tip: `<b>Ô điểm nhiệt rừng (VIIRS)</b> ${c.province ?? ''} · ${c.grid_id}<br/>Mô hình xếp hạng ${c.rank} · P ${pct(c.p_fire, 1)}${c.alert ? ' · đã cảnh báo' : c.rank <= 30 ? ' · trong top 30' : ''}`,
  })), [hc])
  const t = hc?.truth
  const [view, setView] = useState<'fires' | 'top'>('fires')
  const [focus, setFocus] = useState<{ lat: number; lon: number; zoom?: number } | null>(null)
  const [listRef, listRows] = useFitRows(23, 64, 3)
  const nCells = 2793
  const fireRows = useMemo(() => (hc?.map_cells ?? []).filter((c) => c.observed_fire).sort((a, b) => a.rank - b.rank), [hc])
  const firePager = usePager(fireRows, listRows)
  const topPager = usePager(hc?.top_cells ?? [], listRows)
  const klK = t?.kiemlam_ge3_cells ?? 0
  const status = (c: { alert: number; rank: number }) =>
    c.alert ? { t: 'Đã cảnh báo', cls: 'bg-emerald-50 text-emerald-700 ring-emerald-200' }
      : c.rank <= 30 ? { t: 'Trong top 30', cls: 'bg-sky-50 text-sky-700 ring-sky-200' }
        : klK && c.rank <= klK ? { t: `Trong ${num(klK)} ô (=KL)`, cls: 'bg-amber-50 text-amber-700 ring-amber-200' }
          : { t: 'Bỏ sót', cls: 'bg-rose-50 text-rose-700 ring-rose-200' }
  return (
    <div className="grid min-h-0 grid-rows-[auto_minmax(0,1fr)] gap-2 lg:h-full">
      <div className="flex flex-wrap items-center gap-2 rounded-2xl border border-[#EEF0F3] bg-white px-3 py-1.5 text-xs shadow-sm">
        <span className="font-semibold">Giả sử hôm nay là</span>
        <input type="date" value={asOf} onChange={(e) => { setAsOf(e.target.value); setTarget(addDays(e.target.value, 1)) }} className="rounded border px-1.5 py-0.5" />
        <span>dự báo ngày</span>
        <input type="date" value={target} min={addDays(asOf, 1)} max={addDays(asOf, 7)} onChange={(e) => setTarget(e.target.value)} className="rounded border px-1.5 py-0.5" />
        <button type="button" onClick={() => run()} disabled={busy} className="rounded-lg bg-[#FF6B35] px-3 py-1 font-semibold text-white shadow-sm hover:bg-[#F25A22] disabled:opacity-50">
          {busy ? 'Đang dự báo…' : 'Dự báo lại'}
        </button>
        <span className="mx-1 h-5 w-px bg-[#E2E8F0]" />
        {PRESETS.map((p) => (
          <button key={p.label} type="button" className="rounded border border-[#E2E8F0] px-2 py-0.5 hover:bg-[#F1F5F9]"
            onClick={() => { setAsOf(p.asOf); setTarget(p.target); run(p.asOf, p.target) }}>{p.label}</button>
        ))}
      </div>
      <div className="grid min-h-0 grid-cols-1 gap-3 lg:grid-cols-[minmax(0,1fr)_360px]">
        <Card className="h-[60dvh] lg:h-auto" help={`Mô hình chỉ được dùng dữ liệu tới ngày as-of (dữ liệu sau đó bị cắt bỏ), dự báo cho ngày mục tiêu, rồi so với điểm nhiệt rừng VIIRS của ngày đó. Ô đỏ = cảnh báo; viền đen = 30 ô rủi ro nhất; chấm đen = ô có điểm nhiệt rừng. ${hc?.model?.note ?? ''}`} title={hc ? `Giả sử hôm nay là ${hc.as_of}, dự báo ${hc.target} (trước ${hc.lead_days} ngày) · mô hình ${hc.model?.label ?? '—'}` : 'Mọi dữ liệu sau ngày as-of bị cắt bỏ trước khi dự báo, rồi so với vệ tinh của ngày mục tiêu'} bodyClass="p-1">
          <MapCanvas cells={cells} points={fires} focus={focus} legend={hc ? (
            <div className="space-y-0.5 text-[10.5px] text-[#475569]">
              <div className="flex items-center gap-1.5"><span className="inline-block h-2.5 w-2.5 rounded-sm" style={{ background: RISK_COLORS[4] }} />Mô hình cảnh báo (vượt ngưỡng)</div>
              <div className="flex items-center gap-1.5"><span className="inline-block h-2.5 w-2.5 rounded-sm border-[1.5px] border-[#1E1B4B]" style={{ background: RISK_COLORS[3] }} />30 ô rủi ro nhất (nên tuần tra)</div>
              <div className="flex items-center gap-1.5"><span className="inline-block h-2.5 w-2.5 rounded-full bg-[#0F172A]" />Ô có điểm nhiệt rừng (VIIRS) hôm đó</div>
            </div>
          ) : undefined} />
        </Card>
        <div className="flex min-h-0 min-w-0 flex-col gap-2">
          {err && <div className="rounded-lg border border-red-200 bg-red-50 px-3 py-1.5 text-xs text-[#DC2626]">{err}</div>}
          {t ? (
            <Card className="shrink-0" title={`Kết quả so với điểm nhiệt rừng (VIIRS) · ${hc?.model?.label ?? ''}`} help={`Ô điểm nhiệt rừng = ${FIRE_CELL_HELP}. Trúng top 30 = trong 30 ô mô hình cho là rủi ro nhất, bao nhiêu ô có điểm nhiệt. Ô cảnh báo trúng = số ô vượt ngưỡng có điểm nhiệt / số ô vượt ngưỡng; P (precision) = tỉ lệ đó; R (recall) = số ô điểm nhiệt được cảnh báo / tổng ô điểm nhiệt. PR-AUC = khả năng xếp ô có điểm nhiệt lên trên ô không có, so với mức khí hậu. Hai thanh: cùng cảnh báo một số ô như Kiểm lâm mô phỏng (cấp ≥ III) thì mỗi bên bắt được bao nhiêu ô điểm nhiệt. ${hc?.model?.note ?? ''}`}>
              <div className="grid grid-cols-4 gap-1.5 text-center">
                {[
                  ['Ô điểm nhiệt rừng', num(t.observed_fire_cells), '#0F172A', 'VIIRS · ô 0,1°', FIRE_CELL_HELP],
                  ['Trúng top 30', `${t.fires_in_top_k}/30`, '#E11D48', 'ô có điểm nhiệt', 'Trong 30 ô mô hình xếp rủi ro nhất, bao nhiêu ô có điểm nhiệt rừng'],
                  ['Ô cảnh báo trúng', `${num(t.alerts_correct)}/${num(t.alerts)}`, '#0F172A',
                    `P ${pct(t.alerts_correct / Math.max(1, t.alerts), 1)}\nR ${pct((t.fires_detected_by_alerts ?? t.alerts_correct) / Math.max(1, t.observed_fire_cells), 1)}`,
                    `${num(t.alerts_correct)} trong ${num(t.alerts)} ô cảnh báo có điểm nhiệt (precision); cảnh báo bắt được ${num(t.fires_detected_by_alerts ?? t.alerts_correct)}/${num(t.observed_fire_cells)} ô điểm nhiệt (recall)`],
                  ['PR-AUC', dec(t.pr_auc_day), '#0F172A', `khí hậu ${dec(t.climatology_pr_auc_day)}`, 'Khí hậu = chỉ đoán theo tần suất cháy bình thường của ô'],
                ].map(([l, v, c, h, tip]) => (
                  <div key={l} title={tip} className="rounded-lg bg-[#F8FAFC] px-1 py-1 ring-1 ring-[#EEF2F7]">
                    <div className="text-[10px] font-semibold leading-tight text-[#64748B]">{l}</div>
                    <div className="font-mono-num text-[15px] font-bold leading-tight" style={{ color: c }}>{v}</div>
                    {h && <div className="whitespace-pre-line text-[9.5px] leading-tight text-[#64748B]">{h}</div>}
                  </div>
                ))}
              </div>
              {t.kiemlam_ge3_cells !== undefined && (
                <div className="mt-1.5 space-y-0.5 text-[11px]">
                  <div className="text-[10.5px] leading-snug text-[#64748B]" title={KL_NOTE}>Cùng cảnh báo <b className="text-[#0F172A]">{num(t.kiemlam_ge3_cells)}</b> ô như Kiểm lâm (mô phỏng Nesterov, cấp ≥ III), số ô điểm nhiệt bắt được:</div>
                  <div className="grid grid-cols-[104px_1fr] items-center gap-2"><span title={KL_NOTE}>KL (mô phỏng)</span>
                    <Bar value={t.kiemlam_ge3_fires ?? 0} max={t.observed_fire_cells} color={KL} label={`${t.kiemlam_ge3_fires}/${t.observed_fire_cells}`} /></div>
                  <div className="grid grid-cols-[104px_1fr] items-center gap-2"><b title={hc?.model?.note}>{hc?.model?.label ?? 'Mô hình'}</b>
                    <Bar value={t.v4_same_area_fires ?? 0} max={t.observed_fire_cells} color={V4} label={`${t.v4_same_area_fires}/${t.observed_fire_cells}`} /></div>
                  <div className="text-[10px] leading-snug text-[#94A3B8]">Kiểm lâm mô phỏng, không phải bản tin chính thức của Cục Kiểm lâm.</div>
                </div>
              )}
            </Card>
          ) : (
            <Card title="Kết quả"><Empty>{hc ? 'Ngày mục tiêu chưa có điểm nhiệt vệ tinh để đối chiếu.' : 'Chọn ngày hoặc một ví dụ rồi bấm "Dự báo lại" (~5 giây).'}</Empty></Card>
          )}
          {hc && (
            <Card bodyRef={listRef} className="flex-1 max-lg:min-h-[60dvh]"
              title={view === 'fires' ? 'Ô điểm nhiệt xếp hạng mấy?' : '30 ô rủi ro nhất'}
              help={view === 'fires'
                ? `Mỗi dòng là một ô có điểm nhiệt rừng VIIRS ngày ${hc.target}. Hạng = thứ tự rủi ro mô hình xếp ô đó trên ${num(nCells)} ô (1 = rủi ro nhất). "Đã cảnh báo" = vượt ngưỡng; "Trong top 30" = nằm trong 30 ô nên tuần tra; "Trong … ô (=KL)" = sẽ được bắt nếu mô hình cảnh báo cùng diện tích với Kiểm lâm; "Bỏ sót" = mô hình không bắt được. Cột KL: Kiểm lâm mô phỏng (công thức Nesterov, không phải bản tin chính thức) có xếp ô đó cấp ≥ III không.`
                : 'Các ô mô hình xếp rủi ro cao nhất cho ngày mục tiêu, và ô nào có điểm nhiệt rừng VIIRS.'}
              right={<Seg size="xs" value={view} onChange={setView} options={[{ v: 'fires', label: <span className="whitespace-nowrap">Điểm nhiệt ({fireRows.length})</span> }, { v: 'top', label: <span className="whitespace-nowrap">Top rủi ro</span> }]} />}>
              {view === 'fires' ? (
                <>
                  <table className="w-full table-fixed text-[11px]">
                    <thead>
                      <tr className="text-left text-[10.5px] text-[#64748B]">
                        <th className="w-[34%] font-medium">Tỉnh</th><th className="w-[18%] text-right font-medium">Hạng</th>
                        <th className="w-[14%] text-right font-medium">P</th><th className="pl-2 font-medium">Mô hình</th>
                        <th className="w-[9%] text-center font-medium" title="Kiểm lâm mô phỏng (Nesterov) cấp ≥ III — không phải bản tin chính thức">KL</th>
                      </tr>
                    </thead>
                    <tbody>
                      {firePager.view.map((c) => {
                        const st = status(c)
                        return (
                          <tr key={c.grid_id} className="cursor-pointer border-t border-[#EEF2F7] hover:bg-[#F1F5F9]" title={`${c.grid_id} — bấm để xem trên bản đồ`}
                            onClick={() => setFocus({ lat: c.lat_center, lon: c.lon_center, zoom: 9 })}>
                            <td className="truncate py-[3px]">{c.province ?? c.grid_id}</td>
                            <td className="text-right font-mono-num">{num(c.rank)}</td>
                            <td className="text-right font-mono-num">{pct(c.p_fire, 1)}</td>
                            <td className="pl-2"><span className={`whitespace-nowrap rounded px-1 py-[1px] text-[10px] font-semibold ring-1 ${st.cls}`}>{st.t}</span></td>
                            <td className="text-center">{c.kiemlam_ge3 === undefined ? '—' : c.kiemlam_ge3 ? '✓' : '✗'}</td>
                          </tr>
                        )
                      })}
                    </tbody>
                  </table>
                  {firePager.bar}
                </>
              ) : (
                <>
                  <table className="w-full text-[11px]">
                    <tbody>
                      {topPager.view.map((c, i) => (
                        <tr key={c.grid_id} className="border-t border-[#EEF2F7] first:border-0">
                          <td className="py-[3px] text-[#64748B]">{topPager.offset + i + 1}</td><td className="truncate">{c.province}</td>
                          <td className="text-right font-mono-num">{pct(c.p_fire, 1)}</td>
                          <td className="text-right font-semibold text-[#EF4444]">{hc.map_cells?.find((m) => m.grid_id === c.grid_id)?.observed_fire ? 'điểm nhiệt' : ''}</td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                  {topPager.bar}
                </>
              )}
            </Card>
          )}
        </div>
      </div>
    </div>
  )
}

// ------------------------------------------------------------------------------------------------ Giới hạn của mô hình
const REGION_ORDER = ['Tây Bắc', 'Đông Bắc', 'ĐB sông Hồng', 'Bắc Trung Bộ', 'Nam Trung Bộ', 'Tây Nguyên', 'Đông Nam Bộ', 'ĐBSCL']

export function LimitsPage({ onGo }: { onGo: (id: string) => void }) {
  const lim = useLoad<V4LimitsResponse>(() => apiV4.limits(), [])
  const [kind, setKind] = useState<'press' | 'gfa'>('press')
  const [listRef, listRows] = useFitRows(24, 30, 4)
  const events = useMemo(() => (lim.data?.events ?? []).filter((e) => e.kind === kind), [lim.data, kind])
  const pager = usePager(events, listRows)
  const nPress = (lim.data?.events ?? []).filter((e) => e.kind === 'press').length
  const nGfa = (lim.data?.events ?? []).filter((e) => e.kind === 'gfa').length
  const inTop5 = events.filter((e) => e.rank_pct_v4 <= 0.05).length
  const dg = lim.data?.diagnosis
  const imp = dg?.importance?.fire_core_s
  const histShare = imp ? Object.entries(imp).filter(([k]) => k.includes('cháy')).reduce((a, [, v]) => a + v, 0) : null
  const weatherShare = imp ? Object.entries(imp).filter(([k]) => k.startsWith('thời tiết')).reduce((a, [, v]) => a + v, 0) : null
  const regionShare = imp ? Object.entries(imp).filter(([k]) => k.includes('cấp vùng')).reduce((a, [, v]) => a + v, 0) : 0
  // So sánh mô hình đang phục vụ (fire_nwp) v4.2 → bản hiện hành, cùng tập test; không có thì giữ bảng chẩn đoán cũ
  const rel = lim.data?.release ?? null
  const cmp = lim.data?.by_region_compare
  const before = cmp?.['v4.2']
  const after = rel && rel !== 'v4.2' ? cmp?.[rel] : undefined
  const pressAll = (lim.data?.events ?? []).filter((e) => e.kind === 'press')
  const pressTop5 = pressAll.filter((e) => e.rank_pct_v4 <= 0.05).length
  const arrow = (r: string) => `${pct(before?.[r]?.recall, 1)} → ${pct(after?.[r]?.recall, 1)}`
  const verdict = (e: V4LimitsEvent) =>
    e.alert ? { t: 'Đã cảnh báo', cls: 'bg-emerald-50 text-emerald-700 ring-emerald-200' }
      : e.rank_pct_v4 <= 0.05 ? { t: 'Trong top 5%', cls: 'bg-sky-50 text-sky-700 ring-sky-200' }
        : { t: 'Bỏ sót', cls: 'bg-rose-50 text-rose-700 ring-rose-200' }
  const topPct = (x: number | null | undefined) => (x === null || x === undefined ? '—' : `top ${Math.max(0.1, x * 100).toFixed(x < 0.1 ? 1 : 0).replace('.', ',')}%`)

  if (!lim.data) return <LoadState err={lim.err} rows={12} />
  return (
    <div className="grid min-h-0 grid-cols-1 gap-3 lg:h-full lg:grid-cols-[minmax(0,1.08fr)_minmax(0,1fr)]">
      <Card bodyRef={listRef} className="max-lg:h-[70dvh]"
        title={kind === 'press'
          ? `Vụ cháy lên báo 2025→: ${inTop5}/${events.length} nằm trong top 5%`
          : `Vụ vệ tinh GFA 2025→: ${events.filter((e) => e.alert).length}/${events.length} đã cảnh báo`}
        help="Mỗi dòng là một vụ cháy có hồ sơ trong tập kiểm tra (mô hình chưa từng thấy). Hạng = ô của vụ cháy nằm trong top bao nhiêu % ô rủi ro nhất cả nước theo bản dự báo trước 1 ngày (top 1% = rất cao). So với Kiểm lâm mô phỏng (cấp cháy Nesterov, không phải bản tin chính thức) và với khí hậu (tần suất cháy bình thường)."
        right={<Seg size="xs" value={kind} onChange={setKind} options={[{ v: 'press', label: `Báo chí ${nPress}` }, { v: 'gfa', label: `GFA ${nGfa}` }]} />}>
        <table className="w-full table-fixed text-[11px]">
          <thead>
            <tr className="text-left text-[10.5px] text-[#6B7280]">
              <th className="w-[15%] font-medium">Ngày</th><th className="w-[22%] font-medium">Tỉnh</th>
              <th className="w-[10%] text-right font-medium" title="Xác suất cháy mô hình dự báo cho ô đó">P</th>
              <th className="w-[13%] text-right font-medium">Mô hình</th>
              <th className="w-[13%] text-right font-medium" title="Kiểm lâm mô phỏng: cấp cháy Nesterov × nhiên liệu tái lập, không phải bản tin chính thức của Cục Kiểm lâm">KL mô phỏng</th>
              <th className="w-[12%] text-right font-medium" title="Chỉ đoán theo tần suất cháy bình thường">Khí hậu</th>
              <th className="pl-2 font-medium">Kết quả</th>
            </tr>
          </thead>
          <tbody>
            {pager.view.map((e, i) => {
              const v = verdict(e)
              return (
                <tr key={`${e.start_date}-${i}`} className="border-t border-[#F1F3F5]" title={`${e.event_name} · nguồn ${e.source_type}`}>
                  <td className="py-[3px] font-mono-num">{e.start_date.slice(8, 10)}/{e.start_date.slice(5, 7)}/{e.start_date.slice(2, 4)}</td>
                  <td className="truncate">{e.province_2025 ?? '—'}</td>
                  <td className="text-right font-mono-num">{pct(e.p_fire, 1)}</td>
                  <td className="text-right font-mono-num font-semibold">{topPct(e.rank_pct_v4)}</td>
                  <td className="text-right font-mono-num text-[#6B7280]">{topPct(e.rank_pct_nesterov)}</td>
                  <td className="text-right font-mono-num text-[#6B7280]">{topPct(e.rank_pct_climatology)}</td>
                  <td className="pl-2"><span className={`whitespace-nowrap rounded px-1 py-[1px] text-[10px] font-semibold ring-1 ${v.cls}`}>{v.t}</span></td>
                </tr>
              )
            })}
          </tbody>
        </table>
        {pager.bar}
        <p className="pt-1 text-[10.5px] leading-snug text-[#6B7280]">
          {kind === 'press'
            ? 'Vụ báo chí phần lớn ở Đông Bắc và ĐB sông Hồng tháng 3–4/2025 — đúng vùng và mùa mô hình yếu nhất. Cả Kiểm lâm mô phỏng (Nesterov) và khí hậu cũng bỏ sót gần hết.'
            : 'Vụ GFA là đám cháy lớn vệ tinh khoanh được (chủ yếu Tây Nguyên, Nam Bộ) — nơi mô hình mạnh.'}
        </p>
      </Card>

      <div className="grid min-h-0 min-w-0 grid-rows-[minmax(0,1fr)_auto] gap-3">
        {after && before && dg ? (
          <Card title={`Theo vùng: v4.2 → ${rel} (dự báo trước 1 ngày, test 2025→)`}
            help={`Cùng tập kiểm tra 2025→ mà cả hai bản chưa từng thấy, mô hình đang phục vụ dự báo 1–7 ngày (có thời tiết dự báo). % cháy = vùng chiếm bao nhiêu % số ô-ngày có cháy rừng cả nước. Cảnh báo/ngày = số ô vượt ngưỡng toàn quốc trung bình mỗi ngày (${rel}). Bắt được = % ô-ngày cháy của vùng nằm trong vùng cảnh báo. Đúng/cảnh báo = trong các ô được cảnh báo, bao nhiêu % có điểm nhiệt rừng VIIRS (${rel}).`}>
            <table className="w-full text-[11px]">
              <thead>
                <tr className="text-[10.5px] text-[#6B7280]">
                  <th className="text-left font-medium">Vùng</th><th className="text-right font-medium">% cháy</th>
                  <th className="text-right font-medium">Cảnh báo/ngày</th><th className="text-right font-medium">Bắt được v4.2</th>
                  <th className="text-right font-medium">Bắt được {rel}</th><th className="text-right font-medium">Đúng/cảnh báo</th>
                </tr>
              </thead>
              <tbody>
                {[...REGION_ORDER.filter((r) => after[r]), 'all'].map((r) => {
                  const a = after[r], b = before[r], d = dg.by_region[r]
                  const delta = (a?.recall ?? 0) - (b?.recall ?? 0)
                  const weak = r !== 'all' && (d?.share_of_fires ?? 0) > 0.1 && (a?.recall ?? 0) < 0.1
                  return (
                    <tr key={r} className={`border-t border-[#F1F3F5] ${r === 'all' ? 'font-semibold' : ''} ${weak ? 'bg-rose-50/60' : ''}`}>
                      <td className="py-px font-medium">{r === 'all' ? 'Cả nước' : r}</td>
                      <td className="text-right font-mono-num">{r === 'all' ? '100%' : pct(d?.share_of_fires, 0)}</td>
                      <td className="text-right font-mono-num">{num(a?.alerts_per_day, 1)}</td>
                      <td className="text-right font-mono-num text-[#6B7280]">{pct(b?.recall, 1)}</td>
                      <td className={`text-right font-mono-num font-semibold ${delta >= 0.02 ? 'text-[#047857]' : delta <= -0.02 ? 'text-[#B45309]' : ''}`}>
                        {pct(a?.recall, 1)}
                      </td>
                      <td className="text-right font-mono-num text-[#6B7280]">{a?.precision == null ? '—' : pct(a.precision, 0)}</td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          </Card>
        ) : (
        <Card title="Theo vùng: cảnh báo đang dồn vào đâu? (dự báo trước 1 ngày, test 2025→)"
          help="% cháy = vùng chiếm bao nhiêu % số ô-ngày có cháy rừng cả nước. Cảnh báo/ngày = số ô vượt ngưỡng toàn quốc trung bình mỗi ngày. Bắt được = % ô-ngày cháy của vùng nằm trong vùng cảnh báo. Top 5% vùng = nếu mỗi vùng tự tuần tra 5% ô rủi ro nhất của mình thì bắt được bao nhiêu — cho thấy mô hình vẫn xếp hạng đúng TRONG vùng.">
          {dg ? (
            <table className="w-full text-[11px]">
              <thead>
                <tr className="text-[10.5px] text-[#6B7280]">
                  <th className="text-left font-medium">Vùng</th><th className="text-right font-medium">% cháy</th>
                  <th className="text-right font-medium">Cảnh báo/ngày</th><th className="text-right font-medium">Bắt được</th>
                  <th className="text-right font-medium">Top 5% vùng</th><th className="text-right font-medium" title="Phần trăm cháy mới (ô không cháy 1–2 ngày trước)">Cháy mới</th>
                </tr>
              </thead>
              <tbody>
                {REGION_ORDER.filter((r) => dg.by_region[r]).map((r) => {
                  const d = dg.by_region[r]
                  const weak = (d.share_of_fires ?? 0) > 0.1 && (d.recall_alert ?? 0) < 0.1
                  return (
                    <tr key={r} className={`border-t border-[#F1F3F5] ${weak ? 'bg-rose-50/60' : ''}`}>
                      <td className="py-[3px] font-medium">{r}</td>
                      <td className="text-right font-mono-num">{pct(d.share_of_fires, 0)}</td>
                      <td className="text-right font-mono-num">{num(d.alerts_per_day, 1)}</td>
                      <td className={`text-right font-mono-num font-semibold ${weak ? 'text-[#DC2626]' : ''}`}>{pct(d.recall_alert, 0)}</td>
                      <td className="text-right font-mono-num">{pct(d.recall_top5_in_region, 0)}</td>
                      <td className="text-right font-mono-num text-[#6B7280]">{pct(d.share_new, 0)}</td>
                    </tr>
                  )
                })}
              </tbody>
            </table>
          ) : <Empty>Chưa có reports/v5/diagnosis.json — chạy scripts/v5_diagnosis.py</Empty>}
        </Card>
        )}
        <Card title={after ? `Vì sao? — chẩn đoán và ${rel} đã sửa được gì` : 'Vì sao? — chẩn đoán và hướng sửa (v5)'}
          help="Tóm tắt reports/v5/DIAGNOSIS.md và reports/v5/RELEASE_V5.md. Các con số tính trên tập kiểm tra 2025→ mà mô hình chưa từng thấy.">
          <ul className="space-y-1 text-[11.5px] leading-snug text-[#374151]">
            {after ? (
              <li>Trước v5, <b>ngưỡng chung cả nước</b> dồn cảnh báo vào Tây Nguyên, Tây Bắc; Đông Bắc, Bắc Trung Bộ (~31% số đám cháy) gần như không được cảnh báo.</li>
            ) : (
            <li><b>Ngưỡng chung cả nước</b> dồn cảnh báo vào Tây Nguyên, Tây Bắc; Đông Bắc, Bắc Trung Bộ gần như không được cảnh báo dù chiếm ~31% số đám cháy.</li>
            )}
            <li><b>Dựa vào lịch sử cháy</b>: {histShare !== null ? pct(histShare, 0) : '—'} tầm quan trọng là lịch sử/khí hậu cháy{after ? ' (v4.2: 86%)' : ''}, thời tiết chỉ {weatherShare !== null ? pct(weatherShare, 0) : '—'}{regionShare > 0 ? `, đặc trưng vùng mới ${pct(regionShare, 0)}` : ''} → dễ bỏ lỡ mùa cháy bất thường (Đông Bắc xuân 2025).</li>
            <li><b>Cháy mới bùng</b> chiếm {pct(dg?.national.share_new, 0)} số ô-ngày cháy, chỉ {pct(dg?.national.recall_alert_new, 0)} được cảnh báo. <b>Mây che vệ tinh</b>: tháng 1–4 Đông Bắc ~{pct(dg?.cloud['Đông Bắc']?.cloudy_share_jan_apr, 0)} số ngày nhiều mây (Tây Nguyên {pct(dg?.cloud['Tây Nguyên']?.cloudy_share_jan_apr, 0)}) → thiếu dữ liệu cháy để học.</li>
          </ul>
          <div className="mt-1.5 rounded-xl bg-[#F6F7F9] px-2.5 py-1.5 text-[11px] leading-snug text-[#4B5563]">
            {after && before ? (
              <>
                <b className="text-[#0B3D2E]">{rel} đã sửa:</b> bắt cháy Đông Bắc {arrow('Đông Bắc')}, Bắc Trung Bộ {arrow('Bắc Trung Bộ')};
                cả nước vẫn ~{num(after.all?.alerts_per_day, 0)} cảnh báo/ngày, độ đúng giữ {pct(after.all?.precision, 0)}.{' '}
                <b className="text-[#B45309]">Đổi lại:</b> Tây Nguyên {arrow('Tây Nguyên')}.{' '}
                <b className="text-[#B91C1C]">Chưa sửa được:</b> vụ báo chí vẫn {pressTop5}/{pressAll.length} trong top 5% (phần lớn không có điểm vệ tinh trong 10 km).{' '}
              </>
            ) : (
              <>
                <b className="text-[#0B3D2E]">Đang làm (v5):</b> đặc trưng hoạt động cháy cấp vùng, phân bổ cảnh báo theo vùng, mô hình “điều kiện” cho cháy mới.
                Chỉ phát hành khi không kém v4.2 trên các chỉ số chính.{' '}
              </>
            )}
            <button type="button" className="font-semibold text-[#0B3D2E] underline" onClick={() => onGo('v4-verify')}>Xem số liệu kiểm chứng</button>
          </div>
        </Card>
      </div>
    </div>
  )
}
