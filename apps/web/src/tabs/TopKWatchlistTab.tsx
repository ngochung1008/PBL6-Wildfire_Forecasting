import React, { useMemo, useState } from 'react'
import {
  Bookmark,
  BookmarkCheck,
  Download,
  ExternalLink,
  Printer,
  Search,
  Sparkles,
  Trash2,
} from 'lucide-react'
import {
  ALERT_META,
  ECOREGION_GROUPS,
  fmtPct,
  getCellHorizonProb,
  getHorizonAlertLevel,
  matchesEcoregionFilter,
  translateTriggerReasons,
} from '../lib/api'
import type { ForecastHorizon, GridForecastItem } from '../types/api'

interface TopKWatchlistTabProps {
  cells: GridForecastItem[]
  issueDate: string
  horizon: ForecastHorizon
  watchlist: string[]
  onToggleWatchlist: (gridId: string) => void
  onJumpToMap: (gridId: string) => void
}

type TopKMode = '15' | '30' | 'ALL'

export const TopKWatchlistTab: React.FC<TopKWatchlistTabProps> = ({
  cells,
  issueDate,
  horizon,
  watchlist,
  onToggleWatchlist,
  onJumpToMap,
}) => {
  const [topK, setTopK] = useState<TopKMode>('15')
  const [search, setSearch] = useState('')
  const [regionFilter, setRegionFilter] = useState<string>('Tất cả vùng sinh thái')

  const rankedCells = useMemo(() => {
    const sorted = [...cells].sort((a, b) => {
      if (horizon === 'active' && a.rank_daily > 0 && b.rank_daily > 0) {
        return a.rank_daily - b.rank_daily
      }
      return getCellHorizonProb(b, horizon) - getCellHorizonProb(a, horizon)
    })

    const filtered = sorted.filter((c) => {
      if (!matchesEcoregionFilter(c.region, regionFilter)) return false
      if (search.trim()) {
        const q = search.trim().toLowerCase()
        return (
          c.province.toLowerCase().includes(q) ||
          c.grid_id.toLowerCase().includes(q) ||
          c.region.toLowerCase().includes(q)
        )
      }
      return true
    })

    if (topK === '15') return filtered.slice(0, 15)
    if (topK === '30') return filtered.slice(0, 30)
    return filtered
  }, [cells, horizon, regionFilter, search, topK])

  const watchlistCells = useMemo(() => {
    const map = new Map(cells.map((c) => [c.grid_id, c]))
    return watchlist
      .map((id) => map.get(id))
      .filter((c): c is GridForecastItem => Boolean(c))
      .sort((a, b) => getCellHorizonProb(b, horizon) - getCellHorizonProb(a, horizon))
  }, [cells, watchlist, horizon])

  const handleSeedTopParks = () => {
    const topForest = [...cells]
      .filter((c) => c.forest_fuel_fraction >= 0.55)
      .sort((a, b) => getCellHorizonProb(b, horizon) - getCellHorizonProb(a, horizon))
      .slice(0, 3)
    for (const c of topForest) {
      if (!watchlist.includes(c.grid_id)) {
        onToggleWatchlist(c.grid_id)
      }
    }
  }

  const handleExportCsv = () => {
    const headers = [
      'Rank',
      'Grid_ID',
      'Tinh_Thanh',
      'Vung_Sinh_Thai',
      'Vi_Do',
      'Kinh_Do',
      'Muc_Canh_Bao',
      'Kenh_A_Thuc_Tai',
      'Du_Bao_24h',
      'Du_Bao_48h',
      'Du_Bao_72h',
      'Ty_Le_Rung',
      'FWI',
      'FFMC',
      'VPD_kPa',
      'Ngay_Khong_Mua',
      'Ly_Do',
    ]
    const rows = rankedCells.map((c, idx) => [
      c.rank_daily || idx + 1,
      c.grid_id,
      `"${c.province}"`,
      `"${c.region}"`,
      c.lat_center.toFixed(3),
      c.lon_center.toFixed(3),
      ALERT_META[getHorizonAlertLevel(c, horizon)].labelVi,
      (c.active_fire_prob * 100).toFixed(2) + '%',
      (c.forecast_risk_24h * 100).toFixed(2) + '%',
      (c.forecast_risk_48h * 100).toFixed(2) + '%',
      (c.forecast_risk_72h * 100).toFixed(2) + '%',
      (c.forest_fuel_fraction * 100).toFixed(1) + '%',
      c.fwi ?? '',
      c.ffmc ?? '',
      c.vpd_mean ?? '',
      c.consecutive_dry_days ?? '',
      `"${translateTriggerReasons(c.trigger_reasons).join('; ')}"`,
    ])

    const csv = '\uFEFF' + [headers.join(','), ...rows.map((r) => r.join(','))].join('\n')
    const blob = new Blob([csv], { type: 'text/csv;charset=utf-8;' })
    const url = URL.createObjectURL(blob)
    const link = document.createElement('a')
    link.href = url
    link.download = `VNF_AI_FireGuard_Top${topK}_${issueDate}.csv`
    link.click()
    URL.revokeObjectURL(url)
  }

  return (
    <div className="space-y-6">
      {/* Dedicated Watchlist Section */}
      <section className="rounded-2xl border border-[#E2E6DF] bg-white p-6 shadow-[0_1px_3px_rgba(22,48,38,0.06)]">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#E2E6DF] pb-4">
          <div>
            <div className="flex flex-wrap items-center gap-2.5">
              <BookmarkCheck className="h-5 w-5 text-[#D97706]" />
              <h2 className="text-lg font-bold text-[#163026]">
                Danh sách Theo dõi Riêng (Watchlist Vườn Quốc gia & Khu Bảo tồn)
              </h2>
              <span className="font-mono-num rounded-full bg-amber-50 border border-amber-200 px-3 py-0.5 text-[13px] font-bold text-[#B45309]">
                {watchlistCells.length} ô đã ghim
              </span>
            </div>
            <p className="mt-1 text-sm text-slate-600 leading-relaxed">
              Lưu cục bộ trên trình duyệt — theo dõi liên tục trạng thái cháy & hạn hán của các vùng rừng trọng điểm ưu tiên.
            </p>
          </div>
          {watchlistCells.length === 0 && (
            <button
              type="button"
              onClick={handleSeedTopParks}
              className="no-print inline-flex items-center gap-2 rounded-xl border border-amber-200 bg-amber-50 px-4 py-2 text-[13px] font-semibold text-[#B45309] hover:bg-amber-100"
            >
              <Sparkles className="h-4 w-4" />
              <span>Ghim nhanh 3 ô rừng trọng điểm</span>
            </button>
          )}
        </div>

        {watchlistCells.length === 0 ? (
          <div className="py-6 text-center text-sm text-slate-500">
            Chưa có ô lưới nào trong danh sách theo dõi. Hãy bấm biểu tượng <strong>Ghim</strong> ở bảng Top-K bên dưới hoặc trên Bản đồ Tác chiến.
          </div>
        ) : (
          <div className="mt-4 grid grid-cols-1 gap-3.5 md:grid-cols-2 xl:grid-cols-3">
            {watchlistCells.map((cell) => {
              const lvl = getHorizonAlertLevel(cell, horizon)
              const meta = ALERT_META[lvl]
              const prob = getCellHorizonProb(cell, horizon)
              return (
                <div
                  key={cell.grid_id}
                  className="flex items-center justify-between gap-3 rounded-xl border border-[#E2E6DF] bg-[#F9FAF7] p-4"
                >
                  <div className="min-w-0 flex-1">
                    <div className="flex items-center gap-2">
                      <span
                        className={`inline-flex items-center gap-1.5 rounded-full border px-2.5 py-0.5 text-xs font-bold ${meta.bg} ${meta.text} ${meta.border}`}
                      >
                        <span className={`h-2 w-2 rounded-full ${meta.dot}`} />
                        {meta.shortVi}
                      </span>
                      <span className="font-mono-num text-[13px] font-semibold text-slate-500">
                        {cell.grid_id}
                      </span>
                    </div>
                    <div className="mt-1.5 truncate text-base font-bold text-[#163026]">
                      {cell.province}
                    </div>
                    <div className="font-mono-num mt-0.5 text-[13px] text-slate-600">
                      Nguy cơ: <strong className={meta.text}>{fmtPct(prob, 1)}</strong> · Rừng {(cell.forest_fuel_fraction * 100).toFixed(0)}% · FWI {cell.fwi ?? '—'}
                    </div>
                  </div>
                  <div className="no-print flex flex-col gap-2 shrink-0">
                    <button
                      type="button"
                      onClick={() => onJumpToMap(cell.grid_id)}
                      className="rounded-lg border border-[#E2E6DF] bg-white p-2 text-slate-700 hover:bg-[#F5F6F2]"
                      title="Xem trên bản đồ"
                    >
                      <ExternalLink className="h-4 w-4" />
                    </button>
                    <button
                      type="button"
                      onClick={() => onToggleWatchlist(cell.grid_id)}
                      className="rounded-lg border border-red-200 bg-white p-2 text-[#B91C1C] hover:bg-red-50"
                      title="Bỏ ghim"
                    >
                      <Trash2 className="h-4 w-4" />
                    </button>
                  </div>
                </div>
              )
            })}
          </div>
        )}
      </section>

      {/* Top-K Priority Table */}
      <section className="rounded-2xl border border-[#E2E6DF] bg-white shadow-[0_1px_3px_rgba(22,48,38,0.06)] overflow-hidden">
        <div className="no-print flex flex-wrap items-center justify-between gap-3 border-b border-[#E2E6DF] bg-[#F9FAF7] px-5 py-4">
          <div className="flex flex-wrap items-center gap-3">
            <div className="inline-flex rounded-xl border border-[#E2E6DF] bg-white p-1">
              {(
                [
                  { id: '15', label: 'Top 15 ưu tiên' },
                  { id: '30', label: 'Top 30 tuần tra' },
                  { id: 'ALL', label: 'Toàn bộ 460 ô' },
                ] as const
              ).map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  onClick={() => setTopK(opt.id)}
                  className={`rounded-lg px-3.5 py-1.5 text-[13px] font-semibold transition-all ${
                    topK === opt.id
                      ? 'bg-[#163026] text-white'
                      : 'text-slate-700 hover:text-[#163026]'
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>

            <div className="relative">
              <Search className="pointer-events-none absolute left-3 top-1/2 h-4 w-4 -translate-y-1/2 text-slate-400" />
              <input
                type="text"
                value={search}
                onChange={(e) => setSearch(e.target.value)}
                placeholder="Tìm tỉnh, mã ô (VN_...)..."
                className="w-60 rounded-xl border border-[#E2E6DF] bg-white py-1.5 pl-9 pr-3 text-sm text-[#1A241F] outline-none focus:border-[#1E3F32]"
              />
            </div>

            <select
              value={regionFilter}
              onChange={(e) => setRegionFilter(e.target.value)}
              className="rounded-xl border border-[#E2E6DF] bg-white px-3.5 py-1.5 text-sm font-semibold text-[#163026] outline-none focus:border-[#1E3F32]"
            >
              {ECOREGION_GROUPS.map((r) => (
                <option key={r} value={r}>
                  {r}
                </option>
              ))}
            </select>
          </div>

          <div className="flex items-center gap-2.5">
            <button
              type="button"
              onClick={handleExportCsv}
              className="inline-flex items-center gap-2 rounded-xl border border-emerald-200 bg-emerald-50 px-3.5 py-2 text-[13px] font-semibold text-[#15803D] hover:bg-emerald-100"
            >
              <Download className="h-4 w-4" />
              <span>Xuất Báo cáo CSV</span>
            </button>
            <button
              type="button"
              onClick={() => window.print()}
              className="inline-flex items-center gap-2 rounded-xl bg-[#163026] px-4 py-2 text-[13px] font-semibold text-white hover:bg-[#1E3F32]"
            >
              <Printer className="h-4 w-4" />
              <span>In Lệnh Trực ban</span>
            </button>
          </div>
        </div>

        {/* Print Header */}
        <div className="hidden print:block p-4 border-b border-slate-300">
          <h2 className="text-lg font-bold">LỆNH TRỰC BAN & ĐIỀU PHỐI TUẦN TRA KIỂM LÂM — VNF-AI FireGuard</h2>
          <p className="text-sm text-slate-600">Ngày bản tin: {issueDate} | Phạm vi hiển thị: Top {topK}</p>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left text-sm">
            <thead className="border-b border-[#E2E6DF] bg-[#F5F6F2] text-[13px] font-bold uppercase tracking-wider text-slate-600">
              <tr>
                <th className="px-4 py-3.5">Hạng</th>
                <th className="px-4 py-3.5">Ô lưới & Địa phương</th>
                <th className="px-4 py-3.5">Mức Cảnh báo</th>
                <th className="px-4 py-3.5 w-48">Xác suất ({horizon === 'active' ? 'Kênh A' : horizon})</th>
                <th className="px-4 py-3.5 text-right">+24h / +48h / +72h</th>
                <th className="px-4 py-3.5 w-44">Độ che phủ Rừng</th>
                <th className="px-4 py-3.5">Lý do Cảnh báo</th>
                <th className="no-print px-4 py-3.5 text-right">Thao tác</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-[#ECEFE9]">
              {rankedCells.map((cell, idx) => {
                const lvl = getHorizonAlertLevel(cell, horizon)
                const meta = ALERT_META[lvl]
                const prob = getCellHorizonProb(cell, horizon)
                const probPct = Math.min(100, Math.max(3, prob * 100))
                const fuelPct = Math.min(100, Math.max(0, cell.forest_fuel_fraction * 100))
                const pinned = watchlist.includes(cell.grid_id)
                const barColor =
                  lvl === 'CRITICAL'
                    ? 'bg-[#B91C1C]'
                    : lvl === 'WARNING'
                      ? 'bg-[#C2410C]'
                      : lvl === 'WATCH'
                        ? 'bg-[#B45309]'
                        : 'bg-[#15803D]'
                const forestBarColor =
                  fuelPct >= 55 ? 'bg-[#15803D]' : fuelPct >= 30 ? 'bg-teal-600' : fuelPct >= 15 ? 'bg-[#B45309]' : 'bg-slate-400'

                return (
                  <tr key={cell.grid_id} className="hover:bg-[#F9FAF7] transition-colors">
                    <td className="font-mono-num px-4 py-3.5 font-bold text-slate-600">
                      #{cell.rank_daily || idx + 1}
                    </td>
                    <td className="px-4 py-3.5">
                      <div className="font-bold text-[#163026]">{cell.province}</div>
                      <div className="text-[13px] text-slate-500">
                        <span className="font-mono-num">{cell.grid_id}</span> · {cell.region}
                      </div>
                    </td>
                    <td className="px-4 py-3.5">
                      <span
                        className={`inline-flex items-center gap-1.5 whitespace-nowrap rounded-full border px-3 py-1 text-[13px] font-bold ${meta.bg} ${meta.text} ${meta.border}`}
                      >
                        <span className={`h-2 w-2 rounded-full ${meta.dot}`} />
                        {meta.shortVi}
                      </span>
                    </td>
                    <td className="px-4 py-3.5">
                      <div className="flex items-center justify-between text-[13px] mb-1.5">
                        <span className={`font-mono-num font-bold ${meta.text}`}>
                          {fmtPct(prob, 1)}
                        </span>
                        <span className="font-mono-num text-xs text-slate-500">
                          FWI {cell.fwi?.toFixed(1) ?? '—'}
                        </span>
                      </div>
                      <div className="h-2 w-full overflow-hidden rounded-full bg-[#E2E6DF]">
                        <div className={`h-full rounded-full ${barColor}`} style={{ width: `${probPct}%` }} />
                      </div>
                    </td>
                    <td className="font-mono-num px-4 py-3.5 text-right text-slate-700 whitespace-nowrap">
                      {fmtPct(cell.forecast_risk_24h, 0)} / {fmtPct(cell.forecast_risk_48h, 0)} /{' '}
                      <strong className="text-[#163026]">{fmtPct(cell.forecast_risk_72h, 0)}</strong>
                    </td>
                    <td className="px-4 py-3.5">
                      <div className="flex items-center justify-between text-[13px] mb-1.5">
                        <span className="font-mono-num font-bold text-[#163026]">{fuelPct.toFixed(0)}%</span>
                        <span className="font-mono-num text-xs text-slate-500">
                          FFMC {cell.ffmc?.toFixed(0) ?? '—'}
                        </span>
                      </div>
                      <div className="h-2 w-full overflow-hidden rounded-full bg-[#E2E6DF]">
                        <div
                          className={`h-full rounded-full ${forestBarColor}`}
                          style={{ width: `${Math.max(4, fuelPct)}%` }}
                        />
                      </div>
                    </td>
                    <td className="px-4 py-3.5">
                      <div className="max-w-[260px] text-sm leading-relaxed text-slate-700">
                        {translateTriggerReasons(cell.trigger_reasons)[0]}
                      </div>
                    </td>
                    <td className="no-print px-4 py-3.5 text-right">
                      <div className="inline-flex items-center gap-2">
                        <button
                          type="button"
                          onClick={() => onToggleWatchlist(cell.grid_id)}
                          className={`rounded-lg border p-2 transition-colors ${
                            pinned
                              ? 'border-amber-300 bg-amber-50 text-[#B45309]'
                              : 'border-[#E2E6DF] bg-white text-slate-600 hover:bg-[#F5F6F2]'
                          }`}
                          title={pinned ? 'Bỏ khỏi Watchlist' : 'Ghim vào Watchlist'}
                        >
                          {pinned ? <BookmarkCheck className="h-4 w-4" /> : <Bookmark className="h-4 w-4" />}
                        </button>
                        <button
                          type="button"
                          onClick={() => onJumpToMap(cell.grid_id)}
                          className="rounded-lg border border-[#E2E6DF] bg-white px-3 py-1.5 text-[13px] font-semibold text-[#163026] hover:bg-[#F5F6F2]"
                        >
                          Bản đồ
                        </button>
                      </div>
                    </td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  )
}
