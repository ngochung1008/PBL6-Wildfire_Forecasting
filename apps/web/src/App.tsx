import React, { useCallback, useEffect, useState } from 'react'
import { Header } from './components/Header'
import { Sidebar } from './components/Sidebar'
import { api } from './lib/api'
import { GlossaryTab } from './tabs/GlossaryTab'
import { MetricsBenchmarkTab } from './tabs/MetricsBenchmarkTab'
import { RealFireBacktestTab } from './tabs/RealFireBacktestTab'
import { SmokeVerifyTab } from './tabs/SmokeVerifyTab'
import { TacticalMapTab } from './tabs/TacticalMapTab'
import { TopKWatchlistTab } from './tabs/TopKWatchlistTab'
import { X5sForecastTab } from './tabs/X5sForecastTab'
import type {
  DailyForecastResponse,
  ForecastHorizon,
  SystemHealthResponse,
  TabId,
  X5sDailyResponse,
  X5sMeta,
  X5sOperatingPoint,
} from './types/api'

const WATCHLIST_STORAGE_KEY = 'vnf_fireguard_watchlist_v1'

export default function App() {
  const [activeTab, setActiveTab] = useState<TabId>('x5s-forecast')
  const [health, setHealth] = useState<SystemHealthResponse | null>(null)
  const [forecast, setForecast] = useState<DailyForecastResponse | null>(null)
  const [selectedDate, setSelectedDate] = useState<string>('2026-11-13')
  const [horizon, setHorizon] = useState<ForecastHorizon>('active')
  const [selectedGridId, setSelectedGridId] = useState<string | null>(null)
  const [loading, setLoading] = useState<boolean>(true)
  const [error, setError] = useState<string | null>(null)

  // X5s (lưới 0,1°) — trạng thái riêng, không đụng tới bản tin 0,25°
  const [x5sMeta, setX5sMeta] = useState<X5sMeta | null>(null)
  const [x5sData, setX5sData] = useState<X5sDailyResponse | null>(null)
  const [x5sDate, setX5sDate] = useState<string>('')
  const [x5sOp, setX5sOp] = useState<X5sOperatingPoint>('fp_v5')
  const [x5sLoading, setX5sLoading] = useState<boolean>(true)
  const [x5sError, setX5sError] = useState<string | null>(null)

  const [watchlist, setWatchlist] = useState<string[]>(() => {
    try {
      const saved = localStorage.getItem(WATCHLIST_STORAGE_KEY)
      return saved ? (JSON.parse(saved) as string[]) : []
    } catch {
      return []
    }
  })

  useEffect(() => {
    try {
      localStorage.setItem(WATCHLIST_STORAGE_KEY, JSON.stringify(watchlist))
    } catch {
      // ignore storage quota errors
    }
  }, [watchlist])

  const toggleWatchlist = useCallback((gridId: string) => {
    setWatchlist((prev) =>
      prev.includes(gridId) ? prev.filter((id) => id !== gridId) : [...prev, gridId],
    )
  }, [])

  const loadForecast = useCallback(async (dateStr?: string) => {
    setLoading(true)
    setError(null)
    try {
      const daily = await api.getDailyForecast(dateStr)
      setForecast(daily)
      setSelectedDate(daily.issue_date)
      setSelectedGridId((prev) => {
        if (prev && daily.cells.some((c) => c.grid_id === prev)) return prev
        return daily.top_hotspots?.[0]?.grid_id ?? daily.cells?.[0]?.grid_id ?? null
      })
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Không thể tải dữ liệu dự báo từ Backend API.')
    } finally {
      setLoading(false)
    }
  }, [])

  useEffect(() => {
    api
      .getSystemHealth()
      .then((h) => {
        setHealth(h)
        const latest = h.dataset_max_date || '2026-11-13'
        setSelectedDate(latest)
        void loadForecast(latest)
      })
      .catch(() => {
        void loadForecast()
      })
  }, [loadForecast])

  const handleDateChange = (newDate: string) => {
    setSelectedDate(newDate)
    void loadForecast(newDate)
  }

  const loadX5s = useCallback(async (dateStr: string | undefined, op: X5sOperatingPoint) => {
    setX5sLoading(true)
    setX5sError(null)
    try {
      const daily = await api.getX5sDaily(dateStr, op)
      setX5sData(daily)
      setX5sDate(daily.issue_date)
    } catch (err) {
      setX5sError(err instanceof Error ? err.message : 'Không tải được bản tin X5s.')
    } finally {
      setX5sLoading(false)
    }
  }, [])

  useEffect(() => {
    api
      .getX5sMeta()
      .then((m) => {
        setX5sMeta(m)
        setX5sDate(m.default_date)
        void loadX5s(m.default_date, 'fp_v5')
      })
      .catch((err) => {
        setX5sError(err instanceof Error ? err.message : 'Không kết nối được API X5s.')
        setX5sLoading(false)
      })
  }, [loadX5s])

  const handleX5sDate = (newDate: string) => {
    setX5sDate(newDate)
    void loadX5s(newDate, x5sOp)
  }

  const handleX5sOp = (op: X5sOperatingPoint) => {
    setX5sOp(op)
    void loadX5s(x5sDate || undefined, op)
  }

  const isX5sTab = activeTab === 'x5s-forecast'

  const handleJumpToMap = useCallback((gridId: string) => {
    setSelectedGridId(gridId)
    setActiveTab('tactical-map')
  }, [])

  return (
    <div className="min-h-screen bg-[#F5F6F2] text-[#1A241F]">
      <Sidebar
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        health={health}
        watchlistCount={watchlist.length}
        x5sCells={x5sMeta?.grid.n_cells ?? null}
      />

      <div className="pl-[272px] flex min-h-screen flex-col">
        <Header
          activeTab={activeTab}
          selectedDate={isX5sTab ? x5sDate : selectedDate}
          minDate={isX5sTab ? (x5sMeta?.date_min ?? '2012-03-01') : (health?.dataset_min_date ?? '2023-01-01')}
          maxDate={isX5sTab ? (x5sMeta?.date_max ?? '2026-12-07') : (health?.dataset_max_date ?? '2026-11-13')}
          onDateChange={isX5sTab ? handleX5sDate : handleDateChange}
          horizon={horizon}
          onHorizonChange={setHorizon}
          loading={isX5sTab ? x5sLoading : loading}
          onRefresh={() => (isX5sTab ? void loadX5s(x5sDate || undefined, x5sOp) : void loadForecast(selectedDate))}
        />

        <main className="flex-1 px-7 py-6">
          {error && !isX5sTab && (
            <div className="mb-5 rounded-xl border border-red-200 bg-red-50 px-4 py-3 text-sm font-medium text-[#B91C1C]">
              Lỗi kết nối máy chủ: {error}
            </div>
          )}

          {activeTab === 'x5s-forecast' && (
            <>
              {x5sError && x5sData && (
                <div className="mb-5 rounded-xl border border-red-200 bg-red-50 px-4 py-3 text-sm font-medium text-[#B91C1C]">
                  {x5sError}
                </div>
              )}
              <X5sForecastTab
                meta={x5sMeta}
                data={x5sData}
                loading={x5sLoading}
                error={x5sError}
                op={x5sOp}
                onOpChange={handleX5sOp}
                onPickDate={handleX5sDate}
              />
            </>
          )}

          {activeTab === 'tactical-map' && (
            <TacticalMapTab
              cells={forecast?.cells ?? []}
              horizon={horizon}
              selectedGridId={selectedGridId}
              onSelectGridId={setSelectedGridId}
              watchlist={watchlist}
              onToggleWatchlist={toggleWatchlist}
              loading={loading}
            />
          )}

          {activeTab === 'topk-watchlist' && (
            <TopKWatchlistTab
              cells={forecast?.cells ?? []}
              issueDate={forecast?.issue_date ?? selectedDate}
              horizon={horizon}
              watchlist={watchlist}
              onToggleWatchlist={toggleWatchlist}
              onJumpToMap={handleJumpToMap}
            />
          )}

          {activeTab === 'smoke-verify' && <SmokeVerifyTab />}

          {activeTab === 'real-fires' && <RealFireBacktestTab onJumpToMap={handleJumpToMap} />}

          {activeTab === 'metrics' && <MetricsBenchmarkTab />}

          {activeTab === 'glossary' && <GlossaryTab />}
        </main>
      </div>
    </div>
  )
}
