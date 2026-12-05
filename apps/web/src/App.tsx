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
import type {
  DailyForecastResponse,
  ForecastHorizon,
  SystemHealthResponse,
  TabId,
} from './types/api'

const WATCHLIST_STORAGE_KEY = 'vnf_fireguard_watchlist_v1'

export default function App() {
  const [activeTab, setActiveTab] = useState<TabId>('tactical-map')
  const [health, setHealth] = useState<SystemHealthResponse | null>(null)
  const [forecast, setForecast] = useState<DailyForecastResponse | null>(null)
  const [selectedDate, setSelectedDate] = useState<string>('2026-11-13')
  const [horizon, setHorizon] = useState<ForecastHorizon>('active')
  const [selectedGridId, setSelectedGridId] = useState<string | null>(null)
  const [loading, setLoading] = useState<boolean>(true)
  const [error, setError] = useState<string | null>(null)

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
      />

      <div className="pl-[272px] flex min-h-screen flex-col">
        <Header
          activeTab={activeTab}
          selectedDate={selectedDate}
          minDate={health?.dataset_min_date ?? '2023-01-01'}
          maxDate={health?.dataset_max_date ?? '2026-11-13'}
          onDateChange={handleDateChange}
          horizon={horizon}
          onHorizonChange={setHorizon}
          loading={loading}
          onRefresh={() => void loadForecast(selectedDate)}
        />

        <main className="flex-1 px-7 py-6">
          {error && (
            <div className="mb-5 rounded-xl border border-red-200 bg-red-50 px-4 py-3 text-sm font-medium text-[#B91C1C]">
              Lỗi kết nối máy chủ: {error}
            </div>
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
