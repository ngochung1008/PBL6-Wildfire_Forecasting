import React, { Suspense, lazy, useCallback, useEffect, useState } from 'react'
import { Header } from './components/Header'
import { CircleHelp, Menu, MessageCircle } from 'lucide-react'
import { Sidebar, TAB_SUBTITLES, V3_EQUIVALENT, VERSION_INFO, tabLabel, versionLabel, type ModelVersion } from './components/Sidebar'
import { PAGE_GUIDES, PageGuideDrawer } from './v4/guide'
import { api } from './lib/api'
import { apiV4, type ModelKey, type ModelsResponse, type V4StatusResponse } from './lib/apiV4'
import { HotspotsPage, OverviewPage, ProvincesPage } from './v4/pagesMain'
import { HindcastPage, KiemLamPage, LimitsPage, VerifyPage } from './v4/pagesEval'
import { LookupPage } from './v4/pagesLookup'
import { EvalMapPage, EvaluationPage } from './v4/pagesEvaluation'
import { CompareMapPage, ForecastWithSwitcher, Shared2Page, liveModel } from './v4/pagesShared2'
import { MODEL_SHORT } from './v4/modelSwitch'
import { GlossaryTab } from './tabs/GlossaryTab'
import { MetricsBenchmarkTab } from './tabs/MetricsBenchmarkTab'
import { RealFireBacktestTab } from './tabs/RealFireBacktestTab'
import { SmokeVerifyTab } from './tabs/SmokeVerifyTab'
import { MultiSourceVerifyTab } from './tabs/MultiSourceVerifyTab'
import { TacticalMapTab } from './tabs/TacticalMapTab'
import { TopKWatchlistTab } from './tabs/TopKWatchlistTab'
import type {
  DailyForecastResponse,
  ForecastHorizon,
  SystemHealthResponse,
  TabId,
} from './types/api'

// Ngăn hỏi đáp tải riêng khi mở lần đầu; hỏng thì chỉ mất ngăn này, các trang chính không bị ảnh hưởng.
const ChatDrawer = lazy(() => import('./v4/chat'))
class ChatBoundary extends React.Component<{ children: React.ReactNode }, { failed: boolean }> {
  state = { failed: false }
  static getDerivedStateFromError() {
    return { failed: true }
  }
  render() {
    if (!this.state.failed) return this.props.children
    return (
      <div role="alert" className="fixed bottom-4 right-4 z-[1000] rounded-xl bg-[#1F2937] px-3.5 py-2.5 text-[12.5px] text-white shadow-xl">
        Không mở được ngăn hỏi đáp. Bạn tải lại trang để thử lại nhé.
      </div>
    )
  }
}

const WATCHLIST_STORAGE_KEY = 'vnf_fireguard_watchlist_010_v1'
const VERSION_STORAGE_KEY = 'vnfire_model_version'
const SIDEBAR_STORAGE_KEY = 'vnfire_sidebar_collapsed'
const CHOICE_STORAGE_KEY = 'vnfire_model_choice'
/** Trang luôn dùng v5.0: nhắc một dòng khi người dùng đang chọn Lựa chọn 1 (shared2) ở bộ chuyển đổi. */
const V50_ONLY_TABS: TabId[] = ['v4-overview', 'v4-provinces', 'v4-hotspots', 'v4-evaluation', 'v4-evalmap', 'v4-kiemlam', 'v4-verify', 'v4-hindcast', 'v4-lookup', 'v4-limits', 'multi-verify']

export default function App() {
  const [activeTab, setActiveTab] = useState<TabId>('v4-overview')
  const [version, setVersion] = useState<ModelVersion>(() => (localStorage.getItem(VERSION_STORAGE_KEY) === 'v3' ? 'v3' : 'v4'))
  useEffect(() => {
    try {
      localStorage.setItem(VERSION_STORAGE_KEY, version)
    } catch {
      // ignore
    }
  }, [version])
  // Bộ chuyển đổi mô hình: null = người dùng chưa chọn; khung 79 ngày khi đó mặc định Lựa chọn 1 (v5U).
  const [choice, setChoice] = useState<ModelKey | null>(() => {
    const c = localStorage.getItem(CHOICE_STORAGE_KEY)
    return c === 'v5U' || c === 'X5s' || c === 'v50' ? c : null
  })
  const pickModel = useCallback((m: ModelKey) => {
    setChoice(m)
    try {
      localStorage.setItem(CHOICE_STORAGE_KEY, m)
    } catch {
      // ignore
    }
  }, [])
  const [models, setModels] = useState<ModelsResponse | null>(null)
  const [modelsErr, setModelsErr] = useState<string | null>(null)
  const v3Tab = V3_EQUIVALENT[activeTab]
  // Trang đang hiển thị: chọn v3 ở trang có bản v3 cùng chức năng thì hiện trang v3 đó.
  const shownTab: TabId = version === 'v3' && v3Tab ? v3Tab : activeTab
  const [v4Status, setV4Status] = useState<V4StatusResponse | null>(null)
  const [guideOpen, setGuideOpen] = useState(false)
  const [chat, setChat] = useState<'never' | 'open' | 'closed'>('never')
  const closeChat = useCallback(() => setChat('closed'), [])
  const [navCollapsed, setNavCollapsed] = useState<boolean>(() => localStorage.getItem(SIDEBAR_STORAGE_KEY) === '1')
  const [navOpenMobile, setNavOpenMobile] = useState(false)
  useEffect(() => {
    try {
      localStorage.setItem(SIDEBAR_STORAGE_KEY, navCollapsed ? '1' : '0')
    } catch {
      // ignore
    }
  }, [navCollapsed])
  const closeGuide = useCallback(() => setGuideOpen(false), [])
  // Trang v4, trang xác minh và tra cứu: khung cố định một màn hình. Trang v3 giữ bố cục cũ (có cuộn, có bộ chọn ngày).
  const isV3View = ['tactical-map', 'topk-watchlist', 'metrics', 'real-fires'].includes(shownTab)
  const isV4 = !isV3View && shownTab !== 'glossary'
  const [health, setHealth] = useState<SystemHealthResponse | null>(null)
  const [forecast, setForecast] = useState<DailyForecastResponse | null>(null)
  const [selectedDate, setSelectedDate] = useState<string>('2026-11-13')
  const [historicalDate, setHistoricalDate] = useState<string>('2026-11-13')
  const [isLiveMode, setIsLiveMode] = useState<boolean>(false)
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

  const loadForecast = useCallback(async (dateStr?: string, live = false) => {
    setLoading(true)
    setError(null)
    try {
      const daily = await api.getDailyForecast(live ? undefined : dateStr, live)
      setForecast(daily)
      setSelectedDate(daily.issue_date)
      if (!live) {
        setHistoricalDate(daily.issue_date)
      }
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
    apiV4.status().then(setV4Status).catch(() => setV4Status(null))
    apiV4.models().then(setModels).catch((e) => setModelsErr(e instanceof Error ? e.message : 'Không đọc được dữ liệu mô hình'))
  }, [])

  useEffect(() => {
    api
      .getSystemHealth()
      .then((h) => {
        setHealth(h)
        const latest = h.dataset_max_date || '2026-11-13'
        setSelectedDate(latest)
        setHistoricalDate(latest)
        void loadForecast(latest, false)
      })
      .catch(() => {
        void loadForecast(undefined, false)
      })
  }, [loadForecast])

  const handleDateChange = (newDate: string) => {
    setIsLiveMode(false)
    setSelectedDate(newDate)
    setHistoricalDate(newDate)
    void loadForecast(newDate, false)
  }

  const handleLiveModeChange = (nextLive: boolean) => {
    if (nextLive === isLiveMode) return
    setIsLiveMode(nextLive)
    if (nextLive) {
      void loadForecast(undefined, true)
    } else {
      void loadForecast(historicalDate, false)
    }
  }

  const handleJumpToMap = useCallback((gridId: string) => {
    setSelectedGridId(gridId)
    setVersion('v3')
    setActiveTab('v4-forecast')
  }, [])

  const latest = v4Status?.latest
  const freshness = latest
    ? [
        `Bản tin as-of ${latest.as_of} · phát ${latest.issued_at_vn?.slice(5, 16).replace('T', ' ') ?? '—'}`,
        `ERA5 đến ${latest.data?.era5_last_day ?? '—'}`,
        `VIIRS đến ${latest.data?.firms_nrt_last_day ?? '—'}`,
      ]
    : ['Chưa kết nối API']

  // Trang có bộ chuyển đổi riêng thì không lặp thêm công tắc phiên bản ở đầu trang.
  const hasOwnSwitch = activeTab === 'v4-compare' || activeTab === 'v4-shared2'
  const forecastModel = activeTab === 'v4-forecast' ? liveModel(choice, models) : 'v50'
  const versionSwitch = !hasOwnSwitch && (
    <div className="flex items-center gap-2">
      <span className="hidden text-[10.5px] font-bold uppercase tracking-[0.12em] text-[#9CA3AF] lg:inline">Mô hình</span>
      <div className="inline-flex rounded-xl border border-[#E5E7EB] bg-[#F3F4F6] p-0.5">
        {(['v4', 'v3'] as ModelVersion[]).map((v) => {
          const disabled = v === 'v3' && !v3Tab
          const on = (disabled ? 'v4' : version) === v
          return (
            <button
              key={v}
              type="button"
              disabled={disabled}
              onClick={() => setVersion(v)}
              title={disabled ? 'Trang này không có bản lưu trữ của mô hình v3' : VERSION_INFO[v].desc}
              className={`rounded-lg px-2.5 py-1 text-xs font-bold transition-all disabled:cursor-not-allowed disabled:opacity-35 sm:px-3 ${
                on ? (v === 'v4' ? 'bg-[#0B3D2E] text-white shadow-sm' : 'bg-[#4B5563] text-white shadow-sm') : 'text-[#4B5563] hover:bg-white'
              }`}
            >
              {v === 'v4' && forecastModel !== 'v50' ? MODEL_SHORT[forecastModel] : versionLabel(v, v4Status?.model_release)}
              {v === 'v4' && <span className={`ml-1 hidden font-medium sm:inline ${on ? 'text-white/75' : 'text-[#9CA3AF]'}`}>hiện hành</span>}
              {v === 'v3' && <span className={`ml-1 hidden font-medium sm:inline ${on ? 'text-white/75' : 'text-[#9CA3AF]'}`}>lưu trữ</span>}
            </button>
          )
        })}
      </div>
    </div>
  )

  const v50Note = V50_ONLY_TABS.includes(shownTab) && (choice === 'v5U' || choice === 'X5s')

  return (
    <div className="flex h-[100dvh] overflow-hidden bg-[#F6F7F9] text-[#1F2937]">
      <Sidebar
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        version={v3Tab ? version : 'v4'}
        release={v4Status?.model_release}
        collapsed={navCollapsed}
        onToggleCollapsed={() => setNavCollapsed((c) => !c)}
        mobileOpen={navOpenMobile}
        onCloseMobile={() => setNavOpenMobile(false)}
      />

      <div className="flex min-w-0 flex-1 flex-col">
        <div className="flex h-16 shrink-0 items-center justify-between gap-3 border-b border-[#EEF0F3] bg-white px-3 sm:px-5">
          <div className="flex min-w-0 items-center gap-2">
            <button
              type="button"
              onClick={() => setNavOpenMobile(true)}
              className="-ml-1 rounded-lg p-1.5 text-[#4B5563] hover:bg-[#F3F4F6] md:hidden"
              aria-label="Mở menu"
            >
              <Menu className="h-5 w-5" />
            </button>
            <div className="min-w-0">
              <h1 className="flex items-center gap-2 truncate text-[18px] font-extrabold tracking-tight text-[#1F2937]">
                {tabLabel(activeTab)}
                {/* Màn rộng: nhắc ngay cạnh tiêu đề để không lấy chiều cao của trang; màn hẹp dùng dải bên dưới */}
                {v50Note && (
                  <span className="hidden items-center gap-1.5 rounded-md bg-[#FEF3C7] px-2 py-0.5 text-[11px] font-semibold tracking-normal text-[#78350F] lg:inline-flex" title={`Bạn đang chọn shared2 (${choice}), nhưng số liệu ở trang này là của v5.0.`}>
                    Số liệu của v5.0, không phải shared2
                    <button type="button" className="underline underline-offset-2" onClick={() => setActiveTab('v4-compare')}>Mở bản đồ shared2</button>
                  </span>
                )}
                {isV3View && (
                  <span className="rounded-md bg-[#F3F4F6] px-1.5 py-0.5 text-[10px] font-bold text-[#4B5563] ring-1 ring-[#E5E7EB]">
                    v3 · {tabLabel(shownTab)}
                  </span>
                )}
              </h1>
              <p className="hidden text-[11.5px] leading-[1.3] text-[#6B7280] sm:line-clamp-2" title={PAGE_GUIDES[shownTab]?.purpose}>
                <span className="font-semibold text-[#0B3D2E]">Mục đích: </span>
                {PAGE_GUIDES[shownTab]?.purpose ?? TAB_SUBTITLES[shownTab] ?? ''}
              </p>
            </div>
          </div>
          <div className="flex shrink-0 items-center gap-2 sm:gap-3">
            {!isV3View && (
              <div className="hidden items-center gap-1.5 text-[10px] text-[#6B7280] 2xl:flex">
                {freshness.map((f) => (
                  <span key={f} className="rounded-full border border-[#EEF0F3] bg-[#F6F7F9] px-2 py-0.5">{f}</span>
                ))}
              </div>
            )}
            <button
              type="button"
              onClick={() => setChat((c) => (c === 'open' ? 'closed' : 'open'))}
              aria-expanded={chat === 'open'}
              className="inline-flex items-center gap-1.5 whitespace-nowrap rounded-xl bg-[#C2410C] px-2.5 py-1.5 text-xs font-bold text-white shadow-sm hover:bg-[#9A3412]"
              title="Hỏi về nguy cơ cháy, vụ cháy đã ghi nhận, độ chính xác của mô hình"
            >
              <MessageCircle className="h-4 w-4" />
              <span className="hidden sm:inline">Hỏi đáp</span>
            </button>
            <button
              type="button"
              onClick={() => setGuideOpen(true)}
              className="inline-flex items-center gap-1.5 rounded-xl border border-[#E5E7EB] bg-white px-2.5 py-1.5 text-xs font-semibold text-[#1F2937] shadow-sm hover:bg-[#F6F7F9]"
              title="Giải thích trang này: mục đích, từng khu vực, cách đọc màu, lưu ý"
            >
              <CircleHelp className="h-4 w-4 text-[#FF6B35]" />
              <span className="hidden lg:inline">Trang này để làm gì?</span>
            </button>
            {versionSwitch}
          </div>
        </div>
        <PageGuideDrawer tab={shownTab} title={tabLabel(shownTab) || tabLabel(activeTab)} open={guideOpen} onClose={closeGuide} />
        {chat !== 'never' && (
          <ChatBoundary>
            <Suspense fallback={null}>
              <ChatDrawer open={chat === 'open'} onClose={closeChat} v50Note={choice === 'v5U' || choice === 'X5s'} />
            </Suspense>
          </ChatBoundary>
        )}
        {isV3View && (
          <Header
            controlsOnly
            activeTab={shownTab}
            selectedDate={selectedDate}
            minDate={health?.dataset_min_date ?? '2023-01-01'}
            maxDate={health?.dataset_max_date ?? '2026-11-13'}
            onDateChange={handleDateChange}
            isLiveMode={isLiveMode}
            onLiveModeChange={handleLiveModeChange}
            lastUpdatedUtc={forecast?.last_updated_utc}
            horizon={horizon}
            onHorizonChange={setHorizon}
            loading={loading}
            onRefresh={() => void loadForecast(selectedDate, isLiveMode)}
          />
        )}

        {v50Note && (
          <div className="flex shrink-0 lg:hidden flex-wrap items-center gap-x-2 border-b border-[#FCD34D] bg-[#FFFBEB] px-4 py-1 text-[12px] leading-snug text-[#78350F]">
            <span>Bạn đang chọn shared2 ({choice}), nhưng số liệu ở trang này là của <b>v5.0</b>.</span>
            <button type="button" className="font-semibold underline underline-offset-2" onClick={() => setActiveTab('v4-compare')}>Mở bản đồ shared2</button>
          </div>
        )}

        <main className={`min-h-0 flex-1 p-2.5 sm:p-3 ${isV4 ? 'overflow-auto lg:overflow-hidden' : 'overflow-auto'}`}>
          {error && !isV4 && (
            <div className="mb-5 rounded-xl border border-red-200 bg-red-50 px-4 py-3 text-sm font-medium text-[#DC2626]">
              Lỗi kết nối máy chủ: {error}
            </div>
          )}

          {shownTab === 'v4-overview' && <OverviewPage status={v4Status} onGo={(id) => setActiveTab(id as TabId)} />}
          {shownTab === 'v4-forecast' && <ForecastWithSwitcher status={v4Status} choice={choice} onChoice={pickModel} models={models} onOpenArchive={() => setActiveTab('v4-compare')} />}
          {shownTab === 'v4-compare' && <CompareMapPage choice={choice} onChoice={pickModel} models={models} modelsErr={modelsErr} onGoTables={() => setActiveTab('v4-shared2')} />}
          {shownTab === 'v4-shared2' && <Shared2Page />}
          {shownTab === 'v4-hotspots' && <HotspotsPage />}
          {shownTab === 'v4-provinces' && <ProvincesPage />}
          {shownTab === 'v4-kiemlam' && <KiemLamPage />}
          {shownTab === 'v4-verify' && <VerifyPage />}
          {shownTab === 'v4-hindcast' && <HindcastPage />}
          {shownTab === 'v4-lookup' && <LookupPage />}
          {shownTab === 'v4-evaluation' && <EvaluationPage />}
          {shownTab === 'v4-evalmap' && <EvalMapPage />}
          {shownTab === 'v4-limits' && <LimitsPage onGo={(id) => setActiveTab(id as TabId)} />}
          {shownTab === 'tactical-map' && (
            <TacticalMapTab
              cells={forecast?.cells ?? []}
              issueDate={forecast?.issue_date ?? selectedDate}
              isLiveMode={isLiveMode}
              lastUpdatedUtc={forecast?.last_updated_utc}
              horizon={horizon}
              selectedGridId={selectedGridId}
              onSelectGridId={setSelectedGridId}
              watchlist={watchlist}
              onToggleWatchlist={toggleWatchlist}
              loading={loading}
            />
          )}

          {shownTab === 'topk-watchlist' && (
            <TopKWatchlistTab
              cells={forecast?.cells ?? []}
              issueDate={forecast?.issue_date ?? selectedDate}
              horizon={horizon}
              watchlist={watchlist}
              onToggleWatchlist={toggleWatchlist}
              onJumpToMap={handleJumpToMap}
            />
          )}

          {shownTab === 'smoke-verify' && <SmokeVerifyTab />}
          {shownTab === 'multi-verify' && <MultiSourceVerifyTab />}

          {shownTab === 'real-fires' && <RealFireBacktestTab onJumpToMap={handleJumpToMap} />}

          {shownTab === 'metrics' && <MetricsBenchmarkTab />}

          {shownTab === 'glossary' && <GlossaryTab />}
        </main>
      </div>
    </div>
  )
}
