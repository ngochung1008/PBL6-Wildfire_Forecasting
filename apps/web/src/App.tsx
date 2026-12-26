import React, { Suspense, lazy, useCallback, useEffect, useRef, useState } from 'react'
import { Header } from './components/Header'
import { CircleHelp, Menu, MessageCircle } from 'lucide-react'
import { Sidebar, TAB_SUBTITLES, isAdminTab, tabLabel } from './components/Sidebar'
import { PAGE_GUIDES, PageGuideDrawer } from './v4/guide'
import { AccountDialog, AccountMenu, AdminGate, AdminUsersPage } from './v4/account'
import { BookmarksOff, BookmarksPage } from './v4/bookmarks'
import { useAuth } from './v4/session'
import { SkeletonRows } from './v4/ui'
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
const SIDEBAR_STORAGE_KEY = 'vnfire_sidebar_collapsed'
const CHOICE_STORAGE_KEY = 'vnfire_model_choice'
/** Trang luôn dùng v5.0: nhắc một dòng khi người dùng đang chọn Lựa chọn 1 (shared2) ở bộ chuyển đổi. */
const V50_ONLY_TABS: TabId[] = ['v4-overview', 'v4-provinces', 'v4-hotspots', 'v4-evaluation', 'v4-evalmap', 'v4-kiemlam', 'v4-verify', 'v4-hindcast', 'v4-lookup', 'v4-limits', 'multi-verify']

export default function App() {
  const [activeTab, setActiveTab] = useState<TabId>('v4-overview')
  const { ready, gate, isAdmin, bookmarksOn } = useAuth()
  // Backend mới là nơi chặn thật; ở đây chỉ để hiện form đăng nhập thay vì một trang đầy lỗi 401.
  const adminTab = isAdminTab(activeTab)
  const allowed = !adminTab || isAdmin || (gate === 'off' && activeTab !== 'admin-users')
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
  const isV3View = ['tactical-map', 'topk-watchlist', 'metrics', 'real-fires'].includes(activeTab)
  const isV4 = !isV3View && activeTab !== 'glossary'
  const showV3 = isV3View && allowed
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

  // Dữ liệu v3 nằm trong khu Admin: chỉ tải khi mở một trang v3, một lần.
  const v3Started = useRef(false)
  useEffect(() => {
    if (!showV3 || v3Started.current) return
    v3Started.current = true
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
  }, [showV3, loadForecast])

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
    setActiveTab('tactical-map')
  }, [])

  const latest = v4Status?.latest
  const freshness = latest
    ? [
        `Bản tin as-of ${latest.as_of} · phát ${latest.issued_at_vn?.slice(5, 16).replace('T', ' ') ?? '—'}`,
        `ERA5 đến ${latest.data?.era5_last_day ?? '—'}`,
        `VIIRS đến ${latest.data?.firms_nrt_last_day ?? '—'}`,
      ]
    : ['Chưa kết nối API']

  // Nhãn cho biết số liệu trên trang là của mô hình nào; trang có bộ chuyển đổi riêng thì tự ghi.
  const forecastModel = activeTab === 'v4-forecast' ? liveModel(choice, models) : 'v50'
  const noModel = ['v4-compare', 'v4-shared2', 'admin-users', 'bookmarks', 'glossary', 'smoke-verify'].includes(activeTab)
  const modelName = isV3View ? 'v3 (lưu trữ)' : forecastModel !== 'v50' ? MODEL_SHORT[forecastModel] : v4Status?.model_release ?? 'v5.0'

  const v50Note = V50_ONLY_TABS.includes(activeTab) && (choice === 'v5U' || choice === 'X5s')

  return (
    <div className="flex h-[100dvh] overflow-hidden bg-[#F6F7F9] text-[#1F2937]">
      <Sidebar
        activeTab={activeTab}
        onSelectTab={setActiveTab}
        onOpenChat={() => setChat('open')}
        bookmarksOn={bookmarksOn}
        locked={gate === 'required' && !isAdmin}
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
              </h1>
              <p className="hidden text-[11.5px] leading-[1.3] text-[#6B7280] sm:line-clamp-2" title={PAGE_GUIDES[activeTab]?.purpose}>
                <span className="font-semibold text-[#0B3D2E]">Mục đích: </span>
                {PAGE_GUIDES[activeTab]?.purpose ?? TAB_SUBTITLES[activeTab] ?? ''}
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
            {!noModel && (
              <span className={`hidden whitespace-nowrap rounded-xl px-2.5 py-1.5 text-xs font-semibold xl:inline ${isV3View ? 'bg-[#4B5563] text-white' : 'bg-[#ECF5F1] text-[#0B3D2E]'}`} title="Mô hình tạo ra số liệu trên trang này">
                Mô hình {modelName}
              </span>
            )}
            <AccountMenu onOpenBookmarks={() => setActiveTab('bookmarks')} />
          </div>
        </div>
        <PageGuideDrawer tab={activeTab} title={tabLabel(activeTab)} open={guideOpen} onClose={closeGuide} />
        {chat !== 'never' && (
          <ChatBoundary>
            <Suspense fallback={null}>
              <ChatDrawer open={chat === 'open'} onClose={closeChat} v50Note={choice === 'v5U' || choice === 'X5s'} />
            </Suspense>
          </ChatBoundary>
        )}
        {showV3 && (
          <Header
            controlsOnly
            activeTab={activeTab}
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
          {error && showV3 && (
            <div className="mb-5 rounded-xl border border-red-200 bg-red-50 px-4 py-3 text-sm font-medium text-[#DC2626]">
              Lỗi kết nối máy chủ: {error}
            </div>
          )}

          {!allowed ? (
            ready ? <AdminGate key={activeTab} page={tabLabel(activeTab)} onBack={() => setActiveTab('v4-overview')} /> : <SkeletonRows />
          ) : (
            <>
              {activeTab === 'bookmarks' && (bookmarksOn ? <BookmarksPage /> : ready ? <BookmarksOff onGo={setActiveTab} /> : <SkeletonRows />)}
              {activeTab === 'admin-users' && <AdminUsersPage />}
              {activeTab === 'v4-overview' && <OverviewPage status={v4Status} onGo={(id) => setActiveTab(id as TabId)} />}
              {activeTab === 'v4-forecast' && <ForecastWithSwitcher status={v4Status} choice={choice} onChoice={pickModel} models={models} onOpenArchive={() => setActiveTab('v4-compare')} />}
              {activeTab === 'v4-compare' && <CompareMapPage choice={choice} onChoice={pickModel} models={models} modelsErr={modelsErr} onGoTables={() => setActiveTab('v4-shared2')} />}
              {activeTab === 'v4-shared2' && <Shared2Page />}
              {activeTab === 'v4-hotspots' && <HotspotsPage />}
              {activeTab === 'v4-provinces' && <ProvincesPage />}
              {activeTab === 'v4-kiemlam' && <KiemLamPage />}
              {activeTab === 'v4-verify' && <VerifyPage />}
              {activeTab === 'v4-hindcast' && <HindcastPage />}
              {activeTab === 'v4-lookup' && <LookupPage />}
              {activeTab === 'v4-evaluation' && <EvaluationPage />}
              {activeTab === 'v4-evalmap' && <EvalMapPage />}
              {activeTab === 'v4-limits' && <LimitsPage onGo={(id) => setActiveTab(id as TabId)} />}
              {activeTab === 'tactical-map' && (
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
              {activeTab === 'multi-verify' && <MultiSourceVerifyTab />}

              {activeTab === 'real-fires' && <RealFireBacktestTab onJumpToMap={handleJumpToMap} />}

              {activeTab === 'metrics' && <MetricsBenchmarkTab />}

              {activeTab === 'glossary' && <GlossaryTab />}
            </>
          )}
        </main>
      </div>
      <AccountDialog />
    </div>
  )
}
