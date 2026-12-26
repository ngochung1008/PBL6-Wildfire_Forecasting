// Phiên đăng nhập và điểm quan tâm, dùng chung cho mọi trang.
import React, { createContext, useCallback, useContext, useEffect, useMemo, useState } from 'react'
import { SESSION_LOST, accountApi, type AccountUser, type AppSettings, type Bookmark, type BookmarkInput, type SessionInfo } from '../lib/account'

// ═════════════════════════ PHIÊN ═════════════════════════
interface Auth {
  /** false = đang hỏi máy chủ lần đầu. */
  ready: boolean
  user: AccountUser | null
  gate: SessionInfo['admin_gate']
  /** Tính năng Điểm quan tâm đang bật. Chưa hỏi xong máy chủ thì coi như tắt, để không nháy lên rồi biến mất. */
  bookmarksOn: boolean
  isAdmin: boolean
  login: (username: string, password: string) => Promise<AccountUser>
  register: (username: string, password: string) => Promise<AccountUser>
  logout: () => Promise<void>
  changePassword: (current: string, next: string) => Promise<AccountUser>
  saveSettings: (patch: Partial<AppSettings>) => Promise<void>
  /** Hộp đăng nhập / đăng ký / đổi mật khẩu đang mở. */
  dialog: 'login' | 'register' | 'password' | null
  openDialog: (d: Auth['dialog']) => void
}

const AuthCtx = createContext<Auth | null>(null)
export function useAuth(): Auth {
  const c = useContext(AuthCtx)
  if (!c) throw new Error('useAuth cần nằm trong SessionProvider')
  return c
}

function AuthProvider({ children }: { children: React.ReactNode }) {
  // Chưa biết trạng thái cổng thì coi như đang khóa; backend mới là nơi quyết định thật.
  const [info, setInfo] = useState<SessionInfo | null>(null)
  const [ready, setReady] = useState(false)
  const [dialog, openDialog] = useState<Auth['dialog']>(null)
  const refresh = useCallback(() => accountApi.session().then(setInfo).catch(() => undefined).finally(() => setReady(true)), [])
  useEffect(() => {
    void refresh()
    const again = () => void refresh()
    window.addEventListener(SESSION_LOST, again)
    return () => window.removeEventListener(SESSION_LOST, again)
  }, [refresh])
  const enter = useCallback((user: AccountUser) => {
    setInfo((i) => ({ admin_gate: i?.admin_gate ?? 'required', bookmarks_enabled: i?.bookmarks_enabled ?? true, registration_enabled: i?.registration_enabled ?? true, user }))
    return user
  }, [])
  const value = useMemo<Auth>(() => {
    const user = info?.user ?? null
    return {
      ready, user, gate: info?.admin_gate ?? 'required', bookmarksOn: info ? info.bookmarks_enabled : ready, isAdmin: user?.role === 'admin', dialog, openDialog,
      login: (u, p) => accountApi.login(u, p).then(enter),
      register: (u, p) => accountApi.register(u, p).then(enter),
      changePassword: (a, b) => accountApi.changePassword(a, b).then(enter),
      saveSettings: async (patch) => {
        const s = await accountApi.updateSettings(patch)
        setInfo((i) => (i ? { ...i, ...s } : i))
      },
      logout: async () => {
        await accountApi.logout()
        setInfo((i) => (i ? { ...i, user: null } : i))
      },
    }
  }, [ready, info, dialog, enter])
  return <AuthCtx.Provider value={value}>{children}</AuthCtx.Provider>
}

// ═════════════════════════ ĐIỂM QUAN TÂM ═════════════════════════
const LOCAL_KEY = 'vnfire_bookmarks_v1'
const LOCAL_LIMIT = 100
export interface ImportResult { added: number; duplicates: number; over_limit: number }

const keyOf = (b: BookmarkInput) => `${b.lat.toFixed(4)}|${b.lon.toFixed(4)}|${b.label.trim().toLowerCase()}`

/** Chỉ nhận đúng các trường cần, trong khung Việt Nam; phần còn lại của file bị bỏ. */
function clean(x: unknown): BookmarkInput | null {
  const o = x as Partial<Record<keyof BookmarkInput, unknown>> | null
  const lat = Number(o?.lat), lon = Number(o?.lon)
  const label = typeof o?.label === 'string' ? o.label.trim().slice(0, 80) : ''
  if (!label || !(lat >= 5 && lat <= 24.5) || !(lon >= 101 && lon <= 118)) return null
  return { label, lat, lon, province: typeof o?.province === 'string' ? o.province.slice(0, 80) : null, note: typeof o?.note === 'string' ? o.note.slice(0, 500) : '' }
}

function readLocal(): Bookmark[] {
  try {
    const raw = JSON.parse(localStorage.getItem(LOCAL_KEY) ?? '[]') as unknown
    return (Array.isArray(raw) ? raw : []).flatMap((x, i) => {
      const b = clean(x)
      return b ? [{ ...b, id: String((x as Bookmark).id ?? `m${i}`), created_at: String((x as Bookmark).created_at ?? '') }] : []
    })
  } catch {
    return []
  }
}

/** Đọc file JSON đã xuất: một danh sách, hoặc { items: [...] }. */
export function parseBookmarkFile(text: string): { items: BookmarkInput[]; skipped: number } {
  let data: unknown
  try {
    data = JSON.parse(text)
  } catch {
    throw new Error('File này không phải JSON hợp lệ.')
  }
  const rows = Array.isArray(data) ? data : (data as { items?: unknown })?.items
  if (!Array.isArray(rows)) throw new Error('Không thấy danh sách điểm trong file này.')
  const items = rows.slice(0, 200).map(clean).filter((b): b is BookmarkInput => b !== null)
  return { items, skipped: rows.length - items.length }
}

interface Bookmarks {
  mode: 'local' | 'account'
  items: Bookmark[]
  loading: boolean
  err: string | null
  limit: number
  add: (b: BookmarkInput) => Promise<Bookmark>
  update: (id: string, patch: { label?: string; note?: string }) => Promise<void>
  remove: (id: string) => Promise<void>
  importItems: (items: BookmarkInput[]) => Promise<ImportResult>
  /** Số điểm còn nằm trên trình duyệt trong khi đã đăng nhập. */
  localCount: number
  importLocal: () => Promise<ImportResult>
  /** Điểm đang mở thông tin trên bản đồ. */
  active: { id: string } | null
  setActive: (id: string | null) => void
}

const MarksCtx = createContext<Bookmarks | null>(null)
export function useBookmarks(): Bookmarks {
  const c = useContext(MarksCtx)
  if (!c) throw new Error('useBookmarks cần nằm trong SessionProvider')
  return c
}

function BookmarksProvider({ children }: { children: React.ReactNode }) {
  const { user, bookmarksOn } = useAuth()
  const uid = user?.id ?? null
  const [local, setLocal] = useState<Bookmark[]>(readLocal)
  const [remote, setRemote] = useState<{ uid: number; items: Bookmark[]; limit: number } | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const [active, setActiveId] = useState<{ id: string } | null>(null)
  const saveLocal = useCallback((next: Bookmark[]) => {
    try {
      localStorage.setItem(LOCAL_KEY, JSON.stringify(next))
    } catch {
      throw new Error('Trình duyệt không cho lưu thêm. Bạn xóa bớt điểm hoặc đăng nhập để lưu theo tài khoản.')
    }
    setLocal(next)
  }, [])
  useEffect(() => {
    setErr(null)
    setActiveId(null)
    if (uid === null || !bookmarksOn) return setRemote(null)
    let alive = true
    accountApi.bookmarks().then((r) => alive && setRemote({ uid, ...r })).catch((e: Error) => alive && setErr(e.message))
    return () => {
      alive = false
    }
  }, [uid, bookmarksOn])
  // danh sách của tài khoản khác (vừa đổi tài khoản) không bao giờ được hiện
  const mine = remote && remote.uid === uid ? remote : null
  const value = useMemo<Bookmarks>(() => {
    const setItems = (f: (x: Bookmark[]) => Bookmark[]) => setRemote((r) => (r ? { ...r, items: f(r.items) } : r))
    const mergeLocal = (rows: BookmarkInput[]): ImportResult => {
      const seen = new Set(local.map(keyOf))
      const next = [...local]
      const out: ImportResult = { added: 0, duplicates: 0, over_limit: 0 }
      rows.forEach((b) => {
        if (seen.has(keyOf(b))) out.duplicates += 1
        else if (next.length >= LOCAL_LIMIT) out.over_limit += 1
        else {
          seen.add(keyOf(b))
          next.unshift({ ...b, id: `m${Date.now().toString(36)}${out.added}`, created_at: new Date().toISOString() })
          out.added += 1
        }
      })
      if (out.added) saveLocal(next)
      return out
    }
    const importRemote = async (rows: BookmarkInput[]): Promise<ImportResult> => {
      const r = await accountApi.importBookmarks(rows.map(({ label, lat, lon, province, note }) => ({ label, lat, lon, province, note })))
      setRemote({ uid: uid as number, items: r.items, limit: r.limit })
      return r
    }
    const common = { err, active, setActive: (id: string | null) => setActiveId(id ? { id } : null) }
    if (uid === null) {
      return {
        ...common, mode: 'local', items: local, loading: false, limit: LOCAL_LIMIT, localCount: 0,
        add: async (b) => {
          if (local.length >= LOCAL_LIMIT) throw new Error(`Trình duyệt lưu tối đa ${LOCAL_LIMIT} điểm. Bạn xóa bớt điểm cũ nhé.`)
          if (local.some((x) => keyOf(x) === keyOf(b))) throw new Error('Điểm này đã có trong danh sách của bạn.')
          const row = { ...b, id: `m${Date.now().toString(36)}`, created_at: new Date().toISOString() }
          saveLocal([row, ...local])
          return row
        },
        update: async (id, patch) => saveLocal(local.map((x) => (x.id === id ? { ...x, ...patch } : x))),
        remove: async (id) => saveLocal(local.filter((x) => x.id !== id)),
        importItems: async (rows) => mergeLocal(rows),
        importLocal: async () => ({ added: 0, duplicates: 0, over_limit: 0 }),
      }
    }
    return {
      ...common, mode: 'account', items: mine?.items ?? [], loading: !mine && !err, limit: mine?.limit ?? 100, localCount: local.length,
      add: async (b) => {
        const row = await accountApi.addBookmark(b)
        setItems((x) => [row, ...x])
        return row
      },
      update: async (id, patch) => {
        const row = await accountApi.updateBookmark(id, patch)
        setItems((x) => x.map((y) => (y.id === id ? row : y)))
      },
      remove: async (id) => {
        await accountApi.deleteBookmark(id)
        setItems((x) => x.filter((y) => y.id !== id))
      },
      importItems: importRemote,
      importLocal: async () => {
        const r = await importRemote(local)
        if (!r.over_limit) saveLocal([]) // đã nằm hết trong tài khoản; còn điểm chưa vừa thì giữ nguyên trên máy
        return r
      },
    }
  }, [uid, local, mine, err, active, saveLocal])
  return <MarksCtx.Provider value={value}>{children}</MarksCtx.Provider>
}

export function SessionProvider({ children }: { children: React.ReactNode }) {
  return (
    <AuthProvider>
      <BookmarksProvider>{children}</BookmarksProvider>
    </AuthProvider>
  )
}
