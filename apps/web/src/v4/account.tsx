// Đăng nhập, đăng ký, khu vực tài khoản trên thanh đầu trang, cổng vào khu Kiểm định & Quản trị, và trang quản trị tài khoản.
import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { ChevronDown, Lock, LogIn, LogOut, ShieldCheck, UserRound, X } from 'lucide-react'
import { accountApi, type AdminUser, type AdminUsers } from '../lib/account'
import { useAuth } from './session'
import { Card, Kpi, LoadState, SkeletonRows, num, useFitRows, usePager } from './ui'

const field = 'w-full rounded-lg border border-[#D1D5DB] bg-white px-3 py-2 text-[13px] text-[#1F2937] outline-none focus:border-[#0B3D2E] focus:ring-2 focus:ring-[#0B3D2E]/15'
const primary = 'inline-flex items-center justify-center gap-1.5 rounded-xl bg-[#0B3D2E] px-3 py-2 text-[13px] font-semibold text-white hover:bg-[#0F5640] disabled:opacity-50'
const plain = 'inline-flex items-center justify-center gap-1.5 rounded-xl border border-[#E5E7EB] bg-white px-3 py-1.5 text-xs font-semibold text-[#1F2937] hover:bg-[#F6F7F9]'
export const roleLabel = (role: string) => (role === 'admin' ? 'Admin' : 'Người dùng')

function AccountForm({ mode, adminOnly = false, onDone }: { mode: 'login' | 'register'; adminOnly?: boolean; onDone?: () => void }) {
  const { login, register } = useAuth()
  const [name, setName] = useState('')
  const [pass, setPass] = useState('')
  const [again, setAgain] = useState('')
  const [err, setErr] = useState<string | null>(null)
  const [busy, setBusy] = useState(false)
  const submit = async (e: React.FormEvent) => {
    e.preventDefault()
    if (mode === 'register' && pass !== again) return setErr('Hai lần nhập mật khẩu chưa giống nhau.')
    setBusy(true)
    setErr(null)
    try {
      await (mode === 'login' ? login : register)(name.trim(), pass)
      onDone?.()
    } catch (x) {
      setErr((x as Error).message)
      setBusy(false)
    }
  }
  return (
    <form onSubmit={submit} className="flex flex-col gap-2.5">
      <label className="text-xs font-semibold text-[#374151]">
        {adminOnly ? 'Tên đăng nhập Admin' : 'Tên đăng nhập'}
        <input className={`mt-1 font-normal ${field}`} name="username" autoComplete="username" autoFocus required value={name} onChange={(e) => setName(e.target.value)} />
      </label>
      <label className="text-xs font-semibold text-[#374151]">
        Mật khẩu
        <input className={`mt-1 font-normal ${field}`} name="password" type="password" autoComplete={mode === 'login' ? 'current-password' : 'new-password'} required value={pass} onChange={(e) => setPass(e.target.value)} />
      </label>
      {mode === 'register' && (
        <>
          <label className="text-xs font-semibold text-[#374151]">
            Nhập lại mật khẩu
            <input className={`mt-1 font-normal ${field}`} name="password2" type="password" autoComplete="new-password" required value={again} onChange={(e) => setAgain(e.target.value)} />
          </label>
          <p className="text-[11.5px] leading-snug text-[#4B5563]">Mật khẩu từ 8 ký tự. Web chưa có chức năng lấy lại mật khẩu, bạn nhớ lưu lại.</p>
        </>
      )}
      {err && <div role="alert" className="rounded-lg bg-[#FEF2F2] px-2.5 py-1.5 text-xs text-[#B91C1C]">{err}</div>}
      <button type="submit" className={primary} disabled={busy}>{busy ? 'Đang gửi…' : mode === 'login' ? 'Đăng nhập' : 'Tạo tài khoản'}</button>
    </form>
  )
}

export function AccountDialog() {
  const { dialog, openDialog } = useAuth()
  const close = useCallback(() => openDialog(null), [openDialog])
  useEffect(() => {
    if (!dialog) return
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && close()
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [dialog, close])
  if (!dialog) return null
  const login = dialog === 'login'
  return (
    <div className="fixed inset-0 z-[1500] flex items-center justify-center bg-[#1F2937]/40 p-4" onMouseDown={(e) => e.target === e.currentTarget && close()}>
      <div role="dialog" aria-modal="true" aria-label={login ? 'Đăng nhập' : 'Đăng ký'} className="w-[360px] max-w-full rounded-2xl bg-white p-5 shadow-2xl">
        <div className="mb-3 flex items-start justify-between">
          <div>
            <h2 className="text-[17px] font-extrabold text-[#0B3D2E]">{login ? 'Đăng nhập' : 'Đăng ký tài khoản'}</h2>
            <p className="text-xs text-[#4B5563]">Dùng để lưu điểm quan tâm theo tài khoản. Xem dự báo thì không cần đăng nhập.</p>
          </div>
          <button type="button" onClick={close} aria-label="Đóng" className="rounded-lg p-1 text-[#6B7280] hover:bg-[#F3F4F6]"><X className="h-4 w-4" /></button>
        </div>
        <AccountForm key={dialog} mode={dialog} onDone={close} />
        <p className="mt-3 text-center text-xs text-[#4B5563]">
          {login ? 'Chưa có tài khoản?' : 'Đã có tài khoản?'}{' '}
          <button type="button" className="font-semibold text-[#0B3D2E] underline underline-offset-2" onClick={() => openDialog(login ? 'register' : 'login')}>{login ? 'Đăng ký' : 'Đăng nhập'}</button>
        </p>
      </div>
    </div>
  )
}

/** Góc phải thanh đầu trang: Đăng nhập, hoặc tên + vai trò + Đăng xuất. */
export function AccountMenu({ onOpenBookmarks }: { onOpenBookmarks: () => void }) {
  const { ready, user, logout, openDialog } = useAuth()
  const [open, setOpen] = useState(false)
  const [err, setErr] = useState<string | null>(null)
  const box = useRef<HTMLDivElement | null>(null)
  useEffect(() => {
    if (!open) return
    const away = (e: MouseEvent) => !box.current?.contains(e.target as Node) && setOpen(false)
    const key = (e: KeyboardEvent) => e.key === 'Escape' && setOpen(false)
    document.addEventListener('mousedown', away)
    document.addEventListener('keydown', key)
    return () => {
      document.removeEventListener('mousedown', away)
      document.removeEventListener('keydown', key)
    }
  }, [open])
  if (!ready) return <span className="h-8 w-24" aria-hidden />
  if (!user) {
    return (
      <div className="flex items-center gap-1.5">
        <button type="button" onClick={() => openDialog('login')} className={`whitespace-nowrap ${plain}`}><LogIn className="h-4 w-4 text-[#0B3D2E]" /><span className="hidden sm:inline">Đăng nhập</span></button>
        <button type="button" onClick={() => openDialog('register')} className="hidden whitespace-nowrap rounded-xl px-1.5 py-1.5 text-xs font-semibold text-[#0B3D2E] hover:underline md:inline">Đăng ký</button>
      </div>
    )
  }
  return (
    <div ref={box} className="relative">
      <button type="button" onClick={() => setOpen(!open)} aria-expanded={open} aria-haspopup="menu" className={plain} data-testid="account-menu">
        {user.role === 'admin' ? <ShieldCheck className="h-4 w-4 text-[#0B3D2E]" /> : <UserRound className="h-4 w-4 text-[#0B3D2E]" />}
        <span className="hidden max-w-[110px] truncate sm:inline">{user.username}</span>
        <span className="hidden rounded-md bg-[#ECF5F1] px-1.5 text-[10.5px] font-bold leading-4 text-[#0B3D2E] sm:inline">{roleLabel(user.role)}</span>
        <ChevronDown className="h-3.5 w-3.5 text-[#6B7280]" />
      </button>
      {open && (
        <div role="menu" className="absolute right-0 top-full z-[1200] mt-1.5 w-52 rounded-xl border border-[#E5E7EB] bg-white p-1.5 text-[13px] shadow-xl">
          <div className="truncate px-2.5 py-1 text-xs text-[#4B5563]">{user.username} · {roleLabel(user.role)}</div>
          <button type="button" role="menuitem" className="flex w-full items-center gap-2 rounded-lg px-2.5 py-1.5 text-left hover:bg-[#F6F7F9]" onClick={() => { setOpen(false); onOpenBookmarks() }}>Điểm quan tâm của tôi</button>
          <button type="button" role="menuitem" className="flex w-full items-center gap-2 rounded-lg px-2.5 py-1.5 text-left font-semibold text-[#B91C1C] hover:bg-[#FEF2F2]"
            onClick={() => logout().then(() => setOpen(false)).catch((e: Error) => setErr(e.message))}><LogOut className="h-4 w-4" /> Đăng xuất</button>
          {err && <div role="alert" className="px-2.5 py-1 text-xs text-[#B91C1C]">{err}</div>}
        </div>
      )}
    </div>
  )
}

/** Hiện thay cho trang bị khoá. Đăng nhập Admin xong thì trang đã bấm hiện ngay tại chỗ. */
export function AdminGate({ page, onBack }: { page: string; onBack: () => void }) {
  const { user } = useAuth()
  const [swap, setSwap] = useState(false)
  const blocked = user && !swap
  return (
    <div className="flex h-full items-center justify-center p-2">
      <div className="w-[400px] max-w-full rounded-2xl border border-[#EEF0F3] bg-white p-5 shadow-[0_10px_30px_-14px_rgba(17,24,39,0.25)]" data-testid="admin-gate">
        <div className="mb-3 flex items-start gap-3">
          <span className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-[#ECF5F1]"><Lock className="h-[18px] w-[18px] text-[#0B3D2E]" /></span>
          <div>
            <h2 className="text-[15px] font-extrabold leading-snug text-[#1F2937]">Khu vực Kiểm định &amp; Quản trị yêu cầu tài khoản Admin</h2>
            <p className="mt-0.5 text-xs leading-snug text-[#4B5563]">
              {blocked
                ? <>Lỗi 403: tài khoản <b>{user.username}</b> là tài khoản người dùng, chưa có quyền mở trang “{page}”.</>
                : <>Đăng nhập xong bạn vào thẳng trang “{page}”.</>}
            </p>
          </div>
        </div>
        {blocked ? <button type="button" className={`w-full ${primary}`} onClick={() => setSwap(true)}>Chuyển sang tài khoản Admin</button> : <AccountForm mode="login" adminOnly />}
        <button type="button" onClick={onBack} className="mt-2.5 w-full text-center text-xs font-semibold text-[#0B3D2E] underline underline-offset-2">Về Tổng quan hôm nay</button>
      </div>
    </div>
  )
}

const day = (iso: string) => {
  const d = new Date(/Z|[+-]\d\d:\d\d$/.test(iso) ? iso : `${iso}Z`)
  return Number.isNaN(d.getTime()) ? '—' : d.toLocaleString('vi-VN', { timeZone: 'Asia/Ho_Chi_Minh', day: '2-digit', month: '2-digit', year: 'numeric', hour: '2-digit', minute: '2-digit' })
}
const NO_USERS: AdminUser[] = []

export function AdminUsersPage() {
  const [data, setData] = useState<AdminUsers | null>(null)
  const [err, setErr] = useState<string | null>(null)
  const [q, setQ] = useState('')
  const [confirm, setConfirm] = useState<number | null>(null)
  const load = useCallback(() => accountApi.users().then((d) => { setData(d); setErr(null) }).catch((e: Error) => setErr(e.message)), [])
  useEffect(() => void load(), [load])
  const rows = useMemo(() => (data?.items ?? NO_USERS).filter((u) => `${u.username} ${u.email ?? ''} ${u.full_name}`.toLowerCase().includes(q.trim().toLowerCase())), [data, q])
  const [fit, per] = useFitRows(37, 64)
  const { view, bar } = usePager(rows, per)
  const toggle = async (u: AdminUser) => {
    if (u.is_active && confirm !== u.id) return setConfirm(u.id)
    setConfirm(null)
    try {
      await accountApi.setUserActive(u.id, !u.is_active)
      await load()
    } catch (e) {
      setErr((e as Error).message)
    }
  }
  return (
    <div className="flex h-full min-h-0 flex-col gap-2.5">
      <div className="grid shrink-0 grid-cols-2 gap-2.5 md:grid-cols-4">
        <Kpi label="Tổng số tài khoản" value={data ? num(data.total) : '—'} hint={data ? `Tối đa ${num(data.capacity)}` : undefined} />
        <Kpi label="Đang hoạt động" value={data ? num(data.active) : '—'} tone="green" />
        <Kpi label="Tài khoản Admin" value={data ? num(data.admins) : '—'} hint="Tạo từ cấu hình máy chủ" />
        <Kpi label="Điểm quan tâm đã lưu" value={data ? num(data.items.reduce((s, u) => s + u.bookmarks, 0)) : '—'} hint="Của mọi tài khoản" />
      </div>
      <Card className="flex-1" title="Danh sách tài khoản" bodyRef={fit}
        right={<input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Tìm tên hoặc email" aria-label="Tìm tài khoản" className="w-48 rounded-lg border border-[#E5E7EB] px-2.5 py-1 text-xs outline-none focus:border-[#0B3D2E]" />}>
        {err && <div role="alert" className="mb-1.5 rounded-lg bg-[#FEF2F2] px-2.5 py-1.5 text-xs text-[#B91C1C]">{err}</div>}
        {!data ? (err ? <LoadState err={err} /> : <SkeletonRows rows={6} />) : (
          <>
            <div className="overflow-x-auto">
              <table className="w-full min-w-[620px] text-left text-[12.5px]">
                <thead className="text-[11px] text-[#4B5563]"><tr className="border-b border-[#EEF0F3]">{['Tên đăng nhập', 'Email', 'Vai trò', 'Ngày tạo (giờ VN)', 'Điểm đã lưu', 'Trạng thái', ''].map((h) => <th key={h} className="px-1.5 py-1.5 font-semibold">{h}</th>)}</tr></thead>
                <tbody>
                  {view.map((u) => (
                    <tr key={u.id} className="h-[37px] border-b border-[#F3F4F6]">
                      <td className="max-w-[180px] truncate px-1.5 font-semibold">{u.username}</td>
                      <td className="max-w-[200px] truncate px-1.5 text-[#4B5563]">{u.email || 'Không khai'}</td>
                      <td className="px-1.5">{roleLabel(u.role)}</td>
                      <td className="px-1.5 font-mono-num text-[11.5px]">{day(u.created_at)}</td>
                      <td className="px-1.5 font-mono-num">{num(u.bookmarks)}</td>
                      <td className={`px-1.5 font-semibold ${u.is_active ? 'text-[#047857]' : 'text-[#B91C1C]'}`}>{u.is_active ? 'Hoạt động' : 'Đã khoá'}</td>
                      <td className="px-1.5 text-right">
                        {u.role !== 'admin' && (
                          <button type="button" onClick={() => void toggle(u)} onBlur={() => setConfirm(null)} className={`whitespace-nowrap rounded-lg border px-2 py-0.5 text-xs font-semibold ${confirm === u.id ? 'border-[#B91C1C] bg-[#B91C1C] text-white' : 'border-[#E5E7EB] hover:bg-[#F6F7F9]'}`}>
                            {!u.is_active ? 'Mở khoá' : confirm === u.id ? 'Bấm lần nữa để khoá' : 'Khoá'}
                          </button>
                        )}
                      </td>
                    </tr>
                  ))}
                  {!view.length && <tr><td colSpan={7} className="py-6 text-center text-xs text-[#4B5563]">Không có tài khoản nào khớp.</td></tr>}
                </tbody>
              </table>
            </div>
            {bar}
          </>
        )}
      </Card>
    </div>
  )
}
