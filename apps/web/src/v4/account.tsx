// Đăng nhập, đăng ký, khu vực tài khoản trên thanh đầu trang, cổng vào khu Kiểm định & Quản trị, và trang quản trị tài khoản.
import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { ChevronDown, KeyRound, Lock, LogIn, LogOut, MapPin, Search, ShieldCheck, UserPlus, UserRound, X } from 'lucide-react'
import { accountApi, type AccountUser, type AdminUser, type AdminUsers, type AppSettings } from '../lib/account'
import { useAuth } from './session'
import { Card, HelpTip, Kpi, LoadState, SOFT_SHADOW, SkeletonRows, num, useFitRows, usePager } from './ui'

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

function Modal({ title, hint, onClose, children }: { title: string; hint?: React.ReactNode; onClose: () => void; children: React.ReactNode }) {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && onClose()
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onClose])
  return (
    <div className="fixed inset-0 z-[1500] flex items-center justify-center bg-[#1F2937]/40 p-4" onMouseDown={(e) => e.target === e.currentTarget && onClose()}>
      <div role="dialog" aria-modal="true" aria-label={title} className="max-h-full w-[380px] max-w-full overflow-y-auto rounded-2xl bg-white p-5 shadow-2xl">
        <div className="mb-3 flex items-start justify-between gap-2">
          <div>
            <h2 className="text-[17px] font-extrabold text-[#0B3D2E]">{title}</h2>
            {hint && <p className="mt-0.5 text-xs leading-snug text-[#4B5563]">{hint}</p>}
          </div>
          <button type="button" onClick={onClose} aria-label="Đóng" className="rounded-lg p-1 text-[#6B7280] hover:bg-[#F3F4F6]"><X className="h-4 w-4" /></button>
        </div>
        {children}
      </div>
    </div>
  )
}

const labelCls = 'text-xs font-semibold text-[#374151]'
function ErrorBox({ children }: { children: React.ReactNode }) {
  return <div role="alert" className="rounded-lg bg-[#FEF2F2] px-2.5 py-1.5 text-xs text-[#B91C1C]">{children}</div>
}

/** Chạy một thao tác: khóa nút khi đang gửi, hiện lỗi tiếng Việt của máy chủ. */
function useAction() {
  const [busy, setBusy] = useState(false)
  const [err, setErr] = useState<string | null>(null)
  const run = async (f: () => Promise<void>) => {
    setBusy(true)
    setErr(null)
    try {
      await f()
    } catch (e) {
      setErr((e as Error).message)
    } finally {
      setBusy(false)
    }
  }
  return { busy, err, setErr, run }
}

function ChangePasswordDialog({ onClose }: { onClose: () => void }) {
  const { user, changePassword } = useAuth()
  const [v, setV] = useState({ current: '', next: '', again: '' })
  const [done, setDone] = useState(false)
  const { busy, err, setErr, run } = useAction()
  const input = (k: keyof typeof v, label: string, auto: string) => (
    <label className={labelCls}>
      {label}
      <input className={`mt-1 font-normal ${field}`} type="password" autoComplete={auto} autoFocus={k === 'current'} required value={v[k]} onChange={(e) => setV({ ...v, [k]: e.target.value })} />
    </label>
  )
  return (
    <Modal title="Đổi mật khẩu" hint={<>Tài khoản <b>{user?.username}</b>. Các thiết bị khác đang đăng nhập tài khoản này sẽ bị đăng xuất.</>} onClose={onClose}>
      {done ? (
        <div className="flex flex-col gap-3">
          <div role="status" className="rounded-lg bg-[#ECF5F1] px-2.5 py-2 text-[13px] font-semibold text-[#0B3D2E]">Đã đổi mật khẩu. Lần sau hãy đăng nhập bằng mật khẩu mới.</div>
          <button type="button" className={primary} onClick={onClose}>Đóng</button>
        </div>
      ) : (
        <form className="flex flex-col gap-2.5" onSubmit={(e) => {
          e.preventDefault()
          if (v.next !== v.again) return setErr('Hai lần nhập mật khẩu mới chưa giống nhau.')
          void run(async () => { await changePassword(v.current, v.next); setDone(true) })
        }}>
          <input type="text" name="username" autoComplete="username" value={user?.username ?? ''} readOnly hidden />
          {input('current', 'Mật khẩu hiện tại', 'current-password')}
          {input('next', 'Mật khẩu mới (từ 8 ký tự)', 'new-password')}
          {input('again', 'Nhập lại mật khẩu mới', 'new-password')}
          {err && <ErrorBox>{err}</ErrorBox>}
          <button type="submit" className={primary} disabled={busy}>{busy ? 'Đang gửi…' : 'Đổi mật khẩu'}</button>
        </form>
      )}
    </Modal>
  )
}

export function AccountDialog() {
  const { dialog, openDialog, bookmarksOn, user } = useAuth()
  const close = useCallback(() => openDialog(null), [openDialog])
  if (!dialog) return null
  if (dialog === 'password') return user ? <ChangePasswordDialog onClose={close} /> : null
  const login = dialog === 'login'
  return (
    <Modal title={login ? 'Đăng nhập' : 'Đăng ký tài khoản'} hint={`${bookmarksOn ? 'Dùng để lưu điểm quan tâm theo tài khoản. ' : ''}Xem dự báo thì không cần đăng nhập.`} onClose={close}>
      <AccountForm key={dialog} mode={dialog} onDone={close} />
      <p className="mt-3 text-center text-xs text-[#4B5563]">
        {login ? 'Chưa có tài khoản?' : 'Đã có tài khoản?'}{' '}
        <button type="button" className="font-semibold text-[#0B3D2E] underline underline-offset-2" onClick={() => openDialog(login ? 'register' : 'login')}>{login ? 'Đăng ký' : 'Đăng nhập'}</button>
      </p>
    </Modal>
  )
}

/** Góc phải thanh đầu trang: Đăng nhập, hoặc tên + vai trò + Đăng xuất. */
export function AccountMenu({ onOpenBookmarks }: { onOpenBookmarks: () => void }) {
  const { ready, user, logout, openDialog, bookmarksOn } = useAuth()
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
          {bookmarksOn && <button type="button" role="menuitem" className="flex w-full items-center gap-2 rounded-lg px-2.5 py-1.5 text-left hover:bg-[#F6F7F9]" onClick={() => { setOpen(false); onOpenBookmarks() }}><MapPin className="h-4 w-4 text-[#0B3D2E]" /> Điểm quan tâm của tôi</button>}
          <button type="button" role="menuitem" className="flex w-full items-center gap-2 rounded-lg px-2.5 py-1.5 text-left hover:bg-[#F6F7F9]" onClick={() => { setOpen(false); openDialog('password') }}><KeyRound className="h-4 w-4 text-[#0B3D2E]" /> Đổi mật khẩu</button>
          <button type="button" role="menuitem" className="flex w-full items-center gap-2 rounded-lg px-2.5 py-1.5 text-left font-semibold text-[#B91C1C] hover:bg-[#FEF2F2]"
            onClick={() => logout().then(() => setOpen(false)).catch((e: Error) => setErr(e.message))}><LogOut className="h-4 w-4" /> Đăng xuất</button>
          {err && <div role="alert" className="px-2.5 py-1 text-xs text-[#B91C1C]">{err}</div>}
        </div>
      )}
    </div>
  )
}

/** Hiện thay cho trang bị khóa. Đăng nhập Admin xong thì trang đã bấm hiện ngay tại chỗ. */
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

/** Một công tắc tính năng: gạt là lưu ngay. */
function Switch({ on, busy, title, hint, onChange }: { on: boolean; busy: boolean; title: string; hint: string; onChange: (v: boolean) => void }) {
  return (
    <div className="flex min-w-0 items-center gap-2.5">
      <button type="button" role="switch" aria-checked={on} aria-label={title} disabled={busy} onClick={() => onChange(!on)}
        className={`relative h-6 w-11 shrink-0 rounded-full transition-colors disabled:opacity-50 ${on ? 'bg-[#0B3D2E]' : 'bg-[#9CA3AF]'}`}>
        <span className={`absolute left-0.5 top-0.5 h-5 w-5 rounded-full bg-white shadow transition-transform ${on ? 'translate-x-5' : ''}`} />
      </button>
      <div className="min-w-0 leading-snug">
        <div className="flex items-center gap-1.5 text-[12.5px] font-semibold text-[#1F2937]">{title} <span className={`rounded-md px-1.5 text-[10.5px] font-bold leading-4 ${on ? 'bg-[#ECF5F1] text-[#0B3D2E]' : 'bg-[#F3F4F6] text-[#4B5563]'}`}>{on ? 'Bật' : 'Tắt'}</span></div>
        <div className="text-[11px] text-[#4B5563]">{hint}</div>
      </div>
    </div>
  )
}

function CreateUserDialog({ onClose, onDone }: { onClose: () => void; onDone: (u: AdminUser) => void }) {
  const [v, setV] = useState({ username: '', email: '', password: '', role: 'user' as AccountUser['role'] })
  const [show, setShow] = useState(false)
  const { busy, err, run } = useAction()
  return (
    <Modal title="Tạo tài khoản" hint="Bạn gửi tên đăng nhập và mật khẩu này cho người dùng; họ tự đổi mật khẩu sau khi đăng nhập." onClose={onClose}>
      <form className="flex flex-col gap-2.5" onSubmit={(e) => {
        e.preventDefault()
        void run(async () => onDone(await accountApi.createUser({ ...v, username: v.username.trim(), email: v.email.trim() || null })))
      }}>
        <label className={labelCls}>Tên đăng nhập<input className={`mt-1 font-normal ${field}`} autoFocus autoComplete="off" required value={v.username} onChange={(e) => setV({ ...v, username: e.target.value })} /></label>
        <label className={labelCls}>Email (không bắt buộc)<input className={`mt-1 font-normal ${field}`} type="email" autoComplete="off" value={v.email} onChange={(e) => setV({ ...v, email: e.target.value })} /></label>
        <label className={labelCls}>Mật khẩu (từ 8 ký tự)<input className={`mt-1 font-normal ${field}`} type={show ? 'text' : 'password'} autoComplete="new-password" required value={v.password} onChange={(e) => setV({ ...v, password: e.target.value })} /></label>
        <ShowPassword on={show} onChange={setShow} />
        <label className={labelCls}>Vai trò
          <select className={`mt-1 font-normal ${field}`} value={v.role} onChange={(e) => setV({ ...v, role: e.target.value as AccountUser['role'] })}>
            <option value="user">Người dùng</option>
            <option value="admin">Admin (xem khu Kiểm định và quản trị tài khoản)</option>
          </select>
        </label>
        {err && <ErrorBox>{err}</ErrorBox>}
        <button type="submit" className={primary} disabled={busy}>{busy ? 'Đang tạo…' : 'Tạo tài khoản'}</button>
      </form>
    </Modal>
  )
}

function ShowPassword({ on, onChange }: { on: boolean; onChange: (v: boolean) => void }) {
  return <label className="-mt-1 flex items-center gap-1.5 text-xs text-[#374151]"><input type="checkbox" className="accent-[#0B3D2E]" checked={on} onChange={(e) => onChange(e.target.checked)} /> Hiện mật khẩu</label>
}

function ResetPasswordDialog({ u, onClose, onDone }: { u: AdminUser; onClose: () => void; onDone: () => void }) {
  const [pass, setPass] = useState('')
  const [show, setShow] = useState(false)
  const { busy, err, run } = useAction()
  return (
    <Modal title="Đặt lại mật khẩu" hint={<>Tài khoản <b>{u.username}</b> sẽ bị đăng xuất khỏi mọi thiết bị và phải dùng mật khẩu mới.</>} onClose={onClose}>
      <form className="flex flex-col gap-2.5" onSubmit={(e) => { e.preventDefault(); void run(async () => { await accountApi.resetPassword(u.id, pass); onDone() }) }}>
        <label className={labelCls}>Mật khẩu mới (từ 8 ký tự)<input className={`mt-1 font-normal ${field}`} type={show ? 'text' : 'password'} autoFocus autoComplete="new-password" required value={pass} onChange={(e) => setPass(e.target.value)} /></label>
        <ShowPassword on={show} onChange={setShow} />
        {err && <ErrorBox>{err}</ErrorBox>}
        <button type="submit" className={primary} disabled={busy}>{busy ? 'Đang gửi…' : 'Đặt lại mật khẩu'}</button>
      </form>
    </Modal>
  )
}

function ConfirmDialog({ title, body, action, danger, onClose, onConfirm }: { title: string; body: React.ReactNode; action: string; danger?: boolean; onClose: () => void; onConfirm: () => Promise<void> }) {
  const { busy, err, run } = useAction()
  return (
    <Modal title={title} hint={body} onClose={onClose}>
      {err && <div className="mb-2.5"><ErrorBox>{err}</ErrorBox></div>}
      <div className="flex justify-end gap-2">
        <button type="button" className={plain} onClick={onClose}>Hủy</button>
        <button type="button" autoFocus disabled={busy} onClick={() => void run(onConfirm)} className={`rounded-xl px-3 py-1.5 text-xs font-semibold text-white disabled:opacity-50 ${danger ? 'bg-[#B91C1C] hover:bg-[#991B1B]' : 'bg-[#0B3D2E] hover:bg-[#0F5640]'}`}>{action}</button>
      </div>
    </Modal>
  )
}

type Ask = { kind: 'create' } | { kind: 'reset' | 'lock' | 'role' | 'delete'; u: AdminUser }
const select = 'rounded-lg border border-[#E5E7EB] bg-white px-2 py-1 text-xs text-[#1F2937] outline-none focus:border-[#0B3D2E]'
const act = 'whitespace-nowrap rounded-lg border border-[#E5E7EB] bg-white px-2 py-0.5 text-[11.5px] font-semibold hover:bg-[#F6F7F9] disabled:cursor-not-allowed disabled:opacity-40'

export function AdminUsersPage() {
  const { user: me, gate, bookmarksOn, saveSettings } = useAuth()
  const [data, setData] = useState<AdminUsers | null>(null)
  const [msg, setMsg] = useState<{ ok: boolean; text: string } | null>(null)
  const [q, setQ] = useState('')
  const [role, setRole] = useState<'all' | AccountUser['role']>('all')
  const [state, setState] = useState<'all' | 'on' | 'off'>('all')
  const [ask, setAsk] = useState<Ask | null>(null)
  const [saving, setSaving] = useState(false)
  const load = useCallback(() => accountApi.users().then(setData).catch((e: Error) => setMsg({ ok: false, text: e.message })), [])
  useEffect(() => void load(), [load])
  const rows = useMemo(() => (data?.items ?? NO_USERS).filter((u) =>
    (role === 'all' || u.role === role) && (state === 'all' || u.is_active === (state === 'on')) &&
    `${u.username} ${u.email ?? ''} ${u.full_name}`.toLowerCase().includes(q.trim().toLowerCase())), [data, q, role, state])
  const [fit, per] = useFitRows(35, msg ? 98 : 70)
  const { view, bar } = usePager(rows, per)
  const close = useCallback(() => setAsk(null), [])
  const done = async (text: string) => {
    setAsk(null)
    setMsg({ ok: true, text })
    await load()
  }
  const setting = async (patch: Partial<AppSettings>, text: string) => {
    setSaving(true)
    try {
      await saveSettings(patch)
      setMsg({ ok: true, text })
    } catch (e) {
      setMsg({ ok: false, text: (e as Error).message })
    } finally {
      setSaving(false)
    }
  }
  const unlock = (u: AdminUser) => accountApi.updateUser(u.id, { is_active: true }).then(() => done(`Đã mở khóa ${u.username}.`)).catch((e: Error) => setMsg({ ok: false, text: e.message }))
  return (
    <div className="flex h-full min-h-0 flex-col gap-2">
      <div className="grid shrink-0 grid-cols-2 gap-2 md:grid-cols-4">
        <Kpi label="Tổng số tài khoản" value={data ? num(data.total) : '—'} />
        <Kpi label="Đang hoạt động" value={data ? num(data.active) : '—'} tone="green" />
        <Kpi label="Đang bị khóa" value={data ? num(data.locked) : '—'} tone={data?.locked ? 'red' : 'ink'} />
        <Kpi label="Tài khoản Admin" value={data ? num(data.admins) : '—'} />
      </div>
      <section aria-label="Cài đặt tính năng" className={`grid shrink-0 gap-x-5 gap-y-2.5 rounded-2xl border border-[#EEF0F3] bg-white px-3.5 py-2.5 lg:grid-cols-[auto_1fr_1fr] ${SOFT_SHADOW}`}>
        <h3 className="flex items-center gap-1.5 text-[13.5px] font-bold">Cài đặt tính năng <HelpTip text="Gạt là lưu ngay và có hiệu lực với mọi người ở lần tải trang kế tiếp, không cần triển khai lại web." /></h3>
        <Switch on={gate === 'required'} busy={saving} title="Bắt buộc đăng nhập Admin để xem các trang Kiểm định" hint="Trang Quản trị tài khoản vẫn luôn yêu cầu Admin."
          onChange={(v) => void setting({ admin_gate: v ? 'required' : 'off' }, v ? 'Các trang Kiểm định đã yêu cầu đăng nhập Admin.' : 'Các trang Kiểm định đã mở cho mọi người xem.')} />
        <Switch on={bookmarksOn} busy={saving} title="Bật tính năng Điểm quan tâm (lưu địa điểm theo dõi)" hint="Tắt sẽ ẩn mục menu, nút lưu và ghim; không xóa dữ liệu cũ."
          onChange={(v) => void setting({ bookmarks_enabled: v }, v ? 'Đã bật Điểm quan tâm. Các điểm đã lưu hiện lại như cũ.' : 'Đã tắt Điểm quan tâm. Các điểm đã lưu vẫn còn nguyên.')} />
      </section>
      <Card className="flex-1" title="Danh sách tài khoản" bodyRef={fit}
        right={
          <div className="flex flex-wrap items-center justify-end gap-1.5">
            <span className="relative">
              <Search className="absolute left-2 top-1.5 h-3.5 w-3.5 text-[#6B7280]" />
              <input value={q} onChange={(e) => setQ(e.target.value)} placeholder="Tìm tên hoặc email" aria-label="Tìm tài khoản" className="w-44 rounded-lg border border-[#E5E7EB] py-1 pl-7 pr-2 text-xs outline-none focus:border-[#0B3D2E]" />
            </span>
            <select aria-label="Lọc theo vai trò" className={select} value={role} onChange={(e) => setRole(e.target.value as typeof role)}><option value="all">Vai trò: Tất cả</option><option value="admin">Admin</option><option value="user">Người dùng</option></select>
            <select aria-label="Lọc theo trạng thái" className={select} value={state} onChange={(e) => setState(e.target.value as typeof state)}><option value="all">Trạng thái: Tất cả</option><option value="on">Hoạt động</option><option value="off">Đã khóa</option></select>
            <button type="button" onClick={() => setAsk({ kind: 'create' })} className="inline-flex items-center gap-1.5 rounded-lg bg-[#0B3D2E] px-2.5 py-1 text-xs font-semibold text-white hover:bg-[#0F5640]"><UserPlus className="h-3.5 w-3.5" /> Tạo tài khoản</button>
          </div>
        }>
        {msg && (
          <div role={msg.ok ? 'status' : 'alert'} className={`mb-1 flex items-center justify-between rounded-lg px-2.5 py-1 text-xs font-medium ${msg.ok ? 'bg-[#ECF5F1] text-[#0B3D2E]' : 'bg-[#FEF2F2] text-[#B91C1C]'}`}>
            {msg.text}
            <button type="button" aria-label="Đóng thông báo" onClick={() => setMsg(null)}><X className="h-3.5 w-3.5" /></button>
          </div>
        )}
        {!data ? (msg && !msg.ok ? <LoadState err={msg.text} /> : <SkeletonRows rows={5} />) : (
          <>
            <div className="overflow-x-auto">
              <table className="w-full min-w-[940px] text-left text-[12.5px]">
                <thead className="text-[11px] text-[#4B5563]"><tr className="border-b border-[#EEF0F3]">{['Tên đăng nhập', 'Email', 'Vai trò', 'Ngày tạo (giờ VN)', 'Điểm đã lưu', 'Trạng thái', 'Thao tác'].map((h) => <th key={h} className="px-1.5 py-1 font-semibold last:text-right">{h}</th>)}</tr></thead>
                <tbody>
                  {view.map((u) => {
                    const self = u.id === me?.id
                    const why = self ? 'Đây là tài khoản bạn đang dùng' : undefined
                    return (
                      <tr key={u.id} className="h-[35px] border-b border-[#F3F4F6]">
                        <td className="max-w-[170px] truncate px-1.5 font-semibold" title={u.username}>{u.username}{self && <span className="ml-1.5 text-[11px] font-medium text-[#4B5563]">(bạn)</span>}</td>
                        <td className="max-w-[190px] truncate px-1.5 text-[#4B5563]" title={u.email ?? undefined}>{u.email || 'Không khai'}</td>
                        <td className="px-1.5">{roleLabel(u.role)}</td>
                        <td className="px-1.5 font-mono-num text-[11.5px]">{day(u.created_at)}</td>
                        <td className="px-1.5 font-mono-num">{num(u.bookmarks)}</td>
                        <td className={`whitespace-nowrap px-1.5 font-semibold ${u.is_active ? 'text-[#047857]' : 'text-[#B91C1C]'}`}>{u.is_active ? 'Hoạt động' : 'Đã khóa'}</td>
                        <td className="px-1.5">
                          <div className="flex justify-end gap-1">
                            <button type="button" className={act} disabled={self} title={why} onClick={() => (u.is_active ? setAsk({ kind: 'lock', u }) : void unlock(u))}>{u.is_active ? 'Khóa' : 'Mở khóa'}</button>
                            <button type="button" className={act} disabled={self} title={why} onClick={() => setAsk({ kind: 'role', u })}>Đổi vai trò</button>
                            <button type="button" className={act} disabled={self} title={self ? 'Dùng “Đổi mật khẩu” ở góc trên bên phải' : undefined} onClick={() => setAsk({ kind: 'reset', u })}>Đặt lại mật khẩu</button>
                            <button type="button" className={`${act} text-[#B91C1C]`} disabled={self} title={why} onClick={() => setAsk({ kind: 'delete', u })}>Xóa</button>
                          </div>
                        </td>
                      </tr>
                    )
                  })}
                  {!view.length && <tr><td colSpan={7} className="py-6 text-center text-xs text-[#4B5563]">Không có tài khoản nào khớp.</td></tr>}
                </tbody>
              </table>
            </div>
            {bar}
          </>
        )}
      </Card>
      {ask?.kind === 'create' && <CreateUserDialog onClose={close} onDone={(u) => void done(`Đã tạo tài khoản ${u.username} (${roleLabel(u.role)}).`)} />}
      {ask?.kind === 'reset' && <ResetPasswordDialog u={ask.u} onClose={close} onDone={() => void done(`Đã đặt lại mật khẩu cho ${ask.u.username}.`)} />}
      {ask?.kind === 'lock' && (
        <ConfirmDialog title="Khóa tài khoản" action="Khóa" danger onClose={close} body={<>Khóa <b>{ask.u.username}</b>? Người này bị đăng xuất ngay; điểm đã lưu vẫn còn.</>}
          onConfirm={() => accountApi.updateUser(ask.u.id, { is_active: false }).then(() => done(`Đã khóa ${ask.u.username}.`))} />
      )}
      {ask?.kind === 'role' && (() => {
        const next: AccountUser['role'] = ask.u.role === 'admin' ? 'user' : 'admin'
        return (
          <ConfirmDialog title="Đổi vai trò" action={`Đổi thành ${roleLabel(next)}`} onClose={close}
            body={next === 'admin' ? <>Cho <b>{ask.u.username}</b> làm Admin? Người này sẽ xem được khu Kiểm định và quản trị mọi tài khoản.</> : <>Chuyển <b>{ask.u.username}</b> về Người dùng? Quyền Admin mất ngay lập tức.</>}
            onConfirm={() => accountApi.updateUser(ask.u.id, { role: next }).then(() => done(`${ask.u.username} giờ là ${roleLabel(next)}.`))} />
        )
      })()}
      {ask?.kind === 'delete' && (
        <ConfirmDialog title="Xóa tài khoản" action="Xóa vĩnh viễn" danger onClose={close} body={<>Xóa <b>{ask.u.username}</b> cùng {num(ask.u.bookmarks)} điểm đã lưu? Không thể khôi phục.</>}
          onConfirm={() => accountApi.deleteUser(ask.u.id).then(() => done(`Đã xóa ${ask.u.username}.`))} />
      )}
    </div>
  )
}
