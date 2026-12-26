// Điểm quan tâm: khách lưu trên trình duyệt (kèm xuất / nhập JSON), người đăng nhập lưu theo tài khoản.
import React, { useRef, useState } from 'react'
import { Check as Tick, Download, MapPin, Pencil, Trash2, Upload, X } from 'lucide-react'
import type { Bookmark } from '../lib/account'
import type { TabId } from '../types/api'
import { MapCanvas } from './MapCanvas'
import { coord } from './mapLayers'
import { parseBookmarkFile, useAuth, useBookmarks, type ImportResult } from './session'
import { Card, Empty, SkeletonRows, useFitRows, usePager } from './ui'

const small = 'inline-flex items-center gap-1 whitespace-nowrap rounded-lg border border-[#E5E7EB] bg-white px-2 py-1 text-[11.5px] font-semibold text-[#1F2937] hover:bg-[#F6F7F9] disabled:opacity-40'

const summary = (r: ImportResult, skipped = 0) => [
  `Đã thêm ${r.added} điểm`,
  r.duplicates && `${r.duplicates} điểm đã có sẵn`,
  r.over_limit && `${r.over_limit} điểm chưa thêm được vì danh sách đã đầy`,
  skipped && `${skipped} dòng bị bỏ qua vì thiếu tên hoặc nằm ngoài khung Việt Nam`,
].filter(Boolean).join('; ') + '.'

function exportJson(items: Bookmark[]) {
  const rows = items.map(({ label, lat, lon, province, note, created_at }) => ({ label, lat, lon, province, note, created_at }))
  const url = URL.createObjectURL(new Blob([JSON.stringify({ app: 'VNFire', kind: 'bookmarks', version: 1, items: rows }, null, 2)], { type: 'application/json' }))
  const a = document.createElement('a')
  a.href = url
  a.download = 'vnfire-diem-quan-tam.json'
  a.click()
  setTimeout(() => URL.revokeObjectURL(url), 1000)
}

/** Admin đã tắt tính năng: không hiện danh sách, nói rõ dữ liệu vẫn còn. */
export function BookmarksOff({ onGo }: { onGo: (id: TabId) => void }) {
  const { isAdmin } = useAuth()
  return (
    <div className="flex h-full items-center justify-center p-2">
      <div className="w-[400px] max-w-full rounded-2xl border border-[#EEF0F3] bg-white p-5 text-center shadow-[0_10px_30px_-14px_rgba(17,24,39,0.25)]" data-testid="bookmarks-off">
        <h2 className="text-[15px] font-extrabold text-[#1F2937]">Tính năng Điểm quan tâm đang tắt</h2>
        <p className="mt-1 text-xs leading-snug text-[#4B5563]">Các điểm đã lưu vẫn còn nguyên và sẽ hiện lại khi tính năng được bật.</p>
        <div className="mt-3.5 flex flex-wrap justify-center gap-2">
          <button type="button" onClick={() => onGo('v4-overview')} className="rounded-xl bg-[#0B3D2E] px-3 py-2 text-xs font-semibold text-white hover:bg-[#0F5640]">Về Tổng quan hôm nay</button>
          {isAdmin && <button type="button" onClick={() => onGo('admin-users')} className="rounded-xl border border-[#E5E7EB] px-3 py-2 text-xs font-semibold hover:bg-[#F6F7F9]">Mở Quản trị tài khoản để bật lại</button>}
        </div>
      </div>
    </div>
  )
}

export function BookmarksPage() {
  const { openDialog, user } = useAuth()
  const m = useBookmarks()
  const [focus, setFocus] = useState<{ lat: number; lon: number; zoom?: number } | null>(null)
  const [msg, setMsg] = useState<{ ok: boolean; text: string } | null>(null)
  const [edit, setEdit] = useState<{ id: string; label: string; note: string } | null>(null)
  const [busy, setBusy] = useState(false)
  const file = useRef<HTMLInputElement | null>(null)
  const [fit, per] = useFitRows(62, m.mode === 'local' ? 132 : m.localCount ? 142 : 84, 2)
  const { view, bar } = usePager(m.items, per)
  const run = async (f: () => Promise<string | null>) => {
    setBusy(true)
    setMsg(null)
    try {
      const text = await f()
      if (text) setMsg({ ok: true, text })
    } catch (e) {
      setMsg({ ok: false, text: (e as Error).message })
    } finally {
      setBusy(false)
    }
  }
  const go = (b: Bookmark) => {
    setFocus({ lat: b.lat, lon: b.lon, zoom: 10 })
    m.setActive(b.id)
  }
  return (
    <div className="grid h-full min-h-0 grid-cols-1 gap-2.5 lg:grid-cols-[380px_1fr]">
      <Card title={`Danh sách điểm (${m.items.length}/${m.limit})`} bodyRef={fit} className="order-2 lg:order-1"
        right={
          <div className="flex gap-1.5">
            <button type="button" className={small} disabled={!m.items.length} onClick={() => exportJson(m.items)}><Download className="h-3.5 w-3.5" /> Xuất JSON</button>
            <button type="button" className={small} disabled={busy} onClick={() => file.current?.click()}><Upload className="h-3.5 w-3.5" /> Nhập JSON</button>
            <input ref={file} type="file" accept="application/json,.json" className="hidden" aria-label="Chọn file JSON" onChange={(e) => {
              const f = e.target.files?.[0]
              e.target.value = ''
              if (!f) return
              void run(async () => {
                if (f.size > 500_000) throw new Error('File quá lớn (tối đa 500 KB).')
                const { items, skipped } = parseBookmarkFile(await f.text())
                if (!items.length) throw new Error('File không có điểm nào hợp lệ.')
                return summary(await m.importItems(items), skipped)
              })
            }} />
          </div>
        }>
        {m.mode === 'local' ? (
          <div className="mb-1.5 rounded-xl bg-[#FFFBEB] px-2.5 py-1.5 text-[11.5px] leading-snug text-[#78350F]">
            Đang lưu cục bộ trên trình duyệt — đăng nhập để đồng bộ theo tài khoản{' '}
            <button type="button" className="font-semibold underline underline-offset-2" onClick={() => openDialog('login')}>Đăng nhập</button>
          </div>
        ) : (
          <div className="mb-1.5 text-[11.5px] text-[#4B5563]">Lưu theo tài khoản <b>{user?.username}</b>, mở ở máy nào cũng thấy.</div>
        )}
        {m.localCount > 0 && (
          <button type="button" disabled={busy} onClick={() => void run(async () => summary(await m.importLocal()))} className="mb-1.5 w-full rounded-xl bg-[#0B3D2E] px-3 py-2 text-xs font-semibold text-white hover:bg-[#0F5640] disabled:opacity-50">
            Nhập {m.localCount} điểm đã lưu trên máy vào tài khoản
          </button>
        )}
        {(msg || m.err) && <div role="status" className={`mb-1.5 text-xs ${msg?.ok ? 'text-[#047857]' : 'text-[#B91C1C]'}`}>{msg?.text ?? m.err}</div>}
        {m.loading ? <SkeletonRows rows={5} rowHeight={40} /> : !m.items.length ? (
          <div className="h-40"><Empty>Chưa có điểm nào. Bấm một chỗ trên bản đồ rồi chọn “Lưu điểm này”.</Empty></div>
        ) : (
          <>
            <ul>
              {view.map((b) => edit?.id === b.id ? (
                <li key={b.id} className="border-b border-[#F3F4F6] py-1.5">
                  <form className="flex flex-col gap-1" onSubmit={(e) => {
                    e.preventDefault()
                    if (edit.label.trim()) void run(async () => { await m.update(b.id, { label: edit.label.trim(), note: edit.note.trim() }); setEdit(null); return null })
                  }}>
                    <input autoFocus value={edit.label} maxLength={80} aria-label="Tên điểm" onChange={(e) => setEdit({ ...edit, label: e.target.value })} className="rounded-md border border-[#D1D5DB] px-2 py-1 text-[12.5px] font-semibold outline-none focus:border-[#0B3D2E]" />
                    <div className="flex gap-1">
                      <input value={edit.note} maxLength={500} aria-label="Ghi chú" placeholder="Ghi chú" onChange={(e) => setEdit({ ...edit, note: e.target.value })} className="min-w-0 flex-1 rounded-md border border-[#D1D5DB] px-2 py-1 text-xs outline-none focus:border-[#0B3D2E]" />
                      <button type="submit" disabled={busy} className={small}><Tick className="h-3.5 w-3.5" /> Lưu</button>
                      <button type="button" className={small} aria-label="Bỏ sửa" onClick={() => setEdit(null)}><X className="h-3.5 w-3.5" /></button>
                    </div>
                  </form>
                </li>
              ) : (
                <li key={b.id} className={`flex h-[62px] items-center gap-1 border-b border-[#F3F4F6] ${m.active?.id === b.id ? 'bg-[#F4F8F6]' : ''}`}>
                  <button type="button" onClick={() => go(b)} className="flex min-w-0 flex-1 items-start gap-2 rounded-lg px-1 py-1 text-left hover:bg-[#F6F7F9]" title="Bay tới điểm này trên bản đồ">
                    <MapPin className="mt-0.5 h-4 w-4 shrink-0 text-[#1D4ED8]" />
                    <span className="min-w-0 leading-snug">
                      <span className="block truncate text-[12.5px] font-semibold">{b.label}</span>
                      <span className="block truncate text-[11px] text-[#4B5563]">{b.province ? `${b.province} · ` : ''}{coord(b.lat)} ; {coord(b.lon)}</span>
                      {b.note && <span className="block truncate text-[11px] text-[#4B5563]">{b.note}</span>}
                    </span>
                  </button>
                  <button type="button" aria-label={`Sửa ${b.label}`} title="Sửa tên, ghi chú" onClick={() => setEdit({ id: b.id, label: b.label, note: b.note })} className="rounded-lg p-1.5 text-[#4B5563] hover:bg-[#F3F4F6]"><Pencil className="h-3.5 w-3.5" /></button>
                  <button type="button" aria-label={`Xóa ${b.label}`} title="Xóa điểm" disabled={busy} onClick={() => void run(async () => { await m.remove(b.id); return `Đã xóa “${b.label}”.` })} className="rounded-lg p-1.5 text-[#B91C1C] hover:bg-[#FEF2F2]"><Trash2 className="h-3.5 w-3.5" /></button>
                </li>
              ))}
            </ul>
            {bar}
          </>
        )}
      </Card>
      <Card className="order-1 min-h-[320px] lg:order-2" bodyClass="!p-2">
        <MapCanvas tools bookmarksPage focus={focus} />
      </Card>
    </div>
  )
}
