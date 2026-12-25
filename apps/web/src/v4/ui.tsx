// Thành phần giao diện dùng chung cho các trang v4. Nguyên tắc: mỗi trang vừa đúng một màn hình, không thanh cuộn;
// danh sách dài thì chia trang (Pager), nội dung nhiều thì tách sang trang khác.
import React, { useCallback, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react'
import { createPortal } from 'react-dom'
import { ChevronLeft, ChevronRight, Info } from 'lucide-react'

export const C = {
  ink: '#1F2937',
  sub: '#6B7280',
  line: '#E5E7EB',
  soft: '#F3F4F6',
  primary: '#0B3D2E',
  accent: '#FF6B35',
}

/** Bóng đổ mềm dùng chung cho thẻ. */
export const SOFT_SHADOW = 'shadow-[0_1px_2px_rgba(17,24,39,0.04),0_6px_20px_-10px_rgba(17,24,39,0.12)]'

/** Biểu tượng (i): rê chuột / bấm để xem giải thích ngắn. Khung giải thích vẽ ở lớp trên cùng (portal, position fixed)
 * nên không bị khung chứa (overflow-hidden) cắt mất, và tự lật trái/phải, trên/dưới cho vừa màn hình. */
export function HelpTip({ text }: { text: React.ReactNode; align?: 'left' | 'right' }) {
  const ref = useRef<HTMLSpanElement | null>(null)
  const [pos, setPos] = useState<{ left: number; top: number; up: boolean } | null>(null)
  const W = 300
  const show = useCallback(() => {
    const r = ref.current?.getBoundingClientRect()
    if (!r) return
    const left = Math.max(8, Math.min(window.innerWidth - W - 8, r.left - 12))
    const up = r.bottom + 160 > window.innerHeight
    setPos({ left, top: up ? r.top - 6 : r.bottom + 6, up })
  }, [])
  const hide = useCallback(() => setPos(null), [])
  return (
    <span ref={ref} className="inline-flex shrink-0" tabIndex={0} onMouseEnter={show} onMouseLeave={hide} onFocus={show} onBlur={hide}>
      <Info className={`h-3.5 w-3.5 cursor-help ${pos ? 'text-[#0EA5E9]' : 'text-[#94A3B8]'}`} />
      {pos &&
        createPortal(
          <span
            role="tooltip"
            className="pointer-events-none fixed z-[2000] block whitespace-normal rounded-xl bg-[#1F2937] px-3 py-2 text-[12px] font-normal normal-case leading-snug tracking-normal text-white shadow-xl"
            style={{ left: pos.left, top: pos.top, width: W, transform: pos.up ? 'translateY(-100%)' : undefined }}
          >
            {text}
          </span>,
          document.body,
        )}
    </span>
  )
}

/** Số dòng vừa khít chiều cao của phần tử (đo bằng ResizeObserver) để danh sách tự chia trang theo màn hình. */
export function useFitRows(rowPx: number, reservePx = 28, min = 3) {
  // Callback ref: phần tử có thể xuất hiện muộn (sau khi tải xong dữ liệu) vẫn được đo.
  const [el, setEl] = useState<HTMLDivElement | null>(null)
  const [n, setN] = useState(min)
  useLayoutEffect(() => {
    if (!el) return
    const calc = () => setN(Math.max(min, Math.floor((el.clientHeight - reservePx) / rowPx)))
    calc()
    const ro = new ResizeObserver(calc)
    ro.observe(el)
    return () => ro.disconnect()
  }, [el, rowPx, reservePx, min])
  return [setEl, n] as const
}

export function Card({ title, right, children, className = '', bodyClass = '', help, bodyRef }: {
  help?: React.ReactNode
  /** ref của phần thân (vd. để useFitRows đo chiều cao). */
  bodyRef?: React.Ref<HTMLDivElement>
  title?: React.ReactNode
  right?: React.ReactNode
  children: React.ReactNode
  className?: string
  bodyClass?: string
}) {
  return (
    <section className={`flex min-h-0 min-w-0 flex-col rounded-2xl border border-[#EEF0F3] bg-white ${SOFT_SHADOW} ${className}`}>
      {(title || right) && (
        <header className="flex shrink-0 items-center justify-between gap-2 px-3.5 pb-1.5 pt-2.5">
          <h3 className="flex min-w-0 items-center gap-2 text-[13.5px] font-bold leading-snug tracking-tight text-[#1F2937]">
            {/* xuống dòng (tối đa 2) thay vì cắt "…": tiêu đề là kết luận của thẻ, không được mất chữ */}
            <span className="line-clamp-2" title={typeof title === 'string' ? title : undefined}>{title}</span>
            {help && <span className="shrink-0"><HelpTip text={help} /></span>}
          </h3>
          {right && <div className="shrink-0">{right}</div>}
        </header>
      )}
      <div ref={bodyRef} className={`scroll-slim min-h-0 flex-1 overflow-y-auto overflow-x-hidden px-3.5 pb-2.5 pt-1 ${bodyClass}`}>{children}</div>
    </section>
  )
}

export function Kpi({ label, value, hint, tone = 'ink', help }: {
  help?: React.ReactNode
  label: string
  value: React.ReactNode
  hint?: React.ReactNode
  tone?: 'ink' | 'red' | 'amber' | 'green'
}) {
  const color = { ink: '#1F2937', red: '#DC2626', amber: '#C2410C', green: '#0B3D2E' }[tone]
  return (
    <div className={`relative min-w-0 rounded-2xl border border-[#EEF0F3] bg-white px-3.5 py-2.5 ${SOFT_SHADOW}`}>
      <div className="flex items-center gap-1 text-[11px] font-medium text-[#6B7280]">
        <span className="truncate">{label}</span>
        {help && <HelpTip text={help} />}
      </div>
      <div className="font-mono-num text-xl font-bold leading-tight" style={{ color }}>{value}</div>
      {hint && <div className="truncate text-[11px] text-[#6B7280]">{hint}</div>}
    </div>
  )
}

export function Seg<T extends string | number | boolean>({ value, options, onChange, size = 'sm' }: {
  value: T
  options: Array<{ v: T; label: React.ReactNode; title?: string }>
  onChange: (v: T) => void
  size?: 'sm' | 'xs'
}) {
  return (
    <div className="inline-flex shrink-0 whitespace-nowrap rounded-xl border border-[#E5E7EB] bg-[#F3F4F6] p-0.5">
      {options.map((o) => (
        <button
          key={String(o.v)}
          type="button"
          title={o.title}
          onClick={() => onChange(o.v)}
          className={`rounded-lg px-2.5 ${size === 'xs' ? 'py-0.5 text-[11px]' : 'py-1 text-xs'} font-semibold transition-colors ${
            value === o.v ? 'bg-[#0B3D2E] text-white shadow-sm' : 'text-[#374151] hover:bg-white'
          }`}
        >
          {o.label}
        </button>
      ))}
    </div>
  )
}

export function Check({ checked, onChange, children, disabled }: {
  checked: boolean
  onChange: (v: boolean) => void
  children: React.ReactNode
  disabled?: boolean
}) {
  return (
    <label className={`flex items-center gap-1.5 text-xs ${disabled ? 'opacity-40' : ''}`}>
      <input type="checkbox" className="accent-[#0B3D2E]" checked={checked} disabled={disabled} onChange={(e) => onChange(e.target.checked)} />
      {children}
    </label>
  )
}

/** Chia trang cố định: trả về phần tử của trang hiện tại + thanh điều hướng. Đổi dữ liệu -> về trang 1. */
export function usePager<T>(items: T[], perPage: number) {
  const [page, setPage] = useState(0)
  const pages = Math.max(1, Math.ceil(items.length / perPage))
  useEffect(() => setPage(0), [items, perPage])
  const view = useMemo(() => items.slice(page * perPage, page * perPage + perPage), [items, page, perPage])
  const bar = (
    <div className="flex items-center justify-between pt-1 text-[11px] text-[#64748B]">
      <span>{items.length ? `${page * perPage + 1}–${Math.min(items.length, (page + 1) * perPage)} / ${items.length}` : '0'}</span>
      <span className="flex items-center gap-1">
        <button type="button" className="rounded border border-[#E2E8F0] p-0.5 disabled:opacity-30" disabled={page === 0} onClick={() => setPage(page - 1)}>
          <ChevronLeft className="h-3.5 w-3.5" />
        </button>
        <span className="font-mono-num">{page + 1}/{pages}</span>
        <button type="button" className="rounded border border-[#E2E8F0] p-0.5 disabled:opacity-30" disabled={page >= pages - 1} onClick={() => setPage(page + 1)}>
          <ChevronRight className="h-3.5 w-3.5" />
        </button>
      </span>
    </div>
  )
  return { view, bar, page, offset: page * perPage }
}

// Số kiểu Việt: dấu phẩy thập phân (20,4%), dấu chấm nghìn (2.429).
export const pct = (v: number | null | undefined, d = 1) => (v === null || v === undefined || Number.isNaN(v) ? '—' : `${(v * 100).toFixed(d).replace('.', ',')}%`)
export const dec = (v: number | null | undefined, d = 3) => (v === null || v === undefined || Number.isNaN(v) ? '—' : v.toFixed(d).replace('.', ','))
export const num = (v: number | null | undefined, d = 0) =>
  v === null || v === undefined || Number.isNaN(v) ? '—' : v.toLocaleString('vi-VN', { minimumFractionDigits: d, maximumFractionDigits: d })

const WD = ['CN', 'T2', 'T3', 'T4', 'T5', 'T6', 'T7']
export function dayLabel(iso: string): string {
  const d = new Date(`${iso}T12:00:00+07:00`) // 12:00 giờ VN = 05:00 UTC cùng ngày -> thứ đúng theo giờ VN
  return `${WD[d.getUTCDay()]} ${iso.slice(8, 10)}/${iso.slice(5, 7)}`
}
export function addDays(iso: string, n: number): string {
  const d = new Date(`${iso}T12:00:00+07:00`)
  d.setDate(d.getDate() + n)
  return d.toLocaleDateString('en-CA', { timeZone: 'Asia/Ho_Chi_Minh' })
}

export function Empty({ children }: { children: React.ReactNode }) {
  return <div className="flex h-full items-center justify-center p-4 text-center text-xs text-[#6B7280]">{children}</div>
}

/** Khối xương khi đang tải. */
export function Skeleton({ className = '', style }: { className?: string; style?: React.CSSProperties }) {
  return <div aria-hidden className={`skeleton ${className}`} style={style} />
}

/** Bảng/danh sách đang tải: vài dòng xương, kèm chữ ẩn cho trình đọc màn hình. */
export function SkeletonRows({ rows = 6, rowHeight = 18 }: { rows?: number; rowHeight?: number }) {
  return (
    <div className="flex flex-col gap-2 py-1" role="status">
      <span className="sr-only">Đang tải…</span>
      {Array.from({ length: rows }, (_, i) => (
        <Skeleton key={i} style={{ height: rowHeight, width: `${92 - ((i * 13) % 30)}%` }} />
      ))}
    </div>
  )
}

/** Đang tải thì hiện xương; lỗi thì hiện lỗi (kèm gợi ý). */
export function LoadState({ err, hint, rows = 6 }: { err?: string | null; hint?: string; rows?: number }) {
  if (err) return <Empty>{hint ? `${err} — ${hint}` : err}</Empty>
  return <SkeletonRows rows={rows} />
}

/** Thanh ngang đơn giản cho so sánh (0..max). */
export function Bar({ value, max, color, label }: { value: number; max: number; color: string; label?: React.ReactNode }) {
  const w = max > 0 ? Math.max(0, Math.min(1, value / max)) : 0
  return (
    <div className="flex items-center gap-2">
      <div className="h-3 flex-1 rounded-full bg-[#F1F3F5]">
        <div className="h-3 rounded-full" style={{ width: `${w * 100}%`, background: color }} />
      </div>
      {label !== undefined && <span className="w-14 shrink-0 text-right font-mono-num text-xs">{label}</span>}
    </div>
  )
}
