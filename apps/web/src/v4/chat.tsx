// Ngăn hỏi đáp VNFire (mở từ thanh đầu trang). Câu trả lời do máy chủ dựng từ dữ liệu; ở đây chỉ hiển thị, không tính thêm số nào.
import React, { useCallback, useEffect, useRef, useState } from 'react'
import { ChevronDown, Database, MessageCircle, PencilLine, RotateCcw, Send, ShieldAlert, Square, Trash2, X } from 'lucide-react'
import { ChatError, chatApi, type ChatAnswer, type Evidence } from '../lib/chatApi'
import { num } from './ui'

type Turn = { id: number; q: string; a?: ChatAnswer; err?: { message: string; code: string } }
type Server = { s: 'waking' | 'ready' | 'down'; asOf?: string; to?: string }

const SAMPLES = [
  'Ngày mai Gia Lai có nguy cơ cháy rừng không?',
  '3 ngày tới nơi nào ở Tây Nguyên nguy cơ cao nhất?',
  'Cà Mau từng có vụ cháy rừng nào?',
  'Mô hình dự báo đúng bao nhiêu phần trăm?',
  'Mai đốt nương ở Sơn La được không?',
]
const RISK_COLOR = ['', '#65A30D', '#A3B81F', '#D97706', '#DC2626', '#7F1D1D']
const WARN: Record<string, string> = {
  fire_use: 'Đã thêm cảnh báo dùng lửa',
  certainty: 'Đã thêm: chỉ là xác suất',
  urban: 'Đã thêm: số của cả ô lưới',
  active_fire: 'Báo cháy: gọi 114',
}
const TITLE: Record<string, string> = {
  query_location_risk: 'Nguy cơ theo địa điểm',
  query_top_risk_areas: 'Nơi nguy cơ cao nhất',
  lookup_historical_event: 'Danh mục vụ cháy đã ghi nhận',
  get_system_metrics: 'Số liệu đánh giá mô hình',
}
const TOPIC: Record<string, string> = { overview: 'Tổng quan', accuracy: 'Độ chính xác', thresholds: 'Ngưỡng cảnh báo', kiemlam: 'So với Kiểm lâm (mô phỏng)', regions: 'Theo vùng', press_events: 'Vụ cháy lên báo', definitions: 'Định nghĩa' }

const dmy = (s?: string | null) => (s ? `${s.slice(8, 10)}/${s.slice(5, 7)}/${s.slice(0, 4)}` : '')
const p100 = (p: number | '<0.1') => (p === '<0.1' ? 'dưới 0,1%' : `${num(p, Number.isInteger(p) ? 0 : 1)}%`)

function EvidenceCard({ e }: { e: Evidence }) {
  const d = e.data
  const grid = e.tool === 'query_location_risk' || e.tool === 'query_top_risk_areas'
  const kiemlam = d.topic === 'kiemlam' || d.topic === 'definitions'
  const facts = [
    e.as_of ? `Bản tin ${dmy(e.as_of)}` : d.kind === 'hindcast' ? 'Tính lại cho ngày đã qua' : null,
    e.model ? `Mô hình ${e.model}` : null,
    d.test_from ? `Tập kiểm tra ${dmy(d.test_from)}–${dmy(d.test_to)}` : null,
    e.tool === 'lookup_historical_event' ? 'Báo chí và vệ tinh, đối chiếu VIIRS' : null,
  ].filter(Boolean)
  const rows = d.status === 'ok' && (d.days?.length || d.top_cells?.length || d.events?.length)
  return (
    <details className="group rounded-xl border border-[#E5E7EB] bg-white" data-testid="evidence">
      <summary className={`flex list-none items-start gap-2 px-2.5 py-2 ${rows ? 'cursor-pointer' : 'pointer-events-none'}`} tabIndex={rows ? 0 : -1}>
        <Database className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#0B3D2E]" />
        <span className="min-w-0 flex-1 text-[11.5px] leading-snug text-[#4B5563]">
          <span className="font-bold text-[#1F2937]">
            {TITLE[e.tool] ?? 'Dữ liệu'}
            {d.topic ? `: ${TOPIC[d.topic] ?? d.topic}` : ''}
          </span>
          {facts.length > 0 && <span className="block">{facts.join(' · ')}</span>}
          {grid && d.status === 'ok' && <span className="block text-[#6B7280]">Mỗi ô lưới 0,1° rộng khoảng 11 km, không phải từng thửa rừng.</span>}
          {kiemlam && <span className="block text-[#92400E]">Số của Kiểm lâm là mô phỏng bằng chỉ số Nesterov, không phải bản tin chính thức.</span>}
        </span>
        {rows ? <ChevronDown className="mt-0.5 h-3.5 w-3.5 shrink-0 text-[#9CA3AF] transition-transform group-open:rotate-180" /> : null}
      </summary>
      {rows ? (
        <div className="border-t border-[#F0F1F3] px-2.5 py-2 text-[11.5px] text-[#374151]">
          {d.days && (
            <table className="w-full">
              <thead>
                <tr className="text-left text-[10.5px] text-[#6B7280]">
                  <th className="font-medium">Ngày</th>
                  <th className="text-right font-medium">Xác suất</th>
                  <th className="pl-3 font-medium">Mức</th>
                  <th className="text-right font-medium" title="Thứ hạng trong 2.793 ô rừng cả nước; số nhỏ là nguy cơ cao">Hạng</th>
                </tr>
              </thead>
              <tbody>
                {d.days.map((x) => (
                  <tr key={x.date} className="border-t border-[#F6F7F9]">
                    <td className="py-0.5">{dmy(x.date).slice(0, 5)}</td>
                    <td className="font-mono-num text-right font-semibold">{p100(x.p_pct)}</td>
                    <td className="pl-3">
                      <span className="mr-1 inline-block h-2 w-2 rounded-full" style={{ background: RISK_COLOR[x.level] }} />
                      {x.risk}
                    </td>
                    <td className="font-mono-num text-right">{num(x.rank)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
          {d.top_cells && (
            <ol className="space-y-0.5">
              {d.top_cells.map((x) => (
                <li key={x.no} className="flex justify-between gap-2">
                  <span className="min-w-0 truncate" title={`${x.lat}; ${x.lon}`}>
                    {x.no}. {x.near}
                    {x.date ? ` (${dmy(x.date).slice(0, 5)})` : ''}
                  </span>
                  <span className={`font-mono-num shrink-0 font-semibold ${x.alert ? 'text-[#C2410C]' : ''}`}>{p100(x.p_pct)}</span>
                </li>
              ))}
            </ol>
          )}
          {d.events && (
            <ul className="space-y-1">
              {d.events.map((x) => (
                <li key={x.event_id}>
                  <span className="font-semibold">{dmy(x.date)}</span> · nhóm {x.tier} · {x.place}
                </li>
              ))}
              {(d.total ?? 0) > d.events.length && <li className="text-[#6B7280]">Còn {num((d.total ?? 0) - d.events.length)} vụ khác, xem ở trang Tra cứu.</li>}
            </ul>
          )}
        </div>
      ) : null}
    </details>
  )
}

function Badge({ icon, tone, title, children }: { icon: React.ReactNode; tone: 'blue' | 'amber'; title: string; children: React.ReactNode }) {
  return (
    <span title={title} className={`inline-flex items-center gap-1 rounded-full px-2 py-0.5 text-[11px] font-semibold ring-1 ${tone === 'blue' ? 'bg-sky-50 text-sky-800 ring-sky-200' : 'bg-amber-50 text-amber-800 ring-amber-200'}`}>
      {icon}
      {children}
    </span>
  )
}

function Answer({ a, onPick, last }: { a: ChatAnswer; onPick: (q: string) => void; last: boolean }) {
  const picks = last ? a.evidence_card.flatMap((e) => e.data.candidates ?? e.data.suggestions ?? []).slice(0, 6) : []
  const urgent = a.warnings_added.includes('active_fire')
  // danh sách nơi trùng tên đã thành nút bấm thì không lặp lại trong chữ
  const text = picks.length && a.evidence_card.length === 1 && a.evidence_card[0].data.candidates ? a.answer.split('\n').filter((l) => !l.startsWith('- ')).join('\n') : a.answer
  return (
    <div className="space-y-1.5" data-testid="answer">
      <div className={`whitespace-pre-line break-words rounded-2xl rounded-tl-md px-3 py-2 text-[13px] leading-relaxed ${urgent ? 'bg-red-50 text-red-900 ring-1 ring-red-200' : 'bg-[#F3F4F6] text-[#1F2937]'}`}>{text}</div>
      {picks.length > 0 && (
        <div className="flex flex-col gap-1">
          {picks.map((c) => (
            <button key={c} type="button" onClick={() => onPick(c)} className="rounded-lg border border-[#D1D5DB] bg-white px-2.5 py-1 text-left text-[12px] font-medium text-[#0B3D2E] hover:bg-[#ECF5F1]">
              {c}
            </button>
          ))}
        </div>
      )}
      {(a.corrections.length > 0 || a.warnings_added.length > 0 || a.replaced) && (
        <div className="flex flex-wrap gap-1">
          {a.corrections.length > 0 && (
            <Badge icon={<PencilLine className="h-3 w-3" />} tone="blue" title={a.corrections.join('\n')}>Đã đọc lại nơi/ngày theo câu hỏi</Badge>
          )}
          {a.warnings_added.map((w) => (
            <Badge key={w} icon={<ShieldAlert className="h-3 w-3" />} tone="amber" title="Hệ thống tự gắn câu này theo quy tắc an toàn">{WARN[w] ?? 'Đã thêm cảnh báo'}</Badge>
          ))}
          {a.replaced && <Badge icon={<RotateCcw className="h-3 w-3" />} tone="blue" title="Câu của AI không khớp dữ liệu nên đã thay bằng câu dựng từ dữ liệu">Đã thay câu của AI</Badge>}
        </div>
      )}
      {a.corrections.length > 0 && <p className="px-1 text-[11px] leading-snug text-[#6B7280]">Đã chỉnh: {a.corrections.join('; ')}</p>}
      {a.evidence_card.filter((e) => e.status === 'ok').map((e, i) => <EvidenceCard key={i} e={e} />)}
      {a.evidence_card.length > 0 && (
        <p className="px-1 text-[11px] leading-snug text-[#6B7280]">Dựng thẳng từ dữ liệu VNFire, AI chỉ chọn mục cần tra · {num(a.sec, 1)} giây</p>
      )}
    </div>
  )
}

function Waiting({ server }: { server: Server['s'] }) {
  const [s, setS] = useState(0)
  useEffect(() => {
    const t0 = Date.now()
    const t = window.setInterval(() => setS(Math.floor((Date.now() - t0) / 1000)), 500)
    return () => window.clearInterval(t)
  }, [])
  const cold = server === 'waking'
  return (
    <div className="rounded-2xl rounded-tl-md bg-[#F3F4F6] px-3 py-2 text-[12.5px] text-[#4B5563]" role="status" data-testid="waiting">
      <div className="flex items-center gap-2">
        <span className="flex gap-1" aria-hidden>
          {[0, 1, 2].map((i) => <span key={i} className="h-1.5 w-1.5 animate-pulse rounded-full bg-[#0B3D2E]" style={{ animationDelay: `${i * 200}ms` }} />)}
        </span>
        <span>{cold ? 'Đang bật máy trợ lý' : 'Đang tra dữ liệu'}</span>
        <span className="font-mono-num ml-auto text-[11px]">{s} giây</span>
      </div>
      {cold && <p className="mt-1 text-[11.5px] leading-snug text-[#6B7280]">Máy tự tắt khi không ai hỏi nên lần đầu thường mất khoảng nửa phút. Câu hỏi của bạn đã được giữ lại.</p>}
    </div>
  )
}

export default function ChatDrawer({ open, onClose, v50Note = false }: { open: boolean; onClose: () => void; /** Người dùng đang chọn shared2: nhắc rằng trợ lý chỉ dùng v5.0. */ v50Note?: boolean }) {
  const [turns, setTurns] = useState<Turn[]>([])
  const [text, setText] = useState('')
  const [server, setServer] = useState<Server>({ s: 'waking' })
  const [busy, setBusy] = useState(false)
  const stop = useRef<AbortController | null>(null)
  const end = useRef<HTMLDivElement | null>(null)
  const input = useRef<HTMLTextAreaElement | null>(null)
  const lastAsk = useRef(0)

  // Mở ngăn là đánh thức máy trợ lý ngay, để người dùng gõ xong thì máy đã sẵn sàng.
  const wake = useCallback((signal: AbortSignal) => {
    setServer((x) => ({ ...x, s: 'waking' }))
    const tick = async (n: number): Promise<void> => {
      try {
        const h = await chatApi.health(signal)
        if (signal.aborted) return
        setServer({ s: h.status === 'ready' ? 'ready' : 'waking', asOf: h.as_of, to: h.forecast_to })
        if (h.status !== 'ready' && n < 40) window.setTimeout(() => !signal.aborted && void tick(n + 1), 1500)
      } catch {
        if (!signal.aborted) setServer({ s: 'down' })
      }
    }
    void tick(0)
  }, [])

  useEffect(() => {
    if (!open) return
    input.current?.focus()
    if (server.s === 'ready' && Date.now() - lastAsk.current < 110_000) return
    const ctl = new AbortController()
    wake(ctl.signal)
    return () => ctl.abort()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [open, wake])

  useEffect(() => {
    if (!open) return
    const onKey = (e: KeyboardEvent) => e.key === 'Escape' && onClose()
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [open, onClose])

  useEffect(() => {
    void end.current?.scrollIntoView({ block: 'end' }) // Chrome mới trả về Promise: không được để effect trả nó về cho React
  }, [turns, busy, open])
  useEffect(() => () => stop.current?.abort(), [])

  const ask = async (question: string, retry?: number) => {
    const q = question.trim().slice(0, 500)
    if (!q || busy) return
    const before = turns.filter((t) => t.id !== retry)
    const id = retry ?? Date.now()
    setTurns([...before, { id, q }])
    setText('')
    setBusy(true)
    if (Date.now() - lastAsk.current > 125_000 && turns.length) setServer((x) => ({ ...x, s: 'waking' })) // để lâu quá 2 phút thì máy đã tắt
    const ctl = new AbortController()
    stop.current = ctl
    const history = before.filter((t) => t.a).flatMap((t) => [{ role: 'user' as const, content: t.q }, { role: 'assistant' as const, content: t.a!.answer.slice(0, 1200) }])
    try {
      const a = await chatApi.ask([...history, { role: 'user', content: q }], ctl.signal)
      setTurns((ts) => ts.map((t) => (t.id === id ? { ...t, a } : t)))
      setServer((x) => ({ ...x, s: 'ready' }))
    } catch (e) {
      const err = e instanceof ChatError ? { message: e.message, code: e.code } : { message: 'Có lỗi khi hỏi trợ lý. Bạn thử lại nhé.', code: 'unknown' }
      setTurns((ts) => ts.map((t) => (t.id === id ? { ...t, err } : t)))
      if (err.code === 'offline') setServer({ s: 'down' })
    } finally {
      lastAsk.current = Date.now()
      setBusy(false)
      input.current?.focus()
    }
  }

  if (!open) return null
  const pill = { waking: ['bg-amber-300', 'Đang bật máy'], ready: ['bg-emerald-300', 'Sẵn sàng'], down: ['bg-red-300', 'Chưa kết nối'] }[server.s]
  return (
    <aside className="fixed bottom-0 right-0 top-0 z-[1000] flex w-[400px] max-w-full flex-col border-l border-[#E5E7EB] bg-white shadow-[-12px_0_32px_-12px_rgba(17,24,39,0.25)]" role="dialog" aria-label="Hỏi đáp VNFire">
      <header className="flex shrink-0 items-center gap-2.5 bg-[#0B3D2E] px-4 py-3 text-white">
        <MessageCircle className="h-5 w-5 text-[#FF6B35]" />
        <div className="min-w-0 flex-1">
          <h2 className="text-[15px] font-extrabold leading-tight">Hỏi đáp VNFire</h2>
          <p className="flex items-center gap-1.5 text-[11px] text-white/80" data-testid="server">
            <span className={`h-1.5 w-1.5 rounded-full ${pill[0]}`} />
            {pill[1]}
            {server.asOf && ` · Bản tin ${dmy(server.asOf).slice(0, 5)}, dự báo đến ${dmy(server.to).slice(0, 5)}`}
          </p>
        </div>
        {turns.length > 0 && !busy && (
          <button type="button" onClick={() => setTurns([])} className="rounded-lg p-1.5 hover:bg-white/15" aria-label="Xoá hội thoại" title="Xoá hội thoại">
            <Trash2 className="h-4 w-4" />
          </button>
        )}
        <button type="button" onClick={onClose} className="rounded-lg p-1.5 hover:bg-white/15" aria-label="Đóng hỏi đáp" title="Đóng (Esc)">
          <X className="h-5 w-5" />
        </button>
      </header>

      {v50Note && <p className="shrink-0 border-b border-[#FCD34D] bg-[#FFFBEB] px-3.5 py-1.5 text-[12px] leading-snug text-[#78350F]">Trợ lý trả lời bằng số liệu của <b>v5.0</b>, không dùng shared2.</p>}

      <div className="scroll-slim min-h-0 flex-1 space-y-3 overflow-y-auto px-3.5 py-3" aria-live="polite">
        {turns.length === 0 && (
          <div className="space-y-2.5">
            <p className="text-[13px] leading-relaxed text-[#374151]">
              Hỏi bằng tiếng Việt thường ngày về nguy cơ cháy rừng 7 ngày tới, các vụ cháy đã ghi nhận hoặc độ chính xác của mô hình. Nên ghi kèm địa điểm và ngày.
            </p>
            <div className="flex flex-col gap-1.5">
              {SAMPLES.map((s) => (
                <button key={s} type="button" onClick={() => void ask(s)} className="rounded-xl border border-[#E5E7EB] px-3 py-2 text-left text-[12.5px] font-medium text-[#0B3D2E] hover:border-[#0B3D2E]/40 hover:bg-[#ECF5F1]">
                  {s}
                </button>
              ))}
            </div>
            {server.s === 'waking' && <p className="text-[11.5px] leading-snug text-[#6B7280]">Máy trợ lý đang bật, lần đầu thường mất khoảng nửa phút. Bạn cứ gửi câu hỏi, hệ thống sẽ trả lời khi máy sẵn sàng.</p>}
          </div>
        )}
        {turns.map((t, i) => (
          <div key={t.id} className="space-y-2">
            <div className="ml-auto w-fit max-w-[85%] whitespace-pre-line break-words rounded-2xl rounded-tr-md bg-[#0B3D2E] px-3 py-2 text-[13px] leading-snug text-white">{t.q}</div>
            {t.a && <Answer a={t.a} onPick={(q) => void ask(q)} last={i === turns.length - 1 && !busy} />}
            {t.err && (
              <div className="rounded-2xl rounded-tl-md bg-red-50 px-3 py-2 text-[12.5px] leading-snug text-red-800 ring-1 ring-red-100" role="alert">
                {t.err.message}
                {i === turns.length - 1 && !busy && (
                  <button type="button" onClick={() => void ask(t.q, t.id)} className="mt-1.5 flex items-center gap-1 font-bold underline underline-offset-2">
                    <RotateCcw className="h-3 w-3" /> Hỏi lại
                  </button>
                )}
              </div>
            )}
            {!t.a && !t.err && <Waiting server={server.s} />}
          </div>
        ))}
        <div ref={end} />
      </div>

      <form
        className="shrink-0 border-t border-[#EEF0F3] px-3 pb-2 pt-2.5"
        onSubmit={(e) => {
          e.preventDefault()
          void ask(text)
        }}
      >
        <div className="flex items-end gap-2">
          <textarea
            ref={input}
            rows={2}
            maxLength={500}
            value={text}
            onChange={(e) => setText(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) {
                e.preventDefault()
                void ask(text)
              }
            }}
            placeholder="Ví dụ: Ngày mai Mường Nhé, Điện Biên có dễ cháy không?"
            aria-label="Câu hỏi"
            className="min-w-0 flex-1 resize-none rounded-xl border border-[#D1D5DB] px-3 py-2 text-[13px] leading-snug outline-none focus:border-[#0B3D2E] focus:ring-2 focus:ring-[#0B3D2E]/15"
          />
          {busy ? (
            <button type="button" onClick={() => stop.current?.abort()} className="rounded-xl bg-[#4B5563] p-2.5 text-white hover:bg-[#374151]" aria-label="Dừng" title="Dừng câu hỏi này">
              <Square className="h-4 w-4" />
            </button>
          ) : (
            <button type="submit" disabled={!text.trim()} className="rounded-xl bg-[#0B3D2E] p-2.5 text-white hover:bg-[#0F5640] disabled:opacity-35" aria-label="Gửi" title="Gửi (Enter)">
              <Send className="h-4 w-4" />
            </button>
          )}
        </div>
        <p className="mt-1.5 text-[11px] leading-snug text-[#6B7280]">
          Dự báo là xác suất, không phải khẳng định. <span className="font-semibold text-[#B91C1C]">Đang có cháy: gọi ngay 114.</span>
        </p>
      </form>
    </aside>
  )
}
