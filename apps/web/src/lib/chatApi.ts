// Client cho trợ lý hỏi đáp (app riêng `vnfire-chat-api`, không dùng chung máy chủ với web). Máy trợ lý tắt khi không ai hỏi,
// nên lần gọi đầu có thể mất vài chục giây. Mọi lỗi đều thành ChatError với câu tiếng Việt hiển thị được.

export const CHAT_API_URL: string = (
  ((import.meta as unknown as { env?: Record<string, string> }).env?.VITE_CHAT_API_URL) || 'https://phamngochung02122005--vnfire-chat.us-east.modal.run'
).replace(/\/$/, '')

export interface ChatDay {
  date: string
  p_pct: number | '<0.1'
  rank: number
  level: number
  risk: string
  alert: boolean
  threshold_pct: number
  alert_cells?: number
}

export interface EvidenceData {
  status?: string
  location?: { name: string; note?: string }
  scope?: string
  n_cells?: number
  kind?: 'forecast' | 'hindcast'
  days?: ChatDay[]
  area?: string
  from?: string
  to?: string
  alert_cells?: number
  top_cells?: Array<{ no: number; near: string; lat: number; lon: number; date?: string; p_pct: number | '<0.1'; risk: string; alert: boolean }>
  query?: string
  total?: number
  by_tier?: Record<string, number>
  events?: Array<{ event_id: string; date: string; tier: string; place: string; province?: string; area_ha?: number; satellite: string }>
  topic?: string
  test_from?: string
  test_to?: string
  test_days?: number
  baseline?: string
  candidates?: string[]
  suggestions?: string[]
  message?: string
  [k: string]: unknown
}

export interface Evidence {
  tool: 'query_location_risk' | 'query_top_risk_areas' | 'lookup_historical_event' | 'get_system_metrics' | string
  args: Record<string, unknown>
  status?: string
  as_of?: string | null
  model?: string | null
  data: EvidenceData
}

export interface ChatAnswer {
  answer: string
  evidence_card: Evidence[]
  corrections: string[]
  replaced: boolean
  warnings_added: string[]
  verified: boolean
  mode?: string
  sec: number
}

export interface ChatHealth {
  status: 'ready' | 'starting'
  as_of: string
  forecast_to: string
}

export class ChatError extends Error {
  constructor(message: string, readonly code: string) {
    super(message)
  }
}

const OFFLINE = 'Chưa kết nối được trợ lý. Bạn thử lại sau ít phút nhé; các trang khác của VNFire vẫn dùng bình thường.'

async function call<T>(path: string, timeoutMs: number, init: RequestInit = {}, outer?: AbortSignal): Promise<T> {
  const ctl = new AbortController()
  const stop = () => ctl.abort()
  const timer = window.setTimeout(stop, timeoutMs)
  outer?.addEventListener('abort', stop)
  try {
    const res = await fetch(CHAT_API_URL + path, { ...init, signal: ctl.signal })
    const body = (await res.json().catch(() => null)) as (T & { error?: { code: string; message: string } }) | null
    if (body?.error) throw new ChatError(body.error.message, body.error.code)
    if (!res.ok || !body) throw new ChatError(OFFLINE, 'offline')
    return body
  } catch (e) {
    if (e instanceof ChatError) throw e
    if (outer?.aborted) throw new ChatError('Đã dừng câu hỏi này.', 'stopped')
    if (ctl.signal.aborted) throw new ChatError('Trợ lý trả lời quá lâu nên đã dừng chờ. Bạn bấm Hỏi lại, lần sau thường nhanh hơn vì máy đã bật.', 'timeout')
    throw new ChatError(OFFLINE, 'offline')
  } finally {
    window.clearTimeout(timer)
    outer?.removeEventListener('abort', stop)
  }
}

export const chatApi = {
  health: (signal?: AbortSignal) => call<ChatHealth>('/health', 90_000, {}, signal),
  ask: (messages: Array<{ role: 'user' | 'assistant'; content: string }>, signal?: AbortSignal) =>
    call<ChatAnswer>('/chat', 100_000, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ messages: messages.slice(-7) }) }, signal),
}
