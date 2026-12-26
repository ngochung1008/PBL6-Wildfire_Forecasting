import { usePager } from '../v4/ui'
import React, { useEffect, useRef, useState } from 'react'
import {
  AlertOctagon,
  AlertTriangle,
  Camera,
  CheckCircle2,
  CircleSlash,
  Crosshair,
  Eye,
  Loader2,
  MapPin,
  Upload,
  Video,
  VideoOff,
} from 'lucide-react'

// Response of POST /api/v4/verify (vnfire/ops/multisource.py)
interface VerifySource {
  name: string
  kind: 'detection' | 'context'
  status: 'ran' | 'missing_input' | 'no_data' | 'error'
  finding: 'positive' | 'weak' | 'negative' | 'n/a'
  summary_vi: string
  needs: string[]
  reliability_vi: string
  details: Record<string, unknown>
}

interface VerifyResponse {
  input: {
    lat: number | null
    lon: number | null
    time_vn: string | null
    location_source: string
    time_source: string
    grid_id: string | null
  }
  verdict: {
    level: 'CONFIRMED' | 'SUSPECTED' | 'WATCH' | 'NO_EVIDENCE' | 'INSUFFICIENT'
    title_vi: string
    explanation_vi: string
    positive_detections: string[]
    weak_detections: string[]
    missing_sources: Array<{ source: string; needs: string[] }>
    rule_vi: string
  }
  sources: VerifySource[]
  elapsed_ms: number
}

const SOURCE_LABEL: Record<string, string> = {
  image: 'Ảnh (YOLO11s + ConvNeXt)',
  iot: 'Cảm biến khói IoT',
  satellite: 'Điểm nóng vệ tinh VIIRS / MODIS',
  aerosol: 'Khí dung CAMS (PM2.5)',
  v4: 'Dự báo nguy cơ', // 'v4' là khoá API; tên mô hình lấy từ bản tin (sourceTitle)
  landcover: 'Lớp phủ đất ~1 km',
  error: 'Lỗi nguồn dữ liệu',
}

const VERDICT_STYLE: Record<VerifyResponse['verdict']['level'], { cls: string; icon: React.ReactNode }> = {
  CONFIRMED: { cls: 'border-red-300 bg-red-50 text-red-800', icon: <AlertOctagon className="h-6 w-6" /> },
  SUSPECTED: { cls: 'border-orange-300 bg-orange-50 text-orange-800', icon: <AlertTriangle className="h-6 w-6" /> },
  WATCH: { cls: 'border-amber-300 bg-amber-50 text-amber-800', icon: <Eye className="h-6 w-6" /> },
  NO_EVIDENCE: { cls: 'border-emerald-300 bg-emerald-50 text-emerald-800', icon: <CheckCircle2 className="h-6 w-6" /> },
  INSUFFICIENT: { cls: 'border-slate-300 bg-slate-50 text-slate-700', icon: <CircleSlash className="h-6 w-6" /> },
}

const FINDING_BADGE: Record<string, { label: string; cls: string }> = {
  positive: { label: 'Dương tính', cls: 'bg-red-100 text-red-700 border-red-200' },
  weak: { label: 'Yếu / có thể', cls: 'bg-amber-100 text-amber-800 border-amber-200' },
  negative: { label: 'Âm tính', cls: 'bg-emerald-100 text-emerald-700 border-emerald-200' },
  missing_input: { label: 'Thiếu đầu vào', cls: 'bg-slate-100 text-slate-600 border-slate-200' },
  no_data: { label: 'Chưa có dữ liệu', cls: 'bg-slate-100 text-slate-600 border-slate-200' },
  error: { label: 'Lỗi', cls: 'bg-slate-100 text-slate-600 border-slate-200' },
}

/** Tên nguồn; dự báo kèm đúng mô hình đã phát hành bản tin đang xem (bản tin cũ có thể không phải v5.0). */
function sourceTitle(s: VerifySource): string {
  const model = s.name === 'v4' ? s.details.model_label : null
  return `${SOURCE_LABEL[s.name] ?? s.name}${typeof model === 'string' ? ` ${model}` : ''}`
}

/** Khung giờ đã quét điểm nóng vệ tinh, vd "24/12 14:00 → 25/12 20:00". Kết quả âm tính đã ghi khung giờ trong câu tóm tắt. */
function scanWindow(s: VerifySource): string | null {
  const w = s.details.window_vn
  if (s.name !== 'satellite' || s.finding !== 'positive' || !Array.isArray(w) || w.length !== 2) return null
  const [a, b] = w.map((x) => /^\d{4}-(\d{2})-(\d{2})[ T](\d{2}:\d{2})/.exec(String(x)))
  return a && b ? `${a[2]}/${a[1]} ${a[3]} → ${b[2]}/${b[1]} ${b[3]}` : null
}

function nowVnLocalInput(): string {
  // datetime-local value in Vietnam time (UTC+7), independent of the browser time zone
  const d = new Date(Date.now() + 7 * 3600 * 1000)
  return d.toISOString().slice(0, 16)
}

const SENSOR_EXAMPLE = JSON.stringify(
  { temperature_c: 41.5, humidity_pct: 22, tvoc_ppb: 1450, eco2_ppm: 1900, pm1_0: 160, pm2_5: 240 },
  null,
  2,
)

export const MultiSourceVerifyTab: React.FC = () => {
  const [imageBlob, setImageBlob] = useState<Blob | null>(null)
  const [imageName, setImageName] = useState('anh.jpg')
  const [previewUrl, setPreviewUrl] = useState<string | null>(null)
  const [camOn, setCamOn] = useState(false)
  const [lat, setLat] = useState('')
  const [lon, setLon] = useState('')
  const [locHint, setLocHint] = useState<'manual' | 'browser'>('manual')
  const [timeVn, setTimeVn] = useState(nowVnLocalInput())
  const [useExifTime, setUseExifTime] = useState(true)
  const [sensorOn, setSensorOn] = useState(false)
  const [sensorJson, setSensorJson] = useState(SENSOR_EXAMPLE)
  const [result, setResult] = useState<VerifyResponse | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const videoRef = useRef<HTMLVideoElement | null>(null)
  const streamRef = useRef<MediaStream | null>(null)
  const fileRef = useRef<HTMLInputElement | null>(null)

  useEffect(() => () => streamRef.current?.getTracks().forEach((t) => t.stop()), [])

  const startCam = async () => {
    setError(null)
    try {
      const s = await navigator.mediaDevices.getUserMedia({ video: { facingMode: 'environment' }, audio: false })
      streamRef.current = s
      if (videoRef.current) {
        videoRef.current.srcObject = s
        await videoRef.current.play()
      }
      setCamOn(true)
    } catch (e) {
      setError('Không mở được camera (trình duyệt chưa cho phép hoặc máy không có camera).')
    }
  }

  const stopCam = () => {
    streamRef.current?.getTracks().forEach((t) => t.stop())
    streamRef.current = null
    setCamOn(false)
  }

  const capture = () => {
    const v = videoRef.current
    if (!v || !v.videoWidth) return
    const c = document.createElement('canvas')
    c.width = v.videoWidth
    c.height = v.videoHeight
    c.getContext('2d')?.drawImage(v, 0, 0)
    c.toBlob(
      (b) => {
        if (!b) return
        setImageBlob(b)
        setImageName(`webcam_${Date.now()}.jpg`)
        setPreviewUrl(URL.createObjectURL(b))
        setTimeVn(nowVnLocalInput())
        setUseExifTime(false) // a webcam frame has no EXIF: its time is now
      },
      'image/jpeg',
      0.92,
    )
  }

  const pickFile = (f: File) => {
    setImageBlob(f)
    setImageName(f.name)
    setPreviewUrl(URL.createObjectURL(f))
    setUseExifTime(true)
  }

  const useBrowserLocation = () => {
    setError(null)
    if (!navigator.geolocation) {
      setError('Trình duyệt không hỗ trợ định vị.')
      return
    }
    navigator.geolocation.getCurrentPosition(
      (p) => {
        setLat(p.coords.latitude.toFixed(5))
        setLon(p.coords.longitude.toFixed(5))
        setLocHint('browser')
      },
      () => setError('Không lấy được vị trí (chưa cho phép định vị).'),
      { enableHighAccuracy: true, timeout: 15000 },
    )
  }

  const submit = async () => {
    setError(null)
    setLoading(true)
    setResult(null)
    try {
      const fd = new FormData()
      if (imageBlob) fd.append('file', imageBlob, imageName)
      if (lat.trim() && lon.trim()) {
        fd.append('lat', lat.trim())
        fd.append('lon', lon.trim())
        fd.append('location_hint', locHint)
      }
      if (!(imageBlob && useExifTime) && timeVn) fd.append('time_vn', timeVn)
      if (sensorOn && sensorJson.trim()) fd.append('sensor_json', sensorJson)
      const res = await fetch('/api/v4/verify', { method: 'POST', body: fd })
      const data = await res.json()
      if (!res.ok) throw new Error(data?.detail ? String(data.detail) : `HTTP ${res.status}`)
      setResult(data as VerifyResponse)
    } catch (e) {
      setError(e instanceof Error ? e.message : 'Lỗi xác minh.')
    } finally {
      setLoading(false)
    }
  }

  const imgDetails = result?.sources.find((s) => s.name === 'image' && s.status === 'ran')?.details as
    | { boxes?: Array<{ x: number; y: number; w: number; h: number; confidence: number }> }
    | undefined

  return (
    <div className="grid h-full min-h-0 grid-cols-[380px_minmax(0,1fr)] gap-3">
      <div className="flex min-h-0 flex-col gap-2 overflow-hidden rounded-lg border border-[#E2E8F0] bg-white p-3 text-sm">
        <div className="flex items-center gap-2 text-[13px] font-semibold"><Camera className="h-4 w-4 text-[#EF4444]" />1. Ảnh hiện trường (tuỳ chọn)</div>
        <div className="flex flex-wrap gap-2">
          {!camOn ? (
            <button onClick={startCam} className="flex items-center gap-1.5 rounded-md bg-[#059669] px-2.5 py-1 text-xs font-semibold text-white">
              <Video className="h-3.5 w-3.5" /> Bật camera
            </button>
          ) : (
            <>
              <button onClick={capture} className="flex items-center gap-1.5 rounded-md bg-[#EF4444] px-2.5 py-1 text-xs font-semibold text-white">
                <Camera className="h-3.5 w-3.5" /> Chụp
              </button>
              <button onClick={stopCam} className="flex items-center gap-1.5 rounded-md border border-[#CBD5E1] px-2.5 py-1 text-xs font-semibold">
                <VideoOff className="h-3.5 w-3.5" /> Tắt camera
              </button>
            </>
          )}
          <button onClick={() => fileRef.current?.click()} className="flex items-center gap-1.5 rounded-md border border-[#CBD5E1] px-2.5 py-1 text-xs font-semibold">
            <Upload className="h-3.5 w-3.5" /> Chọn ảnh
          </button>
          <input ref={fileRef} type="file" accept="image/*" className="hidden" onChange={(e) => e.target.files?.[0] && pickFile(e.target.files[0])} />
        </div>
        <video ref={videoRef} muted playsInline className={`max-h-36 w-full rounded-md bg-black object-contain ${camOn ? '' : 'hidden'}`} />
        {previewUrl && (
          <div className="relative mx-auto max-h-36">
            <img src={previewUrl} alt="ảnh xác minh" className="max-h-36 rounded-md object-contain" />
            {imgDetails?.boxes?.map((b, i) => (
              <div key={i} className="absolute border-2 border-red-500" style={{ left: `${b.x * 100}%`, top: `${b.y * 100}%`, width: `${b.w * 100}%`, height: `${b.h * 100}%` }} />
            ))}
          </div>
        )}
        <p className="text-[11px] text-[#64748B]">Ảnh điện thoại thường có GPS và giờ chụp (EXIF); để trống vị trí thì hệ thống tự đọc.</p>

        <div className="mt-1 flex items-center gap-2 border-t border-[#EEF2F7] pt-2 text-[13px] font-semibold"><MapPin className="h-4 w-4 text-[#EF4444]" />2. Vị trí và thời gian</div>
        <div className="grid grid-cols-2 gap-2">
          <input value={lat} onChange={(e) => { setLat(e.target.value); setLocHint('manual') }} placeholder="Vĩ độ, vd 12.68" className="rounded-md border border-[#CBD5E1] px-2 py-1 text-xs" />
          <input value={lon} onChange={(e) => { setLon(e.target.value); setLocHint('manual') }} placeholder="Kinh độ, vd 108.05" className="rounded-md border border-[#CBD5E1] px-2 py-1 text-xs" />
        </div>
        <div className="flex items-center gap-2">
          <input type="datetime-local" value={timeVn} onChange={(e) => { setTimeVn(e.target.value); setUseExifTime(false) }} className="min-w-0 flex-1 rounded-md border border-[#CBD5E1] px-2 py-1 text-xs" title="Thời điểm (giờ Việt Nam)" />
          <button onClick={useBrowserLocation} className="flex shrink-0 items-center gap-1 rounded-md border border-[#CBD5E1] px-2 py-1 text-xs font-semibold" title="Dùng vị trí hiện tại của máy">
            <Crosshair className="h-3.5 w-3.5" /> Vị trí máy
          </button>
        </div>
        {imageBlob && (
          <label className="flex items-center gap-2 text-[11px] text-[#64748B]">
            <input type="checkbox" checked={useExifTime} onChange={(e) => setUseExifTime(e.target.checked)} />
            Ưu tiên giờ chụp trong ảnh (EXIF) nếu có
          </label>
        )}

        <label className="mt-1 flex items-center gap-2 border-t border-[#EEF2F7] pt-2 text-[13px] font-semibold">
          <input type="checkbox" checked={sensorOn} onChange={(e) => setSensorOn(e.target.checked)} />
          3. Số đo cảm biến khói (tuỳ chọn)
        </label>
        {sensorOn ? (
          <textarea value={sensorJson} onChange={(e) => setSensorJson(e.target.value)} rows={4} className="w-full rounded-md border border-[#CBD5E1] p-1.5 font-mono text-[11px]" />
        ) : (
          <p className="text-[11px] text-[#64748B]">Không có cảm biến thì nguồn này được bỏ qua và ghi rõ trong kết quả.</p>
        )}

        <button onClick={submit} disabled={loading} className="mt-auto flex w-full items-center justify-center gap-2 rounded-md bg-[#059669] px-4 py-2 text-sm font-bold text-white disabled:opacity-60">
          {loading ? <Loader2 className="h-4 w-4 animate-spin" /> : <Eye className="h-4 w-4" />} Xác minh đa nguồn
        </button>
        {error && <div className="rounded-md border border-red-200 bg-red-50 p-2 text-xs text-red-700">{error}</div>}
      </div>

      <div className="flex min-h-0 flex-col gap-2 overflow-hidden">
        {!result && !loading && (
          <div className="rounded-lg border border-dashed border-[#CBD5E1] bg-white p-6 text-center text-sm text-[#64748B]">
            Chọn ảnh và/hoặc vị trí rồi bấm <b>Xác minh đa nguồn</b>. Mỗi nguồn chạy độc lập. Kết luận chung chỉ dựa trên các nguồn
            phát hiện (ảnh, vệ tinh, cảm biến, khí dung); dự báo nguy cơ (v5.0 + NWP) và lớp phủ đất chỉ là bối cảnh. Cần ≥ 2 nguồn phát hiện độc lập
            mới kết luận xác nhận cháy.
          </div>
        )}
        {result && <VerifyResult result={result} />}
      </div>
    </div>
  )
}

function VerifyResult({ result }: { result: VerifyResponse }) {
  const pager = usePager(result.sources, 6)
  return (
    <>
      <div className={`shrink-0 rounded-lg border-2 px-4 py-2 ${VERDICT_STYLE[result.verdict.level].cls}`}>
        <div className="flex items-center gap-2 text-lg font-extrabold">
          {VERDICT_STYLE[result.verdict.level].icon}
          {result.verdict.title_vi}
        </div>
        <p className="mt-1 line-clamp-2 text-sm leading-snug">{result.verdict.explanation_vi}</p>
        <p className="mt-1 truncate text-[11px] opacity-80" title={result.verdict.rule_vi}>
          Quy tắc: {result.verdict.rule_vi} · Vị trí: {result.input.lat != null ? `${result.input.lat.toFixed(4)}, ${result.input.lon?.toFixed(4)} (${result.input.location_source})` : 'không có'} ·
          {' '}{result.input.time_vn ?? '—'} ({result.input.time_source}) · ô {result.input.grid_id ?? '—'} · {result.elapsed_ms} ms
        </p>
      </div>
      <div className="grid min-h-0 flex-1 grid-cols-3 grid-rows-2 gap-2">
        {pager.view.map((s, i) => {
          const badge = FINDING_BADGE[s.status === 'ran' ? s.finding : s.status] ?? FINDING_BADGE.no_data
          const win = scanWindow(s)
          return (
            <div key={i} className="flex min-h-0 flex-col overflow-hidden rounded-lg border border-[#E2E8F0] bg-white p-3">
              <div className="flex items-start justify-between gap-2">
                <div>
                  <div className="text-[13px] font-bold">{sourceTitle(s)}</div>
                  <div className="text-[10px] uppercase tracking-wide text-[#94A3B8]">{s.kind === 'detection' ? 'Phát hiện' : 'Bối cảnh'}</div>
                </div>
                <span className={`whitespace-nowrap rounded-full border px-2 py-0.5 text-[11px] font-semibold ${badge.cls}`}>{badge.label}</span>
              </div>
              <p className="mt-1 line-clamp-4 shrink-0 text-xs leading-snug text-[#1E293B]" title={s.summary_vi}>{s.summary_vi}</p>
              {win && (
                <p className="mt-1 shrink-0 truncate text-[11px] text-[#64748B]" title="Khung giờ quét: chỉ tính điểm nóng vệ tinh từ 24 giờ trước đến 6 giờ sau thời điểm cần xác minh (giờ Việt Nam).">
                  Quét: <span className="font-medium text-[#1E293B]">{win}</span>
                </p>
              )}
              {s.needs.length > 0 && <p className="mt-1 line-clamp-2 text-[11px] text-[#64748B]">Cần: {s.needs.join('; ')}</p>}
              {s.reliability_vi && <p className={`mt-auto border-t border-[#EEF2F7] pt-1 text-[11px] text-[#64748B] ${win ? 'line-clamp-1' : 'line-clamp-2'}`} title={s.reliability_vi}>Độ tin cậy: {s.reliability_vi}</p>}
            </div>
          )
        })}
      </div>
      {result.sources.length > 6 && <div className="shrink-0">{pager.bar}</div>}
    </>
  )
}
