import React, { useEffect, useRef, useState } from 'react'
import {
  AlertOctagon,
  AlertTriangle,
  Camera,
  CheckCircle2,
  Clock,
  Image as ImageIcon,
  ShieldCheck,
  Sparkles,
  Upload,
} from 'lucide-react'
import { ALERT_META, api, fmtPct } from '../lib/api'
import type { SmokeAnalyzeResponse, SmokeSampleItem } from '../types/api'

const SAMPLE_BADGE: Record<
  SmokeSampleItem['category'],
  { label: string; cls: string }
> = {
  SMOKE_POSITIVE: { label: 'Khói Cháy Rừng', cls: 'bg-orange-50 text-[#EA580C] border-orange-200' },
  FIRE_POSITIVE: { label: 'Lửa & Khói Dày', cls: 'bg-red-50 text-[#DC2626] border-red-200' },
  HARD_NEGATIVE: { label: 'Sương Mù (Đối chứng)', cls: 'bg-emerald-50 text-[#059669] border-emerald-200' },
}

export const SmokeVerifyTab: React.FC = () => {
  const [samples, setSamples] = useState<SmokeSampleItem[]>([])
  const [previewUrl, setPreviewUrl] = useState<string | null>(null)
  const [result, setResult] = useState<SmokeAnalyzeResponse | null>(null)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [activeSampleId, setActiveSampleId] = useState<string | null>(null)

  const fileInputRef = useRef<HTMLInputElement | null>(null)

  useEffect(() => {
    api
      .getSmokeSamples()
      .then((res) => setSamples(res.samples || []))
      .catch(() => {
        // Ignore if samples unavailable
      })
  }, [])

  const handleAnalyzeFile = async (file: File) => {
    setError(null)
    setLoading(true)
    setActiveSampleId(null)
    const objUrl = URL.createObjectURL(file)
    setPreviewUrl(objUrl)
    try {
      const res = await api.analyzeSmokeFile(file)
      setResult(res)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Lỗi phân tích ảnh khói.')
    } finally {
      setLoading(false)
    }
  }

  const handleAnalyzeSample = async (sample: SmokeSampleItem) => {
    setError(null)
    setLoading(true)
    setActiveSampleId(sample.id)
    setPreviewUrl(sample.image_url)
    try {
      const res = await api.analyzeSmokeSample(sample.id)
      setResult(res)
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Lỗi phân tích ảnh mẫu.')
    } finally {
      setLoading(false)
    }
  }

  const alertMeta = result ? ALERT_META[result.alert_level] : ALERT_META.NORMAL

  const tone = result
    ? result.alert_level === 'CRITICAL'
      ? 'border-red-200 bg-red-50 text-red-950'
      : result.alert_level === 'WARNING'
        ? 'border-orange-200 bg-orange-50 text-orange-950'
        : 'border-emerald-200 bg-emerald-50 text-emerald-950'
    : ''
  const meters: Array<[string, number, string]> = result
    ? [
        ['Xác suất khói', result.smoke_prob, '#EA580C'],
        ['Xác suất lửa', result.flame_prob, '#DC2626'],
        ['Nền rừng xanh', result.forest_bg_fraction, '#059669'],
      ]
    : []

  // Bố cục 3 cột cố định, vừa một màn hình: ảnh vào · ảnh có khung nhận diện · kết quả
  return (
    <div className="grid h-full min-h-0 grid-cols-[300px_minmax(0,1fr)_330px] gap-3">
      <div className="flex min-h-0 flex-col gap-2 overflow-hidden rounded-lg border border-[#E2E8F0] bg-white p-3">
        <div className="flex items-center gap-2 text-[13px] font-semibold"><Camera className="h-4 w-4 text-[#EF4444]" />Ảnh camera trạm / flycam</div>
        <div
          onClick={() => fileInputRef.current?.click()}
          onDragOver={(e) => e.preventDefault()}
          onDrop={(e) => {
            e.preventDefault()
            const f = e.dataTransfer.files?.[0]
            if (f) void handleAnalyzeFile(f)
          }}
          className="flex cursor-pointer flex-col items-center justify-center rounded-md border-2 border-dashed border-[#CBD5E1] bg-[#F8FAFC] px-3 py-4 text-center hover:border-[#EF4444]"
        >
          <Upload className="h-5 w-5" />
          <div className="mt-1 text-xs font-semibold">Kéo thả hoặc bấm để chọn ảnh</div>
          <div className="text-[11px] text-[#64748B]">JPG, PNG, WEBP</div>
          <input
            ref={fileInputRef}
            type="file"
            accept="image/*"
            className="hidden"
            onChange={(e) => {
              const f = e.target.files?.[0]
              if (f) void handleAnalyzeFile(f)
            }}
          />
        </div>
        <div className="mt-1 flex items-center gap-2 border-t border-[#EEF2F7] pt-2 text-[13px] font-semibold">
          <Sparkles className="h-4 w-4 text-[#EF4444]" />Ảnh minh hoạ (tổng hợp, không phải ảnh thật)
        </div>
        <div className="flex min-h-0 flex-col gap-2">
          {samples.slice(0, 3).map((sample) => {
            const active = activeSampleId === sample.id
            const badge = SAMPLE_BADGE[sample.category]
            return (
              <button
                key={sample.id}
                type="button"
                disabled={loading}
                onClick={() => void handleAnalyzeSample(sample)}
                className={`flex w-full items-center gap-2 rounded-md border p-1.5 text-left ${active ? 'border-[#EF4444] bg-red-50/40' : 'border-[#E2E8F0] hover:border-[#EF4444]/60'}`}
              >
                <img src={sample.image_url} alt={sample.title} className="h-12 w-16 shrink-0 rounded object-cover" />
                <div className="min-w-0">
                  <span className={`inline-block rounded border px-1.5 text-[10px] font-bold ${badge.cls}`}>{badge.label}</span>
                  <div className="truncate text-xs font-semibold">{sample.title}</div>
                </div>
              </button>
            )
          })}
        </div>
        <p className="mt-auto text-[11px] leading-snug text-[#64748B]">
          Tổ hợp YOLO11s + ConvNeXt-Small (nhánh 02a). Mô-đun xác thực hiện trường độc lập, không trộn vào lưới vệ tinh.
        </p>
      </div>

      <div className="flex min-h-0 items-center justify-center overflow-hidden rounded-lg border border-[#E2E8F0] bg-[#059669]">
        {previewUrl ? (
          <div className="relative max-h-full">
            <img src={previewUrl} alt="Ảnh phân tích khói" className="block max-h-[calc(100vh-110px)] max-w-full object-contain" />
            {!loading &&
              result?.boxes?.map((box, idx) => (
                <div
                  key={idx}
                  style={{ left: `${box.x * 100}%`, top: `${box.y * 100}%`, width: `${box.w * 100}%`, height: `${box.h * 100}%` }}
                  className="pointer-events-none absolute rounded border-2 border-[#EA580C] bg-orange-500/20"
                >
                  <span className="absolute -top-6 left-0 whitespace-nowrap rounded bg-[#EA580C] px-2 py-0.5 text-[11px] font-bold text-white">
                    {box.label} · {(box.confidence * 100).toFixed(1)}%
                  </span>
                </div>
              ))}
            {loading && (
              <div className="absolute inset-0 flex items-center justify-center bg-black/60">
                <div className="rounded-md bg-white px-4 py-2 text-sm font-bold">Đang nhận diện…</div>
              </div>
            )}
          </div>
        ) : (
          <div className="text-center text-[#CBD5E1]">
            <ImageIcon className="mx-auto mb-2 h-10 w-10 opacity-60" />
            <div className="text-sm font-semibold">Chưa có ảnh</div>
            <div className="text-xs opacity-80">Chọn ảnh minh hoạ hoặc tải ảnh hiện trường ở cột trái.</div>
          </div>
        )}
      </div>

      <div className="flex min-h-0 flex-col gap-2 overflow-hidden">
        {error && <div className="rounded-md border border-red-200 bg-red-50 p-2 text-xs text-[#DC2626]">{error}</div>}
        {result ? (
          <>
            <div className={`rounded-lg border px-3 py-2 ${tone}`}>
              <div className="flex items-center gap-2 text-[11px] font-semibold opacity-80">
                {result.alert_level === 'CRITICAL' ? <AlertOctagon className="h-4 w-4" /> : result.alert_level === 'WARNING' ? <AlertTriangle className="h-4 w-4" /> : <CheckCircle2 className="h-4 w-4" />}
                Kết luận · {alertMeta.labelVi}
              </div>
              <div className="text-sm font-bold leading-snug">
                {result.smoke_detected ? 'Phát hiện cột khói / đám cháy — cần xác minh khẩn' : 'Không thấy khói cháy — đã loại báo động giả sương mù'}
              </div>
            </div>
            <div className="rounded-lg border border-[#E2E8F0] bg-white px-3 py-2">
              {meters.map(([label, v, color]) => (
                <div key={label} className="py-0.5">
                  <div className="flex justify-between text-xs"><span>{label}</span><b className="font-mono-num" style={{ color }}>{fmtPct(v, 1)}</b></div>
                  <div className="h-1.5 w-full rounded-full bg-[#E2E8F0]"><div className="h-full rounded-full" style={{ width: `${Math.min(100, v * 100)}%`, background: color }} /></div>
                </div>
              ))}
            </div>
            <div className="min-h-0 rounded-lg border border-[#E2E8F0] bg-white px-3 py-2 text-xs leading-snug">
              <div className="font-semibold">Diễn giải</div>
              <p className="line-clamp-6" title={result.explanation_vi}>{result.explanation_vi}</p>
            </div>
            {result.ranger_action_vi && (
              <div className={`rounded-lg border px-3 py-2 text-xs leading-snug ${tone}`}>
                <div className="font-semibold">Khuyến nghị cho Kiểm lâm</div>
                <p className="line-clamp-5" title={result.ranger_action_vi}>{result.ranger_action_vi}</p>
              </div>
            )}
            <div className="mt-auto flex justify-between text-[11px] text-[#64748B]">
              <span className="flex items-center gap-1"><ShieldCheck className="h-3.5 w-3.5" />{result.model_used}</span>
              <span className="flex items-center gap-1 font-mono-num"><Clock className="h-3.5 w-3.5" />{result.inference_ms} ms</span>
            </div>
          </>
        ) : (
          <div className="rounded-lg border border-dashed border-[#CBD5E1] bg-white p-4 text-center text-xs text-[#64748B]">
            Kết quả nhận diện hiện ở đây: xác suất khói, lửa, nền rừng, diễn giải và khuyến nghị.
          </div>
        )}
      </div>
    </div>
  )
}
