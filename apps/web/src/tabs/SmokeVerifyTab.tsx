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
  SMOKE_POSITIVE: { label: 'Khói Cháy Rừng', cls: 'bg-orange-50 text-[#C2410C] border-orange-200' },
  FIRE_POSITIVE: { label: 'Lửa & Khói Dày', cls: 'bg-red-50 text-[#B91C1C] border-red-200' },
  HARD_NEGATIVE: { label: 'Sương Mù (Đối chứng)', cls: 'bg-emerald-50 text-[#15803D] border-emerald-200' },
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

  return (
    <div className="grid grid-cols-1 gap-6 xl:grid-cols-[460px_minmax(0,1fr)]">
      {/* Left Column */}
      <div className="space-y-5">
        <div className="rounded-2xl border border-[#E2E6DF] bg-white p-5 shadow-[0_1px_3px_rgba(22,48,38,0.06)]">
          <div className="flex items-center gap-2 text-base font-bold text-[#163026]">
            <Camera className="h-5 w-5 text-[#D97706]" />
            <span>Tải ảnh Camera Trạm / Flycam Hiện trường</span>
          </div>
          <p className="mt-1.5 text-sm leading-relaxed text-slate-600">
            Gửi ảnh trực tiếp tới máy chủ để phân tích cột khói và lõi lửa bằng tổ hợp Nhánh 02a.
          </p>

          <div
            onClick={() => fileInputRef.current?.click()}
            onDragOver={(e) => e.preventDefault()}
            onDrop={(e) => {
              e.preventDefault()
              const f = e.dataTransfer.files?.[0]
              if (f) void handleAnalyzeFile(f)
            }}
            className="mt-4 flex cursor-pointer flex-col items-center justify-center rounded-2xl border-2 border-dashed border-[#CBD3C7] bg-[#F9FAF7] px-5 py-8 text-center transition-all hover:border-[#D97706] hover:bg-amber-50/40"
          >
            <div className="flex h-12 w-12 items-center justify-center rounded-2xl bg-[#163026] text-white shadow-sm">
              <Upload className="h-5 w-5" />
            </div>
            <div className="mt-3 text-sm font-bold text-[#163026]">
              Kéo thả ảnh vào đây hoặc bấm để chọn tệp
            </div>
            <div className="mt-1 text-[13px] text-slate-500">Hỗ trợ JPG, PNG, WEBP (Camera tháp canh / Drone)</div>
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
        </div>

        {/* 3 Real Dataset Samples */}
        <div className="rounded-2xl border border-[#E2E6DF] bg-white p-5 shadow-[0_1px_3px_rgba(22,48,38,0.06)]">
          <div className="flex items-center justify-between">
            <div className="flex items-center gap-2 text-base font-bold text-[#163026]">
              <Sparkles className="h-5 w-5 text-[#D97706]" />
              <span>3 Ảnh Mẫu Thực tế (Kiểm thử nhanh)</span>
            </div>
            <span className="rounded-full border border-[#E2E6DF] bg-[#F5F6F2] px-3 py-0.5 text-xs font-semibold text-slate-700">
              Tập mẫu 02a
            </span>
          </div>
          <p className="mt-1.5 text-sm leading-relaxed text-slate-600">
            Bấm trực tiếp vào một thẻ ảnh mẫu để kiểm chứng nhận diện khói và lọc sương mù.
          </p>

          <div className="mt-4 space-y-3">
            {samples.map((sample) => {
              const active = activeSampleId === sample.id
              const badge = SAMPLE_BADGE[sample.category]
              return (
                <button
                  key={sample.id}
                  type="button"
                  disabled={loading}
                  onClick={() => void handleAnalyzeSample(sample)}
                  className={`group flex w-full items-center gap-3.5 rounded-2xl border p-3 text-left transition-all duration-150 ${
                    active
                      ? 'border-[#D97706] bg-amber-50/40 ring-1 ring-[#D97706]/40 shadow-sm'
                      : 'border-[#E2E6DF] bg-white hover:border-[#D97706]/70 hover:shadow-sm'
                  }`}
                >
                  <div className="relative h-20 w-28 shrink-0 overflow-hidden rounded-xl border border-[#E2E6DF] bg-slate-900">
                    <img
                      src={sample.image_url}
                      alt={sample.title}
                      className="h-full w-full object-cover transition-transform duration-300 group-hover:scale-105"
                    />
                  </div>
                  <div className="min-w-0 flex-1">
                    <span
                      className={`inline-block rounded-md border px-2.5 py-0.5 text-xs font-bold ${badge.cls}`}
                    >
                      {badge.label}
                    </span>
                    <div className="mt-1.5 truncate text-sm font-bold text-[#163026] group-hover:text-[#C2410C]">
                      {sample.title}
                    </div>
                    <p className="mt-0.5 line-clamp-2 text-[13px] leading-relaxed text-slate-600">
                      {sample.description}
                    </p>
                  </div>
                </button>
              )
            })}
          </div>
        </div>
      </div>

      {/* Right Column */}
      <div className="rounded-2xl border border-[#E2E6DF] bg-white p-6 shadow-[0_1px_3px_rgba(22,48,38,0.06)]">
        <div className="flex flex-wrap items-center justify-between gap-3 border-b border-[#E2E6DF] pb-4">
          <div>
            <h2 className="text-lg font-bold text-[#163026]">
              Kết quả Phân tích Tổ hợp YOLO11s + ConvNeXt-Small
            </h2>
            <p className="text-sm text-slate-600 mt-0.5">
              Mô-đun xác thực hiện trường độc lập — không trộn dữ liệu giả lập vào lưới vệ tinh.
            </p>
          </div>
          {result && (
            <span
              className={`inline-flex items-center gap-2 rounded-full border px-4 py-1.5 text-sm font-bold ${alertMeta.bg} ${alertMeta.text} ${alertMeta.border}`}
            >
              <span className={`h-2.5 w-2.5 rounded-full ${alertMeta.dot}`} />
              {alertMeta.labelVi}
            </span>
          )}
        </div>

        {error && (
          <div className="mt-4 rounded-xl border border-red-200 bg-red-50 p-3.5 text-sm font-medium text-[#B91C1C]">
            {error}
          </div>
        )}

        {/* Verdict Hero Banner */}
        {result && (
          <div
            className={`mt-4 flex flex-wrap items-center justify-between gap-3 rounded-2xl border px-4 py-4 ${
              result.alert_level === 'CRITICAL'
                ? 'border-red-200 bg-red-50/70 text-red-950'
                : result.alert_level === 'WARNING'
                  ? 'border-orange-200 bg-orange-50/70 text-orange-950'
                  : 'border-emerald-200 bg-emerald-50/70 text-emerald-950'
            }`}
          >
            <div className="flex items-center gap-3.5">
              <div
                className={`flex h-11 w-11 shrink-0 items-center justify-center rounded-full text-white ${
                  result.alert_level === 'CRITICAL'
                    ? 'bg-[#B91C1C]'
                    : result.alert_level === 'WARNING'
                      ? 'bg-[#C2410C]'
                      : 'bg-[#15803D]'
                }`}
              >
                {result.alert_level === 'CRITICAL' ? (
                  <AlertOctagon className="h-5 w-5" />
                ) : result.alert_level === 'WARNING' ? (
                  <AlertTriangle className="h-5 w-5" />
                ) : (
                  <CheckCircle2 className="h-5 w-5" />
                )}
              </div>
              <div>
                <div className="text-[13px] font-semibold opacity-80">Kết luận Xác thực Hiện trường</div>
                <div className="text-base font-bold">
                  {result.smoke_detected
                    ? 'Phát hiện cột khói / đám cháy rừng — Cần xác minh khẩn'
                    : 'An toàn — Đã khóa báo động giả sương mù'}
                </div>
              </div>
            </div>
            <div className="font-mono-num text-right">
              <div className="text-[13px] font-semibold opacity-75">Xác suất Khói</div>
              <div className={`text-2xl font-extrabold leading-none ${alertMeta.text}`}>
                {fmtPct(result.smoke_prob, 1)}
              </div>
            </div>
          </div>
        )}

        {/* Image Stage with Bounding Boxes */}
        <div className="mt-4">
          {previewUrl ? (
            <div className="relative overflow-hidden rounded-2xl border border-[#E2E6DF] bg-slate-900">
              <img
                src={previewUrl}
                alt="Preview phân tích khói"
                className="mx-auto max-h-[380px] w-full object-contain"
              />
              {!loading &&
                result?.boxes?.map((box, idx) => (
                  <div
                    key={idx}
                    style={{
                      left: `${box.x * 100}%`,
                      top: `${box.y * 100}%`,
                      width: `${box.w * 100}%`,
                      height: `${box.h * 100}%`,
                    }}
                    className="pointer-events-none absolute rounded-lg border-2 border-[#EA580C] bg-orange-500/20"
                  >
                    <span className="absolute -top-7 left-0 whitespace-nowrap rounded-md bg-[#C2410C] px-2.5 py-0.5 text-xs font-bold text-white shadow-sm">
                      {box.label} · {(box.confidence * 100).toFixed(1)}%
                    </span>
                  </div>
                ))}
              {loading && (
                <div className="absolute inset-0 flex items-center justify-center bg-slate-900/65 backdrop-blur-xs">
                  <div className="rounded-xl bg-white px-5 py-3 text-sm font-bold text-[#163026] shadow-lg">
                    Đang chạy suy luận YOLO11s + ConvNeXt-Small...
                  </div>
                </div>
              )}
            </div>
          ) : (
            <div className="flex h-[340px] flex-col items-center justify-center rounded-2xl border border-[#E2E6DF] bg-[#F9FAF7] text-center text-slate-500">
              <ImageIcon className="h-11 w-11 mb-3 opacity-60" />
              <div className="text-base font-bold text-[#163026]">Chưa có ảnh được chọn</div>
              <div className="mt-1 text-sm text-slate-600">
                Chọn 1 trong 3 ảnh mẫu thực tế bên trái hoặc tải lên ảnh hiện trường để bắt đầu.
              </div>
            </div>
          )}
        </div>

        {/* Metrics & Action Guidance */}
        {result && (
          <div className="mt-5 space-y-4">
            <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
              <div className="rounded-xl border border-[#E2E6DF] bg-[#F9FAF7] p-4">
                <div className="text-[13px] font-semibold text-slate-600">Xác suất Khói</div>
                <div className="font-mono-num mt-1 text-2xl font-extrabold text-[#C2410C]">
                  {fmtPct(result.smoke_prob, 1)}
                </div>
                <div className="mt-2 h-2 w-full overflow-hidden rounded-full bg-[#E2E6DF]">
                  <div
                    className="h-full rounded-full bg-[#C2410C]"
                    style={{ width: `${Math.min(100, result.smoke_prob * 100)}%` }}
                  />
                </div>
              </div>

              <div className="rounded-xl border border-[#E2E6DF] bg-[#F9FAF7] p-4">
                <div className="text-[13px] font-semibold text-slate-600">Xác suất Lửa</div>
                <div className="font-mono-num mt-1 text-2xl font-extrabold text-[#B91C1C]">
                  {fmtPct(result.flame_prob, 1)}
                </div>
                <div className="mt-2 h-2 w-full overflow-hidden rounded-full bg-[#E2E6DF]">
                  <div
                    className="h-full rounded-full bg-[#B91C1C]"
                    style={{ width: `${Math.min(100, result.flame_prob * 100)}%` }}
                  />
                </div>
              </div>

              <div className="rounded-xl border border-[#E2E6DF] bg-[#F9FAF7] p-4">
                <div className="text-[13px] font-semibold text-slate-600">Tỷ lệ Nền Rừng Xanh</div>
                <div className="font-mono-num mt-1 text-2xl font-extrabold text-[#15803D]">
                  {fmtPct(result.forest_bg_fraction, 1)}
                </div>
                <div className="mt-2 h-2 w-full overflow-hidden rounded-full bg-[#E2E6DF]">
                  <div
                    className="h-full rounded-full bg-[#15803D]"
                    style={{ width: `${Math.min(100, result.forest_bg_fraction * 100)}%` }}
                  />
                </div>
              </div>
            </div>

            <div className="rounded-xl border border-[#E2E6DF] bg-[#F9FAF7] p-4 text-sm leading-relaxed text-slate-700">
              <div className="font-bold text-[#163026]">Diễn giải chuyên môn AI:</div>
              <p className="mt-1">{result.explanation_vi}</p>
            </div>

            {result.ranger_action_vi && (
              <div
                className={`flex items-start gap-3 rounded-xl border p-4 text-sm leading-relaxed ${
                  result.alert_level === 'CRITICAL'
                    ? 'border-red-200 bg-red-50/70 text-red-950'
                    : result.alert_level === 'WARNING'
                      ? 'border-orange-200 bg-orange-50/70 text-orange-950'
                      : 'border-emerald-200 bg-emerald-50/70 text-emerald-950'
                }`}
              >
                {result.alert_level === 'CRITICAL' ? (
                  <AlertOctagon className="mt-0.5 h-5 w-5 shrink-0 text-[#B91C1C]" />
                ) : (
                  <CheckCircle2 className="mt-0.5 h-5 w-5 shrink-0 text-[#15803D]" />
                )}
                <div>
                  <div className="font-bold">Khuyến nghị Hành động Kiểm lâm (SOP):</div>
                  <p className="mt-0.5">{result.ranger_action_vi}</p>
                </div>
              </div>
            )}

            <div className="flex flex-wrap items-center justify-between gap-2 text-[13px] text-slate-600 pt-1">
              <span className="inline-flex items-center gap-1.5 font-medium">
                <ShieldCheck className="h-4 w-4 text-[#15803D]" />
                {result.model_used}
              </span>
              <span className="font-mono-num inline-flex items-center gap-1.5">
                <Clock className="h-4 w-4" />
                {result.inference_ms} ms · {result.image_size[0]}×{result.image_size[1]}px
              </span>
            </div>
          </div>
        )}
      </div>
    </div>
  )
}
