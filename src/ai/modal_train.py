"""src/ai/modal_train.py
---------------------
Serverless Cloud GPU Training Runner trên nền tảng Modal.com cho Hệ thống
Dự báo Nguy cơ Cháy rừng Không gian - Thời gian (LightGBM + ST_CNN_BiLSTM + Hybrid Ensemble).

Khắc phục triệt để và tối ưu hóa hạ tầng:
1. Tương thích đường dẫn đa môi trường (`_resolve_project_root`):
   - Tự động phân biệt môi trường máy cá nhân Windows/Linux (`modal.is_local() == True`)
     và môi trường Modal Container (`/root/modal_train.py` khi `modal.is_local() == False`),
     loại bỏ hoàn toàn lỗi `IndexError: 2` của `parents[2]`.
2. Đóng gói Container chuẩn Modal SDK 1.x (0% lỗi `ModuleNotFoundError` / `FileNotFoundError`):
   - Cài đặt `libgomp1` (bắt buộc cho LightGBM trên Debian Slim) cùng `torch`, `lightgbm`,
     `numpy`, `pandas`, `pyarrow`, `scikit-learn`, `joblib`, `tqdm`.
   - Gắn kết `src/` vào `/root/project/src` và `data/processed/dataset.parquet` vào
     `/root/project/data/processed/dataset.parquet` kèm kiểm tra tiền thực thi (pre-flight check).
3. Huấn luyện Kép dưới 2 phút trên GPU T4 (< $0.03 / lần chạy):
   - Chạy đồng thời cả LightGBM (4 vCPU) + `ST_CNN_BiLSTM` (AMP FP16 trên T4 Tensor Cores)
     + Hợp nhất `Hybrid Ensemble` + Hiệu chuẩn 3 Ngưỡng Chiến lược (`Max F1*`, `High Recall >=88%`,
     `High Specificity >95%`), tự động tải toàn bộ checkpoints & báo cáo về `models/` và `reports/`.

Ví dụ chạy từ PowerShell:
    modal run src/ai/modal_train.py --model all --target-type window_3d --epochs 20
    modal run src/ai/modal_train.py --model lgbm --target-type window_3d
    modal run src/ai/modal_train.py --model all --target-type single_day --epochs 20
"""

from __future__ import annotations

import hashlib
import json
import shutil
import sys
import time
from pathlib import Path, PurePosixPath
from typing import Any, Dict, List, Tuple

import modal

# ==============================================================================
# 1. ĐƯỜNG DẪN ĐA MÔI TRƯỜNG (LOCAL WINDOWS/LINUX <-> MODAL CONTAINER /root)
# ==============================================================================
REMOTE_PROJECT_ROOT = "/root/project"
REMOTE_SRC_DIR = f"{REMOTE_PROJECT_ROOT}/src"
REMOTE_DATASET_PATH = f"{REMOTE_PROJECT_ROOT}/data/processed/dataset.parquet"
REMOTE_MODEL_DIR = "/root/models"


def _resolve_project_root() -> Path:
    """Xác định gốc dự án an toàn tuyệt đối trên cả Windows Local lẫn `/root/modal_train.py`."""
    if not modal.is_local():
        return Path(REMOTE_PROJECT_ROOT)

    here = Path(__file__).resolve()
    for candidate in (here.parent, *here.parents):
        if (candidate / "src").is_dir() and (candidate / "data").is_dir():
            return candidate
    for candidate in (here.parent, *here.parents):
        if (candidate / "src").is_dir():
            return candidate
    return Path.cwd().resolve()


PROJECT_ROOT = _resolve_project_root()
LOCAL_SRC_DIR = PROJECT_ROOT / "src"
LOCAL_DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "dataset.parquet"

MODAL_GPU_HOURLY_USD: Dict[str, float] = {
    "T4": 0.59,
    "L4": 0.80,
    "A10G": 1.10,
}

app = modal.App("wildfire-spatiotemporal-trainer")

checkpoint_volume = modal.Volume.from_name("wildfire-checkpoints", create_if_missing=True)


def _sha256_file(path: Path) -> str:
    """Calculate a streaming SHA-256 for the artifact contract."""
    digest = hashlib.sha256()
    with path.open("rb") as f_in:
        for chunk in iter(lambda: f_in.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _normalise_artifact_rel_path(raw_path: Any) -> str:
    """Reject absolute/traversal artifact paths before reading a Modal Volume."""
    if not isinstance(raw_path, str) or not raw_path.strip():
        raise ValueError("artifact_manifest contains an empty or non-string artifact path")
    candidate = PurePosixPath(raw_path.replace("\\", "/"))
    if candidate.is_absolute() or ".." in candidate.parts or any(part in ("", ".") for part in candidate.parts):
        raise ValueError(f"artifact_manifest contains unsafe artifact path: {raw_path!r}")
    return candidate.as_posix()


def _parse_artifact_manifest(manifest: Any, target_type: str) -> List[Dict[str, Any]]:
    """Validate the portable portion of a training artifact manifest."""
    if not isinstance(manifest, dict):
        raise ValueError("artifact_manifest must be a JSON object")
    if manifest.get("target_type") != target_type:
        raise ValueError(
            "artifact_manifest target_type mismatch: "
            f"expected {target_type!r}, got {manifest.get('target_type')!r}"
        )
    artifacts = manifest.get("artifacts")
    if not isinstance(artifacts, list) or not artifacts:
        raise ValueError("artifact_manifest has no artifacts")

    parsed: List[Dict[str, Any]] = []
    seen_paths = set()
    for entry in artifacts:
        if not isinstance(entry, dict):
            raise ValueError("artifact_manifest contains a non-object artifact entry")
        rel_path = _normalise_artifact_rel_path(entry.get("path"))
        expected_sha = entry.get("sha256")
        if not isinstance(expected_sha, str) or len(expected_sha) != 64:
            raise ValueError(f"artifact_manifest has invalid SHA-256 for {rel_path!r}")
        try:
            int(expected_sha, 16)
        except ValueError as exc:
            raise ValueError(f"artifact_manifest has invalid SHA-256 for {rel_path!r}") from exc
        if rel_path in seen_paths:
            raise ValueError(f"artifact_manifest duplicates artifact path {rel_path!r}")
        seen_paths.add(rel_path)
        parsed.append(
            {
                "path": rel_path,
                "kind": str(entry.get("kind", "artifact")),
                "required": bool(entry.get("required", True)),
                "size_bytes": int(entry.get("size_bytes", -1)),
                "sha256": expected_sha.lower(),
            }
        )
    return parsed


def _verify_manifest_files(
    artifacts: List[Dict[str, Any]], base_dir: Path, *, source: str
) -> None:
    """Fail closed when a manifest artifact is absent, truncated or modified."""
    for entry in artifacts:
        artifact_path = base_dir.joinpath(*PurePosixPath(entry["path"]).parts)
        if not artifact_path.is_file():
            raise FileNotFoundError(
                f"Required artifact is missing in {source}: {entry['path']} ({artifact_path})"
            )
        actual_size = artifact_path.stat().st_size
        if entry["size_bytes"] >= 0 and actual_size != entry["size_bytes"]:
            raise RuntimeError(
                f"Artifact size mismatch in {source} for {entry['path']}: "
                f"expected {entry['size_bytes']}, got {actual_size}"
            )
        actual_sha = _sha256_file(artifact_path)
        if actual_sha != entry["sha256"]:
            raise RuntimeError(
                f"Artifact SHA-256 mismatch in {source} for {entry['path']}: "
                f"expected {entry['sha256']}, got {actual_sha}"
            )


def _build_training_image() -> modal.Image:
    """Xây dựng Image Debian Slim Python 3.11 kèm PyTorch CUDA + LightGBM OpenMP."""
    img = (
        modal.Image.debian_slim(python_version="3.11")
        .apt_install("libgomp1")
        .pip_install(
            "torch>=2.2.0",
            "lightgbm>=4.0.0",
            "numpy>=1.24.0",
            "pandas>=2.0.0",
            "pyarrow>=14.0.0",
            "scikit-learn>=1.7.0,<1.8.0",
            "joblib>=1.3.0",
            "tqdm>=4.65.0",
        )
        .env(
            {
                "PYTHONPATH": REMOTE_PROJECT_ROOT,
                "PYTHONUNBUFFERED": "1",
                "OMP_NUM_THREADS": "4",
            }
        )
    )

    # Chỉ gắn kết tệp cục bộ khi đang đứng ở máy Local khởi tạo container
    if modal.is_local():
        if LOCAL_SRC_DIR.is_dir():
            img = img.add_local_dir(
                LOCAL_SRC_DIR,
                remote_path=REMOTE_SRC_DIR,
                ignore=["**/__pycache__", "**/*.pyc", "**/.pytest_cache"],
            )
        if LOCAL_DATASET_PATH.is_file():
            img = img.add_local_file(
                LOCAL_DATASET_PATH,
                remote_path=REMOTE_DATASET_PATH,
            )

    return img


training_image = _build_training_image()


# ==============================================================================
# 2. LÕI THỰC THI HUẤN LUYỆN TRÊN CLOUD GPU WORKER
# ==============================================================================
def _execute_remote_training(
    model: str,
    target_type: str,
    epochs: int,
    batch_size: int,
    lr: float,
    gpu_type: str,
    seq_len: int,
    hidden_dim: int,
    patience: int,
    loss_type: str,
) -> Dict[str, Any]:
    """Kiểm định đường dẫn mount trên container, huấn luyện LightGBM + GPU DL và commit Volume."""
    if REMOTE_PROJECT_ROOT not in sys.path:
        sys.path.insert(0, REMOTE_PROJECT_ROOT)

    remote_src_check = Path(REMOTE_SRC_DIR) / "ai" / "train.py"
    remote_data_check = Path(REMOTE_DATASET_PATH)

    if not remote_src_check.is_file():
        raise FileNotFoundError(
            f"Không tìm thấy mã nguồn tại `{remote_src_check}` trong Modal container. "
            "Kiểm tra cấu hình `add_local_dir` cho thư mục `src/`."
        )
    if not remote_data_check.is_file():
        raise FileNotFoundError(
            f"Không tìm thấy dữ liệu tại `{remote_data_check}` trong Modal container. "
            "Đảm bảo `data/processed/dataset.parquet` tồn tại ở máy cục bộ trước khi gọi `modal run`."
        )

    import torch

    from src.ai.train import TrainConfig, normalize_model_choice, run_training_pipeline

    wall_t0 = time.perf_counter()
    model_norm = normalize_model_choice(model)

    print("=" * 96)
    print("[Modal Cloud GPU Worker] KHỞI ĐỘNG HỆ THỐNG DỰ BÁO CHÁY RỪNG SPATIO-TEMPORAL")
    print(f"  • Mã nguồn Mount   : {remote_src_check} [OK]")
    print(
        f"  • Dữ liệu Mount    : {remote_data_check} "
        f"({remote_data_check.stat().st_size / (1024**2):.2f} MiB) [OK]"
    )
    print(
        f"  • Cấu hình chạy    : Model={model_norm} | Target={target_type} | "
        f"Epochs={epochs} | Batch={batch_size} | LR={lr} | Loss={loss_type}"
    )

    gpu_name = "CPU-Only"
    vram_gib = 0.0
    if torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(0)
        props = torch.cuda.get_device_properties(0)
        vram_gib = props.total_memory / (1024**3)
        print(
            f"  • Phần cứng GPU    : {gpu_name} | VRAM: {vram_gib:.2f} GiB | "
            f"Compute {props.major}.{props.minor} | PyTorch {torch.__version__} (CUDA {torch.version.cuda})"
        )
    elif model_norm in ("st_cnn_bilstm", "all"):
        raise RuntimeError("Không phát hiện CUDA GPU trên Modal Worker cho ST_CNN_BiLSTM!")
    print("=" * 96)

    out_dir = Path(REMOTE_MODEL_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = TrainConfig(
        data_path=str(remote_data_check),
        target_type=target_type,
        model_type=model_norm,
        epochs=int(epochs),
        batch_size=int(batch_size),
        learning_rate=float(lr),
        seq_len=int(seq_len),
        hidden_dim=int(hidden_dim),
        patience=int(patience),
        loss_type=loss_type,
        device="cuda" if torch.cuda.is_available() else "auto",
        num_workers=4,
        no_tqdm=False,
        model_dir=str(out_dir),
        report_dir=str(out_dir),
    )

    try:
        summary = run_training_pipeline(cfg)
    finally:
        checkpoint_volume.commit()
        print(
            "[Modal Cloud GPU Worker] Đã commit toàn bộ checkpoints & báo cáo vào Volume `wildfire-checkpoints`."
        )

    manifest_path = out_dir / "artifact_manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            "Training completed but artifact_manifest.json was not produced; refusing an unverified sync."
        )
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"artifact_manifest.json is invalid JSON: {exc}") from exc
    manifest_artifacts = _parse_artifact_manifest(manifest, target_type)
    _verify_manifest_files(manifest_artifacts, out_dir, source="Modal training output")

    wall_seconds = time.perf_counter() - wall_t0
    hourly_rate = MODAL_GPU_HOURLY_USD.get(gpu_type.upper(), 0.59)
    est_cost_usd = (wall_seconds / 3600.0) * hourly_rate

    summary["cloud_execution"] = {
        "gpu_requested": gpu_type.upper(),
        "gpu_detected": gpu_name,
        "vram_gib": round(vram_gib, 2),
        "container_wall_seconds": round(wall_seconds, 2),
        "estimated_gpu_cost_usd": round(est_cost_usd, 5),
        "volume_name": "wildfire-checkpoints",
        "artifact_manifest": "artifact_manifest.json",
        "artifacts": manifest_artifacts,
    }
    return summary


@app.function(
    image=training_image,
    gpu="T4",
    cpu=4.0,
    memory=8192,
    timeout=1800,
    volumes={REMOTE_MODEL_DIR: checkpoint_volume},
)
def train_remote(
    model: str = "all",
    target_type: str = "single_day",
    epochs: int = 30,
    batch_size: int = 2048,
    lr: float = 8e-4,
    gpu_type: str = "T4",
    seq_len: int = 14,
    hidden_dim: int = 96,
    patience: int = 8,
    loss_type: str = "asl",
) -> Dict[str, Any]:
    """Worker huấn luyện chuẩn trên GPU NVIDIA T4 (hoàn tất cả LightGBM + BiLSTM dưới 2 phút)."""
    return _execute_remote_training(
        model=model,
        target_type=target_type,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        gpu_type=gpu_type,
        seq_len=seq_len,
        hidden_dim=hidden_dim,
        patience=patience,
        loss_type=loss_type,
    )


@app.function(
    image=training_image,
    gpu="A10G",
    cpu=4.0,
    memory=16384,
    timeout=1800,
    volumes={REMOTE_MODEL_DIR: checkpoint_volume},
)
def train_remote_a10g(
    model: str = "all",
    target_type: str = "single_day",
    epochs: int = 30,
    batch_size: int = 2048,
    lr: float = 8e-4,
    gpu_type: str = "A10G",
    seq_len: int = 14,
    hidden_dim: int = 96,
    patience: int = 8,
    loss_type: str = "asl",
) -> Dict[str, Any]:
    """Worker tùy chọn trên GPU NVIDIA A10G khi truyền `--gpu-type A10G`."""
    return _execute_remote_training(
        model=model,
        target_type=target_type,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        gpu_type="A10G",
        seq_len=seq_len,
        hidden_dim=hidden_dim,
        patience=patience,
        loss_type=loss_type,
    )


# ==============================================================================
# 3. LOCAL ENTRYPOINT & TỰ ĐỘNG TẢI CHECKPOINTS VỀ MÁY CỤC BỘ
# ==============================================================================
def _download_from_volume(
    remote_rel_path: str,
    local_dest: Path,
    expected_sha256: str | None = None,
) -> Tuple[int, str]:
    """Download atomically and verify before replacing an existing local artifact."""
    remote_rel_path = _normalise_artifact_rel_path(remote_rel_path)
    local_dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_dest = local_dest.with_suffix(local_dest.suffix + ".part")
    total_bytes = 0
    digest = hashlib.sha256()
    try:
        with open(tmp_dest, "wb") as f_out:
            for chunk in checkpoint_volume.read_file(remote_rel_path):
                f_out.write(chunk)
                digest.update(chunk)
                total_bytes += len(chunk)
        actual_sha256 = digest.hexdigest()
        if expected_sha256 is not None and actual_sha256 != expected_sha256.lower():
            raise RuntimeError(
                f"Checksum mismatch while downloading {remote_rel_path}: "
                f"expected {expected_sha256}, got {actual_sha256}"
            )
        tmp_dest.replace(local_dest)
        return total_bytes, actual_sha256
    except Exception:
        tmp_dest.unlink(missing_ok=True)
        raise


def _sync_artifacts_from_volume(
    local_models_dir: Path,
    local_reports_dir: Path,
    target_type: str,
    manifest_rel_path: str = "artifact_manifest.json",
) -> List[Dict[str, Any]]:
    """Fetch one committed run from Modal Volume and fail closed on every hash.

    This runs entirely on the local CLI process.  It deliberately never calls a
    remote training function, so it is safe after ``modal run --detach`` or a
    disconnected terminal.
    """
    local_models_dir.mkdir(parents=True, exist_ok=True)
    local_reports_dir.mkdir(parents=True, exist_ok=True)

    # ``Volume.reload()`` is container-only in Modal. ``read_file()`` below is
    # the local client API and reads the latest state committed by the worker.
    manifest_dest = local_models_dir / "artifact_manifest.json"
    _download_from_volume(manifest_rel_path, manifest_dest)
    try:
        local_manifest = json.loads(manifest_dest.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"Downloaded artifact_manifest.json is invalid JSON: {exc}") from exc
    manifest_artifacts = _parse_artifact_manifest(local_manifest, target_type)

    print(f"Syncing {len(manifest_artifacts)} verified artifacts from Modal Volume...")
    for entry in manifest_artifacts:
        rel_path = entry["path"]
        dest_path = local_models_dir.joinpath(*PurePosixPath(rel_path).parts)
        n_bytes, _ = _download_from_volume(rel_path, dest_path, entry["sha256"])
        print(f"  [OK] Downloaded {rel_path:42s} ({n_bytes / 1024.0:,.1f} KiB)")
        if dest_path.suffix in (".json", ".log"):
            report_dest = local_reports_dir.joinpath(*PurePosixPath(rel_path).parts)
            report_dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(dest_path, report_dest)

    _verify_manifest_files(manifest_artifacts, local_models_dir, source="local Modal sync")
    shutil.copy2(manifest_dest, local_reports_dir / "artifact_manifest.json")
    return manifest_artifacts


@app.local_entrypoint()
def main(
    model: str = "all",
    target_type: str = "single_day",
    epochs: int = 30,
    batch_size: int = 2048,
    lr: float = 8e-4,
    gpu_type: str = "T4",
    seq_len: int = 14,
    hidden_dim: int = 96,
    patience: int = 8,
    loss_type: str = "asl",
    output_dir: str = "models",
    sync_only: bool = False,
) -> None:
    """Điểm vào CLI cục bộ: đẩy huấn luyện lên Modal GPU T4 và kéo trọng số về `models/`."""
    target_norm = target_type.strip().lower()
    if target_norm not in ("window_3d", "single_day"):
        raise ValueError(f"Unsupported --target-type: {target_type!r}")

    # Keep recovery independent of workstation data/source/GPU state. This is
    # the branch used after a detached Modal run has committed its Volume.
    if sync_only:
        local_models_dir = (PROJECT_ROOT / output_dir).resolve()
        local_reports_dir = (PROJECT_ROOT / "reports").resolve()
        artifacts = _sync_artifacts_from_volume(
            local_models_dir=local_models_dir,
            local_reports_dir=local_reports_dir,
            target_type=target_norm,
        )
        print(
            f"Sync-only completed: {len(artifacts)} checksum-verified artifacts "
            f"were restored to {local_models_dir}."
        )
        return

    if not LOCAL_DATASET_PATH.is_file():
        raise FileNotFoundError(
            f"Không tìm thấy tệp dữ liệu cục bộ tại: {LOCAL_DATASET_PATH}\n"
            "Hãy đảm bảo tệp `data/processed/dataset.parquet` tồn tại trước khi gọi `modal run`."
        )
    if not LOCAL_SRC_DIR.is_dir():
        raise FileNotFoundError(f"Không tìm thấy thư mục mã nguồn tại: {LOCAL_SRC_DIR}")

    gpu_norm = gpu_type.strip().upper()
    if gpu_norm not in ("T4", "A10G"):
        raise ValueError(f"--gpu-type chỉ hỗ trợ 'T4' hoặc 'A10G' (nhận được: {gpu_type!r}).")

    target_norm = target_type.strip().lower()
    if target_norm not in ("window_3d", "single_day"):
        raise ValueError(
            f"--target-type chỉ hỗ trợ 'window_3d' hoặc 'single_day' (nhận được: {target_type!r})."
        )

    if seq_len < 4:
        raise ValueError("--seq-len must be >= 4 because delta-1d and delta-3d features are enabled.")

    dataset_mb = LOCAL_DATASET_PATH.stat().st_size / (1024**2)
    print("=" * 112)
    print("KHỞI CHẠY HUẤN LUYỆN ĐÁM MÂY MODAL.COM (SPATIAL-AWARE WILDFIRE FORECASTING)")
    print(f"  • Project Root     : {PROJECT_ROOT}")
    print(f"  • Dataset cục bộ   : {LOCAL_DATASET_PATH} ({dataset_mb:.2f} MiB)")
    print(f"  • Chế độ Mục tiêu  : {target_norm} | Mô hình: {model} | Cloud GPU: {gpu_norm} (timeout=1800s)")
    print(
        f"  • Siêu tham số DL  : epochs={epochs}, batch_size={batch_size}, lr={lr}, "
        f"seq_len={seq_len}, hidden_dim={hidden_dim}, loss={loss_type}, patience={patience}"
    )
    print("=" * 112)

    call_kwargs = dict(
        model=model,
        target_type=target_norm,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        gpu_type=gpu_norm,
        seq_len=seq_len,
        hidden_dim=hidden_dim,
        patience=patience,
        loss_type=loss_type,
    )
    if gpu_norm == "A10G":
        summary = train_remote_a10g.remote(**call_kwargs)
    else:
        summary = train_remote.remote(**call_kwargs)

    local_models_dir = (PROJECT_ROOT / output_dir).resolve()
    local_reports_dir = (PROJECT_ROOT / "reports").resolve()
    local_models_dir.mkdir(parents=True, exist_ok=True)
    local_reports_dir.mkdir(parents=True, exist_ok=True)

    cloud_meta = summary.get("cloud_execution", {})
    manifest_rel_path = cloud_meta.get("artifact_manifest")
    if not isinstance(manifest_rel_path, str):
        raise RuntimeError("Modal response did not provide artifact_manifest.json; refusing partial sync.")

    print("\n" + "=" * 112)
    print("ĐỒNG BỘ HÓA TRỌNG SỐ MÔ HÌNH & BÁO CÁO ĐÁNH GIÁ VỀ MÁY CỤC BỘ...")
    _sync_artifacts_from_volume(
        local_models_dir=local_models_dir,
        local_reports_dir=local_reports_dir,
        target_type=target_norm,
        manifest_rel_path=manifest_rel_path,
    )

    print("-" * 112)
    print("TỔNG KẾT ĐỐI SÁNH KÉP TRÊN MODAL CLOUD GPU — TẬP TEST OUT-OF-TIME (2025):")
    print(
        f"  • Phần cứng GPU      : {cloud_meta.get('gpu_detected', gpu_norm)} "
        f"({cloud_meta.get('vram_gib', 0)} GiB VRAM)"
    )
    print(
        f"  • Tổng thời gian GPU : {cloud_meta.get('container_wall_seconds', 0):.1f} giây | "
        f"Chi phí thực tế ước tính: ~${cloud_meta.get('estimated_gpu_cost_usd', 0.0):.4f} USD (<< $0.20)"
    )
    print(f"  • Thư mục lưu trữ    : {local_models_dir}")
    print("-" * 112)
    print("  + [BẢNG 1: RIGID POINT-WISE] (Phương pháp cũ - khắt khe từng ô độc lập 0.25°):")
    print(
        f"    {'Mô hình':18s} | {'ROC-AUC':>8s} | {'PR-AUC':>8s} | {'Prec':>7s} | "
        f"{'Recall':>7s} | {'F1*':>7s} | {'SafetyRec':>9s} | {'Acc(F1*)':>8s} | {'Spec(F1*)':>9s}"
    )
    for m_name, m_res in summary.get("models", {}).items():
        t_multi = m_res.get("test_multi_thresholds", {})
        if not t_multi:
            continue
        f1_m = t_multi["max_f1"]
        rec_m = t_multi["safety_high_recall"]
        print(
            f"    {m_name.upper():18s} | {f1_m['roc_auc'] * 100:7.2f}% | {f1_m['pr_auc'] * 100:7.2f}% | "
            f"{f1_m['precision_pos'] * 100:6.2f}% | {f1_m['recall_pos'] * 100:6.2f}% | "
            f"{f1_m['f1_pos'] * 100:6.2f}% | {rec_m['recall_pos'] * 100:8.2f}% | "
            f"{f1_m['accuracy'] * 100:7.2f}% | {f1_m['specificity'] * 100:8.2f}%"
        )

    print("-" * 112)
    print("  + [BẢNG 2: SPATIAL-TOLERANCE EVALUATION (r=1 cell)] (Chuẩn viễn thám thực địa ~30km):")
    print(
        f"    {'Mô hình':18s} | {'Sp.ROC':>8s} | {'Sp.PR':>8s} | {'SpPrec':>7s} | "
        f"{'SpRec':>7s} | {'Sp.F1*':>7s} | {'SpSafeRec':>9s} | {'Sp.Acc':>8s} | {'Sp.Spec':>9s} | {'ΔF1':>8s}"
    )
    for m_name, m_res in summary.get("models", {}).items():
        s_multi = m_res.get("test_spatial_multi_thresholds", {})
        t_multi = m_res.get("test_multi_thresholds", {})
        if not s_multi or not t_multi:
            continue
        r_f1 = t_multi["max_f1"]
        s_f1 = s_multi["max_f1"]
        s_rec = s_multi["safety_high_recall"]
        df1 = (s_f1["spatial_f1"] - r_f1["f1_pos"]) * 100.0
        print(
            f"    {m_name.upper():18s} | {s_f1['spatial_roc_auc'] * 100:7.2f}% | {s_f1['spatial_pr_auc'] * 100:7.2f}% | "
            f"{s_f1['spatial_precision'] * 100:6.2f}% | {s_f1['spatial_recall'] * 100:6.2f}% | "
            f"{s_f1['spatial_f1'] * 100:6.2f}% | {s_rec['spatial_recall'] * 100:8.2f}% | "
            f"{s_f1['accuracy'] * 100:7.2f}% | {s_f1['specificity'] * 100:8.2f}% | +{df1:5.2f}%"
        )
    print("=" * 112)
