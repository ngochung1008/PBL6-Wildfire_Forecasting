"""Load trained v4 artifacts and produce calibrated probabilities for any (as-of, lead)."""

from __future__ import annotations

import json
from pathlib import Path

import joblib
import lightgbm as lgb
import numpy as np

from vnfire.config import MODELS_V4

MODEL_NAMES = ("fire_core", "fire_nwp", "rain_core")
CALIB_JSON = "calibrators.json"


class PortableIsotonic:
    """Isotonic calibrator stored as its breakpoints (JSON), independent of the scikit-learn version.

    ``IsotonicRegression(out_of_bounds="clip").predict`` is linear interpolation between ``X_thresholds_`` and
    ``y_thresholds_`` with clipping outside the range, which is exactly ``np.interp``.
    """

    def __init__(self, x, y) -> None:
        self.x = np.asarray(x, dtype=np.float64)
        self.y = np.asarray(y, dtype=np.float64)

    def predict(self, p: np.ndarray) -> np.ndarray:
        return np.interp(np.asarray(p, dtype=np.float64), self.x, self.y)


def export_calibrators(calibrators: dict, model_dir: Path) -> Path | None:
    """Write ``calibrators.json`` next to ``calibrators.joblib`` (served in preference to the pickle).

    Only when every calibrator is an isotonic regression; otherwise any stale JSON is removed so the pickle is served.
    """
    path = Path(model_dir) / CALIB_JSON
    ok = all(isinstance(d, dict) and all(hasattr(iso, "X_thresholds_") for iso in d.values()) for d in calibrators.values())
    if not ok:
        path.unlink(missing_ok=True)
        return None
    out = {m: {str(int(k)): {"x": [float(v) for v in iso.X_thresholds_], "y": [float(v) for v in iso.y_thresholds_]}
               for k, iso in d.items()} for m, d in calibrators.items()}
    path.write_text(json.dumps(out), encoding="utf-8")
    return path


def load_calibrators(model_dir: Path) -> dict[str, dict[int, object]]:
    path = Path(model_dir) / CALIB_JSON
    if path.is_file():
        d = json.loads(path.read_text(encoding="utf-8"))
        return {m: {int(k): PortableIsotonic(v["x"], v["y"]) for k, v in dd.items()} for m, dd in d.items()}
    return joblib.load(Path(model_dir) / "calibrators.joblib")  # older artefacts (pickle: same sklearn version needed)


class Forecaster:
    def __init__(self, model_dir: Path = MODELS_V4) -> None:
        self.dir = Path(model_dir)
        self.meta = json.loads((self.dir / "meta.json").read_text(encoding="utf-8"))
        self.boosters: dict[str, lgb.Booster] = {}
        # v4.1: a logical model can be served by several boosters split by lead, e.g.
        # {"fire_core": [[14, "fire_core_s"], [90, "fire_core_l"]]} (lead <= 14 -> short model, else long model).
        # Calibrators / thresholds stay keyed by the logical name and lead. v4.0 artifacts have no routes.
        self.routes: dict[str, list[tuple[int, str]]] = {
            m: [(int(a), str(b)) for a, b in r] for m, r in self.meta.get("routes", {}).items()
        }
        subs = [b for r in self.routes.values() for _, b in r]
        for m in list(MODEL_NAMES) + subs:
            p = self.dir / f"{m}.txt"
            if p.is_file():
                self.boosters[m] = lgb.Booster(model_file=str(p))
        self.calib: dict[str, dict[int, object]] = load_calibrators(self.dir)
        self.thresholds: dict[str, dict[int, float]] = {
            m: {int(k): float(v) for k, v in d.items()} for m, d in self.meta["thresholds"].items()
        }
        # v5 (tùy chọn): ngưỡng F1 riêng theo 8 vùng, chọn trên val 2024. Vùng không có trong bảng -> ngưỡng toàn quốc.
        self.region_thresholds: dict[str, dict[int, dict[str, float]]] = {
            m: {int(k): {str(r): float(v) for r, v in rd.items()} for k, rd in d.items()}
            for m, d in self.meta.get("region_thresholds", {}).items()
        }

        self._store_names: dict[int, list[str]] = {}
        self._col_idx: dict[tuple[str, int], np.ndarray | None] = {}

    def bind(self, store) -> "Forecaster":
        """Remember the column layout of a FeatureStore so predict() can select/reorder columns *by name*.
        Makes serving robust when the store gains features (e.g. a new static table) after training."""
        for with_nwp in (False, True):
            names = store.feature_names(with_nwp=with_nwp)
            self._store_names[len(names)] = names
        self._col_idx.clear()
        return self

    def _align(self, model: str, X: np.ndarray) -> np.ndarray:
        want = self.meta["feature_names"][model]
        key = (model, X.shape[1])
        if key not in self._col_idx:
            have = self._store_names.get(X.shape[1])
            if have is None or have == want:
                if X.shape[1] != len(want):
                    raise ValueError(f"{model}: X has {X.shape[1]} columns, model expects {len(want)}; call Forecaster.bind(store)")
                self._col_idx[key] = None
            else:
                pos = {n: i for i, n in enumerate(have)}
                missing = [n for n in want if n not in pos]
                if missing:
                    raise ValueError(f"{model}: features missing from the store: {missing[:8]}")
                self._col_idx[key] = np.array([pos[n] for n in want])
        idx = self._col_idx[key]
        return X if idx is None else X[:, idx]

    def has(self, model: str) -> bool:
        if model in self.routes:
            return all(b in self.boosters for _, b in self.routes[model])
        return model in self.boosters

    def feature_names(self, model: str) -> list[str]:
        if model in self.routes:  # union, in first-seen order (sub-models may differ)
            out: list[str] = []
            for _, b in self.routes[model]:
                out += [n for n in self.meta["feature_names"][b] if n not in out]
            return out
        return self.meta["feature_names"][model]

    def booster_for(self, model: str, lead: int) -> str:
        if model not in self.routes:
            return model
        for max_lead, b in self.routes[model]:
            if lead <= max_lead:
                return b
        return self.routes[model][-1][1]

    @staticmethod
    def _nearest(d: dict[int, object], lead: int):
        keys = np.array(sorted(d))
        return d[int(keys[np.argmin(np.abs(keys - lead))])]

    def raw(self, model: str, X: np.ndarray, lead: np.ndarray | int | None = None) -> np.ndarray:
        if model not in self.routes:
            return self.boosters[model].predict(self._align(model, X), num_threads=0)
        if lead is None:
            raise ValueError(f"{model} is split by lead: pass lead")
        lead_arr = np.full(len(X), lead) if np.isscalar(lead) else np.asarray(lead)
        out = np.empty(len(X), dtype=np.float64)
        groups: dict[str, list[int]] = {}
        for k in np.unique(lead_arr):
            groups.setdefault(self.booster_for(model, int(k)), []).append(int(k))
        for b, ks in groups.items():
            m = np.isin(lead_arr, ks)
            Xb = X if m.all() else X[m]
            out[m] = self.boosters[b].predict(self._align(b, Xb), num_threads=0)
        return out

    def predict(self, model: str, X: np.ndarray, lead: np.ndarray | int) -> np.ndarray:
        p = self.raw(model, X, lead)
        lead_arr = np.full(len(p), lead) if np.isscalar(lead) else np.asarray(lead)
        out = np.empty_like(p)
        for k in np.unique(lead_arr):
            m = lead_arr == k
            iso = self._nearest(self.calib[model], int(k))
            out[m] = np.clip(iso.predict(p[m]), 0.0, 1.0)
        return out.astype(np.float32)

    def threshold(self, model: str, lead: int) -> float:
        return float(self._nearest(self.thresholds[model], int(lead)))

    def thresholds_for(self, model: str, lead: int, regions) -> np.ndarray:
        """Ngưỡng cho từng ô (mảng tên vùng, xem vnfire.regions.region_names_of). Không có ngưỡng vùng -> ngưỡng toàn quốc."""
        base = self.threshold(model, lead)
        rt = self.region_thresholds.get(model)
        if not rt:
            return np.full(len(regions), base, dtype=np.float32)
        d = self._nearest(rt, int(lead))
        return np.array([d.get(str(r), base) for r in regions], dtype=np.float32)
