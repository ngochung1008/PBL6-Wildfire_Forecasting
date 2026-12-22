"""As-of multi-lead sample builder.

A row = (cell c, as-of day t0, lead k) with target day T = t0 + k.
Features:
  * state(t0, c)        — every cube feature observed up to the as-of day (never after)
  * known(T)            — calendar/cultural features of the target day + train-only climatologies at T
  * lead_days           — the forecast horizon (lets one model serve 1..90 days)
  * static(c)           — fuel / forest / terrain / human-access features
  * nwp(T)  [optional]  — forecast weather for the target day (lead <= 7 only, see nwp_error.py)
Label: forest fire (S-NPP) in cell c on Vietnam date T  (or rain >= 1 mm for the rain-outlook model).

Leave-one-year-out climatologies are used whenever the climatology year range contains T, so a training row's
own label never leaks into its climatology feature.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd

from vnfire.calendar_vn import calendar_features
from vnfire.config import DATA_DIR, MAX_LEAD
from vnfire.features.cube import CLIM_YEARS, FEAT_DIR
from vnfire.grid import load_grid

STATIC_HUMAN = DATA_DIR / "04_weather_risk_forecasting" / "processed" / "static_human_grid_010.parquet"
CLIM_CACHE_LEGACY = DATA_DIR / "04_weather_risk_forecasting" / "processed" / "_cache_climatology_010_pre2023.parquet"
STATIC_1KM_AGG = DATA_DIR / "v4" / "static" / "static_010_from_1km.parquet"

CAL_COLS = [
    "lunar_day", "lunar_month", "days_from_tet", "tet_window", "solar_term", "thanh_minh_term",
    "ram_thang_bay_window", "mung1_or_ram", "is_weekend", "is_public_holiday", "holiday_or_weekend",
    "holiday_bridge", "doy_sin", "doy_cos", "month",
]
# state features excluded from the model (debug / bookkeeping)
STATE_EXCLUDE = {"label_valid_7d"}


def static_table(g: pd.DataFrame | None = None) -> pd.DataFrame:
    g = load_grid() if g is None else g
    st = g[["grid_id", "lat_center", "lon_center", "forest_ratio", "dense_forest_ratio", "surface_fuel_ratio",
            "fuel_ratio", "fuel_prob_mean", "is_forest_eligible", "ecoregion", "cell_area_km2"]].copy()
    st["is_forest_eligible"] = st["is_forest_eligible"].astype(np.float32)
    st["ecoregion_code"] = st["ecoregion"].astype("category").cat.codes.astype(np.float32)
    if STATIC_HUMAN.is_file():
        h = pd.read_parquet(STATIC_HUMAN)
        keep = ["grid_id", "population_log", "population_density_km2", "road_density_km_per_km2",
                "forest_edge_interface", "forest_edge_road_density", "forest_interior_road_density", "road_dist_km"]
        st = st.merge(h[[c for c in keep if c in h.columns]], on="grid_id", how="left")
    if CLIM_CACHE_LEGACY.is_file():
        c = pd.read_parquet(CLIM_CACHE_LEGACY, columns=["grid_id", "elevation_mean_ref", "slope_mean_ref"])
        c = c.drop_duplicates("grid_id").rename(columns={"elevation_mean_ref": "elevation", "slope_mean_ref": "slope"})
        c["grid_id"] = c["grid_id"].astype(str)
        st = st.merge(c, on="grid_id", how="left")
    if STATIC_1KM_AGG.is_file():
        s1 = pd.read_parquet(STATIC_1KM_AGG)
        st = st.merge(s1, on="grid_id", how="left", suffixes=("", "_1km"))
        # legacy elevation/slope cover only 2,383 of 2,793 cells (rest would be filled with 0) -> use the 1 km DEM
        st = st.drop(columns=[c for c in ("elevation", "slope") if c in st.columns])
    st = st.drop(columns=["ecoregion"])
    num = [c for c in st.columns if c != "grid_id"]
    st[num] = st[num].astype(np.float32).fillna(0.0)
    return st


@dataclass
class FeatureStore:
    feat_dir: Path = FEAT_DIR
    max_cells: int | None = None
    mmap: bool = False  # daily ops: memory-map the cube (only the as-of row is read)
    F: dict[str, np.ndarray] = field(default_factory=dict)
    clim: dict[str, np.ndarray] = field(default_factory=dict)
    clim_loyo: dict[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        meta = json.loads((self.feat_dir / "meta.json").read_text(encoding="utf-8"))
        self.meta = meta
        self.dates = pd.DatetimeIndex(np.load(self.feat_dir / "dates.npy"))
        self.state_names = [n for n in meta["state_features"] if n not in STATE_EXCLUDE]
        for n in self.state_names:
            self.F[n] = np.load(self.feat_dir / f"{n}.npy", mmap_mode="r" if self.mmap else None)
        for n in meta["clim_features"]:
            self.clim[n] = np.load(self.feat_dir / "clim" / f"{n}.npy")
            self.clim_loyo[n] = np.load(self.feat_dir / "clim_loyo" / f"{n}.npy")
        self.y_fire = np.load(self.feat_dir / "y_fire.npy")
        self.y_rain = np.load(self.feat_dir / "y_rain.npy")
        self.label_valid = np.load(self.feat_dir / "label_valid.npy")
        self.n_cells = self.y_fire.shape[1]
        g = load_grid().iloc[: self.n_cells]
        self.grid = g.reset_index(drop=True)
        st = static_table(self.grid)
        self.static_names = [c for c in st.columns if c != "grid_id"]
        self.static = st[self.static_names].to_numpy(dtype=np.float32)
        # calendar for every possible target day (feature range + MAX_LEAD into the future)
        cal_dates = pd.date_range(self.dates[0], self.dates[-1] + pd.Timedelta(days=MAX_LEAD + 1), freq="D")
        cal = calendar_features(cal_dates)
        self.cal_dates = cal_dates
        self.cal = cal[CAL_COLS].to_numpy(dtype=np.float32)
        self.year0 = CLIM_YEARS[0]
        from vnfire.grid import neighbor_matrix

        # same neighbourhood as cube.py (nb1_ff_* sums / clim_ff_nb1 mean) -> per-cell neighbour count
        self.derived_ok = all(n in self.F for n in DERIVED_STATE) and all(
            n in self.clim for n in ("clim_ff", "clim_ff_nb1", "clim_fwi"))
        self.nb1_count = np.maximum(np.asarray(neighbor_matrix(1, g=self.grid).sum(axis=1)).ravel(), 1).astype(np.float32)
        # v5: 8 vùng kinh tế – xã hội -> đặc trưng cấp vùng (chỉ đọc trạng thái tại as-of, không có thông tin tương lai)
        from vnfire.regions import REGION_NAMES, region_codes_of

        self.region = region_codes_of(self.grid).astype(np.int64)
        nr = len(REGION_NAMES)
        onehot = np.zeros((self.n_cells, nr), dtype=np.float32)
        onehot[np.arange(self.n_cells), self.region] = 1.0
        self.region_avg = onehot / np.maximum(onehot.sum(axis=0, keepdims=True), 1.0)  # (cells, regions), cột tổng = 1
        self.region_members = [np.nonzero(self.region == r)[0] for r in range(nr)]
        self.pos_in_region = np.zeros(self.n_cells, dtype=np.int64)
        for m in self.region_members:
            self.pos_in_region[m] = np.arange(len(m))
        self.v5_ok = all(n in self.F for n in V5_STATE) and "clim_ff" in self.clim

    # --------------------------------------------------------------- helpers
    def date_index(self, d) -> int:
        return int((pd.Timestamp(d) - self.dates[0]).days)

    def feature_names(self, with_nwp: bool = False) -> list[str]:
        names = list(self.state_names)
        names += [f"T_{c}" for c in CAL_COLS]
        names += [f"T_{n}" for n in self.clim] + [f"t0_{n}" for n in ("clim_ff", "clim_fwi", "clim_rain_dayfrac")]
        names += ["lead_days"]
        if self.derived_ok:
            names += DERIVED_FEATURES
        names += [f"s_{n}" for n in self.static_names]
        if self.v5_ok:
            names += V5_FEATURES
        if with_nwp:
            names += NWP_FEATURES
        return names

    def make_X(
        self,
        t0_idx: np.ndarray,
        cell: np.ndarray,
        lead: np.ndarray,
        nwp: dict[str, np.ndarray] | None = None,
        use_loyo: bool = True,
    ) -> np.ndarray:
        """Feature matrix [rows, n_features] (float32). Never reads state beyond t0."""
        t0_idx = np.asarray(t0_idx, dtype=np.int64)
        cell = np.asarray(cell, dtype=np.int64)
        lead = np.asarray(lead, dtype=np.int64)
        n = len(t0_idx)
        cols: list[np.ndarray] = []
        for name in self.state_names:
            cols.append(self.F[name][t0_idx, cell])
        T_abs = t0_idx + lead  # index into self.dates-aligned calendar (cal starts at dates[0])
        cal = self.cal[T_abs]
        cols.extend(cal[:, j] for j in range(cal.shape[1]))
        T_dates = self.dates[0] + pd.to_timedelta(T_abs, unit="D")
        T_doy = (T_dates.dayofyear.to_numpy() - 1).clip(0, 365)
        T_year = T_dates.year.to_numpy()
        t0_dates = self.dates[t0_idx]
        t0_doy = (t0_dates.dayofyear.to_numpy() - 1).clip(0, 365)
        t0_year = t0_dates.year.to_numpy()

        def clim_at(name: str, doy: np.ndarray, years: np.ndarray) -> np.ndarray:
            v = self.clim[name][doy, cell]
            if use_loyo:
                yi = years - self.year0
                m = (yi >= 0) & (yi < len(CLIM_YEARS))
                if m.any():
                    v = v.copy()
                    v[m] = self.clim_loyo[name][yi[m], doy[m], cell[m]]
            return v

        T_clim = {}
        for name in self.clim:
            T_clim[name] = clim_at(name, T_doy, T_year)
            cols.append(T_clim[name])
        t0_clim = {}
        for name in ("clim_ff", "clim_fwi", "clim_rain_dayfrac"):
            t0_clim[name] = clim_at(name, t0_doy, t0_year)
            cols.append(t0_clim[name])
        cols.append(lead.astype(np.float32))
        # v4.1 derived features: anomaly of the as-of state vs its own (train-only) climatology, and the seasonal
        # change between as-of and target day. Only t0 state + fixed climatology -> no future information.
        if self.derived_ok:
            cols.extend(self._derived(t0_idx, cell, T_clim, t0_clim, clim_at("clim_ff_nb1", t0_doy, t0_year)))
        st = self.static[cell]
        cols.extend(st[:, j] for j in range(st.shape[1]))
        if self.v5_ok:
            cols.extend(self._regional(t0_idx, cell, T_doy, T_year, use_loyo, T_clim["clim_ff"]))
        if nwp is not None:
            for k in NWP_FEATURES:
                cols.append(nwp[k].astype(np.float32))
        X = np.empty((n, len(cols)), dtype=np.float32)
        for j, c in enumerate(cols):
            X[:, j] = c
        return X

    def _derived(self, t0_idx, cell, T_clim, t0_clim, t0_clim_nb1) -> list[np.ndarray]:
        s = {n: self.F[n][t0_idx, cell].astype(np.float32) for n in DERIVED_STATE}
        eps = np.float32(0.005)
        cols: list[np.ndarray] = []
        cols.append(s["ff_7d"] / 7.0 - t0_clim["clim_ff"])                       # d_ff7_anom
        cols.append(s["ff_30d"] / 30.0 - t0_clim["clim_ff"])                     # d_ff30_anom
        cols.append(s["nb1_ff_7d"] / (7.0 * self.nb1_count[cell]) - t0_clim_nb1)  # d_nb1_ff7_anom
        cols.append(s["fwi"] - t0_clim["clim_fwi"])                              # d_fwi_anom
        cols.append(T_clim["clim_ff"] - t0_clim["clim_ff"])                      # d_season_ramp
        cols.append(np.log((T_clim["clim_ff"] + eps) / (t0_clim["clim_ff"] + eps)))  # d_season_ratio_log
        cols.append((s["ff_7d"] / 7.0) * (T_clim["clim_ff"] + eps) / (t0_clim["clim_ff"] + eps))  # d_persist_x_season
        cols.append(T_clim["clim_fwi"] - t0_clim["clim_fwi"])                    # d_fwi_season_ramp
        return cols

    def _clim_rows(self, name: str, doy: np.ndarray, years: np.ndarray, use_loyo: bool) -> np.ndarray:
        """Khí hậu của MỌI ô cho từng (ngày-trong-năm, năm) -> (len(doy), n_cells); LOYO cho năm huấn luyện."""
        v = np.asarray(self.clim[name][doy], dtype=np.float32)
        if use_loyo:
            yi = years - self.year0
            m = (yi >= 0) & (yi < len(CLIM_YEARS))
            if m.any():
                v[m] = self.clim_loyo[name][yi[m], doy[m]]
        return v

    def _regional(self, t0_idx, cell, T_doy, T_year, use_loyo: bool, T_clim_ff_cell) -> list[np.ndarray]:
        """v5: hoạt động cháy và thời tiết của CẢ VÙNG tại ngày as-of, vị trí của ô trong vùng.

        Lý do (reports/v5/DIAGNOSIS.md): mô hình v4.2 dựa ~86% vào lịch sử/khí hậu cháy của chính ô, nên bỏ lỡ mùa cháy
        bất thường của cả một vùng (Đông Bắc xuân 2025: VIIRS thấy gấp 1,7 lần 2024) và xếp ô miền Bắc quá thấp.
        """
        u, inv = np.unique(t0_idx, return_inverse=True)
        reg = self.region[cell]
        eps = np.float32(0.005)

        def rows(name: str) -> np.ndarray:
            return np.asarray(self.F[name][u], dtype=np.float32)  # (U, n_cells)

        def reg_mean(A: np.ndarray) -> np.ndarray:  # (U, n_regions) -> giá trị của vùng chứa ô, từng dòng
            return (A @ self.region_avg)[inv, reg]

        def rank_in_region(A: np.ndarray) -> np.ndarray:  # phân vị (0..1) của ô trong vùng, cùng ngày as-of
            out = np.empty(A.shape, dtype=np.float32)
            for m in self.region_members:
                sub = A[:, m]
                order = np.argsort(np.argsort(sub, axis=1, kind="stable"), axis=1, kind="stable")
                out[:, m] = (order + 0.5) / len(m)
            return out[inv, cell]

        ff7 = rows("ff_7d")
        t0_dates = self.dates[u]
        t0_doy = (t0_dates.dayofyear.to_numpy() - 1).clip(0, 365)
        clim_t0 = self._clim_rows("clim_ff", t0_doy, t0_dates.year.to_numpy(), use_loyo)
        reg_ff7 = reg_mean(ff7) / 7.0
        reg_ff7_anom = reg_mean(ff7 / 7.0 - clim_t0)
        vall7 = reg_mean(rows("vall_7d"))
        fwiz = rows("fwi_7d_z")
        vpd = rows("vpd13_max7d")
        # khí hậu cháy của vùng ở NGÀY MỤC TIÊU (trung bình các ô), tính theo từng (năm, ngày) duy nhất
        key = T_year.astype(np.int64) * 1000 + T_doy
        uk, kinv = np.unique(key, return_inverse=True)
        clim_T = self._clim_rows("clim_ff", (uk % 1000).astype(np.int64), (uk // 1000).astype(np.int64), use_loyo)
        reg_clim_T = (clim_T @ self.region_avg)[kinv, reg]
        hotdry = self.F["t_max_z"][t0_idx, cell].astype(np.float32) - self.F["rh_min_7d_z"][t0_idx, cell].astype(np.float32)
        return [
            reg.astype(np.float32),                                               # r_region8
            np.log1p(reg_ff7 * 1000.0).astype(np.float32),                        # r_reg_ff7_log (‰ ô có cháy/ngày)
            reg_ff7_anom.astype(np.float32),                                      # r_reg_ff7_anom
            np.log1p(vall7).astype(np.float32),                                   # r_reg_vall7_log
            reg_mean(fwiz).astype(np.float32),                                    # r_reg_fwi7z
            rank_in_region(fwiz),                                                 # r_fwi7z_rank_reg
            rank_in_region(vpd),                                                  # r_vpd_rank_reg
            hotdry,                                                               # r_hotdry_z
            reg_clim_T.astype(np.float32),                                        # r_reg_clim_ff_T
            np.log((T_clim_ff_cell + eps) / (reg_clim_T + eps)).astype(np.float32),  # r_cell_vs_reg_clim
        ]

    def labels(self, t0_idx: np.ndarray, cell: np.ndarray, lead: np.ndarray, target: str = "fire") -> np.ndarray:
        T = np.asarray(t0_idx) + np.asarray(lead)
        y = self.y_fire if target == "fire" else self.y_rain
        return y[T, cell].astype(np.int8)

    # --------------------------------------------------------------- sampling
    def sample(
        self,
        T_start,
        T_end,
        leads: tuple[int, ...],
        neg_rate: float,
        target: str = "fire",
        seed: int = 0,
        pos_rate: float = 1.0,
        warmup_days: int = 60,
    ) -> dict[str, np.ndarray]:
        """Target-day-centric sampling. Positives kept with prob pos_rate, negatives with neg_rate (weights 1/rate)."""
        rng = np.random.default_rng(seed)
        a = max(self.date_index(T_start), 0)
        b = min(self.date_index(T_end), len(self.dates) - 1)
        y = self.y_fire if target == "fire" else self.y_rain
        valid_T = self.label_valid if target == "fire" else np.ones(len(self.dates), dtype=bool)
        out = {"t0": [], "cell": [], "lead": [], "y": [], "w": []}
        for k in leads:
            Ts = np.arange(max(a, warmup_days + k), b + 1)
            Ts = Ts[valid_T[Ts]]
            if len(Ts) == 0:
                continue
            Y = y[Ts]
            pi, pc = np.nonzero(Y == 1)
            if pos_rate < 1.0:
                keep = rng.random(len(pi)) < pos_rate
                pi, pc = pi[keep], pc[keep]
            n_neg_total = int((Y == 0).sum())
            n_neg = int(round(n_neg_total * neg_rate))
            ri = rng.integers(0, len(Ts), size=int(n_neg * 1.1) + 10)
            rc = rng.integers(0, self.n_cells, size=len(ri))
            ok = Y[ri, rc] == 0
            ri, rc = ri[ok][:n_neg], rc[ok][:n_neg]
            t_idx = np.concatenate([Ts[pi], Ts[ri]])
            cells = np.concatenate([pc, rc])
            out["t0"].append(t_idx - k)
            out["cell"].append(cells)
            out["lead"].append(np.full(len(t_idx), k))
            out["y"].append(np.concatenate([np.ones(len(pi)), np.zeros(len(ri))]))
            out["w"].append(np.concatenate([np.full(len(pi), 1.0 / pos_rate), np.full(len(ri), 1.0 / neg_rate)]))
        return {k: np.concatenate(v) for k, v in out.items()}

    def full_grid_rows(self, T_start, T_end, lead: int, target: str = "fire") -> dict[str, np.ndarray]:
        """Every (target day, cell) for one lead — natural distribution for honest evaluation."""
        a = self.date_index(T_start)
        b = min(self.date_index(T_end), len(self.dates) - 1)
        Ts = np.arange(max(a, lead), b + 1)
        if target == "fire":
            Ts = Ts[self.label_valid[Ts]]
        TT, CC = np.meshgrid(Ts, np.arange(self.n_cells), indexing="ij")
        t = TT.ravel()
        c = CC.ravel()
        y = (self.y_fire if target == "fire" else self.y_rain)[t, c]
        return {"t0": t - lead, "cell": c, "lead": np.full(len(t), lead), "y": y.astype(np.int8), "T": t}


# v4.1 derived features (order must match _derived); only when the store has the state/climatology they need
DERIVED_STATE = ("ff_7d", "ff_30d", "fwi", "nb1_ff_7d")
DERIVED_FEATURES = ["d_ff7_anom", "d_ff30_anom", "d_nb1_ff7_anom", "d_fwi_anom", "d_season_ramp", "d_season_ratio_log",
                    "d_persist_x_season", "d_fwi_season_ramp"]

# v5 regional features (order must match _regional)
V5_STATE = ("ff_7d", "vall_7d", "fwi_7d_z", "vpd13_max7d", "t_max_z", "rh_min_7d_z")
V5_FEATURES = ["r_region8", "r_reg_ff7_log", "r_reg_ff7_anom", "r_reg_vall7_log", "r_reg_fwi7z", "r_fwi7z_rank_reg",
               "r_vpd_rank_reg", "r_hotdry_z", "r_reg_clim_ff_T", "r_cell_vs_reg_clim"]

# forecast-weather features for the target day (NWP model only)
NWP_FEATURES = ["nwp_t_max_T", "nwp_rh_min_T", "nwp_vpd13_T", "nwp_wind_max_T", "nwp_rain24_T", "nwp_rain_sum_to_T", "nwp_dry_days_to_T"]
