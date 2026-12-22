"""v6: đặc trưng bổ sung cho thí nghiệm Chặng C1 (reports/v6/STAGE_B_PLAN.md mục 4). Không đụng code v5.

Mọi đặc trưng chỉ dùng (i) trạng thái tại ngày as-of t0 hoặc trước đó, (ii) lịch của ngày mục tiêu T (biết trước),
(iii) thống kê cố định tính từ năm HUẤN LUYỆN (TRAIN_START → TRAIN_END, ≤ 2023). Dòng huấn luyện của năm Y dùng bản
"bỏ năm Y" (LOYO) của thống kê nhãn để nhãn của chính dòng đó không rò vào đặc trưng. 2024 (val) và 2025+ (test)
không bao giờ được đọc để tính thống kê. Kiểm tra: tests/unit/test_v6_leakage.py.

  regseason (X2)  mùa đốt của VÙNG theo ngày-trong-năm, từ nhãn VIIRS ≤ 2023 (LOYO), và tương tác với khô hạn / lễ tết
  extreme   (X3)  số ngày vượt ngưỡng cực trị (ngưỡng theo ô × tháng, từ ≤ 2023) trong 7/14/30 ngày tới t0
  nwprmse   (X5)  RMSE dự báo t_max / rh_min của vùng theo lead × mùa (từ kho sai số Open-Meteo)
  + RegionInjector: bốc sai số dự báo theo VÙNG × lead × mùa × mức mưa (thiếu mẫu → về kho chung)
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from vnfire.config import TRAIN_END, TRAIN_START

REGSEASON = ["v6_reg_season", "v6_reg_days_to_peak", "v6_rs_x_dry", "v6_rs_x_fwiz", "v6_rs_x_tet", "v6_rs_x_thanhminh"]
EXTREME = ["v6_ext_rhlow_7", "v6_ext_vpdhigh_14", "v6_ext_windhigh_14", "v6_ext_thot_14", "v6_ext_any2_30", "v6_ext_hdw_run"]
NWPRMSE = ["v6_reg_nwp_rmse_tmax", "v6_reg_nwp_rmse_rh"]
KINDS = {"regseason": REGSEASON, "extreme": EXTREME, "nwprmse": NWPRMSE}
SMOOTH_DAYS = 7  # ± ngày làm trơn đường mùa vụ của vùng


def _train_idx(dates: pd.DatetimeIndex) -> tuple[int, int]:
    a = int(np.searchsorted(dates, pd.Timestamp(TRAIN_START)))
    b = int(np.searchsorted(dates, pd.Timestamp(TRAIN_END), side="right")) - 1
    return a, b


def _circ_smooth(c: np.ndarray, k: int) -> np.ndarray:
    """Trung bình trượt vòng tròn ±k ngày dọc trục cuối (366 ngày)."""
    out = np.zeros_like(c, dtype=np.float64)
    for s in range(-k, k + 1):
        out += np.roll(c, s, axis=-1)
    return out / (2 * k + 1)


class V6Extras:
    """Tính các cột v6 cho các dòng (t0, cell, lead). `store` là FeatureStore (hoặc đối tượng giả cùng giao diện:
    dates, y_fire, label_valid, F, region, n_cells, cal (+ CAL_COLS), date_index)."""

    def __init__(self, store, kinds: list[str], pools: pd.DataFrame | None = None, cell_region: np.ndarray | None = None):
        self.store, self.kinds = store, [k for k in kinds if k]
        self.ta, self.tb = _train_idx(store.dates)
        if "regseason" in self.kinds:
            self._init_regseason()
        if "extreme" in self.kinds:
            self._init_extreme()
        if "nwprmse" in self.kinds:
            self._init_nwprmse(pools, cell_region)

    def names(self) -> list[str]:
        return [n for k in self.kinds for n in KINDS[k]]

    # ------------------------------------------------------------------ X2
    def _init_regseason(self) -> None:
        s = self.store
        nreg = int(s.region.max()) + 1
        years = np.arange(s.dates[self.ta].year, s.dates[self.tb].year + 1)
        self.rs_years = years
        C = np.zeros((len(years), nreg, 366))
        sel = np.arange(self.ta, self.tb + 1)
        sel = sel[s.label_valid[sel]]
        yy = s.dates[sel].year.to_numpy() - years[0]
        dd = (s.dates[sel].dayofyear.to_numpy() - 1).clip(0, 365)
        Y = np.asarray(s.y_fire[sel] > 0, dtype=np.float64)  # (days, cells) — CHỈ năm huấn luyện
        R = np.zeros((s.n_cells, nreg))
        R[np.arange(s.n_cells), s.region] = 1.0
        per_reg = Y @ R  # (days, regions)
        for i in range(len(sel)):
            C[yy[i], :, dd[i]] += per_reg[i]
        tot = C.sum(axis=0)

        def curve(c: np.ndarray) -> np.ndarray:
            sm = _circ_smooth(c, SMOOTH_DAYS)
            return sm / np.maximum(sm.sum(axis=-1, keepdims=True), 1e-9) * 366.0  # trung bình = 1

        self.rs_all = curve(tot)                                   # (regions, 366): dùng cho val/test
        self.rs_loyo = np.stack([curve(tot - C[i]) for i in range(len(years))])  # (years, regions, 366)
        self.rs_peak_all = self.rs_all.argmax(axis=-1)
        self.rs_peak_loyo = self.rs_loyo.argmax(axis=-1)

    def _regseason(self, t0, cell, lead) -> list[np.ndarray]:
        s = self.store
        T = t0 + lead
        Td = s.dates[0] + pd.to_timedelta(T, unit="D")
        doy = (Td.dayofyear.to_numpy() - 1).clip(0, 365)
        yi = Td.year.to_numpy() - self.rs_years[0]
        reg = s.region[cell]
        v = self.rs_all[reg, doy].copy()
        pk = self.rs_peak_all[reg].copy()
        m = (yi >= 0) & (yi < len(self.rs_years))  # dòng của năm huấn luyện → bản bỏ chính năm đó
        v[m] = self.rs_loyo[yi[m], reg[m], doy[m]]
        pk[m] = self.rs_peak_loyo[yi[m], reg[m]]
        dpk = ((pk - doy + 183) % 366 - 183).astype(np.float32)  # >0: đỉnh mùa còn ở phía trước
        from vnfire.features.samples import CAL_COLS

        cal = s.cal[T]
        tet = cal[:, CAL_COLS.index("tet_window")]
        tm = cal[:, CAL_COLS.index("thanh_minh_term")]
        dry = np.asarray(s.F["dry_days"][t0, cell], dtype=np.float32)
        fz = np.asarray(s.F["fwi_7d_z"][t0, cell], dtype=np.float32)
        v = v.astype(np.float32)
        return [v, dpk, v * np.log1p(np.maximum(dry, 0)), v * fz, v * tet, v * tm]

    # ------------------------------------------------------------------ X3
    def _init_extreme(self) -> None:
        s = self.store
        months = s.dates.month.to_numpy()
        tr = np.zeros(len(s.dates), bool)
        tr[self.ta:self.tb + 1] = True
        thr = {}
        for v, q in (("rh_min", 10), ("vpd13", 90), ("wind_max", 90), ("t_max", 90)):
            A = np.asarray(s.F[v], dtype=np.float32)
            t = np.zeros((13, s.n_cells), np.float32)
            for mo in range(1, 13):
                idx = np.nonzero(tr & (months == mo))[0]
                t[mo] = np.nanpercentile(A[idx], q, axis=0)
            thr[v] = t
        self.ext_thr = thr  # ngưỡng ô × tháng, chỉ từ năm huấn luyện

        def ind(v: str, below: bool) -> np.ndarray:
            A = np.asarray(s.F[v], dtype=np.float32)
            t = thr[v][months]
            return (A < t) if below else (A > t)

        rl, vh, wh, th = ind("rh_min", True), ind("vpd13", False), ind("wind_max", False), ind("t_max", False)
        any2 = (rl.astype(np.int8) + vh + wh + th) >= 2

        def csum(b: np.ndarray) -> np.ndarray:
            c = np.zeros((b.shape[0] + 1, b.shape[1]), np.int32)
            np.cumsum(b, axis=0, out=c[1:])
            return c

        self.ext_cs = {"rl": csum(rl), "vh": csum(vh), "wh": csum(wh), "th": csum(th), "a2": csum(any2)}
        run = np.zeros(any2.shape, np.int16)
        r = np.zeros(any2.shape[1], np.int16)
        for t in range(any2.shape[0]):
            r = np.where(any2[t], np.minimum(r + 1, 999), 0).astype(np.int16)
            run[t] = r
        self.ext_run = run

    def _window(self, key: str, t0, cell, k: int) -> np.ndarray:
        c = self.ext_cs[key]  # c[i] = tổng các ngày < i → cửa sổ [t0-k+1, t0] = c[t0+1] - c[max(t0-k+1, 0)]
        lo = np.maximum(t0 - k + 1, 0)
        return (c[t0 + 1, cell] - c[lo, cell]).astype(np.float32)

    def _extreme(self, t0, cell, lead) -> list[np.ndarray]:
        return [self._window("rl", t0, cell, 7), self._window("vh", t0, cell, 14), self._window("wh", t0, cell, 14),
                self._window("th", t0, cell, 14), self._window("a2", t0, cell, 30),
                self.ext_run[t0, cell].astype(np.float32)]

    # ------------------------------------------------------------------ X5
    def _init_nwprmse(self, pools: pd.DataFrame, cell_region: np.ndarray) -> None:
        nreg = int(self.store.region.max()) + 1
        p = pools.assign(region=cell_region[pools["cell_idx"].to_numpy()])
        tab = np.zeros((2, nreg, 8, 2), np.float32)  # (var, region, lead, dry)
        for j, v in enumerate(("res_t_max", "res_rh_min")):
            g_all = p.groupby(["lead", "dry_season"])[v].apply(lambda x: float(np.sqrt((x ** 2).mean())))
            g_reg = p.groupby(["region", "lead", "dry_season"])[v].agg(["size", lambda x: float(np.sqrt((x ** 2).mean()))])
            for r in range(nreg):
                for ld in range(1, 8):
                    for dr in (0, 1):
                        key = (r, ld, dr)
                        if key in g_reg.index and g_reg.loc[key, "size"] >= 100:
                            tab[j, r, ld, dr] = g_reg.loc[key].iloc[1]
                        else:
                            tab[j, r, ld, dr] = g_all.get((ld, dr), np.nan)
        self.nwp_tab = tab

    def _nwprmse(self, t0, cell, lead) -> list[np.ndarray]:
        s = self.store
        T = t0 + lead
        mon = (s.dates[0] + pd.to_timedelta(T, unit="D")).month.to_numpy()
        dry = np.isin(mon, [11, 12, 1, 2, 3, 4]).astype(np.int64)
        reg = s.region[cell]
        ld = np.clip(lead, 1, 7)
        return [self.nwp_tab[0, reg, ld, dry], self.nwp_tab[1, reg, ld, dry]]

    # ------------------------------------------------------------------
    def make(self, t0, cell, lead) -> np.ndarray:
        t0, cell, lead = (np.asarray(x, dtype=np.int64) for x in (t0, cell, lead))
        cols: list[np.ndarray] = []
        for k in self.kinds:
            cols += getattr(self, f"_{k}")(t0, cell, lead)
        if not cols:
            return np.zeros((len(t0), 0), np.float32)
        return np.stack(cols, axis=1).astype(np.float32)


class RegionInjector:
    """Như nwp_error.ErrorInjector nhưng nhóm thêm theo VÙNG của ô (kho có 16 ô: ĐB sông Hồng không có ô nào →
    luôn về kho chung; nhóm < 30 mẫu → về nhóm (lead, mùa, mưa) chung, rồi về kho theo lead)."""

    def __init__(self, pools: pd.DataFrame, cell_region: np.ndarray, seed: int = 0, min_n: int = 30):
        from vnfire.features.nwp_error import ErrorInjector

        self.base = ErrorInjector(pools, seed=seed)
        self.rng = self.base.rng
        self.min_n = min_n
        cols = ["res_t_max", "res_rh_min", "res_vpd13", "res_wind_max", "rain24"]
        p = pools.assign(region=cell_region[pools["cell_idx"].to_numpy()])
        self.groups = {tuple(int(x) for x in k): g[cols].to_numpy(np.float32)
                       for k, g in p.groupby(["region", "lead", "dry_season", "rain_bin"])}

    def draw_region(self, lead, dry, truth_rain, region) -> np.ndarray:
        from vnfire.features.nwp_error import RAIN_BINS

        n = len(lead)
        out = np.zeros((n, 5), np.float32)
        rb = np.digitize(truth_rain, RAIN_BINS[1:-1])
        keys = np.stack([region, lead, dry, rb], axis=1)
        uniq, inv = np.unique(keys, axis=0, return_inverse=True)
        inv = inv.ravel()
        for ui, u in enumerate(uniq):
            idx = np.nonzero(inv == ui)[0]
            pool = self.groups.get(tuple(int(x) for x in u))
            if pool is None or len(pool) < self.min_n:
                pool = self.base.groups.get(tuple(int(x) for x in u[1:]))
                if pool is None or len(pool) < 20:
                    pool = self.base.fallback[int(u[1])]
            out[idx] = pool[self.rng.integers(0, len(pool), size=len(idx))]
        return out


def inject_nwp_any(store, t0, cell, lead, inj) -> dict[str, np.ndarray]:
    """= nwp_features.inject_nwp, nhận cả RegionInjector (bốc theo vùng của ô)."""
    from vnfire.features.nwp_features import inject_nwp
    from vnfire.features.samples import NWP_FEATURES

    if not isinstance(inj, RegionInjector):
        return inject_nwp(store, t0, cell, lead, inj)
    F = store.F
    n = len(t0)
    out = {k: np.zeros(n, dtype=np.float32) for k in NWP_FEATURES}
    rain_sum = np.zeros(n, dtype=np.float32)
    run = F["dry_days"][t0, cell].astype(np.float32).copy()
    for j in range(1, int(lead.max()) + 1):
        m = lead >= j
        if not m.any():
            break
        tj, cj = t0[m] + j, cell[m]
        truth_rain = F["rain24"][tj, cj]
        mon = store.dates[tj].month.to_numpy()
        dry = np.isin(mon, [11, 12, 1, 2, 3, 4]).astype(np.int64)
        draw = inj.draw_region(np.full(m.sum(), j, dtype=np.int64), dry, truth_rain, store.region[cj])
        fc_rain = np.maximum(draw[:, 4], 0.0)
        rain_sum[m] += fc_rain
        run[m] = np.where(fc_rain < 1.0, run[m] + 1.0, 0.0)
        last = m.copy()
        last[m] = lead[m] == j
        if last.any():
            sel = lead[m] == j
            ti, ci = tj[sel], cj[sel]
            out["nwp_t_max_T"][last] = F["t_max"][ti, ci] + draw[sel, 0]
            out["nwp_rh_min_T"][last] = np.clip(F["rh_min"][ti, ci] + draw[sel, 1], 1, 100)
            out["nwp_vpd13_T"][last] = np.maximum(F["vpd13"][ti, ci] + draw[sel, 2], 0)
            out["nwp_wind_max_T"][last] = np.maximum(F["wind_max"][ti, ci] + draw[sel, 3], 0)
            out["nwp_rain24_T"][last] = fc_rain[sel]
    out["nwp_rain_sum_to_T"] = rain_sum
    out["nwp_dry_days_to_T"] = run
    return out
