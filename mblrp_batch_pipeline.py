
#!/usr/bin/env python3

"""
MBLRP (RBL1) Daily -> 15-min Disaggregation — Batch Pipeline
(모델 기본 setting 설정, seed 고정, 1회 구동)
Features:
- Multi-station calibration from 15-min observations (simulation-based GMM)
- Disaggregation of daily -> 15-min with exact day-sum equality
- Parameter tying: monthly / 4-season / annual
- Parallelization (joblib if available; else serial)
- Logging (master and per-station logs under ./out/logs)
- Validation reports (15-min & 1h mean/var/AC, dry fraction, day-sum check, extreme quantiles)

- 파라미터(YAML/JSON): ./outputs/params/mblrp_params_{station}.yaml
- 분해 15분 시계열(CSV): ./outputs/disagg_15min/mblrp_15min_{station}.csv
- 검증 리포트(CSV): ./outputs/validation/validation_{station}.csv
- 배치 인덱스: ./outputs/batch_outputs_index.csv (스테이션별 출력 경로 요약)

Usage:
    python mblrp_batch_pipeline.py

Edit the CONFIG section to set station list and file paths.
"""
from __future__ import annotations
import os, sys, math, json, time, logging
from pathlib import Path
from dataclasses import dataclass
from typing import Dict, Tuple, Iterable, List

import numpy as np
import pandas as pd


# Optional libs
try:
    from scipy.optimize import minimize
    _SCIPY_OK = True
except Exception:
    _SCIPY_OK = False

try:
    import yaml
    _YAML_OK = True
except Exception:
    _YAML_OK = False

try:
    from joblib import Parallel, delayed
    _JOBLIB_OK = True
except Exception:
    _JOBLIB_OK = False

# -------------------------
# CONFIG
# -------------------------
INPUT_15MIN_CSV = "data/obs/obs_15min_2000_2024.csv"
INPUT_DAILY_CSV = "data/gcm/Historical_0.csv"
OUT_DIR = "outputs"

# Stations to run
STATIONS: List[int] = [108]

# Time and thresholds
DT_MIN = 15
WET_THRESHOLD_MM = 0.05
RANDOM_SEED = 42

# NEW: intensity cap (mm/h) 180>200
CAP_INTENSITY_MMPH_CAL   = None     # 캘리브레이션(시뮬레이션) 시 상한. 15min 강우량 상한*4
CAP_INTENSITY_MMPH_DISAGG= None     # 분해 시 상한. 

# Calibration controls
SIM_DAYS_PER_MONTH = 300
MAX_TRIES_DAY_POSITIVE = 10

# Stats weights
STAT_WEIGHTS = {
    "mean15":1.0, "var15":1.0, "ac1_15":1.2, "dryfrac15":1.0,
    "mean1h":2.0, "var1h":2.0,
    # (꼬리 억제)
    "q95_15": 3.0, "q99_15": 8.0,
    "q95_1h": 3.0, "q99_1h": 9.0,
    "q95_i30": 1.5, "q99_i30": 3.0
}

# Bounds and initial guess
BOUNDS = {"lambda":(0.05,18.0), "kappa":(0.5,12.0), "phi":(0.05,8.0),
        "alpha":(0.8,4.5), "nu":(0.30, 20.0), "mu":(0.1, 10.0)}
INIT_GUESS = {"lambda":0.6, "kappa":2.0, "phi":0.8, "alpha":1.8, "nu":3.0, "mu":1.5}

# Tying mode: 'monthly' | 'seasonal4' | 'annual'
TIE_MODE = "seasonal4"

# Parallel
N_JOBS = 1

# Logging
LOG_DIR = Path(OUT_DIR) / "logs"
LOG_DIR.mkdir(parents=True, exist_ok=True)
def get_logger(name: str, logfile: Path) -> logging.Logger:
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter("[%(asctime)s] %(levelname)s - %(message)s")
    fh = logging.FileHandler(logfile, encoding="utf-8")
    fh.setFormatter(fmt); logger.addHandler(fh)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt); logger.addHandler(sh)
    return logger
MASTER_LOG = get_logger("master", LOG_DIR / "master_batch.log")

def _to_builtin(obj):
    import numpy as np
    if isinstance(obj, dict):
        return {str(k): _to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_builtin(x) for x in obj]
    if isinstance(obj, np.ndarray):
        return [_to_builtin(x) for x in obj.tolist()]
    if isinstance(obj, (np.floating, np.float32, np.float64)):
        return float(obj)
    if isinstance(obj, (np.integer, np.int32, np.int64)):
        return int(obj)
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    return obj

# -------------------------
# I/O
# -------------------------
def load_obs_15min(path: str, station: int | str, dt_min: int = 15) -> pd.Series:
    df = pd.read_csv(path, low_memory=False)
    # detect datetime column
    dt_col = None
    for c in df.columns:
        lc = str(c).strip().lower()
        if lc in {"datetime", "time", "timestamp", "일시"}:
            dt_col = c; break
    if dt_col is None: dt_col = df.columns[0]
    df[dt_col] = pd.to_datetime(df[dt_col])
    if str(station) not in df.columns:
        raise KeyError(f"Station {station} not in {path}")
    s = pd.to_numeric(df[str(station)], errors="coerce").clip(lower=0).fillna(0.0)
    s.index = df[dt_col]
    try:
        full_idx = pd.date_range(s.index.min(), s.index.max(), freq=f"{dt_min}min")
        s = s.reindex(full_idx).fillna(0.0)
    except Exception:
        pass
    s.name = str(station); return s

def load_daily_wide(path: str, station: int | str) -> pd.Series:
    df = pd.read_csv(path)
    if str(station) not in df.columns:
        raise KeyError(f"Station {station} not in {path}")
    dt = pd.to_datetime(dict(year=df["year"], month=df["month"], day=df["day"]))
    s = pd.to_numeric(df[str(station)], errors="coerce").fillna(0.0).clip(lower=0)
    s.index = dt; s.name = str(station)
    full_idx = pd.date_range(s.index.min(), s.index.max(), freq="1D")
    s = s.reindex(full_idx).fillna(0.0)
    return s

def resample_to_hourly(s15: pd.Series) -> pd.Series:
    return s15.resample("1H").sum(min_count=1).fillna(0.0)

# -------------------------
# Targets
# -------------------------
def ac1_np(x: np.ndarray) -> float:
    if len(x) < 3: return 0.0
    xm = float(np.mean(x)); denom = float(np.sum((x - xm)**2))
    return float(np.sum((x[:-1]-xm)*(x[1:]-xm))/denom) if denom>0 else 0.0

def compute_monthly_targets(s15: pd.Series, wet_thr: float = 0.05) -> pd.DataFrame:
    """
    월별 타깃 통계 산출 (+ i30 분위수 추가)
    - mean/var (15min, 1h), ac1_15, dryfrac15
    - q95/q99 (15min, 1h, i30=연속 2칸 합)
    """
    df = pd.DataFrame({"r": s15})
    df["m"] = df.index.month
    stats = []

    for m, grp in df.groupby("m"):
        r = grp["r"].astype(float).values
        r = np.nan_to_num(r, nan=0.0, posinf=0.0, neginf=0.0)

        # 15분 기본통계
        mean15 = float(np.mean(r))
        var15  = float(np.var(r))
        ac1_15 = ac1_np(r)
        dryfrac15 = float(np.mean(r < wet_thr))

        # 1시간(=4칸 합)
        r1 = r
        if len(r1) % 4 != 0:
            r1 = r1[: len(r1)//4 * 4]
        r1h = r1.reshape(-1, 4).sum(axis=1)
        mean1h = float(np.mean(r1h)) if len(r1h) else 0.0
        var1h  = float(np.var(r1h))  if len(r1h) else 0.0

        # i30 = 연속 2칸(30분) 합
        i30 = r[:-1] + r[1:] if len(r) >= 2 else np.array([], dtype=float)

        # 분위수
        q95_15 = float(np.quantile(r,    0.95)) if len(r)    else 0.0
        q99_15 = float(np.quantile(r,    0.99)) if len(r)    else 0.0
        q95_1h = float(np.quantile(r1h,  0.95)) if len(r1h)  else 0.0
        q99_1h = float(np.quantile(r1h,  0.99)) if len(r1h)  else 0.0
        q95_i30= float(np.quantile(i30,  0.95)) if len(i30)  else 0.0
        q99_i30= float(np.quantile(i30,  0.99)) if len(i30)  else 0.0

        stats.append({
            "month": int(m),
            "mean15": mean15, "var15": var15, "ac1_15": ac1_15, "dryfrac15": dryfrac15,
            "mean1h": mean1h, "var1h": var1h,
            "q95_15": q95_15, "q99_15": q99_15,
            "q95_1h": q95_1h, "q99_1h": q99_1h,
            "q95_i30": q95_i30, "q99_i30": q99_i30,
        })

    return pd.DataFrame(stats).set_index("month").sort_index()


# -------------------------
# MBLRP (RBL1) simulation
# -------------------------
@dataclass
class MBLRPParams:
    lambd: float; kappa: float; phi: float; alpha: float; nu: float; mu: float
    @classmethod
    def from_dict(cls, d: Dict[str, float]) -> "MBLRPParams":
        return cls(d["lambda"], d["kappa"], d["phi"], d["alpha"], d["nu"], d["mu"])
    def to_dict(self) -> Dict[str, float]:
        return {"lambda": self.lambd, "kappa": self.kappa, "phi": self.phi,
                "alpha": self.alpha, "nu": self.nu, "mu": self.mu}


import math
try:
    from numba import njit
    _NUMBA_OK = True
except Exception:
    _NUMBA_OK = False

if _NUMBA_OK:
    @njit(cache=True)
    def _accumulate_cells_to_bins(cell_starts, durations, intensities, dt_h, n, ts):
        # ts: shape (n,) float64
        for k in range(cell_starts.shape[0]):
            c_start = cell_starts[k]
            D = durations[k]
            X = intensities[k]
            c_end = c_start + D
            i0 = max(0, int(math.floor(c_start / dt_h)))
            i1 = min(n - 1, int(math.floor(c_end / dt_h)))
            for i in range(i0, i1 + 1):
                bin_start = i * dt_h
                bin_end = bin_start + dt_h
                overlap = max(0.0, min(bin_end, c_end) - max(bin_start, c_start))
                if overlap > 0.0:
                    ts[i] += X * overlap


def simulate_mblrp_day(params: MBLRPParams, dt_min: int = 15, seed: int | None = None,
                    cap_intensity_mmph: float | None = None) -> np.ndarray:
    rng = np.random.default_rng(seed)
    dt_h = dt_min / 60.0
    n = int(round(24 / dt_h))
    ts = np.zeros(n, np.float64)
    k = rng.poisson(params.lambd)
    if k <= 0: return ts

    for t0 in rng.uniform(0.0, 24.0, k):
        eta = rng.gamma(params.alpha, 1.0 / params.nu)
        L   = rng.exponential(1.0 / (params.phi * eta))
        m   = rng.poisson((params.kappa * eta) * L)
        if m <= 0:
            continue

        cs = t0 + rng.uniform(0.0, L, m)                 # cell_starts
        du = rng.exponential(1.0 / eta, m)               # durations
        ix = rng.exponential(params.mu, m)               # intensities
        if cap_intensity_mmph is not None:
            ix = np.minimum(ix, cap_intensity_mmph)

        if _NUMBA_OK:
            _accumulate_cells_to_bins(cs.astype(np.float64), du.astype(np.float64), ix.astype(np.float64),
                                    np.float64(dt_h), np.int64(n), ts)
        else:
            for c, D, x in zip(cs, du, ix):
                s, e = c, c + D
                i0 = max(0, int(math.floor(s / dt_h)))
                i1 = min(n - 1, int(math.floor(e / dt_h)))
                for i in range(i0, i1 + 1):
                    bs, be = i * dt_h, (i + 1) * dt_h
                    ov = min(be, e) - max(bs, s)
                    if ov > 0.0:
                        ts[i] += x * ov
    return ts

def simulate_mblrp_days(params: MBLRPParams, days: int, dt_min: int = 15, seed: int | None = None, cap_intensity_mmph: float| None=None) -> np.ndarray:
    rng = np.random.default_rng(seed); out = []
    for _ in range(days):
        ts = simulate_mblrp_day(params, dt_min=dt_min,
                                seed=int(rng.integers(0, 1_000_000_000)),
                                cap_intensity_mmph=cap_intensity_mmph)
        out.append(ts)
    return np.concatenate(out, axis=0)

# -------------------------
# Objective & calibration
# -------------------------
def _stats_from_series(r15: np.ndarray, wet_thr: float) -> Dict[str, float]:
    mean15 = float(np.mean(r15)); var15 = float(np.var(r15))
    if np.allclose(r15, 0): ac1_15 = 0.0
    else:
        x = r15 - np.mean(r15); denom = float(np.sum(x*x))
        ac1_15 = float(np.sum(x[:-1]*x[1:]) / denom) if denom>0 else 0.0
    dryfrac15 = float(np.mean(r15 < wet_thr))

    r = r15
    if len(r) % 4 != 0: r = r[: len(r)//4 * 4]
    r1h = r.reshape(-1,4).sum(axis=1); mean1h = float(np.mean(r1h)); var1h = float(np.var(r1h))

    q95_15 = float(np.quantile(r15, 0.95)) if len(r15) else 0.0
    q99_15 = float(np.quantile(r15, 0.99)) if len(r15) else 0.0
    q95_1h = float(np.quantile(r1h, 0.95)) if len(r1h) else 0.0
    q99_1h = float(np.quantile(r1h, 0.99)) if len(r1h) else 0.0

     # 30-min intensity (15분 2칸 합)
    if len(r15) >= 2:
        i30 = r15[:-1] + r15[1:]
        q99_i30 = float(np.quantile(i30, 0.99))
    else:
        q99_i30 = 0.0
    return {
      "mean15": mean15, "var15": var15, "ac1_15": ac1_15, "dryfrac15": dryfrac15,
      "mean1h": mean1h, "var1h": var1h,
      "q95_15": q95_15, "q99_15": q99_15, "q95_1h": q95_1h, "q99_1h": q99_1h,
      "q99_i30": q99_i30
    }

def _loss(sim_stats: Dict[str, float], tgt_stats: Dict[str, float], weights: Dict[str, float]) -> float:
    eps = 1e-8; L = 0.0
    for k, w in weights.items():
        if w <= 0: continue
        a = sim_stats.get(k, np.nan); b = tgt_stats.get(k, np.nan)
        if not np.isfinite(a) or not np.isfinite(b): continue
        denom = max(abs(b), eps); L += w * ((a - b)/denom)**2
    return float(L)

def _theta_vec_to_params(theta: np.ndarray) -> MBLRPParams:
    return MBLRPParams(lambd=theta[0], kappa=theta[1], phi=theta[2], alpha=theta[3], nu=theta[4], mu=theta[5])

def _param_bounds_arrays():
    lows = np.array([BOUNDS[k][0] for k in ["lambda","kappa","phi","alpha","nu","mu"]], dtype=float)
    highs= np.array([BOUNDS[k][1] for k in ["lambda","kappa","phi","alpha","nu","mu"]], dtype=float)
    return lows, highs

def calibrate_month_params(tgt_stats: Dict[str, float], dt_min: int = 15, days: int = 300,
                        seed: int = 1234, init_guess: Dict[str, float] | None = None,
                        verbose: bool = False) -> Dict[str, float]:
    rng = np.random.default_rng(seed); lows, highs = _param_bounds_arrays()
    if init_guess is None:
        theta0 = np.array([INIT_GUESS[k] for k in ["lambda","kappa","phi","alpha","nu","mu"]], dtype=float)
    else:
        theta0 = np.array([init_guess[k] for k in ["lambda","kappa","phi","alpha","nu","mu"]], dtype=float)
    theta0 = np.clip(theta0, lows, highs)
    def obj(theta: np.ndarray) -> float:
        theta = np.clip(theta, lows, highs); p = _theta_vec_to_params(theta)
        r = simulate_mblrp_days(p, days=days, dt_min=dt_min, seed=int(rng.integers(0,1_000_000_000)),
                                cap_intensity_mmph=CAP_INTENSITY_MMPH_CAL)
        sim_stats = _stats_from_series(r, WET_THRESHOLD_MM)
        return _loss(sim_stats, tgt_stats, STAT_WEIGHTS)
    best_theta = theta0.copy(); best_loss = obj(best_theta)
    for _ in range(60):
        cand = rng.uniform(lows, highs); L = obj(cand)
        if L < best_loss: best_loss, best_theta = L, cand.copy()
    if _SCIPY_OK:
        res = minimize(obj, best_theta, method="Nelder-Mead",
                    options={"maxiter":150,"xatol":1e-3,"fatol":1e-3,"disp":verbose})
        if res.success and res.fun < best_loss: best_loss, best_theta = float(res.fun), res.x.copy()
    else:
        step = (highs - lows) * 0.15
        for _ in range(120):
            cand = best_theta + rng.normal(0, step); cand = np.clip(cand, lows, highs); L = obj(cand)
            if L < best_loss: best_loss, best_theta = L, cand.copy(); step *= 0.9
            else: step *= 0.98
    return _theta_vec_to_params(best_theta).to_dict()

def calibrate_group_params(targets_by_month: Dict[int, Dict[str,float]], months_in_group: List[int],
                        dt_min: int = 15, days: int = 300, seed: int = 555,
                        init_guess: Dict[str,float] | None = None, verbose: bool = False) -> Dict[str,float]:
    rng = np.random.default_rng(seed); lows, highs = _param_bounds_arrays()
    if init_guess is None:
        theta0 = np.array([INIT_GUESS[k] for k in ["lambda","kappa","phi","alpha","nu","mu"]], dtype=float)
    else:
        theta0 = np.array([init_guess[k] for k in ["lambda","kappa","phi","alpha","nu","mu"]], dtype=float)
    theta0 = np.clip(theta0, lows, highs)
    def obj(theta: np.ndarray) -> float:
        theta = np.clip(theta, lows, highs); p = _theta_vec_to_params(theta); total = 0.0
        for _m in months_in_group:
            r = simulate_mblrp_days(p, days=days, dt_min=dt_min, seed=int(rng.integers(0,1_000_000_000)))
            sim_stats = _stats_from_series(r, WET_THRESHOLD_MM)
            total += _loss(sim_stats, targets_by_month[_m], STAT_WEIGHTS)
        return total / max(1, len(months_in_group))
    best_theta = theta0.copy(); best_loss = obj(best_theta)
    for _ in range(60):
        cand = rng.uniform(lows, highs); L = obj(cand)
        if L < best_loss: best_loss, best_theta = L, cand.copy()
    if _SCIPY_OK:
        res = minimize(obj, best_theta, method="Nelder-Mead",
                    options={"maxiter":300,"xatol":1e-3,"fatol":1e-3,"disp":verbose})
        if res.success and res.fun < best_loss: best_loss, best_theta = float(res.fun), res.x.copy()
    else:
        step = (highs - lows) * 0.15
        for _ in range(150):
            cand = best_theta + rng.normal(0, step); cand = np.clip(cand, lows, highs); L = obj(cand)
            if L < best_loss: best_loss, best_theta = L, cand.copy(); step *= 0.9
            else: step *= 0.98
    return _theta_vec_to_params(best_theta).to_dict()

# -------------------------
# Tying & station calibration
# -------------------------
SEASON_GROUPS = {"DJF":[12,1,2], "MAM":[3,4,5], "JJA":[6,7,8], "SON":[9,10,11]}

def calibrate_params_for_station(station: int, s15: pd.Series, logger: logging.Logger):
    targets_df = compute_monthly_targets(s15, wet_thr=WET_THRESHOLD_MM)
    logger.info(f"Computed monthly targets for station {station}.")
    targets_by_month = {int(m): targets_df.loc[m].to_dict() for m in targets_df.index}

    params_by_month: Dict[int, Dict[str, float]] = {}

    if TIE_MODE == "monthly":
        for m in range(1, 13):
            if m not in targets_by_month:
                params_by_month[m] = INIT_GUESS.copy()
                continue
            logger.info(f"[{station}] Calibrating month {m} ...")
            pm = calibrate_month_params(
                targets_by_month[m],
                dt_min=DT_MIN, days=SIM_DAYS_PER_MONTH,
                seed=RANDOM_SEED + station + m * 17,
                init_guess=INIT_GUESS, verbose=False
            )
            params_by_month[m] = pm

    elif TIE_MODE == "seasonal4":
        for name, months in SEASON_GROUPS.items():
            months_avail = [m for m in months if m in targets_by_month]
            logger.info(f"[{station}] season={name}, months_avail={months_avail}")

            # # (선택) 월별 타깃 통계 로그
            # for mm in months_avail:
            #     t = targets_by_month[mm]
            #     logger.info(
            #         f"[{station}] season={name} month={mm} "
            #         f"mean15={t['mean15']:.4f} var15={t['var15']:.4f} "
            #         f"ac1_15={t['ac1_15']:.3f} dry15={t['dryfrac15']:.3f} "
            #         f"mean1h={t['mean1h']:.4f} var1h={t['var1h']:.4f}"
            #     )

            if not months_avail:
                logger.warning(f"[{station}] season={name} has no targets; using INIT_GUESS.")
                for m in months:
                    params_by_month[m] = INIT_GUESS.copy()
                continue

            # ★ 계절별 공통 파라미터 추정
            pg = calibrate_group_params(
                targets_by_month, months_avail,
                dt_min=DT_MIN, days=SIM_DAYS_PER_MONTH,
                seed=RANDOM_SEED + station + (abs(hash(name)) % 1000),
                init_guess=INIT_GUESS, verbose=False
            )

            # 계절의 월들에 동일 파라미터 배정
            for m in months:
                params_by_month[m] = pg.copy()

    elif TIE_MODE == "annual":
        months_avail = [m for m in range(1, 13) if m in targets_by_month]
        logger.info(f"[{station}] Calibrating ANNUAL shared params ...")
        pg = calibrate_group_params(
            targets_by_month, months_avail,
            dt_min=DT_MIN, days=SIM_DAYS_PER_MONTH,
            seed=RANDOM_SEED + station,
            init_guess=INIT_GUESS, verbose=False
        )
        for m in range(1, 13):
            params_by_month[m] = pg.copy()

    else:
        raise ValueError(f"Unknown TIE_MODE: {TIE_MODE}")

    # 🔧 키 타입 통일 + 누락 월 보정(안전망)
    params_by_month = {int(k): v for k, v in params_by_month.items()}
    for m in range(1, 13):
        if m not in params_by_month:
            params_by_month[m] = INIT_GUESS.copy()

    return params_by_month, targets_df

# -------------------------
# Disaggregation & saving
# -------------------------
def disaggregate_daily_series(daily: pd.Series,
                              params_by_month: Dict[int, Dict[str, float]],
                              dt_min: int = 15, seed: int = 2025) -> pd.Series:
    """
    - 시뮬레이션 결과(ts)를 일합(P)에 맞춰 스케일링한 뒤,
      mm/h 상한(CAP_INTENSITY_MMPH_DISAGG)을 mm/칸 단위로 환산하여
      '워터-필링'식 재분배로 강제. (일합은 보존)
    - 시뮬레이션 합(s)이 너무 작아 과도 스케일이 걸릴 경우 재시도.
    """
    rng = np.random.default_rng(seed)
    dt_h = dt_min / 60.0
    n = int(round(24 / dt_h))

    # 상한(mm/칸) 계산 (정의되어 있지 않으면 None)
    try:
        cap_step = CAP_INTENSITY_MMPH_DISAGG * dt_h if CAP_INTENSITY_MMPH_DISAGG is not None else None
    except NameError:
        cap_step = None

    MIN_SIM_SUM_RATIO = 0.5     # s/P가 이보다 작으면 재시도 (과도 스케일 방지)
    MAX_REDIST_ITERS  = 3       # 워터-필링 반복 횟수

    def _waterfill_cap(arr: np.ndarray, cap: float, iters: int = 3) -> np.ndarray:
        """스케일 이후 상한(cap) 초과분을 여유칸으로 재분배(일합 보존)."""
        if cap is None or cap <= 0:
            return arr
        a = arr.astype(np.float64, copy=True)
        for _ in range(iters):
            over = np.maximum(a - cap, 0.0)
            excess = float(over.sum())
            if excess <= 0:
                break
            a = np.minimum(a, cap)
            room = np.maximum(cap - a, 0.0)
            room_sum = float(room.sum())
            if room_sum > 0:
                a += excess * (room / room_sum)
            else:
                # 모든 칸이 cap에 걸려 더 이상 분배 불가 → 아주 드문 케이스
                # 일합 보존 위해 균등 분산(미세 위반 가능성 ↓)
                a += excess / len(a)
        return a

    chunks = []
    idx_all = []

    for dt_day, P in daily.items():
        P = float(P)
        m = int(pd.Timestamp(dt_day).month)
        p = MBLRPParams.from_dict(params_by_month[m])

        if P <= 0.0:
            arr = np.zeros(n, dtype=float)
        else:
            arr = None
            for _ in range(MAX_TRIES_DAY_POSITIVE):
                ts = simulate_mblrp_day(
                    p,
                    dt_min=dt_min,
                    seed=int(rng.integers(0, 1_000_000_000)),
                    cap_intensity_mmph=None  # ← 사전캡은 유지 가능하지만, 핵심은 '스케일 이후' 캡
                )
                s = float(np.sum(ts))
                if s <= 0.0 or s < P * MIN_SIM_SUM_RATIO:
                    # 너무 작은 합 → 과도 스케일 유발 → 재시도
                    continue

                # 우선 스케일로 일합 맞춤
                a = ts * (P / s)

                # 스케일 이후 상한 적용 + 재분배
                a = _waterfill_cap(a, cap_step, iters=MAX_REDIST_ITERS)

                # 혹시 수치 오차로 일합이 약간 틀어졌다면 재정규화
                s2 = float(a.sum())
                if s2 > 0:
                    a *= (P / s2)

                arr = a
                break

            if arr is None:
                # 비상 플랜(드물게 발생): 균질 블록 분배
                arr = np.zeros(n, dtype=float)
                k_blocks = int(min(8, max(1, math.ceil(P / 10))))
                block_len = max(1, int(round(60 // dt_min)))  # 대략 1시간 블록
                starts = rng.choice(np.arange(0, max(1, n - block_len)), size=k_blocks, replace=False)
                w = rng.random(k_blocks); w /= w.sum()
                for st, ww in zip(starts, w):
                    arr[st:st+block_len] += (P * ww) / block_len
                if cap_step is not None:
                    arr = _waterfill_cap(arr, cap_step, iters=MAX_REDIST_ITERS)

        base = pd.Timestamp(dt_day)
        idx = pd.date_range(
            base,
            base + pd.Timedelta(hours=24) - pd.Timedelta(minutes=dt_min),
            freq=f"{dt_min}min"
        )
        chunks.append(arr)
        idx_all.append(idx)

    r15 = pd.Series(np.concatenate(chunks), index=pd.DatetimeIndex(np.concatenate(idx_all)))
    r15.name = daily.name
    return r15


def save_params_yaml(params_by_month: Dict[int, Dict[str,float]], station: int | str, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"mblrp_params_{station}.yaml"
    data = {
        "station": str(station),
        "timestep_min": int(DT_MIN),
        "wet_threshold_mm": float(WET_THRESHOLD_MM),
        "months": {str(k): {kk: float(vv) for kk, vv in v.items()} for k, v in params_by_month.items()},
        "tie_mode": str(TIE_MODE),
    }
    data = _to_builtin(data)  # ★ NumPy -> builtins

    if _YAML_OK:
        try:
            with open(out_path, "w", encoding="utf-8") as f:
                yaml.safe_dump(data, f, sort_keys=False, allow_unicode=True)
            return out_path
        except Exception as e:
            # YAML이 또 실패하면 JSON으로 폴백
            out_path = out_path.with_suffix(".json")
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            return out_path
    else:
        out_path = out_path.with_suffix(".json")
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        return out_path

def save_15min_csv(r15: pd.Series, station: int | str, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True); out_path = out_dir / f"mblrp_{station}_15min.csv"
    r15.to_csv(out_path, header=True, index_label="datetime", float_format="%.6f"); return out_path

# -------------------------
# Validation
# -------------------------
def compute_validation_report(station: int, r15_disagg: pd.Series, daily_in: pd.Series, obs_15min: pd.Series,
                            wet_thr: float = 0.1) -> pd.DataFrame:
    idx_overlap = r15_disagg.index.intersection(obs_15min.index)
    obs = obs_15min.loc[idx_overlap].astype(float); dis = r15_disagg.loc[idx_overlap].astype(float)
    def stats_block(x15: pd.Series, prefix: str) -> Dict[str, float]:
        x = x15.values.astype(float); mean15 = float(np.mean(x)); var15 = float(np.var(x))
        if np.allclose(x, 0): ac1_15 = 0.0
        else:
            xm = float(np.mean(x)); denom = float(np.sum((x - xm)**2))
            ac1_15 = float(np.sum((x[:-1]-xm)*(x[1:]-xm))/denom) if denom>0 else 0.0
        dryfrac15 = float(np.mean(x < wet_thr))
        if len(x) % 4 != 0: x = x[: len(x)//4 * 4]
        x1h = x.reshape(-1,4).sum(axis=1); mean1h = float(np.mean(x1h)); var1h = float(np.var(x1h))
        q95_15 = float(np.quantile(x, 0.95)); q99_15 = float(np.quantile(x, 0.99))
        q95_1h = float(np.quantile(x1h, 0.95)); q99_1h = float(np.quantile(x1h, 0.99))
        max1h  = float(np.max(x1h)) if len(x1h) else 0.0
        return {f"{prefix}_mean15": mean15, f"{prefix}_var15": var15, f"{prefix}_ac1_15": ac1_15,
                f"{prefix}_dryfrac15": dryfrac15, f"{prefix}_mean1h": mean1h, f"{prefix}_var1h": var1h,
                f"{prefix}_q95_15": q95_15, f"{prefix}_q99_15": q99_15,
                f"{prefix}_q95_1h": q95_1h, f"{prefix}_q99_1h": q99_1h, f"{prefix}_max1h": max1h}
    block_obs = stats_block(obs, "obs"); block_dis = stats_block(dis, "dis")
    recon = r15_disagg.resample("1D").sum(); dcommon = recon.index.intersection(daily_in.index)
    day_diff = np.abs(recon.loc[dcommon].values - daily_in.loc[dcommon].values)
    day_sum_ok = bool(np.allclose(day_diff, 0, atol=1e-6)); day_sum_maxerr = float(day_diff.max() if len(day_diff) else 0.0)
    row = {"station": station, "overlap_slots": int(len(idx_overlap)),
           "day_sum_ok": day_sum_ok, "day_sum_maxerr_mm": day_sum_maxerr}
    row.update(block_obs); row.update(block_dis); return pd.DataFrame([row]).set_index("station")

def save_validation_report(df: pd.DataFrame, station: int | str, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True); path = out_dir / f"validation_{station}.csv"
    df.to_csv(path, index=True); return path

# -------------------------
# Station job and batch
# -------------------------
def run_for_station(station: int) -> Dict[str, str]:
    log_path = Path(OUT_DIR) / "logs" / f"station_{station}.log"
    logger = get_logger(f"station_{station}", log_path)
    try:
        s15 = load_obs_15min(INPUT_15MIN_CSV, station, dt_min=DT_MIN)
        logger.info(f"Loaded 15-min obs for station {station}.")
    except Exception as e:
        MASTER_LOG.error(f"[{station}] Failed to load 15-min obs: {e}"); return {"error": str(e)}
    try:
        daily = load_daily_wide(INPUT_DAILY_CSV, station)
        logger.info(f"Loaded daily for station {station}.")
    except Exception as e:
        MASTER_LOG.error(f"[{station}] Failed to load daily series: {e}"); return {"error": str(e)}
    params_by_month, targets_df = calibrate_params_for_station(station, s15, logger)
    pdir = Path(OUT_DIR) / "params"; param_path = save_params_yaml(params_by_month, station, pdir)
    logger.info(f"Saved params: {param_path}")
    r15 = disaggregate_daily_series(daily, params_by_month, dt_min=DT_MIN, seed=RANDOM_SEED+777+station)
    out15_dir = Path(OUT_DIR) / "disagg_15min"; csv_path = save_15min_csv(r15, station, out15_dir)
    logger.info(f"Saved disaggregated 15-min: {csv_path}")
    # vdf = compute_validation_report(station, r15, daily, s15, wet_thr=WET_THRESHOLD_MM)
    # vdir = Path(OUT_DIR) / "validation"; vpath = save_validation_report(vdf, station, vdir)
    # logger.info(f"Saved validation: {vpath}")
    recon = r15.resample("1D").sum(); ok = bool(np.allclose(recon.values, daily.values, atol=1e-6))
    logger.info(f"Day-sum equality: {ok} (max abs diff={float(np.max(np.abs(recon.values - daily.values))):.6f})")
    return {"params": str(param_path), "disagg_15min": str(csv_path), "log": str(log_path)}

def run_batch(stations: Iterable[int]) -> pd.DataFrame:
    MASTER_LOG.info(f"Starting batch: stations={list(stations)}, tie_mode={TIE_MODE}, n_jobs={N_JOBS}")
    if _JOBLIB_OK and N_JOBS != 1:
        outs = Parallel(n_jobs=N_JOBS, backend="loky")(delayed(run_for_station)(st) for st in stations)
    else:
        outs = [run_for_station(st) for st in stations]
    rows = []
    for st, out in zip(stations, outs):
        row = {"station": st}; row.update(out); rows.append(row)
    df = pd.DataFrame(rows).set_index("station")
    Path(OUT_DIR).mkdir(parents=True, exist_ok=True)
    # df.to_csv(Path(OUT_DIR) / "batch_outputs_index.csv")
    # MASTER_LOG.info("Batch completed.")
    return df

def main():
    Path(OUT_DIR).mkdir(parents=True, exist_ok=True)
    df = run_batch(STATIONS)
    print(df)

if __name__ == "__main__":
    main()
