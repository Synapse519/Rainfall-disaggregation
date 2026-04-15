#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MoF (Method of Fragments) disaggregation + R-factor computation (single-file)
----------------------------------------------------------------------------
- Reads config (JSON) via --config
- Builds 15-min fragment library from observed 15-min data
- Disaggregates daily series to 15-min (baseline + MC runs) using MoF
- Computes R (EI30-based) per run using existing r_calc_mc.py (unchanged)
- Saves 15-min results under ./outputs/*, R CSVs under ./r_outputs
- Timestamped logs with simple elapsed time markers

Run:
    python mof_mc_r_driver.py --config MoF_config.json --rmod r_calc_mc.py

Expected JSON keys (with defaults):
{
  "obs_csv": "data/obs/obs_15min_2000_2014.csv",
  "daily_csv": "data/gcm/Historical_val_0.csv",
  "outputs_dir": "outputs",
  "r_out_root": "r_outputs",
  "stations": [108],
  "dt_min": 15,
  "wet_threshold_mm": 0.05,             # only for library stats (tiny slots censoring etc.)
  "grouping": "seasonal4",              # "monthly" | "seasonal4" | "annual"
  "n_runs": 5,
  "seed_base": 2025,
  "save_baseline": true,
  "save_15min_each_run": true,
  "save_validation": false,
  "log_file": "outputs/logs/mof_driver.log",
  "fragment": {
    "min_daily_mm": 1.0,                # include day in library only if day-sum >= this
    "slot_zero_cut": 0.0,               # set 15-min < this to zero before normalizing to fragment
    "quantile_bins": [0.0,0.33,0.66,1.0], # bin edges (list) or integer (#bins)
    "min_days_per_bin": 20,             # expand to neighbor bins if fewer samples
    "smoothing_eps": 0.0                # Dirichlet-like smoothing on fragment probabilities
  },
  "cap": {
    "intensity_mmph": 120.0,            # cap (mm/h). Converted to mm/slot internally. None to disable.
    "waterfill_iters": 3                # redistribution iterations (preserve day-sum)
  }
}
"""

from __future__ import annotations
import os, sys, json, math, argparse
from pathlib import Path
from typing import Dict, List
from datetime import datetime
from time import perf_counter

import numpy as np
import pandas as pd
import importlib.util

# ------------------------
# timestamped logger
# ------------------------
def make_logger(to_file: str | None = None):
    log_path = Path(to_file) if to_file else None
    if log_path:
        log_path.parent.mkdir(parents=True, exist_ok=True)
    def _log(msg: str):
        line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
        print(line)
        if log_path:
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
    return _log

# ------------------------
# dynamic import (r_calc_mc.py)
# ------------------------
def import_from_path(py_path: str, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, str(py_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {module_name} from {py_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod

# ------------------------
# I/O helpers (독립형)
# ------------------------
def load_obs_15min(path: str, station: int | str, dt_min: int) -> pd.Series:
    # 1) 읽기: low_memory=False로 dtype 경고 완화
    df = pd.read_csv(path, low_memory=False)

    # 2) 날짜열 자동 탐지
    dt_col = None
    for c in df.columns:
        if str(c).strip().lower() in {"datetime","time","timestamp","일시"}:
            dt_col = c; break
    if dt_col is None:
        dt_col = df.columns[0]

    # 3) 날짜 파싱 + 유효한 행만 남김
    df[dt_col] = pd.to_datetime(df[dt_col], errors="coerce")
    df = df.dropna(subset=[dt_col])

    col = str(station)
    if col not in df.columns:
        raise KeyError(f"Station {station} not found in {path}")

    # 4) 측정값 숫자로 강제
    df[col] = pd.to_numeric(df[col], errors="coerce")

    # 5) 타임스탬프를 15분 슬롯으로 스냅(초/분 어긋남 정리)
    df[dt_col] = df[dt_col].dt.floor(f"{dt_min}min")

    dup_count = df.duplicated(subset=[dt_col]).sum()
    print(f"[load_obs_15min] duplicate timestamps: {dup_count}")

    # 6) 같은 슬롯(동일 타임스탬프) 중복값 집계: 합계(sum) 사용
    s = df.groupby(dt_col, sort=True)[col].sum(min_count=1)

    # 7) 음수/결측 방지, 정렬
    s = s.fillna(0.0).clip(lower=0.0).sort_index()

    # 8) 정규 격자 생성 후 reindex
    full_idx = pd.date_range(s.index.min(), s.index.max(), freq=f"{dt_min}min")
    s = s.reindex(full_idx).fillna(0.0)

    s.name = col
    return s


def load_daily_wide(path: str, station: int | str) -> pd.Series:
    df = pd.read_csv(path)
    col = str(station)
    if col not in df.columns:
        raise KeyError(f"Station {station} not found in {path}")
    dt = pd.to_datetime(dict(year=df["year"], month=df["month"], day=df["day"]))
    s = pd.to_numeric(df[col], errors="coerce").fillna(0.0).clip(lower=0.0)
    s.index = dt; s.name = col
    full_idx = pd.date_range(s.index.min(), s.index.max(), freq="1D")
    return s.reindex(full_idx).fillna(0.0)

def save_15min_csv(r15: pd.Series, station: int | str, out_dir: Path, prefix: str) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{prefix}_{station}_15min.csv"
    r15.to_csv(out_path, header=True, index_label="datetime", float_format="%.6f")
    return out_path

# ------------------------
# Fragment library (MoF)
# ------------------------
SEASONS4 = {"DJF":[12,1,2], "MAM":[3,4,5], "JJA":[6,7,8], "SON":[9,10,11]}

def _month_to_season4(m: int) -> str:
    for k, v in SEASONS4.items():
        if m in v: return k
    return "ALL"

def build_fragment_library(
    s15: pd.Series,
    dt_min: int,
    wet_thr: float,
    grouping: str = "monthly",   # "monthly" | "seasonal4"
    smoothing_eps: float = 0.0
) -> Dict[str, Dict[str, np.ndarray]]:
    """
    Returns:
      lib[key] = {"frags": [ndays, nslots], "totals": [ndays]}
      key: "M03" (monthly) or "DJF"(seasonal) or "ALL"
    """
    nperd = int(round(24*60/dt_min))
    days = s15.resample("1D").sum()
    buckets: Dict[str, Dict[str, list]] = {}

    for dt_day, P in days.items():
        P = float(P)
        if P <= wet_thr:  # dry day skip
            continue
        start = pd.Timestamp(dt_day)
        idx = pd.date_range(start, start + pd.Timedelta(days=1) - pd.Timedelta(minutes=dt_min),
                            freq=f"{dt_min}min")
        if not np.all(np.in1d(idx, s15.index)):
            continue
        r = s15.loc[idx].values.astype(float)
        r = np.nan_to_num(r, nan=0.0, posinf=0.0, neginf=0.0)
        s = float(r.sum())
        if s <= 0: continue

        w = r / s
        if smoothing_eps > 0.0:
            w = (w + smoothing_eps) / float(1.0 + smoothing_eps * len(w))  # sum=1 유지

        key = "ALL"
        if grouping == "monthly":
            key = f"M{int(start.month):02d}"
        elif grouping == "seasonal4":
            key = _month_to_season4(int(start.month))

        if key not in buckets:
            buckets[key] = {"frags": [], "totals": []}
        buckets[key]["frags"].append(w)
        buckets[key]["totals"].append(s)

    lib: Dict[str, Dict[str, np.ndarray]] = {}
    for k, d in buckets.items():
        if d["frags"]:
            lib[k] = {
                "frags": np.vstack(d["frags"]).astype(np.float64),
                "totals": np.asarray(d["totals"], dtype=np.float64),
            }

    # fallback ALL
    if "ALL" not in lib and lib:
        all_frags = np.vstack([d["frags"] for d in lib.values()])
        all_totals = np.concatenate([d["totals"] for d in lib.values()])
        lib["ALL"] = {"frags": all_frags, "totals": all_totals}

    return lib

def _select_key(month: int, grouping: str) -> str:
    if grouping == "monthly":
        return f"M{int(month):02d}"
    elif grouping == "seasonal4":
        return _month_to_season4(int(month))
    return "ALL"

def choose_fragment_for_total(
    lib: Dict[str, Dict[str, np.ndarray]],
    month: int,
    P: float,
    grouping: str,
    rng: np.random.Generator,
    quantile_bins: int = 5,
    min_days_per_bin: int = 5
) -> np.ndarray:
    """일합 P와 유사한 bin에서 fragment 1개를 무작위 선택 (부족시 neighbor→fallback)"""
    def _pick(key: str):
        if key not in lib: return None
        totals = lib[key]["totals"]; frags = lib[key]["frags"]
        if len(totals) == 0: return None

        qs = np.linspace(0.0, 1.0, quantile_bins+1)
        edges = np.unique(np.quantile(totals, qs))
        bi = np.searchsorted(edges, P, side="right") - 1
        bi = max(0, min(len(edges)-2, bi))
        lo, hi = edges[bi], edges[bi+1]
        idxs = np.where((totals >= lo) & (totals <= hi))[0]

        if len(idxs) < min_days_per_bin:
            # 이웃 bin 확장
            left, right = bi-1, bi+1
            while (left >= 0 or right <= len(edges)-2) and len(idxs) < min_days_per_bin:
                if left >= 0:
                    lo2, hi2 = edges[left], edges[left+1]
                    idxs = np.union1d(idxs, np.where((totals>=lo2)&(totals<=hi2))[0])
                    left -= 1
                if right <= len(edges)-2 and len(idxs) < min_days_per_bin:
                    lo2, hi2 = edges[right], edges[right+1]
                    idxs = np.union1d(idxs, np.where((totals>=lo2)&(totals<=hi2))[0])
                    right += 1
        if len(idxs)==0: return None
        j = int(rng.choice(idxs))
        return frags[j]

    key = _select_key(month, grouping)
    w = _pick(key)
    if w is not None: return w

    # fallback
    if grouping == "monthly":
        w = _pick(_month_to_season4(month))
        if w is not None: return w
    elif grouping == "seasonal4":
        w = _pick(f"M{int(month):02d}")
        if w is not None: return w
    w = _pick("ALL")
    if w is not None: return w
    raise RuntimeError("No fragments available (check obs_15min coverage / wet_threshold).")

def waterfill_cap(arr: np.ndarray, cap_slot: float | None, iters: int = 2) -> np.ndarray:
    if cap_slot is None or cap_slot <= 0: return arr
    a = arr.astype(np.float64, copy=True)
    for _ in range(max(1, iters)):
        over = np.maximum(a - cap_slot, 0.0)
        exc = float(over.sum())
        if exc <= 0: break
        a = np.minimum(a, cap_slot)
        room = np.maximum(cap_slot - a, 0.0)
        rs = float(room.sum())
        if rs > 0:
            a += exc * (room / rs)
        else:
            a += exc / len(a)
    return a

def disaggregate_daily_mof(
    daily: pd.Series,
    lib: Dict[str, Dict[str, np.ndarray]],
    dt_min: int,
    wet_thr: float,
    seed: int,
    grouping: str,
    quantile_bins: int,
    min_days_per_bin: int,
    intensity_cap_mmph: float | None,
    waterfill_iters: int
) -> pd.Series:
    rng = np.random.default_rng(seed)
    nperd = int(round(24*60/dt_min))
    cap_slot = None
    if intensity_cap_mmph is not None:
        cap_slot = intensity_cap_mmph * (dt_min/60.0)  # mm/h -> mm/slot

    chunks, idxs = [], []
    for dt_day, P in daily.items():
        P = float(P)
        m = int(pd.Timestamp(dt_day).month)
        if P <= 0:
            arr = np.zeros(nperd, dtype=float)
        else:
            w = choose_fragment_for_total(
                lib, m, P, grouping, rng,
                quantile_bins=quantile_bins, min_days_per_bin=min_days_per_bin
            )
            a = w * P
            a = waterfill_cap(a, cap_slot, iters=waterfill_iters)
            s2 = float(a.sum())
            if s2 > 0 and not np.isclose(s2, P):
                a *= (P / s2)
            arr = a
        base = pd.Timestamp(dt_day)
        idx = pd.date_range(base, base + pd.Timedelta(hours=24) - pd.Timedelta(minutes=dt_min),
                            freq=f"{dt_min}min")
        chunks.append(arr); idxs.append(idx)
    r15 = pd.Series(np.concatenate(chunks), index=pd.DatetimeIndex(np.concatenate(idxs)))
    r15.name = daily.name
    return r15

# ------------------------
# Core per-station
# ------------------------
def run_mof_for_station(cfg: dict, rmod, station: int, log):
    np.random.seed(int(cfg.get("seed_base", 2025)) + station)
    rng = np.random.default_rng(int(cfg.get("seed_base", 2025)) + 33*station)

    # paths
    outputs_dir = Path(cfg.get("outputs_dir", "outputs"))
    r_root = Path(cfg.get("r_out_root", "r_outputs"))
    disagg_base_dir = outputs_dir / "disagg_15min"
    disagg_mc_dir   = outputs_dir / "disagg_15min_mc"
    valid_dir       = outputs_dir / "validation"
    for d in [disagg_base_dir, disagg_mc_dir, valid_dir, r_root]:
        d.mkdir(parents=True, exist_ok=True)

    # config
    dt_min = int(cfg.get("dt_min", 15))
    wet_thr = float(cfg.get("wet_threshold_mm", 0.05))
    prefix = str(cfg.get("out_prefix", "mof"))
    n_runs = int(cfg.get("n_runs", 5))
    save_15min = bool(cfg.get("save_15min_each_run", True))
    save_validation = bool(cfg.get("save_validation", False))

    frag_cfg = cfg.get("fragment", {})
    grouping   = str(cfg.get("grouping", "monthly"))  # "monthly"|"seasonal4"
    qbins      = int(frag_cfg.get("quantile_bins", 5))
    min_bin    = int(frag_cfg.get("min_days_per_bin", 5))
    smooth_eps = float(frag_cfg.get("smoothing_epsilon", 0.0))

    cap_cfg = cfg.get("cap", {})
    cap_mmph   = cap_cfg.get("intensity_mmph", None)
    cap_mmph   = float(cap_mmph) if cap_mmph is not None else None
    wf_iters   = int(cap_cfg.get("waterfill_iters", 2))

    # load data
    t0 = perf_counter()
    s15 = load_obs_15min(cfg["obs_csv"], station, dt_min)
    daily = load_daily_wide(cfg["daily_csv"], station)
    log(f"[{station}] data loaded (dt_min={dt_min}) in {perf_counter()-t0:.2f}s")

    # fragment library
    t1 = perf_counter()
    lib = build_fragment_library(s15, dt_min, wet_thr, grouping=grouping, smoothing_eps=smooth_eps)
    if not lib:
        raise RuntimeError("Fragment library is empty. Check obs_15min and wet_threshold_mm.")
    log(f"[{station}] fragment library built (keys={list(lib.keys())}) in {perf_counter()-t1:.2f}s")

    # baseline disaggregation
    t2 = perf_counter()
    base_seed = int(cfg.get("seed_base", 2025)) + 777 + station
    r15_base = disaggregate_daily_mof(
        daily, lib, dt_min, wet_thr, seed=base_seed,
        grouping=grouping, quantile_bins=qbins, min_days_per_bin=min_bin,
        intensity_cap_mmph=cap_mmph, waterfill_iters=wf_iters
    )
    base_path = save_15min_csv(r15_base, station, disagg_base_dir, prefix)
    log(f"[{station}] baseline 15-min saved: {base_path} (in {perf_counter()-t2:.2f}s)")

    # (선택) validation 저장 — 필요시 r_calc_mc가 아닌 내부에서 계산하도록 확장 가능
    if save_validation:
        recon = r15_base.resample("1D").sum()
        ok = bool(np.allclose(recon.values, daily.values, atol=1e-6))
        log(f"[{station}] Day-sum equality (baseline): {ok} (max abs diff={float(np.max(np.abs(recon.values-daily.values))):.6f})")

    # Monte Carlo runs + R (r_calc_mc 사용)
    source = Path(cfg["daily_csv"]).stem
    merged_rows = []
    for run in range(1, n_runs+1):
        tr = perf_counter()
        seed = int(rng.integers(0, 1_000_000_000))
        r15 = disaggregate_daily_mof(
            daily, lib, dt_min, wet_thr, seed=seed,
            grouping=grouping, quantile_bins=qbins, min_days_per_bin=min_bin,
            intensity_cap_mmph=cap_mmph, waterfill_iters=wf_iters
        )

        if save_15min:
            df15 = pd.DataFrame({"datetime": r15.index, "prec": r15.values})
            out15_path = disagg_mc_dir / f"{prefix}_{station}_{source}_run{run:03d}_15min.csv"
            df15.to_csv(out15_path, index=False, encoding="utf-8")

        # --- R 계산: r_calc_mc.py의 compute_event_R_table(df) 그대로 호출 ---
        df_in = pd.DataFrame({"prec": r15.values}, index=r15.index)
        if not hasattr(rmod, "compute_event_R_table"):
            raise AttributeError("r_calc_mc.py must define compute_event_R_table(df).")
        rtab = rmod.compute_event_R_table(df_in)
        if rtab is None or len(rtab)==0:
            rtab = pd.DataFrame(columns=["event_num","start_date","year","month","I30_max","KE","R"])
        rtab = rtab.copy()
        rtab["run"] = run
        rtab["station"] = station
        rtab["source"] = source

        pr_path = r_root / f"R_{station}_{source}_run_{run:03d}.csv"
        rtab.to_csv(pr_path, index=False, encoding="utf-8")
        merged_rows.append(rtab)

        log(f"[{station}] run {run:03d}: events={len(rtab)} -> {pr_path} (in {perf_counter()-tr:.2f}s)")

    merged = pd.concat(merged_rows, ignore_index=True) if merged_rows else pd.DataFrame()
    merged_out = r_root / f"R_merged_{station}_{source}_n{n_runs}.csv"
    merged.to_csv(merged_out, index=False, encoding="utf-8")
    log(f"[{station}] merged R -> {merged_out} (rows={len(merged)})")

# ------------------------
# CLI
# ------------------------
def main():
    ap = argparse.ArgumentParser(description="MoF disaggregation + R(EI30) using r_calc_mc.py")
    ap.add_argument("--config", required=True, help="Path to MoF_config.json")
    ap.add_argument("--rmod", default=None, help="(Optional) path to r_calc_mc.py (overrides config)")
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    log = make_logger(cfg.get("log_file", None))

    # r_calc_mc.py 경로
    rmod_path = args.rmod or cfg.get("rmod", "r_calc_mc.py")
    if not Path(rmod_path).exists():
        raise FileNotFoundError(f"r_calc_mc module not found: {rmod_path}")
    rmod = import_from_path(rmod_path, "r_mod")

    # 필수 입력 확인
    if not Path(cfg["obs_csv"]).exists():
        raise FileNotFoundError(f"obs_csv not found: {cfg['obs_csv']}")
    if not Path(cfg["daily_csv"]).exists():
        raise FileNotFoundError(f"daily_csv not found: {cfg['daily_csv']}")

    stations = cfg.get("stations", [])
    if not stations:
        raise ValueError("No stations provided in config (stations: []).")

    for st in stations:
        run_mof_for_station(cfg, rmod, int(st), log)

if __name__ == "__main__":
    main()
