#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Monte Carlo disaggregation + R-factor computation driver (timestamped logs)
(pipeline에서 설정한 setting값을 기반으로 매개변수 추정 및 n회 구동)
---------------------------------------------------------------------------
- Calibrate MBLRP once per station from 15-min obs
- Save parameters & disaggregated 15-min (baseline + optional MC per-run) under ./outputs/*
- Compute R (EI30-based) per run using r_calc_mc.py and save CSVs directly under ./r_outputs
- All console messages are timestamped; major steps show elapsed time.

Example (PowerShell ):
    python .\mblrp_mc_r_driver.py `
        --mblrp .\mblrp_batch_pipeline.py `
        --rmod .\r_calc_mc.py `
        --station 108 `
        --n-runs 100 `
        --save-15min yes `
        --obs-csv .\data\obs\obs_15min_2000_2014.csv `
        --daily-csv .\data\gcm\Historical_val_0.csv `
        --outputs-dir .\outputs\MBLRP `
        --r-out-root .\r_outputs\MBLRP `

"""

import os
import sys
import argparse
import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
from datetime import datetime
from time import perf_counter

# ------------------
# timestamped logger
# ------------------
def make_logger(log_file: str | None = None):
    log_path = Path(log_file) if log_file else None
    if log_path:
        log_path.parent.mkdir(parents=True, exist_ok=True)

    def _log(msg: str):
        line = f"[{datetime.now():%Y-%m-%d %H:%M:%S}] {msg}"
        print(line)
        if log_path:
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(line + "\n")
    return _log

# ------------------
# dynamic import
# ------------------
def import_from_path(py_path: str, module_name: str):
    py_path = str(py_path)
    spec = importlib.util.spec_from_file_location(module_name, py_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import {module_name} from {py_path}")
    mod = importlib.util.module_from_spec(spec)
    # register so dataclasses & friends can resolve module namespace
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod

# ------------------
# tiny logger passed to mb.calibrate_params_for_station
# ------------------
class MiniLogger:
    def __init__(self, log):
        self.log = log
    def info(self, msg): self.log(msg)
    def warning(self, msg): self.log(f"[WARN] {msg}")
    def error(self, msg): self.log(f"[ERROR] {msg}")

# ------------------
# core routine
# ------------------
def run_mc_for_station(
    mb, rmod, station: int, n_runs: int, save_15min: bool,
    obs_csv: str, daily_csv: str,
    outputs_dir: str = "outputs", r_out_root: str = "r_outputs",
    seed_base: int = 2025, save_baseline: bool = True,
    save_validation: bool = False, log=None
):
    log = log or make_logger(None)
    t_all0 = perf_counter()

    np.random.seed(seed_base + station)              # reproducible seed streams
    rng = np.random.default_rng(seed_base + 33*station)

    # ---- paths (honor user flags exactly) ----
    outputs_dir = Path(outputs_dir if outputs_dir else getattr(mb, "OUT_DIR", "outputs"))
    params_dir = outputs_dir / "params"
    disagg_base_dir = outputs_dir / "disagg_15min" if save_baseline else None
    # disagg_mc_dir는 save_15min이 "yes"일 때만 생성/사용
    disagg_mc_dir = (outputs_dir / "disagg_15min_mc") if save_15min else None
    valid_dir = (outputs_dir / "validation") if save_validation else None
    
    r_root = Path(r_out_root if r_out_root else "r_outputs")  # R csvs saved directly here

    # 필요한 디렉터리만 생성
    params_dir.mkdir(parents=True, exist_ok=True)
    if disagg_base_dir is not None:
        disagg_base_dir.mkdir(parents=True, exist_ok=True)
    if disagg_mc_dir is not None:
        disagg_mc_dir.mkdir(parents=True, exist_ok=True)
    if valid_dir is not None:
        valid_dir.mkdir(parents=True, exist_ok=True)
    r_root.mkdir(parents=True, exist_ok=True)

    # ---- load data ----
    dt_min = getattr(mb, "DT_MIN", 15)
    t0 = perf_counter()
    s15 = mb.load_obs_15min(obs_csv, station, dt_min=dt_min)
    daily = mb.load_daily_wide(daily_csv, station)
    log(f"[{station}] data loaded (dt_min={dt_min}) in {perf_counter()-t0:.2f}s")

    # ---- calibrate once ----
    t1 = perf_counter()
    logger = MiniLogger(log)
    params_by_month, _targets_df = mb.calibrate_params_for_station(station, s15, logger)
    log(f"[{station}] calibration finished in {perf_counter()-t1:.2f}s")

    # ---- save params (pipeline-style) ----
    t2 = perf_counter()
    try:
        param_path = mb.save_params_yaml(params_by_month, station, params_dir)
        log(f"[{station}] params saved: {param_path}")
    except Exception as e:
        import json
        fallback = params_dir / f"mblrp_params_{station}.json"
        data = {"station": str(station), "timestep_min": int(dt_min), "months": params_by_month}
        with open(fallback, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        log(f"[{station}] WARNING: failed to save params via module function: {e}; fallback JSON -> {fallback}")
    log(f"[{station}] params write done in {perf_counter()-t2:.2f}s")

    # ---- optional baseline disaggregation (pipeline-like) ----
    if save_baseline:
        t3 = perf_counter()
        base_seed = seed_base + 777 + station
        r15_base = mb.disaggregate_daily_series(daily, params_by_month, dt_min=dt_min, seed=base_seed)
        try:
            base_path = mb.save_15min_csv(r15_base, station, disagg_base_dir)
        except Exception:
            base_path = disagg_base_dir / f"mblrp_{station}_15min.csv"
            r15_base.to_csv(base_path, header=True, index_label="datetime", float_format="%.6f")
        log(f"[{station}] baseline 15-min saved: {base_path} (in {perf_counter()-t3:.2f}s)")

        if save_validation and hasattr(mb, "compute_validation_report") and hasattr(mb, "save_validation_report"):
            t4 = perf_counter()
            wet_thr = getattr(mb, "WET_THRESHOLD_MM", 0.1)
            vdf = mb.compute_validation_report(station, r15_base, daily, s15, wet_thr=wet_thr)
            vpath = mb.save_validation_report(vdf, station, valid_dir)
            log(f"[{station}] validation saved: {vpath} (in {perf_counter()-t4:.2f}s)")

    # ---- MC realizations ----
    source = Path(daily_csv).stem
    merged_rows = []
    for run in range(1, n_runs+1):
        t_run = perf_counter()
        seed = int(rng.integers(0, 1_000_000_000))

        # disaggregate
        r15 = mb.disaggregate_daily_series(daily, params_by_month, dt_min=dt_min, seed=seed)

        # optional save per-run 15-min under outputs/*
        if save_15min:
            df15 = pd.DataFrame({"datetime": r15.index, "prec": r15.values})
            out15_path = disagg_mc_dir / f"mblrp_{station}_{source}_run{run:03d}_15min.csv"
            df15.to_csv(out15_path, index=False, encoding="utf-8")

        # compute R using r_calc_mc utilities
        df_in = pd.DataFrame({"prec": r15.values}, index=r15.index)
        rtab = rmod.compute_event_R_table(df_in)
        if rtab is None or len(rtab) == 0:
            rtab = pd.DataFrame(columns=["event_num","start_date","year","month","I30_max","KE","R"])
        rtab = rtab.copy()
        rtab["run"] = run
        rtab["station"] = station
        rtab["source"] = source

        # R 결과는 r_outputs 폴더에 바로 저장
        pr_path = r_root / f"R_{station}_{source}_run_{run:03d}.csv"
        rtab.to_csv(pr_path, index=False, encoding="utf-8")
        merged_rows.append(rtab)

        log(f"[{station}] run {run:03d}: events={len(rtab)} -> {pr_path} (in {perf_counter()-t_run:.2f}s)")

    # ---- merge all runs (R) ----
    t_merge = perf_counter()
    merged = pd.concat(merged_rows, ignore_index=True) if merged_rows else pd.DataFrame()
    merged_out = r_root / f"R_merged_{station}_{source}_n{n_runs}.csv"
    merged.to_csv(merged_out, index=False, encoding="utf-8")
    log(f"[{station}] merged R -> {merged_out} (rows={len(merged)}) in {perf_counter()-t_merge:.2f}s")

    log(f"[{station}] DONE total elapsed {perf_counter()-t_all0:.2f}s")
    return str(merged_out)

# ------------------
# CLI
# ------------------
def parse_args():
    p = argparse.ArgumentParser(description="Monte Carlo MBLRP disaggregation + R computation (timestamped logs)")
    p.add_argument("--mblrp", default="mblrp_batch_pipeline.py", help="Path to mblrp_batch_pipeline.py")
    p.add_argument("--rmod",  default="r_calc_mc.py", help="Path to r_calc_mc.py")
    p.add_argument("--station", type=int, nargs="+", required=True, help="Station id(s) to run")
    p.add_argument("--n-runs", type=int, default=100, help="Number of MC realizations")
    p.add_argument("--save-15min", choices=["yes","no"], default="no",
                   help="Save each 15-min realization CSV under outputs/*")
    p.add_argument("--obs-csv", default=None, help="15-min observation CSV (if None, uses module default)")
    p.add_argument("--daily-csv", default=None, help="Daily rainfall CSV (if None, uses module default)")
    p.add_argument("--outputs-dir", default=None,
                   help="Directory for params/disagg/validation (defaults to module OUT_DIR or ./outputs)")
    p.add_argument("--r-out-root", default="r_outputs", help="Directory to save R CSVs (default: ./r_outputs)")
    p.add_argument("--seed-base", type=int, default=2025, help="Base random seed for MC")
    p.add_argument("--no-baseline", action="store_true", help="Do not save baseline 15-min CSV")
    p.add_argument("--save-validation", action="store_true",
                   help="Also compute & save validation report (baseline only)")
    p.add_argument("--log-file", default=None,
                   help="Optional path to also write logs to a file (in addition to console)")
    return p.parse_args()

def main():
    args = parse_args()
    log = make_logger(args.log_file)

    # import modules
    mb = import_from_path(args.mblrp, "mblrp_mod")
    rmod = import_from_path(args.rmod,  "r_mod")

    # defaults from module if not provided
    obs_csv = args.obs_csv if args.obs_csv else getattr(mb, "INPUT_15MIN_CSV", "data/obs/obs_15min_2000_2024.csv")
    daily_csv = args.daily_csv if args.daily_csv else getattr(mb, "INPUT_DAILY_CSV", "data/gcm/Historical_0.csv")
    outputs_dir = args.outputs_dir if args.outputs_dir else getattr(mb, "OUT_DIR", "outputs")
    save_15min = (args.save_15min.lower() == "yes")

    for st in args.station:
        run_mc_for_station(
            mb, rmod, st, args.n_runs, save_15min,
            obs_csv, daily_csv,
            outputs_dir=outputs_dir, r_out_root=args.r_out_root,
            seed_base=args.seed_base, save_baseline=(not args.no_baseline),
            save_validation=args.save_validation, log=log
        )

if __name__ == "__main__":
    main()
