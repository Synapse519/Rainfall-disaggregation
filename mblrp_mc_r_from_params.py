#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Monte Carlo disaggregation + R-factor computation driver (use pre-calibrated params)
(기 산정된 parameter 토대로 n회 구동)
-----------------------------------------------------------------------------------
- SKIPS parameter calibration. Loads params from ./outputs/params
- Disaggregates daily -> 15-min using mblrp_batch_pipeline.py implementation
- Computes R (EI30-based) per run using r_calc_mc.py and saves CSVs under ./r_outputs
- Timestamped console logs + elapsed time per major step

Param file search order (first match wins):
  outputs/params/mbllrp_params_{station}.json     # (as typed in user's question)
  outputs/params/mblrp_params_{station}.json
  outputs/params/mblrp_params_{station}.yaml | .yml

Example (PowerShell, one line):
    python .\mblrp_mc_r_from_params.py `
        --mblrp .\mblrp_batch_pipeline.py `
        --rmod .\r_calc_mc.py `
        --station 108 `
        --n-runs 100 `
        --save-15min yes `
        --obs-csv .\data\obs\obs_15min_2000_2014.csv `
        --daily-csv .\data\gcm\Historical_0.csv `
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
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod

# ------------------
# params loader (JSON/YAML)
# ------------------
def _find_params_path(outputs_dir: Path, station: int | str) -> Path:
    station = str(station)
    params_dir = outputs_dir / "params"
    candidates = [
        params_dir / f"mblrp_params_{station}.json",
        params_dir / f"mblrp_params_{station}.yaml",
        params_dir / f"mblrp_params_{station}.yml",
    ]
    for p in candidates:
        if p.exists():
            return p
    raise FileNotFoundError(
        f"No params file found for station {station} under {params_dir}. "
        f"Tried: {', '.join(map(str, candidates))}"
    )

def _read_params_file(path: Path) -> dict:
    ext = path.suffix.lower()
    if ext == ".json":
        import json
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    elif ext in (".yaml", ".yml"):
        try:
            import yaml
        except Exception as e:
            raise RuntimeError(
                f"PyYAML is required to read {path.name} but not available. "
                f"Install pyyaml or export JSON instead."
            ) from e
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
    else:
        raise ValueError(f"Unsupported params file extension: {ext}")

    # Expect structure: {"months": {"1": {...}, "2": {...}, ...}}
    if "months" not in data:
        # Some very old fallback might have params directly; try to accept it
        months = {int(k): v for k, v in data.items() if str(k).isdigit()}
        if not months:
            raise KeyError(f"'months' block not found in {path}")
    else:
        months_raw = data["months"]
        # keys may be strings "1".."12"
        months = {int(k): v for k, v in months_raw.items()}

    # sanity: must cover all 12 months (or at least provide one to replicate)
    keys = sorted(months.keys())
    if len(keys) == 1:
        # replicate single set to all months
        only = months[keys[0]]
        months = {m: dict(only) for m in range(1, 13)}
    missing = [m for m in range(1, 13) if m not in months]
    if missing:
        raise ValueError(
            f"Params file {path.name} is missing months: {missing}. "
            f"Please provide all 1..12."
        )

    # ensure each month has the six keys
    required = {"lambda", "kappa", "phi", "alpha", "nu", "mu"}
    for m, d in months.items():
        if not required.issubset(d.keys()):
            raise ValueError(f"Month {m} in {path.name} lacks keys. Required={sorted(required)}, got={sorted(d.keys())}")
        # coerce to float
        months[m] = {k: float(d[k]) for k in required}

    return months

# ------------------
# core routine (NO calibration)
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

    np.random.seed(seed_base + station)
    rng = np.random.default_rng(seed_base + 33*station)

    # ---- paths ----
    outputs_dir = Path(outputs_dir if outputs_dir else getattr(mb, "OUT_DIR", "outputs"))
    params_dir = outputs_dir / "params"
    disagg_base_dir = outputs_dir / "disagg_15min"
    disagg_mc_dir   = outputs_dir / "disagg_15min_mc"
    valid_dir       = outputs_dir / "validation"
    r_root          = Path(r_out_root if r_out_root else "r_outputs")

    for d in [params_dir, disagg_base_dir, disagg_mc_dir, valid_dir, r_root]:
        d.mkdir(parents=True, exist_ok=True)

    # ---- load data ----
    dt_min = getattr(mb, "DT_MIN", 15)
    t0 = perf_counter()
    s15 = mb.load_obs_15min(obs_csv, station, dt_min=dt_min)
    daily = mb.load_daily_wide(daily_csv, station)
    log(f"[{station}] data loaded (dt_min={dt_min}) in {perf_counter()-t0:.2f}s")

    # ---- load pre-calibrated params ----
    t1 = perf_counter()
    params_path = _find_params_path(outputs_dir, station)
    params_by_month = _read_params_file(params_path)
    log(f"[{station}] params loaded from {params_path} in {perf_counter()-t1:.2f}s")

    # ---- optional baseline disaggregation ----
    if save_baseline:
        t2 = perf_counter()
        base_seed = seed_base + 777 + station
        r15_base = mb.disaggregate_daily_series(daily, params_by_month, dt_min=dt_min, seed=base_seed)
        try:
            base_path = mb.save_15min_csv(r15_base, station, disagg_base_dir)
        except Exception:
            base_path = disagg_base_dir / f"mblrp_{station}_15min.csv"
            r15_base.to_csv(base_path, header=True, index_label="datetime", float_format="%.6f")
        log(f"[{station}] baseline 15-min saved: {base_path} (in {perf_counter()-t2:.2f}s)")

        if save_validation and hasattr(mb, "compute_validation_report") and hasattr(mb, "save_validation_report"):
            t3 = perf_counter()
            wet_thr = getattr(mb, "WET_THRESHOLD_MM", 0.1)
            vdf = mb.compute_validation_report(station, r15_base, daily, s15, wet_thr=wet_thr)
            vpath = mb.save_validation_report(vdf, station, valid_dir)
            log(f"[{station}] validation saved: {vpath} (in {perf_counter()-t3:.2f}s)")

    # ---- MC realizations ----
    source = Path(daily_csv).stem
    merged_rows = []
    for run in range(1, n_runs+1):
        t_run = perf_counter()
        seed = int(rng.integers(0, 1_000_000_000))

        # disaggregate (per-run)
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
    p = argparse.ArgumentParser(description="Monte Carlo MBLRP disaggregation + R computation (pre-calibrated params)")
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
