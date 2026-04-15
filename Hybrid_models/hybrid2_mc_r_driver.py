#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# 실행 예시:
#   cd Hybrid_models 
#   python hybrid2_mc_r_driver.py --config Hybrid2_config.json

import os, sys, json, glob, argparse
from pathlib import Path
from datetime import datetime
from time import perf_counter
import pandas as pd
import numpy as np 

def log(msg: str):
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{now}] {msg}", flush=True)

def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def save_json(obj, path: str):
    """Series/DataFrame/numpy 등을 안전하게 JSON으로 저장"""
    from collections.abc import Mapping, Sequence
    import numpy as np

    def to_jsonable(x):
        if isinstance(x, pd.DataFrame):
            return {str(c): to_jsonable(x[c]) for c in x.columns} if x.shape[1] > 1 else to_jsonable(x.iloc[:, 0])
        if isinstance(x, pd.Series):
            return to_jsonable(x.values)
        if isinstance(x, (pd.Index, pd.RangeIndex)):
            return to_jsonable(x.tolist())
        if isinstance(x, pd.Timestamp):
            return x.isoformat()
        if isinstance(x, np.ndarray):
            return x.tolist()
        if isinstance(x, (np.floating,)):
            return float(x)
        if isinstance(x, (np.integer,)):
            return int(x)
        if isinstance(x, Mapping):
            return {str(k): to_jsonable(v) for k, v in x.items()}
        if isinstance(x, Sequence) and not isinstance(x, (str, bytes, bytearray)):
            return [to_jsonable(v) for v in x]
        return x

    jsonable = to_jsonable(obj)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(jsonable, f, ensure_ascii=False, indent=2, allow_nan=True)

def resolve_under_root(root: Path, p: str | None) -> Path | None:
    if not p: return None
    pp = Path(p)
    return pp if pp.is_absolute() else (root / pp)

def pick_daily_series(daily, station=None) -> pd.Series:
    """DataFrame/Series로 올 수 있는 일자료에서 강우 Series 하나를 안정적으로 선택."""
    # 이미 Series면 그대로
    if isinstance(daily, pd.Series):
        s = daily
    elif isinstance(daily, pd.DataFrame):
        # 1열짜리면 그 열
        if daily.shape[1] == 1:
            s = daily.iloc[:, 0]
        else:
            # station 번호와 같은 이름의 열이 있으면 우선 사용
            col = None
            if station is not None:
                for c in daily.columns:
                    if str(c) == str(station):
                        col = c
                        break
            # 그래도 없으면 숫자형 열 중 첫 번째
            if col is None:
                num_cols = [c for c in daily.columns if np.issubdtype(daily[c].dtype, np.number)]
                col = num_cols[0] if num_cols else daily.columns[0]
            s = daily[col]
    else:
        raise TypeError("daily must be a pandas Series or DataFrame.")
    # 인덱스/이름 정리
    if not isinstance(s.index, pd.DatetimeIndex):
        s.index = pd.to_datetime(s.index, errors="coerce")
    s = s.sort_index()
    s.name = "prec"
    return s


def rehydrate_mrc_params(p):
    """
    저장된 MRC JSON을 MRC 코드가 기대하는 형태로 복원:
      - 숫자 문자열 키 -> 정수 키
      - list -> np.array(float)
      - split1/split05 -> 스칼라 float
    """
    import numpy as np
    import pandas as pd

    def to_float_scalar(x):
        try:
            return float(x)
        except Exception:
            return x

    def convert(obj):
        if isinstance(obj, pd.Series):
            return obj.to_numpy(dtype=float)
        if isinstance(obj, pd.DataFrame):
            return {c: convert(obj[c]) for c in obj.columns}
        if isinstance(obj, list):
            try:
                return np.asarray(obj, dtype=float)
            except Exception:
                return np.asarray([to_float_scalar(v) for v in obj], dtype=float)
        if isinstance(obj, dict):
            out = {}
            for k, v in obj.items():
                try:
                    kk = int(str(k).strip())
                except Exception:
                    kk = k
                out[kk] = convert(v)
            return out
        try:
            return float(obj)
        except Exception:
            return obj

    res = {k: convert(v) for k, v in p.items()}
    for sk in ("split1", "split05"):
        if sk in res:
            sv = res[sk]
            if isinstance(sv, dict) and len(sv):
                first_val = next(iter(sv.values()))
                try: res[sk] = float(first_val)
                except Exception: pass
            elif isinstance(sv, (list, tuple)) and len(sv):
                try: res[sk] = float(sv[0])
                except Exception: pass
            elif not isinstance(sv, (int, float)):
                try: res[sk] = float(sv)
                except Exception: pass
    return res

def _looks_epoch_ns(idx: pd.Index) -> bool:
    if not isinstance(idx, pd.DatetimeIndex): return False
    try:
        y0 = idx.min().year; y1 = idx.max().year
    except Exception:
        return False
    return y0 <= 1972 and y1 <= 1972

def build_idx15_from_hourly_index_fast(hourly_idx: pd.DatetimeIndex, dt_min: int) -> pd.DatetimeIndex:
    start = pd.Timestamp(hourly_idx[0])
    n = len(hourly_idx) * (60 // dt_min)
    return pd.date_range(start=start, periods=n, freq=f"{dt_min}min")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True)
    args = ap.parse_args()
    cfg = load_json(args.config)

    proj_root = Path(cfg.get("project_root", ".")).resolve()
    obs_csv = Path(cfg["obs_15min_csv"])
    if not obs_csv.exists(): obs_csv = (proj_root / cfg["obs_15min_csv"]).resolve()

    # import 경로 고정
    hybrid_dir = Path(__file__).parent.resolve()
    sys.path.insert(0, str(hybrid_dir))
    os.chdir(proj_root)
    sys.path.insert(0, str(proj_root))

    # 모듈들
    from adapters.mblrp_adapter import MBLRPAdapter  # 로딩 유틸 재사용
    from adapters.mrc_adapter import MRCAdapter
    from adapters.mof_adapter import MoFAdapter
    import importlib.util

    rmod_py = proj_root / "r_calc_mc.py"
    spec = importlib.util.spec_from_file_location("rmod", str(rmod_py))
    rmod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = rmod
    spec.loader.exec_module(rmod)  # type: ignore

    # 출력 경로: hybrid2
    outputs_dir = cfg.get("outputs_dir", "outputs/hybrid2")
    r_out_dir   = cfg.get("r_out_root", "r_outputs/hybrid2")
    out_root = (proj_root / outputs_dir).resolve()
    r_root  = (proj_root / r_out_dir).resolve()
    out_hour = out_root / "hourly"
    out_15m  = out_root / "15min"
    params_dir = out_root / "params"
    params_dir.mkdir(parents=True, exist_ok=True)
    out_hour.mkdir(parents=True, exist_ok=True)
    out_15m.mkdir(parents=True, exist_ok=True)
    r_root.mkdir(parents=True, exist_ok=True)

    n_runs = int(cfg.get("n_runs", 10))
    seed_base = int(cfg.get("seed_base", 2025))
    stations = [int(s) for s in cfg.get("stations", [])]
    dt_min = int(cfg.get("dt_min", 15))
    save_hourly = bool(cfg.get("save_hourly", True))

    # 입력 일자료
    daily_glob = cfg.get("daily_inputs_glob", "data/mrc/*.csv")
    glob_proj = sorted(glob.glob(str(proj_root / daily_glob)))
    daily_list = glob_proj if glob_proj else sorted(glob.glob(daily_glob))
    if not daily_list:
        log(f"WARNING: no daily inputs matched: {daily_glob}")

    # 플래그
    calibrate_mof = bool(cfg.get("calibrate_mof", True))
    mof_lib_json  = cfg.get("mof_lib_json", "").strip()
    calibrate_mrc = bool(cfg.get("calibrate_mrc", True))
    mrc_params_json = cfg.get("mrc_params_json", "").strip()

    mb  = MBLRPAdapter(str(proj_root / "mblrp_batch_pipeline.py"))  # 로딩 재사용
    mr  = MRCAdapter(str(proj_root))
    mof = MoFAdapter()

    for station in stations:
        t0 = perf_counter()
        log(f"[{station}] === start (MoF→MRC) ===")
        log(f"[{station}] loading obs 15-min: {obs_csv}")

        # 관측 15분 (MoF 라이브러리 & MRC 보정)
        s15 = mb.load_obs_15min(str(obs_csv), station, dt_min=dt_min)

        # --- MoF 라이브러리 ---
        if not calibrate_mof:
            lib_path = resolve_under_root(proj_root, mof_lib_json)
            if not (lib_path and lib_path.exists()):
                raise FileNotFoundError("calibrate_mof=false 이지만 mof_lib_json 경로가 없습니다.")
            mof_lib = mof.load_library_json(lib_path)
            log(f"[{station}] loaded MoF library: {lib_path}")
        else:
            log(f"[{station}] building MoF library from obs 15-min ...")
            mof_lib = mof.build_mof_library_from_obs15(s15, dt_min=dt_min)
            lib_path = params_dir / f"mof_lib_{station}.json"
            MoFAdapter.save_library_json(mof_lib, lib_path)
            log(f"[{station}] saved MoF library -> {lib_path}")

        # --- MRC 파라미터 ---
        if not calibrate_mrc:
            mrc_json_path = resolve_under_root(proj_root, mrc_params_json)
            if not (mrc_json_path and mrc_json_path.exists()):
                raise FileNotFoundError("calibrate_mrc=false 이지만 mrc_params_json 경로가 없습니다.")
            mrc_params_raw = load_json(str(mrc_json_path))
            mrc_params = rehydrate_mrc_params(mrc_params_raw)
            log(f"[{station}] loaded MRC params: {mrc_json_path}")
        else:
            log(f"[{station}] calibrating MRC params from obs 15-min ...")
            obs_start = int(s15.index.min().year); obs_end = int(s15.index.max().year)
            mrc_params = mr.calibrate_from_obs15(str(obs_csv), station, obs_start, obs_end)
            json_out = params_dir / f"mrc_params_{station}.json"
            save_json(mrc_params, str(json_out))  # <-- 핵심: 안전 직렬화 사용
            log(f"[{station}] saved MRC params -> {json_out}")

        # --- 각 입력 소스 처리 ---
        for daily_csv in daily_list:
            src_name = os.path.splitext(os.path.basename(daily_csv))[0]
            log(f"[{station}] Source: {src_name}")

            src_hour_dir = out_hour / src_name; src_hour_dir.mkdir(parents=True, exist_ok=True)
            src_15m_dir  = out_15m  / src_name; src_15m_dir.mkdir(parents=True, exist_ok=True)

            daily = mb.load_daily_wide(daily_csv, station)
            if not isinstance(daily.index, pd.DatetimeIndex):
                daily.index = pd.to_datetime(daily.index, errors="coerce")
            daily = daily.sort_index()

            for run in range(1, n_runs + 1):
                t_run = perf_counter()
                seed = seed_base + station * 97 + run * 131

                # (1) MoF: 일→1시간
                series_daily = pick_daily_series(daily, station=station)
                r1h = mof.daily_to_hourly_with_mof(series_daily, mof_lib, seed=seed)
                r1h = r1h.to_frame("prec")

                if save_hourly:
                    out_hour_path = src_hour_dir / f"{station}__{src_name}__run{run:03d}__hourly.csv"
                    r1h.to_csv(out_hour_path, index_label="datetime", float_format="%.6f")

                # (2) MRC: 1시간→15분
                r15 = mr.hourly_to_15min(r1h, mrc_params)

                # 인덱스 안전 보정
                need_fix = (
                    not isinstance(r15.index, pd.DatetimeIndex)
                    or isinstance(r15.index, pd.TimedeltaIndex)
                    or _looks_epoch_ns(r15.index)
                )
                if need_fix:
                    r15 = r15.copy()
                    r15.index = build_idx15_from_hourly_index_fast(r1h.index, dt_min)
                r15.index.name = "datetime"

                out_15_path = src_15m_dir / f"{station}__{src_name}__run{run:03d}__15min.csv"
                r15.to_csv(out_15_path, index_label="datetime", float_format="%.6f",
                           date_format="%Y-%m-%d %H:%M:%S")

                log(f"[{station}] {src_name} run {run:03d} done in {perf_counter() - t_run:.2f}s")

            # (3) R-factor
            sub_in_dir = str(src_15m_dir)
            sub_out_dir = str(r_root / src_name / f"{station}")
            (r_root / src_name).mkdir(parents=True, exist_ok=True)
            log(f"[{station}] R-factor: {sub_in_dir} -> {sub_out_dir}")
            rmod.run_batch(in_dir=sub_in_dir, out_dir=sub_out_dir, recursive=False)

        log(f"[{station}] === done (elapsed {perf_counter() - t0:.2f}s) ===")

if __name__ == "__main__":
    main()
