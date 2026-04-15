#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# 구동
#   cd Hybrid_models
#   python hybrid1_mc_r_driver.py --config Hybrid1_config.json

import os, sys, json, glob, argparse
from pathlib import Path
from datetime import datetime
from time import perf_counter
import pandas as pd
import numpy as np
from concurrent.futures import ProcessPoolExecutor, as_completed

def log(msg: str):
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

def load_json(path: str):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)

def save_json(obj, path: str):
    from collections.abc import Mapping, Sequence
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
    if not p:
        return None
    pp = Path(p)
    return pp if pp.is_absolute() else (root / pp)

def rehydrate_mrc_params(p):
    import pandas as pd, numpy as np
    def to_float_scalar(x):
        try: return float(x)
        except Exception: return x
    def convert(obj):
        if isinstance(obj, pd.Series): return obj.to_numpy(dtype=float)
        if isinstance(obj, pd.DataFrame): return {c: convert(obj[c]) for c in obj.columns}
        if isinstance(obj, list):
            try: return np.asarray(obj, dtype=float)
            except Exception: return np.asarray([to_float_scalar(v) for v in obj], dtype=float)
        if isinstance(obj, dict):
            out = {}
            for k, v in obj.items():
                try: kk = int(str(k).strip())
                except Exception: kk = k
                out[kk] = convert(v)
            return out
        try: return float(obj)
        except Exception: return obj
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

def _rebuild_15min_index_from_daily(daily_idx: pd.DatetimeIndex, n_steps: int, dt_min: int) -> pd.DatetimeIndex:
    start = pd.Timestamp(daily_idx.min()).floor("D")
    return pd.date_range(start=start, periods=n_steps, freq=f"{dt_min}min")

def build_idx15_from_hourly_index_fast(hourly_idx: pd.DatetimeIndex, dt_min: int) -> pd.DatetimeIndex:
    # hour index가 연속(resample 결과)이면 안전
    start = pd.Timestamp(hourly_idx[0])
    n = len(hourly_idx) * (60 // dt_min)  # 시간당 슬롯 수 × 시간 개수
    return pd.date_range(start=start, periods=n, freq=f"{dt_min}min")

# ---------- 병렬 실행을 위한 단일 run 작업 ----------
def _process_one_run(task):
    """
    독립 프로세스에서 실행될 함수.
    task 딕셔너리에 필요한 모든 인자(경로/데이터/파라미터)를 포함해 넘긴다.
    """
    (proj_root, mblrp_py, dt_min, station, src_name, run, seed, params_by_month,
     daily_df, save_hourly, out_hour_path, out_15_path, mrc_params) = task

    # 서브프로세스 환경 준비
    os.chdir(proj_root)
    sys.path.insert(0, str(proj_root))
    from adapters.mblrp_adapter import MBLRPAdapter
    from adapters.mrc_adapter import MRCAdapter

    mb = MBLRPAdapter(str(mblrp_py))
    mr = MRCAdapter(str(proj_root))

    # (1) MBLRP: 일→15분
    r15_mblrp = mb.disaggregate_daily_series(daily_df, params_by_month, dt_min=dt_min, seed=seed)
    # index 보정(필요 시)
    if not isinstance(r15_mblrp.index, pd.DatetimeIndex) or _looks_epoch_ns(r15_mblrp.index):
        new_idx = _rebuild_15min_index_from_daily(daily_df.index, len(r15_mblrp), dt_min)
        r15_mblrp = r15_mblrp.copy()
        r15_mblrp.index = new_idx

    # dtype 축소
    r15_mblrp = r15_mblrp.astype(np.float32)

    # (1h) 1시간 합 (소문자 'h' 사용)
    r1h = r15_mblrp.resample("1h").sum(min_count=1).fillna(0.0).to_frame("prec")
    r1h["prec"] = r1h["prec"].astype(np.float32)

    if save_hourly:
        r1h.to_csv(out_hour_path, index_label="datetime", float_format="%.6f")

    # (2) MRC: 1시간→15분
    r15_final = mr.hourly_to_15min(r1h, mrc_params)

    # index 보정(필요 시)
    need_fix = (
        not isinstance(r15_final.index, pd.DatetimeIndex)
        or isinstance(r15_final.index, pd.TimedeltaIndex)
        or _looks_epoch_ns(r15_final.index)
    )
    if need_fix:
        r15_final = r15_final.copy()
        r15_final.index = build_idx15_from_hourly_index_fast(r1h.index, dt_min)
        

    # 한 번만 저장 (date_format 지정)
    r15_final.to_csv(out_15_path, index_label="datetime", float_format="%.6f", date_format="%Y-%m-%d %H:%M:%S")
    return f"{station}:{src_name}:run{run:03d}"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True, help="Path to Hybrid1_config.json")
    args = ap.parse_args()
    cfg = load_json(args.config)

    # paths
    proj_root = Path(cfg.get("project_root", ".")).resolve()
    obs_csv = Path(cfg["obs_15min_csv"])
    if not obs_csv.exists():
        obs_csv = (proj_root / cfg["obs_15min_csv"]).resolve()

    # adapters 경로 보존 + CWD를 project_root로
    hybrid_dir = Path(__file__).parent.resolve()
    sys.path.insert(0, str(hybrid_dir))
    os.chdir(proj_root)

    # outputs/r_outputs (project_root 기준)
    outputs_dir = cfg.get("outputs_dir", "outputs/hybrid1")
    r_out_dir = cfg.get("r_out_root", "r_outputs/hybrid1")
    out_root = (proj_root / outputs_dir).resolve()
    r_root = (proj_root / r_out_dir).resolve()
    out_hour = out_root / "hourly"
    out_15m = out_root / "15min"
    out_hour.mkdir(parents=True, exist_ok=True)
    out_15m.mkdir(parents=True, exist_ok=True)
    r_root.mkdir(parents=True, exist_ok=True)

    n_runs = int(cfg.get("n_runs", 10))
    seed_base = int(cfg.get("seed_base", 2025))
    stations = [int(s) for s in cfg.get("stations", [])]
    dt_min = int(cfg.get("dt_min", 15))
    save_hourly = bool(cfg.get("save_hourly", True))

    # 멀티프로세스 개수 (0 또는 음수면: CPU-1)
    n_jobs = int(cfg.get("n_jobs", 0))
    if n_jobs <= 0:
        try:
            import multiprocessing as mp
            n_jobs = max(1, mp.cpu_count() - 1)
            if sys.platform.startswith("win"):
                mp.set_start_method("spawn", force=True)
        except Exception:
            n_jobs = 1

    # modules
    mblrp_py = proj_root / "mblrp_batch_pipeline.py"
    rmod_py = proj_root / "r_calc_mc.py"
    if not mblrp_py.exists():
        raise FileNotFoundError(f"Cannot find mblrp_batch_pipeline.py at {mblrp_py}")
    if not rmod_py.exists():
        raise FileNotFoundError(f"Cannot find r_calc_mc.py at {rmod_py}")

    sys.path.insert(0, str(proj_root))
    from adapters.mblrp_adapter import MBLRPAdapter
    from adapters.mrc_adapter import MRCAdapter
    import importlib.util

    spec = importlib.util.spec_from_file_location("rmod", str(rmod_py))
    rmod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = rmod
    spec.loader.exec_module(rmod)  # type: ignore

    mb = MBLRPAdapter(str(mblrp_py))
    mr = MRCAdapter(str(proj_root))

    params_dir = out_root / "params"
    params_dir.mkdir(parents=True, exist_ok=True)

    # daily inputs
    daily_glob = cfg.get("daily_inputs_glob", "data/mrc/*.csv")
    glob_proj = sorted(glob.glob(str(proj_root / daily_glob)))
    daily_list = glob_proj if glob_proj else sorted(glob.glob(daily_glob))
    if not daily_list:
        log(f"WARNING: no daily inputs matched: {daily_glob}")

    # flags
    calibrate_mblrp = bool(cfg.get("calibrate_mblrp", True))
    calibrate_mrc = bool(cfg.get("calibrate_mrc", True))
    mblrp_yaml = cfg.get("mblrp_params_yaml", "").strip()
    mrc_json = cfg.get("mrc_params_json", "").strip()

    for station in stations:
        t0 = perf_counter()
        log(f"[{station}] === start ===")
        log(f"[{station}] loading obs 15-min: {obs_csv}")

        # 관측 15분 로드
        s15 = mb.load_obs_15min(str(obs_csv), station, dt_min=dt_min)

        # ==== MBLRP params ====
        if not calibrate_mblrp:
            import yaml
            mblrp_yaml_path = resolve_under_root(proj_root, mblrp_yaml)
            if not (mblrp_yaml_path and mblrp_yaml_path.exists()):
                raise FileNotFoundError("calibrate_mblrp=false 인데 mblrp_params_yaml 파일을 찾을 수 없습니다. "
                                        f"확인 경로: {mblrp_yaml_path}")
            with open(mblrp_yaml_path, "r", encoding="utf-8") as f:
                doc = yaml.safe_load(f)
            raw = doc.get("months", doc)
            params_by_month = {}
            for k, v in raw.items():
                try: mk = int(str(k).strip())
                except Exception: raise ValueError(f"MBLRP YAML의 month 키를 정수로 변환할 수 없습니다: {k!r}")
                params_by_month[mk] = v
            missing = [m for m in range(1, 12 + 1) if m not in params_by_month]
            if missing:
                raise ValueError(f"MBLRP YAML에 누락된 월이 있습니다: {missing}. {mblrp_yaml_path} 확인")
            log(f"[{station}] loaded MBLRP params from YAML: {mblrp_yaml_path}")
        else:
            log(f"[{station}] calibrating MBLRP params from obs 15-min ...")
            params_by_month = mb.calibrate_params_for_station(station, s15)
            yaml_path = mb.save_params_yaml(params_by_month, station, params_dir)
            log(f"[{station}] saved MBLRP params -> {yaml_path}")

        # ==== MRC params ====
        if not calibrate_mrc:
            mrc_json_path = resolve_under_root(proj_root, mrc_json)
            if not (mrc_json_path and mrc_json_path.exists()):
                raise FileNotFoundError("calibrate_mrc=false 인데 mrc_params_json 파일을 찾을 수 없습니다. "
                                        f"확인 경로: {mrc_json_path}")
            mrc_params_raw = load_json(str(mrc_json_path))
            mrc_params = rehydrate_mrc_params(mrc_params_raw)
            log(f"[{station}] loaded MRC params from JSON: {mrc_json_path}")
        else:
            log(f"[{station}] calibrating MRC params from obs 15-min ...")
            obs_start = int(s15.index.min().year)
            obs_end = int(s15.index.max().year)
            mrc_params = mr.calibrate_from_obs15(str(obs_csv), station, obs_start, obs_end)
            json_out = params_dir / f"mrc_params_{station}.json"
            save_json(mrc_params, str(json_out))
            log(f"[{station}] saved MRC params -> {json_out}")

        # ==== 각 입력 파일(source) 별 저장 ====
        for daily_csv in daily_list:
            src_name = os.path.splitext(os.path.basename(daily_csv))[0]
            log(f"[{station}] Source: {src_name}")

            src_hour_dir = (out_hour / src_name); src_hour_dir.mkdir(parents=True, exist_ok=True)
            src_15m_dir  = (out_15m / src_name);  src_15m_dir.mkdir(parents=True, exist_ok=True)

            daily = mb.load_daily_wide(daily_csv, station)
            if not isinstance(daily.index, pd.DatetimeIndex):
                daily.index = pd.to_datetime(daily.index, errors="coerce")
            daily = daily.sort_index()
            # dtype 축소
            if isinstance(daily, pd.Series):
                daily = daily.astype(np.float32)
            else:
                daily = daily.astype(np.float32)

            # ---- 병렬 run 실행 ----
            tasks = []
            for run in range(1, n_runs + 1):
                seed = seed_base + station * 97 + run * 131
                out_hour_path = str(src_hour_dir / f"{station}__{src_name}__run{run:03d}__hourly.csv")
                out_15_path   = str(src_15m_dir  / f"{station}__{src_name}__run{run:03d}__15min.csv")
                tasks.append((
                    str(proj_root), str(mblrp_py), dt_min, station, src_name, run, seed,
                    params_by_month, daily, bool(save_hourly), out_hour_path, out_15_path, mrc_params
                ))

            if n_jobs == 1 or n_runs == 1:
                # 직렬
                for t in tasks:
                    t0_run = perf_counter()
                    tag = _process_one_run(t)
                    log(f"[{station}] {src_name} {tag} done in {perf_counter()-t0_run:.2f}s")
            else:
                # 병렬
                log(f"[{station}] {src_name} runs in parallel (n_jobs={n_jobs}) ...")
                with ProcessPoolExecutor(max_workers=n_jobs) as ex:
                    futs = {ex.submit(_process_one_run, t): t for t in tasks}
                    for fut in as_completed(futs):
                        try:
                            tag = fut.result()
                            log(f"[{station}] {src_name} {tag} done")
                        except Exception as e:
                            log(f"[{station}] {src_name} run error: {e}")

            # R-factor 계산/머지
            sub_in_dir  = str(src_15m_dir)
            sub_out_dir = str(r_root / src_name / f"{station}")
            (r_root / src_name).mkdir(parents=True, exist_ok=True)
            log(f"[{station}] R-factor: {sub_in_dir} -> {sub_out_dir}")
            rmod.run_batch(in_dir=sub_in_dir, out_dir=sub_out_dir, recursive=False)

        log(f"[{station}] === done (elapsed {perf_counter() - t0:.2f}s) ===")

if __name__ == "__main__":
    main()
