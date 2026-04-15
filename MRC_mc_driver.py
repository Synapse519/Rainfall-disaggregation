"""
Integrated Monte Carlo runner (single or batch over all GCMs & stations).
- GCM 파일명에서 자동으로 GCM/SSP 파싱: 예) ACCESS-CM2_5.csv → gcm=ACCESS-CM2, ssp=5
- data/gcm 폴더의 모든 CSV × 각 CSV의 모든 station 컬럼을 일괄 실행 가능

Config (single mode; backward-compatible):
{
  "station_id": "108",
  "gcm_name": "Historical",
  "ssp_code": "0",
  "gcm_csv": null,
  "obs_csv": "data/obs/obs_15min_2000_2024.csv",
  "train_resolution": "15min",
  "obs_start": 2000,
  "obs_end": 2024,
  "n_sim": 2,
  "base_seed": 20250918,
  "target": "15min",
  "out_dir_outputs": "outputs",
  "out_dir_r": "r_outputs",
  "gcm_dir": "data/gcm",
  "save_disagg": false              // <<< NEW: 15분 산출물 저장 여부
}

Batch mode (모든 GCM CSV × 모든 station):
{
  "station_id": "ALL",
  "gcm_name": "ALL",
  "batch_all": true,
  "obs_csv": "data/obs/obs_15min_2000_2024.csv",
  "train_resolution": "15min",
  "obs_start": 2000,
  "obs_end": 2024,
  "n_sim": 1000,
  "base_seed": 20250918,
  "target": "15min",
  "out_dir_outputs": "outputs",
  "out_dir_r": "r_outputs",
  "gcm_dir": "data/gcm",
  "save_disagg": false              // <<< NEW
}

Run:
  python MRC_mc_driver.py --config MRC_config.json
"""
import os, sys, json, argparse, re, zlib
import numpy as np
import pandas as pd
from pathlib import Path

from mrc.running_mrc import (
    disaggregate_gcm_daily,
    fit_mrc_params,
    Run_MRC_obs_15min, 
    Run_MRC_obs_1h,
)
from r_calc_mc import compute_event_R_table
from collections.abc import Mapping, Sequence

# ---------- helpers ----------
DATE_LIKE = {"date","datetime","time","일시","날짜","year","yyyy","yr","month","mon","mm","day","dd","doy","yday"}

def _debug_types(x, head=5, prefix="$"):
    import pandas as pd, numpy as np
    if isinstance(x, dict):
        for i,(k,v) in enumerate(list(x.items())[:head]):
            print(prefix, type(k).__name__, "->", type(v).__name__)
            _debug_types(v, head=head, prefix=prefix+"."+str(k))
    elif isinstance(x, (list, tuple)):
        for i, v in enumerate(x[:head]):
            print(prefix+f"[{i}]", type(v).__name__)
            _debug_types(v, head=head, prefix=prefix+f"[{i}]")
            
def save_15min(df15: pd.DataFrame, out_path: Path):
    df15 = df15.copy()
    if 'datetime' not in df15.columns:
        if isinstance(df15.index, pd.DatetimeIndex):
            df15 = df15.reset_index().rename(columns={'index':'datetime'})
        else:
            df15 = df15.rename_axis('datetime').reset_index()
    if "prec" not in df15.columns:
        # 첫 수치형 컬럼을 prec으로 사용
        num_cols = [c for c in df15.columns if pd.api.types.is_numeric_dtype(df15[c])]
        if not num_cols:
            raise ValueError("No numeric column to save as 'prec'.")
        df15 = df15[['datetime', num_cols[0]]].rename(columns={num_cols[0]: "prec"})
    else:
        df15 = df15[['datetime','prec']]
    df15.to_csv(out_path, index=False, encoding="utf-8")


def list_gcm_files(gcm_dir: Path) -> list[Path]:
    if not gcm_dir.exists():
        raise FileNotFoundError(f"GCM folder not found: {gcm_dir}")
    return sorted([p for p in gcm_dir.glob("*.csv") if p.is_file()])


def list_stations_in_gcm(gcm_csv: Path) -> list[str]:
    """헤더/샘플을 기준으로 '날짜 컬럼이 아닌' 수치형 컬럼을 station 후보로 인식."""
    df_head = pd.read_csv(gcm_csv, nrows=50)
    cols = [str(c) for c in df_head.columns]
    lower = {c: c.lower() for c in cols}
    non_date = [c for c in cols if lower[c] not in DATE_LIKE]
    station_cols = []
    for c in non_date:
        try:
            s = pd.to_numeric(df_head[c], errors="coerce")
            if s.notna().any():
                station_cols.append(c)
        except Exception:
            continue
    return [str(c) for c in station_cols]


def parse_gcm_filename(gcm_csv: Path) -> tuple[str, str, str]:
    """
    파일명에서 (gcm_name, ssp_code, gcm_tag) 추출.
    - ACCESS-CM2_5.csv → ("ACCESS-CM2", "5", "ACCESS-CM2_5")
    - HadGEM3-GC31-LL_ssp585.csv → ("HadGEM3-GC31-LL", "585", "HadGEM3-GC31-LL_ssp585")
    - 매치 실패 시: (stem, "0", stem)
    """
    stem = gcm_csv.stem
    # 패턴 1: <gcm>_<sspDigits>
    m = re.match(r"^(?P<gcm>.+?)_(?P<ssp>\d+)$", stem, flags=re.IGNORECASE)
    if m:
        return m.group("gcm"), m.group("ssp"), stem
    # 패턴 2: <gcm>_ssp<sspDigits>
    m = re.match(r"^(?P<gcm>.+?)_ssp(?P<ssp>\d+)$", stem, flags=re.IGNORECASE)
    if m:
        return m.group("gcm"), m.group("ssp"), stem
    # 패턴 3: 마지막 '_' 기준으로 분리해서 우측이 숫자면 SSP로 간주
    if "_" in stem:
        left, right = stem.rsplit("_", 1)
        if right.isdigit():
            return left, right, stem
        m = re.match(r"^ssp(?P<ssp>\d+)$", right, flags=re.IGNORECASE)
        if m:
            return left, m.group("ssp"), stem
    # fallback
    return stem, "0", stem


def spawn_seeds(base_seed: int, n_sim: int, key_a: int, key_b: int) -> list[int]:
    """GCM+SSP와 Station 조합별로 시퀀스가 안정적으로 달라지도록 2개의 32bit 키 사용."""
    ss = np.random.SeedSequence(base_seed, spawn_key=[key_a & 0xFFFFFFFF, key_b & 0xFFFFFFFF])
    return [int(s.generate_state(1, dtype=np.uint32)[0]) for s in ss.spawn(n_sim)]


def fit_params_cached(obs_csv: str, station_id: str, obs_start, obs_end, train_resolution: str,
                      _cache: dict[str, dict]) -> dict:
    """같은 station에 대해 파라미터 재사용(속도 향상)."""
    key = f"{station_id}|{train_resolution}|{obs_start}|{obs_end}|{obs_csv}"
    if key in _cache:
        return _cache[key]
    try:
        params = fit_mrc_params(obs_csv, station_id=station_id, obs_start=obs_start, obs_end=obs_end,
                                train_resolution=train_resolution)
    except TypeError:
        params = fit_mrc_params(obs_csv, station_id=station_id, obs_start=obs_start, obs_end=obs_end)
    if not params:
        if train_resolution in ["15","15m","15min","0.25h"]:
            params = Run_MRC_obs_15min(obs_csv, station_id, obs_start, obs_end)
        elif train_resolution in ["1","1h","60min","hour","hourly"]:
            params = Run_MRC_obs_1h(obs_csv, station_id, obs_start, obs_end)
        else:
            raise ValueError("train_resolution must be '15min' or '1h'.")
    if not params:
        raise RuntimeError(f"Parameter fitting failed for station={station_id}.")
    _cache[key] = params
    return params

def _np_to_builtin(x):
    import numpy as np
    if isinstance(x, (np.integer,)):  return int(x)
    if isinstance(x, (np.floating,)): return float(x)
    if isinstance(x, (np.ndarray,)):  return x.tolist()
    return x

def _to_jsonable(obj):
    """임의의 객체를 JSON-friendly로 재귀 변환:
       - numpy 스칼라/배열 → int/float/list
       - pandas Series/Index → list, DataFrame → dict(list)
       - dict → 키를 문자열화, 값은 재귀 변환
       - list/tuple/set → list로 변환
       - 그 외 객체 → __dict__ 시도 후, 최후에는 str(obj)"""
    import numpy as np
    import pandas as pd

    # 1) 원시 타입은 그대로
    if obj is None or isinstance(obj, (str, int, float, bool)):
        return obj

    # 2) numpy
    if isinstance(obj, (np.integer,)):  return int(obj)
    if isinstance(obj, (np.floating,)): return float(obj)
    if isinstance(obj, (np.ndarray,)):  return [_to_jsonable(x) for x in obj.tolist()]

    # 3) pandas
    if isinstance(obj, pd.Series):      return [_to_jsonable(x) for x in obj.tolist()]
    if isinstance(obj, pd.Index):       return [_to_jsonable(x) for x in obj.tolist()]
    if isinstance(obj, pd.DataFrame):   return {str(k): [_to_jsonable(v) for v in col.tolist()]
                                               for k, col in obj.items()}

    # 4) 매핑/시퀀스 (dict/list/tuple/set ...)
    if isinstance(obj, Mapping):
        out = {}
        for k, v in obj.items():
            # 키는 반드시 문자열화
            try:
                sk = str(_to_jsonable(k))
            except Exception:
                sk = str(k)
            out[sk] = _to_jsonable(v)
        return out

    if isinstance(obj, Sequence) and not isinstance(obj, (bytes, bytearray, str)):
        return [_to_jsonable(x) for x in obj]

    # 5) 일반 객체: __dict__ → 재귀, 실패하면 문자열
    try:
        return _to_jsonable(vars(obj))
    except Exception:
        return str(obj)

def export_params_jsonable(params):
    """params를 JSON으로 안전하게 덤프할 수 있는 dict/list로 변환"""
    return _to_jsonable(params)

# ---------- main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, required=True, help="Path to JSON config.")
    args = ap.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    # === Configs (defaults keep backward compatibility) ===
    station_id_cfg = str(cfg.get("station_id", "ALL"))
    gcm_name_cfg   = str(cfg.get("gcm_name", "ALL"))
    ssp_code_cfg   = str(cfg.get("ssp_code", "0"))

    gcm_csv_cfg = cfg.get("gcm_csv", None)  # explicit single file
    obs_csv = cfg.get("obs_csv", None)
    if obs_csv is None:
        raise ValueError("obs_csv must be provided.")
    obs_csv = str(obs_csv)

    train_resolution = str(cfg.get("train_resolution", "15min")).lower()
    obs_start        = cfg.get("obs_start", None)
    obs_end          = cfg.get("obs_end", None)

    n_sim      = int(cfg.get("n_sim", 1000))
    base_seed  = int(cfg.get("base_seed", 20250918))
    target     = str(cfg.get("target", "15min"))
    save_disagg = bool(cfg.get("save_disagg", False))   
    save_params_json = bool(cfg.get("save_params_json", False))
    out_dir_params = Path(cfg.get("out_dir_params", str(cfg.get("out_dir_outputs", "outputs")))) / "params"
    if save_params_json:
        out_dir_params.mkdir(parents=True, exist_ok=True)

    out_dir_outputs = Path(cfg.get("out_dir_outputs", "outputs"))
    out_dir_r       = Path(cfg.get("out_dir_r", "r_outputs"))
    gcm_dir         = Path(cfg.get("gcm_dir", "data/gcm"))
    # outputs는 save_disagg일 때만 생성
    if save_disagg:
        out_dir_outputs.mkdir(parents=True, exist_ok=True)
    out_dir_r.mkdir(parents=True, exist_ok=True)

    # Batch switch:
    batch_all = bool(cfg.get("batch_all", False)) or (station_id_cfg.upper() == "ALL") or (gcm_name_cfg.upper() == "ALL")

    # Build list of GCM csvs
    if batch_all:
        gcm_files = list_gcm_files(gcm_dir)
        if not gcm_files:
            raise FileNotFoundError(f"No GCM CSVs found in {gcm_dir}")
    else:
        # single file mode (backward-compatible)
        if gcm_csv_cfg is None:
            # derive from given gcm_name + ssp_code
            gcm_csv_cfg = f"{gcm_dir}/{gcm_name_cfg}_{ssp_code_cfg}.csv"
        gcm_files = [Path(gcm_csv_cfg)]

    # Cache for params per station
    params_cache: dict[str, dict] = {}

    for gcm_csv in gcm_files:
        # 파일명에서 GCM/SSP 자동 파싱
        gcm_name, ssp_code, gcm_tag = parse_gcm_filename(gcm_csv)
        print(f"\n=== GCM file: {gcm_csv.name} | parsed -> gcm={gcm_name}, ssp={ssp_code} ===")

        # Station list
        if batch_all or station_id_cfg.upper() == "ALL":
            station_list = list_stations_in_gcm(gcm_csv)
            if not station_list:
                print(f"[WARN] No station-like columns found in {gcm_csv.name}; skip.")
                continue
        else:
            station_list = [str(station_id_cfg)]

        # Per-GCM+SSP subfolders (파일명 stem 사용)
        out_outputs_gcm = out_dir_outputs / gcm_tag
        out_r_gcm       = out_dir_r / gcm_tag
        if save_disagg:                                     # <<< CHANGED
            out_outputs_gcm.mkdir(parents=True, exist_ok=True)
        out_r_gcm.mkdir(parents=True, exist_ok=True)

        # merged table per GCM+SSP
        merged_path = out_r_gcm / "R_merged_all.csv"
        merged_df = None
        if merged_path.exists():
            try:
                merged_df = pd.read_csv(merged_path)
            except Exception:
                merged_df = None

        # GCM+SSP 키 (seed 분기에 사용: CRC32로 32bit 정수화)
        key_g = zlib.crc32(gcm_name.encode("utf-8")) ^ zlib.crc32(ssp_code.encode("utf-8"))

        for station_id in station_list:
            print(f"  - Station: {station_id}")

            # 1) Fit params (cached per station)
            try:
                params = fit_params_cached(obs_csv, station_id=str(station_id),
                                        obs_start=obs_start, obs_end=obs_end,
                                        train_resolution=train_resolution,
                                        _cache=params_cache)
                
                # --- 추가: 학습된 파라미터 JSON 저장 (스테이션별 1회) ---
                if save_params_json:
                    # 파일명 예: 108__Historical_0__params_15min.json
                    fname = f"{station_id}__{gcm_name_cfg}_{ssp_code_cfg}__params_{train_resolution}.json"
                    out_params_path = out_dir_params / fname
                    try:
                        payload = export_params_jsonable(params)   # ★ 핵심: 여기만 교체
                        # 유효성 체크(필요시): 대표키 존재 여부 로그
                        if not any(k.startswith(("prob","reg","split")) for k in payload.keys()):
                            print(f"[WARN] params payload has no 'prob*/reg*/split*' keys: {list(payload.keys())[:8]}")

                        with open(out_params_path, "w", encoding="utf-8") as f:
                            json.dump(payload, f, ensure_ascii=False, indent=2)
                        print(f"[OK] saved params -> {out_params_path}")
                    except Exception as e:
                        print(f"[WARN] saving params failed: {e}")
            except Exception as e:
                print(f"[ERROR] Param fitting failed for station={station_id}: {e}")
                continue

            # 2) Seeds for this (GCM+SSP, Station) pair
            if str(station_id).isdigit():
                key_s = int(station_id)
            else:
                key_s = zlib.crc32(str(station_id).encode("utf-8"))
            seeds = spawn_seeds(base_seed, n_sim, key_g, key_s)

            # 3) Monte Carlo disaggregation + R
            for i, seed in enumerate(seeds, start=1):
                try:
                    # a) Disaggregate daily GCM with this seed
                    df15 = disaggregate_gcm_daily(str(gcm_csv), str(station_id), params, target=target, seed=seed)
                except Exception as e:
                    print(f"[ERROR] Disaggregation failed (gcm={gcm_tag}, st={station_id}, run={i}): {e}")
                    continue

                # b) (선택) 15분 결과 저장 — save_disagg=True일 때만
                if save_disagg:
                    try:
                        base_tag = f"{station_id}__{gcm_name}_{ssp_code}__{target}"
                        out_15_path = out_outputs_gcm / f"{base_tag}__run{i}.csv"
                        save_15min(df15, out_15_path)
                    except Exception as e:
                        print(f"[ERROR] Saving 15-min failed (gcm={gcm_tag}, st={station_id}, run={i}): {e}")

                # c) 메모리에서 바로 R 계산 (datetime/prec 두 컬럼로 정리)
                df_for_R = df15.copy()
                if 'datetime' not in df_for_R.columns:
                    if isinstance(df_for_R.index, pd.DatetimeIndex):
                        df_for_R = df_for_R.reset_index().rename(columns={'index':'datetime'})
                    else:
                        df_for_R = df_for_R.rename_axis('datetime').reset_index()
                if 'prec' not in df_for_R.columns:
                    num_cols = [c for c in df_for_R.columns if pd.api.types.is_numeric_dtype(df_for_R[c])]
                    if not num_cols:
                        print(f"[ERROR] No numeric column to treat as 'prec' (run={i})")
                        continue
                    df_for_R = df_for_R[['datetime', num_cols[0]]].rename(columns={num_cols[0]:'prec'})
                else:
                    df_for_R = df_for_R[['datetime','prec']]

                try:
                    R_tbl = compute_event_R_table(df_for_R)   # 파일 저장/재로딩 없이 바로 계산
                except Exception as e:
                    print(f"[ERROR] R-calc failed (gcm={gcm_tag}, st={station_id}, run={i}): {e}")
                    continue

                # d) R 결과 저장
                r_name = f"R_{station_id}__{gcm_name}_{ssp_code}__{target}__run{i}.csv"
                r_path = out_r_gcm / r_name
                try:
                    R_tbl.to_csv(r_path, index=False, encoding="utf-8")
                except Exception as e:
                    print(f"[ERROR] Writing R file failed: {e}")

                # e) Append to merged
                try:
                    R_tbl2 = R_tbl.copy()
                    R_tbl2["source"] = f"{station_id}__{gcm_name}_{ssp_code}__{target}__run{i}"
                    if merged_df is None:
                        merged_df = R_tbl2
                    else:
                        merged_df = pd.concat([merged_df, R_tbl2], ignore_index=True)
                except Exception as e:
                    print(f"[WARN] Merging R rows failed (run={i}): {e}")

                if i % 20 == 0 and merged_df is not None:
                    try:
                        merged_df.to_csv(merged_path, index=False, encoding="utf-8")
                        print(f"[checkpoint] merged saved @ {i} runs ({gcm_tag})")
                    except Exception as e:
                        print(f"[WARN] Checkpoint save failed: {e}")

        # Flush per-GCM merged
        if merged_df is not None:
            try:
                merged_df.to_csv(merged_path, index=False, encoding="utf-8")
                print(f"[OK] merged saved -> {merged_path} (rows={len(merged_df)})")
            except Exception as e:
                print(f"[ERROR] Final merged save failed ({gcm_tag}): {e}")

if __name__ == "__main__":
    main()
