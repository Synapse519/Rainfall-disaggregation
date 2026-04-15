# -*- coding: utf-8 -*-
import os
import re
from glob import glob
from pathlib import Path

import numpy as np
import pandas as pd

# ===== 기본 설정 (모듈로 호출 시 run_batch의 인자값이 우선) =====
IN_DIR     = "./outputs/disagg_15min"  # 15분 강우 CSV들이 있는 폴더
OUT_DIR    = "./r_outputs"             # R 결과 저장 폴더
RECURSIVE  = False                     # 하위 폴더까지 훑으려면 True
os.makedirs(OUT_DIR, exist_ok=True)

# ===== 파일명 파서: 108__Historical_val_0__run001__15min.csv =====
_FNAME_RX = re.compile(
    r'^(?P<station>\d+)__(?P<source>.+?)__run(?P<run>\d+)__(?:15min|15m)$',
    re.IGNORECASE
)

def _parse_meta_from_15m_filename(pathlike: str):
    """15분 파일명에서 (run, station, source) 추출."""
    name = Path(pathlike).name
    base = name[:-4] if name.lower().endswith(".csv") else name
    m = _FNAME_RX.match(base)
    if m:
        return int(m.group("run")), int(m.group("station")), m.group("source")

    # 패턴이 안 맞을 때도 최대한 복구
    try:
        station = int(base.split("__", 1)[0])
    except Exception:
        station = None
    rm = re.search(r"__run(\d+)", base, re.IGNORECASE)
    run = int(rm.group(1)) if rm else None
    parts = base.split("__")
    source = parts[1] if len(parts) >= 3 else base
    return run, station, source

# ===== 15분 CSV 로더 (형식 고정: datetime, prec) =====
def load_15min_csv(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, usecols=["datetime", "prec"], parse_dates=["datetime"])
    df = df.sort_values("datetime").set_index("datetime")
    # 15분 격자 보정(누락 채움)
    full_idx = pd.date_range(df.index.min(), df.index.max(), freq="15min")
    df = df.reindex(full_idx).fillna(0.0)
    df["prec"] = df["prec"].clip(lower=0.0)
    return df  # index=DatetimeIndex(15min), col=['prec']

# ===== 이벤트 라벨링 (15분 기준) =====
def label_events(df15: pd.DataFrame,
                 dry_gap_minutes: int = 360,   # 6시간 무강우 시 이벤트 종료
                 min_dur_min: int = 15,        # 최소 15분 지속
                 min_total_mm: float = 12.7,   # 총강우 ≥ 12.7 mm
                 min_15mm: float = 6.25) -> pd.DataFrame:  # 또는 15분 최대 ≥ 6.25 mm
    win = max(1, dry_gap_minutes // 15)  # 360분 -> 24칸
    fully_dry = df15["prec"].rolling(win, min_periods=1).sum() <= 1e-10

    event_num = np.zeros(len(df15), dtype=int)
    in_evt, evt_id, s = False, 0, None

    for i, r in enumerate(df15["prec"].values):
        if not in_evt and r > 0:
            in_evt, evt_id, s = True, evt_id + 1, i
        elif in_evt and fully_dry.iloc[i]:
            e = i  # 종료(포함)
            dur = (e - s + 1) * 15
            seg = df15["prec"].iloc[s:e+1]
            if dur >= min_dur_min and ((seg.sum() >= min_total_mm) or (seg.max() >= min_15mm)):
                event_num[s:e+1] = evt_id
            else:
                evt_id -= 1  # 조건 미달이면 번호 취소
            in_evt, s = False, None

    # 끝까지 열린 이벤트 처리
    if in_evt:
        e = len(df15) - 1
        dur = (e - s + 1) * 15
        seg = df15["prec"].iloc[s:e+1]
        if dur >= min_dur_min and ((seg.sum() >= min_total_mm) or (seg.max() >= min_15mm)):
            event_num[s:e+1] = evt_id

    out = df15.copy()
    out["event_num"] = event_num
    return out

# ===== EI30 계산 (15분 입력) =====
def compute_EI30(df_evt: pd.DataFrame) -> pd.DataFrame:
    # I30(mm/h) = (15분×2칸 합)×2, I15(mm/h) = 15분 강우 × 4
    I30 = df_evt["prec"].rolling(2, min_periods=1).sum() * 2.0
    I15 = df_evt["prec"] * 4.0
    KE_step = df_evt["prec"] * 0.29 * (1 - 0.72 * np.exp(-0.082 * I15))

    df = df_evt.copy()
    df["I30"], df["I15"], df["KE_step"] = I30, I15, KE_step

    rows = []
    for evt_id, g in df[df["event_num"] > 0].groupby("event_num"):
        rows.append({
            "event_num": int(evt_id),
            "start_date": g.index[0],
            "year": g.index[0].year,
            "month": g.index[0].month,
            "I30_max": float(g["I30"].max()),
            "KE": float(g["KE_step"].sum()),
        })
    res = pd.DataFrame(rows, columns=["event_num","start_date","year","month","I30_max","KE"])
    if not res.empty:
        res["R"] = res["I30_max"] * res["KE"]
    return res

# ===== 편의 함수: 15분 DF → 이벤트 R 표 =====
def compute_event_R_table(df15: pd.DataFrame) -> pd.DataFrame:
    if "datetime" in df15.columns:
        df = df15.copy()
        df["datetime"] = pd.to_datetime(df["datetime"])
        df = df.set_index("datetime")
    else:
        df = df15.copy()
        if not isinstance(df.index, pd.DatetimeIndex):
            raise ValueError("df15 must have DatetimeIndex or 'datetime' column.")
    df_evt = label_events(df)
    return compute_EI30(df_evt)

# ===== 결과 테이블 포맷(컬럼/정렬) =====
_COLS = ["event_num","start_date","year","month","I30_max","KE","R","run","station","source"]

def _finalize_table(df: pd.DataFrame,
                    run_id, station_id, source_name) -> pd.DataFrame:
    out = df.copy()
    # 날짜 포맷 통일
    if "start_date" in out.columns:
        out["start_date"] = pd.to_datetime(out["start_date"], errors="coerce").dt.strftime("%Y-%m-%d %H:%M")
    # 메타 컬럼 추가
    out["run"] = run_id
    out["station"] = station_id
    out["source"] = source_name
    # 누락 컬럼 채우기 + 순서 고정
    for c in _COLS:
        if c not in out.columns:
            out[c] = pd.NA
    return out[_COLS]

# ===== 메인: in_dir에서 *15min.csv 처리 =====
def run_batch(in_dir: str, out_dir: str, recursive: bool = False):
    os.makedirs(out_dir, exist_ok=True)
    pattern = "**/*15min.csv" if recursive else "*15min.csv"
    files = sorted(glob(os.path.join(in_dir, pattern), recursive=recursive))
    # 빈 파일/머지 파일 제외
    files = [p for p in files if not os.path.basename(p).startswith("R_") and os.path.getsize(p) > 0]

    if not files:
        print(f"처리 대상이 없습니다(패턴: {pattern}) in {in_dir}")
        return

    merged = []
    for path in files:
        try:
            run_id, station_id, source_name = _parse_meta_from_15m_filename(path)

            df15   = load_15min_csv(path)
            df_evt = label_events(df15)
            res    = compute_EI30(df_evt)
            res    = _finalize_table(res, run_id, station_id, source_name)

            # 개별 결과 저장 파일명: R_events__{station}__{source}__run{xxx}.csv
            out_name  = f"R_events__{station_id or 'NA'}__{source_name}__run{(run_id or 0):03d}.csv"
            out_path  = os.path.join(out_dir, out_name)
            res.to_csv(out_path, index=False, encoding="utf-8")
            print(f"[OK] {Path(path).name}: events={len(res)} -> {out_path}")

            if not res.empty:
                merged.append(res)
        except Exception as e:
            print(f"[ERROR] {path}: {e}")

    if merged:
        merged_df = pd.concat(merged, ignore_index=True)
        # 컬럼/포맷 최종 보정
        for c in _COLS:
            if c not in merged_df.columns:
                merged_df[c] = pd.NA
        merged_df = merged_df[_COLS]
        merged_path = os.path.join(out_dir, "R_merged_all.csv")
        merged_df.to_csv(merged_path, index=False, encoding="utf-8")
        print(f"[OK] merged -> {merged_path} (rows={len(merged_df)})")

# ===== 단독 실행 =====
if __name__ == "__main__":
    run_batch(IN_DIR, OUT_DIR, recursive=RECURSIVE)
