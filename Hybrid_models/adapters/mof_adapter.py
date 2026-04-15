# adapters/mof_adapter.py
# -*- coding: utf-8 -*-
from __future__ import annotations
import json
from pathlib import Path
from typing import Dict, Any, Tuple
import numpy as np
import pandas as pd

class MoFAdapter:
    """
    간단한 Method of Fragments 구현:
      - 관측 15분 강우 → 시간합 → 일별 24개 시간분율(fragment) 라이브러리 구성
      - 분해 시, 입력 일강우 P에 대해 (같은 월 우선) 총강우가 비슷한 날의 fragment를 샘플링하여
        P * fragment 로 24시간 분배 → 1시간 시계열 생성
    """

    def __init__(self):
        pass

    # ---------- I/O ----------
    @staticmethod
    def load_obs_15min(obs_csv: str, station: int, dt_min: int = 15) -> pd.Series:
        """관측 15분 CSV에서 특정 지점 시계열 로드. (열 이름은 기존 포맷 가정: datetime, station, prec 등)
        기존 MBLRP 어댑터의 로더가 더 견고하다면 그걸 사용하고, 여기선 일반형만 구현."""
        usecols = None  # 자동
        df = pd.read_csv(obs_csv)
        # 컬럼 추정
        cols = {c.lower(): c for c in df.columns}
        time_col = cols.get("datetime") or cols.get("date") or cols.get("time")
        if time_col is None:
            raise ValueError("obs CSV에서 datetime 컬럼을 찾을 수 없습니다.")
        df[time_col] = pd.to_datetime(df[time_col])
        df = df.sort_values(time_col)

        # 지점 필터
        if "station" in {c.lower() for c in df.columns}:
            sn = [c for c in df.columns if c.lower() == "station"][0]
            df = df[df[sn].astype(str) == str(station)]

        # 강우 컬럼 추정
        prec_col = None
        for cand in ["prec", "rain", "ppt", "value"]:
            if cand in cols:
                prec_col = cols[cand]; break
        if prec_col is None:
            # 숫자형 하나만 남으면 그걸로
            num_cols = [c for c in df.columns if np.issubdtype(df[c].dtype, np.number)]
            if not num_cols:
                raise ValueError("obs CSV에서 강우(숫자) 컬럼을 찾지 못했습니다.")
            prec_col = num_cols[-1]

        s = pd.Series(df[prec_col].values, index=pd.DatetimeIndex(df[time_col].values), name="prec")
        s = s.asfreq(f"{dt_min}min", method=None)  # 격자화(빈칸 NaN)
        s = s.fillna(0.0)
        return s

    # ---------- 라이브러리 구성 및 저장 ----------
    @staticmethod
    def build_mof_library_from_obs15(s15: pd.Series, dt_min: int = 15) -> Dict[str, Any]:
        """관측 15분 → 시간합 → 일별 fragment 생성"""
        # 시간합(1시간)으로 변환
        hourly = s15.resample("1h").sum(min_count=1).fillna(0.0)
        hourly.index = pd.DatetimeIndex(hourly.index)  # 안전
        # 일별 그룹
        day_idx = hourly.index.normalize()
        grp = hourly.groupby(day_idx)

        rows = []  # (month, total, frac[24])
        for day, g in grp:
            day_total = float(g.sum())
            if day_total <= 0:
                continue
            # 24시간 슬롯 확보 (일 00:00 ~ 23:00)
            full = pd.date_range(day, periods=24, freq="1h")
            h = g.reindex(full).fillna(0.0).values.astype(float)
            frac = h / day_total
            rows.append((pd.Timestamp(day).month, day_total, frac.tolist()))

        if not rows:
            raise ValueError("관측에서 유효한 우일(>0mm)이 없습니다.")

        lib = {"by_month": {}, "all": {"totals": [], "fractions": []}, "dt_min": dt_min}
        for m in range(1, 13):
            lib["by_month"][m] = {"totals": [], "fractions": []}

        for m, tot, frac in rows:
            lib["by_month"][m]["totals"].append(tot)
            lib["by_month"][m]["fractions"].append(frac)
            lib["all"]["totals"].append(tot)
            lib["all"]["fractions"].append(frac)

        return lib

    @staticmethod
    def save_library_json(lib: Dict[str, Any], path: str | Path):
        p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(lib, f, ensure_ascii=False, indent=2)

    @staticmethod
    def load_library_json(path: str | Path) -> Dict[str, Any]:
        with open(path, "r", encoding="utf-8") as f:
            lib = json.load(f)
        return lib

    # ---------- 일→1시간 분해 ----------
    @staticmethod
    def daily_to_hourly_with_mof(daily: pd.Series,
                                lib: Dict[str, Any],
                                seed: int | None = None) -> pd.Series:
        """MoF 라이브러리로 일강우→1시간 분해.
        daily: DatetimeIndex(일단위, 값=mm)
        return: DatetimeIndex(1시간), 'prec' Series
        """
        rng = np.random.default_rng(seed)
        dt_min = int(lib.get("dt_min", 15))

        # 출력 인덱스 준비 (연속 1시간)
        start = pd.Timestamp(daily.index.min()).floor("D")
        end = pd.Timestamp(daily.index.max()).floor("D") + pd.Timedelta(days=1) - pd.Timedelta(hours=1)
        out_idx = pd.date_range(start, end, freq="1h")
        out = np.zeros(len(out_idx), dtype=np.float32)

        steps_per_day = 24
        # 월별 pool 바로 np.array로
        pools: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}
        for m in range(1, 13):
            totals = np.asarray(lib["by_month"][m]["totals"], dtype=float)
            fracs  = np.asarray(lib["by_month"][m]["fractions"], dtype=float)  # (n,24)
            pools[m] = (totals, fracs)
        all_totals = np.asarray(lib["all"]["totals"], dtype=float)
        all_fracs  = np.asarray(lib["all"]["fractions"], dtype=float)

        def pick_fragment(P: float, month: int) -> np.ndarray:
            totals, fracs = pools.get(month, (None, None))
            if totals is None or totals.size == 0:
                totals, fracs = all_totals, all_fracs
            if totals.size == 0:
                raise ValueError("MoF fragment library is empty.")
            # 가까운 K개 중 가중샘플 (거리의 역수)
            dist = np.abs(totals - P)
            k = min(20, len(dist))
            idxs = np.argpartition(dist, k-1)[:k]
            ww = 1.0 / (dist[idxs] + 1e-6)
            ww = ww / ww.sum()
            j = rng.choice(idxs, p=ww)
            return fracs[j]  # shape (24,)

        # 루프 (일단위)
        cur = 0
        days = pd.date_range(start, end.floor("D"), freq="1D")
        daily = daily.sort_index()
        daily = daily.reindex(days, fill_value=0.0)
        for d, P in daily.items():
            m = pd.Timestamp(d).month
            if P <= 0:
                cur += steps_per_day
                continue
            frac = pick_fragment(float(P), m)
            out[cur:cur+steps_per_day] = (frac * float(P)).astype(np.float32)
            cur += steps_per_day

        return pd.Series(out, index=out_idx, name="prec")
