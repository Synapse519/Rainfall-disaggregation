
from .preprocessing import (
    import_obs_15min, making_block_from_base, import_gcm_wide, import_obs_hourly_wide, making_block
)
from .parameters   import (
    calculating_probability_2_minutes, calculating_probability_3, determ_cell, determine_x_dis
)
from .disaggregation import (
    MRC_disaggregation_branch_2, MRC_disaggregation_branch_3
)

# ---------- 파라미터 추정 ----------
def Run_MRC_obs_15min(obs_filepath, station_id, obs_start, obs_end):
    """
    15분 관측으로 모든 분기 파라미터 추정:
    (30m<-15m), (1h<-30m), (2h<-1h), (4h<-2h), (8h<-4h) + (24h<-8h)
    반환: dict (확률/회귀/스플릿 전부)
    """
    # 15분 기반 원시
    data_15m = import_obs_15min(obs_filepath, station_id, obs_start, obs_end)

    # 블록합(15분 base): 30m=2, 1h=4, 2h=8, 4h=16, 8h=32, 24h=96
    data_30m = making_block_from_base(data_15m, 15, 2)
    data_1h  = making_block_from_base(data_15m, 15, 4)
    data_3h  = making_block_from_base(data_15m, 15, 12)
    data_6h  = making_block_from_base(data_15m, 15, 24)
    data_12h = making_block_from_base(data_15m, 15, 48)
    data_24h = making_block_from_base(data_15m, 15, 96)

    # b=2
    _30m_a, prob05_a, _30m_b, prob05_b, split05 = calculating_probability_2_minutes(data_15m, data_30m, 15)
    _1h_a,  prob1_a,  _1h_b,  prob1_b,  split1  = calculating_probability_2_minutes(data_30m, data_1h, 30)
    _6h_a,  prob6_a,  _6h_b,  prob6_b,  split6  = calculating_probability_2_minutes(data_3h,  data_6h, 180)
    _12h_a, prob12_a, _12h_b, prob12_b, split12 = calculating_probability_2_minutes(data_6h,  data_12h, 360)
    _24h_a, prob24_a, _24h_b, prob24_b, split24 = calculating_probability_2_minutes(data_12h, data_24h, 720)

    # b=3
    _3h_a, prob3_a_cum, _3h_b, prob3_b_cum, split3 = calculating_probability_3(data_1h, data_3h, 1)


    # regressions for x-distribution (for b=2 links)
    reg05_a = determine_x_dis(prob05_a); reg05_b = determine_x_dis(prob05_b)
    reg1_a  = determine_x_dis(prob1_a);  reg1_b  = determine_x_dis(prob1_b)
    reg6_a  = determine_x_dis(prob6_a);  reg6_b  = determine_x_dis(prob6_b)
    reg12_a = determine_x_dis(prob12_a); reg12_b = determine_x_dis(prob12_b)
    reg24_a = determine_x_dis(prob24_a); reg24_b = determine_x_dis(prob24_b)

    return {
        "prob05_a": prob05_a, "prob05_b": prob05_b, "reg05_a": reg05_a, "reg05_b": reg05_b, "split05": split05,
        "prob1_a":  prob1_a,  "prob1_b":  prob1_b,  "reg1_a":  reg1_a,  "reg1_b":  reg1_b,  "split1":  split1,
        "prob6_a":  prob6_a,  "prob6_b":  prob6_b,  "reg6_a":  reg6_a,  "reg6_b":  reg6_b,  "split6":  split6,
        "prob12_a": prob12_a, "prob12_b": prob12_b, "reg12_a": reg12_a, "reg12_b": reg12_b, "split12": split12,
        "prob24_a": prob24_a, "prob24_b": prob24_b, "reg24_a": reg24_a, "reg24_b": reg24_b, "split24": split24,
        "prob3_a_cum": prob3_a_cum, "prob3_b_cum": prob3_b_cum, "split3": split3,
    }

def Run_MRC_obs_1h(obs_filepath, station_id, obs_start, obs_end):
    """
    1시간 관측 기반으로 MRC 매개변수 추정:
    (2h<-1h), (4h<-2h), (8h<-4h) + (24h<-8h)
    반환: dict (prob/reg/split 일괄)
    """
    obs_1h = import_obs_hourly_wide(obs_filepath, station_id, obs_start, obs_end)

    # 블록합 (기존 making_block 사용: 2,4,8,24h)
    data_3h  = making_block_from_base(obs_1h, 60, 3)
    data_6h  = making_block_from_base(obs_1h, 60, 6)
    data_12h = making_block_from_base(obs_1h, 60, 12)
    data_24h = making_block_from_base(obs_1h, 60, 24)

    # b=2
    _3h_a, prob3_a_cum, _3h_b, prob3_b_cum, split3 = calculating_probability_3(obs_1h, data_3h, 1)
    _6h_a,  prob6_a,  _6h_b,  prob6_b,  split6  = calculating_probability_2_minutes(data_3h,  data_6h, 180)
    _12h_a, prob12_a, _12h_b, prob12_b, split12 = calculating_probability_2_minutes(data_6h,  data_12h, 360)
    _24h_a, prob24_a, _24h_b, prob24_b, split24 = calculating_probability_2_minutes(data_12h, data_24h, 720)

    # x-분배 회귀계수
    reg6_a  = determine_x_dis(prob6_a);  reg6_b  = determine_x_dis(prob6_b)
    reg12_a = determine_x_dis(prob12_a); reg12_b = determine_x_dis(prob12_b)
    reg24_a = determine_x_dis(prob24_a); reg24_b = determine_x_dis(prob24_b)

    return {
        "prob6_a": prob6_a, "prob6_b": prob6_b, "reg6_a": reg6_a, "reg6_b": reg6_b, "split6": split6,
        "prob12_a": prob12_a, "prob12_b": prob12_b, "reg12_a": reg12_a, "reg12_b": reg12_b, "split12": split12,
        "prob24_a": prob24_a, "prob24_b": prob24_b, "reg24_a": reg24_a, "reg24_b": reg24_b, "split24": split24,
        "prob3_a_cum": prob3_a_cum, "prob3_b_cum": prob3_b_cum, "split3": split3,
    }

# ---------- 분해 실행 (24h → target) ----------
def Run_MRC_gcm_to_15min(gcm_filepath, station_id, params, seed=None):
    """
    GCM 일자료(1D, wide) → 15분까지 분해
    - 순서: 24→8(b=3)→4→2→1(b=2)→0.5h(b=2)
    """
    import numpy as np, random, pandas as pd
    if seed is not None:
        random.seed(seed); np.random.seed(seed)

    # 24h 입력 (index=일자, 'prec')
    df_24h = import_gcm_wide(gcm_filepath, station_id)

    # 24 → 12
    GenP_12h = MRC_disaggregation_branch_2(
        df_24h, params["prob24_a"], params["prob24_b"], determ_cell(df_24h),
        params["reg24_a"], params["reg24_b"], params["split24"]
    )
    GenP_12h_cell = determ_cell(GenP_12h)


    GenP_6h = MRC_disaggregation_branch_2(
        GenP_12h, params["prob12_a"], params["prob12_b"], GenP_12h_cell,
        params["reg12_a"], params["reg12_b"], params["split12"]
    )
    GenP_6h_cell = determ_cell(GenP_6h)

    GenP_3h = MRC_disaggregation_branch_2(
        GenP_6h, params["prob6_a"], params["prob6_b"], GenP_6h_cell,
        params["reg6_a"], params["reg6_b"], params["split6"]
    )

    GenP_1h = MRC_disaggregation_branch_3(
        GenP_3h, params["prob3_a_cum"], params["prob3_b_cum"], params["split3"]
    )

    # 1h 인덱스
    n_hours = len(GenP_1h)

    start_day = pd.to_datetime(df_24h.index.min())
    if not isinstance(df_24h.index, pd.DatetimeIndex):
        # (폴백) 파일에서 직접 날짜 열로 시작일 계산
        _raw = pd.read_csv(gcm_filepath)
        cols = [c.lower() for c in _raw.columns]
        _raw.columns = cols
        mon = 'month' if 'month' in cols else ('mon' if 'mon' in cols else None)
        if mon is None or 'year' not in cols or 'day' not in cols:
            raise ValueError("GCM CSV에는 'year'와 'month/mon', 'day' 컬럼이 필요합니다.")
        start_day = pd.to_datetime(dict(year=_raw['year'], month=_raw[mon], day=_raw['day'])).min()
    start_day = start_day.normalize()
    idx_1h = pd.date_range(start=start_day, periods=n_hours, freq="1H")

    idx_1h = pd.date_range(start=start_day, periods=n_hours, freq="1H")
    GenP_1h = GenP_1h.copy()
    GenP_1h["datetime"] = idx_1h
    GenP_1h = GenP_1h.set_index("datetime")[["prec"]]

    # 1 → 0.5h (30분)
    GenP_1h_cell = determ_cell(GenP_1h)
    GenP_30m = MRC_disaggregation_branch_2(
        GenP_1h, params["prob1_a"], params["prob1_b"], GenP_1h_cell,
        params["reg1_a"], params["reg1_b"], params["split1"]
    )

    # 0.5 → 0.25h (15분)
    GenP_30m_cell = determ_cell(GenP_30m)
    GenP_15m = MRC_disaggregation_branch_2(
        GenP_30m, params["prob05_a"], params["prob05_b"], GenP_30m_cell,
        params["reg05_a"], params["reg05_b"], params["split05"]
    )

    # 15분 인덱스
    n_15m = len(GenP_15m)
    idx_15m = pd.date_range(start=idx_1h[0], periods=n_15m, freq="15min")
    GenP_15m = GenP_15m.copy()
    GenP_15m["datetime"] = idx_15m
    GenP_15m = GenP_15m.set_index("datetime")[["prec"]]

    return GenP_15m

def Run_MRC_gcm_to_1h(gcm_filepath, station_id, params, seed=None):
    """
    GCM 일자료(1D, wide) → 1시간까지 분해
    순서: 24→8(b=3)→4→2→1(b=2)
    """
    import numpy as np, random, pandas as pd
    if seed is not None:
        random.seed(seed); np.random.seed(seed)

    # 24h 입력
    df_24h = import_gcm_wide(gcm_filepath, station_id)

    GenP_12h = MRC_disaggregation_branch_2(
        df_24h, params["prob24_a"], params["prob24_b"], determ_cell(df_24h),
        params["reg24_a"], params["reg24_b"], params["split24"]
    )
    GenP_12h_cell = determ_cell(GenP_12h)

    GenP_6h = MRC_disaggregation_branch_2(
        GenP_12h, params["prob12_a"], params["prob12_b"], GenP_12h_cell,
        params["reg12_a"], params["reg12_b"], params["split12"]
    )
    GenP_6h_cell = determ_cell(GenP_6h)

    GenP_3h = MRC_disaggregation_branch_2(
        GenP_6h, params["prob6_a"], params["prob6_b"], GenP_6h_cell,
        params["reg6_a"], params["reg6_b"], params["split6"]
    )

    GenP_1h = MRC_disaggregation_branch_3(
        GenP_3h, params["prob3_a_cum"], params["prob3_b_cum"], params["split3"]
    )

    # 1시간 인덱스 부여
    n_hours = len(GenP_1h)
    start_day = pd.Timestamp(df_24h.index.min()).replace(hour=0, minute=0, second=0)
    idx_1h = pd.date_range(start=start_day, periods=n_hours, freq="1H")

    GenP_1h = GenP_1h.copy()
    GenP_1h["datetime"] = idx_1h
    GenP_1h = GenP_1h.set_index("datetime")[["prec"]]
    return GenP_1h

# ---------- 통합 Wrapper ----------
def fit_mrc_params(obs_filepath, station_id, obs_start, obs_end, train_resolution="15min"):
    """
    train_resolution: "15min" (기본) 또는 "1h"
    """
    if train_resolution.lower() in ["15", "15m", "15min", "0.25h"]:
        return Run_MRC_obs_15min(obs_filepath, station_id, obs_start, obs_end)
    elif train_resolution.lower() in ["1", "1h", "60min", "hour", "hourly"]:
        return Run_MRC_obs_1h(obs_filepath, station_id, obs_start, obs_end)
    else:
        raise ValueError("train_resolution은 '15min' 또는 '1h' 중 하나여야 합니다.")

def disaggregate_gcm_daily(gcm_filepath, station_id, params, target="15min", seed=None):
    """
    target: "15min" (기본) 또는 "1h"
    """
    if target.lower() in ["15", "15m", "15min", "0.25h"]:
        return Run_MRC_gcm_to_15min(gcm_filepath, station_id, params, seed=seed)
    elif target.lower() in ["1", "1h", "60min", "hour", "hourly"]:
        return Run_MRC_gcm_to_1h(gcm_filepath, station_id, params, seed=seed)
    else:
        raise ValueError("target은 '15min' 또는 '1h' 중 하나여야 합니다.")
