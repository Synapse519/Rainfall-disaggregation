
import pandas as pd
import glob

def import_obs(obs_filepath, station_id, obs_start, obs_end):
    data_obs = pd.read_csv(obs_filepath)
    data_obs = data_obs.set_index('datetime')
    data_obs.index = pd.to_datetime(data_obs.index)

    data_1hr = data_obs[[str(station_id)]]
    data_1hr.columns = ['prec']
    data_1hr = data_1hr[(data_1hr.index.year >= obs_start) & (data_1hr.index.year <= obs_end)]
    return data_1hr

def import_gcm(filepath):
    df_24hr = pd.read_csv(filepath, usecols=['prcp'])
    df_24hr.columns = ['prec']

    df_date = pd.read_csv(filepath, usecols=['year', 'mon', 'day'])
    df_date['hrly_date'] = df_date['year'].map(str) + '-' + df_date['mon'].map(str) + '-' + df_date['day'].map(str)
    return df_24hr

def merging(station_id):
    _dfs = []
    for name in glob.glob('./기상관측 원자료/*/SURFACE_ASOS_' + str(station_id) + '_HR_[1-2][0-9][0-9][0-9]*.csv'):
        _df = pd.read_csv(name, encoding='cp949', parse_dates=['일시'], usecols=['일시', '강수량(mm)'])
        _df.columns = ['datetime', 'prec']
        _dfs.append(_df)
    df = pd.concat(_dfs, ignore_index=True)

    # 30분 단위 강수량 제거
    _masks = df['datetime'].dt.minute != 0
    assert df[_masks]['prec'].sum() == 0, 'Data is NOT EMPTY'
    df = df[~_masks]

    # 1990년 이하 강수량 제거
    _masks1 = df['datetime'].dt.year < 1990
    df = df[~_masks1]

    # 결측 강수 제거
    _data_1hr = df.fillna(0)

    _1hr_index = pd.date_range(df['datetime'].min(), df['datetime'].max(), freq='60Min')

    _data_1hr = _data_1hr.set_index(['datetime'])
    _data_1hr = _data_1hr.reindex(_1hr_index, fill_value=0)

    data_1hr = _data_1hr.sort_index(ascending=True)
    return data_1hr

def making_block(raw_data, offset):
    _raw_data = raw_data.rolling(window=offset).sum()
    _masks = _raw_data.index.to_series().apply(lambda x: x.hour % offset == 0)
    data_offset_hr = _raw_data[_masks]
    data_offset_hr = data_offset_hr.fillna(0)

    data_offset_hr[data_offset_hr < 0] = 0
    data_offset_hr = round(data_offset_hr, 10)

    return data_offset_hr

# === 15분 관측 로더 (wide 포맷: datetime + 여러 지점열) ===
def import_obs_15min(obs_filepath, station_id, obs_start, obs_end):
    import pandas as pd
    df = pd.read_csv(obs_filepath, low_memory=False)
    df = df.set_index('datetime')
    df.index = pd.to_datetime(df.index)

    sid = str(station_id)
    s = df[sid].astype(float)

    # 기간 필터
    s = s[(s.index.year >= obs_start) & (s.index.year <= obs_end)]

    # ★ 자정 기준 15분 격자 생성 (그리드 ‘앵커’ 고정)
    start_dt = s.index.min().floor('D')
    end_dt   = s.index.max().ceil('D') - pd.Timedelta(minutes=15)
    full_idx = pd.date_range(start_dt, end_dt, freq='15min')

    s = s.reindex(full_idx).fillna(0.0)
    s[s < 0] = 0.0
    return s.to_frame('prec')

# === 범용 블록합: base_minutes(예: 30, 60) 단위로 k개 윈도우 합 ===
def making_block_from_base(raw_data, base_minutes, k):
    """
    raw_data: DataFrame(index=datetime, col=['prec']) with base frequency
    base_minutes: 30 또는 60 등 기반 간격(분)
    k: 합칠 블록 개수 (예: 30분→1시간이면 k=2, 30분→24시간이면 k=48)
    """
    import numpy as np
    import pandas as pd

    r = raw_data.rolling(window=k, min_periods=k).sum()
    # 자정 기준 누적 분(minute_of_day) 기준으로 k*base_minutes의 배수에서만 샘플링
    ser = r.index.to_series()
    minute_of_day = ser.dt.hour * 60 + ser.dt.minute
    mask = (minute_of_day % int(k * base_minutes) == 0)

    out = r[mask].copy().fillna(0.0)
    out[out < 0] = 0.0
    return out.round(10)

# === GCM 일자료 로더 (wide 포맷: year, month/mon, day + 여러 지점열) ===
def import_gcm_wide(filepath, station_id):
    import pandas as pd
    df = pd.read_csv(filepath)
    df.columns = [c.lower() for c in df.columns]
    mon = 'month' if 'month' in df.columns else ('mon' if 'mon' in df.columns else None)
    dates = pd.to_datetime(dict(year=df['year'], month=df[mon], day=df['day']))
    s = pd.Series(df[str(station_id)].astype(float).values, index=dates).sort_index()
    full_idx = pd.date_range(s.index.min(), s.index.max(), freq='1D')
    s = s.reindex(full_idx).fillna(0.0)
    return s.to_frame('prec')  # ← DatetimeIndex 유지


# === 1시간 관측 로더 (wide 포맷: datetime + 여러 지점열) ===
def import_obs_hourly_wide(obs_filepath, station_id, obs_start, obs_end):
    import pandas as pd
    df = pd.read_csv(obs_filepath, low_memory=False)
    # 표준화
    lower = {c: c.lower() for c in df.columns}
    df = df.rename(columns=lower)
    if "datetime" not in df.columns:
        raise ValueError("관측 1시간 CSV에 'datetime' 컬럼이 필요합니다.")
    sid = str(station_id)
    if sid not in df.columns:
        raise ValueError(f"'{sid}' 열이 없습니다. 실제 열 예시: {list(df.columns)[:10]}")

    df["datetime"] = pd.to_datetime(df["datetime"])
    s = pd.Series(df[sid].astype(float).values, index=df["datetime"]).sort_index()

    # 기간 필터 + 1H 격자 보정
    s = s[(s.index.year >= obs_start) & (s.index.year <= obs_end)]
    full_idx = pd.date_range(s.index.min(), s.index.max(), freq="1H")
    s = s.reindex(full_idx).fillna(0.0)
    s[s < 0] = 0.0
    return s.to_frame("prec")
