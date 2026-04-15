
import datetime
import pandas as pd
import numpy as np

def as_float(x):
    """Series/ndarray/리스트/스칼라를 안전하게 float 스칼라로 변환."""
    # Series: 첫 원소(가능하면 첫 non-NA)만 사용
    if isinstance(x, pd.Series):
        if x.empty:
            return np.nan
        # 가능하면 첫 non-NA, 아니면 첫 원소
        if x.notna().any():
            return float(x.dropna().iloc[0])
        return float(x.iloc[0])
    # ndarray/리스트/튜플: 첫 원소만 사용
    if isinstance(x, (np.ndarray, list, tuple)):
        if len(x) == 0:
            return np.nan
        return float(np.asarray(x).ravel()[0])
    # 그 외 스칼라
    return float(x)

# 각 CELL의 x 별 확률 값 계산 (branching number = 2)
def calculating_probability_2(data_1nhr, data_2nhr, n):
    split = data_2nhr.quantile(0.99)

    mask_a = data_2nhr['prec'] >= as_float(split)
    mask_b = (data_2nhr['prec'] < as_float(split)) & (data_2nhr['prec'] > 0)
    df_2nhr_cell_a = data_2nhr[mask_a]
    df_2nhr_cell_b = data_2nhr[mask_b]

    # a 세트
    index_a = df_2nhr_cell_a.index.copy()
    if index_a[0] + datetime.timedelta(minutes=-60*n*2) < data_2nhr.index[0]:
        index_a = index_a[1:]
        df_2nhr_cell_a = df_2nhr_cell_a.iloc[1:]
    if index_a[-1] + datetime.timedelta(minutes=+60*n*2) > data_2nhr.index[-1]:
        index_a = index_a[:-1]
        df_2nhr_cell_a = df_2nhr_cell_a.iloc[:-1]

    df_1nhr_cell_a = data_1nhr.loc[index_a + datetime.timedelta(minutes=-60*n)]
    df_2nhr_cell_pre_a = data_2nhr.loc[index_a + datetime.timedelta(minutes=-60*n*2)]
    df_2nhr_cell_pro_a = data_2nhr.loc[index_a + datetime.timedelta(minutes=+60*n*2)]

    func_1_a = df_2nhr_cell_pre_a['prec'].values.round(2)
    func_2_a = df_2nhr_cell_pro_a['prec'].values.round(2)

    cell_a = np.empty((df_2nhr_cell_a['prec'].size, ), dtype=int)

    cell_a[(func_1_a == 0) & (func_2_a != 0)] = 0
    cell_a[(func_1_a != 0) & (func_2_a != 0)] = 1  # enclosed
    cell_a[(func_1_a != 0) & (func_2_a == 0)] = 2  # ending
    cell_a[(func_1_a == 0) & (func_2_a == 0)] = 3  # isolated

    # cell 종류별 분포 확인
    prob_x_a = (df_1nhr_cell_a['prec'].values / df_2nhr_cell_a['prec'].values).round(6)

    _df_a = pd.DataFrame({'cell': cell_a, 'prob_x': prob_x_a})
    df_prob_x_a = _df_a.groupby(['cell'])['prob_x'].value_counts()

    # b 세트
    index_b = df_2nhr_cell_b.index.copy()
    if index_b[0] + datetime.timedelta(minutes=-60*n*2) < data_2nhr.index[0]:
        index_b = index_b[1:]
        df_2nhr_cell_b = df_2nhr_cell_b.iloc[1:]
    if index_b[-1] + datetime.timedelta(minutes=+60*n*2) > data_2nhr.index[-1]:
        index_b = index_b[:-1]
        df_2nhr_cell_b = df_2nhr_cell_b.iloc[:-1]

    df_1nhr_cell_b = data_1nhr.loc[index_b + datetime.timedelta(minutes=-60*n)]
    df_2nhr_cell_pre_b = data_2nhr.loc[index_b + datetime.timedelta(minutes=-60*n*2)]
    df_2nhr_cell_pro_b = data_2nhr.loc[index_b + datetime.timedelta(minutes=+60*n*2)]

    func_1_b = df_2nhr_cell_pre_b['prec'].values.round(2)
    func_2_b = df_2nhr_cell_pro_b['prec'].values.round(2)

    cell_b = np.empty((df_2nhr_cell_b['prec'].size, ), dtype=int)

    cell_b[(func_1_b == 0) & (func_2_b != 0)] = 0
    cell_b[(func_1_b != 0) & (func_2_b != 0)] = 1  # enclosed
    cell_b[(func_1_b != 0) & (func_2_b == 0)] = 2  # ending
    cell_b[(func_1_b == 0) & (func_2_b == 0)] = 3  # isolated

    # cell 종류별 분포 확인
    prob_x_b = (df_1nhr_cell_b['prec'].values / df_2nhr_cell_b['prec'].values).round(6)

    _df_b = pd.DataFrame({'cell': cell_b, 'prob_x': prob_x_b})
    df_prob_x_b = _df_b.groupby(['cell'])['prob_x'].value_counts()

    return (
        df_2nhr_cell_a.assign(cell=cell_a),
        df_prob_x_a,
        df_2nhr_cell_b.assign(cell=cell_b),
        df_prob_x_b,
        split
    )

# === 분기=2 (minutes 기반) 일반화 버전 ===
def calculating_probability_2_minutes(data_low, data_high, base_minutes):
    """
    data_low  : 더 짧은 간격(예: 30분) 시계열 DataFrame(['prec'])
    data_high : 두 배 간격(예: 1시간) 시계열 DataFrame(['prec'])
    base_minutes: data_low의 간격 (예: 30, 60, 120, 240 ...)
    반환: (df_high_cell_a, df_prob_x_a, df_high_cell_b, df_prob_x_b, split)
    """
    import pandas as pd, numpy as np
    from datetime import timedelta

    split = data_high.quantile(0.99)

    mask_a = data_high['prec'] >= as_float(split)
    mask_b = (data_high['prec'] < as_float(split)) & (data_high['prec'] > 0)
    df_high_a = data_high[mask_a].copy()
    df_high_b = data_high[mask_b].copy()

    off1 = int(base_minutes)
    off2 = int(base_minutes * 2)

    # ----- a 세트 -----
    index_a = df_high_a.index.copy()
    if len(index_a) > 0:
        if index_a[0] + timedelta(minutes=-off2) < data_high.index[0]:
            index_a = index_a[1:]
            df_high_a = df_high_a.iloc[1:]
        if len(index_a) > 0 and index_a[-1] + timedelta(minutes=+off2) > data_high.index[-1]:
            index_a = index_a[:-1]
            df_high_a = df_high_a.iloc[:-1]

    df_low_a      = data_low.loc[index_a + timedelta(minutes=-off1)]
    df_high_pre_a = data_high.loc[index_a + timedelta(minutes=-off2)]
    df_high_pro_a = data_high.loc[index_a + timedelta(minutes=+off2)]

    func_1_a = df_high_pre_a['prec'].values.round(2)
    func_2_a = df_high_pro_a['prec'].values.round(2)
    cell_a = np.empty((df_high_a['prec'].size,), dtype=int)

    cell_a[(func_1_a == 0) & (func_2_a != 0)] = 0
    cell_a[(func_1_a != 0) & (func_2_a != 0)] = 1
    cell_a[(func_1_a != 0) & (func_2_a == 0)] = 2
    cell_a[(func_1_a == 0) & (func_2_a == 0)] = 3

    prob_x_a = (df_low_a['prec'].values / df_high_a['prec'].values).round(6)
    _df_a = pd.DataFrame({'cell': cell_a, 'prob_x': prob_x_a})
    df_prob_x_a = _df_a.groupby(['cell'])['prob_x'].value_counts()

    # ----- b 세트 -----
    index_b = df_high_b.index.copy()
    if len(index_b) > 0:
        if index_b[0] + timedelta(minutes=-off2) < data_high.index[0]:
            index_b = index_b[1:]
            df_high_b = df_high_b.iloc[1:]
        if len(index_b) > 0 and index_b[-1] + timedelta(minutes=+off2) > data_high.index[-1]:
            index_b = index_b[:-1]
            df_high_b = df_high_b.iloc[:-1]

    df_low_b      = data_low.loc[index_b + timedelta(minutes=-off1)]
    df_high_pre_b = data_high.loc[index_b + timedelta(minutes=-off2)]
    df_high_pro_b = data_high.loc[index_b + timedelta(minutes=+off2)]

    func_1_b = df_high_pre_b['prec'].values.round(2)
    func_2_b = df_high_pro_b['prec'].values.round(2)
    cell_b = np.empty((df_high_b['prec'].size,), dtype=int)

    cell_b[(func_1_b == 0) & (func_2_b != 0)] = 0
    cell_b[(func_1_b != 0) & (func_2_b != 0)] = 1
    cell_b[(func_1_b != 0) & (func_2_b == 0)] = 2
    cell_b[(func_1_b == 0) & (func_2_b == 0)] = 3

    prob_x_b = (df_low_b['prec'].values / df_high_b['prec'].values).round(6)
    _df_b = pd.DataFrame({'cell': cell_b, 'prob_x': prob_x_b})
    df_prob_x_b = _df_b.groupby(['cell'])['prob_x'].value_counts()

    return (
        df_high_a.assign(cell=cell_a),
        df_prob_x_a,
        df_high_b.assign(cell=cell_b),
        df_prob_x_b,
        split
    )

# 각 CELL의 x 별 확률 값 계산 (branching number = 3)
def calculating_probability_3(data_1nhr, data_3nhr, n):
    split = data_3nhr.quantile(0.999)

    mask_a = data_3nhr['prec'] >= as_float(split)
    mask_b = (data_3nhr['prec'] < as_float(split)) & (data_3nhr['prec'] > 0)
    df_3nhr_cell_a = data_3nhr[mask_a]
    df_3nhr_cell_b = data_3nhr[mask_b]

    # a 세트
    data_1nhr_1_a = data_1nhr.loc[df_3nhr_cell_a.index + datetime.timedelta(minutes=-60*n*2)]
    data_1nhr_2_a = data_1nhr.loc[df_3nhr_cell_a.index + datetime.timedelta(minutes=-60*n*1)]
    data_1nhr_3_a = data_1nhr.loc[df_3nhr_cell_a.index + datetime.timedelta(minutes=-60*n*0)]

    vol1_a = data_1nhr_1_a['prec'].round(2).apply(lambda x: '0' if x == 0 else '1')
    vol2_a = data_1nhr_2_a['prec'].round(2).apply(lambda x: '0' if x == 0 else '1')
    vol3_a = data_1nhr_3_a['prec'].round(2).apply(lambda x: '0' if x == 0 else '1')

    vol_a = []
    for i in range(len(df_3nhr_cell_a)):
        vol_a.append(vol1_a[i]+vol2_a[i]+vol3_a[i])
    vol_a = pd.DataFrame(vol_a).replace(
        ['100', '010', '001', '011', '101', '110', '111'],
        ['a', 'b', 'c', 'd', 'e', 'f', 'g']
    ).values.flatten()

    df_3nhr_cell_a = df_3nhr_cell_a.assign(vol=vol_a)
    df_prob_a = df_3nhr_cell_a.groupby(['vol']).count()/len(df_3nhr_cell_a)

    for i in ['a', 'b', 'c', 'd', 'e', 'f', 'g']:
        if i not in df_prob_a.index:
            df_prob_a.loc[i] = 0
    df_prob_a = df_prob_a.sort_index()
    df_prob_cum_a = df_prob_a.cumsum()

    # b 세트
    data_1nhr_1_b = data_1nhr.loc[df_3nhr_cell_b.index + datetime.timedelta(minutes=-60*n*2)]
    data_1nhr_2_b = data_1nhr.loc[df_3nhr_cell_b.index + datetime.timedelta(minutes=-60*n*1)]
    data_1nhr_3_b = data_1nhr.loc[df_3nhr_cell_b.index + datetime.timedelta(minutes=-60*n*0)]

    vol1_b = data_1nhr_1_b['prec'].round(2).apply(lambda x: '0' if x == 0 else '1')
    vol2_b = data_1nhr_2_b['prec'].round(2).apply(lambda x: '0' if x == 0 else '1')
    vol3_b = data_1nhr_3_b['prec'].round(2).apply(lambda x: '0' if x == 0 else '1')

    vol_b = []
    for i in range(len(df_3nhr_cell_b)):
        vol_b.append(vol1_b[i]+vol2_b[i]+vol3_b[i])
    vol_b = pd.DataFrame(vol_b).replace(
        ['100', '010', '001', '011', '101', '110', '111'],
        ['a', 'b', 'c', 'd', 'e', 'f', 'g']
    ).values.flatten()

    df_3nhr_cell_b = df_3nhr_cell_b.assign(vol=vol_b)
    df_prob_b = df_3nhr_cell_b.groupby(['vol']).count()/len(df_3nhr_cell_b)

    for i in ['a', 'b', 'c', 'd', 'e', 'f', 'g']:
        if i not in df_prob_b.index:
            df_prob_b.loc[i] = 0
    df_prob_b = df_prob_b.sort_index()
    df_prob_cum_b = df_prob_b.cumsum()

    return df_3nhr_cell_a, df_prob_cum_a, df_3nhr_cell_b, df_prob_cum_b, split

# CELL 종류 결정
def determ_cell(data_bnhr):
    _bnhr_cell = []
    data_bnhr.reset_index(drop=True, inplace=True)
    data_bnhr = round(data_bnhr, 2)
    data_bnhr_pre = data_bnhr.shift(1)
    data_bnhr_pro = data_bnhr.shift(-1)

    _bnhr_cell = pd.concat([data_bnhr['prec'], data_bnhr_pre['prec'],
                            data_bnhr_pro['prec']],
                           axis=1, ignore_index=True)
    func_1 = _bnhr_cell[1]
    func_2 = _bnhr_cell[2]
    func_3 = _bnhr_cell[0]

    _bnhr_cell['cell'] = 9999

    # starting
    _bnhr_cell.loc[(func_1 == 0) & (func_2 != 0) & (func_3 != 0), ['cell']] = 0
    # enclosed
    _bnhr_cell.loc[(func_1 != 0) & (func_2 != 0) & (func_3 != 0), ['cell']] = 1
    # ending
    _bnhr_cell.loc[(func_1 != 0) & (func_2 == 0) & (func_3 != 0), ['cell']] = 2
    # isolated
    _bnhr_cell.loc[(func_1 == 0) & (func_2 == 0) & (func_3 != 0), ['cell']] = 3
    return _bnhr_cell['cell']

# x 종류별 분포 정리
def det_prob_2(prob_x, loc):
    # x 분포 확률 분포 그리기
    _prob_X = pd.DataFrame(index=range(3))
    prob_X = pd.DataFrame(prob_x[loc]/sum(prob_x[loc]))

    if 0 not in prob_X.index:
        prob_X.loc[0] = 0
    if 1 not in prob_X.index:
        prob_X.loc[1] = 0

    _prob_X.loc[0, loc] = float(prob_X.loc[1])
    _prob_X.loc[1, loc] = float(prob_X.loc[0])
    _prob_X.loc[2, loc] = 1 - float(prob_X.loc[0]) - float(prob_X.loc[1])
    return _prob_X

# 난수에 대한 x 값 결정
def determine_x_trend(prob_x, loc):
    if 0.0 in prob_x[loc].index:
        aa = prob_x[loc].drop(0)
    else:
        aa = prob_x[loc]
    if 1.0 in aa.index:
        bb = aa.drop(1)
    else:
        bb = aa
    dis_x = bb/sum(bb)
    dis_x = dis_x.sort_index().cumsum()
    x = dis_x.values
    y = dis_x.index
    fit = np.polyfit(x, y, 5)
    return fit

def determine_x_dis(prob_x):
    fit0 = determine_x_trend(prob_x, 0)
    fit1 = determine_x_trend(prob_x, 1)
    fit2 = determine_x_trend(prob_x, 2)
    fit3 = determine_x_trend(prob_x, 3)
    return fit0, fit1, fit2, fit3

def determine_x(fit, xp):
    x = [xp**n for n in range(6, 0, -1)]
    y = np.multiply(x, fit)
    return sum(y)
