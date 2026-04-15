
import pandas as pd
from datetime import datetime

def Non_MRC_all(start, end, gcm_df, column_name='observed'):
    """
    일자료를 그대로 기간 필터링하여 반환 (비-MRC 경로).
    gcm_df: DataFrame(['prec'] 또는 단일 열) 또는 Series
    start, end: YYYY-MM-DD 형태 문자열(또는 YYYY 로직 확장)
    """
    if isinstance(gcm_df, pd.Series):
        s = gcm_df.copy()
    else:
        # 첫 번째 열을 강수로 간주
        s = gcm_df.iloc[:,0].copy()
    s = s.astype(float)
    # 연/월/일 해석
    if len(start) == 4:
        start = f"{start}-01-01"
    if len(end) == 4:
        end = f"{end}-12-31"

    # 전체 일격자 인덱스 구성
    _24hr_index = pd.date_range(start, end, freq='1D')
    out = pd.DataFrame({'prec': 0.0}, index=_24hr_index)
    # 원본 시리즈 인덱스가 날짜형이면 그대로 맞춰서 대입
    if isinstance(s.index, pd.DatetimeIndex):
        s = s.reindex(_24hr_index).fillna(0.0)
        out['prec'] = s.values
    else:
        out['prec'] = s.values[:len(out)]
    out.index.name = 'datetime'
    out.columns = [column_name]
    return out
