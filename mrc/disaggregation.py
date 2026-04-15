
import random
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

from .parameters import det_prob_2, determine_x

def MRC_disaggregation_branch_2(GenP_2nhr, prob_x_a, prob_x_b, GenP_2nhr_cell, reg_fit_a, reg_fit_b, split):
    """
    분기=2 MRC 분해. 고해상도 2배 길이의 시계열을 생성.
    입력:
      - GenP_2nhr: 저해상도(예: 2h) DataFrame(['prec'])
      - prob_x_a/b: 셀별 x 분포(고확률/저확률 세트)
      - GenP_2nhr_cell: 셀 분류(0~3)
      - reg_fit_a/b: x 샘플링용 누적분포 근사 회귀계수(셀별)
      - split: 고/저 확률 임계치
    반환: DataFrame(['prec'])
    """
    GenP_nhr = np.zeros(len(GenP_2nhr) * 2)
    num_list = [n for n in range(0, 4)]
    GenP_2nhr = np.array(GenP_2nhr)
    GenP_2nhr_cell = np.array(GenP_2nhr_cell)

    prob_a = list(map(lambda x: det_prob_2(prob_x_a, x), num_list))
    prob_a = pd.Series(prob_a)
    prob_b = list(map(lambda x: det_prob_2(prob_x_b, x), num_list))
    prob_b = pd.Series(prob_b)

    for NumP in range(len(GenP_2nhr)):
        value = float(GenP_2nhr[NumP])
        cell = GenP_2nhr_cell[NumP]
        if round(value, 2) == 0:
            GenP_nhr[2 * NumP] = 0
            GenP_nhr[2 * NumP + 1] = 0
        else:
            RanP = random.random()

            if value >= float(split):
                if RanP <= prob_a[cell][cell][0]:
                    GenP_nhr[2 * NumP] = 0
                    GenP_nhr[2 * NumP + 1] = value
                elif RanP > prob_a[cell][cell][0] and RanP <= (prob_a[cell][cell][0] + prob_a[cell][cell][1]):
                    GenP_nhr[2 * NumP] = value
                    GenP_nhr[2 * NumP + 1] = 0
                else:  # the case of P11
                    RanX = (RanP - (prob_a[cell][cell][0] + prob_a[cell][cell][1])) / prob_a[cell][cell][2]
                    x = determine_x(reg_fit_a[int(cell)], RanX)
                    if x < 0:
                        x = 0
                    GenP_nhr[2 * NumP] = x * value
                    GenP_nhr[2 * NumP + 1] = (1 - x) * value

            else:
                if RanP <= prob_b[cell][cell][0]:
                    GenP_nhr[2 * NumP] = 0
                    GenP_nhr[2 * NumP + 1] = value
                elif RanP > prob_b[cell][cell][0] and RanP <= (prob_b[cell][cell][0] + prob_b[cell][cell][1]):
                    GenP_nhr[2 * NumP] = value
                    GenP_nhr[2 * NumP + 1] = 0
                else:  # the case of P11
                    RanX = (RanP - (prob_b[cell][cell][0] + prob_b[cell][cell][1])) / prob_b[cell][cell][2]
                    x = determine_x(reg_fit_b[int(cell)], RanX)
                    if x < 0:
                        x = 0
                    GenP_nhr[2 * NumP] = x * value
                    GenP_nhr[2 * NumP + 1] = (1 - x) * value

    GenP_nhr = pd.DataFrame({'prec': GenP_nhr})
    return GenP_nhr


def MRC_disaggregation_branch_3(GenP_3nhr, prob_a, prob_b, split):
    """
    분기=3 MRC 분해. 고해상도 3배 길이의 시계열을 생성.
    prob_a/prob_b는 누적확률 테이블(a~g 패턴)에 대한 DataFrame(7x1) 형태.
    """
    GenP_nhr = np.zeros(len(GenP_3nhr) * 3)
    GenP_3nhr = np.array(GenP_3nhr)
    for NumP in range(len(GenP_3nhr)):
        value = float(GenP_3nhr[NumP])
        if round(value, 2) == 0:
            GenP_nhr[3 * NumP] = 0
            GenP_nhr[3 * NumP + 1] = 0
            GenP_nhr[3 * NumP + 2] = 0

        else:
            RanP = random.random()

            if value >= float(split):
                if RanP <= prob_a.iloc[0,0]:
                    GenP_nhr[3 * NumP] = 1 * value
                    GenP_nhr[3 * NumP + 1] = 0
                    GenP_nhr[3 * NumP + 2] = 0
                elif RanP <= prob_a.iloc[1,0]:
                    GenP_nhr[3 * NumP] = 0
                    GenP_nhr[3 * NumP + 1] = 1 * value
                    GenP_nhr[3 * NumP + 2] = 0
                elif RanP <= prob_a.iloc[2,0]:
                    GenP_nhr[3 * NumP] = 0
                    GenP_nhr[3 * NumP + 1] = 1 * value
                    GenP_nhr[3 * NumP + 2] = 0
                elif RanP <= prob_a.iloc[3,0]:
                    GenP_nhr[3 * NumP] = 0
                    GenP_nhr[3 * NumP + 1] = 0.5 * value
                    GenP_nhr[3 * NumP + 2] = 0.5 * value
                elif RanP <= prob_a.iloc[4,0]:
                    GenP_nhr[3 * NumP] = 0.5 * value
                    GenP_nhr[3 * NumP + 1] = 0
                    GenP_nhr[3 * NumP + 2] = 0.5 * value
                elif RanP <= prob_a.iloc[5,0]:
                    GenP_nhr[3 * NumP] = 0.5 * value
                    GenP_nhr[3 * NumP + 1] = 0.5 * value
                    GenP_nhr[3 * NumP + 2] = 0
                else:
                    GenP_nhr[3 * NumP] = 1/3 * value
                    GenP_nhr[3 * NumP + 1] = 1/3 * value
                    GenP_nhr[3 * NumP + 2] = 1/3 * value

            else:
                if RanP <= prob_b.iloc[0,0]:
                    GenP_nhr[3 * NumP] = 1 * value
                    GenP_nhr[3 * NumP + 1] = 0
                    GenP_nhr[3 * NumP + 2] = 0
                elif RanP <= prob_b.iloc[1,0]:
                    GenP_nhr[3 * NumP] = 0
                    GenP_nhr[3 * NumP + 1] = 1 * value
                    GenP_nhr[3 * NumP + 2] = 0
                elif RanP <= prob_b.iloc[2,0]:
                    GenP_nhr[3 * NumP] = 0
                    GenP_nhr[3 * NumP + 1] = 1 * value
                    GenP_nhr[3 * NumP + 2] = 0
                elif RanP <= prob_b.iloc[3,0]:
                    GenP_nhr[3 * NumP] = 0
                    GenP_nhr[3 * NumP + 1] = 0.5 * value
                    GenP_nhr[3 * NumP + 2] = 0.5 * value
                elif RanP <= prob_b.iloc[4,0]:
                    GenP_nhr[3 * NumP] = 0.5 * value
                    GenP_nhr[3 * NumP + 1] = 0
                    GenP_nhr[3 * NumP + 2] = 0.5 * value
                elif RanP <= prob_b.iloc[5,0]:
                    GenP_nhr[3 * NumP] = 0.5 * value
                    GenP_nhr[3 * NumP + 1] = 0.5 * value
                    GenP_nhr[3 * NumP + 2] = 0
                else:
                    GenP_nhr[3 * NumP] = 1/3 * value
                    GenP_nhr[3 * NumP + 1] = 1/3 * value
                    GenP_nhr[3 * NumP + 2] = 1/3 * value

    GenP_nhr = pd.DataFrame({'prec': GenP_nhr})
    return GenP_nhr
