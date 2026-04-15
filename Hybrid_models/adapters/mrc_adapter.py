from __future__ import annotations
from pathlib import Path
import importlib.util, sys
import pandas as pd

class MRCAdapter:
    def __init__(self, project_root: str):
        self.project_root = Path(project_root)
        spec = importlib.util.spec_from_file_location("mrc.running_mrc", str(self.project_root/"mrc"/"running_mrc.py"))
        mod = importlib.util.module_from_spec(spec); sys.modules[spec.name]=mod; spec.loader.exec_module(mod); self.mod=mod
        pspec = importlib.util.spec_from_file_location("mrc.parameters", str(self.project_root/"mrc"/"parameters.py"))
        pmod = importlib.util.module_from_spec(pspec); sys.modules[pspec.name]=pmod; pspec.loader.exec_module(pmod)
        self.determ_cell = getattr(self.mod, "determ_cell", getattr(pmod, "determ_cell"))
        dspec = importlib.util.spec_from_file_location("mrc.disaggregation", str(self.project_root/"mrc"/"disaggregation.py"))
        dmod = importlib.util.module_from_spec(dspec); sys.modules[dspec.name]=dmod; dspec.loader.exec_module(dmod)
        self.MRC_disaggregation_branch_2 = getattr(dmod, "MRC_disaggregation_branch_2")

    def calibrate_from_obs15(self, obs_csv: str, station: int, obs_start=None, obs_end=None):
        if obs_start is None or obs_end is None:
            df = pd.read_csv(obs_csv, low_memory=False); cols=[c.strip().lower() for c in df.columns]; df.columns=cols
            if "datetime" in cols: dt = pd.to_datetime(df["datetime"], errors="coerce")
            elif {"year","month","day","hour","minute"}.issubset(cols): dt = pd.to_datetime(dict(year=df["year"], month=df["month"], day=df["day"], hour=df["hour"], minute=df["minute"]), errors="coerce")
            elif {"year","month","day","hh","mm"}.issubset(cols): dt = pd.to_datetime(dict(year=df["year"], month=df["month"], day=df["day"], hour=df["hh"], minute=df["mm"]), errors="coerce")
            else: dt = pd.to_datetime(df.iloc[:,0], errors="coerce")
            if dt.isna().all(): raise ValueError("관측 CSV에서 datetime을 해석할 수 없습니다.")
            obs_start=int(pd.Timestamp(dt.min()).year); obs_end=int(pd.Timestamp(dt.max()).year)
        return self.mod.Run_MRC_obs_15min(obs_csv, station, obs_start, obs_end)

    def hourly_to_15min(self, hourly: pd.DataFrame, params):
        if "prec" not in hourly.columns: hourly = hourly.rename(columns={hourly.columns[0]: "prec"})
        H = hourly.copy()
        if not isinstance(H.index, pd.DatetimeIndex): H.index = pd.to_datetime(H.index, errors="coerce")
        if H.index.isna().any(): raise ValueError("Hourly index contains NaT.")
        H_cell = self.determ_cell(H)
        GenP_30m = self.MRC_disaggregation_branch_2(H, params["prob1_a"], params["prob1_b"], H_cell, params["reg1_a"], params["reg1_b"], params["split1"])
        _30m_cell = self.determ_cell(GenP_30m)
        GenP_15m = self.MRC_disaggregation_branch_2(GenP_30m, params["prob05_a"], params["prob05_b"], _30m_cell, params["reg05_a"], params["reg05_b"], params["split05"])
        # Build 15-min index safely (no numpy values)
        n_hour=len(H.index); exp_len=4*n_hour; got_len=len(GenP_15m); use_len=min(exp_len, got_len)
        idx_list=[]; need=(use_len+3)//4
        for t in H.index[:need]: idx_list.append(pd.date_range(t, periods=4, freq="15min"))
        if not idx_list: raise ValueError("Empty hourly index.")
        idx15=idx_list[0]
        for b in idx_list[1:]: idx15=idx15.append(b)
        idx15=idx15[:use_len]
        GenP_15m=GenP_15m.copy().iloc[:use_len]; GenP_15m.index=idx15; GenP_15m.index.name="datetime"
        return GenP_15m[["prec"]]
