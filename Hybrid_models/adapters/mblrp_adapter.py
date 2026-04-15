from __future__ import annotations
import importlib.util, sys
from pathlib import Path
import pandas as pd

class MBLRPAdapter:
    def __init__(self, pipeline_py: str):
        self.pipeline_py=str(pipeline_py); self.mod=self._import_module(self.pipeline_py)
    @staticmethod
    def _import_module(py_path: str):
        spec=importlib.util.spec_from_file_location("mblrp_mod", py_path)
        mod=importlib.util.module_from_spec(spec); sys.modules[spec.name]=mod; sys.modules.setdefault("mblrp_pipeline", mod)
        spec.loader.exec_module(mod)  # type: ignore
        return mod
    def load_obs_15min(self, obs_csv: str, station: int, dt_min: int = 15) -> pd.Series:
        return self.mod.load_obs_15min(obs_csv, station, dt_min=dt_min)
    def load_daily_wide(self, path: str, station: int) -> pd.Series:
        return self.mod.load_daily_wide(path, station)
    def calibrate_params_for_station(self, station: int, s15: pd.Series, logger=None):
        if logger is None:
            import logging; logging.basicConfig(level=logging.INFO); logger=logging.getLogger(f"MBLRP_{station}")
        res=self.mod.calibrate_params_for_station(station, s15, logger)
        if isinstance(res, tuple): res=res[0]
        if not isinstance(res, dict): raise TypeError(f"Expected dict for params_by_month, got {type(res)}")
        norm={}
        for k,v in res.items():
            try: mk=int(k)
            except Exception: mk=k
            if isinstance(v, tuple): v=v[0]
            if hasattr(v, "to_dict"): v=v.to_dict()
            if not isinstance(v, dict): raise TypeError(f"Month {k}: expected dict, got {type(v)}")
            norm[mk]={kk: float(vv) for kk,vv in v.items()}
        return norm
    def save_params_yaml(self, params_by_month, station: int | str, out_dir: Path) -> Path:
        return self.mod.save_params_yaml(params_by_month, station, out_dir)
    def disaggregate_daily_series(self, daily: pd.Series, params_by_month, dt_min: int = 15, seed: int = 2025) -> pd.Series:
        return self.mod.disaggregate_daily_series(daily, params_by_month, dt_min=dt_min, seed=seed)
    @staticmethod
    def to_hourly_from_15min(r15: pd.Series) -> pd.Series:
        return r15.resample("1h").sum(min_count=1).fillna(0.0)
