
# Hybrid Disaggregation: Daily -> (MBLRP) -> Hourly -> (MRC) -> 15-min + R-factor

This project chains MBLRP (Randomized Bartlett-Lewis) and MRC (Multiplicative Random Cascade)
for a hybrid temporal disaggregation workflow:

1. Calibrate MBLRP and MRC from 15-min observations (`data/obs/*.csv`).
2. Daily -> 15-min with MBLRP, then sum to 1-hour to obtain the hourly series.
3. 1-hour -> 15-min with MRC using parameters estimated from 15-min observations.
4. Compute R-factor (EI30) from final 15-min series (same method as your existing `r_calc_mc.py`).

Why this setup?
It allows MBLRP to generate realistic daily-to-intraday storm structures (captured at the hourly scale),
and then lets MRC control the within-hour sub-hourly distribution at 15-min resolution.

## Layout

```
Hybrid_MBLRP_MRC/
  hybrid_mc_r_driver.py     # Main Monte Carlo pipeline (hybrid)
  Hybrid_config.json        # Configuration (edit this)
  adapters/
    __init__.py
    mblrp_adapter.py        # Uses functions from your mblrp_batch_pipeline.py
    mrc_adapter.py          # Uses functions from mrc/ (hour->30m->15m)
  outputs/                  # 15-min results (per run) are written here
  r_outputs/                # R-factor tables per run + merged
```

## Quick start

1) Put this folder next to your original project root (so the path
   `../Rainfall_disaggregation` is valid). If not, update `Hybrid_config.json`.

2) Edit `Hybrid_config.json` minimally:
- `project_root`: path to your original code (where mblrp_batch_pipeline.py, mblrp_mc_r_driver.py, mrc/, r_calc_mc.py live).
- `obs_15min_csv`: path to your observation CSV (15-min).
- `daily_inputs_glob`: glob of daily rainfall CSVs to disaggregate (e.g., `data/mrc/*.csv`).

3) Run:

```bash
python hybrid_mc_r_driver.py --config Hybrid_config.json
```

Outputs:
- Hourly (MBLRP) intermediates: `outputs/hybrid/hourly/`
- Final 15-min (after MRC): `outputs/hybrid/15min/`
- R-factor per run & merged: `r_outputs/hybrid/`

Notes:
- The code dynamically imports your existing modules. No edits are required in your originals.
- If you already have MBLRP parameters, you can set `calibrate_mblrp=false` and point `mblrp_params_yaml` to a saved YAML.
- Likewise, `calibrate_mrc=false` allows re-using a saved JSON parameter set for MRC.
- Monte Carlo is controlled via `n_runs` and `seed_base`.
