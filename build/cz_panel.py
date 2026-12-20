"""Builds data/firms_public/cz_firmyear.parquet, the firm-year ratios of Compustat items used by the paper, from the firm-level
signals of Chen and Zimmermann's Open Source Asset Pricing (release 2026.10): Predictors.parquet (AdExp, SP, GP, AM, OperProfRD,
OPLeverage, Herf, HerfAsset) and Placebos.parquet (PM, sgr, rd_sale), by CRSP permno and month.
Usage, from the root of the package:
    python -I build/cz_panel.py <Predictors.parquet> <Placebos.parquet> data/firms_public/cz_firmyear.parquet
The December snapshot of year Y holds the latest annual accounts available (6-month lag): data year = Y-1. On release 2026.10
this reproduces the file used in the paper exactly (466,057 firm-years)."""
import os, sys
import numpy as np, pandas as pd

pred, plac, out = sys.argv[1:4]
a = pd.read_parquet(pred, columns=["permno", "yyyymm", "AdExp", "SP", "GP", "AM", "OperProfRD", "OPLeverage", "Herf", "HerfAsset"])
b = pd.read_parquet(plac, columns=["permno", "yyyymm", "PM", "sgr", "rd_sale"])
x = a[a.yyyymm % 100 == 12].merge(b[b.yyyymm % 100 == 12], on=["permno", "yyyymm"], how="left")
x = x[(x.yyyymm % 100 == 12) & (x.yyyymm <= 202612)].copy()
x["year"] = x.yyyymm // 100 - 1
x = x.replace([np.inf, -np.inf], np.nan)
x["adv"] = x.AdExp / x.SP                          # xad / sale
x["gm"] = x.GP * x.AM / x.SP                       # (sale - cogs) / sale
x["cogs_s"] = 1 - x.gm
x["sga"] = x.OPLeverage * x.AM / x.SP - x.cogs_s   # xsga / sale (xsga = 0 if missing)
x["opm"] = x.OperProfRD * x.AM / x.SP              # (revt - cogs - xsga + xrd) / sale
x["sga_xrd"] = x.gm - x.opm                        # (xsga - xrd) / sale
x["pm"] = x.PM                                     # ni / revt
x.loc[(x.SP <= 0), ["adv", "gm", "sga", "opm", "sga_xrd"]] = np.nan
x = x[["permno", "year", "adv", "gm", "sga", "opm", "sga_xrd", "pm", "Herf", "HerfAsset", "sgr", "rd_sale"]]
# trims: drop impossible ratios
x.loc[~x.gm.between(-1, 1), ["gm", "sga", "opm", "sga_xrd"]] = np.nan
x.loc[~x.adv.between(0, 0.6), "adv"] = np.nan
x.loc[~x.sga.between(0, 2), "sga"] = np.nan
x.loc[~x.sga_xrd.between(0, 2), "sga_xrd"] = np.nan
x.loc[~x.opm.between(-2, 1), "opm"] = np.nan
x.loc[~x.pm.between(-2, 1), "pm"] = np.nan
os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
x.to_parquet(out)
print(x.shape)
