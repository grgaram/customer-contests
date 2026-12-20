"""Listed firms over 1963-2025 from public Compustat-based ratios, and two shocks to the contest.

Ratios come from the open-source asset-pricing signals of Chen and Zimmermann (2022), release 2026.10
(Hugging Face, OpenSourceAP/CrossSection, Predictors and Placebos files). In the December snapshot of
year Y the signals hold the latest annual accounts (data year Y-1). They are ratios of Compustat items
to the same monthly market value, so that
    advertising / sales = AdExp / SP,      gross margin = GP * AM / SP,
    SG&A / sales = OPLeverage * AM / SP - (1 - gross margin),
    operating margin before R&D = OperProfRD * AM / SP,      net margin = PM.
There are no sales levels and no industry codes; industries are groups of firms with the same 3-digit-SIC
Herfindahl index in a year, linked across years by common members. Built by data/scripts_round14
(cz_check.py, cz_panel.py, cz_industry.py).
"""
import os
import json
import numpy as np
import pandas as pd
from jmp_tax import fe_reg, ols

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")


def winsor(s, p=0.01):
    lo, hi = s.quantile(p), s.quantile(1 - p)
    return s.clip(lo, hi)


def panel() -> pd.DataFrame:
    x = pd.read_parquet(os.path.join(ROOT, "firms_public", "cz_firmyear.parquet"))
    ids = pd.read_parquet(os.path.join(ROOT, "firms_public", "cz_industry_ids.parquet"))
    x = x.merge(ids, on=["permno", "year"], how="left")
    for v in ["adv", "gm", "sga", "sga_xrd", "opm", "pm"]:
        x[v] = winsor(x[v])
    return x


def medians(x=None) -> pd.DataFrame:
    x = panel() if x is None else x
    return x.groupby("year")[["gm", "sga", "opm", "pm"]].median()


def ten_year(x=None, k=10) -> pd.DataFrame:
    """Firm-level changes over k years, from start years 1970, 1975, ..."""
    x = panel() if x is None else x
    x = x.sort_values(["permno", "year"])
    g = x.groupby("permno")
    D = x[["permno", "year"]].copy()
    for v in ["adv", "gm", "sga_xrd", "opm", "pm"]:
        D["d" + v] = g[v].shift(-k) - x[v]
    D = D.dropna(subset=["dadv", "dgm"])
    return D[D.year % 5 == 0].assign(unit=lambda d: d.permno)


def estimates(x=None) -> dict:
    """Within industries (industry and year effects), 1972-2016, and ten-year firm differences."""
    x = panel() if x is None else x
    I = x.dropna(subset=["ind"]).groupby(["ind", "year"]).agg(adv=("adv", "mean"), n_adv=("adv", "count"), gm=("gm", "mean"),
                                                             sga=("sga_xrd", "mean"), opm=("opm", "mean"), pm=("pm", "mean"),
                                                             n=("permno", "size")).reset_index()
    I = I[(I.n_adv >= 2) & (I.n >= 3) & I.year.between(1972, 2016)].assign(unit=lambda d: d.ind)
    out = {}
    for y in ["gm", "sga", "opm", "pm"]:
        r = fe_reg(I, y, ["adv"], fes=("unit", "year"), cluster="unit")
        out[f"industry_{y}"] = (r["coef"]["adv"], r["se"]["adv"], r["n"], r["clusters"])
    D = ten_year(x)
    for y in ["dgm", "dsga_xrd", "dopm", "dpm"]:
        r = fe_reg(D, y, ["dadv"], fes=("year",), cluster="unit")
        out[f"tenyear_{y}"] = (r["coef"]["dadv"], r["se"]["dadv"], r["n"], r["clusters"])
    r = fe_reg(D.dropna(subset=["dpm"]), "dpm", ["dgm", "dadv"], fes=("year",), cluster="unit")
    out["tenyear_dpm_on_dgm_dadv"] = (r["coef"]["dgm"], r["se"]["dgm"], r["coef"]["dadv"], r["se"]["dadv"], r["n"])
    up = D[D.dgm > 0.01].dropna(subset=["dopm"])
    A, B = up[up.dadv > 0.002], up[up.dadv <= 0.002]
    out["pass_through_adv_up"] = (A.dopm.mean() / A.dgm.mean(), len(A), A.dgm.mean(), A.dsga_xrd.mean())
    out["pass_through_adv_flat"] = (B.dopm.mean() / B.dgm.mean(), len(B), B.dgm.mean(), B.dsga_xrd.mean())
    out["firm_years"] = len(x)
    out["advertisers_per_year"] = x.dropna(subset=["adv"]).groupby("year").size().loc[1972:2024].median()
    return out


def att_test() -> dict:
    """Apple's App Tracking Transparency (April 2021), SEC XBRL annual data 2017-2024 without 2021:
    digital advertisers (catalog and mail-order retail, software and data services, and firms whose
    10-K or 10-Q names the change, excluding sellers of advertising) against other advertisers."""
    d = pd.read_csv(os.path.join(ROOT, "sec", "sec_all_industries.csv"))
    m = pd.DataFrame(json.load(open(os.path.join(ROOT, "sec", "att", "att_mentions.json"))))
    sellers = {1326801, 1418091, 1564408, 1422930, 1454938, 1595974, 1671933, 1751008, 1805833, 1828791, 1838672, 1846069,
               1115128, 1576427, 1389002, 1835378, 1826671, 1046327, 1447669, 1506439, 1667313, 1810806, 317788, 908937,
               1109116, 1560385, 894871, 1036044, 750004, 1932244, 1717556, 1518720, 1318482, 1825452}
    mention = set(m.cik) - sellers
    d = d[d.sales > 1e7].copy()
    d["adv"] = d.advertising / d.sales
    d["gm"] = (d.sales - d.cogs) / d.sales
    d["opm"] = d.opinc / d.sales
    for v in ["adv", "gm", "opm"]:
        d.loc[~d[v].between(-2, 1.5), v] = np.nan
        d[v] = winsor(d[v])
    d = d[d.year.between(2017, 2024) & (d.year != 2021)]
    pre = d[d.year.between(2017, 2020)].groupby("cik").adv.mean()
    d["pre_adv"] = d.cik.map(pre)
    d = d[d.pre_adv.notna() & (d.pre_adv > 0)]
    d["digital"] = ((d.sic == 5961) | d.cik.isin(mention) | d.sic.isin([7372, 7374])).astype(float)
    d["tr"] = d.digital * (d.year >= 2022)
    d["unit"] = d.cik
    out = dict(firms=d.cik.nunique(), digital=int(d.groupby("cik").digital.max().sum()), named=len(mention))
    for y in ["adv", "gm", "opm"]:
        r = fe_reg(d, y, ["tr"], fes=("unit", "year"), cluster="unit")
        out[y] = (r["coef"]["tr"], r["se"]["tr"], r["n"])
    return out


def drug_test(x=None) -> dict:
    """The 1997 FDA guidance on broadcast advertising: listed drug firms (the industry group of Pfizer,
    Lilly and Abbott) against other advertisers, 1990-96 against 1998-2005, firm and year effects."""
    x = panel() if x is None else x
    ids = pd.read_parquet(os.path.join(ROOT, "firms_public", "cz_industry_ids.parquet"))
    a = ids[ids.permno.isin([21936, 50876, 20482])]
    cnt = a.groupby(["year", "ind"]).size()
    drug_inds = {i for (y, i), k in cnt.items() if k >= 2}
    share = x.assign(dy=x.ind.isin(drug_inds)).groupby("permno").dy.mean()
    drug = set(share[share >= 0.5].index)
    s = x[x.year.between(1990, 2005) & (x.year != 1997)].copy()
    s["drug"] = s.permno.isin(drug)
    s["tr"] = (s.drug & (s.year >= 1998)).astype(float)
    s["unit"] = s.permno
    s = s[s.permno.isin(set(s[s.adv.notna()].permno))]
    out = dict(drug_firms=s[s.drug].permno.nunique())
    for y in ["adv", "gm", "sga_xrd", "opm"]:
        r = fe_reg(s, y, ["tr"], fes=("unit", "year"), cluster="unit")
        out[y] = (r["coef"]["tr"], r["se"]["tr"], r["n"])
    return out


def ten_year_regression(x=None) -> dict:
    """Ten-year firm changes, full sample (no selection on outcomes): the change of the operating margin on the
    change of the gross margin, the change of advertising and their interaction, start-year effects."""
    x = panel() if x is None else x
    D = ten_year(x).dropna(subset=["dopm"])
    D = D.assign(inter=D.dgm * D.dadv)
    r1 = fe_reg(D, "dopm", ["dgm", "dadv"], fes=("year",), cluster="unit")
    r2 = fe_reg(D, "dopm", ["dgm", "dadv", "inter"], fes=("year",), cluster="unit")
    return dict(two=r1, three=r2, mean_dadv=float(D.dadv.mean()), sd_dadv=float(D.dadv.std()), n=len(D))
