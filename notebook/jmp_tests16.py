"""Round 16 tests of the contest against the fixed-cost view of rising overhead.

Concentration test: across IRS industries, the change of every line of the income statement (over business receipts)
on the change of the four-firm concentration ratio (Economic Census 2012, 2017, 2022; data/census/cr4_soi.csv, built
by data/scripts_round16/census_concentration.py). Contest (fewer contestants): marketing falls and profits rise by
more than margins (pass-through above one). Fixed costs (rising overhead deters entry): concentration rises together
with overhead, and profits rise by less than margins."""
import os
import numpy as np
import pandas as pd
import jmp_tax as jt

CENSUS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "census", "cr4_soi.csv")


def changes(early, late, units=None):
    """Window means of every line over business receipts (years with every line), changes, base receipts."""
    d = jt.lines_panel("naics")
    cols = ["gm"] + jt.LINES
    d = d.dropna(subset=cols)
    if units is not None:
        d = d[d.unit.isin(units)]
    e = d[d.year.between(*early)].groupby("unit")[cols + ["receipts"]].mean()
    l = d[d.year.between(*late)].groupby("unit")[cols + ["receipts"]].mean()
    keep = e.dropna().index.intersection(l.dropna().index)
    D = (l.loc[keep, cols] - e.loc[keep, cols])
    D["w"] = e.loc[keep, "receipts"]
    D["gm0"] = e.loc[keep, "gm"]
    D["adv0"] = e.loc[keep, "advertising"]
    return D


def concentration_test(y0, y1, early, late, drop_retail=False, weights="w"):
    c = pd.read_csv(CENSUS, dtype={"code": str})
    cr = c.pivot(index="code", columns="year", values="cr4")
    dcr = (cr[y1] - cr[y0]).dropna().rename("dcr4") / 100.0
    D = changes(early, late).join(dcr, how="inner")
    if drop_retail:
        D = D[~D.index.str[:2].isin(["44", "45"])]
    cols = ["gm"] + jt.LINES
    r = jt.joint_slopes(D.reset_index().rename(columns={"index": "unit"}), cols, x="dcr4", fes=(), cluster=None, weights=weights, const=True)
    V = r["V"]
    inf = jt.ratio_inference(r["b"]["operating profit before interest"], r["b"]["gm"], V.loc["operating profit before interest", "operating profit before interest"],
                             V.loc["gm", "gm"], V.loc["operating profit before interest", "gm"], chis=(1.0, 0.0))
    tab = pd.DataFrame({"slope": r["b"], "se": {k: float(np.sqrt(V.loc[k, k])) for k in cols}})
    tab.attrs.update(n=r["n"], ratio=inf, mean_dcr4=float(np.average(D.dcr4, weights=D.w)), sd_dcr4=float(D.dcr4.std()))
    return tab


if __name__ == "__main__":
    pd.set_option("display.width", 200)
    for lab, y0, y1, early, late, dr in (("2012->2017", 2012, 2017, (2011, 2013), (2016, 2018), False),
                                         ("2017->2022 (no retail)", 2017, 2022, (2016, 2018), (2021, 2023), True),
                                         ("2012->2022 (no retail)", 2012, 2022, (2011, 2013), (2021, 2023), True)):
        t = concentration_test(y0, y1, early, late, dr)
        a = t.attrs; r = a["ratio"]
        print(f"\n== {lab}: industries {a['n']}, mean change of CR4 {100*a['mean_dcr4']:.1f} pp (sd {100*a['sd_dcr4']:.1f})")
        print((t * 100).round(2).rename(columns={"slope": "pp per 100pp CR4", "se": "se"}).to_string())
        print(f"   pass-through of the concentration-linked margin to profit: {r['c']:.2f}, 90% set [{r['lo']:.2f}, {r['hi']:.2f}], p(=1) {r['p'][1.0]:.3f}, p(=0) {r['p'][0.0]:.3f}")
