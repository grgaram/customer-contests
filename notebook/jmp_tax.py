"""Rent dissipation in U.S. tax data: IRS Statistics of Income, returns of active corporations by industry.

Two eras (classifications differ, so each is used on its own):
  * 1978-1997: 68 SIC major-industry columns of the Corporation Income Tax Returns reports. 1978-1993 were
    digitized from the scanned reports (optical character recognition, Apple Vision, two passes); every
    value used is verified by an accounting identity (the deduction items add up to total deductions)
    or by the division sums (the industries of a division add up to it). 1994-1997 come from the
    published spreadsheets. Built by data/scripts_round14 (final_ocr.py, irs_sic_panel.py).
  * 2000-2023: SOI minor industries, from the Corporation Source Book (2000-2013) and the Complete
    Report, Table 5.1 (2014-2023). Built by data/scripts_round14 (parse_sb.py, irs_panel_naics.py) and
    the round-13 builder.
Ratios: gross margin = 1 - cost of goods sold / business receipts; advertising / business receipts;
net margin = net income (less deficit, before income tax) / total receipts. Finance, insurance and
holding companies are excluded.
"""
import os
import numpy as np
import pandas as pd

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "irs")
TOT = [1, 3, 8, 12, 34, 38, 39, 43, 53, 61, 68]   # all industries and division totals (SIC era)
FIN = list(range(54, 61))                          # finance, insurance and real estate
GOODS_SIC = list(range(13, 34)) + [40, 41, 42] + list(range(44, 52))


# ----------------------------------------------------------------------------------------------- helpers
def fe_reg(d, y, xs, fes=("unit", "year"), cluster="unit", weights=None, tol=1e-10):
    """OLS of y on xs after absorbing fixed effects by iterated demeaning; SEs clustered."""
    need = [y] + list(xs) + list(fes) + ([cluster] if cluster else []) + ([weights] if weights else [])
    d = d.dropna(subset=list(dict.fromkeys(need))).copy()
    w = d[weights].values if weights else np.ones(len(d))
    Z = d[[y] + list(xs)].astype(float).copy()
    for _ in range(500):
        old = Z.values.copy()
        for fe in fes:
            if weights:
                ws = pd.Series(w, index=d.index)
                Z = Z - Z.mul(w, axis=0).groupby(d[fe].values).transform("sum").div(ws.groupby(d[fe].values).transform("sum"), axis=0)
            else:
                Z = Z - Z.groupby(d[fe].values).transform("mean")
        if np.max(np.abs(Z.values - old)) < tol:
            break
    Y, X = Z[y].values, Z[list(xs)].values
    sw = np.sqrt(w)
    Xw, Yw = X * sw[:, None], Y * sw
    XtXi = np.linalg.inv(Xw.T @ Xw)
    b = XtXi @ Xw.T @ Yw
    e = Yw - Xw @ b
    n, k = X.shape
    cl = pd.factorize(d[cluster])[0]
    G = cl.max() + 1
    S = np.zeros((G, k))
    np.add.at(S, cl, Xw * e[:, None])
    V = XtXi @ (S.T @ S) @ XtXi * G / (G - 1) * (n - 1) / (n - k)
    return dict(coef=dict(zip(xs, b)), se=dict(zip(xs, np.sqrt(np.diag(V)))), n=n, clusters=G)


def ols(d, y, xs, weights=None):
    """OLS with a constant and robust (HC1) standard errors."""
    d = d.dropna(subset=[y] + list(xs) + ([weights] if weights else []))
    X = np.column_stack([np.ones(len(d)), d[list(xs)].values.astype(float)])
    Y = d[y].values.astype(float)
    w = d[weights].values if weights else np.ones(len(d))
    sw = np.sqrt(w)
    Xw, Yw = X * sw[:, None], Y * sw
    XtXi = np.linalg.inv(Xw.T @ Xw)
    b = XtXi @ Xw.T @ Yw
    e = Yw - Xw @ b
    n, k = X.shape
    V = XtXi @ ((Xw * e[:, None]).T @ (Xw * e[:, None])) @ XtXi * n / (n - k)
    names = ["const"] + list(xs)
    return dict(coef=dict(zip(names, b)), se=dict(zip(names, np.sqrt(np.diag(V)))), n=n)


# ----------------------------------------------------------------------------------------------- data
def sic_panel(path=None) -> pd.DataFrame:
    """1978-1997, 53 non-financial SIC major industries, verified values only."""
    d = pd.read_csv(path or os.path.join(ROOT, "irs_sic_analysis.csv"))
    d["code"] = d.col
    d["unit"] = d.col
    d["pre_interest"] = np.where(d.npm.notna(), (d.net_income + d.interest_paid) / d.total_receipts, np.nan)
    d["receipts"] = d.business_receipts
    return d


def naics_panel(path=None) -> pd.DataFrame:
    """2000-2023, SOI minor industries (non-financial)."""
    d = pd.read_csv(path or os.path.join(ROOT, "irs_minor_2000_2023.csv"), dtype={"code": str})
    d = d[d.GRS_RCPTS > 0].copy()
    d["sector"] = d.code.str[:2].astype(int)
    d = d[~d.sector.isin([52, 55])]
    d["gm"] = 1 - d.CST_OF_GDS / d.GRS_RCPTS
    d["adv"] = d.ADVRTSNG / d.GRS_RCPTS
    d["npm"] = d.NET_INCM / d.COMP_TOT_RCPTS
    d["pre_interest"] = (d.NET_INCM + d.INTRST_PD) / d.COMP_TOT_RCPTS
    d["goods"] = d.sector.isin([31, 32, 33, 42, 44, 45])
    d = d[(d.gm > -0.5) & (d.gm < 1) & d.adv.between(0, 0.5) & d.npm.between(-1, 1)]
    d["unit"] = d.code
    d["receipts"] = d.GRS_RCPTS
    return d


# ----------------------------------------------------------------------------------------------- estimates
WINDOWS = {"sic": ((1978, 1980), (1995, 1997)), "naics": ((2000, 2002), (2021, 2023))}


def long_difference(d, early, late, cols=("gm", "adv", "npm", "pre_interest")):
    e = d[d.year.between(*early)].groupby("unit")[list(cols)].mean()
    l = d[d.year.between(*late)].groupby("unit")[list(cols)].mean()
    w = d[d.year.between(*early)].groupby("unit").receipts.mean().rename("w")
    goods = d.groupby("unit").goods.first()
    return (l - e).dropna(subset=["gm", "adv"]).join(w).join(goods)


def table(d_sic=None, d_naics=None) -> pd.DataFrame:
    """The paper's table: gross and net margins on advertising over receipts, by era."""
    d_sic = sic_panel() if d_sic is None else d_sic
    d_naics = naics_panel() if d_naics is None else d_naics
    rows = []
    for era, d in (("1978-1997", d_sic), ("2000-2023", d_naics)):
        win = WINDOWS["sic" if era.startswith("1978") else "naics"]
        D = long_difference(d, *win)
        specs = [("Within industries", d, "fe"), ("Within industries, goods", d[d.goods], "fe"),
                 ("Long difference", D, "ld"), ("Long difference, goods", D[D.goods], "ld")]
        for name, s, kind in specs:
            r = {}
            for y in ("gm", "npm"):
                res = fe_reg(s, y, ["adv"], fes=("unit", "year"), cluster="unit") if kind == "fe" else ols(s, y, ["adv"])
                r[y] = (res["coef"]["adv"], res["se"]["adv"], res["n"])
            rows.append(dict(era=era, spec=name, gross=r["gm"][0], gross_se=r["gm"][1], net=r["npm"][0], net_se=r["npm"][1],
                             n=r["gm"][2], industries=s["unit"].nunique() if "unit" in s else len(s)))
    return pd.DataFrame(rows)


def aggregates() -> pd.DataFrame:
    """Aggregate non-financial ratios: SIC era from the all-industries column less finance (1978-1997);
    NAICS era from the sum of a balanced set of minor industries present in every year 2000-2023."""
    ocr = pd.read_csv(os.path.join(ROOT, "irs_ocr_panel_long.csv"))
    xls = pd.read_csv(os.path.join(ROOT, "irs_t6_1994_2003.csv"))
    rows = []
    both = pd.concat([ocr[["year", "col", "key", "value"]], xls[xls.year <= 1997][["year", "col", "key", "value"]]])
    tops = [2, 3, 8, 12, 34, 38, 61, 68]          # the non-financial divisions and 'nature of business not allocable'
    keys = ["business_receipts", "cogs", "advertising", "net_income", "interest_paid", "total_receipts"]
    for y, g in both.groupby("year"):
        w = g.pivot_table(index="col", columns="key", values="value", aggfunc="first")
        v = {}
        for k in keys:
            a = w.loc[1, k] - w.loc[53, k] if (1 in w.index and 53 in w.index and k in w) else np.nan
            b = w.loc[tops, k].sum(min_count=len(tops)) if (all(t in w.index for t in tops) and k in w) else np.nan
            # a value is used only if the all-industries column less finance equals the sum of the divisions
            v[k] = b if (pd.notna(a) and pd.notna(b) and abs(a / b - 1) < 0.002) else np.nan
        v = pd.Series(v)
        rows.append(dict(year=y, era="SIC", gm=1 - v.cogs / v.business_receipts, adv=v.advertising / v.business_receipts,
                         npm=v.net_income / v.total_receipts, pre_interest=(v.net_income + v.interest_paid) / v.total_receipts))
    n = pd.read_csv(os.path.join(ROOT, "irs_minor_2000_2023.csv"), dtype={"code": str})
    n = n[(n.GRS_RCPTS > 0) & ~n.code.str[:2].astype(int).isin([52, 55])]
    full = n.groupby("code").year.nunique()
    bal = full[full == n.year.nunique()].index
    g = n[n.code.isin(bal)].groupby("year")[["GRS_RCPTS", "CST_OF_GDS", "ADVRTSNG", "NET_INCM", "INTRST_PD", "COMP_TOT_RCPTS"]].sum()
    for y, v in g.iterrows():
        rows.append(dict(year=y, era="NAICS", gm=1 - v.CST_OF_GDS / v.GRS_RCPTS, adv=v.ADVRTSNG / v.GRS_RCPTS,
                         npm=v.NET_INCM / v.COMP_TOT_RCPTS, pre_interest=(v.NET_INCM + v.INTRST_PD) / v.COMP_TOT_RCPTS))
    out = pd.DataFrame(rows)
    out.attrs["balanced_industries"] = len(bal)
    return out


def decomposition(d_sic=None, d_naics=None) -> pd.DataFrame:
    """How much of the rise in gross margins goes with advertising, and the pass-through of margin rises to
    profits by group (industries whose gross margin rose by more than one point)."""
    d_sic = sic_panel() if d_sic is None else d_sic
    d_naics = naics_panel() if d_naics is None else d_naics
    rows = []
    for era, d, win in (("1978-1997", d_sic, WINDOWS["sic"]), ("2000-2023", d_naics, WINDOWS["naics"])):
        D = long_difference(d, *win).dropna(subset=["npm", "w"])
        slope = ols(D, "gm", ["adv"], weights="w")["coef"]["adv"]
        mg, ma = np.average(D.gm, weights=D.w), np.average(D.adv, weights=D.w)
        mn, mp = np.average(D.npm, weights=D.w), np.average(D.pre_interest.fillna(D.npm), weights=D.w)
        up = D[D.gm > 0.01]
        A, B = up[up.adv > 0.001], up[up.adv <= 0.001]
        pt = lambda u, c: (u[c] * u.w).sum() / (u.gm * u.w).sum() if len(u) else np.nan
        rows.append(dict(era=era, industries=len(D), d_gross=mg, d_adv=ma, d_net=mn, d_pre_interest=mp, slope=slope,
                         adv_linked=slope * ma, adv_linked_share=slope * ma / mg, pass_through_all=mn / mg,
                         pass_through_pre_interest=mp / mg,
                         n_adv_up=len(A), pass_through_adv_up=pt(A, "npm"), n_adv_flat=len(B), pass_through_adv_flat=pt(B, "npm"),
                         pt_adv_up_unweighted=A.npm.mean() / A.gm.mean() if len(A) else np.nan,
                         pt_adv_flat_unweighted=B.npm.mean() / B.gm.mean() if len(B) else np.nan))
    return pd.DataFrame(rows)


def contest_share(pass_through, c_alpha=-0.18, c_theta=0.86):
    """Share s of a margin change that comes from the contest if the rest comes from substitutability:
    pass_through = s c_alpha + (1 - s) c_theta (Proposition 4 at the baseline)."""
    return (c_theta - pass_through) / (c_theta - c_alpha)


def market_expansion(d_sic=None, d_naics=None) -> pd.DataFrame:
    """Do industries whose advertising intensity rises grow faster? Log receipts on advertising/receipts."""
    d_sic = sic_panel() if d_sic is None else d_sic
    d_naics = naics_panel() if d_naics is None else d_naics
    rows = []
    for era, d in (("1978-1997", d_sic), ("2000-2023", d_naics)):
        d = d.dropna(subset=["adv", "receipts"]).copy()
        d["lr"] = np.log(d.receipts)
        r = fe_reg(d, "lr", ["adv"], fes=("unit", "year"), cluster="unit")
        rows.append(dict(era=era, coef=r["coef"]["adv"], se=r["se"]["adv"], n=r["n"]))
    return pd.DataFrame(rows)


def robustness_sic(d=None) -> pd.DataFrame:
    """1978-1997 within-industry slopes under alternative samples."""
    d = sic_panel() if d is None else d
    specs = {"baseline": d, "without 1986 and 1993": d[~d.year.isin([1986, 1993])],
             "without mining and petroleum": d[~d.col.isin([4, 5, 6, 7, 22])],
             "only columns that pass the identity exactly": d[d.status.isin(["exact", "xls"])],
             "1978-1993 (digitized years only)": d[d.year <= 1993], "1983-1997": d[d.year >= 1983],
             "net margin before interest": d.assign(npm=d.pre_interest)}
    rows = []
    for k, s in specs.items():
        rg = fe_reg(s, "gm", ["adv"]); rn = fe_reg(s, "npm", ["adv"])
        rows.append(dict(sample=k, gross=rg["coef"]["adv"], gross_se=rg["se"]["adv"], net=rn["coef"]["adv"], net_se=rn["se"]["adv"], n=rg["n"]))
    return pd.DataFrame(rows)


def levels(d_sic=None, d_naics=None) -> pd.DataFrame:
    """Across industries in levels (year effects only): gross and net margins on advertising/receipts."""
    d_sic = sic_panel() if d_sic is None else d_sic
    d_naics = naics_panel() if d_naics is None else d_naics
    rows = []
    for era, d in (("1978-1997", d_sic), ("2000-2023", d_naics)):
        rg = fe_reg(d, "gm", ["adv"], fes=("year",), cluster="unit")
        rn = fe_reg(d, "npm", ["adv"], fes=("year",), cluster="unit")
        rows.append(dict(era=era, gross=rg["coef"]["adv"], gross_se=rg["se"]["adv"], net=rn["coef"]["adv"], net_se=rn["se"]["adv"], n=rg["n"]))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------- referee round
SELL_TO_ADV = 12.9 / 2.6   # selling expenses over advertising among listed firms that report both (Table 2 sample)


def _sic_item_totals():
    """Non-financial totals by item and year, 1978-1997: all industries less finance, kept only when this
    equals the sum of the non-financial divisions (and 'not allocable') within 0.2%."""
    ocr = pd.read_csv(os.path.join(ROOT, "irs_ocr_panel_long.csv"))
    xls = pd.read_csv(os.path.join(ROOT, "irs_t6_1994_2003.csv"))
    both = pd.concat([ocr[["year", "col", "key", "value"]], xls[xls.year <= 1997][["year", "col", "key", "value"]]])
    tops = [2, 3, 8, 12, 34, 38, 61, 68]
    out = {}
    for y, g in both.groupby("year"):
        w = g.pivot_table(index="col", columns="key", values="value", aggfunc="first")
        row = {}
        for k in w.columns:
            a = w.loc[1, k] - w.loc[53, k] if (1 in w.index and 53 in w.index) else np.nan
            b = w.loc[tops, k].sum(min_count=len(tops)) if all(t in w.index for t in tops) else np.nan
            row[k] = b if (pd.notna(a) and pd.notna(b) and b != 0 and abs(a / b - 1) < 0.002) else (0.0 if (a == 0 and b == 0) else np.nan)
        out[y] = row
    return pd.DataFrame(out).T


LINES_SIC = {"advertising": ["advertising"], "compensation of officers": ["officers"],
             "salaries and other deductions": ["salaries", "other_deductions"], "interest paid": ["interest_paid"],
             "depreciation, amortization, depletion": ["depreciation", "amortization", "depletion"],
             "rent and repairs": ["rent_paid", "repairs"], "taxes paid": ["taxes_paid"],
             "pensions and benefits": ["pension", "benefits"], "bad debts, gifts, losses": ["bad_debts", "contributions", "net_loss_noncap"]}


def cost_lines():
    """Where the rise in the gross margin went: changes of each line relative to business receipts, from
    1978-80 to 1995-97 (non-financial totals) and from 2000-02 to 2021-23 (the minor industries reported
    in every year). Identity: BR - COGS = (TD - COGS) + NI - (TR - BR) - constructive + tax-exempt interest."""
    W = _sic_item_totals()
    W["salaries"] = W.get("salaries", pd.Series(0.0, index=W.index)).fillna(0.0)
    rows = {}
    for name, keys in LINES_SIC.items():
        r = sum(W[k] for k in keys) / W.business_receipts
        rows[name] = r
    rows["net income"] = W.net_income / W.business_receipts
    rows["less other receipts"] = -(W.total_receipts - W.business_receipts) / W.business_receipts
    rows["less constructive, plus tax-exempt interest"] = (-W.constructive.fillna(0) + W.taxexempt_interest.fillna(0)) / W.business_receipts
    rows["gross margin"] = 1 - W.cogs / W.business_receipts
    R = pd.DataFrame(rows)
    e, l = R.loc[1978:1980].mean(), R.loc[1995:1997].mean()
    sic = pd.DataFrame({"1978-80": e, "1995-97": l, "change": l - e})
    sic.attrs["years_used_early"] = R.loc[1978:1980].dropna().index.tolist()
    # NAICS era
    n = pd.read_csv(os.path.join(ROOT, "irs_minor_2000_2023.csv"), dtype={"code": str})
    n = n[(n.GRS_RCPTS > 0) & ~n.code.str[:2].astype(int).isin([52, 55])]
    win = n[n.year.isin([2000, 2001, 2002, 2021, 2022, 2023])]
    need = ["GRS_RCPTS", "COMP_TOT_RCPTS", "CST_OF_GDS", "ADVRTSNG", "CMPNSTN_OFFCRS", "NET_DPR", "TOT_AMORT",
            "RNTS_PD", "INTRST_PD", "COMP_OTHR_DED", "NET_INCM"]
    ok = win.groupby("code").apply(lambda v: len(v) == 6 and bool(v[need].notna().all().all()))
    m = n[n.code.isin(ok[ok].index)].copy()
    m["SLRS_WGS"] = m.SLRS_WGS.fillna(0.0)      # 2001: salaries are reported within other deductions
    g = m.groupby("year")[need + ["SLRS_WGS"]].sum()
    br = g.GRS_RCPTS
    rows = {"advertising": g.ADVRTSNG / br, "compensation of officers": g.CMPNSTN_OFFCRS / br,
            "salaries and other deductions": (g.SLRS_WGS + g.COMP_OTHR_DED) / br, "interest paid": g.INTRST_PD / br,
            "depreciation, amortization, depletion": (g.NET_DPR + g.TOT_AMORT) / br, "rent and repairs": g.RNTS_PD / br,
            "net income": g.NET_INCM / br, "less other receipts": -(g.COMP_TOT_RCPTS - br) / br,
            "gross margin": 1 - g.CST_OF_GDS / br}
    R2 = pd.DataFrame(rows)
    listed = [k for k in rows if k != "gross margin"]
    R2.insert(6, "taxes, pensions, benefits and the rest", R2["gross margin"] - R2[listed].sum(axis=1))
    e2, l2 = R2.loc[2000:2002].mean(), R2.loc[2021:2023].mean()
    naics = pd.DataFrame({"2000-02": e2, "2021-23": l2, "change": l2 - e2})
    naics.attrs["industries"] = m.code.nunique()
    return sic, naics


def ratio_tests(B=300, seed=0, d_sic=None, d_naics=None, c_alpha=-0.18, c_theta=0.86):
    """The part of an advertising-linked change of the gross margin that reaches the net margin,
    c = beta_net / beta_gross, with a bootstrap over industries (5th-95th percentiles), and the contest share
    s = (c_theta - c)/(c_theta - c_alpha) that it implies (Proposition 4)."""
    d_sic = sic_panel() if d_sic is None else d_sic
    d_naics = naics_panel() if d_naics is None else d_naics
    rng = np.random.default_rng(seed)

    def est(d, kind, win):
        if kind == "fe":
            g = fe_reg(d, "gm", ["adv"])["coef"]["adv"]; n = fe_reg(d, "npm", ["adv"])["coef"]["adv"]
        elif kind == "levels":
            g = fe_reg(d, "gm", ["adv"], fes=("year",))["coef"]["adv"]; n = fe_reg(d, "npm", ["adv"], fes=("year",))["coef"]["adv"]
        else:
            D = long_difference(d, *win).dropna(subset=["npm"])
            g = ols(D, "gm", ["adv"])["coef"]["adv"]; n = ols(D, "npm", ["adv"])["coef"]["adv"]
        return n / g

    rows = []
    for era, d, win in (("1978-1997", d_sic, WINDOWS["sic"]), ("2000-2023", d_naics, WINDOWS["naics"])):
        d = d.dropna(subset=["gm", "adv"]).reset_index(drop=True)
        groups = {u: np.flatnonzero(d.unit.values == u) for u in d.unit.unique()}
        units = np.array(list(groups))
        for name, kind in (("within industries", "fe"), ("long difference", "ld"), ("levels across industries", "levels")):
            c = est(d, kind, win)
            bs = []
            for b in range(B):
                pick = rng.integers(0, len(units), len(units))
                idx = np.concatenate([groups[units[k]] for k in pick])
                lab = np.concatenate([np.full(len(groups[units[k]]), j) for j, k in enumerate(pick)])
                db = d.take(idx).assign(unit=lab)
                try:
                    bs.append(est(db, kind, win))
                except Exception:
                    pass
            bs = np.array(bs); bs = bs[np.isfinite(bs)]
            lo, hi = np.percentile(bs, [5, 95])
            rows.append(dict(era=era, spec=name, c=c, se=float(np.std(bs)), lo90=lo, hi90=hi, s=(c_theta - c) / (c_theta - c_alpha),
                             s_lo=(c_theta - hi) / (c_theta - c_alpha), s_hi=(c_theta - lo) / (c_theta - c_alpha),
                             reject_pure_contest=bool(lo > c_alpha), reject_pure_theta=bool(hi < c_theta)))
    return pd.DataFrame(rows)


def robustness_naics(d=None):
    """2000-2023 within-industry slopes: profit before interest and officers' pay; 2000-2017 only (before the
    2017 tax law); NAICS three-digit industries (closer to the SIC major industries); net income over business receipts."""
    d = naics_panel() if d is None else d
    d = d.copy()
    d["pre_int_off"] = (d.NET_INCM + d.INTRST_PD + d.CMPNSTN_OFFCRS) / d.COMP_TOT_RCPTS
    d["npm_br"] = d.NET_INCM / d.GRS_RCPTS
    rows = []
    def add(name, s, ycol="npm"):
        rg = fe_reg(s, "gm", ["adv"]); rn = fe_reg(s, ycol, ["adv"])
        rows.append(dict(sample=name, gross=rg["coef"]["adv"], gross_se=rg["se"]["adv"], net=rn["coef"]["adv"], net_se=rn["se"]["adv"], n=rg["n"], industries=rg["clusters"]))
    add("baseline", d)
    add("profit before interest and officers' pay", d, "pre_int_off")
    add("net income over business receipts", d, "npm_br")
    add("2000-2017", d[d.year <= 2017])
    t = d.assign(c3=d.code.str[:3]).groupby(["c3", "year"])[["GRS_RCPTS", "CST_OF_GDS", "ADVRTSNG", "NET_INCM", "COMP_TOT_RCPTS"]].sum().reset_index()
    t["gm"] = 1 - t.CST_OF_GDS / t.GRS_RCPTS; t["adv"] = t.ADVRTSNG / t.GRS_RCPTS; t["npm"] = t.NET_INCM / t.COMP_TOT_RCPTS; t["unit"] = t.c3
    add("three-digit industries", t)
    s = sic_panel()
    s = s.copy(); s["pre_int_off"] = (s.net_income + s.interest_paid + s.officers) / s.total_receipts
    s.loc[~s.v_net_income.astype(bool), "pre_int_off"] = np.nan
    rg = fe_reg(s, "gm", ["adv"]); rn = fe_reg(s, "pre_int_off", ["adv"])
    rows.append(dict(sample="1978-1997: profit before interest and officers' pay", gross=rg["coef"]["adv"], gross_se=rg["se"]["adv"], net=rn["coef"]["adv"], net_se=rn["se"]["adv"], n=rn["n"], industries=rn["clusters"]))
    return pd.DataFrame(rows)


def measured_marketing_share(c_alpha=-0.18, c_theta=0.86, scale=SELL_TO_ADV):
    """Contest share of the rise in gross margins implied by measured marketing: in the model the part of a
    margin rise that marketing absorbs is 1 - c, so c = 1 - d(marketing)/d(gross margin), with marketing =
    advertising times the ratio of selling expenses to advertising among listed firms."""
    sic, naics = cost_lines()
    dec = decomposition()
    rows = []
    d_gm, d_adv = sic.loc["gross margin", "change"], sic.loc["advertising", "change"]
    for basis, dg, da in (("all non-financial corporations", d_gm, d_adv),
                          ("average industry (receipts-weighted)", dec.loc[0, "d_gross"], dec.loc[0, "d_adv"])):
        c = 1 - scale * da / dg
        rows.append(dict(period="1978-1997", basis=basis, d_gross=dg, d_adv=da, absorbed_by_marketing=scale * da / dg, c=c,
                         s=(c_theta - c) / (c_theta - c_alpha)))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------- one basis (RED round)
# Every line of the income statement over business receipts, so that the identity holds exactly:
#   gross margin = advertising + salaries and other deductions + compensation of officers
#                  + depreciation, amortization, depletion + rent (and repairs) + taxes, pensions, benefits and the rest
#                  + operating profit before interest,
# where operating profit before interest = business receipts - total deductions + interest paid. It excludes receipts
# other than sales (interest and dividends received, rents, royalties, capital gains) and the cost of financing.
LINES = ["advertising", "salaries and other deductions", "compensation of officers",
         "depreciation, amortization, depletion", "rent and repairs", "taxes, pensions, benefits and the rest",
         "operating profit before interest"]


def lines_panel(era: str) -> pd.DataFrame:
    """Industry-year panel of the lines of the identity, over business receipts. SIC era: columns whose deduction
    items add up to total deductions (status other than 'fail') with verified receipts, cost of goods and advertising;
    operating profit = BR - TD + interest. NAICS era: total deductions are not reported for every industry after
    2018, so operating profit = net income - (total receipts - BR) + interest; the rest is the remainder."""
    if era == "sic":
        s = pd.read_csv(os.path.join(ROOT, "irs_sic_analysis.csv"))
        s = s[(s.status != "fail") & s.v_business_receipts & s.v_cogs & s.v_advertising & ~s.col.isin(FIN + TOT)].copy()
        br = s.business_receipts
        out = pd.DataFrame({"year": s.year.values, "unit": s.col.values, "receipts": br.values, "goods": s.goods.values,
                            "status": s.status.values})
        out["gm"] = (1 - s.cogs / br).values
        out["advertising"] = (s.advertising / br).values
        out["salaries and other deductions"] = ((s.salaries.fillna(0) + s.other_deductions) / br).values
        out["compensation of officers"] = (s.officers / br).values
        out["depreciation, amortization, depletion"] = ((s.depreciation + s.amortization.fillna(0) + s.depletion.fillna(0)) / br).values
        out["rent and repairs"] = ((s.rent_paid + s.repairs) / br).values
        out["operating profit before interest"] = ((br - s.total_deductions + s.interest_paid) / br).values
        out["interest paid"] = (s.interest_paid / br).values
    else:
        n = pd.read_csv(os.path.join(ROOT, "irs_minor_2000_2023.csv"), dtype={"code": str})
        # finance (52), real estate and rental and leasing (53: lessors earn rents and royalties, not business receipts)
        # and holding companies (55) are excluded, as finance, insurance and real estate are in the SIC era
        n = n[(n.GRS_RCPTS > 0) & ~n.code.str[:2].astype(int).isin([52, 53, 55])].copy()
        br = n.GRS_RCPTS
        out = pd.DataFrame({"year": n.year.values, "unit": n.code.values, "receipts": br.values,
                            "goods": n.code.str[:2].astype(int).isin([31, 32, 33, 42, 44, 45]).values})
        out["gm"] = (1 - n.CST_OF_GDS / br).values
        out["advertising"] = (n.ADVRTSNG / br).values
        sal = np.where(n.year == 2001, np.nan, n.SLRS_WGS)          # 2001: salaries are not reported separately
        out["salaries and other deductions"] = ((sal + n.COMP_OTHR_DED) / br).values
        out["compensation of officers"] = (n.CMPNSTN_OFFCRS / br).values
        out["depreciation, amortization, depletion"] = ((n.NET_DPR + n.TOT_AMORT.fillna(0)) / br).values
        out["rent and repairs"] = (n.RNTS_PD / br).values
        # domestic operating profit before interest: business receipts less total deductions plus interest paid. Where total
        # deductions are suppressed ('d', mostly 2019-2023), the same from net income less the income attributed from
        # foreign corporations (foreign deemed income from 2018, constructive taxable income before) less the receipts
        # other than business receipts plus interest paid; the two agree within 0.1% of receipts where both are reported.
        frn = n.FRN_DMD_INCM.where(n.year >= 2018, n.COMP_TXBL_INCM_RFC) if "FRN_DMD_INCM" in n else pd.Series(np.nan, index=n.index)
        op_td = br - n.COMP_TOT_DED + n.INTRST_PD
        op_ni = n.NET_INCM - frn - (n.COMP_TOT_RCPTS - br) + n.INTRST_PD
        out["operating profit before interest"] = (op_td.where(n.COMP_TOT_DED.notna(), op_ni) / br).values
        out["interest paid"] = (n.INTRST_PD / br).values
        out = out[(out.gm > -0.5) & (out.gm < 1) & out.advertising.between(0, 0.5) & out["operating profit before interest"].between(-1, 1)]
    named = [k for k in LINES if k not in ("taxes, pensions, benefits and the rest",)]
    out["taxes, pensions, benefits and the rest"] = out.gm - out[named].sum(axis=1, skipna=False)
    return out.reset_index(drop=True)


def _demean(d, cols, fes, weights=None, tol=1e-12):
    Z = d[cols].astype(float).copy()
    w = d[weights].values if weights else None
    for _ in range(1000):
        old = Z.values.copy()
        for fe in fes:
            if w is None:
                Z = Z - Z.groupby(d[fe].values).transform("mean")
            else:
                ws = pd.Series(w, index=d.index)
                Z = Z - Z.mul(w, axis=0).groupby(d[fe].values).transform("sum").div(ws.groupby(d[fe].values).transform("sum"), axis=0)
        if np.max(np.abs(Z.values - old)) < tol:
            break
    return Z


def joint_slopes(d, ys, x="advertising", fes=("unit", "year"), cluster="unit", weights=None, const=False):
    """Slopes of several outcomes on one regressor, on the same sample, with their joint cluster-robust covariance
    (stacked regression). With fes=() and const=True: weighted OLS with a constant (long differences, robust SEs
    when cluster is None)."""
    cols = list(dict.fromkeys(list(ys) + [x]))
    d = d.dropna(subset=cols + ([weights] if weights else [])).copy()
    if fes:
        Z = _demean(d, cols, fes, weights)
        X = Z[[x]].values
    else:
        Z = d[cols].astype(float)
        X = np.column_stack([np.ones(len(d)), Z[x].values]) if const else Z[[x]].values
    w = d[weights].values if weights else np.ones(len(d))
    sw = np.sqrt(w)
    Xw = X * sw[:, None]
    XtXi = np.linalg.inv(Xw.T @ Xw)
    B, E = [], []
    for y in ys:
        Yw = Z[y].values * sw
        b = XtXi @ Xw.T @ Yw
        B.append(b); E.append(Yw - Xw @ b)
    B = np.array(B)                                   # outcomes x regressors
    n, k = X.shape
    cl = pd.factorize(d[cluster])[0] if cluster else np.arange(n)
    G = cl.max() + 1
    j = k - 1                                         # the slope is the last regressor
    S = np.zeros((G, len(ys)))
    for i, e in enumerate(E):
        sc = np.zeros((G, k))
        np.add.at(sc, cl, Xw * e[:, None])
        S[:, i] = (sc @ XtXi.T)[:, j]
    V = S.T @ S * G / (G - 1) * (n - 1) / (n - k)
    return dict(b=dict(zip(ys, B[:, j])), V=pd.DataFrame(V, index=ys, columns=ys), n=n, clusters=G,
                const=dict(zip(ys, B[:, 0])) if (const and not fes) else None)


def ratio_inference(b_num, b_den, v_nn, v_dd, v_nd, chis=(-0.18, 0.86), z=1.645):
    """Ratio c = b_num / b_den: Wald tests of b_num - c0 b_den = 0 for each c0 in chis, and the Fieller set at the
    level given by z (two-sided 90% by default)."""
    c = b_num / b_den
    tests = {}
    for c0 in chis:
        se = np.sqrt(v_nn - 2 * c0 * v_nd + c0 ** 2 * v_dd)
        tests[c0] = 2 * (1 - _norm_cdf(abs(b_num - c0 * b_den) / se))
    a = b_den ** 2 - z ** 2 * v_dd
    bq = -2 * (b_num * b_den - z ** 2 * v_nd)
    cq = b_num ** 2 - z ** 2 * v_nn
    disc = bq ** 2 - 4 * a * cq
    if a > 0 and disc >= 0:
        lo, hi = sorted([(-bq - np.sqrt(disc)) / (2 * a), (-bq + np.sqrt(disc)) / (2 * a)])
        bounded = True
    else:
        lo, hi, bounded = -np.inf, np.inf, False
    return dict(c=c, lo=lo, hi=hi, bounded=bounded, p=tests)


def _norm_cdf(x):
    from math import erf, sqrt
    return 0.5 * (1 + erf(x / sqrt(2)))


def line_table(era: str, sample=None, chis=(-0.18, 0.86)):
    """Within-industry slopes (industry and year effects) of every line on advertising over business receipts, on
    one sample; they add up to the slope of the gross margin. Pass-through c = slope of operating profit before
    interest / slope of the gross margin, with Wald tests and the 90% Fieller set."""
    d = lines_panel(era) if sample is None else sample
    ys = ["gm"] + LINES[1:]
    r = joint_slopes(d, ys)
    V = r["V"]
    inf = ratio_inference(r["b"]["operating profit before interest"], r["b"]["gm"], V.loc["operating profit before interest", "operating profit before interest"],
                          V.loc["gm", "gm"], V.loc["operating profit before interest", "gm"], chis)
    rows = [dict(line=k, coef=(1.0 if k == "advertising" else r["b"][k]), se=(0.0 if k == "advertising" else np.sqrt(V.loc[k, k]))) for k in LINES]
    rows.append(dict(line="gross margin", coef=r["b"]["gm"], se=np.sqrt(V.loc["gm", "gm"])))
    out = pd.DataFrame(rows)
    out.attrs.update(n=r["n"], clusters=r["clusters"], ratio=inf, sum_check=1 + sum(r["b"][k] for k in LINES[1:]) - r["b"]["gm"])
    return out


def contest_bounds(c_total, c_adv, adv_share, c_alpha=-0.18, c_theta=0.86, c_N=1.91):
    """Contest share of a rise in gross margins. Lower: only the advertising-linked part can come from the contest
    (the rest from other sources), s_low = s(c_adv) * adv_share. Upper: all of it from the contest and less
    substitutable goods, s_high = s(c_total). With fewer contestants instead of less substitutable goods as the
    other source, s_N = (c_N - c_total) / (c_N - c_alpha). Shares are clipped to [0, 1]."""
    s = lambda c, other: float(np.clip((other - c) / (other - c_alpha), 0, 1))
    return dict(s_adv=s(c_adv, c_theta), low=s(c_adv, c_theta) * max(adv_share, 0.0), high=s(c_total, c_theta), with_N=s(c_total, c_N))


def balanced_naics_units():
    """The NAICS industries (excluding 52, 53, 55) reported in every year 2000-2023: the set of Figure 5.1."""
    n = pd.read_csv(os.path.join(ROOT, "irs_minor_2000_2023.csv"), dtype={"code": str})
    n = n[(n.GRS_RCPTS > 0) & ~n.code.str[:2].astype(int).isin([52, 53, 55])]
    full = n.groupby("code").year.nunique()
    return set(full[full == n.year.nunique()].index)


def one_basis(era: str, early=None, late=None, weights="base", units=None):
    """Headline numbers on one basis: a fixed set of industries (those with every line in both windows), with
    (i) the receipts-weighted average of the within-industry changes (the average industry) and (ii) the aggregate
    of the same industries (which adds changes in their weights). For the average industry, weighted OLS of each
    line's change on the change of advertising splits the average change into an advertising-linked part
    (slope x average change of advertising) and the rest (the constant)."""
    early, late = (early, late) if early else WINDOWS[era]
    d = lines_panel(era)
    if units is not None:
        d = d[d.unit.isin(units)]
    cols = ["gm"] + LINES
    # window means over the years in which every line is reported (2001: salaries are not reported separately),
    # so that the lines add up to the gross margin in every row of the table
    d = d.dropna(subset=cols)
    e = d[d.year.between(*early)].groupby("unit")[cols + ["receipts"]].mean()
    l = d[d.year.between(*late)].groupby("unit")[cols + ["receipts"]].mean()
    keep = e.dropna().index.intersection(l.dropna().index)
    e, l = e.loc[keep], l.loc[keep]
    D = (l[cols] - e[cols])
    D["w"] = e.receipts if weights == "base" else 0.5 * (e.receipts + l.receipts)
    avg = {k: np.average(D[k], weights=D.w) for k in cols}
    agg = {k: np.average(l[k], weights=l.receipts) - np.average(e[k], weights=e.receipts) for k in cols}
    r = joint_slopes(D.reset_index(), cols, x="advertising", fes=(), cluster=None, weights="w", const=True)
    b, a, V = r["b"], r["const"], r["V"]
    c_tot = avg["operating profit before interest"] / avg["gm"]
    c_adv = b["operating profit before interest"] / b["gm"]
    adv_part = b["gm"] * avg["advertising"]
    inf = ratio_inference(b["operating profit before interest"], b["gm"], V.loc["operating profit before interest", "operating profit before interest"],
                          V.loc["gm", "gm"], V.loc["operating profit before interest", "gm"])
    bounds = contest_bounds(c_tot, c_adv, adv_part / avg["gm"])
    return dict(era=era, industries=len(keep), average=avg, aggregate=agg, slope=b, const=a, c_total=c_tot,
                c_total_aggregate=agg["operating profit before interest"] / agg["gm"], c_adv=c_adv, c_adv_fieller=(inf["lo"], inf["hi"]),
                adv_part=adv_part, adv_share=adv_part / avg["gm"], c_rest=a["operating profit before interest"] / a["gm"], bounds=bounds)


def aggregates_br() -> pd.DataFrame:
    """Aggregate ratios over business receipts: gross margin, advertising, operating profit before interest
    (BR - TD + interest) and profit before interest including receipts other than sales ((NI + interest)/BR).
    SIC era: all industries less finance, items kept only when they equal the sum of the non-financial divisions.
    NAICS era: the minor industries reported in every year 2000-2023, excluding finance, real estate and holding
    companies (52, 53, 55); total deductions are not reported for every industry after 2018, so operating profit
    there is net income - (total receipts - business receipts) + interest."""
    W = _sic_item_totals()
    rows = []
    for y, v in W.iterrows():
        br = v.business_receipts
        rows.append(dict(year=y, era="SIC", gm=1 - v.cogs / br, adv=v.advertising / br,
                         op=(br - v.total_deductions + v.interest_paid) / br,
                         op_ni=(v.net_income - (v.total_receipts - br) + v.interest_paid) / br,
                         pre_interest_br=(v.net_income + v.interest_paid) / br))
    n = pd.read_csv(os.path.join(ROOT, "irs_minor_2000_2023.csv"), dtype={"code": str})
    n = n[(n.GRS_RCPTS > 0) & ~n.code.str[:2].astype(int).isin([52, 53, 55])]
    full = n.groupby("code").year.nunique()
    bal = full[full == n.year.nunique()].index
    m = n[n.code.isin(bal)].copy()
    frn = m.FRN_DMD_INCM.where(m.year >= 2018, m.COMP_TXBL_INCM_RFC)
    m["OP_DOM"] = (m.GRS_RCPTS - m.COMP_TOT_DED + m.INTRST_PD).where(m.COMP_TOT_DED.notna(), m.NET_INCM - frn - (m.COMP_TOT_RCPTS - m.GRS_RCPTS) + m.INTRST_PD)
    for y, v in m.groupby("year"):
        g1 = v.dropna(subset=["GRS_RCPTS", "CST_OF_GDS", "ADVRTSNG"]).sum(numeric_only=True)
        # domestic operating profit: only the industries whose deductions or foreign income are not suppressed ('d') that year
        c = v.dropna(subset=["OP_DOM"])
        g2 = c.sum(numeric_only=True)
        c3 = v.dropna(subset=["NET_INCM", "INTRST_PD"]).sum(numeric_only=True)
        rows.append(dict(year=y, era="NAICS", gm=1 - g1.CST_OF_GDS / g1.GRS_RCPTS, adv=g1.ADVRTSNG / g1.GRS_RCPTS, op=g2.OP_DOM / g2.GRS_RCPTS,
                         op_ni=g2.OP_DOM / g2.GRS_RCPTS, pre_interest_br=(c3.NET_INCM + c3.INTRST_PD) / c3.GRS_RCPTS, coverage=g2.GRS_RCPTS / v.GRS_RCPTS.sum()))
    out = pd.DataFrame(rows)
    out.attrs["balanced_industries"] = len(bal)
    return out


def where_it_went():
    """Table of the paper (RED version): the long differences of every line over business receipts for a fixed set
    of industries (50 SIC major industries, 1978-80 to 1995-97; the 129 NAICS industries reported in every year,
    2000-02 to 2021-23), split into the part that goes with the change of advertising across industries (weighted
    OLS slope times the average change of advertising) and the rest (the constant). Weights: base-period receipts."""
    out = {}
    for era, units in (("sic", None), ("naics", balanced_naics_units())):
        r = one_basis(era, units=units)
        rows = []
        for k in ["gm"] + LINES:
            rows.append(dict(line=k, change=100 * r["average"][k], adv_linked=100 * r["slope"][k] * r["average"]["advertising"],
                             rest=100 * r["const"][k], slope=r["slope"][k], aggregate=100 * r["aggregate"][k]))
        t = pd.DataFrame(rows).set_index("line")
        t.attrs.update({k: r[k] for k in ("industries", "c_total", "c_total_aggregate", "c_adv", "c_adv_fieller", "c_rest", "adv_share", "bounds")})
        out[era] = t
    return out
