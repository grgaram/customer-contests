"""Loading and cleaning of the SEC firm data, and the regressions used in Section 5.

Files (built by sec_data.py, in ../data/sec):
  sec_all_industries.csv   all annual-report filers, 2009-2024: sales, cost of goods sold,
                           SG&A, selling, advertising, operating income
  sec_panel.csv            the five market segments, with more tags per firm
"""
from __future__ import annotations

import os
import numpy as np
import pandas as pd

DATA = "../data/sec"

# Registrants dropped from the segment panel, with the reason
DROP = {
    4515: "American Airlines Inc.: subsidiary of American Airlines Group",
    1618755: "Restaurant Brands International LP: same accounts as the Inc.",
    7032: "Aramark Corp: contract food service, not a restaurant chain",
    1584509: "Aramark: contract food service, not a restaurant chain",
    943823: "Dave & Buster's Inc.: subsidiary of Dave & Buster's Entertainment",
    874691: "OSI Restaurant Partners: subsidiary of Bloomin' Brands",
    1499717: "Staffing 360 Solutions: staffing firm with a restaurant industry code",
    1491419: "LiveOne: music streaming with a restaurant industry code",
    68622: "Qwest Corp: subsidiary of Lumen",
    794323: "Level 3 Parent: subsidiary of Lumen from 2017",
    1502756: "Zayo Group LLC: subsidiary of Zayo Group Holdings",
    808461: "Grizzly Merger Sub 1: same accounts as GCI",
    1457737: "iHeartMedia Capital: radio broadcaster with a telecom industry code",
    1101239: "Equinix: data centres, not a carrier",
    1051512: "Telephone and Data Systems: parent that consolidates US Cellular",
}
SEGMENT_NAMES = {"Soft drinks": "Beverages"}          # SIC 2080 also holds beer, wine and spirits


def wins(s: pd.Series, lo: float = 0.01, hi: float = 0.99) -> pd.Series:
    return s.clip(s.quantile(lo), s.quantile(hi))


def load_all(min_sales: float = 10e6) -> pd.DataFrame:
    """All non-financial filers with sales of at least `min_sales`, with ratios to sales.
    Ratios outside plausible bounds are set to missing, then winsorised at 1% and 99%."""
    d = pd.read_csv(f"{DATA}/sec_all_industries.csv")
    d = d[(d.sales >= min_sales) & ~d.sic.between(6000, 6999)].copy()
    d["ind_year"] = d.sic.astype(str) + "_" + d.year.astype(str)
    d["firm"] = d.cik.astype(str)
    d["lsales"] = np.log(d.sales)
    for c, src, hi in [("adv_s", "advertising", 1), ("sell_s", "selling", 2), ("sga_s", "sga", 2)]:
        d[c] = d[src] / d.sales
        d.loc[~((d[c] > 0) & (d[c] < hi)), c] = np.nan
        d["l" + src] = np.log(d[src].where(d[c].notna()))
    d["gm"] = 1 - d.cogs / d.sales
    d.loc[~((d.gm > -1) & (d.gm < 1)), "gm"] = np.nan
    d["oi_s"] = d.opinc / d.sales
    d.loc[~((d.oi_s > -2) & (d.oi_s < 1)), "oi_s"] = np.nan
    for c in ["adv_s", "sell_s", "sga_s", "gm", "oi_s"]:
        d[c] = wins(d[c])
    return d


def fe_ols(d: pd.DataFrame, y: str, xs: list, group: str = "ind_year", cluster: str = "cik",
           min_cell: int = 5) -> dict:
    """OLS of y on xs with `group` fixed effects; standard errors clustered by `cluster`."""
    d = d.dropna(subset=[y] + xs)
    d = d[d.groupby(group)[y].transform("size") >= min_cell]
    Y = (d[y] - d.groupby(group)[y].transform("mean")).values
    X = np.column_stack([(d[x] - d.groupby(group)[x].transform("mean")).values for x in xs])
    XtXi = np.linalg.inv(X.T @ X)
    b = XtXi @ X.T @ Y
    e = Y - X @ b
    cl = pd.factorize(d[cluster])[0]
    G, (n, k) = cl.max() + 1, X.shape
    sums = np.zeros((G, k))
    np.add.at(sums, cl, X * e[:, None])
    V = XtXi @ (sums.T @ sums) @ XtXi * G / (G - 1) * (n - 1) / (n - k)
    return dict(coef=b, se=np.sqrt(np.diag(V)), n=n, firms=G, r2_within=1 - e @ e / (Y @ Y))


def load_segments(first: int = 2015, last: int = 2019, min_sales: float = 100e6, min_years: int = 3) -> pd.DataFrame:
    """One row per firm of the five segments: averages over `first`-`last`."""
    d = pd.read_csv(f"{DATA}/sec_panel.csv")
    d = d[~d.cik.isin(DROP) & d.year.between(first, last)].copy()
    d["segment"] = d.segment.replace(SEGMENT_NAMES)
    # two registrants with the same sales in the same segment and year: keep the first
    d = d.sort_values(["segment", "year", "cik"]).drop_duplicates(["segment", "year", "sales"])
    g = d.groupby(["segment", "cik"])
    out = g.agg(name=("name", "last"), years=("year", "size"), sales=("sales", "mean")).reset_index()
    for c in ["cogs", "sga", "selling", "advertising", "opinc"]:
        # ratio of sums over the years in which the item is reported
        num = d[d[c].notna()].groupby(["segment", "cik"])[c].sum()
        den = d[d[c].notna()].groupby(["segment", "cik"])["sales"].sum()
        out = out.merge((num / den).rename(c + "_s").reset_index(), on=["segment", "cik"], how="left")
    out = out[(out.years >= min_years) & (out.sales >= min_sales)].copy()
    out["share"] = out.sales / out.groupby("segment").sales.transform("sum")
    out["gm"] = 1 - out.cogs_s
    return out.sort_values(["segment", "sales"], ascending=[True, False]).reset_index(drop=True)


# ----------------------------------------------------------------------------------
# The life cycle: firm age from the date of the first filing with the SEC
# ----------------------------------------------------------------------------------
RATIOS = ["adv_s", "sell_s", "sga_s", "gm", "oi_s"]
AGE_BINS = [-100, 2, 5, 10, 15, 20, 1000]
AGE_NAMES = ["up to 2", "3-5", "6-10", "11-15", "16-20", "21 or more"]


def add_age(d: pd.DataFrame) -> pd.DataFrame:
    """Adds first_year (year of the firm's first filing with the SEC) and age = year - first_year.
    Filings on the SEC's system start in 1993-1996, so the age of older firms is a lower bound.
    Negative ages are fiscal years before the first filing, reported in it."""
    a = pd.read_csv(f"{DATA}/sec_first_filing.csv")
    a["first_year"] = pd.to_datetime(a.first_filing).dt.year
    d = d.merge(a[["cik", "first_year"]], on="cik", how="left")
    d["age"] = d.year - d.first_year
    d["age_group"] = pd.cut(d.age, AGE_BINS, labels=AGE_NAMES)
    return d


def age_profile(d: pd.DataFrame, ys=RATIOS, control: str = None) -> pd.DataFrame:
    """Each ratio regressed on age-group dummies (the oldest group left out) with industry-year
    fixed effects, optionally with one control. Coefficients and standard errors (by firm)."""
    d = d.copy()
    xs = []
    for nm in AGE_NAMES[:-1]:
        d["a_" + nm] = (d.age_group == nm).astype(float)
        xs.append("a_" + nm)
    rows = {}
    for y in ys:
        r = fe_ols(d, y, xs + ([control] if control else []))
        for nm, b, s in zip(AGE_NAMES[:-1], r["coef"], r["se"]):
            rows.setdefault(nm, {})[(y, "coef")], rows[nm][(y, "se")] = b, s
        rows.setdefault("firm-years", {})[(y, "coef")] = r["n"]
        rows.setdefault("firms", {})[(y, "coef")] = r["firms"]
    out = pd.DataFrame(rows).T
    out.columns = pd.MultiIndex.from_tuples(out.columns)
    return out


def add_gaps(d: pd.DataFrame, ys=RATIOS, mature_age: int = 20, min_firms: int = 3) -> pd.DataFrame:
    """Adds y_gap = y minus the mean of y among firms of the same industry and year that
    first filed at least `mature_age` years earlier."""
    d = d.copy()
    old = d[d.age >= mature_age]
    for y in ys:
        cell = old.groupby("ind_year")[y].agg(["mean", "count"])
        d[y + "_gap"] = d[y] - d.ind_year.map(cell[cell["count"] >= min_firms]["mean"])
    return d


GAP_BINS = [-100, 0, 2, 4, 6, 8, 10, 13, 20]
GAP_NAMES = ["0 or less", "1-2", "3-4", "5-6", "7-8", "9-10", "11-13", "14-20"]


def gap_by_age(d: pd.DataFrame, ys=RATIOS, first_year: int = 2004) -> pd.DataFrame:
    """Mean gap to mature firms by years since the first filing, for firms that first filed in
    `first_year` or later. A firm counts once per age group; the standard error is across firms."""
    y_ = d[(d.first_year >= first_year) & (d.age <= 20)].copy()
    y_["grp"] = pd.cut(y_.age, GAP_BINS, labels=GAP_NAMES)
    out = {}
    for y in ys:
        f = y_.dropna(subset=[y + "_gap"]).groupby(["grp", "cik"], observed=True)[y + "_gap"].mean()
        g = f.groupby(level=0, observed=True)
        out[(y, "mean")], out[(y, "se")], out[(y, "firms")] = g.mean(), g.std() / np.sqrt(g.size()), g.size()
    return pd.DataFrame(out).reindex(GAP_NAMES)


def within_firm_age(d: pd.DataFrame, ys=RATIOS, first_year: int = 2004) -> pd.DataFrame:
    """The gap to mature firms regressed on age in years with firm fixed effects: how a ratio
    changes as a given firm gets one year older, relative to mature firms of its industry."""
    y_ = d[(d.first_year >= first_year) & (d.age <= 20)]
    rows = {}
    for y in ys:
        r = fe_ols(y_, y + "_gap", ["age"], group="firm", min_cell=4)
        rows[y] = {"change per year": r["coef"][0], "std. error": r["se"][0], "firm-years": r["n"], "firms": r["firms"]}
    return pd.DataFrame(rows).T


def raw_panel() -> pd.DataFrame:
    """All non-financial filers with positive sales, without the size cut or winsorising, with
    marketing measured by selling (and marketing) expenses, or SG&A where those are not reported."""
    d = pd.read_csv(f"{DATA}/sec_all_industries.csv")
    d = d[(d.sales > 0) & ~d.sic.between(6000, 6999)].sort_values(["cik", "year"])
    a = pd.read_csv(f"{DATA}/sec_first_filing.csv")
    a["first_year"] = pd.to_datetime(a.first_filing).dt.year
    d = d.merge(a[["cik", "first_year"]], on="cik", how="left")
    d["gm"] = 1 - d.cogs / d.sales
    d["sga_s"] = d.sga / d.sales
    d["mk_s"] = d.selling.fillna(d.sga) / d.sales
    d["adv_s"] = d.advertising / d.sales
    d["oi_s"] = d.opinc / d.sales
    return d


def first_last(d: pd.DataFrame = None, first_year: int = 2004, min_years: int = 8, k: int = 3) -> pd.DataFrame:
    """One row per young firm (first filing in `first_year` or later, at least `min_years` years of
    data): medians of its first k and last k years, and the growth of its sales between them."""
    d = raw_panel() if d is None else d
    rows = []
    for cik, g in d[d.first_year >= first_year].groupby("cik"):
        if len(g) < min_years:
            continue
        e, l = g.head(k), g.tail(k)
        if e.sales.mean() < 1e6:
            continue
        row = dict(cik=cik, name=g.name.iloc[0], sic=g.sic.iloc[0], first_filing=int(g.first_year.iloc[0]),
                   growth=l.sales.mean() / e.sales.mean(), sales_last=l.sales.mean())
        for c in ("gm", "mk_s", "adv_s", "oi_s"):
            row[c + "_first"], row[c + "_last"] = e[c].median(), l[c].median()
        rows.append(row)
    return pd.DataFrame(rows)


def growth_groups(t: pd.DataFrame, cuts=(3, 10)) -> pd.DataFrame:
    """Medians of the first and last years, and the share of firms that moved in the direction the
    model predicts, by how much the firm's sales grew."""
    groups = [(f"sales grew less than {cuts[0]}-fold", t.growth < cuts[0]),
              (f"sales grew {cuts[0]}- to {cuts[1]}-fold", (t.growth >= cuts[0]) & (t.growth < cuts[1])),
              (f"sales grew at least {cuts[1]}-fold", t.growth >= cuts[1])]
    names = {"mk_s": ("marketing / sales", "fell"), "adv_s": ("advertising / sales", "fell"),
             "gm": ("gross margin", "rose"), "oi_s": ("operating margin", "rose")}
    rows = {}
    for label, keep in groups:
        s = t[keep]
        row = {"firms": len(s)}
        for c, (nm, way) in names.items():
            v = s.dropna(subset=[c + "_first", c + "_last"])
            v = v[(v[c + "_first"].abs() < 5) & (v[c + "_last"].abs() < 5)]
            moved = (v[c + "_last"] < v[c + "_first"]) if way == "fell" else (v[c + "_last"] > v[c + "_first"])
            row[(nm, "first years")], row[(nm, "last years")] = v[c + "_first"].median(), v[c + "_last"].median()
            row[(nm, f"{way} in")], row[(nm, "firms")] = moved.mean(), len(v)
        rows[label] = row
    return pd.DataFrame(rows).T


CASES = {"Electric cars: Tesla": 1318605, "Smartphones: Apple": 320193, "Graphics and AI chips: Nvidia": 1045810}


def case_series(cik: int, d: pd.DataFrame = None) -> pd.DataFrame:
    d = raw_panel() if d is None else d
    return d.loc[d.cik == cik, ["year", "sales", "gm", "sga_s", "adv_s", "oi_s"]].reset_index(drop=True)


def within_firm_profile(d: pd.DataFrame, ys=RATIOS, first_year: int = 2004) -> pd.DataFrame:
    """How a firm's gap to mature firms changes as it ages: the gap regressed on dummies for the
    years since the first filing, with firm fixed effects (the first group is left out). Unlike
    gap_by_age this compares each firm with itself, so it does not depend on which firms are
    observed at which age."""
    y_ = d[(d.first_year >= first_year) & (d.age <= 20)].copy()
    y_["grp"] = pd.cut(y_.age, GAP_BINS, labels=GAP_NAMES)
    xs = []
    for nm in GAP_NAMES[1:]:
        y_["g_" + nm] = (y_.grp == nm).astype(float)
        xs.append("g_" + nm)
    out = {}
    for y in ys:
        r = fe_ols(y_, y + "_gap", xs, group="firm", min_cell=4)
        out[(y, "mean")] = pd.Series(np.r_[0.0, r["coef"]], index=GAP_NAMES)
        out[(y, "se")] = pd.Series(np.r_[0.0, r["se"]], index=GAP_NAMES)
        out[(y, "firms")] = pd.Series(r["firms"], index=GAP_NAMES)
    return pd.DataFrame(out)


# ----------------------------------------------------------------------------------
# Four industries that were born or grew fast (sec_data.py, step "cases")
# ----------------------------------------------------------------------------------
def load_cases(last: int = 2025) -> pd.DataFrame:
    """Annual figures of the main firms of four industries, in each firm's reporting currency.
    Ratios to sales are missing where sales are not positive. `selling_year` marks the years in
    which the firm sells: sales of at least 10 million in its currency and at least 0.1% of its
    largest sales. Before that the ratios to sales mean little."""
    d = pd.read_csv(f"{DATA}/sec_industry_cases.csv")
    d = d[d.year <= last].sort_values(["industry", "firm", "year"]).copy()
    ok = d.sales > 0
    d["gm"] = np.where(d.gross.notna(), d.gross / d.sales, 1 - d.cogs / d.sales)
    d["mk_s"] = d.selling.fillna(d.sga) / d.sales
    d["rd_s"] = d.rd / d.sales
    d["oi_s"] = d.opinc / d.sales
    for c in ("gm", "mk_s", "rd_s", "oi_s"):
        d.loc[~ok, c] = np.nan
    d["selling_year"] = (d.sales >= 1e7) & (d.sales >= 0.001 * d.groupby("firm").sales.transform("max"))
    return d


def case_table(d: pd.DataFrame, k: int = 3) -> pd.DataFrame:
    """One row per firm: the years in which it sells, how much its sales grew, how many of those
    years ended with an operating loss, the first year with an operating profit, and the medians
    of its first k and last k selling years."""
    rows = []
    for (ind, firm), g in d[d.selling_year].groupby(["industry", "firm"], sort=False):
        o = g.dropna(subset=["opinc"])
        e, l = g.head(k), g.tail(k)
        first = o.loc[o.opinc > 0, "year"]
        row = {"industry": ind, "firm": firm, "years": f"{int(g.year.min())}-{int(g.year.max())}",
               "sales grew, times": l.sales.mean() / e.sales.mean(),
               "years with an operating loss": int((o.opinc < 0).sum()), "of": len(o),
               "first operating profit": int(first.min()) if len(first) else None}
        for c, nm in (("oi_s", "operating margin"), ("mk_s", "marketing / sales"), ("gm", "gross margin")):
            row[nm + ", first years"], row[nm + ", last years"] = e[c].median(), l[c].median()
        rows.append(row)
    return pd.DataFrame(rows).set_index(["industry", "firm"])


def industry_growth(min_firms: int = 8, min_years: int = 10) -> pd.DataFrame:
    """Four-digit industries by the average growth of their sales: share of firms with an operating
    loss, median operating margin, marketing over sales and gross margin (all non-financial filers,
    2010 to 2024; growth is that of the firms present in two consecutive years)."""
    raw = raw_panel()
    raw = raw[raw.sales >= 1e6].copy()
    raw["mk"] = raw.selling.fillna(raw.sga)
    raw["lag_sales"] = raw.groupby("cik").sales.shift(1)
    raw.loc[raw.groupby("cik").year.diff() != 1, "lag_sales"] = np.nan

    def agg(g):
        a, o, c, m = g.dropna(subset=["lag_sales"]), g.dropna(subset=["opinc"]), g.dropna(subset=["cogs"]), g.dropna(subset=["mk"])
        return pd.Series({"firms": len(g), "growth": np.log(a.sales.sum() / a.lag_sales.sum()) if len(a) >= 5 else np.nan,
                          "share of firms with an operating loss": (o.opinc < 0).mean() if len(o) >= 5 else np.nan,
                          "median operating margin": (o.opinc / o.sales).median() if len(o) >= 5 else np.nan,
                          "marketing / sales": m.mk.sum() / m.sales.sum() if len(m) >= 5 else np.nan,
                          "gross margin": 1 - c.cogs.sum() / c.sales.sum() if len(c) >= 5 else np.nan})
    ind = raw.groupby(["sic", "year"]).apply(agg).reset_index()
    ind = ind[ind.firms >= min_firms]
    out = ind.groupby("sic").mean(numeric_only=True).drop(columns="year")
    out["years"] = ind.groupby("sic").size()
    return out[out.years >= min_years]


# ----------------------------------------------------------------------------------
# Size of the four markets (public files in ../data/markets, see README)
# ----------------------------------------------------------------------------------
MARKET_SOURCES = {
    "Electric cars": "world sales of electric cars (IEA, via Our World in Data)",
    "Smartphones": "share of US households that use a smartphone (Our World in Data)",
    "Computers and chips": "share of US households with a computer (Comin and Hobijn, via Our World in Data)",
    "Ride-hailing and delivery": "app-based (high-volume) for-hire trips per day in New York City (NYC TLC)",
}


def load_markets(last: int = 2025) -> pd.DataFrame:
    """One row per industry and year: the size of the market and its growth (log change per year;
    over gaps between observations, the average per year)."""
    base = os.path.join(os.path.dirname(DATA), "markets")
    ev = pd.read_csv(os.path.join(base, "electric-car-sales.csv"))
    ev = ev[ev.entity == "World"][["year", "ev_sales"]].rename(columns={"ev_sales": "size"})
    tech = pd.read_csv(os.path.join(base, "technology-adoption-by-households-in-the-united-states.csv"))
    col = tech.columns[-1]
    phone = tech[tech.entity == "Smartphone usage"][["year", col]].rename(columns={col: "size"})
    comp = tech[tech.entity == "Computer"][["year", col]].rename(columns={col: "size"})
    tlc = pd.read_csv(os.path.join(base, "data_reports_monthly.csv"), dtype=str)
    tlc = tlc[tlc["License Class"] == "FHV - High Volume"].copy()
    tlc["year"] = tlc["Month/Year"].str[:4].astype(int)
    tlc["size"] = pd.to_numeric(tlc["Trips Per Day"].str.replace(",", ""), errors="coerce")
    months = tlc.groupby("year").size()
    ride = tlc.groupby("year")["size"].mean().loc[months[months == 12].index].reset_index()
    out = []
    for ind, s in (("Electric cars", ev), ("Smartphones", phone), ("Computers and chips", comp), ("Ride-hailing and delivery", ride)):
        s = s.sort_values("year")
        s = s[s.year <= last].copy()
        s["growth"] = np.log(s["size"]).diff() / s.year.diff()
        s["industry"] = ind
        out.append(s)
    return pd.concat(out, ignore_index=True)[["industry", "year", "size", "growth"]]


def market_and_margins(cases: pd.DataFrame, markets: pd.DataFrame) -> pd.DataFrame:
    """Market growth next to the median operating margin and the share of firms with an operating
    loss among the case firms of the industry that sell in that year."""
    c = cases[cases.selling_year & cases.oi_s.notna()]
    agg = c.groupby(["industry", "year"]).agg(firms=("firm", "size"), median_margin=("oi_s", "median"),
                                              losing=("oi_s", lambda v: (v < 0).mean())).reset_index()
    lead = c[c.firm.isin(LEADERS.values())][["industry", "firm", "year", "oi_s"]].rename(columns={"firm": "leader", "oi_s": "leader_margin"})
    lead = lead[lead.apply(lambda r: LEADERS.get(r.industry) == r.leader, axis=1)]
    out = markets.merge(agg, on=["industry", "year"], how="outer").merge(lead, on=["industry", "year"], how="outer")
    return out[out.year >= 2007].sort_values(["industry", "year"]).reset_index(drop=True)


LEADERS = {"Electric cars": "Tesla", "Smartphones": "Apple", "Computers and chips": "Nvidia", "Ride-hailing and delivery": "Uber"}


def ev_path(start: int = 2011, fade_years: int = 10, years_after: int = 40):
    """Quarterly number of buyers of electric cars for the model: world sales of electric cars (IEA via Our
    World in Data) from `start` to 2025, after which yearly growth falls linearly from its 2025 rate to
    zero over `fade_years` years. Log levels are interpolated between years. Returns (time in years,
    H normalised to its final level, yearly sales)."""
    ev = pd.read_csv(os.path.join(os.path.dirname(DATA), "markets", "electric-car-sales.csv"))
    w = ev[ev.entity == "World"].set_index("year").ev_sales.astype(float)
    years = list(range(start, int(w.index.max()) + 1))
    lv = list(np.log(w.loc[years].values))
    g_last = lv[-1] - lv[-2]
    for k in range(1, years_after + 1):
        lv.append(lv[-1] + max(g_last * (1 - k / fade_years), 0.0))
    lv = np.array(lv)
    yrs = np.arange(start, start + len(lv))
    tq = np.arange(start, yrs[-1], 0.25)
    H = np.exp(np.interp(tq, yrs, lv))
    return tq, H / H[-1], w


def rent_dissipation(min_firms: int = 5, min_sales: float = 10e6) -> pd.DataFrame:
    """Gross margin and gross margin net of marketing on marketing over sales: across four-digit industries
    (medians of firm-years 2009-2024, industries with at least `min_firms` firms reporting the item;
    robust standard errors) and within industries (firm-years with industry-year effects, standard errors
    clustered by firm). Marketing is selling expenses, SG&A, or advertising."""
    import jmp_demand as dm
    d = raw_panel()
    d = d[d.sales >= min_sales].copy()
    d["sell_s"] = d.selling / d.sales
    for c in ("gm", "sga_s", "sell_s", "adv_s", "oi_s"):
        lo, hi = d[c].quantile([0.01, 0.99])
        d[c] = d[c].clip(lo, hi)

    def ols(y, x):
        X = np.c_[np.ones(len(x)), x]
        A = np.linalg.inv(X.T @ X)
        b = A @ X.T @ y
        e = y - X @ b
        V = A @ (X.T * e ** 2) @ X @ A * len(y) / (len(y) - 2)
        return b[1], float(np.sqrt(V[1, 1]))

    rows = []
    for mk, name in (("sell_s", "selling expenses"), ("sga_s", "SG&A"), ("adv_s", "advertising")):
        s = d.dropna(subset=["gm", mk])
        t = s.groupby("sic").agg(firms=("cik", "nunique"), gm=("gm", "median"), mk=(mk, "median"))
        t = t[t.firms >= min_firms]
        t["oi"] = s.groupby("sic").oi_s.median().reindex(t.index)
        b1, s1 = ols(t.gm.values, t.mk.values)
        b2, s2 = ols((t.gm - t.mk).values, t.mk.values)
        tt = t.dropna(subset=["oi"])
        b3, s3 = ols(tt.oi.values, tt.mk.values)
        rows.append({"marketing": name, "comparison": "across industries", "gross margin": b1, "se1": s1,
                     "gross margin less marketing": b2, "se2": s2, "operating margin": b3, "se3": s3, "observations": len(t)})
        s = s.assign(iy=s.sic.astype(str) + "_" + s.year.astype(str), net=s.gm - s[mk])
        r1 = dm.fe_reg(s, "gm", [mk], "iy", "year", cluster="cik")
        r2 = dm.fe_reg(s, "net", [mk], "iy", "year", cluster="cik")
        r3 = dm.fe_reg(s.dropna(subset=["oi_s"]), "oi_s", [mk], "iy", "year", cluster="cik")
        rows.append({"marketing": name, "comparison": "within industries", "gross margin": r1["coef"][0], "se1": r1["se"][0],
                     "gross margin less marketing": r2["coef"][0], "se2": r2["se"][0], "operating margin": r3["coef"][0], "se3": r3["se"][0],
                     "observations": r1["n"]})
    return pd.DataFrame(rows).set_index(["marketing", "comparison"])
