"""Section 3.2 (two facts about size), Section 4.1 (data) and Online Appendix O.2.3 (other tests).

Listed firms (annual reports filed with the SEC, 2009-2024), two changes in how decisive marketing is, the Economic Censuses, and
price sensitivity in scanner data. (Parts 3 and 4 of earlier versions, growth across industries and manufacturing, are not used.)"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE)); os.chdir(os.path.dirname(HERE))
import time
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import jmp_data as jd, jmp_listed as jls, jmp_tax as jt, jmp_tests16 as t16, jmp_loyal as jl
import jmp_baseline as b

T0 = time.time()
P = b.P
DATA = os.path.join(os.path.dirname(os.path.dirname(HERE)), "data")
pd.set_option("display.width", 220)


def robust_slope(y, x):
    """OLS of y on a constant and x, heteroskedasticity-robust standard error (as in the earlier rounds: no small-sample factor)."""
    X = np.column_stack([np.ones(len(x)), x]); bb = np.linalg.lstsq(X, y, rcond=None)[0]
    e = y - X @ bb; A = np.linalg.inv(X.T @ X); V = A @ (X.T * e ** 2) @ X @ A
    return float(bb[1]), float(np.sqrt(V[1, 1]))


# ---------------------------------------------------------------------------------------------------------------------
print("== 1. Listed firms, annual reports 2009-2024 (Section 5, data; Section 5.1, two facts about size)")
d = jd.load_all()
adv, sel = d[d.adv_s.notna()], d[d.sell_s.notna()]
print(f" firm-years {len(d):,}, firms {d.cik.nunique():,}, years {d.year.min()}-{d.year.max()}")
print(f" [Sec. 5, data] advertising over sales, all firms that report it together: {adv.advertising.sum() / adv.sales.sum():.1%} (paper 2.6%); selling expenses {sel.selling.sum() / sel.sales.sum():.1%} (paper 12.9%)")
for lab, y, paper in (("log advertising on log sales", "ladvertising", "1.03 (0.02)"), ("log selling expenses on log sales", "lselling", "0.95 (0.01)"),
                      ("gross margin on log sales", "gm", "half a point for 2.7 times the sales")):
    r = jd.fe_ols(d, y, ["lsales"], group="ind_year")
    extra = f"; a firm with 2.7 times the sales: {100 * r['coef'][0] * np.log(2.7):+.2f} points of gross margin" if y == "gm" else ""
    print(f" [Sec. 5.1] {lab}, industry-year effects: {r['coef'][0]:.4f} ({r['se'][0]:.4f}), {r['n']:,} firm-years of {r['firms']:,} firms (paper {paper}){extra}")

# ---------------------------------------------------------------------------------------------------------------------
print("\n== 2. Margins and selling expenses across and within four-digit industries (Section 5.3, Online Appendix O.4)")
RD = jd.rent_dissipation()
print(RD.round(3).to_string())
a, w = RD.loc[("selling expenses", "across industries")], RD.loc[("selling expenses", "within industries")]
print(f" [Sec. 5.3, O.4] across industries, gross margin per point of selling expenses: {a['gross margin']:.2f} ({a.se1:.2f}) (paper 0.82 (0.21)); operating margin {a['operating margin']:.2f} ({a.se3:.2f}) (paper -0.62 (0.16)); {int(a.observations)} industries")
print(f" [Sec. 5.3, O.4] within industries (industry-year effects): {w['gross margin']:.2f} ({w.se1:.2f}) (paper 0.31 (0.03)); {int(w.observations):,} firm-years")
print(f" [Sec. 5.3, O.4] model, between any two firms of an industry: -(theta-1)(1-alpha)/(theta alpha) = {-(P.theta - 1) * (1 - P.alpha) / (P.theta * P.alpha):.2f} (paper -0.38)")

# ---------------------------------------------------------------------------------------------------------------------
print("\n== 5. Two changes in how decisive marketing is (Section 5.3, Online Appendix O.4)")
A = jls.att_test()
print(f" App Tracking Transparency (2021): {A['firms']} advertisers, {A['digital']} digital ({A['named']} name the change in their reports); 2022-24 against 2017-20, firm and year effects")
for k, lab in (("adv", "advertising over sales"), ("gm", "gross margin"), ("opm", "operating margin")):
    print(f"    {lab}: {A[k][0]:+.4f} ({A[k][1]:.4f}), {A[k][2]:,} firm-years")
print(f" [O.4] advertising of the exposed firms moved by {100 * A['adv'][0]:+.1f} points of sales: not enough to test the mechanism (margins: no significant change)")
Dg = jls.drug_test()
print(f" Guidance of 1997 on broadcast drug advertising: {Dg['drug_firms']} listed drug firms against other advertisers, 1998-2005 against 1990-96, firm and year effects")
for k, lab in (("adv", "advertising over sales"), ("gm", "gross margin"), ("sga_xrd", "SG&A excluding R&D"), ("opm", "operating margin")):
    print(f"    {lab}: {Dg[k][0]:+.4f} ({Dg[k][1]:.4f}), {Dg[k][2]:,} firm-years")
print(f" [O.4] advertising of drug firms: {100 * Dg['adv'][0]:+.1f} points of sales ({100 * Dg['adv'][1]:.1f}): no measurable change")

# ---------------------------------------------------------------------------------------------------------------------
print("\n== 6. Four-firm concentration ratios of the Economic Censuses, 2002-2022, on the industries of the tax data (Online Appendix O.4)")
c = pd.read_csv(t16.CENSUS, dtype={"code": str})
cr = c.pivot(index="code", columns="year", values="cr4")
cols = ["gm"] + jt.LINES
short = {"gm": "gross margin", "advertising": "advertising", "operating profit before interest": "operating profit"}
print(f" census years: {sorted(int(v) for v in cr.columns)}; industries matched in any year: {len(cr)}")
print(" change of each line (points of receipts) per 100 points of the concentration ratio, receipts-weighted; standard errors in parentheses")
for lab, y0, y1, early, late, drop in (("2002-2017", 2002, 2017, (2001, 2003), (2016, 2018), ()), ("2002-2012", 2002, 2012, (2001, 2003), (2011, 2013), ()),
                                       ("2007-2017", 2007, 2017, (2006, 2008), (2016, 2018), ()), ("2012-2017", 2012, 2017, (2011, 2013), (2016, 2018), ()),
                                       ("2017-2022, no retail or information", 2017, 2022, (2016, 2018), (2021, 2023), ("44", "45", "51")),
                                       ("2002-2022, no retail or information", 2002, 2022, (2001, 2003), (2021, 2023), ("44", "45", "51"))):
    D = t16.changes(early, late).join(((cr[y1] - cr[y0]) / 100).dropna().rename("dcr4"), how="inner")
    D = D[~D.index.str[:2].isin(drop)]
    for wl, wt in (("weighted", "w"), ("unweighted", "one")):
        r = jt.joint_slopes(D.assign(one=1.0).reset_index().rename(columns={"index": "unit"}), cols, x="dcr4", fes=(), cluster=None, weights=wt, const=True)
        txt = ", ".join(f"{short[k]} {100 * r['b'][k]:+.1f} ({100 * np.sqrt(r['V'].loc[k, k]):.1f})" for k in short)
        tmax = max(abs(r["b"][k]) / np.sqrt(r["V"].loc[k, k]) for k in short)
        print(f"    {lab:38s} {wl:10s} {r['n']:3d} industries: {txt}; largest |t| {tmax:.2f}")
print(" [O.4] paper: unrelated to the changes of margins, advertising and profits (no stable sign or significance across windows)")

# ---------------------------------------------------------------------------------------------------------------------
print("\n== 7. Price sensitivity in scanner data and advertising (Online Appendix O.4)")
# Category estimates of Atalay, Frost, Sorensen, Sullivan and Zhu (2026), Nielsen 2006-2018, matched to the industries of the tax data
TB = os.path.join(DATA, "dopper", "tables")
MAP = {  # industry of the tax data (NAICS of the maker) -> product markets
    "311115": ["Cereal - Ready To Eat"],
    "311300": ["Candy-Chocolate", "Gum-Chewing-Sugarfree"],
    "311400": ["Entrees - Italian - 1 Food - Frozen", "Entrees - Mexican - 1 Food - Frozen", "Entrees - Poultry - 1 Food - Frozen",
               "Pizza-Frozen", "Frozen/Refrigerated Breakfasts", "Fruit Drinks & Juices-Cranberry", "Fruit Juice-Remaining",
               "Fruit-Dried And Snacks", "Soup-Canned", "Spaghetti/Marinara Sauce", "Tomatoes - Remaining - Canned",
               "Vegetables - Potatoes - Frozen/Refrigerated", "Desserts - Rts Single Servings - Canned", "Dry Dinners - Pasta",
               "Soup Mixes - Dry & Bases"],
    "311500": ["Cheese - Cottage", "Cheese - Natural - American Cheddar", "Cheese - Shredded", "Dairy-Flavored Milk-Refrigerated",
               "Dairy-Milk-Refrigerated", "Ice Cream - Bulk", "Frozen Novelties", "Yogurt-Refrigerated"],
    "311615": ["Bacon-Refrigerated", "Frankfurters-Refrigerated", "Fresh Meat", "Lunchmeat-Deli Pouches-Refrigerated",
               "Lunchmeat-Sliced-Refrigerated", "Sausage-Breakfast", "Sausage-Dinner"],
    "311800": ["Bakery - Bread - Fresh", "Bakery-Breakfast Cakes/Sweet Rolls-Fresh", "Bakery-Buns-Fresh", "Bakery-Cakes-Fresh",
               "Bakery-Doughnuts-Fresh", "Bakery-Muﬃns-Fresh", "Bakery-Rolls-Fresh", "Cookies", "Crackers - Flavored Snack",
               "Crackers - Sandwich & Snack Packs", "Mexican Tortillas", "Pasta - Macaroni", "Pasta-Spaghetti"],
    "311900": ["Snacks - Health Bars & Sticks", "Snacks - Potato Chips", "Snacks - Pretzel", "Snacks - Remaining", "Snacks - Tortilla Chips",
               "Nuts - Bags", "Ground And Whole Bean Coﬀee", "Salad Dressing - Liquid", "Mexican Sauce", "Spreads-Remaining",
               "Granola & Yogurt Bars", "Rice - Mixes", "Soft Drinks - Powdered"],
    "312110": ["Soft Drinks - Carbonated", "Soft Drinks - Low Calorie", "Water-Bottled", "Tea - Liquid"],
    "312120": ["Beer", "Light Beer (Low Calorie/Alcohol)"],
    "312135": ["Wine-Domestic Dry Table"],
    "322200": ["Paper Towels", "Toilet Tissue", "Disposable Dishes"],
    "325600": ["Detergents - Heavy Duty - Liquid"],
}
ind = {m: k for k, v in MAP.items() for m in v}


def wild(df, y, x, cluster="unit", boot=1999, seed=0):
    """OLS of y on a constant and x, standard errors clustered by industry, wild cluster bootstrap p-value (Rademacher, null imposed)."""
    df = df.dropna(subset=[y, x])
    X = np.column_stack([np.ones(len(df)), df[x].values]); Y = df[y].values
    XtXi = np.linalg.inv(X.T @ X); bb = XtXi @ X.T @ Y; r = Y - X @ bb
    g = pd.factorize(df[cluster])[0]; G = g.max() + 1
    S = np.zeros((G, 2)); np.add.at(S, g, X * r[:, None]); V = XtXi @ S.T @ S @ XtXi * G / (G - 1)
    rng = np.random.default_rng(seed)
    X0 = np.delete(X, 1, axis=1); b0 = np.linalg.lstsq(X0, Y, rcond=None)[0]; r0 = Y - X0 @ b0
    t0 = bb[1] / np.sqrt(V[1, 1]); ts = []
    for _ in range(boot):
        ww = rng.choice([-1.0, 1.0], G)[g]; Yb = X0 @ b0 + r0 * ww
        bx = XtXi @ X.T @ Yb; rb = Yb - X @ bx
        Sb = np.zeros((G, 2)); np.add.at(Sb, g, X * rb[:, None]); Vb = XtXi @ Sb.T @ Sb @ XtXi * G / (G - 1)
        ts.append(bx[1] / np.sqrt(Vb[1, 1]))
    return float(bb[1]), float(np.sqrt(V[1, 1])), float(np.mean(np.abs(ts) >= abs(t0))), len(df), int(G)


try:
    el = pd.read_csv(os.path.join(TB, "atalay_elasticities.csv")).merge(pd.read_csv(os.path.join(TB, "atalay_markups.csv")), on="market")
    el["unit"] = el.market.map(ind)
    assert el.unit.notna().all(), el.market[el.unit.isna()].tolist()
    el["dlog_el"] = np.log(-el.ew2018) - np.log(-el.ew2006)                     # change of log price sensitivity (revenue-weighted elasticity)
    el["dlog_el_0614"] = np.log(-el.ew2014) - np.log(-el.ew2006); el["dlog_el_1018"] = np.log(-el.ew2018) - np.log(-el.ew2010)
    el["dlog_el_avg"] = np.log(-(el.ew2014 + el.ew2018) / 2) - np.log(-(el.ew2006 + el.ew2010) / 2)
    D1 = t16.changes((2006, 2008), (2016, 2018))[["advertising"]]
    D2 = t16.changes((2006, 2010), (2014, 2018))[["advertising"]].rename(columns={"advertising": "adv_0610_1418"})
    el = el.join(D1, on="unit").join(D2, on="unit")
    print(f" product markets {len(el)}, industries that make them {el.unit.nunique()} (paper 12); price sensitivity falls in {int((el.dlog_el < 0).sum())} of {len(el)}, mean change of its logarithm {el.dlog_el.mean():+.3f}")
    s, se, p, n, G = wild(el, "dlog_el", "advertising")
    print(f" [O.4] change of log price sensitivity 2006-2018 on the change of advertising over receipts (2006-08 to 2016-18): {s:.1f} ({se:.1f}), wild-bootstrap p = {p:.3f}, {n} markets, {G} industries (paper p = 0.02)")
    for lab, y, x in (("2006 to 2014", "dlog_el_0614", "advertising"), ("2010 to 2018", "dlog_el_1018", "advertising"),
                      ("averages 2014-18 against 2006-10, advertising of the same years", "dlog_el_avg", "adv_0610_1418"),
                      ("2006 to 2018, advertising 2006-10 to 2014-18", "dlog_el", "adv_0610_1418")):
        s, se, p, n, G = wild(el, y, x)
        print(f"    other years, {lab}: {s:.1f} ({se:.1f}), wild-bootstrap p = {p:.3f}")
    print(" [O.4] paper: larger where makers raised their advertising from 2006 to 2018, but not over other years")
except FileNotFoundError as err:
    print(" NOT REPRODUCIBLE FROM DISK: the scanner-data tables are missing:", err)

print(f"\ndone: r04_other_evidence ({time.time() - T0:.0f} seconds)")
