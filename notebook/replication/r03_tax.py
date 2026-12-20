"""Replication, tax data (IRS Statistics of Income): Section 5.2 and Table 3 of the paper, the real-rate accounting of
Section 3.5, and Sections O.1 (identities), O.3 (Table O.1) and O.7 (Table O.3 and the paragraphs after it) of the online
appendix.

Run from the notebook folder:  python -I replication/r03_tax.py [--figures]      (or %run replication/r03_tax.py)
--figures also redraws notebook/figures/tax_aggregates.pdf (Figure O.2).
Data: data/irs/irs_sic_analysis.csv (1978-1997), data/irs/irs_minor_2000_2023.csv (2000-2023), data/rates_raw_r24/ (ten-year
Treasury yield, CPI, TIPS), data/sec/sec_all_industries.csv and data/sec/raw_r23_frames/ (listed firms).
The reference values of the model come from jmp_baseline (x 0.79, delta 0.017, alpha 0.62, theta 2.66)."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); NB = os.path.dirname(HERE)
sys.path.insert(0, NB); os.chdir(NB)
import warnings; warnings.filterwarnings("ignore")
import json, glob
import numpy as np, pandas as pd
from scipy.optimize import brentq
import jmp_tax as jt, jmp_data as jd, jmp_baseline as b

pd.set_option("display.width", 250)
OP = "operating profit before interest"
ERA = {"sic": "1978-1997", "naics": "2000-2023"}
C = b.chis()
REFS = dict(lasting=C["alpha"], passing=C["alpha_pass"], theta=C["theta"], theta_pass=C["theta_pass"], Z=C["Z"])
YS = ["gm"] + jt.LINES
RECLASSIFIED = [35, 36, 37, 64]          # transportation, communication, utilities, business services (SIC columns)
DED = ['cogs', 'officers', 'salaries', 'repairs', 'bad_debts', 'rent_paid', 'taxes_paid', 'interest_paid', 'contributions',
       'amortization', 'depreciation', 'depletion', 'advertising', 'pension', 'benefits', 'net_loss_noncap', 'other_deductions']


def head(t):
    print("\n" + "=" * 110 + "\n" + t + "\n" + "=" * 110)


def ratio(d, num=OP, den="gm", x="advertising", fes=("unit", "year"), cluster="unit", weights=None, controls=()):
    """chi_hat = slope of num on x / slope of den on x, Fieller set and Wald p-values at the reference values."""
    cols = list(dict.fromkeys([num, den, x] + list(controls)))
    d = d.dropna(subset=cols + list(fes) + ([cluster] if cluster else []) + ([weights] if weights else [])).copy()
    if controls:                       # partial the controls out after the fixed effects
        Z = jt._demean(d, cols, fes) if fes else d[cols].astype(float)
        Cm = Z[list(controls)].values
        for c in (num, den, x):
            Z[c] = Z[c].values - Cm @ np.linalg.lstsq(Cm, Z[c].values, rcond=None)[0]
        Z[cluster] = d[cluster].values
        r = jt.joint_slopes(Z, [num, den], x=x, fes=(), cluster=cluster)
    else:
        r = jt.joint_slopes(d, [num, den], x=x, fes=fes, cluster=cluster, weights=weights)
    V = r["V"]
    inf = jt.ratio_inference(r["b"][num], r["b"][den], V.loc[num, num], V.loc[den, den], V.loc[num, den], chis=tuple(REFS.values()))
    return dict(b_den=r["b"][den], se_den=np.sqrt(V.loc[den, den]), b_num=r["b"][num], se_num=np.sqrt(V.loc[num, num]), chi=inf["c"], lo=inf["lo"], hi=inf["hi"],
                bounded=inf["bounded"], p={k: inf["p"][v] for k, v in REFS.items()}, n=r["n"], clusters=r["clusters"])


def fmt(r, ps=True):
    s = (f"gross margin {r['b_den']:+.2f} ({r['se_den']:.2f})  profit {r['b_num']:+.2f} ({r['se_num']:.2f})  chi_hat {r['chi']:+.2f}  90% set "
         + (f"[{r['lo']:+.2f}, {r['hi']:+.2f}]" if r["bounded"] else "unbounded") + f"  n={r['n']} ({r['clusters']} ind.)")
    if ps:
        p = r["p"]; s += f"  p: contest lasting {p['lasting']:.3f}, passing {p['passing']:.3f}, theta {p['theta']:.4f}, Z {p['Z']:.4f}"
    return s


def net_income_rows(era):
    """Net income plus interest paid over business receipts (the profit concept that includes receipts other than sales)."""
    if era == "sic":
        s = pd.read_csv(os.path.join(jt.ROOT, "irs_sic_analysis.csv"))
        s = s.drop(columns=[c for c in ("unit",) if c in s]).rename(columns={"col": "unit"})
        s["ni_pre_br"] = (s.net_income + s.interest_paid) / s.business_receipts
        s["other_receipts_br"] = (s.total_receipts - s.business_receipts) / s.business_receipts
        return s[["unit", "year", "ni_pre_br", "other_receipts_br"]]
    n = pd.read_csv(os.path.join(jt.ROOT, "irs_minor_2000_2023.csv"), dtype={"code": str})
    n = n.drop(columns=[c for c in ("unit",) if c in n]).rename(columns={"code": "unit"})
    n = n[n.GRS_RCPTS > 0]
    n["ni_pre_br"] = (n.NET_INCM + n.INTRST_PD) / n.GRS_RCPTS
    n["other_receipts_br"] = (n.COMP_TOT_RCPTS - n.GRS_RCPTS) / n.GRS_RCPTS
    return n[["unit", "year", "ni_pre_br", "other_receipts_br"]]


PAN = {e: jt.lines_panel(e) for e in ("sic", "naics")}                     # all industry-years
T3 = {e: PAN[e].dropna(subset=YS).reset_index(drop=True) for e in PAN}     # the samples of Table 3
print("baseline:", dict(x=b.X, delta=b.DELTA, alpha=b.ALPHA, theta=b.THETA, beta=b.BETA), " reference values:", {k: round(v, 3) for k, v in REFS.items()})

# ====================================================================================================== O.1 identities
head("O.1  Accounting identities of the tax tables")
s = pd.read_csv(os.path.join(jt.ROOT, "irs_sic_analysis.csv"))
s = s.merge(T3["sic"][["unit", "year"]].assign(t3=True), left_on=["col", "year"], right_on=["unit", "year"], how="left", suffixes=("", "_t3"))
T = s[s.t3.fillna(False).astype(bool)].copy()
gap = T.total_deductions - T[[k for k in DED if k in T.columns]].fillna(0).sum(axis=1)
print(f"O.1  1978-1997: industry-years of Table 3: {len(T)}; deduction items (with cost of goods sold and advertising) add up to total deductions in "
      f"{int((gap.abs() <= np.maximum(3, 1e-5 * T.total_deductions.abs())).sum())} of {len(T)}; with one value filled or a second reading: {int((~T.status.isin(['exact', 'xls'])).sum())}")
m = T.dropna(subset=["total_receipts", "total_deductions"])
g1 = m.total_receipts - m.total_deductions - m.receipts_less_deductions
print(f"O.1  total receipts less total deductions = published line: both read in {int(m.receipts_less_deductions.notna().sum())}, equal in "
      f"{int((g1.abs() <= np.maximum(3, 1e-5 * m.total_receipts)).sum())}")
m2 = T.dropna(subset=["total_receipts", "total_deductions", "net_income"])
rr = (m2.net_income - (m2.total_receipts - m2.total_deductions + m2.constructive.fillna(0) - m2.taxexempt_interest.fillna(0))).abs() / m2.total_receipts
print(f"O.1  net income = that line + income attributed from foreign corporations - tax-exempt interest, within 0.1% of receipts: {int((rr <= 1e-3).sum())} of {len(m2)}")
n = pd.read_csv(os.path.join(jt.ROOT, "irs_minor_2000_2023.csv"), dtype={"code": str})
n = n[(n.GRS_RCPTS > 0) & ~n.code.str[:2].astype(int).isin([52, 53, 55])].copy()
n = n.merge(T3["naics"][["unit", "year"]].assign(t3=True), left_on=["code", "year"], right_on=["unit", "year"], how="left")
N = n[n.t3.fillna(False).astype(bool)].copy(); N["td_pub"] = N.COMP_TOT_DED.notna()
tab = N.groupby("year").agg(n=("code", "size"), published=("td_pub", "sum")); tab["constructed"] = tab.n - tab.published
print(f"O.1  2000-2023: industry-years of Table 3: {len(N)} ({N.code.nunique()} industries); total deductions published in {int(N.td_pub.sum())}, operating profit constructed in {int((~N.td_pub).sum())}:",
      tab.constructed[tab.constructed > 0].to_dict())
Pn = N[N.td_pub].copy(); frn = Pn.FRN_DMD_INCM.where(Pn.year >= 2018, Pn.COMP_TXBL_INCM_RFC)
r2 = (Pn.NET_INCM - (Pn.COMP_TOT_RCPTS - Pn.COMP_TOT_DED) - frn.fillna(0)).abs() / Pn.COMP_TOT_RCPTS
print(f"O.1  net income = total receipts - total deductions + income attributed from foreign corporations, within 0.1% of receipts: {int((r2 <= 1e-3).sum())} of {len(Pn)}")
op_td = Pn.GRS_RCPTS - Pn.COMP_TOT_DED + Pn.INTRST_PD; op_ni = Pn.NET_INCM - frn - (Pn.COMP_TOT_RCPTS - Pn.GRS_RCPTS) + Pn.INTRST_PD
dd = ((op_td - op_ni) / Pn.GRS_RCPTS).dropna()
print(f"O.1  the two constructions of operating profit where both exist (n={len(dd)}): within 0.1% of receipts in {(dd.abs() <= 1e-3).mean():.1%}; largest gap {100 * dd.abs().max():.1f} points")
PUB = N[["code", "year", "td_pub"]].rename(columns={"code": "unit"})

# ====================================================================================================== Table 3
head("Table 3  Where an advertising-linked rise in gross margins goes (industry and year effects, clustered by industry)")
for era in ("sic", "naics"):
    lt = jt.line_table(era, chis=tuple(REFS.values())); inf = lt.attrs["ratio"]
    print(f"\nTable 3, {ERA[era]}: industry-years {lt.attrs['n']} ({lt.attrs['clusters']} industries); the lines add up to the gross margin (gap {lt.attrs['sum_check']:.1e})")
    for _, row in lt.iterrows():
        print(f"   {row.line:42s} {row.coef:+.2f} ({row.se:.2f})")
    print(f"   part that reaches profits, chi_hat {inf['c']:+.2f}; 90% confidence set [{inf['lo']:+.2f}, {inf['hi']:+.2f}]")
    for k, lab in (("lasting", "contest alone, lasting"), ("passing", "contest alone, passing"), ("theta", "less substitutable goods alone"), ("Z", "value of winning goodwill alone")):
        print(f"   p-value, {lab:32s} (chi = {REFS[k]:+.2f}): {inf['p'][REFS[k]]:.4f}")
    rp = ratio(T3[era], x="rent and repairs")
    print(f"   chi_hat with rent and repairs in the place of advertising: {rp['chi']:+.2f} [{rp['lo']:+.2f}, {rp['hi']:+.2f}]")
    d = T3[era].merge(net_income_rows(era), on=["unit", "year"], how="left")
    rn = ratio(d, num="ni_pre_br")
    print(f"   net income plus interest paid, over business receipts: {rn['b_num']:+.2f} ({rn['se_num']:.2f}); chi_hat with it {rn['chi']:+.2f} ({rn['lo']:+.2f}, {rn['hi']:+.2f}); n={rn['n']}")
    ro = jt.joint_slopes(d, ["other_receipts_br"])
    print(f"   O.7 Samples: receipts other than sales over business receipts on advertising: {ro['b']['other_receipts_br']:+.2f} ({np.sqrt(ro['V'].iloc[0, 0]):.2f})")
print("\nSection 5.2: other lines in the place of advertising (chi_hat)")
for era in ("sic", "naics"):
    for x in ["rent and repairs", "depreciation, amortization, depletion", "compensation of officers", "salaries and other deductions", "taxes, pensions, benefits and the rest"]:
        r = ratio(T3[era], x=x); print(f"   {ERA[era]} {x:42s} {fmt(r, ps=False)}")

# ====================================================================================================== O.7 samples
head("O.7  Samples (the former footnote of Section 5.2)")
S, Nn = PAN["sic"], PAN["naics"]
variants = [("1978-97 without the 71 industry-years with a filled value or a second reading", S[S.status.isin(["exact", "xls"])]),
            ("1978-97 without 1986 and 1993", S[~S.year.isin([1986, 1993])]), ("1978-97, goods", S[S.goods.astype(bool)]),
            ("1978-93, the scanned reports", S[S.year <= 1993]), ("1978-97 without transportation, communication, utilities, business services", S[~S.unit.isin(RECLASSIFIED)]),
            ("2000-2017", Nn[Nn.year <= 2017]), ("2000-23, goods", Nn[Nn.goods.astype(bool)]), ("2000-23, the 129 industries reported in every year", Nn[Nn.unit.isin(jt.balanced_naics_units())])]
for lab, d in variants:
    print(f"O.7 Samples  {lab:82s} {fmt(ratio(d.dropna(subset=YS)), ps=False)}")
for era in ("sic", "naics"):
    print(f"O.7 Samples  {ERA[era]}, weighted by receipts: {fmt(ratio(T3[era], weights='receipts'), ps=False)}")

# ====================================================================================================== O.7 Table O.3
head("Table O.3  The ratio under other specifications (advertising; rent and repairs)")


def add_lags(d):
    d = d.sort_values(["unit", "year"]).copy(); g = d.groupby("unit"); ok = (g.year.diff() == 1)
    d["br_lag"] = g.receipts.shift().where(ok); d["dlbr"] = np.log(d.receipts / d.br_lag); d["lbr"] = np.log(d.receipts)
    for c in ("gm", "advertising", OP, "rent and repairs"):
        d[c + " /lag"] = d[c] * d.receipts / d.br_lag; d["d " + c] = g[c].diff().where(ok)
    return d


for era in ("sic", "naics"):
    d = add_lags(PAN[era])
    for x in ("advertising", "rent and repairs"):
        print(f"\nTable O.3, {ERA[era]}, regressor: {x}")
        print("   industry and year effects                           ", fmt(ratio(d, x=x)))
        print("   and log business receipts                           ", fmt(ratio(d, x=x, controls=["lbr"])))
        print("   lines over lagged receipts, change of log receipts  ", fmt(ratio(d, num=OP + " /lag", den="gm /lag", x=x + " /lag", controls=["dlbr"])))
        print("   first differences, year effects, change of log receipts", fmt(ratio(d, num="d " + OP, den="d gm", x="d " + x, controls=["dlbr"], fes=("year",))))

# ====================================================================================================== O.7 tax laws, long differences
head("O.7  Tax laws and long differences")
s_, n_ = T3["sic"], T3["naics"].merge(PUB, on=["unit", "year"], how="left")
n_["td_pub"] = n_.td_pub.fillna(False).astype(bool)
for lab, d in (("1978-1986", s_[s_.year <= 1986]), ("1988-1997", s_[s_.year >= 1988]),
               ("1978-1997, a shift of every industry after 1986", s_.assign(unit=s_.unit.astype(str) + np.where(s_.year >= 1987, "_post", "_pre"))),
               ("2000-2017", n_[n_.year <= 2017]), ("2018-2023", n_[n_.year >= 2018]), ("2000-2023, total deductions published", n_[n_.td_pub])):
    print(f"O.7 Tax laws  {lab:50s} {fmt(ratio(d))}")


def kdiff(d, k):
    cols = ["gm", "advertising", OP]; d = d.sort_values(["unit", "year"])
    m_ = d[["unit", "year"] + cols].merge(d[["unit", "year"] + cols].assign(year=lambda z: z.year + k), on=["unit", "year"], suffixes=("", "_lag"))
    for c in cols:
        m_[c] = m_[c] - m_[c + "_lag"]
    return m_[["unit", "year"] + cols]


for era, d in (("sic", s_), ("naics", n_)):
    for k in (5, 10):
        print(f"O.7 Long differences  {ERA[era]}, {k:2d}-year differences within industries (year effects): {fmt(ratio(kdiff(d, k), fes=('year',)))}")

# ====================================================================================================== weights and mixes
head("Sections 3.4 and 5.2, O.7  Regression weights, mixes of sources, slope-implied advertising shares")
ch = dict(alpha=C["alpha"], theta=C["theta"], Z=C["Z"]); bb = {k: 1 - v for k, v in ch.items()}
print("1 - chi (marketing moved per unit of margin):", {k: round(v, 2) for k, v in bb.items()})


def mix(k1, k2, sh):                       # share sh of the variance of margins from k2, the rest from k1
    return (ch[k1] * bb[k1] * (1 - sh) + ch[k2] * bb[k2] * sh) / (bb[k1] * (1 - sh) + bb[k2] * sh)


for k1, k2, lab in (("theta", "Z", "less substitutable goods + value of winning goodwill (its share)"), ("alpha", "theta", "contest + less substitutable goods (their share)")):
    out = []
    pole = bb[k1] / (bb[k1] - bb[k2]) if 0 < bb[k1] / (bb[k1] - bb[k2]) < 1 else 1.0
    for tgt in (-0.15, -0.80):
        f = lambda sh: mix(k1, k2, sh) - tgt
        try:
            out.append(f"chi_hat {tgt:+.2f}: {100 * brentq(f, 1e-9, pole - 1e-9):.1f}%")
        except ValueError:
            out.append(f"chi_hat {tgt:+.2f}: none")
    print(f"   {lab}: " + "; ".join(out))
slopes = {era: jt.joint_slopes(T3[era], ["gm"])["b"]["gm"] for era in ("sic", "naics")}
for era in ("sic", "naics"):
    print(f"   {ERA[era]}: slope of the gross margin on advertising {slopes[era]:.2f}: advertising as a share of marketing with the contest alone {1 / (slopes[era] * bb['alpha']):.0%}, "
          f"with less substitutable goods alone {1 / (slopes[era] * bb['theta']):.0%}")

# ====================================================================================================== Table O.1
head("Table O.1 and O.3  Where the rise in gross margins went")
W = jt.where_it_went()
for era, tb in W.items():
    a = tb.attrs
    print(f"\nTable O.1, {ERA[era]}: {a['industries']} industries; part reaching profits: total {a['c_total']:.2f}, with advertising {a['c_adv']:.2f} "
          f"[{a['c_adv_fieller'][0]:.2f}, {a['c_adv_fieller'][1]:.2f}], rest {a['c_rest']:.2f}; share with advertising {a['adv_share']:.2f}")
    print(tb[["change", "adv_linked", "rest", "aggregate"]].round(2).to_string())
U = jt.balanced_naics_units()
print("\nO.3 footnote, share of the rise of the gross margin that goes with advertising:")
for lab, r in (("1978-80 to 1995-97 (Table O.1)", jt.one_basis("sic")), ("from 1979-81", jt.one_basis("sic", (1979, 1981), (1995, 1997))), ("average weights", jt.one_basis("sic", weights="avg")),
               ("from 1981-83", jt.one_basis("sic", (1981, 1983), (1995, 1997))), ("1978-80 to 1987-89", jt.one_basis("sic", (1978, 1980), (1987, 1989))),
               ("1987-89 to 1995-97", jt.one_basis("sic", (1987, 1989), (1995, 1997)))):
    print(f"   SIC {lab:32s} gross margin {100 * r['average']['gm']:+.2f}, operating profit {100 * r['average'][OP]:+.2f}, advertising {100 * r['average']['advertising']:+.2f}, "
          f"advertising-linked part {100 * r['adv_part']:+.2f}, share {r['adv_share']:.2f}")
all_units = sorted(jt.one_basis("sic")["industries"] and PAN["sic"].unit.unique())
loo = [jt.one_basis("sic", units=[u for u in all_units if u != v])["adv_share"] for v in all_units]
print(f"   SIC leaving out one industry at a time: share from {min(loo):.2f} to {max(loo):.2f}")
r = jt.one_basis("sic", units=[u for u in all_units if u not in RECLASSIFIED])
print(f"   SIC without transportation, communication, utilities and business services: gross margin {100 * r['average']['gm']:+.2f}, share {r['adv_share']:.2f}")
for lab, r in (("2000-02 to 2021-23 (Table O.1)", jt.one_basis("naics", units=U)), ("average weights", jt.one_basis("naics", weights="avg", units=U)),
               ("to 2017-19", jt.one_basis("naics", (2000, 2002), (2017, 2019), units=U)), ("from 2004-06", jt.one_basis("naics", (2004, 2006), (2021, 2023), units=U))):
    print(f"   NAICS {lab:30s} gross margin {100 * r['average']['gm']:+.2f}, operating profit {100 * r['average'][OP]:+.2f}, advertising {100 * r['average']['advertising']:+.2f}, "
          f"advertising-linked part {100 * r['adv_part']:+.2f}, share {r['adv_share']:.2f}")
# bootstrap of the share over the 50 industries (2,000 draws)
rng = np.random.default_rng(0)
d = PAN["sic"].dropna(subset=YS)
e = d[d.year.between(1978, 1980)].groupby("unit")[YS + ["receipts"]].mean(); l = d[d.year.between(1995, 1997)].groupby("unit")[YS + ["receipts"]].mean()
keep = e.dropna().index.intersection(l.dropna().index); D = (l.loc[keep, YS] - e.loc[keep, YS]); D["w"] = e.loc[keep].receipts


def share(D):
    w = D.w.values; X = np.column_stack([np.ones(len(D)), D.advertising.values])
    B = np.linalg.solve(X.T @ (X * w[:, None]), X.T @ (D[["gm", OP]].values * w[:, None]))
    avg = np.average(D[["gm", "advertising"]].values, weights=w, axis=0)
    return B[1, 0] * avg[1] / avg[0], B[1, 1] / B[1, 0]


bs = np.array([share(D.iloc[rng.integers(0, len(D), len(D))]) for _ in range(2000)])
print(f"   Table O.1, bootstrap over industries: share {share(D)[0]:.2f}, 90% interval [{np.percentile(bs[:, 0], 5):.2f}, {np.percentile(bs[:, 0], 95):.2f}]")


def attribution(era, x, units=None):       # the same attribution with another line in the place of advertising
    early, late = jt.WINDOWS[era]; d = PAN[era]
    if units is not None:
        d = d[d.unit.isin(units)]
    d = d.dropna(subset=YS)
    e = d[d.year.between(*early)].groupby("unit")[YS + ["receipts"]].mean(); l = d[d.year.between(*late)].groupby("unit")[YS + ["receipts"]].mean()
    keep = e.dropna().index.intersection(l.dropna().index); D = l.loc[keep, YS] - e.loc[keep, YS]; D["w"] = e.loc[keep].receipts
    avg = {k: np.average(D[k], weights=D.w) for k in YS}
    bgm = jt.joint_slopes(D.reset_index(), ["gm"], x=x, fes=(), cluster=None, weights="w", const=True)["b"]["gm"]
    return bgm * avg[x] / avg["gm"]


print("O.7 The part of the rise that goes with advertising, and with other lines in its place (1978-80 to 1995-97):",
      {x: round(attribution("sic", x), 2) for x in ("advertising", "rent and repairs", "salaries and other deductions")})
AGB = jt.aggregates_br()
for era, (e_, l_) in (("SIC", ((1978, 1980), (1995, 1997))), ("NAICS", ((2000, 2002), (2021, 2023)))):
    a = AGB[AGB.era == era]
    print(f"O.3 aggregates, {era}: first years", (100 * a[a.year.between(*e_)][["gm", "adv", "op", "pre_interest_br"]].mean()).round(2).to_dict(),
          "last years", (100 * a[a.year.between(*l_)][["gm", "adv", "op", "pre_interest_br"]].mean()).round(2).to_dict())
if "--figures" in sys.argv:
    import matplotlib; matplotlib.use("Agg")
    import jmp_figures as jf
    jf.fig_tax_br(AGB, os.path.join(NB, "figures", "tax_aggregates.pdf")); print("figure saved: figures/tax_aggregates.pdf")

# ====================================================================================================== real rates
head("Section 3.5 and O.7  Real rates and the two-period accounting")
R = os.path.join(os.path.dirname(NB), "data", "rates_raw_r24")
g = pd.read_csv(os.path.join(R, "gs10_monthly.csv"), parse_dates=["Date"]); g["year"] = g.Date.dt.year
c = pd.read_csv(os.path.join(R, "cpi_github.csv"), parse_dates=["Date"]); c["year"] = c.Date.dt.year
y = pd.DataFrame({"gs10": g.groupby("year").Rate.mean(), "cpi": c.groupby("year").Index.mean()})
y["infl"] = 100 * (y.cpi / y.cpi.shift(1) - 1); y["real"] = y.gs10 - y.infl                     # same-year inflation
y["real_smooth"] = y.gs10 - 100 * ((y.cpi / y.cpi.shift(5)) ** 0.2 - 1)                         # inflation of the last five years
win = lambda a, z, col="real": y.loc[a:z, col].mean() / 100
print(f"ten-year Treasury yield less CPI inflation of the same year: 1978-97 {win(1978, 1997):.2%}, 2000-23 {win(2000, 2023):.2%}, 1980-2024 {win(1980, 2024):.2%};"
      f" with inflation of the last five years: {win(1978, 1997, 'real_smooth'):.2%}, {win(2000, 2023, 'real_smooth'):.2%}")
base_r = (1 / b.BETA) ** 4 - 1


def ss_at(r, alpha=b.ALPHA, theta=b.THETA):
    be = (1 + r) ** -0.25; ka = be * b.DELTA / (1 - be * (1 - b.DELTA)); Z = ka * b.X
    L = 1 / (theta + (theta - 1) * (1 - alpha) * Z); m_ = alpha * Z * L
    return dict(kappa=ka, Z=Z, L=100 * L, m=100 * m_, pi=100 * (L - m_))


# the rates enter at a tenth of a point, as the text prints them (beta = (1 + r)^(-1/4)); unrounded, the first line gives 1.05/2.75/3.81 and the second 1.46/3.83/5.29
for lab, (r1, r2) in (("baseline 4.1% plus the deviation from the mean of 1980-2024", (base_r + win(1978, 1997) - win(1980, 2024), base_r + win(2000, 2023) - win(1980, 2024))),
                      ("measured levels", (win(1978, 1997), win(2000, 2023)))):
    r1, r2 = round(r1, 3), round(r2, 3)
    A, B = ss_at(r1), ss_at(r2)
    print(f"between the periods, {lab} ({r1:.1%} and {r2:.1%}): margin {B['L'] - A['L']:+.2f}, marketing {B['m'] - A['m']:+.2f}, profit {B['pi'] - A['pi']:+.2f} points of sales")
rm = win(1980, 2024, "real_smooth")
for lab, (a0, a1), (z0, z1), dL, dadv, dpi in (("1978-80 to 1995-97", (1978, 1980), (1995, 1997), W["sic"].loc["gm", "change"], W["sic"].loc["advertising", "change"], W["sic"].loc[OP, "change"]),
                                               ("2000-02 to 2021-23", (2000, 2002), (2021, 2023), W["naics"].loc["gm", "change"], W["naics"].loc["advertising", "change"], W["naics"].loc[OP, "change"])):
    ra, rb = round(base_r + win(a0, a1, "real_smooth") - rm, 3), round(base_r + win(z0, z1, "real_smooth") - rm, 3)
    A, B = ss_at(ra), ss_at(rb); th = b.THETA
    print(f"\n{lab}: measured rate {win(a0, a1, 'real_smooth'):.2%} -> {win(z0, z1, 'real_smooth'):.2%} ({100 * (win(z0, z1, 'real_smooth') - win(a0, a1, 'real_smooth')):+.1f} points)")
    print(f"   model rate {ra:.1%} -> {rb:.1%} (4.1% plus the deviation of the measured rate from its mean of 1980-2024)")
    print(f"   model, the rate alone: margin {B['L'] - A['L']:+.2f}, marketing {B['m'] - A['m']:+.2f}, profit {B['pi'] - A['pi']:+.2f};  data: gross margin {dL:+.1f}, advertising {dadv:+.1f}, operating profit {dpi:+.1f}")
    print(f"   largest rise of the margin at a given theta: {100 / th - A['L']:.1f} points")
    L0, m0 = A["L"] / 100, A["m"] / 100
    for mlab, dm in (("all costs that absorb the margin are marketing", (dL - dpi) / 100), ("marketing = advertising / 0.148", dadv / 0.148 / 100), ("marketing = advertising / 0.27", dadv / 0.27 / 100)):
        L1, m1 = L0 + dL / 100, m0 + dm; aZ = m1 / L1
        Zfree = (1 / L1 - th) / (th - 1) + aZ; out = []
        if (1 / L1 - th) > 0 and Zfree > 0 and 0 < aZ / Zfree < 1:
            u = Zfree / (B["kappa"] * b.X)
            out.append(f"alpha {aZ / Zfree:.2f} and Z {Zfree / A['Z'] - 1:+.0%}" + (f" (as with {1 / (1 - u):.1f} contestants)" if u < 1 else ""))
        else:
            out.append("alpha and Z: no solution at this theta")
        a2 = aZ / B["Z"]
        out.append(f"alpha {a2:.2f} with theta {(1 / L1 + (1 - a2) * B['Z']) / (1 + (1 - a2) * B['Z']):.2f}" if 0 < a2 < 1 else "alpha and theta: no solution")
        Z3 = aZ / b.ALPHA
        out.append(f"Z {Z3 / A['Z'] - 1:+.0%} with theta {(1 / L1 + (1 - b.ALPHA) * Z3) / (1 + (1 - b.ALPHA) * Z3):.2f}")
        print(f"   to match the data if {mlab}: " + "; ".join(out))
    # the value of winning goodwill that matches the margin at the estimated alpha and theta (Proposition 4(3): profit then moves by chi_Z)
    L1 = A["L"] / 100 + dL / 100; Z1 = (1 / L1 - th) / ((th - 1) * (1 - b.ALPHA)); u1 = Z1 / B["Z"]
    if Z1 > 0: print(f"   Z that gives the measured margin at alpha {b.ALPHA}, theta {th}: {Z1:.3f}, {1 - u1:.0%} below its value at the later rate alone ({B['Z']:.3f}) and {1 - Z1 / A['Z']:.0%} below its value at the "
          f"earlier rate ({A['Z']:.3f}); as from many contestants to {1 / (1 - u1):.1f} (open-loop, u = 1 - 1/N); profit then {100 * ((1 - b.ALPHA * Z1) * L1) - A['pi']:+.1f} and marketing "
          f"{100 * b.ALPHA * Z1 * L1 - A['m']:+.1f} points of sales (data: operating profit {dpi:+.1f}); data ratio of profit to margin {dpi / dL:.2f} against chi_Z {b.chis()['Z']:.2f}")

# ====================================================================================================== listed firms
head("Section 5.2 and O.7  Listed firms: which costs absorb an advertising-linked margin")
raw = os.path.join(os.path.dirname(NB), "data", "sec", "raw_r23_frames"); extra = {}
for item, tags in (("ga", ["GeneralAndAdministrativeExpense"]), ("rd", ["ResearchAndDevelopmentExpenseExcludingAcquiredInProcessCost", "ResearchAndDevelopmentExpense"])):
    for tag in tags:
        for f in sorted(glob.glob(os.path.join(raw, f"{tag}_CY*.json"))):
            yr = int(f.split("_CY")[1][:4])
            try:
                j = json.load(open(f))
            except Exception:
                continue
            for r_ in j.get("data", []):
                extra.setdefault((r_["cik"], yr), {})[item] = r_["val"]
E = pd.DataFrame([dict(cik=k[0], year=k[1], **v) for k, v in extra.items()])
f_ = pd.read_csv(f"{jd.DATA}/sec_all_industries.csv")
f_ = f_[(f_.sales >= 10e6) & ~f_.sic.between(6000, 6999)].merge(E, on=["cik", "year"], how="left")
f_["rd"] = f_.rd.fillna(0); f_ = f_.dropna(subset=["cogs", "advertising", "opinc", "sales"]); f_ = f_[f_.advertising > 0]
f_["sell_other"] = (f_.selling - f_.advertising).where(f_.selling >= f_.advertising); f_["ga2"] = f_.ga.where(f_.ga.notna(), f_.sga - f_.selling)
for k, v in dict(gm=(f_.sales - f_.cogs), advertising=f_.advertising, sell_other=f_.sell_other, ga=f_.ga2, rd=f_.rd, op=f_.opinc).items():
    f_[k + "_s"] = v / f_.sales
f_ = f_[f_.gm_s.between(-1, 1) & f_.advertising_s.between(0, 0.5) & f_.op_s.between(-2, 1)].copy()
full = f_.dropna(subset=["sell_other_s", "ga_s"]).copy()
full["rest_s"] = full.gm_s - full[["advertising_s", "sell_other_s", "ga_s", "rd_s", "op_s"]].sum(axis=1)
ys = ["gm_s", "sell_other_s", "ga_s", "rd_s", "rest_s", "op_s"]
for lab, dd_, fes in (("industry-year effects (four-digit)", full.assign(unit=full.cik, iy=full.sic.astype(str) + "_" + full.year.astype(str)), ("iy",)),
                      ("firm and year effects", full.assign(unit=full.cik), ("unit", "year"))):
    for cc in ys + ["advertising_s"]:
        dd_[cc] = jd.wins(dd_[cc])
    r = jt.joint_slopes(dd_, ys, x="advertising_s", fes=fes, cluster="unit"); V = r["V"]
    inf = jt.ratio_inference(r["b"]["op_s"], r["b"]["gm_s"], V.loc["op_s", "op_s"], V.loc["gm_s", "gm_s"], V.loc["op_s", "gm_s"], chis=tuple(REFS.values()))
    print(f"{lab}: {r['n']} firm-years of {r['clusters']} firms; per point of advertising: " + ", ".join(f"{k[:-2]} {r['b'][k]:+.2f} ({np.sqrt(V.loc[k, k]):.2f})" for k in ys)
          + f"; ratio {inf['c']:+.2f} [{inf['lo']:.2f}, {inf['hi']:.2f}]")
agg = full.groupby(["sic", "year"])[["sales", "cogs", "advertising", "sell_other", "ga2", "rd", "opinc"]].sum(min_count=1)
agg = agg[full.groupby(["sic", "year"]).size() >= 3].reset_index()
a = pd.DataFrame(dict(unit=agg.sic, year=agg.year, gm=1 - agg.cogs / agg.sales, advertising=agg.advertising / agg.sales, op=agg.opinc / agg.sales))
r = jt.joint_slopes(a, ["gm", "op"], x="advertising")
print(f"industry-years of four-digit industries with at least three such firms: {r['n']} of {r['clusters']} industries; gross margin {r['b']['gm']:+.2f} ({np.sqrt(r['V'].loc['gm', 'gm']):.2f}), "
      f"operating income {r['b']['op']:+.2f} ({np.sqrt(r['V'].loc['op', 'op']):.2f})")
print("\ndone: r03_tax")
