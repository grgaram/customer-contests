"""JME check (lite 2.1): is the decline of SG&A after listing in selling expenses or in general and administrative expenses?

Data: the annual reports of listed firms (XBRL, fiscal years 2009-2024) already used in Section O.7 (r03_tax.py, "Listed firms:
which costs absorb an advertising-linked margin"): non-financial firms with sales of at least $10 million, general and
administrative expenses from their own tag or SG&A less selling expenses. No frames are parsed again.
Samples: (A) the 5,799 firm-years of 958 firms of Section O.7 (advertising reported, selling expenses at least advertising);
(B) every firm-year with selling expenses and general and administrative expenses (advertising not required).
Profile: years since the first electronic filing for firms that first filed in 1997 or later, in groups 0-2, 3-5, 6-10, 11-15,
relative to 16+ years since first filing, with firm effects and industry-year effects (four-digit SIC; three-digit as a check);
the firms that first filed in 1996 or before (listed before electronic filing) enter the industry-year effects only, which pins the
common trend by the assumption that their ratios do not trend with their age (the convention of jmp_estimate.py). With firm effects
the groups of a young filer add up to a constant, so only differences between groups are identified: hence the reference 16+.
Standard errors clustered by firm. Implied overhead: a mature G&A share o that grows with elasticity 1 - lambda to sales gives the
gap o (exp(-lambda pi_g) - 1), with pi_g the log-sales profile from the same regression.
Mature firms: those that first filed in 1996 or before. lambda from G&A alone: the slope of the change of G&A over sales on the
change of log sales over 5-year (and 1-, 10-year) differences within firms, with year effects, divided by o = mean G&A over sales of
those firms; the same for selling expenses for comparison."""
import os, sys, glob, json, warnings
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); os.chdir(ROOT); warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import jmp_within as w

DATA = os.path.join(ROOT, "..", "data", "sec")
GROUPS = [(-100, 2), (3, 5), (6, 10), (11, 15)]       # relative to 16+ years since first filing; "up to 2" includes the fiscal years
                                                   # reported before the first filing, as in jmp_estimate.py


def wins(s, p=0.01):
    return s.clip(s.quantile(p), s.quantile(1 - p))


def build():
    raw = os.path.join(DATA, "raw_r23_frames"); extra = {}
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
    f_ = pd.read_csv(os.path.join(DATA, "sec_all_industries.csv"))
    f_ = f_[(f_.sales >= 10e6) & ~f_.sic.between(6000, 6999)].merge(E, on=["cik", "year"], how="left")
    f_["rd"] = f_.rd.fillna(0)
    f_["ga2"] = f_.ga.where(f_.ga.notna(), f_.sga - f_.selling)
    ff = pd.read_csv(os.path.join(DATA, "sec_first_filing.csv")); ff["first_year"] = pd.to_datetime(ff.first_filing).dt.year
    f_ = f_.merge(ff[["cik", "first_year"]], on="cik", how="left")
    # (A) the sample of Section O.7, exactly as in r03_tax.py
    a = f_.dropna(subset=["cogs", "advertising", "opinc", "sales"]); a = a[a.advertising > 0].copy()
    a["sell_other"] = (a.selling - a.advertising).where(a.selling >= a.advertising)
    for k, v in dict(gm=(a.sales - a.cogs), advertising=a.advertising, sell_other=a.sell_other, ga=a.ga2, op=a.opinc).items():
        a[k + "_s"] = v / a.sales
    a = a[a.gm_s.between(-1, 1) & a.advertising_s.between(0, 0.5) & a.op_s.between(-2, 1)].copy()
    A = a.dropna(subset=["sell_other_s", "ga_s"]).copy()
    # (B) every firm-year with selling and G&A
    B = f_.dropna(subset=["selling", "ga2", "sales"]).copy(); B = B[(B.selling >= 0) & (B.ga2 >= 0)]
    for S in (A, B):
        S["sell_s"] = S.selling / S.sales; S["ga_s"] = S.ga2 / S.sales; S["sga_s"] = S.sell_s + S.ga_s
        S["ls"] = np.log(S.sales)
    return A, B


def prepare(S, ind_digits=4):
    S = S.copy()
    for v in ("sell_s", "ga_s", "sga_s"):
        S[v] = wins(S[v])
    S = S[S.first_year.notna()].copy()
    S["ysf"] = S.year - S.first_year
    S["young"] = S.first_year >= 1997
    cols = []
    for lo, hi in GROUPS:
        c = f"ysf {max(lo, 0)}-{hi}"; S[c] = (S.young & S.ysf.between(lo, hi)).astype(float); cols.append(c)
    S["ind"] = (S.sic // 10 ** (4 - ind_digits)).astype(int)
    S["iy"] = S.ind.astype(str) + "_" + S.year.astype(str); S["permno"] = S.cik
    return S, cols


def profile(S, cols, y):
    fe = w.FE(S, y, fes=("permno", "iy")); dd = fe.d
    X = fe.demean(dd[cols].values.astype(float)); Y = fe.demean(dd[y].values)[:, 0]
    keep = X.std(0) > 1e-12
    X = X[:, keep]; XtXi = np.linalg.pinv(X.T @ X); b = XtXi @ X.T @ Y; e = Y - X @ b
    Sc = pd.DataFrame(X * e[:, None]).groupby(dd.permno.values).sum().values; G = Sc.shape[0]; V = XtXi @ Sc.T @ Sc @ XtXi * G / (G - 1)
    bb = np.full(len(cols), np.nan); ss = np.full(len(cols), np.nan); bb[keep] = b; ss[keep] = np.sqrt(np.diag(V))
    return bb, ss, fe.n, int(dd.permno.nunique()), V, keep


def long_diff(S, y, gap, mature_only=True, split=False):
    """Change of y over `gap` years on the change of log sales, within firms (consecutive fiscal years not required), year effects."""
    m = S[S.first_year <= 1996] if mature_only else S
    m = m[["cik", "year", "ls", y]].dropna()
    lag = m.rename(columns={"ls": "ls0", y: "y0"}); lag["year"] += gap
    q = m.merge(lag, on=["cik", "year"])
    q["dy"] = q[y] - q.y0; q["dx"] = q.ls - q.ls0
    q = q[q.dx.between(q.dx.quantile(0.01), q.dx.quantile(0.99))].copy()
    if not split:
        X = (q.dx - q.groupby("year").dx.transform("mean")).values[:, None]
    else:
        q["up"] = q.dx.clip(lower=0); q["dn"] = q.dx.clip(upper=0)
        X = np.column_stack([(q[c] - q.groupby("year")[c].transform("mean")).values for c in ("up", "dn")])
        X = np.column_stack([X, (q.dx > 0).astype(float) - (q.dx > 0).groupby(q.year).transform("mean").values])
    Y = (q.dy - q.groupby("year").dy.transform("mean")).values
    XtXi = np.linalg.inv(X.T @ X); b = XtXi @ X.T @ Y; e = Y - X @ b
    Sc = pd.DataFrame(X * e[:, None]).groupby(q.cik.values).sum().values; V = XtXi @ Sc.T @ Sc @ XtXi
    return b, np.sqrt(np.diag(V)), len(q), q.cik.nunique()


if __name__ == "__main__":
    A, B = build()
    pd.set_option("display.width", 250)
    for lab, S0 in (("(A) Section O.7 sample: advertising reported", A), ("(B) all firm-years with selling and G&A", B)):
        print(f"\n== {lab}: {len(S0)} firm-years of {S0.cik.nunique()} firms, fiscal years {S0.year.min()}-{S0.year.max()}; "
              f"first filed 1997 or later: {(S0.first_year >= 1997).mean():.0%} of firm-years, {S0[S0.first_year >= 1997].cik.nunique()} firms")
        Sd, _ = prepare(S0, 4); dd = Sd[Sd.sell_s.notna()].copy(); drop_f = drop_i = 0
        print(f"   sample: {len(S0)} firm-years; first filing year known for {len(Sd)}; with firm and four-digit industry-year effects, singletons dropped until none remain:")
        while True:
            n0 = len(dd); a_ = dd.groupby("permno").sell_s.transform("size") > 1; drop_f += int((~a_).sum()); dd = dd[a_]
            b_ = dd.groupby("iy").sell_s.transform("size") > 1; drop_i += int((~b_).sum()); dd = dd[b_]
            if len(dd) == n0:
                break
        print(f"     {drop_i} firm-years alone in their industry and year, {drop_f} of firms observed once -> {len(dd)} firm-years of {dd.cik.nunique()} firms")
        for digits in (4, 3):
            S, cols = prepare(S0, digits)
            mat = S[S.first_year <= 1996]
            print(f"   industry-year effects, {digits}-digit SIC. Levels at firms that first filed in 1996 or before (means of winsorized ratios): "
                  f"selling {100*mat.sell_s.mean():.1f}%, G&A {100*mat.ga_s.mean():.1f}%, SG&A {100*mat.sga_s.mean():.1f}% of sales")
            res = {}
            for y in ("sga_s", "sell_s", "ga_s", "ls"):
                b, s, n, nf, V, keep = profile(S, cols, y); res[y] = (b, s)
                u, k_ = ("log points", 1) if y == "ls" else ("points of sales", 100)
                print(f"   {('log sales' if y == 'ls' else y[:-2]):9s} relative to 16+ years since first filing, {u} (n {n}, {nf} firms): " + "  ".join(f"{c[4:]}: {k_*bb:+.2f} ({k_*ss:.2f})" for c, bb, ss in zip(cols, b, s)))
            sh = res["sell_s"][0] / res["sga_s"][0]
            print("   part of the SG&A gap that is selling: " + "  ".join(f"{c[4:]}: {v:.2f}" for c, v in zip(cols, sh)))
            if digits == 4:
                from scipy.optimize import minimize_scalar
                bg, sg_, _, _, Vg, _ = profile(S, cols, "ga_s"); o = mat.ga_s.mean(); pi = res["ls"][0]; Vi = np.linalg.inv(Vg)
                f = lambda lam: float((bg - o * np.expm1(-lam * pi)) @ Vi @ (bg - o * np.expm1(-lam * pi)))
                lam = minimize_scalar(f, bounds=(-2, 3), method="bounded").x; D = -o * pi * np.exp(-lam * pi); se = 1 / np.sqrt(D @ Vi @ D)
                print(f"   lambda fitted to the G&A profile over the life (GLS on the four gaps, log-sales profile as given, o {100*o:.1f}%): {lam:+.2f} ({se:.2f}), "
                      f"90% upper end {lam + 1.645*se:.2f}; fit {f(lam):.1f} (3 d.f.); at lambda 0.40: {f(0.40):.1f}")
            for lam in (0.2, 0.4):
                imp = mat.ga_s.mean() * np.expm1(-lam * res["ls"][0])
                print(f"   G&A gap implied by overhead o = {100*mat.ga_s.mean():.1f}% with lambda {lam}: " + "  ".join(f"{c[4:]}: {100*v:+.1f}" for c, v in zip(cols, imp)))
        S, cols = prepare(S0, 4)
        mat = S[S.first_year <= 1996]; o_ga, o_sell = mat.ga_s.mean(), mat.sell_s.mean()
        print(f"   Mature firms (first filed 1996 or before): change of each ratio on the change of log sales, year effects; lambda = -slope / level "
              f"(G&A level {100*o_ga:.1f}%, selling {100*o_sell:.1f}%)")
        for gap in (1, 5, 10):
            for y, o in (("ga_s", o_ga), ("sell_s", o_sell), ("sga_s", o_ga + o_sell)):
                b, s, n, nf = long_diff(S, y, gap)
                bs, ss_, _, _ = long_diff(S, y, gap, split=True)
                print(f"     {gap:2d}-year, {y[:-2]:5s}: slope {b[0]:+.4f} ({s[0]:.4f}), n {n}, firms {nf}; lambda {-b[0]/o:.2f} ({s[0]/o:.2f}), 90% upper {(-b[0] + 1.645*s[0])/o:.2f}"
                      f" | sales up: {bs[0]:+.4f} ({ss_[0]:.4f}), down: {bs[1]:+.4f} ({ss_[1]:.4f})")
    # Figure: the profiles of selling and of general and administrative expenses, sample (A), four-digit industries
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt, jmp_figures as jf
    S, cols = prepare(A, 4)
    bs, ss_, n, nf, _, _ = profile(S, cols, "sell_s"); bg, sg_, _, _, _, _ = profile(S, cols, "ga_s"); bl, _, _, _, _, _ = profile(S, cols, "ls")
    over = S[S.first_year <= 1996].ga_s.mean() * np.expm1(-0.4 * bl)
    jf.fig_selling_ga(["up to 2", "3-5", "6-10", "11-15"], (bs, ss_), (bg, sg_), overhead=over, file=os.path.join(ROOT, "figures", "selling_ga.pdf"))
    plt.savefig(os.path.join(HERE, "output", "fig_selling_ga.png"), dpi=110, bbox_inches="tight"); plt.close("all")
    print(f"Figure saved: figures/selling_ga.pdf ({n} firm-years of {nf} firms; selling {100*bs[0]:+.1f} ({100*ss_[0]:.1f}), G&A {100*bg[0]:+.1f} ({100*sg_[0]:.1f}) at up to 2 years)")
    print("\ndone: r11_selling_ga")
