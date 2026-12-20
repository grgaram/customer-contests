"""Section 5.1 (young firms across cohorts) and Online Appendix O.6 (the profile across cohorts), last rows of Table O.2.

Listed firms that first filed with the SEC in 1997 or later against the firms of the same four-digit industry and year
that were listed before electronic filing, fiscal years 2009 to 2024 (jmp_estimate.py): the gaps by years since the first
filing, the estimates that earlier versions of the paper took from them (x 0.73, delta 0.0063, alpha 0.79 at theta 6),
and the three facts against reading the profile as the life of one firm (cohorts, changes within firms, ages and disclosure).
Figure O.3 is saved to figures/sg71_lifecycle.pdf (it reproduces the file of the earlier rounds pixel for pixel) and to
replication/output/figO_lifecycle.png."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.dirname(HERE)); os.chdir(os.path.dirname(HERE))
import time
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.optimize import least_squares
from scipy.stats import chi2
import jmp_loyal as jl, jmp_estimate as je, jmp_baseline as b

T0 = time.time()
OLD = b.OLD                                                   # theta 6, delta 0.0063, alpha 0.79, x 0.73
G, K = je.GROUPS, len(je.GROUPS)
pc = lambda v: " ".join(f"{100 * a:+.1f}" for a in v)

# ---------------------------------------------------------------------------------------------------------------------
print("== 1. The profile across cohorts (Section 5.1; Online Appendix O.6, Figure O.3)")
d = je.sample()
mo = je.moments(d)
print(f" firm-years: advertising {mo['firm_years']['adv_s']:,} ({mo['firms']['adv_s']:,} firms), gross margin {mo['firm_years']['gm']:,} ({mo['firms']['gm']:,} firms)")
print(f" established firms (first electronic filing 1993-96): advertising {mo['levels']['adv_s']:.2%} of sales, selling {mo['levels']['sell_s']:.1%}, gross margin {mo['levels']['gm']:.1%}")
print(f" age groups (years since the first filing): {', '.join(G)}")
print(f" [Sec. 5.1, O.6] advertising over sales, % above established firms: {pc(mo['gaps'][:K])}   (paper 79, 74, 70, 41, 29, 17)")
print(f"                 standard errors: {pc(mo['se'][:K])}   (paper 15 for the first)")
print(f" [O.6] gross margin, % relative to established firms: {pc(mo['gaps'][K:])}   (paper -4.6 and -3.3 in the first six years, slightly higher later)")
print(f"                 standard errors: {pc(mo['se'][K:])}")
print(f" selling expenses (not fitted), %: {pc(mo['sell_s'][0])}; operating margin, points: {pc(mo['oi_s'][0])}")
af = mo["age_at_filing"]
matched = pd.read_csv(je.RITTER)
print(f" [O.5 data, O.6] filers matched to an initial public offering: {matched.cik.nunique():,} (paper 2,427); young firms of the samples among them: {len(af):,} (paper 1,221);"
      f" age at the first filing: median {np.median(af):.0f}, mean {af.mean():.1f}")
for g, v in mo["composition"].items():
    print(f"    {g:9s}: firm-years {v['firm_years']:6,}, matched {v['matched']:5,}, median age since founding {np.median(v['ages']):.0f}")


# ---------------------------------------------------------------------------------------------------------------------
# GMM on the twelve gaps (the code of the earlier rounds, build/round23/gmm23.py, with the gaps in percent)
TF = dict(x=(lambda z: 0.95 / (1 + np.exp(-z)), lambda v: np.log(v / (0.95 - v))), delta=(np.exp, np.log),
          alpha=(lambda z: 0.995 / (1 + np.exp(-z)), lambda v: np.log(v / (0.995 - v))))
STARTS = [dict(x=0.73, delta=0.0063, alpha=0.79), dict(x=0.6, delta=0.008, alpha=0.6), dict(x=0.75, delta=0.004, alpha=0.4)]


def profile(p, ref_age=None):
    """Model gaps; ref_age: age of the established firms that are not matched (None: at the steady state)."""
    comp = mo["composition"]
    e = jl.firm_path(p, None, T=4 * (je.MAX_AGE + 1))
    if not e["ok"]:
        return None
    mk, gm = je._annual(e, je.MAX_AGE + 1)
    ss = jl.steady_state(p); ref = comp["reference"]; w = ref["matched"] / ref["firm_years"]
    mk_ref = w * np.mean(mk[ref["ages"]]) + (1 - w) * (ss["marketing_to_sales"] if ref_age is None else mk[ref_age])
    gm_ref = w * np.mean(gm[ref["ages"]]) + (1 - w) * (ss["margin"] if ref_age is None else gm[ref_age])
    return np.r_[[np.mean(mk[comp[g]["ages"]]) / mk_ref - 1 for g in G], [np.mean(gm[comp[g]["ages"]]) / gm_ref - 1 for g in G]]


def fit(theta=6.0, ref_age=None, alpha=None):
    fixed = dict(theta=theta, beta=0.99); free = ("x", "delta", "alpha")
    if alpha is not None:
        fixed["alpha"] = alpha; free = ("x", "delta")
    g, V = mo["gaps"], mo["cov"]; W = np.linalg.inv(V); Wh = np.linalg.cholesky(W).T
    build = lambda z: jl.Params(**dict(fixed, **{k: TF[k][0](zz) for k, zz in zip(free, z)}))

    def resid(z):
        mv = profile(build(z), ref_age)
        return np.full(len(g), 1e3) if mv is None else Wh @ (mv - g)
    best = None
    for s in STARTS:
        try:
            r = least_squares(resid, np.array([TF[k][1](s[k]) for k in free]), method="lm", xtol=1e-12, ftol=1e-12)
        except Exception:
            continue
        if best is None or np.sum(r.fun ** 2) < np.sum(best.fun ** 2):
            best = r
    p = build(best.x); est = np.array([getattr(p, k) for k in free])
    h = dict(x=1e-4, delta=1e-6, alpha=1e-4); D = np.zeros((len(g), len(free)))
    for i, k in enumerate(free):
        up = dict(fixed, **dict(zip(free, est))); dn = dict(up); up[k] += h[k]; dn[k] -= h[k]
        D[:, i] = (profile(jl.Params(**up), ref_age) - profile(jl.Params(**dn), ref_age)) / (2 * h[k])
    se = np.sqrt(np.diag(np.linalg.inv(D.T @ W @ D)))
    J = float(np.sum(best.fun ** 2)); dof = len(g) - len(free)
    return dict(params=p, est=dict(zip(free, est)), se=dict(zip(free, se)), J=J, dof=dof, p=float(chi2.sf(J, dof)))


def show(lab, r, paper):
    e, s = r["est"], r["se"]; hl = np.log(0.5) / np.log(1 - e["delta"]) / 4
    a = f", alpha {e['alpha']:.2f} ({s['alpha']:.2f})" if "alpha" in e else f", alpha {r['params'].alpha:.2f} (fixed)"
    print(f" {lab}: x {e['x']:.2f} ({s['x']:.2f}), delta {e['delta']:.4f} ({s['delta']:.4f}){a}; half-life {hl:.0f} years; J {r['J']:.1f} ({r['dof']} d.f.), p {r['p']:.2f}\n      paper: {paper}")


print("\n== 2. Estimates from the profile across cohorts (Online Appendix O.6; Table O.2, last rows)")
F6 = fit(); show("[Table O.2] theta = 6", F6, "x 0.73 (0.05), delta 0.0063 (0.0027), alpha 0.79 (0.12), half-life 27, J 12.2 (9), p 0.20")
m6 = profile(OLD); r6 = m6 - mo["gaps"]
print(f"    at the rounded estimates (x 0.73, delta 0.0063, alpha 0.79): J {r6 @ np.linalg.inv(mo['cov']) @ r6:.2f}; model gaps, marketing {pc(m6[:K])}; gross margin {pc(m6[K:])}")
F24 = fit(theta=2.40); show("[Table O.2] theta = 2.40", F24, "x 0.73, delta 0.0063, alpha 0.69 (0.18), half-life 27, J 12.2 (9), p 0.20")
print(f"    steady-state margin at these estimates {jl.steady_state(F24['params'])['margin']:.1%}; gross margin of the established firms of this sample {mo['levels']['gm']:.1%}")
F100, F60 = fit(ref_age=100), fit(ref_age=60)
show("[O.6, ages] unmatched established firms 100 years after founding", F100, "x 0.75, delta 0.0054")
show("[O.6, ages] unmatched established firms 60 years after founding", F60, "x 0.85, delta 0.0022")
FA = fit(alpha=0.05); show("[Figure O.3] best fit with alpha = 0.05", FA, "dash-dotted line of the figure (earlier rounds: x 0.59, delta 0.0024, J 21.8)")

# ---------------------------------------------------------------------------------------------------------------------
print("\n== 3. Cohorts of first filers (Online Appendix O.6, Cohorts): gaps to established firms of the same industry and year")
for (lo, hi), paper in (((1997, 2003), "advertising from 1% at 6-10 to 49% after twenty"), ((2004, 2008), "31 to 59% from 3-5 to 16-20; gross margin from -17.5 to +1.7%"),
                        ((2009, 2013), "25 to 101%"), ((2014, 2020), "137, 117 and 134%")):
    dc = d[(~d.known) | d.first_year.between(lo, hi)].copy(); out = []
    for y in ("adv_s", "gm"):
        xs = []
        for g in G:
            c = "a_" + g; dc[c] = (dc.grp == g).astype(float)
            if (dc[y].notna() & (dc.grp == g)).sum() >= 60:
                xs.append(c)
        bb, A, S, n, used = je._fe_scores(dc, y, xs)
        Si = S.values; V = np.linalg.solve(A, np.linalg.solve(A, Si.T @ Si).T) * len(Si) / (len(Si) - 1)
        lev = dc[~dc.known][y].mean()
        out.append("  ".join(f"{c[2:]}: {100 * bb[i] / lev:+.1f} ({100 * np.sqrt(V[i, i]) / lev:.1f})" for i, c in enumerate(xs)))
    print(f" {lo}-{hi}  advertising, %:  {out[0]}\n {'':9s}  gross margin, %: {out[1]}\n {'':9s}  paper: {paper}")


# ---------------------------------------------------------------------------------------------------------------------
def twfe(dd, y, xs, fes, cluster, tol=1e-9, maxit=500):
    """OLS with several fixed effects (alternating projections, singletons dropped), standard errors clustered."""
    dd = dd.dropna(subset=[y] + xs).copy()
    for _ in range(5):
        for f in fes:
            dd = dd[dd.groupby(f)[y].transform("size") > 1]
    Z = dd[[y] + xs].astype(float)
    for _ in range(maxit):
        old = Z.values.copy()
        for f in fes:
            Z = Z - Z.groupby(dd[f].values).transform("mean")
        if np.max(np.abs(Z.values - old)) < tol:
            break
    X, Y = Z[xs].values, Z[y].values
    XtXi = np.linalg.pinv(X.T @ X); bb = XtXi @ X.T @ Y; u = Y - X @ bb
    cl = pd.factorize(dd[cluster])[0]; Gc = cl.max() + 1
    S = np.zeros((Gc, len(xs))); np.add.at(S, cl, X * u[:, None])
    return bb, XtXi @ S.T @ S @ XtXi * Gc / (Gc - 1), len(dd), dd[cluster].nunique()


def relative(dd, groups, base=0):
    xs = ["g_" + g for g in groups]
    bb, V, n, Gc = twfe(dd, "ladv", xs, ["cik", "sic4_year"], "cik")
    rel = bb - bb[base]; var = np.diag(V) + V[base, base] - 2 * V[:, base]
    return {g: (rel[i], float(np.sqrt(max(var[i], 0)))) for i, g in enumerate(groups) if i != base}, n, Gc


print("\n== 4. Within firms, 2013 to 2024 (Online Appendix O.6, Within firms): firm and four-digit industry-year effects")
w = d[d.year >= 2013].copy()
w["sic4_year"] = w.sic.astype(str) + "_" + w.year.astype(str)
w["ladv"] = np.log(w.adv_s)
for g in G:
    w["g_" + g] = ((w.grp == g) & w.known).astype(float)
w["age_young"] = np.where(w.known, w.age, 0.0)
e = jl.firm_path(OLD, None, T=4 * 200); MK, _ = je._annual(e, 200); SS = jl.steady_state(OLD)["marketing_to_sales"]
by = mo["composition_by_age"]
mod_slope = np.polyfit(np.concatenate([[a] * len(by[a]) for a in range(28)]), np.concatenate([np.log(MK[np.clip(by[a], 0, 199)] / SS) for a in range(28)]), 1)[0]
mod = np.array([np.mean(np.log(MK[np.clip(mo["composition"][g]["ages"], 0, 199)] / SS)) for g in G])
R, n, Gc = relative(w, G)
print(f" log advertising over sales relative to ages up to 2, {n:,} firm-years of {Gc:,} firms:")
print("    data:  " + "  ".join(f"{g}: {v[0]:+.3f} ({v[1]:.3f})" for g, v in R.items()) + "\n    paper: +0.07 (0.04), +0.09 (0.07), +0.15 (0.08), +0.13 (0.10), +0.17 (0.11)")
print("    model at the estimates of the profile across cohorts: " + "  ".join(f"{g}: {mod[i] - mod[0]:+.2f}" for i, g in enumerate(G) if i))
s, V, _, _ = twfe(w, "ladv", ["age_young"], ["cik", "sic4_year"], "cik")
print(f" [O.6] slope by age: {100 * s[0]:+.1f}% a year ({100 * np.sqrt(V[0, 0]):.1f}); model {100 * mod_slope:+.1f}%   (paper +0.9 (0.8) against -1.9)")
cnt = w[w.known & w.adv_s.notna()].groupby("cik").year.nunique(); bal = cnt[cnt == 12].index
wb = w[(~w.known) | w.cik.isin(bal)]
s, V, nb, Gb = twfe(wb, "ladv", ["age_young"], ["cik", "sic4_year"], "cik")
print(f" [O.6] young firms that report advertising in every year from 2013 to 2024: {len(bal)} (paper 202); slope {100 * s[0]:+.1f}% a year ({100 * np.sqrt(V[0, 0]):.1f})   (paper +1.8 (1.0))")

# ---------------------------------------------------------------------------------------------------------------------
print("\n== 5. Disclosure of advertising (Online Appendix O.6, Ages and disclosure): share of firm-years with a gross margin that report advertising")
z = d[d.gm.notna()].copy(); z["g2"] = z.grp.astype(str).where(z.known, "established")
rep = z.groupby("g2").adv_s.apply(lambda v: v.notna().mean()); nn = z.groupby("g2").size()
print("    " + "  ".join(f"{g}: {rep[g]:.1%} of {nn[g]:,}" for g in G + ["established"]))
print("    paper: 47 to 49% at ages up to fifteen, 44% at sixteen to twenty, 40% after twenty, 45% among established firms")
for a, c in ((2009, 2012), (2013, 2024)):
    r2 = z[z.year.between(a, c)].groupby("g2").adv_s.apply(lambda v: v.notna().mean())
    print(f"    {a}-{c}: " + "  ".join(f"{g}: {r2[g]:.1%}" for g in G + ["established"] if g in r2.index and np.isfinite(r2[g])))
r09, r13 = (z[z.year.between(a, c)].groupby("g2").adv_s.apply(lambda v: v.notna().mean()) for a, c in ((2009, 2012), (2013, 2024)))
grp5 = ["up to 2", "3-5", "6-10", "11-15", "established"]                # the groups that exist in 2009-2012
print(f" [O.6] 2009-2012: {100 * r09[grp5].min():.0f} to {100 * r09[grp5].max():.0f}% (paper 38 to 43); 2013-2024, the same groups: {100 * r13[grp5].min():.0f} to {100 * r13[grp5].max():.0f}% (paper 46 to 51);"
      f" ages 16-20 and 21+ in 2013-2024: {100 * r13['16-20']:.0f} and {100 * r13['21+']:.0f}%")

# ---------------------------------------------------------------------------------------------------------------------
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, jmp_figures as jf
jf.fig_lifecycle19(mo, None, je.curve(OLD, mo), je.curve(FA["params"], mo), os.path.join(os.path.dirname(HERE), "figures", "sg71_lifecycle.pdf"),
                   label_alt=r"price alone wins goodwill ($\alpha=0.05$)")
plt.savefig(os.path.join(HERE, "output", "figO_lifecycle.png"), dpi=110, bbox_inches="tight"); plt.close("all")
print("\nFigure O.3 saved: figures/sg71_lifecycle.pdf")
print(f"done: r05_cohort_profile ({time.time() - T0:.0f} seconds)")
