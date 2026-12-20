"""Section 5.1, Figure 2, Table 2 (estimates) and Online Appendix O.5: the life of a firm, estimated from changes within firms."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); os.chdir(ROOT)
import warnings; warnings.filterwarnings("ignore")
import pickle, time
import numpy as np, pandas as pd
from scipy.stats import chi2
import jmp_loyal as jl, jmp_within as w, jmp_baseline as b

OUT = os.path.join(HERE, "output")
S, A3 = ("sga_xrd", "gm"), ("ladv", "sga_xrd", "gm")


def show(r):
    if "error" in r:
        print(f"  {r['name']:58s} ERROR {r['error']}"); return
    p = r["params"]; e, s = r["est"], r["se"]
    f = lambda k: f"{e[k]:.4f} ({s[k]:.4f})" if k in e else f"{getattr(p, k):.4f} (fixed)"
    print(f"  {r['name']:58s} x {f('x')}  delta {f('delta')}  alpha {f('alpha')}  theta {p.theta:.2f}  half-life {np.log(.5)/np.log(1-p.delta)/4:5.1f}  J {r['J']:.2f} ({r['dof']} d.f.) p {r['p']:.3f}")


if __name__ == "__main__":
    t0 = time.time()
    d = w.load()
    m = d[d.matched]
    print("== Data (Section 5.1)")
    print(f" firms with a founding year {m.permno.nunique()}, median age at listing {m.drop_duplicates('permno').age0.median():.0f}; sample {len(d)} firm-years of {d.permno.nunique()} firms")
    mo = w.moments(d)
    print(f" firm-years (firms) in the regressions: {dict((y, (mo['n'][y], mo['firms'][y])) for y in mo['ys'])}")
    print(" levels at firms founded 41+ years before:", {k: round(v, 3) for k, v in mo["levels"].items()}, "; advertising / SG&A ex R&D", round(mo["levels"]["adv"] / mo["levels"]["sga_xrd"], 3))
    k = len(mo["names"])
    for i, y in enumerate(mo["ys"]):
        print(f" {y:8s} by age, relative to 41+: " + " ".join(f"{n[4:]}: {mo['g'][i*k+j]:+.3f} ({mo['se'][i*k+j]:.3f})" for j, n in enumerate(mo["names"])))
        print(f" {'':8s} years since listing (common): " + " ".join(f"{lo}-{hi if hi < 200 else '+'}: {mo['common'][y][j]:+.3f}" for j, (lo, hi) in enumerate(w.TAU)))
    pickle.dump(mo, open(os.path.join(OUT, "moments_age_listing.pkl"), "wb"))

    print("\n== Estimates (Section 5.1, Table 2): age profile with the years since listing as a control, SG&A and gross margin in points")
    base = w.gmm(w.sub(mo, S), name="estimates"); show(base)
    C = base["cov"]; sd = np.sqrt(np.diag(C))
    print(" covariance of (x, delta, alpha):", np.array2string(C, precision=6).replace("\n", " "), " correlations:", np.round(C / np.outer(sd, sd), 2).tolist())
    for i, y in enumerate(S):
        print(f"  {y:8s} data  " + " ".join(f"{base['data'][i*k+j]:+.3f}" for j in range(k)) + "   model " + " ".join(f"{base['model'][i*k+j]:+.3f}" for j in range(k)) + f"   J contribution {base['contrib'][i*k:(i+1)*k].sum():.2f}")
    print(" at the unrounded estimates:", {k_: round(float(v), 3) for k_, v in w.derived(base["params"], b.ADV_SHARE).items()})
    print(" at the rounded baseline of the paper (jmp_baseline.P):", {k_: round(float(v), 3) for k_, v in w.derived(b.P, b.ADV_SHARE).items()})

    print("\n== Other specifications (Table O.2) and tests (O.5)")
    nyr = d.groupby("permno").year.nunique()
    samples = {"firms observed for ten years or more": d[d.permno.isin(nyr[nyr >= 10].index)], "firms listed before 2000": d[d["first"] < 2000],
               "firms with a founding year only": w.load(matched_only=True), "other firms at years since listing plus 30": w.load(k_impute=30),
               "firms listed since 2000 (and older firms)": d[(d["first"] >= 2000) | (d.age > 40)]}
    mos = {n: w.moments(dd) for n, dd in samples.items()}
    mo_nc = w.moments(d, listing_control=False); mo_li = w.moments(d, kind="listed")
    print(" listed design, differential changes of firms listed young (relative to firms listed aged 15+):")
    kl = len(mo_li["names"])
    for i, y in enumerate(mo_li["ys"]):
        print(f"   {y:8s} common: " + " ".join(f"{v:+.3f}" for v in mo_li["common"][y]) + " | " + " ".join(f"{mo_li['g'][i*kl+j]:+.3f} ({mo_li['se'][i*kl+j]:.3f})" for j in range(kl)))
    specs = [("gross margin of 39.7%", w.sub(mo, S), dict(L_ref=0.397)), ("beta 0.995", w.sub(mo, S), dict(beta=0.995)), ("beta 0.98", w.sub(mo, S), dict(beta=0.98))]
    specs += [(n, w.sub(mm, S), {}) for n, mm in mos.items()]
    specs += [("with log advertising", w.sub(mo, A3), {}), ("age profile, years since listing not controlled", w.sub(mo_nc, S), {}),
              ("  with log advertising", w.sub(mo_nc, A3), {}), ("firms listed young against firms listed aged 15+", w.sub(mo_li, S), {}),
              ("  with log advertising", w.sub(mo_li, A3), {})]
    tests = [("delta = 0.0063", w.sub(mo, S), dict(fixed=dict(delta=0.0063))), ("delta = 0.0063, with advertising", w.sub(mo, A3), dict(fixed=dict(delta=0.0063)))]
    tests += [(f"alpha = {a}", w.sub(mo, S), dict(fixed=dict(alpha=a))) for a in (0.05, 0.5, 0.79, 0.95)]
    etas = [(f"eta = {r} theta", w.sub(mo, S), dict(r_eta=r)) for r in (0.5, 0.8, 1.25, 1.5, 2.0, 3.0)]
    res = w.fit_many(specs + tests + etas)
    R = {r["name"]: r for r in res}
    for r in res[:len(specs)]:
        show(r)
    adv = R["with log advertising"]
    print(" tests against the estimates (difference of J, 1 d.f.):")
    for n, _, _ in tests:
        ref = adv if "advertising" in n else base
        print(f"   {n:34s} J {R[n]['J']:.2f} against {ref['J']:.2f}: difference {R[n]['J']-ref['J']:.2f}, p {chi2.sf(max(R[n]['J']-ref['J'], 0), 1):.4f}")
    print(" buyers who hold goodwill with their own elasticity (theta set again by the margin):")
    for n, _, _ in etas:
        show(R[n])
    pickle.dump(dict(base=base, results=res), open(os.path.join(OUT, "gmm_lifecycle.pkl"), "wb"))

    print("\n== alpha from the within-firm slope of the gross margin on SG&A, points (Section 5.1, O.5)")
    dd, mom, tau = w.design(d, "age"); dl, moml, taul = w.design(d, "listed")
    th = round(1 / mo["levels"]["gm"], 2)
    for lab, r, share in (("age groups as instruments", w.tsls(dd, "gm", "sga_xrd", mom), 1.0),
                          ("years since listing x listed young, years since listing controlled", w.tsls(dl, "gm", "sga_xrd", moml, taul), 1.0),
                          ("  firms listed aged 0-4 alone", w.tsls(dl, "gm", "sga_xrd", moml[:4], taul), 1.0),
                          ("advertising as the regressor (0.148 of marketing), age groups", w.tsls(dd, "gm", "adv", mom), b.ADV_SHARE)):
        al = [w.alpha_from_slope(v, b.THETA, share) for v in (r["iv"], r["iv"] - 1.645 * r["se"], r["iv"] + 1.645 * r["se"])]
        print(f"  {lab:68s} OLS {r['ols']:+.3f} ({r['se_ols']:.3f}) IV {r['iv']:+.3f} ({r['se']:.3f}) F {r['F']:.1f} overid p {r['p_overid']:.2f} -> alpha {al[0]:.2f} [{al[1]:.2f}, {al[2]:.2f}] at theta {b.THETA} (n {r['n']})")

    print("\n== The decline goes with the age of the firm, not with listing (Section 5.1, panel c of Figure 2)")
    mk, gm = w.profile(b.P); prof = dict(ladv=np.log(mk), sga_xrd=mk, gm=gm)
    al_ = {}
    for y in ("sga_xrd", "ladv", "gm"):
        r = w.after_listing(d, y, prof=prof[y]); al_[y] = r
        for gi, g in enumerate(r["groups"]):
            print(f"  {y:8s} {g:18s} data " + " ".join(f"{r['b'][gi*4+j]:+.3f} ({r['se'][gi*4+j]:.3f})" for j in range(4)) + "   model " + " ".join(f"{r['model'][gi*4+j]:+.3f}" for j in range(4)))
    for y in ("ladv", "sga_xrd", "gm"):
        r = w.at_listing(d, y, prof=prof[y])
        print(f"  at listing, {y:8s} relative to firms that list aged 20+: " + " ".join(f"{g}: {r['b'][i]:+.3f} ({r['se'][i]:.3f}) model {r['model'][i]:+.3f}" for i, g in enumerate(r["groups"])) + f"  n {r['n']}")

    print("\n== Scale: the same profile with log sales as a control (O.5)")
    full = pd.read_parquet(os.path.join(w.DATA, "firms_public", "cz_firmyear.parquet"))[["permno", "year", "sgr"]].sort_values(["permno", "year"])
    ok = (full.groupby("permno").year.diff() == 1) & full.sgr.notna() & (full.sgr > -0.99)
    full["seg"] = (~ok).groupby(full.permno).cumsum()                      # a new segment after a gap or a missing growth rate
    full["lsales"] = np.log1p(full.sgr.where(ok, 0.0).clip(lower=-0.99)).groupby([full.permno, full.seg]).cumsum()
    e = d.merge(full[["permno", "year", "seg", "lsales"]], on=["permno", "year"], how="left")
    e["firm_seg"] = e.permno.astype(str) + "_" + e.seg.astype(str)
    e, mom_e, tau_e = w.design(e, "age")
    for y in ("sga_xrd", "gm"):
        for lab, extra in (("without log sales", []), ("with log sales", ["lsales"])):
            fe = w.FE(e.dropna(subset=["lsales"]), y, fes=("firm_seg", "iy")); x_ = fe.d
            X = fe.demean(x_[mom_e + tau_e + extra].values); Y = fe.demean(x_[y].values)[:, 0]
            XtXi = np.linalg.inv(X.T @ X); bb = XtXi @ X.T @ Y; u = Y - X @ bb
            Sc = pd.DataFrame(X * u[:, None]).groupby(x_.permno.values).sum().values; V = XtXi @ Sc.T @ Sc @ XtXi; se = np.sqrt(np.diag(V))
            tail = f" | log sales {bb[-1]:+.4f} ({se[-1]:.4f})" if extra else ""
            print(f"  {y:8s} {lab:18s} " + " ".join(f"{n[4:]}: {bb[j]:+.3f} ({se[j]:.3f})" for j, n in enumerate(mom_e)) + tail + f"  n {fe.n}")
    # the same regressions on the model's firm: its marketing over sales (or margin) and its log sales at the age of every observation
    ls = np.log(jl.firm_path(b.P, None, T=4 * (w.AMAX + 1))["relative_sales"].reshape(w.AMAX + 1, 4).sum(1) / 4)
    for y in ("sga_xrd", "gm"):
        fe = w.FE(e, y); x_ = fe.d
        Am = np.zeros((fe.n, w.AMAX + 1)); Am[np.arange(fe.n), x_.age.values] = 1.0; At = fe.demean(Am)
        X0 = fe.demean(x_[mom_e + tau_e].values); Ym = At @ prof[y]
        b0 = np.linalg.lstsq(X0, Ym, rcond=None)[0]; b1 = np.linalg.lstsq(np.column_stack([X0, At @ ls]), Ym, rcond=None)[0]
        print(f"  {y:8s} model: without log sales " + " ".join(f"{v:+.3f}" for v in b0[:6]) + "; with log sales " + " ".join(f"{v:+.3f}" for v in b1[:6]) + f" | log sales {b1[-1]:+.4f}")

    # ---------------------------------------------------------------- Figure 2
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt, jmp_figures as jf
    mid = np.array([2.5, 8, 13, 18, 25.5, 35.5])
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))
    for a_, y, title in ((ax[0], "sga_xrd", "a. Selling and administrative expenses"), (ax[1], "gm", "b. Gross margin")):
        i = list(mo["ys"]).index(y); bd, sd_ = mo["g"][i*k:(i+1)*k], mo["se"][i*k:(i+1)*k]; bm = mo["M"][y] @ prof[y]
        a_.axhline(0, color="#b0b0b0", lw=0.8)
        a_.errorbar(mid, 100 * bd, yerr=196 * sd_, fmt="o", ms=6, color=jf.INK, ecolor=jf.GREY, elinewidth=1.2, capsize=3, label="data, 95% interval", zorder=5)
        a_.plot(mid, 100 * bm, label="model at the estimates", **jf.LINE_A)
        a_.set(xlabel="years since founding", ylabel="points of sales, relative to ages 41+", title=title, xticks=mid, xticklabels=w.LABS[:-1])
        a_.legend(loc="upper right" if y == "sga_xrd" else "lower right", fontsize=8.5)
    tx = np.array([1, 4, 8, 15.5, 25]); styles = [jf.LINE_A, jf.LINE_B, jf.LINE_C]; marks = ["o", "s", "^"]; r = al_["sga_xrd"]
    ax[2].axhline(0, color="#b0b0b0", lw=0.8)
    for gi, g in enumerate(r["groups"]):
        col = styles[gi]["color"]
        ax[2].plot(tx, np.r_[0, 100 * r["model"][gi*4:(gi+1)*4]], **styles[gi])
        ax[2].errorbar(tx + (gi - 1) * 0.35, np.r_[0, 100 * r["b"][gi*4:(gi+1)*4]], yerr=np.r_[0, 196 * r["se"][gi*4:(gi+1)*4]], fmt=marks[gi], ms=6, color=col, ecolor=col,
                       elinewidth=1.0, capsize=2.5, mec="white", mew=0.8, zorder=5, label=g.replace("15+", "15 or more"))
    ax[2].set(xlabel="years since listing", ylabel="points of sales, relative to years 0-2", title="c. Selling and administrative expenses after listing",
              xticks=tx, xticklabels=["0-2", "3-5", "6-10", "11-20", "21+"])
    ax[2].legend(loc="lower left", fontsize=8.5)
    fig.tight_layout(); fig.savefig(os.path.join(ROOT, "figures", "sg74_within.pdf"), bbox_inches="tight"); fig.savefig(os.path.join(OUT, "fig2_within.png"), dpi=110, bbox_inches="tight")
    print(f"\nFigure 2 saved: figures/sg74_within.pdf ({time.time()-t0:.0f}s)")
