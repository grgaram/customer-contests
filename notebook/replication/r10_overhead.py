"""Diagnostic (not in the paper): can overhead that grows less than in proportion to sales account for the profile of SG&A by age?
SG&A over sales = marketing over sales + o exp(-lambda dl), where o is overhead over sales at a mature firm and dl the log of the
firm's sales relative to its mature size; lambda = 0: overhead in proportion to sales (the paper); lambda = 1: fixed overhead.
Exact, at every firm-year: the regression of exp(-lambda dl) - 1 on the age groups (same effects and controls as the moments) gives
h(lambda), and the model's SG&A moments become those of marketing plus o h(lambda), with o = SG&A of firms aged 41+ less the model's
steady-state marketing, and theta set again so that the margin is the gross margin of those firms. The data moments and their
12 x 12 covariance are those of r02_lifecycle.py."""
import os, sys, time, pickle, warnings
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); os.chdir(ROOT)
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, multiprocessing as mp
from scipy.stats import chi2
from scipy.optimize import minimize_scalar
import jmp_loyal as jl, jmp_within as w, jmp_baseline as b
S = ("sga_xrd", "gm"); LAMS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 1.0]
_orig = w.model_vec; H_ADD = None; SGA_REF = None; O_FIX = None

def model_vec_overhead(p, mo):
    v = _orig(p, mo)
    if v is None or H_ADD is None:
        return v
    o = O_FIX if O_FIX is not None else SGA_REF - jl.steady_state(p)["marketing_to_sales"]
    if o < 0:
        return None
    v = v.copy(); k = len(mo["names"]); i = list(mo["ys"]).index("sga_xrd"); v[i * k:(i + 1) * k] += o * H_ADD
    return v

def job(args):
    global H_ADD, SGA_REF
    lam, h, mo, ref = args
    H_ADD, SGA_REF = (None if lam == 0 else h), ref
    w.model_vec = model_vec_overhead
    return lam, w.gmm(mo, name=f"lambda {lam}")

def reg(fe, cols, ycol, k):
    dd = fe.d; X = fe.demean(dd[cols].values.astype(float)); Y = fe.demean(dd[ycol].values.astype(float))[:, 0]
    XtXi = np.linalg.pinv(X.T @ X); bb = XtXi @ X.T @ Y; e = Y - X @ bb
    Sc = pd.DataFrame(X * e[:, None]).groupby(dd.permno.values).sum().values; V = XtXi @ Sc.T @ Sc @ XtXi
    return bb, V, XtXi @ X.T

if __name__ == "__main__":
    t0 = time.time()
    d = w.load()
    mo3 = pickle.load(open(os.path.join(HERE, "output", "moments_age_listing.pkl"), "rb")); mo = w.sub(mo3, S); k = len(mo["names"])
    ref = mo["levels"]["sga_xrd"]; g = mo["g"]; W = np.linalg.inv(mo["V"])
    print(f"== Data: {len(d)} firm-years; SG&A excl. R&D of firms aged 41+ {ref:.3f}, gross margin {mo['levels']['gm']:.3f}; baseline marketing {b.P and jl.steady_state(b.P)['marketing_to_sales']:.3f}")
    print("   SG&A by age (data):", " ".join(f"{v:+.3f}" for v in g[:k]), "| gross margin:", " ".join(f"{v:+.3f}" for v in g[k:]))
    # log sales, cumulated from growth within spells of consecutive years (level free within a spell)
    full = pd.read_parquet(os.path.join(w.DATA, "firms_public", "cz_firmyear.parquet"))[["permno", "year", "sgr"]].sort_values(["permno", "year"])
    ok = (full.groupby("permno").year.diff() == 1) & full.sgr.notna() & (full.sgr > -0.99)
    full["seg"] = (~ok).groupby(full.permno).cumsum()
    full["lsales"] = np.log1p(full.sgr.where(ok, 0.0).clip(lower=-0.99)).groupby([full.permno, full.seg]).cumsum()
    e = d.merge(full[["permno", "year", "seg", "lsales"]], on=["permno", "year"], how="left")
    e["firm_seg"] = e.permno.astype(str) + "_" + e.seg.astype(str)
    e, mom, tau = w.design(e, "age")
    # the profile of log sales by age, pi_g (firm-spell and industry-year effects, years since listing controlled)
    fl = w.FE(e.dropna(subset=["lsales"]), "lsales", fes=("firm_seg", "iy")); bl, Vl, _ = reg(fl, mom + tau, "lsales", k)
    print("\n== pi_g: log sales by age relative to 41+ (within firms):", " ".join(f"{n[4:]}: {v:+.3f} ({s:.3f})" for n, v, s in zip(mom, bl[:k], np.sqrt(np.diag(Vl))[:k])),
          "| years since listing:", " ".join(f"{v:+.3f}" for v in bl[k:]), f"| n {fl.n}")
    # log sales of each firm-year relative to its mature size: within-spell deviation plus the spell's mean position on the profile
    e["fit"] = e[mom + tau].values @ bl
    e["dl"] = (e.lsales - e.groupby("firm_seg").lsales.transform("mean")) + e.groupby("firm_seg").fit.transform("mean")
    e["dl"] = e.dl.fillna(e.fit); e["dl"] = e.dl.clip(e.dl.quantile(0.01), e.dl.quantile(0.99))
    print(f"   dl, log sales relative to mature size: mean by age group", " ".join(f"{l}: {e.loc[e.bin == l, 'dl'].mean():+.2f}" for l in w.LABS), f"; 1st and 99th percentiles {e.dl.min():+.2f}, {e.dl.max():+.2f}")
    fe = w.FE(e, "sga_xrd"); dd = fe.d; X = fe.demean(dd[mom + tau].values.astype(float)); P_ = np.linalg.inv(X.T @ X) @ X.T
    hfun = lambda lam: (P_ @ fe.demean(np.expm1(-lam * dd.dl.values))[:, 0])[:k]
    chk = (P_ @ fe.demean(dd.sga_xrd.values)[:, 0])[:k]; print("   check, SG&A moments reproduced:", bool(np.allclose(chk, g[:k], atol=1e-8)))

    print("\n== Step 1. Re-estimation with overhead of elasticity 1 - lambda to sales (exact; theta set again; o = SG&A of mature firms less marketing)")
    hs = {lam: hfun(lam) for lam in LAMS}
    with mp.get_context("fork").Pool(8) as pool:
        res = dict(pool.map(job, [(lam, hs[lam], mo, ref) for lam in LAMS]))
    rows = []
    for lam in LAMS:
        r = res[lam]; p = r["params"]; dv = w.derived(p, b.ADV_SHARE); o = ref - dv["mkt"] / 100
        left = 1 - o * hs[lam][0] / g[0] if lam > 0 else 1.0
        rows.append({"lambda": lam, "x": f"{r['est']['x']:.2f} ({r['se']['x']:.2f})", "delta": f"{r['est']['delta']:.4f} ({r['se']['delta']:.4f})", "alpha": f"{r['est']['alpha']:.2f} ({r['se']['alpha']:.2f})",
                     "theta": round(p.theta, 2), "J (p)": f"{r['J']:.1f} ({r['p']:.2f})", "overhead o, %": round(100 * o, 1), "overhead part of age 0-5 gap, pts": round(100 * o * hs[lam][0], 1),
                     "goodwill share left, ages 0-5": round(left, 2), "half-life": round(dv["half_life"], 1), "marketing %": round(dv["mkt"], 1), "welfare %": round(dv["welfare_all"], 1),
                     "welfare adv %": round(dv["welfare_adv"], 1), "chi_alpha": round(dv["chi_a"], 2), "markup": round(dv["markup"], 2), "markup0": round(dv["markup0"], 2)})
    T = pd.DataFrame(rows); pd.set_option("display.width", 320); pd.set_option("display.max_columns", 40); print(T.to_string(index=False))
    print("   h(lambda), ages 0-5 ... 31-40:"); [print(f"   {lam}: " + " ".join(f"{v:+.4f}" for v in hs[lam])) for lam in LAMS[1:]]

    # the same at lambda 0.4 with overhead held at its baseline value, SG&A of mature firms less the baseline's marketing
    O_FIX = ref - jl.steady_state(b.P)["marketing_to_sales"]; H_ADD, SGA_REF = hs[0.4], ref; w.model_vec = model_vec_overhead
    r = w.gmm(mo, name="lambda 0.4, o fixed"); dv = w.derived(r["params"], b.ADV_SHARE)
    print(f"\n== Step 1c. lambda 0.4 with o held at {100*O_FIX:.1f}% of sales: x {r['est']['x']:.2f} ({r['se']['x']:.2f}), delta {r['est']['delta']:.4f} ({r['se']['delta']:.4f}), alpha {r['est']['alpha']:.2f} ({r['se']['alpha']:.2f}), "
          f"theta {r['params'].theta:.2f}, J {r['J']:.1f} (p {r['p']:.2f}); goodwill share left at ages 0-5 {1 - O_FIX*hs[0.4][0]/g[0]:.2f}; half-life {dv['half_life']:.1f}, marketing {dv['mkt']:.1f}%, welfare {dv['welfare_all']:.1f}%, chi_alpha {dv['chi_a']:.2f}, markup {dv['markup']:.2f}")
    O_FIX = None; H_ADD = None; w.model_vec = _orig

    print("\n== Step 1b. Pure overhead, no goodwill (psi = 0): SG&A moments o h(lambda), gross-margin moments zero; o and lambda free; same 12 moments")
    best = None
    for lam in np.r_[np.arange(0.05, 2.01, 0.05)]:
        a = np.r_[hfun(lam), np.zeros(k)]; o = float(a @ W @ g / (a @ W @ a)); J = float((g - o * a) @ W @ (g - o * a))
        oc = min(max(o, 0.0), ref); Jc = float((g - oc * a) @ W @ (g - oc * a))
        if best is None or J < best[0]: best = (J, lam, o)
        if abs(lam * 20 - round(lam * 20)) < 1e-9 and round(lam, 2) in (0.1, 0.2, 0.3, 0.5, 1.0, 1.5, 2.0):
            print(f"   lambda {lam:.2f}: o {100*o:6.1f}% of sales, J {J:6.1f}; with o at most the whole of SG&A ({100*ref:.0f}%): o {100*oc:5.1f}%, J {Jc:6.1f}")
    J0 = float(g @ W @ g)
    print(f"   best: lambda {best[1]:.2f}, o {100*best[2]:.1f}% of sales, J {best[0]:.1f} with 10 d.f., p {chi2.sf(best[0], 10):.4f}; no profile at all: J {J0:.1f} (12 d.f.); the paper's model: J {res[0.0]['J']:.1f} (9 d.f.), p {res[0.0]['p']:.2f}")
    Jg = float(g[k:] @ np.linalg.inv(mo["V"][k:, k:]) @ g[k:]); print(f"   gross-margin moments alone against zero: J {Jg:.1f} (6 d.f.), p {chi2.sf(Jg, 6):.3f}")

    print("\n== Step 2.1. Mature firms (aged 41+ at both ends): five-year changes within firms, change of SG&A/sales on change of log sales, year effects")
    o_base = ref - jl.steady_state(b.P)["marketing_to_sales"]
    m = e.dropna(subset=["lsales", "sga_xrd"]).sort_values(["firm_seg", "year"])
    for gap in (5, 1):
        lag = m[["firm_seg", "year", "lsales", "sga_xrd", "age"]].rename(columns={"lsales": "ls0", "sga_xrd": "sga0", "age": "agelag"}); lag["year"] += gap
        q = m.merge(lag, on=["firm_seg", "year"]); q = q[q.agelag >= 41].copy()
        q["dy"] = q.sga_xrd - q.sga0; q["dx"] = q.lsales - q.ls0
        q = q[q.dx.between(q.dx.quantile(0.01), q.dx.quantile(0.99))]
        dy = q.dy - q.groupby("year").dy.transform("mean"); dx = q.dx - q.groupby("year").dx.transform("mean")
        bb = float(dx @ dy / (dx @ dx)); sc = pd.Series((dx * (dy - bb * dx)).values).groupby(q.permno.values).sum(); se = float(np.sqrt((sc ** 2).sum()) / (dx @ dx))
        print(f"   {gap}-year changes: slope {bb:+.4f} ({se:.4f}), n {len(q)}, firms {q.permno.nunique()}; lambda = -slope/o: with o {100*o_base:.1f}% (SG&A less the model's marketing) {-bb/o_base:.2f} ({se/o_base:.2f}), "
              f"upper end of the 90% interval {(-bb + 1.645*se)/o_base:.2f}; with o {100*ref:.1f}% (all of SG&A) {-bb/ref:.2f} ({se/ref:.2f}), upper end {(-bb + 1.645*se)/ref:.2f}")

    print("\n== Step 2.2. Firms that listed aged 15+: log sales and SG&A after listing, relative to their first three years; lambda from the residuals of panel (c) of Figure 2")
    grp = ((-100, 4, "listed aged 0-4"), (5, 14, "listed aged 5-14"), (15, 1000, "listed aged 15+")); cols = []
    for a_, b_, gname in grp:
        for lo, hi in w.TAU:
            c = f"{gname}|{lo}"; e[c] = (e.matched & e.age0.between(a_, b_) & e.age_l.between(lo, hi)).astype(float); cols.append(c)
    f1 = w.FE(e.dropna(subset=["lsales"]), "lsales", fes=("firm_seg", "iy")); bG, VG, _ = reg(f1, cols, "lsales", 12)
    f2 = w.FE(e, "sga_xrd"); bS, VS, PS = reg(f2, cols, "sga_xrd", 12)
    mk = w.profile(b.P)[0]; A = np.zeros((f2.n, w.AMAX + 1)); A[np.arange(f2.n), f2.d.age.values] = 1.0; modS = PS @ f2.demean(A) @ mk
    for gi, (_, _, gname) in enumerate(grp):
        sl = slice(4 * gi, 4 * gi + 4)
        print(f"   {gname:17s} log sales G_k: " + " ".join(f"{v:+.2f} ({s:.2f})" for v, s in zip(bG[sl], np.sqrt(np.diag(VG))[sl])) + " | SG&A, pts: " + " ".join(f"{100*v:+.1f} ({100*s:.1f})" for v, s in zip(bS[sl], np.sqrt(np.diag(VS))[sl]))
              + " | model: " + " ".join(f"{100*v:+.1f}" for v in modS[sl]))
    sl = slice(8, 12); G = bG[sl]; r = bS[sl] - modS[sl]; Vi = np.linalg.inv(VS[sl, sl])
    for olab, o in ((f"o {100*o_base:.1f}%", o_base), (f"o {100*ref:.1f}% (all of SG&A)", ref)):
        f = lambda lam: float((r - o * np.expm1(-lam * G)) @ Vi @ (r - o * np.expm1(-lam * G)))
        lam = minimize_scalar(f, bounds=(-2, 3), method="bounded").x; D = -o * G * np.exp(-lam * G); se = 1 / np.sqrt(D @ Vi @ D)
        print(f"   late listers, GLS on the four residuals, {olab}: lambda {lam:+.2f} ({se:.2f}), upper end of the 90% interval {lam + 1.645*se:.2f}; fit {f(lam):.1f} (3 d.f.), at lambda 0 {f(0.0):.1f}")
    print(f"\n[r10_overhead: {time.time() - t0:.0f} seconds]")
