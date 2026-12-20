"""JME check (lite 2.4 and the sample audit): the overhead elasticity at long horizons, and how the Compustat sample is built.

1. Mature firms (aged 41+ at the start of the difference): change of SG&A excluding R&D over sales on the change of log sales over 1-,
   5-, 10- and 20-year differences within spells of consecutive years, with year effects (the design of r10_overhead.py, Step 2.1),
   for all changes and separately for rises and falls of sales (one regression with the positive and negative parts).
2. Sample: from the founding years of Ritter's file to the estimation sample of Section 4.1; firms without a founding year (ages
   imputed at years since listing plus seven) by age group; financial firms and utilities (SIC codes from a name link to the SEC
   files, which cover part of the sample).
3. The levels of firms aged 41+ (gross margin 33.6%, SG&A excluding R&D 19.0%, advertising 2.8%, operating margin 15.4%): means of
   ratios winsorized at the pooled 1st and 99th percentiles, each over its own firm-years; the same on the common firm-years.
4. Table O.3: the two rows at lambda 0.4 (o set again; o held at 8.7%), with J to four decimals."""
import os, sys, re, time, pickle, warnings
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); sys.path.insert(0, HERE); os.chdir(ROOT); warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import jmp_loyal as jl, jmp_within as w, jmp_baseline as b

DATA = w.DATA


def spells(d):
    full = pd.read_parquet(os.path.join(DATA, "firms_public", "cz_firmyear.parquet"))[["permno", "year", "sgr"]].sort_values(["permno", "year"])
    ok = (full.groupby("permno").year.diff() == 1) & full.sgr.notna() & (full.sgr > -0.99)
    full["seg"] = (~ok).groupby(full.permno).cumsum()
    full["lsales"] = np.log1p(full.sgr.where(ok, 0.0).clip(lower=-0.99)).groupby([full.permno, full.seg]).cumsum()
    e = d.merge(full[["permno", "year", "seg", "lsales"]], on=["permno", "year"], how="left")
    e["firm_seg"] = e.permno.astype(str) + "_" + e.seg.astype(str)
    return e


def long_diff(e, gap, ycol="sga_xrd", min_age=41):
    m = e.dropna(subset=["lsales", ycol]).sort_values(["firm_seg", "year"])
    lag = m[["firm_seg", "year", "lsales", ycol, "age"]].rename(columns={"lsales": "ls0", ycol: "y0", "age": "agelag"}); lag["year"] += gap
    q = m.merge(lag, on=["firm_seg", "year"]); q = q[q.agelag >= min_age].copy()
    q["dy"] = q[ycol] - q.y0; q["dx"] = q.lsales - q.ls0
    q = q[q.dx.between(q.dx.quantile(0.01), q.dx.quantile(0.99))].copy()
    dm = lambda s: (s - s.groupby(q.year).transform("mean")).values
    out = {}
    for lab, X in (("all", dm(q.dx)[:, None]), ("split", np.column_stack([dm(q.dx.clip(lower=0)), dm(q.dx.clip(upper=0)), dm((q.dx > 0).astype(float))]))):
        Y = dm(q.dy); XtXi = np.linalg.inv(X.T @ X); bb = XtXi @ X.T @ Y; res = Y - X @ bb
        Sc = pd.DataFrame(X * res[:, None]).groupby(q.permno.values).sum().values; V = XtXi @ Sc.T @ Sc @ XtXi
        out[lab] = (bb, np.sqrt(np.diag(V)))
    out["n"], out["firms"], out["up"] = len(q), q.permno.nunique(), float((q.dx > 0).mean())
    return out


if __name__ == "__main__":
    t0 = time.time(); pd.set_option("display.width", 250)
    d = w.load(); e = spells(d)
    o_base = 0.190 - jl.steady_state(b.P)["marketing_to_sales"]
    print("== 1. Mature firms (aged 41+ at the start): change of SG&A excl. R&D over sales on the change of log sales, year effects, clustered by firm")
    print(f"   lambda = -slope / o with o = {100*o_base:.1f}% (SG&A less the model's marketing); in brackets with o = 19.0% (all of SG&A)")
    for gap in (1, 5, 10, 20):
        r = long_diff(e, gap); (bb, se), (bs, ss) = r["all"], r["split"]
        print(f"   {gap:2d}-year: slope {bb[0]:+.4f} ({se[0]:.4f}), lambda {-bb[0]/o_base:.2f} ({se[0]/o_base:.2f}) [{-bb[0]/0.19:.2f}], 90% upper {(-bb[0]+1.645*se[0])/o_base:.2f}; "
              f"n {r['n']}, firms {r['firms']}, rises {r['up']:.0%} | rises: {bs[0]:+.4f} ({ss[0]:.4f}), lambda {-bs[0]/o_base:.2f}; falls: {bs[1]:+.4f} ({ss[1]:.4f}), lambda {-bs[1]/o_base:.2f}")

    print("\n== 2. Sample construction (Section 4.1)")
    c = pd.read_parquet(os.path.join(DATA, "firms_public", "cz_firmyear.parquet")); ind = pd.read_parquet(os.path.join(DATA, "firms_public", "cz_industry_ids.parquet"))
    r = pd.read_csv(os.path.join(DATA, "ritter", "ipo_founding.csv")); r["permno"] = pd.to_numeric(r.permno, errors="coerce")
    print(f"   Ritter's file: {len(r)} offerings; with a CRSP number {r.permno.notna().sum()}; with a founding year 1600-2030 {(r.permno.notna() & r.founding.between(1600, 2030)).sum()}")
    r = r[r.permno.notna() & r.founding.between(1600, 2030)].sort_values("offer_date").drop_duplicates("permno")
    F = set(r.permno.astype(int))
    first = c.groupby("permno").year.min().rename("first")
    cc = c.merge(first, on="permno").merge(r[["permno", "founding"]], on="permno", how="left")
    steps = [("firms with a founding year (one per CRSP number)", F)]
    s1 = cc[cc.permno.isin(F)]; steps.append(("... in the Compustat ratios", set(s1.permno)))
    s2 = s1.merge(ind, on=["permno", "year"], how="inner"); steps.append(("... with an industry", set(s2.permno)))
    s3 = s2[s2.year.between(1980, 2024)]; steps.append(("... in data years 1980-2024", set(s3.permno)))
    s4 = s3[s3.year - s3.founding >= 0]; steps.append(("... at ages 0 or more", set(s4.permno)))
    for lab, S in steps:
        print(f"   {lab:55s} {len(S):6d} firms")
    for y in ("sga_xrd", "gm"):
        s5 = s4[s4[y].notna()]; print(f"   ... with {y:7s} {s5.permno.nunique():6d} firms, {len(s5)} firm-years")
    dd, mom, tau = w.design(d, "age")
    for y in ("sga_xrd", "gm"):
        fe = w.FE(dd, y); u = fe.d
        print(f"   estimation sample, {y}: {fe.n} firm-years of {u.permno.nunique()} firms; with a founding year {u.matched.sum()} firm-years of {u[u.matched].permno.nunique()} firms; "
              f"ages imputed (years since listing + 7) {(~u.matched).sum()} firm-years ({(~u.matched).mean():.1%}) of {u[~u.matched].permno.nunique()} firms")
        print("      imputed share by age group: " + "  ".join(f"{l}: {(~u[u.bin == l].matched).mean():.0%}" for l in w.LABS) + f"; first year of imputed firms in the files: "
              f"median {u[~u.matched].groupby('permno')['first'].first().median():.0f}, share present in the first year of the files ({c.year.min()}) or before 1975: {(u[~u.matched].groupby('permno')['first'].first() < 1975).mean():.0%}")
    # financial firms and utilities: SIC from an exact name link of Ritter's offerings to the SEC files
    a = pd.read_csv(os.path.join(DATA, "sec", "sec_all_industries.csv"))[["cik", "name", "sic"]].drop_duplicates("cik")
    rr = pd.read_csv(os.path.join(DATA, "ritter", "ipo_founding.csv")); rr["permno"] = pd.to_numeric(rr.permno, errors="coerce"); rr = rr.dropna(subset=["permno"])
    SUF = r"\b(INC|CORP|CORPORATION|CO|COMPANY|LTD|LLC|LP|PLC|HOLDINGS?|GROUP|THE|INCORPORATED|NV|SA|AG|TRUST|BANCORP|FINANCIAL)\b"
    norm = lambda s: " ".join(re.sub(SUF, " ", re.sub(r"[^A-Z0-9 ]", " ", str(s).upper())).split())
    a["k"] = a.name.map(norm); rr["k"] = rr.name.map(norm)
    a = a[a.k.str.len() > 3].drop_duplicates("k", keep=False); rr = rr[rr.k.str.len() > 3].drop_duplicates("k", keep=False)
    x = rr.merge(a, on="k")[["permno", "sic"]].drop_duplicates("permno")
    fin = x[x.sic.between(6000, 6999)].permno; ut = x[x.sic.between(4900, 4999)].permno
    print(f"   SIC by an exact name link of offerings to the SEC files: {len(x)} firms linked, of which {len(fin)} financial and {len(ut)} utilities")
    for y in ("sga_xrd", "gm"):
        u = w.FE(dd, y).d; L = u[u.permno.isin(x.permno)]
        print(f"   {y}: linked firm-years {len(L)}; financial {L.permno.isin(fin).sum()} ({L.permno.isin(fin).mean():.1%}), utilities {L.permno.isin(ut).sum()}")
    # the age-group moments without the linked financial firms
    mo = w.moments(d[~d.permno.isin(fin)], ys=("sga_xrd", "gm"))
    base = pickle.load(open(os.path.join(HERE, "output", "moments_age_listing.pkl"), "rb"))
    print("   moments without the linked financial firms, SG&A: " + " ".join(f"{100*v:+.2f}" for v in mo["b"]["sga_xrd"]) + " | baseline " + " ".join(f"{100*v:+.2f}" for v in base["b"]["sga_xrd"]))
    print("                                          margin: " + " ".join(f"{100*v:+.2f}" for v in mo["b"]["gm"]) + " | baseline " + " ".join(f"{100*v:+.2f}" for v in base["b"]["gm"]))

    print("\n== 3. Levels of firms aged 41+ (data years 1980-2024)")
    ref = d[d.bin == "41+"]
    for v in ("gm", "sga_xrd", "adv", "opm"):
        print(f"   {v:8s}: mean of winsorized ratios {100*ref[v].mean():5.1f}% over {ref[v].notna().sum()} firm-years of {ref[ref[v].notna()].permno.nunique()} firms; median {100*ref[v].median():5.1f}%; "
              f"imputed ages {(~ref[ref[v].notna()].matched).mean():.0%}")
    cm = ref.dropna(subset=["gm", "sga_xrd", "opm"])
    print(f"   common firm-years with gm, SG&A and opm ({len(cm)}): gm {100*cm.gm.mean():.1f}, SG&A {100*cm.sga_xrd.mean():.1f}, gm - SG&A {100*(cm.gm - cm.sga_xrd).mean():.1f}, opm {100*cm.opm.mean():.1f}; "
          f"medians gm {100*cm.gm.median():.1f}, SG&A {100*cm.sga_xrd.median():.1f}, opm {100*cm.opm.median():.1f}")
    raw = c.merge(d[["permno", "year", "bin"]], on=["permno", "year"])
    rr_ = raw[raw.bin == "41+"].dropna(subset=["gm", "sga_xrd", "opm", "rd_sale"])
    q = rr_[rr_.rd_sale.between(0, 1)]
    print(f"   unwinsorized, common firm-years with R&D reported ({len(q)}): gm - SG&A excl. R&D {100*(q.gm - q.sga_xrd).mean():.1f}, opm {100*q.opm.mean():.1f}, opm + R&D {100*(q.opm + q.rd_sale).mean():.1f}, "
          f"gm - SG&A incl. R&D {100*(q.gm - q.sga).mean():.1f}")
    print(f"   advertising: reported (positive) in {ref.adv.notna().mean():.0%} of the firm-years aged 41+; the 2.8% is the mean over those")

    print("\n== 4. Table O.3, the two rows at lambda 0.4 (exact J)")
    import r10_overhead as r10
    mo3 = pickle.load(open(os.path.join(HERE, "output", "moments_age_listing.pkl"), "rb")); mo = w.sub(mo3, ("sga_xrd", "gm")); k = len(mo["names"]); g = mo["g"]; refv = mo["levels"]["sga_xrd"]
    ee, mom_, tau_ = w.design(e, "age")
    fl = w.FE(ee.dropna(subset=["lsales"]), "lsales", fes=("firm_seg", "iy")); bl, Vl, _ = r10.reg(fl, mom_ + tau_, "lsales", k)
    ee["fit"] = ee[mom_ + tau_].values @ bl
    ee["dl"] = (ee.lsales - ee.groupby("firm_seg").lsales.transform("mean")) + ee.groupby("firm_seg").fit.transform("mean")
    ee["dl"] = ee.dl.fillna(ee.fit); ee["dl"] = ee.dl.clip(ee.dl.quantile(0.01), ee.dl.quantile(0.99))
    fe = w.FE(ee, "sga_xrd"); u = fe.d; X = fe.demean(u[mom_ + tau_].values.astype(float)); P_ = np.linalg.inv(X.T @ X) @ X.T
    h04 = (P_ @ fe.demean(np.expm1(-0.4 * u.dl.values))[:, 0])[:k]
    rows = {}
    for lab, ofix in (("o set again", None), ("o held at 8.7%", refv - jl.steady_state(b.P)["marketing_to_sales"])):
        r10.H_ADD, r10.SGA_REF, r10.O_FIX = h04, refv, ofix; w.model_vec = r10.model_vec_overhead
        rr4 = w.gmm(mo, name=lab); rows[lab] = rr4; dv = w.derived(rr4["params"], b.ADV_SHARE)
        print(f"   {lab:15s}: x {rr4['est']['x']:.4f}, delta {rr4['est']['delta']:.5f}, alpha {rr4['est']['alpha']:.4f}, theta {rr4['params'].theta:.4f}; J {rr4['J']:.4f} (p {rr4['p']:.4f}); "
              f"half-life {dv['half_life']:.2f}, marketing {dv['mkt']:.2f}%, chi_alpha {dv['chi_a']:.3f}, markup0 {dv['markup0']:.4f}")
        print("      J contributions, SG&A: " + " ".join(f"{v:.2f}" for v in rr4["contrib"][:k]) + " | margin: " + " ".join(f"{v:.2f}" for v in rr4["contrib"][k:]))
    w.model_vec = r10._orig
    pickle.dump({k_: dict(est=v["est"], se=v["se"], J=v["J"], theta=v["params"].theta) for k_, v in rows.items()}, open(os.path.join(HERE, "output", "overhead_lambda04.pkl"), "wb"))
    print(f"\n[r12_overhead_sample: {time.time() - t0:.0f} seconds]")
