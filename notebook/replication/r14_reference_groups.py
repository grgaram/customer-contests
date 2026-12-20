"""Version 6 checks: (1) the age profile with another reference group, on firms with an observed founding year; (2) the 90% band of the
contest's effect on the markup; (3) the response of the same industry without marketing to the fall of the rate.

(1) 61% of the firm-years above forty have ages imputed from their years since listing, and on firms with a founding year alone the
baseline is rejected at 5% (J = 18.0, p = 0.04). With a group above forty kept as a dummy, moving the reference to 31-40 only reparametrizes
the same grouping (the estimates and J are identical with optimal weights), so the check drops the firm-years above forty: firms with a
founding year, ages 0 to 40, relative to ages 21-40 (four groups) or 31-40 (five groups), with firm and industry-year effects and the years
since listing as in the baseline. theta is set by the baseline margin, 33.6% (and, as a check, by the margin of the reference group).
(2) Over the draws of jmp_baseline (theta set again in each draw), the markup less the markup of the same industry without marketing.
(3) alpha -> 0 with theta set again so that the margin is 33.6% at 4.1%: the change of the margin and of profit from 5.7 to 2.5%."""
import os, sys, time, warnings
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); os.chdir(ROOT); warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import jmp_loyal as jl, jmp_within as w, jmp_baseline as b

S = ("sga_xrd", "gm")


def fit(d, bins, labs, name, L_ref=b.L_REF):
    d = d.copy(); old = w.LABS
    w.LABS = labs; d["bin"] = pd.cut(d.age, bins, labels=labs)
    try:
        mo = w.moments(d, ys=S)
        r = w.gmm(mo, L_ref=L_ref, name=name)
    finally:
        w.LABS = old
    k = len(mo["names"])
    return r, mo, k


if __name__ == "__main__":
    t0 = time.time()
    print("== 1. Reference groups, firms with an observed founding year")
    d = w.load(matched_only=True)
    print(f"   firms with a founding year: {len(d)} firm-years of {d.permno.nunique()} firms; aged 41+: {(d.age > 40).sum()} firm-years")
    rows = []
    specs = [("founding year only, ages 0+, relative to 41+ (Table O.1)", d, w.BINS, w.LABS),
             ("founding year only, ages 0-40, relative to 21-40", d[d.age <= 40], [-1, 5, 10, 15, 20, 40], ["0-5", "6-10", "11-15", "16-20", "21-40"]),
             ("founding year only, ages 0-40, relative to 31-40", d[d.age <= 40], [-1, 5, 10, 15, 20, 30, 40], ["0-5", "6-10", "11-15", "16-20", "21-30", "31-40"])]
    dall = w.load()
    specs.append(("all firms, ages 0-40, relative to 21-40", dall[dall.age <= 40], [-1, 5, 10, 15, 20, 40], ["0-5", "6-10", "11-15", "16-20", "21-40"]))
    for name, dd, bins, labs in specs:
        r, mo, k = fit(dd, bins, labs, name)
        e, se = r["est"], r["se"]
        hl = np.log(.5) / np.log(1 - e["delta"]) / 4
        print(f"   {name}: n {mo['n']['sga_xrd']} firm-years ({mo['firms']['sga_xrd']} firms); x {e['x']:.3f} ({se['x']:.3f}), delta {e['delta']:.4f} ({se['delta']:.4f}), "
              f"alpha {e['alpha']:.3f} ({se['alpha']:.3f}), theta {r['params'].theta:.2f}, half-life {hl:.1f}; J {r['J']:.2f} ({r['dof']} d.f.), p {r['p']:.3f}")
        print("      SG&A moments, data: " + " ".join(f"{100*v:+.2f}" for v in r["data"][:k]) + " | model: " + " ".join(f"{100*v:+.2f}" for v in r["model"][:k]))
        print("      margin moments, data: " + " ".join(f"{100*v:+.2f}" for v in r["data"][k:]) + " | model: " + " ".join(f"{100*v:+.2f}" for v in r["model"][k:])
              + f"; J from margins {r['contrib'][k:].sum():.1f}")
        rows.append(dict(spec=name, x=e["x"], se_x=se["x"], delta=e["delta"], se_delta=se["delta"], alpha=e["alpha"], se_alpha=se["alpha"], theta=r["params"].theta,
                         half_life=hl, J=r["J"], dof=r["dof"], p=r["p"], n=mo["n"]["sga_xrd"], firms=mo["firms"]["sga_xrd"]))
        if "21-40" in name and "founding" in name:
            r2, _, _ = fit(dd, bins, labs, name + ", theta by the reference group", L_ref=None)
            e2 = r2["est"]
            print(f"      with theta set by the margin of the reference group ({100*r2['L_ref']:.1f}%): x {e2['x']:.3f}, delta {e2['delta']:.4f}, alpha {e2['alpha']:.3f}, "
                  f"theta {r2['params'].theta:.2f}, J {r2['J']:.2f}, p {r2['p']:.3f}")
    pd.DataFrame(rows).to_csv(os.path.join(HERE, "output", "reference_groups.csv"), index=False)

    print("\n== 2. The contest's effect on the markup over the GMM covariance (theta set again in each draw)")
    for n in (2000, 4000):
        eff = np.array([100 * (jl.steady_state(p)["markup"] - jl.steady_state(p, alpha=1e-12)["markup"]) for p in b.draws(n)])
        print(f"   {n} draws: 5th {np.percentile(eff, 5):.1f}, median {np.median(eff):.1f}, 95th {np.percentile(eff, 95):.1f} points; at the estimates "
              f"{100*(jl.steady_state(b.P)['markup'] - jl.steady_state(b.P, alpha=1e-12)['markup']):.1f}")

    print("\n== 3. The same fall of the rate without marketing (alpha -> 0, theta set again so that the margin is 33.6% at 4.1%)")
    th0 = b.theta_for(b.L_REF, b.X, b.DELTA, 1e-12)
    p0 = jl.Params(theta=th0, beta=b.BETA, x=b.X, delta=b.DELTA, alpha=1e-12)
    ss = lambda p, r: jl.steady_state(p.with_(beta=(1 + r) ** -0.25))
    for lab, (r1, r2) in (("centered, 5.7 to 2.5%", (0.057, 0.025)), ("safe-rate levels, 3.9 to 0.7%", (0.039, 0.007))):
        A, B = ss(p0, r1), ss(p0, r2); Ac, Bc = ss(b.P, r1), ss(b.P, r2)
        print(f"   {lab}: theta {th0:.3f}; without marketing: margin {100*(B['margin']-A['margin']):+.2f}, marketing {100*(B['marketing_to_sales']-A['marketing_to_sales']):+.2f}, "
              f"profit {100*(B['profit_to_sales']-A['profit_to_sales']):+.2f} points of sales; with the contest: margin {100*(Bc['margin']-Ac['margin']):+.2f}, "
              f"marketing {100*(Bc['marketing_to_sales']-Ac['marketing_to_sales']):+.2f}, profit {100*(Bc['profit_to_sales']-Ac['profit_to_sales']):+.2f}")
    print(f"\n[r14_reference_groups: {time.time() - t0:.0f} seconds]")
