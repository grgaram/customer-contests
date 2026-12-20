"""Three polish computations, all recomputed from the data and the model (no number carried over from earlier runs).

1. eta: buyers who hold goodwill with their own elasticity eta = r theta, r in {0.5, 0.8, 1, 1.25, 1.5, 2}. For each r the
   within-firm GMM of r02 is estimated again (SG&A and gross-margin moments, theta set so that the margin equals the gross margin
   of firms aged 41+); the steady state gives marketing over sales and the contest's effect on the markup (markup less the
   markup at alpha -> 0). Accounting bound: marketing cannot exceed SG&A excluding R&D of firms aged 41+, nor fall short of
   their advertising; the cutoffs of eta/theta where it equals each (and the advertising of all non-financial corporations,
   2021-23) are solved continuously, with the GMM estimated again at every trial value.
2. The newborn firm of the model at the paper's baseline (jmp_baseline.P): marketing over sales, gross margin and its gap to the
   steady state, profit after marketing, by year of age 0-5, raw (before the regression with firm and industry-year effects),
   against the model's own 0-5 moment after that regression and the data's. Then alpha from the 0-5 moments alone (x and delta
   held at the re-estimated baseline), and the leave-one-out sensitivity of the estimates to each of the 12 moments and each
   of the 6 age groups.
3. Welfare: the consumption-equivalent cost of the contest (formula of r01_model.py) (a) with all marketing as combative labor,
   (b) as in the paper's lower bound, with the contest's markup at the estimates and only advertising's part of marketing as
   labor, (c) consistently: a contest whose marketing IS advertising (alpha chosen so that marketing over sales equals measured
   advertising; theta set again for the margin, or held), markup and labor from the same contest. Advertising: listed firms
   aged 41+ (Compustat, computed here) and all non-financial corporations 2021-23 (tax data, computed here). Tax recoveries at
   tau 0.25, 1, 1.68, 4, the limit, and the tau that recovers half. The ceiling of the markup as alpha -> 0.99 and alpha -> 1.
   The fall of the centred rate (Table 3) with the contest and in the same industry without marketing (alpha -> 0).
Writes output/polish_v6.json with the numbers that the text prints (checked at the end of the notebook)."""
import os, sys, re, time, warnings
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); sys.path.insert(0, HERE); os.chdir(ROOT); warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.optimize import brentq
import json
import jmp_loyal as jl, jmp_within as w, jmp_baseline as b, jmp_estimate as je, jmp_tax as jt
import r13_rates_markov as r13

S = ("sga_xrd", "gm")
OUT = os.path.join(HERE, "output")
TEX = os.path.join(ROOT, "..", "drafts")
lines = []


def log(s=""):
    print(s, flush=True); lines.append(s)


def subset(mo, keep):
    """Moments restricted to keep = [(outcome, row)], in the order of mo['ys']."""
    k = len(mo["names"]); ys = [y for y in mo["ys"] if any(y == q[0] for q in keep)]
    rows = {y: sorted(r for (yy, r) in keep if yy == y) for y in ys}
    idx = np.concatenate([[list(mo["ys"]).index(y) * k + r for r in rows[y]] for y in ys]).astype(int)
    return dict(mo, ys=tuple(ys), M={y: mo["M"][y][rows[y]] for y in ys}, g=mo["g"][idx], V=mo["V"][np.ix_(idx, idx)], se=mo["se"][idx])


def paper_says(phrase, file, n=420):
    if not os.path.exists(os.path.join(TEX, file)):
        return f"({file} is not in this folder)"
    t = re.sub(r"\s+", " ", open(os.path.join(TEX, file)).read())
    i = t.find(phrase)
    return t[i:i + n] + " ..." if i >= 0 else f"(not found: {phrase})"


h = lambda s: -np.log(s["markup"]) - 1 / s["markup"]


def cost(p, share=1.0, tau=0.0):
    s, s0 = jl.steady_state(p), jl.steady_state(p, alpha=1e-12)
    return 1 - np.exp(h(s) - h(s0) - s["marketing_to_sales"] * share / (1 + tau))


def recovery(p, share, tau):
    return (cost(p, share) - cost(p, share, tau)) / cost(p, share)


def tau_half(p, share):
    if recovery(p, share, 1e9) <= 0.5:
        return np.nan
    return brentq(lambda t: recovery(p, share, t) - 0.5, 1e-9, 1e6)


def branch_fit(moS, r, start):
    """GMM at eta = r theta from one starting value only, to follow one branch of the estimates."""
    old = list(w.STARTS); w.STARTS[:] = [start]
    try:
        res = w.gmm(moS, r_eta=r, name=f"eta {r:.5f} theta, one start")
    finally:
        w.STARTS[:] = old
    p = res["params"]; s, s_0 = jl.steady_state(p), jl.steady_state(p, alpha=1e-12)
    return dict(eta_over_theta=r, x=res["est"]["x"], delta=res["est"]["delta"], alpha=res["est"]["alpha"], se_alpha=res["se"]["alpha"], theta=p.theta,
                J=res["J"], p=res["p"], marketing_pct=100 * s["marketing_to_sales"], markup=s["markup"], markup_no_mkt=s_0["markup"],
                contest_pts=100 * (s["markup"] - s_0["markup"]), markup_total_cost=s["markup_total_cost"], profit_pct=100 * s["profit_to_sales"])


def sga_cutoff(moS, hi_start, lo_start, lo=0.80, hi=0.85, log=print):
    """Below about 0.8 theta the best fit has alpha near one and marketing above all SG&A excluding R&D; above, a fit with lower alpha
    and marketing below it is better. Both branches move continuously, so the cutoff is where their J are equal."""
    memo = {}
    def J_of(r_, which):
        if (r_, which) not in memo:
            memo[(r_, which)] = branch_fit(moS, r_, hi_start if which == "hi" else lo_start)
        return memo[(r_, which)]
    rs = brentq(lambda r_: J_of(r_, "hi")["J"] - J_of(r_, "lo")["J"], lo, hi, xtol=1e-4)
    H, L = J_of(rs, "hi"), J_of(rs, "lo")
    log(f"   the two branches of the estimates at eta/theta {rs:.4f}: alpha {H['alpha']:.3f}, J {H['J']:.3f}, marketing {H['marketing_pct']:.2f}%, contest effect "
        f"{H['contest_pts']:.2f} points | alpha {L['alpha']:.3f}, J {L['J']:.3f}, marketing {L['marketing_pct']:.2f}%, contest effect {L['contest_pts']:.2f} points "
        f"(x {L['x']:.3f}, delta {L['delta']:.4f}, theta {L['theta']:.3f}, markup over production and marketing cost {L['markup_total_cost']:.4f})")
    return rs, H, L


def extras(adv, log=print):
    """Numbers for Table 1 and Section 5.1: the contest's effect and the consistent advertising-only cost over the 4,000 draws of
    the bands (jmp_baseline.draws, theta set again in each draw); the contest's effect in the rows of the profile across cohorts."""
    out = {}
    D = b.draws(4000)
    eff = np.array([100 * (jl.steady_state(p)["markup"] - jl.steady_state(p, alpha=1e-12)["markup"]) for p in D])
    costs, alphas = [], []
    for p in D:
        f = lambda a: jl.steady_state(p.with_(alpha=a, theta=b.theta_for(b.L_REF, p.x, p.delta, a)))["marketing_to_sales"] - adv
        if f(0.999) <= 0:
            continue
        a1 = brentq(f, 1e-7, 0.999); q = p.with_(alpha=a1, theta=b.theta_for(b.L_REF, p.x, p.delta, a1))
        costs.append(100 * cost(q, 1.0)); alphas.append(a1)
    out["draws"] = len(D)
    out["effect_band"] = [float(np.percentile(eff, 5)), float(np.median(eff)), float(np.percentile(eff, 95))]
    out["adv_cost_band"] = [float(np.percentile(costs, 5)), float(np.median(costs)), float(np.percentile(costs, 95))]
    out["adv_cost_draws"] = len(costs)
    log(f"Over {len(D)} draws (theta set again in each): contest effect 5th {out['effect_band'][0]:.2f}, median {out['effect_band'][1]:.2f}, 95th {out['effect_band'][2]:.2f} points; "
        f"consistent advertising-only cost ({100*adv:.2f}% of sales, alpha and theta set again in each draw, {len(costs)} draws): 5th {out['adv_cost_band'][0]:.2f}, "
        f"median {out['adv_cost_band'][1]:.2f}, 95th {out['adv_cost_band'][2]:.2f}% of consumption")
    for lab, p in (("profile across cohorts, theta 6 (jmp_baseline.OLD)", b.OLD), ("profile across cohorts, theta 2.40 (alpha 0.69, r05)", b.OLD.with_(theta=2.40, alpha=0.69))):
        s_, z_ = jl.steady_state(p), jl.steady_state(p, alpha=1e-12)
        out[lab] = dict(markup=s_["markup"], markup0=z_["markup"], effect=100 * (s_["markup"] - z_["markup"]))
        log(f"{lab}: markup {s_['markup']:.4f}, without marketing {z_['markup']:.4f}, contest effect {100*(s_['markup']-z_['markup']):.2f} points")
    return out


if __name__ == "__main__":
    t0 = time.time()
    d = w.load(); mo = w.moments(d); moS = w.sub(mo, S); k = len(mo["names"])
    lev = mo["levels"]
    log(f"Data levels at firms aged 41+ (Compustat): gross margin {100*lev['gm']:.2f}%, SG&A excl. R&D {100*lev['sga_xrd']:.2f}%, advertising (firms that report it) {100*lev['adv']:.2f}% of sales")
    R = dict(levels=dict(gm=lev["gm"], sga_xrd=lev["sga_xrd"], adv=lev["adv"]))
    agb = jt.aggregates_br(); adv_tax = float(agb[(agb.era == "NAICS") & agb.year.between(2021, 2023)].adv.mean())
    log(f"Tax data, all non-financial corporations (balanced NAICS industries), 2021-23: advertising {100*adv_tax:.3f}% of business receipts")
    R["adv_tax"] = adv_tax
    base = w.gmm(moS, name="baseline")
    E = base["est"]
    log(f"Baseline re-estimated: x {E['x']:.4f} ({base['se']['x']:.4f}), delta {E['delta']:.5f} ({base['se']['delta']:.5f}), alpha {E['alpha']:.4f} ({base['se']['alpha']:.4f}), "
        f"theta {base['params'].theta:.4f}, J {base['J']:.2f} ({base['dof']} d.f., p {base['p']:.3f}); the paper computes at the rounded x {b.X}, delta {b.DELTA}, alpha {b.ALPHA}, theta {b.THETA}")

    # ------------------------------------------------------------------------------------------------------------------
    log("\n" + "=" * 140 + "\nPOLISH 1. eta = r theta: estimates, marketing over sales, and the contest's effect on the markup\n" + "=" * 140)
    rows = []
    for r in (0.5, 0.8, 1.0, 1.25, 1.5, 2.0):
        res = base if r == 1.0 else w.gmm(moS, r_eta=r, name=f"eta {r} theta")
        p = res["params"]; s, s_0 = jl.steady_state(p), jl.steady_state(p, alpha=1e-12)
        rows.append(dict(eta_over_theta=r, x=res["est"]["x"], delta=res["est"]["delta"], alpha=res["est"]["alpha"], se_alpha=res["se"]["alpha"], theta=p.theta, eta=p.et,
                         J=res["J"], p=res["p"], marketing_pct=100 * s["marketing_to_sales"], markup=s["markup"], markup_no_mkt=s_0["markup"],
                         contest_pts=100 * (s["markup"] - s_0["markup"]), markup_total_cost=s["markup_total_cost"], profit_pct=100 * s["profit_to_sales"],
                         dixit_stiglitz=p.theta / (p.theta - 1),
                         marketing_over_sga=s["marketing_to_sales"] / lev["sga_xrd"], marketing_over_adv=s["marketing_to_sales"] / lev["adv"]))
    T1 = pd.DataFrame(rows)
    pd.set_option("display.width", 260); pd.set_option("display.max_columns", 40)
    log(T1.round(4).to_string(index=False))
    log(f"Accounting check: marketing above SG&A excl. R&D ({100*lev['sga_xrd']:.2f}%) in rows eta/theta = {T1[T1.marketing_over_sga > 1].eta_over_theta.tolist()}; "
        f"below advertising ({100*lev['adv']:.2f}%) in rows {T1[T1.marketing_over_adv < 1].eta_over_theta.tolist()}")
    T1.to_csv(os.path.join(OUT, "polish_eta.csv"), index=False)
    R["eta_grid"] = T1.to_dict("records")
    grid_ok = T1[(T1.eta_over_theta >= 1) & (T1.eta_over_theta <= 1.5)]
    log(f"Grid rows eta in [theta, 1.5 theta]: contest effect {grid_ok.contest_pts.min():.2f} to {grid_ok.contest_pts.max():.2f} points")

    log("\nContinuous cutoffs of eta/theta (GMM estimated again at every trial value, theta set for the margin):")
    cache = {r_: row for r_, row in zip(T1.eta_over_theta, rows)}

    def at_r(r_):
        if r_ not in cache:
            res = w.gmm(moS, r_eta=r_, name=f"eta {r_:.5f} theta"); p = res["params"]
            s, s_0 = jl.steady_state(p), jl.steady_state(p, alpha=1e-12)
            cache[r_] = dict(eta_over_theta=r_, x=res["est"]["x"], delta=res["est"]["delta"], alpha=res["est"]["alpha"], se_alpha=res["se"]["alpha"], theta=p.theta,
                             J=res["J"], p=res["p"], marketing_pct=100 * s["marketing_to_sales"], markup=s["markup"], markup_no_mkt=s_0["markup"],
                             contest_pts=100 * (s["markup"] - s_0["markup"]), markup_total_cost=s["markup_total_cost"], profit_pct=100 * s["profit_to_sales"])
        return cache[r_]
    for r_ in (0.85, 0.9, 0.95, 1.6, 1.7, 1.8, 1.9):                 # shape of marketing(eta) between the grid points
        at_r(r_)
    cuts = {}
    g08, g10 = cache[0.8], cache[1.0]
    rs, H, Lb = sga_cutoff(moS, dict(x=g08["x"], delta=g08["delta"], alpha=g08["alpha"]), dict(x=g10["x"], delta=g10["delta"], alpha=g10["alpha"]), log=log)
    cuts["SG&A excl. R&D of firms aged 41+"] = dict(Lb, target_pct=100 * lev["sga_xrd"], high_branch=H, eta_over_theta=rs)
    log(f"   marketing above SG&A excl. R&D ({100*lev['sga_xrd']:.2f}%) on the branch with alpha near one ({H['marketing_pct']:.2f}%), below it on the other "
        f"({Lb['marketing_pct']:.2f}%): the SG&A bound binds where the estimates switch branch, eta/theta {rs:.4f}; contest effect there {Lb['contest_pts']:.2f} points")
    for lab, target, lo, hi in (("advertising of firms aged 41+", lev["adv"], 1.5, 2.0),
                                ("advertising of all non-financial corporations, 2021-23", adv_tax, 1.5, 2.0)):
        rc = brentq(lambda r_: at_r(r_)["marketing_pct"] / 100 - target, lo, hi, xtol=1e-5)
        c = at_r(rc); cuts[lab] = dict(c, target_pct=100 * target)
        log(f"   marketing = {lab} ({100*target:.2f}% of sales): eta/theta {rc:.4f}; alpha {c['alpha']:.3f}, theta {c['theta']:.3f}, J {c['J']:.2f} (p {c['p']:.3f}), "
            f"marketing {c['marketing_pct']:.2f}%, markup {c['markup']:.4f} (without marketing {c['markup_no_mkt']:.4f}), contest effect {c['contest_pts']:.2f} points, "
            f"markup over production and marketing cost {c['markup_total_cost']:.4f}")
    C = pd.DataFrame(sorted(cache.values(), key=lambda z: z["eta_over_theta"]))
    log("All values of eta/theta estimated (marketing over sales should fall with eta):")
    log(C[["eta_over_theta", "x", "delta", "alpha", "theta", "J", "p", "marketing_pct", "contest_pts", "markup_total_cost"]].round(4).to_string(index=False))
    log(f"Marketing falls with eta on each branch; the best fit switches branch near 0.8 theta (above).")
    ka, ks, kt = "advertising of firms aged 41+", "SG&A excl. R&D of firms aged 41+", "advertising of all non-financial corporations, 2021-23"
    log(f"[X, Y] = contest effect between {cuts[ka]['contest_pts']:.2f} points (marketing = advertising, eta/theta {cuts[ka]['eta_over_theta']:.4f}) and "
        f"{cuts[ks]['contest_pts']:.2f} points (the SG&A bound, eta/theta {cuts[ks]['eta_over_theta']:.4f}); with the advertising of all corporations "
        f"the lower end would be {cuts[kt]['contest_pts']:.2f} points (eta/theta {cuts[kt]['eta_over_theta']:.4f})")
    R["cutoffs"] = cuts; R["eta_all"] = C.to_dict("records")
    C.to_csv(os.path.join(OUT, "polish_eta_cutoffs.csv"), index=False)

    # ------------------------------------------------------------------------------------------------------------------
    log("\n" + "=" * 140 + "\nPOLISH 2. The newborn firm of the model (paper's baseline), raw; alpha from the 0-5 moments; leave-one-out\n" + "=" * 140)
    P = b.P; ss = jl.steady_state(P)
    e = jl.firm_path(P, None, T=4 * (w.AMAX + 1)); mk, gm = je._annual(e, w.AMAX + 1); pr = gm - mk
    log(f"Steady state: marketing {100*ss['marketing_to_sales']:.2f}%, margin {100*ss['margin']:.2f}%, profit {100*ss['profit_to_sales']:.2f}% of sales; path converged: {e['ok']}")
    log("age  marketing/sales  gross margin  margin gap  profit after marketing  sales relative to an incumbent (year mean)")
    rs = e["relative_sales"][:4 * 6].reshape(6, 4).mean(1)
    for a in range(6):
        log(f"{a:3d}  {100*mk[a]:14.2f}%  {100*gm[a]:11.2f}%  {100*(gm[a]-ss['margin']):+9.2f}  {100*pr[a]:+21.2f}%  {rs[a]:.3f}")
    q = e["profit_to_sales"]
    first_pos = int(np.argmax(pr > 0)) if np.any(pr > 0) else None
    log(f"ages 0-5, simple mean: marketing {100*mk[:6].mean():.2f}% (gap to steady state {100*(mk[:6].mean()-ss['marketing_to_sales']):+.2f}), margin gap {100*(gm[:6].mean()-ss['margin']):+.2f}, "
        f"profit {100*pr[:6].mean():+.2f}%; quarterly profit after marketing: first quarter {100*q[0]:+.2f}%, minimum {100*q[:24].min():+.2f}% (quarter {int(np.argmin(q[:24]))}), "
        f"negative in {int((q[:24] < 0).sum())} of the first 24 quarters; first year of age with positive annual profit: {first_pos}")
    mv = w.model_vec(P, moS)
    R["newborn"] = dict(ages=[dict(age=a, marketing=100 * mk[a], margin=100 * gm[a], gap=100 * (gm[a] - ss["margin"]), profit=100 * pr[a], rel_sales=float(rs[a])) for a in range(6)],
                        ss_marketing=100 * ss["marketing_to_sales"], ss_margin=100 * ss["margin"], raw_mkt_gap=100 * (mk[:6].mean() - ss["marketing_to_sales"]),
                        raw_margin_gap=100 * (gm[:6].mean() - ss["margin"]), q_neg=int((q[:24] < 0).sum()), q_min=100 * float(q[:24].min()), first_pos_year=first_pos,
                        filt_sga=100 * mv[0], filt_gm=100 * mv[k], data_sga=100 * moS["g"][0], data_sga_se=100 * moS["se"][0], data_gm=100 * moS["g"][k], data_gm_se=100 * moS["se"][k],
                        model_moments=[100 * v for v in mv], data_moments=[100 * v for v in moS["g"]], data_se=[100 * v for v in moS["se"]], names=mo["names"])
    log(f"0-5 moment after the within-firm regression (relative to 41+, firm and industry-year effects, years since listing): "
        f"SG&A model {100*mv[0]:+.2f} vs data {100*moS['g'][0]:+.2f} ({100*moS['se'][0]:.2f}); margin model {100*mv[k]:+.2f} vs data {100*moS['g'][k]:+.2f} ({100*moS['se'][k]:.2f})")
    log("All 12 moments, model at the paper's baseline vs data (points): " + "; ".join(f"{y} {n[4:]}: {100*mv[i*k+j]:+.2f} vs {100*moS['g'][i*k+j]:+.2f}"
                                                                                   for i, y in enumerate(S) for j, n in enumerate(mo["names"])))
    fx = dict(x=E["x"], delta=E["delta"])
    for lab, keep in (("SG&A and margin, ages 0-5", [("sga_xrd", 0), ("gm", 0)]), ("SG&A ages 0-5 alone", [("sga_xrd", 0)]), ("margin ages 0-5 alone", [("gm", 0)])):
        r_ = w.gmm(subset(moS, keep), fixed=fx, name=lab)
        log(f"alpha from {lab:26s} (x {E['x']:.3f}, delta {E['delta']:.4f} held): alpha {r_['est']['alpha']:.3f} ({r_['se']['alpha']:.3f}), theta {r_['params'].theta:.3f}, J {r_['J']:.2f}")
        R.setdefault("alpha_young", {})[lab] = dict(alpha=r_["est"]["alpha"], se=r_["se"]["alpha"], J=r_["J"])
    log("Leave-one-out (x, delta, alpha re-estimated; theta set again):")
    loo = []
    allm = [(y, j) for y in S for j in range(k)]
    for drop in [[m_] for m_ in allm] + [[(y, j) for y in S] for j in range(k)]:
        r_ = w.gmm(subset(moS, [m_ for m_ in allm if m_ not in drop]), name=str(drop))
        lab = (f"drop {drop[0][0]} {mo['names'][drop[0][1]][4:]}" if len(drop) == 1 else f"drop age group {mo['names'][drop[0][1]][4:]} (both)")
        loo.append(dict(dropped=lab, x=r_["est"]["x"], delta=r_["est"]["delta"], alpha=r_["est"]["alpha"], se_alpha=r_["se"]["alpha"], theta=r_["params"].theta,
                        J=r_["J"], dof=r_["dof"], p=r_["p"], d_alpha=r_["est"]["alpha"] - E["alpha"]))
    L = pd.DataFrame(loo); log(L.round(4).to_string(index=False))
    log(f"alpha across the 18 leave-one-out fits: min {L.alpha.min():.3f} ({L.loc[L.alpha.idxmin(), 'dropped']}), max {L.alpha.max():.3f} ({L.loc[L.alpha.idxmax(), 'dropped']}); baseline {E['alpha']:.3f}")
    L.to_csv(os.path.join(OUT, "polish_leave_one_out.csv"), index=False)
    later = L[~L.dropped.str.contains("0-5")]
    log(f"largest move of alpha when a moment or group of ages above 0-5 is dropped: {later.d_alpha.abs().max():.4f} ({later.loc[later.d_alpha.abs().idxmax(), 'dropped']})")
    R["baseline"] = dict(E, se=base["se"], theta=base["params"].theta, J=base["J"], p=base["p"])
    R["loo"] = dict(min=L.alpha.min(), max=L.alpha.max(), max_move_above_5=later.d_alpha.abs().max(), table=L.to_dict("records"))
    log("Joint drops (x, delta, alpha re-estimated; theta set again):")
    R["joint"] = {}
    for lab, keep in (("all margin moments after age 5 dropped (SG&A at all ages, margin at 0-5)", [("sga_xrd", j) for j in range(k)] + [("gm", 0)]),
                      ("SG&A moments only (no margin moment)", [("sga_xrd", j) for j in range(k)])):
        r_ = w.gmm(subset(moS, keep), name=lab)
        R["joint"][lab] = dict(x=r_["est"]["x"], delta=r_["est"]["delta"], alpha=r_["est"]["alpha"], se_alpha=r_["se"]["alpha"], se_x=r_["se"]["x"], se_delta=r_["se"]["delta"],
                               theta=r_["params"].theta, J=r_["J"], dof=r_["dof"], p=r_["p"])
        Z_ = R["joint"][lab]
        log(f"   {lab}: x {Z_['x']:.3f} ({Z_['se_x']:.3f}), delta {Z_['delta']:.4f} ({Z_['se_delta']:.4f}), alpha {Z_['alpha']:.3f} ({Z_['se_alpha']:.3f}), theta {Z_['theta']:.3f}, "
            f"J {Z_['J']:.2f} ({Z_['dof']} d.f., p {Z_['p']:.3f})")

    # ------------------------------------------------------------------------------------------------------------------
    log("\n" + "=" * 140 + "\nPOLISH 3. Welfare: advertising-only lower bound, consistently; tax recoveries; the ceiling of the markup\n" + "=" * 140)
    s, s_0 = jl.steady_state(P), jl.steady_state(P, alpha=1e-12); m = s["marketing_to_sales"]
    taus = (0.25, 1.0, 1.68, 4.0)

    def report(lab, p, share):
        s_, z_ = jl.steady_state(p), jl.steady_state(p, alpha=1e-12)
        c = cost(p, share); cm = cost(p, 0.0)
        R.setdefault("welfare", {})[lab.split(":")[0]] = dict(alpha=p.alpha, theta=p.theta, markup=s_["markup"], markup0=z_["markup"], effect=100 * (s_["markup"] - z_["markup"]),
                                                             marketing=100 * s_["marketing_to_sales"], combative=100 * share * s_["marketing_to_sales"], cost=100 * c, cost_markup=100 * cm,
                                                             rec={str(t): 100 * recovery(p, share, t) for t in taus}, rec_limit=100 * recovery(p, share, 1e9), tau_half=tau_half(p, share))
        log(f"{lab}\n    alpha {p.alpha:.4f}, theta {p.theta:.4f}: markup {s_['markup']:.4f} (without marketing {z_['markup']:.4f}, effect {100*(s_['markup']-z_['markup']):.2f} points), "
            f"marketing {100*s_['marketing_to_sales']:.3f}% of sales, combative part {100*share*s_['marketing_to_sales']:.3f}%; cost {100*c:.3f}% of consumption, of which the markup alone {100*cm:.3f}%; "
            f"tax recovers " + ", ".join(f"tau {t}: {100*recovery(p, share, t):.2f}%" for t in taus) + f", limit {100*recovery(p, share, 1e9):.2f}%, half at tau {tau_half(p, share):.3f}")
    report("(a) all marketing combative, at the estimates", P, 1.0)
    for lab_a, adv in (("listed firms aged 41+ (Compustat)", lev["adv"]), ("all non-financial corporations 2021-23 (tax data)", adv_tax)):
        report(f"(b) paper's method, {lab_a}: markup of the full contest, labor = advertising {100*adv:.3f}% of sales = {adv/m:.4f} of model marketing", P, adv / m)
        fa = lambda a, th=None: jl.steady_state(P.with_(alpha=a, theta=(b.theta_for(b.L_REF, P.x, P.delta, a) if th is None else th)))["marketing_to_sales"] - adv
        a1 = brentq(lambda a: fa(a), 1e-6, P.alpha); p1 = P.with_(alpha=a1, theta=b.theta_for(b.L_REF, P.x, P.delta, a1))
        report(f"(c) consistent, {lab_a}: marketing = advertising, alpha set so, theta set again for a margin of {100*b.L_REF:.1f}%", p1, 1.0)
        a2 = brentq(lambda a: fa(a, P.theta), 1e-6, P.alpha); p2 = P.with_(alpha=a2)
        report(f"(c') consistent, {lab_a}: marketing = advertising, alpha set so, theta held at {P.theta}", p2, 1.0)
    log("Ceiling of the markup over production cost at the paper's baseline (theta, x, delta held):")
    for a in (1e-12, P.alpha, 0.99, 0.999, 1 - 1e-9):
        q_ = jl.steady_state(P, alpha=a)
        log(f"    alpha {a:.9f}: markup {q_['markup']:.5f}, over production and marketing cost {q_['markup_total_cost']:.5f}, marketing {100*q_['marketing_to_sales']:.3f}%, "
            f"profit {100*q_['profit_to_sales']:.3f}% of sales; effect vs alpha -> 0: {100*(q_['markup']-s_0['markup']):.3f} points")
    q99 = jl.steady_state(P, alpha=0.99)
    log(f"    Dixit-Stiglitz theta/(theta-1) = {P.theta/(P.theta-1):.5f}; largest possible effect {100*(P.theta/(P.theta-1)-s_0['markup']):.3f} points; "
        f"0.62 -> 0.99: markup {100*(q99['markup']-s['markup']):+.3f} points, profit {100*(q99['profit_to_sales']-s['profit_to_sales']):+.3f} points of sales, "
        f"markup over production and marketing cost {s['markup_total_cost']:.4f} -> {q99['markup_total_cost']:.4f}")
    R["ceiling"] = dict(markup0=s_0["markup"], markup=s["markup"], ds=P.theta / (P.theta - 1), max_effect=100 * (P.theta / (P.theta - 1) - s_0["markup"]),
                        effect_099=100 * (q99["markup"] - s_0["markup"]), add_062_099=100 * (q99["markup"] - s["markup"]), dprofit_062_099=100 * (q99["profit_to_sales"] - s["profit_to_sales"]),
                        tc_099=q99["markup_total_cost"], m_099=100 * q99["marketing_to_sales"], profit_099=100 * q99["profit_to_sales"])

    log("\n" + "=" * 140 + "\nThe fall of the centred rate (Table 3): with the contest and in the same industry without marketing\n" + "=" * 140)
    y = r13.rates(); win = lambda a_, z_, col="real": float(y.loc[a_:z_, col].mean())
    base_r = (1 / b.BETA) ** 4 - 1; m80 = win(1980, 2024)
    r1, r2 = round(base_r + win(1978, 1997) - m80, 3), round(base_r + win(2000, 2023) - m80, 3)
    th0 = b.theta_for(b.L_REF, b.X, b.DELTA, 1e-12); p0 = jl.Params(theta=th0, beta=b.BETA, x=b.X, delta=b.DELTA, alpha=1e-12)
    at = lambda p_, r_: jl.steady_state(p_.with_(beta=(1 + r_) ** -0.25))
    A, B_ = at(P, r1), at(P, r2); A0, B0 = at(p0, r1), at(p0, r2)
    R["rates"] = dict(r_from=100 * r1, r_to=100 * r2, margin=100 * (B_["margin"] - A["margin"]), marketing=100 * (B_["marketing_to_sales"] - A["marketing_to_sales"]),
                      profit=100 * (B_["profit_to_sales"] - A["profit_to_sales"]), theta0=th0, margin0=100 * (B0["margin"] - A0["margin"]), profit0=100 * (B0["profit_to_sales"] - A0["profit_to_sales"]),
                      marketing0=100 * (B0["marketing_to_sales"] - A0["marketing_to_sales"]))
    Q = R["rates"]
    log(f"centred rate {Q['r_from']:.1f}% -> {Q['r_to']:.1f}%: with the contest margin {Q['margin']:+.3f}, marketing {Q['marketing']:+.3f}, profit {Q['profit']:+.3f} points of sales; "
        f"without marketing (alpha -> 0, theta {th0:.4f} for a margin of {100*b.L_REF:.1f}%): margin {Q['margin0']:+.3f}, marketing {Q['marketing0']:+.3f}, profit {Q['profit0']:+.3f}")

    log("\n" + "=" * 140 + "\nBands over the draws of Table 1, and the contest's effect in the profile across cohorts\n" + "=" * 140)
    R["extras"] = extras(lev["adv"], log)

    log("\nThe paper's printed sentences, read from the .tex now:")
    for ph, f, n in (("no decisiveness moves the markup by more than", "jmp.tex", 330), ("A tax on all marketing, rebated to households, recovers", "online_appendix.tex", 520),
                     ("If only advertising is such labor", "jmp.tex", 260), ("the markup over marginal cost rises from", "online_appendix.tex", 200),
                     ("81.3\\% of the cost of the contest", "online_appendix.tex", 200)):
        log("    " + paper_says(ph, f, n))
    log(f"\n[polish_v6: {time.time() - t0:.0f} seconds]")
    open(os.path.join(OUT, "polish_v6.log"), "w").write("\n".join(lines) + "\n")
    json.dump(R, open(os.path.join(OUT, "polish_v6.json"), "w"), indent=1, default=float)
