"""Sections 3 and 4, Tables 1 and 2 (implied numbers and bands), Appendix B: the model at the baseline; Figure 1."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); os.chdir(ROOT)
import json, pickle
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
import jmp_loyal as jl, jmp_baseline as b
P = b.P; th, al = P.theta, P.alpha
out = {}
pc = lambda v: round(100 * float(v), 2)
h = lambda s: -np.log(s["markup"]) - 1 / s["markup"]

def welfare(p, share=1.0, tau=0.0, bench="alpha0"):
    s = jl.steady_state(p); s0 = jl.steady_state(p, alpha=1e-12)
    m = s["marketing_to_sales"] * share / (1 + tau) + s["marketing_to_sales"] * (1 - share) * 0
    base = h(s0) if bench == "alpha0" else -1.0
    return 1 - np.exp(h(s) - base - m)

s, s0 = jl.steady_state(P), jl.steady_state(P, alpha=1e-12)
print("== Steady state")
print(dict(psi=round(P.psi, 4), d_star=round(P.psi / P.delta, 3), kappa=round(P.kappa, 4), half_life=round(np.log(.5) / np.log(1 - P.delta) / 4, 1), left_after_year=pc((1 - P.delta) ** 4),
           annual_depreciation=pc(1 - (1 - P.delta) ** 4), margin=pc(s["margin"]), markup=round(s["markup"], 3), markup0=round(s0["markup"], 3), ds_markup=round(th / (th - 1), 3),
           mkt=pc(s["marketing_to_sales"]), profit=pc(s["profit_to_sales"]), profit0=pc(s0["profit_to_sales"]), ds_profit=pc(1 / th), markup_total=round(s["markup_total_cost"], 3)))
for a in (0.0, 0.99):
    q = jl.steady_state(P, alpha=max(a, 1e-12)); print(f" alpha {a}: markup {q['markup']:.3f} mkt {pc(q['marketing_to_sales'])} profit {pc(q['profit_to_sales'])} markup over cost and marketing {q['markup_total_cost']:.3f}")
q = jl.steady_state(P, N=2); print(f" N=2: markup {q['markup']:.3f} mkt {pc(q['marketing_to_sales'])} profit {pc(q['profit_to_sales'])} margin {pc(q['margin'])}")
q1 = jl.steady_state(P, N=1); print(f" N=1 margin {pc(q1['margin'])}; many {pc(s['margin'])}; largest effect of the number of contestants on the margin {pc(q1['margin'] - s['margin'])} points")
e = P.eps(); print(" eps", round(e, 4), " factor (eps/theta) kappa x =", round(e / th * P.kappa * P.x, 4), " within-industry slope of margin on marketing", round(-(th - 1) * (1 - al) / (th * al), 3),
                   " slope of marketing on margin", round(-al * th / ((th - 1) * (1 - al)), 3), " z_bar", round(1 / (e + al * th), 4))
c = b.chis(); print(" chi:", {k: round(v, 3) for k, v in c.items()}, " b = 1 - chi:", {k: round(1 - v, 3) for k, v in c.items() if "pass" not in k})
print(" chi_Z at alpha 0.1 / 0.9:", round(1 + 0.1 * th / ((th - 1) * 0.9), 2), round(1 + 0.9 * th / ((th - 1) * 0.1), 2), "; chi at N=2:", round(-1 / (th - 1) - P.kappa * P.x * 0.5, 3), round(1 - al * P.kappa * P.x * 0.5, 3))
lo, hi = 1 / (1 - 1 / (th + P.kappa * (th - 1) * (1 - al))), th / (th - 1); print(f" steady-state markups for any rho between {lo:.3f} and {hi:.3f}")
el = jl.elasticities(P); print(" elasticities of sales to marketing (quarter, year, long run):", {k: round(v, 4) for k, v in el.items()})

print("\n== Table 1: factor shares, % of sales")
rows = [("estimates", s), (f"alpha {al + 0.10:.2f}", jl.steady_state(P, alpha=al + 0.10)), ("alpha -> 0", s0), ("N = 2", jl.steady_state(P, N=2))]
for lab, q in rows:
    print(f" {lab:14s} production labor {pc(1 - q['margin'])} selling labor {pc(q['marketing_to_sales'])} all labor {pc(1 - q['profit_to_sales'])} profit {pc(q['profit_to_sales'])} markup {q['markup']:.3f}")
for om in (0.15, 0.5, 1.0):
    g = jl.growth_steady_state(P.with_(omega=om), 1.04 ** 0.25 - 1)
    print(f" growth 4%, omega {om}: x {g['x']:.3f} production {pc(1 - g['margin'])} selling {pc(g['marketing_to_sales'])} all {pc(1 - g['profit_to_sales'])} profit {pc(g['profit_to_sales'])} markup {g['markup']:.3f}")
q = jl.steady_state(P.with_(beta=0.995)); print(f" real rate 2.0%: production {pc(1 - q['margin'])} selling {pc(q['marketing_to_sales'])} all {pc(1 - q['profit_to_sales'])} profit {pc(q['profit_to_sales'])} markup {q['markup']:.3f}")

print("\n== Welfare (consumption-equivalent loss, %)")
dU = h(s) - h(s0) - s["marketing_to_sales"]
print(f" against the same economy without marketing: {pc(1 - np.exp(dU))}; utility split: marketing labor {pc(s['marketing_to_sales'] / -dU)}%, markup {pc((h(s) - h(s0)) / dU)}%")
print(f" against the efficient allocation: {pc(welfare(P, bench='eff'))}; without marketing against efficient: {pc(1 - np.exp(h(s0) + 1))}")
print(f" only advertising's share ({b.ADV_SHARE}) of marketing uses resources: {pc(welfare(P, share=b.ADV_SHARE))}; markup alone: {pc(welfare(P, share=0.0))}")
mk = s["marketing_to_sales"]; rec_ = lambda sh, t: (welfare(P, share=sh) - welfare(P, share=sh, tau=t)) / welfare(P, share=sh)
for lab, sh in (("measured advertising of listed firms aged 41+, 2.8% of sales", 0.028 / mk), ("advertising of all non-financial corporations, 1.16% of receipts (2021-23)", 0.0116 / mk)):
    print(f" lower bound, {lab}: {sh:.1%} of model marketing; cost {pc(welfare(P, share=sh))}% of consumption; a tax recovers at most {pc(rec_(sh, 1e9))}%, at tau 1.68 {pc(rec_(sh, 1.68))}%")
tot = 1 - np.exp(dU)
print(" tax recovery, shares of the consumption-equivalent loss:", {t: pc((tot - (1 - np.exp(h(s) - h(s0) - s['marketing_to_sales'] / (1 + t)))) / tot) for t in (0.25, 1.0, 4.0)},
      "limit", pc((tot - (1 - np.exp(h(s) - h(s0)))) / tot), "; in utility units:", {t: pc(s['marketing_to_sales'] * t / (1 + t) / -dU) for t in (0.25, 1.0, 4.0)}, "limit", pc(s['marketing_to_sales'] / -dU))
print(" taste factor (1+d*)^(1/(theta-1)) =", round((1 / (1 - P.x)) ** (1 / (th - 1)), 3))
for share_tr in (0.25, 0.5):
    print(f" if {share_tr:.0%} of marketing is a transfer to buyers: {pc(welfare(P, share=1 - share_tr))}")

print("\n== 90% bands over the GMM covariance (theta re-solved)")
rowsD = []
for p in b.draws(4000):
    q, q0 = jl.steady_state(p), jl.steady_state(p, alpha=1e-12); cc = b.chis(p)
    rowsD.append(dict(theta=p.theta, kappa=p.kappa, half_life=np.log(.5) / np.log(1 - p.delta) / 4, markup0=q0["markup"], markup_total=q["markup_total_cost"], mkt=100 * q["marketing_to_sales"], profit=100 * q["profit_to_sales"],
                      welfare_adv28=100 * welfare(p, share=min(0.028 / q["marketing_to_sales"], 1.0)),
                      welfare=100 * welfare(p), welfare_adv=100 * welfare(p, share=b.ADV_SHARE), welfare_markup=100 * welfare(p, share=0.0), chi_a=cc["alpha"], chi_a_pass=cc["alpha_pass"],
                      chi_t=cc["theta"], chi_Z=cc["Z"], el_year=p.alpha * p.x * (1 - (1 - p.delta) ** 4), el_long=p.alpha * p.x, ds=p.theta / (p.theta - 1),
                      slope=-(p.theta - 1) * (1 - p.alpha) / (p.theta * p.alpha)))
Q = pd.DataFrame(rowsD).quantile([0.05, 0.5, 0.95]).T; print(Q.round(3).to_string())
_rng = np.random.default_rng(24); _Z = _rng.multivariate_normal(b.EST, b.COV, 12000)
_ok = (_Z[:, 0] > 0.03) & (_Z[:, 0] < 0.97) & (_Z[:, 1] > 5e-4) & (_Z[:, 1] < 0.24) & (_Z[:, 2] > 0.005) & (_Z[:, 2] < 0.999)
print(f" draws outside the parameter space, dropped: {1 - _ok.mean():.1%} (delta <= 0.0005: {(_Z[:, 1] <= 5e-4).mean():.1%}); normal 90% interval of delta "
      f"{b.EST[1] - 1.645 * b.SE[1]:.4f} to {b.EST[1] + 1.645 * b.SE[1]:.4f}, half-lives {np.log(.5) / np.log(1 - (b.EST[1] + 1.645 * b.SE[1])) / 4:.1f} to {np.log(.5) / np.log(1 - (b.EST[1] - 1.645 * b.SE[1])) / 4:.1f} years")

print("\n== Interest rate (Section 3.5)")
for r_a, lab in ((0.041, "4.1%"), (0.02, "2.0%"), (0.01, "1.0%")):
    be = 1 / (1 + r_a) ** 0.25; p = P.with_(beta=be); q, q0 = jl.steady_state(p), jl.steady_state(p, alpha=1e-12)
    print(f" r {lab}: beta {be:.4f} kappa {p.kappa:.3f} mkt {pc(q['marketing_to_sales'])} profit {pc(q['profit_to_sales'])} markup {q['markup']:.3f} markup0 {q0['markup']:.3f} welfare {pc(welfare(p))} chi_a {-1/(th-1) - p.kappa*p.x:.2f} chi_t {1 - al*p.kappa*p.x:.2f}")
p2 = P.with_(beta=0.995); q2, q20 = jl.steady_state(p2), jl.steady_state(p2, alpha=1e-12)
print(f" beta 0.995: kappa {p2.kappa:.3f} mkt {pc(q2['marketing_to_sales'])} profit {pc(q2['profit_to_sales'])} markup {q2['markup']:.4f} (from {s['markup']:.4f}) markup0 {q20['markup']:.4f} (from {s0['markup']:.4f}); "
      f"part of the markup response absorbed {1 - (s['markup'] - q2['markup']) / (s0['markup'] - q20['markup']):.2f}")
r = 1 / P.beta - 1; print(f" kappa = delta/(r+delta): {P.delta / (r + P.delta):.4f}; semi-elasticity of kappa to the annual rate (per point): {-100 * 0.01 / 4 / (r + P.delta):.2f}% of kappa, i.e. dln kappa/dr_annual = {-1 / (4 * (r + P.delta)):.1f}")

print("\n== Heterogeneity (Section 4.3): N = 1000 productivities on [1.05, 3.1]")
A = np.linspace(1.05, 3.1, 1000); w = A ** (th - 1)
eq = jl.steady_state_types(P, np.ones_like(A), w); top = np.argsort(-eq["share"])[:100]; mk = eq["marketing_to_sales"] * eq["share"]
print(f" rho = 1: top decile {pc(eq['share'][top].sum())}% of sales, {pc(mk[top].sum() / mk.sum())}% of marketing")
sk = jl.steady_state_types(P, A ** 0.1, w)
print(f" rho ~ A^0.1: ok {sk['ok']}; goodwill ratio {sk['x'][0]:.3f} to {sk['x'][-1]:.3f}; marketing {pc(sk['marketing_to_sales'][0])} to {pc(sk['marketing_to_sales'][-1])}; markup {sk['markup'][0]:.4f} to {sk['markup'][-1]:.4f}; "
      f"slope of marketing on margin {np.polyfit(sk['margin'], sk['marketing_to_sales'], 1)[0]:.3f}; top decile sales {pc(sk['share'][np.argsort(-sk['share'])[:100]].sum())}%")
ss3 = jl.steady_state_types(P, [1.0, 1.15, 0.85], weight=[1 - 2e-9, 1e-9, 1e-9])
print(" rho 1 / 1.15 / 0.85 (measure zero): markup", np.round(ss3["markup"], 4), "x", np.round(ss3["x"], 3), "mkt %", np.round(100 * ss3["marketing_to_sales"], 2),
      "sales relative to an average firm", np.round(ss3["share"] / ss3["share"][0] / (np.array([1 - 2e-9, 1e-9, 1e-9]) / (1 - 2e-9)), 3))

print("\n== Proofs")
lam_ratio = (1 / th) * (th / (th - 1)) ** (1 - th) / (s["margin"] * s["markup"] ** (1 - th)); print(f" bound on the slope of the value function: lambda_bar/lambda* = {lam_ratio:.4f}")
print(f" stability: eps psi/theta = {e * P.psi / th:.4f}; coefficient between {P.beta * (1 - P.delta - e * P.psi / th):.4f} and {P.beta * (1 - P.delta):.4f}; psi = {P.psi:.4f}, delta = {P.delta}")
dst = P.psi / P.delta
def next_d(d0):
    f = jl.firm_path(P, None, T=400, d0=d0); return f["d"][1]
hh = 1e-3 * dst; slope = (next_d(dst + hh) - next_d(dst - hh)) / (2 * hh); print(f" entrant: slope of the goodwill map at d* = {slope:.5f} (1 - delta = {1 - P.delta:.5f})")
f0 = jl.firm_path(P, None, T=4 * 61); mk0 = f0["marketing_to_sales"].reshape(61, 4).mean(1); gm0 = f0["margin"].reshape(61, 4).mean(1)
print(" entrant in a mature industry: marketing over sales relative to mature at ages 0, 5, 10, 20, 30:", [round(mk0[a] / s["marketing_to_sales"], 2) for a in (0, 5, 10, 20, 30)],
      "; margin gap in points:", [round(100 * (gm0[a] - s["margin"]), 2) for a in (0, 5, 10, 20, 30)], "; 1/(1-x) =", round(1 / (1 - P.x), 2))
print(" markup of the entrant at birth:", round(1 / (1 - f0["margin"][0]), 3))

print("\n== Rounding (Table 2): the paper computes every number at the rounded estimates")
import jmp_within as w
pu = jl.Params(theta=b.theta_for(b.L_REF, *b.EST), beta=b.BETA, x=b.EST[0], delta=b.EST[1], alpha=b.EST[2])
print(f" marketing over sales: {100*jl.steady_state(b.P)['marketing_to_sales']:.3f}% at x {b.X}, delta {b.DELTA}, alpha {b.ALPHA}, theta {b.THETA}; "
      f"{100*jl.steady_state(pu)['marketing_to_sales']:.3f}% at the unrounded estimates {b.EST.tolist()} (theta {pu.theta:.3f})")
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt, jmp_figures as jf
jf.fig_contest19(b.P, file=os.path.join(ROOT, "figures", "sg74_contest.pdf"), panels="ab"); plt.savefig(os.path.join(HERE, "output", "fig1_contest.png"), dpi=110, bbox_inches="tight"); plt.close("all")
jf.fig_contest19(b.P, file=os.path.join(ROOT, "figures", "sg74_contest_n.pdf"), panels="c"); plt.close("all")
print("Figure 1 saved: figures/sg74_contest.pdf (panels a and b); the number of contestants: figures/sg74_contest_n.pdf (online appendix)")

print("\n== Tax on marketing: the rate that recovers half of the loss (Section 3.5)")
_rec = lambda t: (tot - (1 - np.exp(h(s) - h(s0) - s['marketing_to_sales'] / (1 + t)))) / tot
lo_, hi_ = 0.0, 50.0
for _ in range(60):
    mid_ = 0.5 * (lo_ + hi_); lo_, hi_ = (mid_, hi_) if _rec(mid_) < 0.5 else (lo_, mid_)
print(f" half of the loss is recovered at tau = {lo_:.3f}; recovered at tau 0.5, 1, 2, 4, 9: {[pc(_rec(t)) for t in (0.5, 1, 2, 4, 9)]}")
