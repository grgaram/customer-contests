"""JME checks: the rate table, the 1978-2023 path, the monetary z_t arithmetic, the tax placebo, the pass-through coefficients at the
periods' rates, the eta rows and a Markov-perfect duopoly.

Convention: beta = (1 + r)^(-1/4) a quarter for an annual rate r (0.99 <-> 4.10%), the convention of r01-r03 and r06. The text
states the rates rounded to a tenth of a point; the table gives the results at those rounded rates (and, in brackets, unrounded).

A. Rate table: starting level (safe-rate levels, centred on the model's 4.1%, ex-ante proxy) times pass-through of the fall to the
   firms' rate (0.25, 0.5, 1); margin, marketing, profit (points of sales), markups over production cost and over production and
   marketing cost, the markup without marketing; 90% bands over the GMM covariance (draws of jmp_baseline: theta set again in each
   draw; draws with delta <= 0.0005, x or alpha out of (0, 1) dropped); the overhead rows of Table O.3 at lambda 0.4.
B. 1978-2023: the model's annual margin, marketing and profit along the measured rate path (alike firms, goodwill at its ratio x),
   under perfect foresight and under AR(1) expectations, against the tax aggregates of Figure O.3.
C. A transitory rise of the rate (100 bp, decay 0.8 a quarter) and a dip of spending of 1% that recovers at the same rate (omega = 1:
   spending per buyer moves, the weights of goodwill do not).
D. Tax data: joint test that the ratio is the same with advertising and with rent and repairs; chi_alpha and chi_theta at the
   periods' rates, and the tests of Table 2 at those values.
E. Buyers who hold goodwill with their own elasticity eta (the rows of Table O.2): standard-model markup theta/(theta - 1), markup
   without marketing, the contest's effect, chi_Z.
F. Markov-perfect duopoly at the estimates (one state: own goodwill; total goodwill at its steady state), Chebyshev collocation,
   against the open-loop steady state with N = 2 (price-index taking)."""
import os, sys, time, pickle, warnings
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); sys.path.insert(0, HERE); os.chdir(ROOT); warnings.filterwarnings("ignore")
import numpy as np, pandas as pd
from scipy.optimize import minimize, brentq
from scipy.stats import norm
import jmp_loyal as jl, jmp_baseline as b, jmp_within as w

P = b.P
BQ = lambda r: (1 + r) ** -0.25                     # quarterly discount factor for an annual rate


def at(p, r=None, **kw):
    q = p if r is None else p.with_(beta=BQ(r))
    s = jl.steady_state(q, **kw); s0 = jl.steady_state(q, alpha=1e-12)
    return dict(L=100 * s["margin"], m=100 * s["marketing_to_sales"], pi=100 * s["profit_to_sales"], mu=s["markup"], mu_tc=s["markup_total_cost"], mu0=s0["markup"])


def head(t):
    print("\n" + "=" * 110 + "\n" + t + "\n" + "=" * 110)


def rates():
    R = os.path.join(ROOT, "..", "data", "rates_raw_r24")
    g = pd.read_csv(os.path.join(R, "gs10_monthly.csv"), parse_dates=["Date"]); g["year"] = g.Date.dt.year
    c = pd.read_csv(os.path.join(R, "cpi_github.csv"), parse_dates=["Date"]); c["year"] = c.Date.dt.year
    y = pd.DataFrame({"gs10": g.groupby("year").Rate.mean(), "cpi": c.groupby("year").Index.mean()})
    y["real"] = y.gs10 - 100 * (y.cpi / y.cpi.shift(1) - 1)
    y["real_smooth"] = y.gs10 - 100 * ((y.cpi / y.cpi.shift(5)) ** 0.2 - 1)
    return y / 100


if __name__ == "__main__":
    t0 = time.time(); pd.set_option("display.width", 260); pd.set_option("display.max_columns", 30)
    y = rates(); win = lambda a, z, col="real": float(y.loc[a:z, col].mean())
    base_r = (1 / b.BETA) ** 4 - 1
    head("A. Rate table (beta = (1 + r)^(-1/4); rates rounded to a tenth of a point)")
    m80, m80s = win(1980, 2024), win(1980, 2024, "real_smooth")
    print(f"ten-year yield less same-year CPI inflation: 1978-97 {win(1978, 1997):.2%}, 2000-23 {win(2000, 2023):.2%}, mean 1980-2024 {m80:.2%}; "
          f"less inflation of the last five years (ex-ante proxy): {win(1978, 1997, 'real_smooth'):.2%}, {win(2000, 2023, 'real_smooth'):.2%}, mean {m80s:.2%}; "
          f"2000-02 {win(2000, 2002, 'real_smooth'):.2%} and 2021-23 {win(2021, 2023, 'real_smooth'):.2%} (five-year inflation); same-year: {win(2000, 2002):.2%}, {win(2021, 2023):.2%}")
    print("   no survey-based expected inflation (SPF, Cleveland Fed) on disk; TIPS yields start in 2003 (data/rates_raw_r24/tips_all.csv)")
    V = {"safe-rate levels, 1978-97 to 2000-23": (win(1978, 1997), win(2000, 2023)),
         "centred on 4.1%, 1978-97 to 2000-23": (base_r + win(1978, 1997) - m80, base_r + win(2000, 2023) - m80),
         "ex-ante proxy levels, 1978-97 to 2000-23": (win(1978, 1997, "real_smooth"), win(2000, 2023, "real_smooth")),
         "ex-ante proxy centred on 4.1%": (base_r + win(1978, 1997, "real_smooth") - m80s, base_r + win(2000, 2023, "real_smooth") - m80s),
         "since 2000: 2000-02 to 2021-23, centred on 4.1% (OA)": (base_r + win(2000, 2002, "real_smooth") - m80s, base_r + win(2021, 2023, "real_smooth") - m80s)}
    rows = []
    DR = b.draws(2000)
    for lab, (r1u, r2u) in V.items():
        r1, r2 = round(r1u, 3), round(r2u, 3)
        for xi in (1.0, 0.5, 0.25):
            ra, rb = r1, r1 - xi * (r1 - r2); A, B = at(P, ra), at(P, rb)
            Au, Bu = at(P, r1u), at(P, r1u - xi * (r1u - r2u))
            row = dict(variant=lab, passthrough=xi, r_from=100 * ra, r_to=100 * rb, dL=B["L"] - A["L"], dm=B["m"] - A["m"], dpi=B["pi"] - A["pi"],
                       unrounded=f"{Bu['L']-Au['L']:+.2f}/{Bu['m']-Au['m']:+.2f}/{Bu['pi']-Au['pi']:+.2f}",
                       mu=f"{A['mu']:.3f}->{B['mu']:.3f}", mu_tc=f"{A['mu_tc']:.3f}->{B['mu_tc']:.3f}", mu0=f"{A['mu0']:.3f}->{B['mu0']:.3f}")
            if xi in (1.0, 0.5):
                Dd = np.array([[at(p, rb)[k] - at(p, ra)[k] for k in ("L", "m", "pi")] for p in DR])
                lo, hi = np.percentile(Dd, 5, axis=0), np.percentile(Dd, 95, axis=0)
                row["band L"], row["band m"], row["band pi"] = f"[{lo[0]:+.1f}, {hi[0]:+.1f}]", f"[{lo[1]:+.1f}, {hi[1]:+.1f}]", f"[{lo[2]:+.1f}, {hi[2]:+.1f}]"
            rows.append(row)
    T = pd.DataFrame(rows); print(T.round(2).to_string(index=False))
    print(f"   draws used for the bands: {len(DR)} (draws with delta <= 0.0005, or x, alpha outside (0, 1), dropped: see jmp_baseline.draws)")
    # Table O.3 rows at lambda 0.4
    try:
        OH = pickle.load(open(os.path.join(HERE, "output", "overhead_lambda04.pkl"), "rb"))
    except FileNotFoundError:
        OH = {}
    for lab, v in OH.items():
        po = jl.Params(theta=v["theta"], beta=b.BETA, x=v["est"]["x"], delta=v["est"]["delta"], alpha=v["est"]["alpha"])
        s_ = at(po)
        print(f"   overhead lambda 0.4, {lab}: x {po.x:.3f} delta {po.delta:.4f} alpha {po.alpha:.3f} theta {po.theta:.3f}; levels: margin {s_['L']:.1f}, marketing {s_['m']:.1f}, profit {s_['pi']:.1f}, "
              f"markup {s_['mu']:.3f}, over production and marketing cost {s_['mu_tc']:.3f}, without marketing {s_['mu0']:.3f} (contest {100*(s_['mu']-s_['mu0']):+.1f} points)")
        for vl in ("centred on 4.1%, 1978-97 to 2000-23", "safe-rate levels, 1978-97 to 2000-23"):
            r1, r2 = (round(z, 3) for z in V[vl])
            for xi in (1.0, 0.5):
                A, B = at(po, r1), at(po, r1 - xi * (r1 - r2))
                print(f"      {vl}, pass-through {xi}: {100*r1:.1f}% -> {100*(r1 - xi*(r1-r2)):.1f}%: margin {B['L']-A['L']:+.2f}, marketing {B['m']-A['m']:+.2f}, profit {B['pi']-A['pi']:+.2f}; "
                      f"markup {A['mu']:.3f}->{B['mu']:.3f}, total-cost markup {A['mu_tc']:.3f}->{B['mu_tc']:.3f}, without marketing {A['mu0']:.3f}->{B['mu0']:.3f}")
    # growth: 1 + r = (1 + g)/beta, only the part of the fall not explained by slower growth moves kappa
    r1, r2 = (round(z, 3) for z in V["centred on 4.1%, 1978-97 to 2000-23"])
    for dg in (0.005, 0.01):
        A, B = at(P, r1), at(P, r2 + dg)
        print(f"   centred variant if trend growth fell by {100*dg:.1f} point(s) (firm rate {100*r1:.1f}% -> {100*(r2+dg):.1f}%): margin {B['L']-A['L']:+.2f}, marketing {B['m']-A['m']:+.2f}, profit {B['pi']-A['pi']:+.2f}")
    s, s0 = jl.steady_state(P), jl.steady_state(P, alpha=1e-12)
    print(f"   baseline: markup {s['markup']:.4f}, over production and marketing cost {s['markup_total_cost']:.4f}, without marketing {s0['markup']:.4f}")
    hi = jl.steady_state(P, alpha=0.99)
    print(f"   alpha 0 -> 0.99 at theta {P.theta}: markup {s0['markup']:.3f} -> {hi['markup']:.3f} ({100*(hi['markup']-s0['markup']):.1f} points), margin {100*s0['margin']:.1f}% -> {100*hi['margin']:.1f}%; "
          f"0.62 -> 0.99: markup {100*(hi['markup']-s['markup']):+.1f} points, profit {100*(hi['profit_to_sales']-s['profit_to_sales']):+.1f} points of sales; total-cost markup at 0.99 {hi['markup_total_cost']:.3f}")

    head("B. The model along the measured rate path, 1978-2023, against the tax aggregates (Figure O.3)")
    import jmp_tax as jt
    AGB = jt.aggregates_br().set_index("year")
    th, al, de, x, psi = P.theta, P.alpha, P.delta, P.x, P.psi; eps = P.eps()

    def path(bq):
        """Margin, marketing and profit per quarter for a quarterly discount path bq (alike firms, x constant)."""
        n = len(bq); Lam = np.empty(n + 1); bT = bq[-1]
        sT = jl.steady_state(P.with_(beta=bT)); Lam[n] = sT["margin"] * (1 - x) / (1 - bT * (1 - de))
        L = np.empty(n); nu = np.empty(n)
        for t in range(n - 1, -1, -1):
            nu[t] = bq[t] * psi * Lam[t + 1]; L[t] = (1 - eps * nu[t]) / th; Lam[t] = L[t] * (1 - x) + bq[t] * (1 - de) * Lam[t + 1]
        return L, al * nu

    years = np.arange(1978, 2024)
    est = y.loc[1960:2023]
    for col, lab in (("real", "same-year inflation"), ("real_smooth", "inflation of the last five years")):
        for centre in (True, False):
            rr = (base_r + y[col] - (m80 if col == "real" else m80s)) if centre else y[col]
            rr = rr.loc[1955:2024]
            e_ = rr.loc[1960:2023]; X_ = e_.values[:-1]; Y_ = e_.values[1:]
            rho, c_ = np.polyfit(X_, Y_, 1); mu = c_ / (1 - rho)
            # perfect foresight: annual rates to quarters, after 2023 the AR(1) forecast from 2023
            H = 400
            fut = mu + rho ** np.arange(1, H + 1) * (rr.loc[2023] - mu)
            ann = np.r_[rr.loc[1978:2023].values, fut]
            bq = BQ(np.repeat(ann, 4)); L, m_ = path(bq)
            pf = pd.DataFrame(dict(L=L[:4 * len(years)].reshape(-1, 4).mean(1), m=m_[:4 * len(years)].reshape(-1, 4).mean(1)), index=years)
            # AR(1) expectations: in each year the expected path is mu + rho^k (r_t - mu)
            ar = []
            for yy in years:
                exp_ = mu + rho ** np.arange(0, H + 1) * (rr.loc[yy] - mu)
                Lq, mq = path(BQ(np.repeat(exp_, 4))); ar.append((Lq[:4].mean(), mq[:4].mean()))
            arf = pd.DataFrame(ar, columns=["L", "m"], index=years)
            for df in (pf, arf):
                df["pi"] = df.L - df.m
            print(f"\n   rate: ten-year yield less {lab}, {'centred on 4.1%' if centre else 'measured levels'}; AR(1) 1960-2023: rho {rho:.2f}, mean {mu:.2%}; "
                  f"rates 1978-2023 from {rr.loc[1978:2023].min():.1%} to {rr.loc[1978:2023].max():.1%}")
            for nm, df in (("perfect foresight", pf), ("AR(1) expectations", arf)):
                out = []
                for era, (a0, a1), (z0, z1) in (("SIC", (1978, 1980), (1995, 1997)), ("NAICS", (2000, 2002), (2021, 2023))):
                    dat = AGB[AGB.era == era]; yrs = dat.index.intersection(df.index)
                    mod, dd_ = df.loc[yrs], dat.loc[yrs, ["gm", "adv", "op"]].astype(float)
                    cl = lambda a_, b_: float(pd.concat([a_, b_], axis=1).dropna().corr().iloc[0, 1])
                    dfy = lambda s_: s_.reindex(range(int(s_.index.min()), int(s_.index.max()) + 1)).diff()
                    dmod = (mod.loc[z0:z1].mean() - mod.loc[a0:a1].mean()) * 100; ddat = (dd_.loc[z0:z1].mean() - dd_.loc[a0:a1].mean()) * 100
                    out.append(f"{era} ({len(yrs)} years): corr levels margin {cl(mod.L, dd_.gm):+.2f}, marketing/adv {cl(mod.m, dd_.adv):+.2f}, profit {cl(mod.pi, dd_.op):+.2f}; "
                               f"corr changes {cl(dfy(mod.L), dfy(dd_.gm)):+.2f}, {cl(dfy(mod.m), dfy(dd_.adv)):+.2f}, {cl(dfy(mod.pi), dfy(dd_.op)):+.2f}; "
                               f"drift {a0}-{a1 % 100:02d} to {z0}-{z1 % 100:02d}: model {dmod.L:+.1f}/{dmod.m:+.1f}/{dmod.pi:+.1f}, data {ddat.gm:+.1f}/{ddat.adv:+.2f}/{ddat.op:+.1f}")
                print(f"     {nm:18s}: " + "\n                         ".join(out))
                print(f"                         model range 1978-2023: margin {100*df.L.min():.1f} to {100*df.L.max():.1f}, marketing {100*df.m.min():.1f} to {100*df.m.max():.1f}, profit {100*df.pi.min():.1f} to {100*df.pi.max():.1f}; "
                      f"1978-80 to 2021-23: {100*(df.L.loc[2021:2023].mean()-df.L.loc[1978:1980].mean()):+.1f}/{100*(df.m.loc[2021:2023].mean()-df.m.loc[1978:1980].mean()):+.1f}/{100*(df.pi.loc[2021:2023].mean()-df.pi.loc[1978:1980].mean()):+.1f}")
            if centre and col == "real":
                keep_pf, keep_ar = pf, arf
    pickle.dump(dict(pf=keep_pf, ar=keep_ar), open(os.path.join(HERE, "output", "rate_path_1978_2023.pkl"), "wb"))

    head("C. Transitory shocks: the rate against expected spending (perfect foresight from the steady state, decay 0.8 a quarter)")
    def path_beta(p, beta_t, H=None, pad=1600):
        T0 = len(beta_t); bt = np.r_[beta_t, np.full(pad, p.beta)]
        H = np.ones(T0) if H is None else np.asarray(H, float); H = np.r_[H, np.full(pad, H[-1])]; T = len(H)
        g = np.r_[H[1:] / H[:-1] - 1, 0.0]; c = 1 + p.omega * g; a = c / (1 + g)
        d = np.empty(T + 1); d[0] = p.psi / p.delta
        for t in range(T): d[t + 1] = a[t] * ((1 - p.delta) * d[t] + p.psi)
        xx = d[:T] / (1 + d[:T]); e = p.eps(); s_ = jl.steady_state(p)
        lt = np.empty(T + 1); lt[T] = s_["margin"] * (1 - p.x) / (1 - p.beta * (1 - p.delta))
        L = np.empty(T); nu = np.empty(T)
        for t in range(T - 1, -1, -1):
            nu[t] = bt[t] * p.psi * c[t] * lt[t + 1]; L[t] = (1 - e * nu[t]) / p.theta
            lt[t] = L[t] * (1 - xx[t]) + bt[t] * (1 - p.delta) * c[t] * lt[t + 1]
        return dict(markup=1 / (1 - L[:T0]), margin=L[:T0], mk=p.alpha * nu[:T0])
    T_ = 160; q1 = P.with_(omega=1.0); base = jl.steady_state(q1); r_q = 1 / P.beta - 1
    shocks = {"rate +100 bp": dict(beta=BQ(base_r + 0.01 * 0.8 ** np.arange(T_)))}      # beta = (1 + r)^(-1/4), as r06
    res = {}
    for lab, sh in shocks.items():
        for a_ in (P.alpha, 1e-9):
            qq = q1.with_(alpha=a_); bs = jl.steady_state(qq); r_ = path_beta(qq, sh["beta"])
            res[(lab, a_)] = (r_["markup"][0] - bs["markup"], 100 * (r_["margin"][0] - bs["margin"]), 100 * (r_["mk"][0] - bs["marketing_to_sales"]))
        print(f"   {lab}: markup {res[(lab, P.alpha)][0]:+.5f}, margin {res[(lab, P.alpha)][1]:+.3f} points, marketing {res[(lab, P.alpha)][2]:+.3f} points; without marketing: markup {res[(lab, 1e-9)][0]:+.5f} "
              f"(damping {1 - res[(lab, P.alpha)][0]/res[(lab, 1e-9)][0]:.1%})")
    dip = lambda s_: 1 - s_ * 0.8 ** np.arange(T_)
    rd = path_beta(q1, np.full(T_, P.beta), H=dip(0.01))
    dmu_d, dL_d, dm_d = rd["markup"][0] - base["markup"], 100 * (rd["margin"][0] - base["margin"]), 100 * (rd["mk"][0] - base["marketing_to_sales"])
    print(f"   spending dip of 1% recovering at 0.8 (omega 1): markup {dmu_d:+.5f}, margin {dL_d:+.3f} points, marketing {dm_d:+.3f} points")
    for lab, sh in shocks.items():
        both = path_beta(q1, sh["beta"], H=dip(0.01))
        f = lambda s_: path_beta(q1, sh["beta"], H=dip(s_))["markup"][0] - base["markup"]
        s_star = brentq(f, 0.001, 0.05)
        print(f"   both, {lab}: markup {both['markup'][0]-base['markup']:+.5f}, marketing {100*(both['mk'][0]-base['marketing_to_sales']):+.3f} points; dip that offsets the rate on the markup: {100*s_star:.2f}%")

    head("D. Tax data: advertising against rent and repairs, and the pass-through coefficients at the periods' rates")
    OP = "operating profit before interest"
    PAN = {e: jt.lines_panel(e) for e in ("sic", "naics")}; YS = ["gm"] + jt.LINES
    T3 = {e: PAN[e].dropna(subset=YS).reset_index(drop=True) for e in PAN}
    chi_at = lambda r: dict(alpha=-1 / (P.theta - 1) - P.with_(beta=BQ(r)).kappa * P.x, alpha_pass=-1 / (P.theta - 1), theta=1 - P.alpha * P.with_(beta=BQ(r)).kappa * P.x, Z=b.chis()["Z"])
    for era, rr_ in (("sic", 0.039), ("naics", 0.007)):
        d = T3[era].dropna(subset=[OP, "gm", "advertising", "rent and repairs"]).copy()
        Z = jt._demean(d, [OP, "gm", "advertising", "rent and repairs"], ("unit", "year"))
        cl = pd.factorize(d.unit)[0]; G = cl.max() + 1; n = len(d)
        B, S = [], np.zeros((G, 4))
        for i, (yv, xv) in enumerate(((OP, "advertising"), ("gm", "advertising"), (OP, "rent and repairs"), ("gm", "rent and repairs"))):
            xx_ = Z[xv].values; yy_ = Z[yv].values; bb = xx_ @ yy_ / (xx_ @ xx_); e_ = yy_ - bb * xx_
            sc = np.zeros(G); np.add.at(sc, cl, xx_ * e_ / (xx_ @ xx_)); S[:, i] = sc; B.append(bb)
        B = np.array(B); Vb = S.T @ S * G / (G - 1) * (n - 1) / (n - 1)
        ca, cr = B[0] / B[1], B[2] / B[3]
        gr = np.array([1 / B[1], -B[0] / B[1] ** 2, -1 / B[3], B[2] / B[3] ** 2]); se = np.sqrt(gr @ Vb @ gr)
        gb = np.array([B[3], -B[2], -B[1], B[0]]); f_ = B[0] * B[3] - B[2] * B[1]; seb = np.sqrt(gb @ Vb @ gb)
        print(f"   {era.upper()} ({n} industry-years, {G} industries): advertising: gm {B[1]:+.2f}, op {B[0]:+.2f}, chi {ca:+.2f}; rent and repairs: gm {B[3]:+.2f}, op {B[2]:+.2f}, chi {cr:+.2f}; "
              f"difference {ca - cr:+.2f} ({se:.2f}), Wald p {2*norm.sf(abs(ca - cr)/se):.3f}; bilinear form op_a gm_r - op_r gm_a = {f_:+.3f} ({seb:.3f}), p {2*norm.sf(abs(f_)/seb):.3f}")
        c4 = b.chis(); cP = chi_at(rr_)
        rj = jt.joint_slopes(T3[era], [OP, "gm"], x="advertising"); Vj = rj["V"]
        inf4 = jt.ratio_inference(rj["b"][OP], rj["b"]["gm"], Vj.loc[OP, OP], Vj.loc["gm", "gm"], Vj.loc[OP, "gm"], chis=(c4["alpha"], cP["alpha"], c4["theta"], cP["theta"], c4["Z"]))
        print(f"      Table 2 ratio {inf4['c']:+.2f}; at 4.1%: chi_alpha {c4['alpha']:+.3f} (p {inf4['p'][c4['alpha']]:.3f}), chi_theta {c4['theta']:+.3f} (p {inf4['p'][c4['theta']]:.4f}); "
              f"at the period's rate {100*rr_:.1f}%: chi_alpha {cP['alpha']:+.3f} (p {inf4['p'][cP['alpha']]:.3f}), chi_theta {cP['theta']:+.3f} (p {inf4['p'][cP['theta']]:.4f}); "
              f"passing {cP['alpha_pass']:+.3f}; chi_Z {c4['Z']:.2f} (no rate) p {inf4['p'][c4['Z']]:.4f}; reclassification out of COGS: chi = 0, p {jt.ratio_inference(rj['b'][OP], rj['b']['gm'], Vj.loc[OP, OP], Vj.loc['gm', 'gm'], Vj.loc[OP, 'gm'], chis=(0.0,))['p'][0.0]:.3f}")

    head("E. Buyers who hold goodwill with their own elasticity eta (Table O.2 rows; theta set again so that the margin is 33.6%)")
    rowsE = []
    for re_, x_, d_, a_ in ((0.5, 0.8318, 0.0357, 0.9205), (0.8, 0.7933, 0.0539, 0.9922), (1.0, 0.7871, 0.0171, 0.6230), (1.25, 0.8367, 0.0141, 0.4779), (1.5, 0.8856, 0.0099, 0.3609), (2.0, 0.9800, 0.0016, 0.1927)):
        th_ = w.theta_for(0.33616, x_, d_, a_, b.BETA, re_); pe = jl.Params(theta=th_, beta=b.BETA, x=x_, delta=d_, alpha=a_, eta=(None if re_ == 1 else re_ * th_))
        s_, s0_ = jl.steady_state(pe), jl.steady_state(pe, alpha=1e-12); Et = th_ * (1 - x_) + pe.et * x_
        A, Bq = at(pe, round(V["centred on 4.1%, 1978-97 to 2000-23"][0], 3)), at(pe, round(V["centred on 4.1%, 1978-97 to 2000-23"][1], 3))
        rowsE.append(dict(eta_over_theta=re_, x=x_, delta=d_, alpha=a_, theta=th_, half_life=np.log(.5) / np.log(1 - d_) / 4, standard=th_ / (th_ - 1), markup=s_["markup"], without_marketing=s0_["markup"],
                          contest_pts=100 * (s_["markup"] - s0_["markup"]), vs_standard_pts=100 * (s_["markup"] - th_ / (th_ - 1)), total_cost=s_["markup_total_cost"], marketing=100 * s_["marketing_to_sales"],
                          chi_Z=1 + a_ * Et / ((th_ - 1) * (1 - a_)), d_profit_57_25=Bq["pi"] - A["pi"]))
    print(pd.DataFrame(rowsE).round(3).to_string(index=False))

    head("F. Markov-perfect duopoly at the estimates (price-index taking; state: own goodwill d, rival 2 psi/delta - d)")
    def duopoly(p, n=24, iters=400, tol=1e-11, verbose=True):
        th, al, be, de, psi = p.theta, p.alpha, p.beta, p.delta, p.psi
        D = 2 * psi / de; ds = psi / de
        k = np.arange(n); z = -np.cos((2 * k + 1) * np.pi / (2 * n)); nodes = (z + 1) * D / 2
        Tm = lambda dv: np.polynomial.chebyshev.chebvander(2 * np.atleast_1d(dv) / D - 1, n - 1)
        def Tder(dv):
            out = np.zeros((len(np.atleast_1d(dv)), n))
            for j in range(n):
                cvec = np.zeros(n); cvec[j] = 1
                out[:, j] = np.polynomial.chebyshev.chebval(2 * np.atleast_1d(dv) / D - 1, np.polynomial.chebyshev.chebder(cvec)) * 2 / D
            return out
        so = jl.steady_state(p, N=2); po = so["markup"]; Lo = so["margin"]
        lam_o = Lo * po ** (1 - th) / (1 - be * (1 - de))
        mo_ = so["marketing_to_sales"] * po * (1 + ds) * po ** (-th)
        flow = lambda pp, mm, dv: (pp - 1) * (1 + dv) * pp ** (-th) - mm
        imp = lambda pp, mm: pp ** ((1 - th) * (1 - al)) * mm ** al
        # start: open-loop policy everywhere, V linear with slope lam_o
        lp = np.full(n, np.log(po)); lm = np.full(n, np.log(mo_))
        cV = np.linalg.solve(Tm(nodes), flow(po, mo_, ds) / (1 - be) + lam_o * (nodes - ds))
        for it in range(iters):
            cP, cM = np.linalg.solve(Tm(nodes), lp), np.linalg.solve(Tm(nodes), lm)
            rp, rm_ = np.exp(Tm(D - nodes) @ cP), np.exp(Tm(D - nodes) @ cM)          # the rival's actions at its state
            new_p, new_m = np.empty(n), np.empty(n)
            for i, dv in enumerate(nodes):
                Ir = imp(rp[i], rm_[i])
                def neg(v):
                    pp, mm = np.exp(v); I = imp(pp, mm); q = I / (I + Ir); dn = (1 - de) * dv + 2 * psi * q
                    return -(flow(pp, mm, dv) + be * (Tm(dn) @ cV)[0])
                r_ = minimize(neg, np.array([lp[i], lm[i]]), method="Nelder-Mead", options=dict(xatol=1e-12, fatol=1e-14, maxiter=4000))
                new_p[i], new_m[i] = r_.x
            # policy evaluation with both firms on the new policy
            cP, cM = np.linalg.solve(Tm(nodes), new_p), np.linalg.solve(Tm(nodes), new_m)
            pp, mm = np.exp(new_p), np.exp(new_m); prv, mrv = np.exp(Tm(D - nodes) @ cP), np.exp(Tm(D - nodes) @ cM)
            q = imp(pp, mm) / (imp(pp, mm) + imp(prv, mrv)); dn = (1 - de) * nodes + 2 * psi * q
            cV_new = np.linalg.solve(Tm(nodes) - be * Tm(dn), flow(pp, mm, nodes))
            ch = max(np.max(np.abs(new_p - lp)), np.max(np.abs(new_m - lm)))
            lp, lm, cV = new_p, new_m, cV_new
            if verbose and (it < 3 or it % 100 == 0):
                print(f"      iteration {it}: policy change {ch:.2e}")
            if ch < tol:
                break
        cP, cM = np.linalg.solve(Tm(nodes), lp), np.linalg.solve(Tm(nodes), lm)
        pst, mst = float(np.exp(Tm(ds) @ cP)[0]), float(np.exp(Tm(ds) @ cM)[0]); sales = pst * (1 + ds) * pst ** (-th)
        lam_m = float((Tder(ds) @ cV)[0])
        # brute-force check at the steady state: one-period deviation on a grid of prices and marketing, V held
        Ir = imp(pst, mst); P_ = np.exp(np.linspace(np.log(pst) - 0.3, np.log(pst) + 0.3, 401)); M_ = np.exp(np.linspace(np.log(mst) - 1.5, np.log(mst) + 1.5, 401))
        PP, MM = np.meshgrid(P_, M_); I = imp(PP, MM); qg = I / (I + Ir); dn = ((1 - de) * ds + 2 * psi * qg).ravel()
        val = flow(PP, MM, ds).ravel() + be * (Tm(dn) @ cV); v0 = flow(pst, mst, ds) + be * float((Tm(ds) @ cV)[0])
        return dict(it=it + 1, change=ch, markup=pst, marketing=100 * mst / sales, profit=100 * (flow(pst, mst, ds)) / sales, lam_ratio=lam_m / lam_o,
                    ol=dict(markup=so["markup"], marketing=100 * so["marketing_to_sales"], profit=100 * so["profit_to_sales"]), grid_gain=float((val.max() - v0) / abs(v0)))
    for lab, pp_ in (("estimates", P), ("alpha 0.3, delta 0.034", P.with_(alpha=0.3, delta=0.034))):
        for n_ in (16, 24):
            r_ = duopoly(pp_, n=n_, verbose=(lab == "estimates" and n_ == 24))
            print(f"   {lab}, {n_} nodes ({r_['it']} iterations, last change {r_['change']:.1e}): Markov markup {r_['markup']:.4f}, marketing {r_['marketing']:.2f}%, profit {r_['profit']:.2f}%; "
                  f"open-loop {r_['ol']['markup']:.4f}, {r_['ol']['marketing']:.2f}%, {r_['ol']['profit']:.2f}%; marginal value of goodwill / open-loop {r_['lam_ratio']:.4f}; "
                  f"best grid deviation gain {r_['grid_gain']:.1e}")
    head("G. The contest's effect on the markup across the specifications of Tables O.2 and O.3 (theta set again in each row)")
    G = pickle.load(open(os.path.join(HERE, "output", "gmm_lifecycle.pkl"), "rb"))["results"]
    rowsG = []
    for r_ in G:
        if "params" not in r_ or r_["params"] is None:
            continue
        pp_ = r_["params"]; s_, s0_ = jl.steady_state(pp_), jl.steady_state(pp_, alpha=1e-12)
        rowsG.append(dict(spec=r_["name"][:60], theta=pp_.theta, eta=pp_.et / pp_.theta, markup=s_["markup"], without=s0_["markup"], contest_pts=100 * (s_["markup"] - s0_["markup"]),
                          total_cost=s_["markup_total_cost"], marketing=100 * s_["marketing_to_sales"], J=r_["J"]))
    for lab, v in OH.items():
        po = jl.Params(theta=v["theta"], beta=b.BETA, x=v["est"]["x"], delta=v["est"]["delta"], alpha=v["est"]["alpha"]); s_, s0_ = jl.steady_state(po), jl.steady_state(po, alpha=1e-12)
        rowsG.append(dict(spec=f"overhead lambda 0.4, {lab}", theta=po.theta, eta=1.0, markup=s_["markup"], without=s0_["markup"], contest_pts=100 * (s_["markup"] - s0_["markup"]),
                          total_cost=s_["markup_total_cost"], marketing=100 * s_["marketing_to_sales"], J=v["J"]))
    TG = pd.DataFrame(rowsG); print(TG.round(3).to_string(index=False))
    e1 = TG[(TG.eta == 1.0) & ~TG.spec.str.contains("cohort|theta 6|across", case=False)]
    print(f"   eta = theta rows other than the profile across cohorts: contest effect {e1.contest_pts.min():.1f} to {e1.contest_pts.max():.1f} points; markup without marketing {e1.without.min():.3f} to {e1.without.max():.3f}")
    print(f"\n[r13_rates_markov: {time.time() - t0:.0f} seconds]")
