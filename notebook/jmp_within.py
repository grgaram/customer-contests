"""The parameters of goodwill and of the contest from changes WITHIN firms (Section 5.1 and Online Appendix O.5).

Data: Compustat ratios of listed firms (Chen and Zimmermann 2022, by CRSP permanent number), data years 1980-2024, with the
founding years of U.S. initial public offerings (Ritter). Age = data year - founding year. Firms without a founding year enter
once they have been listed for 26 years, at age = years since listing + K_IMPUTE.
Moments: coefficients of regressions with FIRM effects and industry-year effects, so that the level of every firm, and with
it of every cohort, is absorbed. Two designs:
  "age"    : six groups of years since founding, relative to ages 41+ (optionally with the years since listing as a control
             common to all firms with a founding year: the baseline of the paper);
  "listed" : change from the first three years after listing to years 3-5, 6-10, 11-20, 21+, of firms listed aged 0-4 and
             5-14, relative to firms listed aged 15 or more.
Outcomes: SG&A excluding R&D over sales (points), gross margin (points), log advertising over sales.
Model moments: the SAME regression on the model's profile at the age of every observation (the regression is linear in the
profile by single year of age, so one matrix maps the profile into the coefficients). The model's firm is born without
goodwill in an industry at its steady state (jmp_loyal.firm_path).
theta is not estimated from these moments: it is set so that the steady-state margin equals the gross margin of firms
founded 41+ years before."""
from __future__ import annotations
import os, time
import numpy as np, pandas as pd
import scipy.sparse as sp
from scipy.optimize import least_squares
from scipy.stats import chi2
import jmp_loyal as jl, jmp_estimate as je

DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data")
BINS = [-1, 5, 10, 15, 20, 30, 40, 10_000]
LABS = ["0-5", "6-10", "11-15", "16-20", "21-30", "31-40", "41+"]
TAU = [(3, 5), (6, 10), (11, 20), (21, 200)]                 # years since listing (0-2 omitted)
YOUNG = [("listed aged 0-4", -100, 4), ("listed aged 5-14", 5, 14)]
AMAX = 120
K_IMPUTE = 7                                                 # median age at listing of firms with a founding year


def wins(s, p=0.01):
    return s.clip(s.quantile(p), s.quantile(1 - p))


def load(k_impute: int = K_IMPUTE, first_year: int = 1980, matched_only: bool = False) -> pd.DataFrame:
    c = pd.read_parquet(os.path.join(DATA, "firms_public", "cz_firmyear.parquet"))
    ind = pd.read_parquet(os.path.join(DATA, "firms_public", "cz_industry_ids.parquet"))
    first = c.groupby("permno").year.min().rename("first")
    c = c.merge(first, on="permno").merge(ind, on=["permno", "year"], how="inner")
    r = pd.read_csv(os.path.join(DATA, "ritter", "ipo_founding.csv"))
    r["permno"] = pd.to_numeric(r.permno, errors="coerce")
    r = r[r.permno.notna() & r.founding.between(1600, 2030)].sort_values("offer_date").drop_duplicates("permno")
    c = c.merge(r[["permno", "founding"]], on="permno", how="left")
    c = c[c.year.between(first_year, 2024)].copy()
    c["age_l"] = c.year - c["first"]                          # years since listing
    c["matched"] = c.founding.notna()
    c["age"] = np.where(c.matched, c.year - c.founding, c.age_l + k_impute)
    c["age0"] = np.where(c.matched, c["first"] - c.founding, np.nan)          # age at listing
    keep = (c.matched & (c.age >= 0)) | (~c.matched & (c.age_l >= 26) & (not matched_only))
    c = c[keep].copy()
    c["age"] = c.age.clip(0, AMAX).astype(int)
    c.loc[~(c.adv > 0), "adv"] = np.nan
    for v in ("adv", "gm", "sga_xrd", "opm"):
        c[v] = wins(c[v])
    c["ladv"] = np.log(c.adv)
    c["bin"] = pd.cut(c.age, BINS, labels=LABS)
    c["iy"] = c.ind.astype(str) + "_" + c.year.astype(str)
    return c


class FE:
    """Two-way fixed effects by alternating projections, after dropping singletons."""
    def __init__(self, d: pd.DataFrame, y: str, fes=("permno", "iy"), cluster="permno"):
        d = d[d[y].notna()].copy()
        for _ in range(20):
            n0 = len(d)
            for f in fes:
                d = d[d.groupby(f)[y].transform("size") > 1]
            if len(d) == n0:
                break
        self.d = d.reset_index(drop=True)
        n = len(self.d)
        self.G = []
        for f in fes:
            code = pd.factorize(self.d[f])[0]
            M = sp.csr_matrix((np.ones(n), (np.arange(n), code)))
            self.G.append((M, np.asarray(M.sum(0)).ravel()))
        self.cl = pd.factorize(self.d[cluster])[0]
        self.n = n

    def demean(self, X, tol=1e-10, maxit=2000):
        X = np.array(X, float, copy=True)
        if X.ndim == 1:
            X = X[:, None]
        for _ in range(maxit):
            old = X.copy()
            for M, cnt in self.G:
                X -= M @ ((M.T @ X) / cnt[:, None])
            if np.max(np.abs(X - old)) < tol:
                break
        return X


def design(d: pd.DataFrame, kind: str = "age", listing_control: bool = True):
    """Columns of the moments and of the controls, added to a copy of d."""
    d = d.copy()
    tau = []
    for lo, hi in TAU:
        c = f"listed {lo}-{hi if hi < 200 else '+'} years"
        d[c] = (d.matched & d.age_l.between(lo, hi)).astype(float); tau.append(c)
    if kind == "age":
        mom = []
        for l in LABS[:-1]:
            d["age " + l] = (d.bin == l).astype(float); mom.append("age " + l)
        return d, mom, (tau if listing_control else [])
    mom = []
    for g, a, b in YOUNG:
        for lo, hi in TAU:
            c = f"{g}, {lo}-{hi if hi < 200 else '+'}"
            d[c] = (d.matched & d.age0.between(a, b) & d.age_l.between(lo, hi)).astype(float); mom.append(c)
    return d, mom, tau


def moments(d: pd.DataFrame, ys=("ladv", "sga_xrd", "gm"), kind: str = "age", listing_control: bool = True) -> dict:
    """Data coefficients, their joint firm-clustered covariance, and the matrices that map a profile by single year of age
    (0..AMAX) into the same coefficients."""
    d, mom, ctl = design(d, kind, listing_control)
    k = len(mom)
    out = dict(ys=tuple(ys), names=mom, b={}, M={}, n={}, firms={}, common={}, kind=kind, listing_control=listing_control)
    scores, Ainv = {}, {}
    for y in ys:
        fe = FE(d, y); dd = fe.d
        X = fe.demean(dd[mom + ctl].values); Y = fe.demean(dd[y].values)[:, 0]
        A = np.zeros((fe.n, AMAX + 1)); A[np.arange(fe.n), dd.age.values] = 1.0; At = fe.demean(A)
        XtXi = np.linalg.inv(X.T @ X); b = XtXi @ X.T @ Y; e = Y - X @ b
        out["b"][y] = b[:k]; out["common"][y] = b[k:]; out["M"][y] = (XtXi @ X.T @ At)[:k]
        out["n"][y] = fe.n; out["firms"][y] = int(dd.permno.nunique())
        scores[y] = pd.DataFrame(X * e[:, None]).groupby(dd.permno.values).sum(); Ainv[y] = XtXi[:k]
    firms = sorted(set().union(*[set(scores[y].index) for y in ys])); G = len(firms)
    V = np.zeros((k * len(ys),) * 2)
    for i, yi in enumerate(ys):
        Si = scores[yi].reindex(firms).fillna(0.0).values
        for j, yj in enumerate(ys):
            Sj = scores[yj].reindex(firms).fillna(0.0).values
            V[i * k:(i + 1) * k, j * k:(j + 1) * k] = Ainv[yi] @ (Si.T @ Sj) @ Ainv[yj].T * G / (G - 1)
    out["V"] = V; out["g"] = np.concatenate([out["b"][y] for y in ys]); out["se"] = np.sqrt(np.diag(V))
    ref = d[d.bin == LABS[-1]]
    out["levels"] = {v: float(ref[v].mean()) for v in ("adv", "gm", "sga_xrd", "opm")}
    return out


def sub(mo: dict, ys) -> dict:
    """The moments of the outcomes ys only."""
    k = len(mo["names"]); idx = np.concatenate([np.arange(k) + k * list(mo["ys"]).index(y) for y in ys])
    return dict(mo, ys=tuple(ys), g=mo["g"][idx], V=mo["V"][np.ix_(idx, idx)], se=mo["se"][idx])


def theta_for(L_ref, x, delta, alpha, beta, r_eta=1.0):
    """theta at which the steady-state margin is L_ref (eta = r_eta * theta for buyers who hold goodwill)."""
    k = beta * delta / (1 - beta * (1 - delta)) * x * (1 - alpha)
    return (1 / L_ref + k) / ((1 - x) + r_eta * x + k)


def profile(p: jl.Params):
    """Marketing over sales and the margin of the model's firm by age in years (0..AMAX)."""
    e = jl.firm_path(p, None, T=4 * (AMAX + 1))
    if not e["ok"]:
        return None
    return je._annual(e, AMAX + 1)


def model_vec(p, mo):
    pr = profile(p)
    if pr is None:
        return None
    mk, gm = pr
    prof = dict(ladv=np.log(mk), gm=gm, sga_xrd=mk)          # SG&A in points: marketing plus costs that do not move with age
    v = np.concatenate([mo["M"][y] @ prof[y] for y in mo["ys"]])
    return v if np.all(np.isfinite(v)) else None


TF = dict(x=(lambda z: 0.02 + 0.96 / (1 + np.exp(-z)), lambda v: np.log((v - 0.02) / (0.98 - v))),
          delta=(lambda z: 0.25 / (1 + np.exp(-z)), lambda v: np.log(v / (0.25 - v))),
          alpha=(lambda z: 0.999 / (1 + np.exp(-z)), lambda v: np.log(v / (0.999 - v))))
STARTS = [dict(x=0.73, delta=0.0063, alpha=0.79), dict(x=0.73, delta=0.033, alpha=0.7), dict(x=0.5, delta=0.02, alpha=0.5),
          dict(x=0.85, delta=0.06, alpha=0.9), dict(x=0.6, delta=0.1, alpha=0.3), dict(x=0.8, delta=0.017, alpha=0.2)]


def gmm(mo, beta=0.99, theta=None, L_ref=None, fixed=None, r_eta=1.0, name="") -> dict:
    """GMM with the inverse of the covariance of the data moments as weights. fixed: parameters held at given values."""
    t0 = time.time()
    fixed = dict(fixed or {})
    free = tuple(k for k in ("x", "delta", "alpha") if k not in fixed)
    L_ref = mo["levels"]["gm"] if L_ref is None else L_ref
    g, V = mo["g"], mo["V"]
    W = np.linalg.inv(V); Wh = np.linalg.cholesky(W).T

    def build(vals):
        kw = dict(fixed); kw.update(vals)
        th = theta if theta is not None else theta_for(L_ref, kw["x"], kw["delta"], kw["alpha"], beta, r_eta)
        if th <= 1.02:
            return None
        return jl.Params(theta=th, beta=beta, eta=(None if r_eta == 1.0 else r_eta * th), **kw)

    def resid(z):
        p = build({k: TF[k][0](zz) for k, zz in zip(free, z)})
        mv = None if p is None else model_vec(p, mo)
        return np.full(len(g), 1e3) if mv is None else Wh @ (mv - g)
    best = None
    for s in STARTS:
        try:
            r = least_squares(resid, np.array([TF[k][1](s[k]) for k in free]), method="lm", xtol=1e-11, ftol=1e-11, max_nfev=400)
        except Exception:
            continue
        if best is None or np.sum(r.fun ** 2) < np.sum(best.fun ** 2):
            best = r
    est = {k: float(TF[k][0](zz)) for k, zz in zip(free, best.x)}
    p = build(est)
    h = dict(x=1e-4, delta=1e-5, alpha=1e-4)
    Dm = np.zeros((len(g), len(free)))
    for i, k in enumerate(free):
        up, dn = dict(est), dict(est); up[k] += h[k]; dn[k] -= h[k]
        pu, pd_ = build(up), build(dn)
        vu, vd = (None if pu is None else model_vec(pu, mo)), (None if pd_ is None else model_vec(pd_, mo))
        Dm[:, i] = np.nan if vu is None or vd is None else (vu - vd) / (2 * h[k])   # no standard errors at a bound
    try:
        cov = np.linalg.inv(Dm.T @ W @ Dm) if np.all(np.isfinite(Dm)) else np.full((len(free),) * 2, np.nan)
    except Exception:
        cov = np.full((len(free),) * 2, np.nan)
    mv = model_vec(p, mo); e = mv - g
    J = float(e @ W @ e); dof = len(g) - len(free)
    return dict(name=name, free=free, est=est, se=dict(zip(free, np.sqrt(np.diag(cov)))), cov=cov, J=J, dof=dof, p=float(chi2.sf(J, dof)),
                params=p, model=mv, data=g, contrib=e * (W @ e), secs=time.time() - t0, L_ref=L_ref)


def _job(spec):
    name, mo, kw = spec
    try:
        return gmm(mo, name=name, **kw)
    except Exception as ex:                                   # pragma: no cover
        return dict(name=name, error=repr(ex))


def fit_many(specs, workers: int = 12):
    """Several GMM fits in parallel: specs = [(name, moments, keyword arguments of gmm)]."""
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return list(ex.map(_job, specs))


def tsls(d, y, x, zcols, controls=(), fes=("permno", "iy"), cluster="permno") -> dict:
    """Within 2SLS of y on x with instruments zcols (and controls), clustered; OLS; first-stage F; overidentification."""
    d = d.dropna(subset=[y, x]).copy()
    fe = FE(d, y, fes=fes, cluster=cluster); dd = fe.d
    Y = fe.demean(dd[y].values)[:, 0]; X = fe.demean(dd[x].values)[:, 0]; Z = fe.demean(dd[list(zcols)].values.astype(float))
    if len(controls):
        C = fe.demean(dd[list(controls)].values.astype(float))
        res = lambda v: v - C @ np.linalg.lstsq(C, v, rcond=None)[0]
        Y, X, Z = res(Y), res(X), res(Z)
    cl = fe.cl; G = cl.max() + 1

    def clus(Xm, e):
        S = np.zeros((G, Xm.shape[1])); np.add.at(S, cl, Xm * e[:, None]); return S.T @ S * G / (G - 1)
    ZZi = np.linalg.inv(Z.T @ Z); pi = ZZi @ Z.T @ X; u = X - Z @ pi
    F = float(pi @ np.linalg.solve(ZZi @ clus(Z, u) @ ZZi, pi) / Z.shape[1])
    Xh = Z @ pi; b = float(Xh @ Y / (Xh @ X)); e = Y - X * b
    se = float(np.sqrt(clus(Xh[:, None], e)[0, 0]) / abs(Xh @ X))
    bo = float(X @ Y / (X @ X)); seo = float(np.sqrt(clus(X[:, None], Y - X * bo)[0, 0]) / (X @ X))
    gz = Z.T @ e; Jh = float(gz @ np.linalg.solve(clus(Z, e), gz))
    return dict(iv=b, se=se, ols=bo, se_ols=seo, F=F, n=fe.n, firms=int(dd[cluster].nunique()), J=Jh, p_overid=float(chi2.sf(Jh, Z.shape[1] - 1)))


def alpha_from_slope(slope, theta, share=1.0):
    """alpha from the slope of the margin on marketing, -(theta-1)(1-alpha)/(theta alpha); share: part of marketing in the regressor."""
    c = max(-slope * share, 0.0)
    return (theta - 1) / ((theta - 1) + theta * c)


def after_listing(d, y, groups=((-100, 4, "listed aged 0-4"), (5, 14, "listed aged 5-14"), (15, 1000, "listed aged 15+")), prof=None) -> dict:
    """Within firms: change of y from the first three years after listing to later years, by age at listing (panel c of Figure 2)."""
    d = d.copy(); cols = []
    for a, b, g in groups:
        for lo, hi in TAU:
            c = f"{g}|{lo}"; d[c] = (d.matched & d.age0.between(a, b) & d.age_l.between(lo, hi)).astype(float); cols.append(c)
    fe = FE(d, y); dd = fe.d
    X = fe.demean(dd[cols].values); Y = fe.demean(dd[y].values)[:, 0]
    XtXi = np.linalg.pinv(X.T @ X); b = XtXi @ X.T @ Y; e = Y - X @ b
    S = pd.DataFrame(X * e[:, None]).groupby(dd.permno.values).sum().values; V = XtXi @ S.T @ S @ XtXi
    out = dict(b=b, se=np.sqrt(np.diag(V)), n=fe.n, groups=[g for _, _, g in groups])
    if prof is not None:
        A = np.zeros((fe.n, AMAX + 1)); A[np.arange(fe.n), dd.age.values] = 1.0
        out["model"] = XtXi @ X.T @ fe.demean(A) @ prof
    return out


def at_listing(d, y, prof=None, fes=("iy",)) -> dict:
    """In the first three years after listing, y by age at listing relative to firms that list aged 20+, same industry and year."""
    m = d[d.matched & (d.age_l <= 2)].copy()
    m["g0"] = pd.cut(m.age0, [-100, 4, 9, 19, 1000], labels=["0-4", "5-9", "10-19", "20+"])
    G0 = ["0-4", "5-9", "10-19"]
    fe = FE(m, y, fes=fes); dd = fe.d
    X = fe.demean(np.column_stack([(dd.g0 == g).values.astype(float) for g in G0])); Y = fe.demean(dd[y].values)[:, 0]
    XtXi = np.linalg.inv(X.T @ X); b = XtXi @ X.T @ Y; e = Y - X @ b
    S = pd.DataFrame(X * e[:, None]).groupby(dd.permno.values).sum().values; V = XtXi @ S.T @ S @ XtXi
    out = dict(b=b, se=np.sqrt(np.diag(V)), n=fe.n, groups=G0)
    if prof is not None:
        a = m[m[y].notna()]; base = prof[np.clip(a[a.g0 == "20+"].age.values, 0, AMAX)].mean()
        out["model"] = np.array([prof[np.clip(a[a.g0 == g].age.values, 0, AMAX)].mean() - base for g in G0])
    return out


def derived(p: jl.Params, adv_share=None) -> dict:
    """Steady state and headline numbers. adv_share: the part of marketing that uses resources (None: all of it)."""
    s = jl.steady_state(p); s0 = jl.steady_state(p, alpha=1e-12)
    h = lambda s_: -np.log(s_["markup"]) - 1 / s_["markup"]
    m = s["marketing_to_sales"]
    out = dict(theta=p.theta, kappa=p.kappa, half_life=np.log(.5) / np.log(1 - p.delta) / 4, margin=100 * s["margin"], markup=s["markup"],
               markup0=s0["markup"], mkt=100 * m, profit=100 * s["profit_to_sales"], welfare_all=100 * (1 - np.exp(h(s) - h(s0) - m)),
               chi_a=-1 / (p.theta - 1) - p.kappa * p.x, chi_a_pass=-1 / (p.theta - 1), chi_t=1 - p.alpha * p.kappa * p.x,
               chi_Z=1 + p.alpha * p.theta / ((p.theta - 1) * (1 - p.alpha)))
    if adv_share is not None:
        out["welfare_adv"] = 100 * (1 - np.exp(h(s) - h(s0) - adv_share * m))
        out["welfare_markup_only"] = 100 * (1 - np.exp(h(s) - h(s0)))
    return out
