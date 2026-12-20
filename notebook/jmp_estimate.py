"""Round 19: the parameters of goodwill and of the contest estimated from the life cycle of listed firms.

Data (jmp_data): SEC 10-K filers, fiscal years 2009-2024, non-financial, sales of at least $10 million.
    Age = fiscal year - year of the first electronic filing, for firms that first filed in 1997 or later. Firms that first
    filed in 1993-1996, when filing moved to the electronic system, were listed before and are the reference group (their
    first electronic filing does not date them). Ratios regressed on age-group dummies with industry-year effects,
    standard errors clustered by firm; gaps divided by the mean of the ratio in the reference group.
Ages (Jay Ritter's founding years of U.S. IPOs, matched by name, data/ritter/sec_ritter_match.csv): a young firm's age
    since its founding is its age since its first filing plus its age at that filing; a reference firm's is the fiscal year
    less its founding year. Matched firm-years give the distribution of these ages in each group; reference firms that are
    not matched (listed before 1975 or without an IPO) are taken to be at the steady state.
Model (jmp_loyal): a firm born without goodwill in an industry at its steady state; its annual ratios of marketing and of
    the gross margin at each age; the reference value is the average over the reference firm-years.
Estimation: x, delta and alpha (theta = 6, beta = 0.99) by GMM on the 12 gaps (6 age groups, advertising and gross
    margin) with the inverse of their joint covariance as the weighting matrix.
"""
from __future__ import annotations

import os
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

import jmp_data as jd
import jmp_loyal as jl

RITTER = os.path.join(os.path.dirname(jd.DATA), "ritter", "sec_ritter_match.csv")
GROUPS = ["up to 2", "3-5", "6-10", "11-15", "16-20", "21+"]
BINS = [-100, 2, 5, 10, 15, 20, 100]
FIRST_KNOWN = 1997
MAX_AGE = 160                                     # years; older firms are at the steady state


def sample() -> pd.DataFrame:
    d = jd.load_all()
    a = pd.read_csv(f"{jd.DATA}/sec_first_filing.csv")
    a["first_year"] = pd.to_datetime(a.first_filing).dt.year
    d = d.merge(a[["cik", "first_year"]], on="cik", how="left")
    d["age"] = d.year - d.first_year
    d["known"] = d.first_year >= FIRST_KNOWN
    d["grp"] = pd.cut(d.age.where(d.known), BINS, labels=GROUPS)
    r = pd.read_csv(RITTER)[["cik", "founding"]]
    d = d.merge(r, on="cik", how="left")
    d["true_age"] = d.year - d.founding
    return d


def _fe_scores(d: pd.DataFrame, y: str, xs: list, group: str = "ind_year", min_cell: int = 5):
    d = d.dropna(subset=[y] + xs)
    d = d[d.groupby(group)[y].transform("size") >= min_cell]
    Y = (d[y] - d.groupby(group)[y].transform("mean")).values
    X = np.column_stack([(d[x] - d.groupby(group)[x].transform("mean")).values for x in xs])
    A = X.T @ X
    b = np.linalg.solve(A, X.T @ Y)
    e = Y - X @ b
    cl = d.cik.values
    S = pd.DataFrame(X * e[:, None], index=cl).groupby(level=0).sum()
    return b, A, S, len(d), d


def moments(d: pd.DataFrame = None, ys=("adv_s", "gm")) -> dict:
    """Gaps by age group relative to the reference group, their joint covariance (clustered by firm), the reference levels,
    and the composition of each group by true age (matched firm-years)."""
    d = sample() if d is None else d
    d = d.copy()
    xs = []
    for g in GROUPS:
        d["a_" + g] = (d.grp == g).astype(float)
        xs.append("a_" + g)
    ref = d[~d.known]
    out = dict(levels={c: float(ref[c].mean()) for c in ("adv_s", "sell_s", "sga_s", "gm", "oi_s")})
    parts = {}
    for y in ys + tuple(c for c in ("sell_s", "oi_s") if c not in ys):
        b, A, S, n, used = _fe_scores(d, y, xs)
        parts[y] = (b, A, S, n, used)
    G = len(set().union(*[set(parts[y][2].index) for y in ys]))
    blocks = []
    for y in ys:
        b, A, S, n, used = parts[y]
        blocks.append(b / (1 if y == "oi_s" else out["levels"][y]))
    k = len(GROUPS)
    V = np.zeros((k * len(ys), k * len(ys)))
    for i, yi in enumerate(ys):
        for j, yj in enumerate(ys):
            bi, Ai, Si, ni, _ = parts[yi]
            bj, Aj, Sj, nj, _ = parts[yj]
            common = Si.index.intersection(Sj.index)
            M = Si.loc[common].values.T @ Sj.loc[common].values
            Vij = np.linalg.solve(Ai, np.linalg.solve(Aj, M.T).T) * G / (G - 1)
            Vij = Vij / ((1 if yi == "oi_s" else out["levels"][yi]) * (1 if yj == "oi_s" else out["levels"][yj]))
            V[i * k:(i + 1) * k, j * k:(j + 1) * k] = Vij
    out["gaps"] = np.concatenate(blocks)
    out["cov"] = V
    out["se"] = np.sqrt(np.diag(V))
    out["names"] = [f"{y} {g}" for y in ys for g in GROUPS]
    for y in ("sell_s", "oi_s"):
        b, A, S, n, used = parts[y]
        Si = S.values
        Vy = np.linalg.solve(A, np.linalg.solve(A, Si.T @ Si).T) * len(Si) / (len(Si) - 1)
        lev = 1 if y == "oi_s" else out["levels"][y]
        out[y] = (b / lev, np.sqrt(np.diag(Vy)) / lev)
    out["firm_years"] = {y: parts[y][3] for y in parts}
    out["firms"] = {y: int(parts[y][4].cik.nunique()) for y in parts}
    # composition by true age: firm-years of the advertising and gross-margin samples
    comp = {}
    used = pd.concat([parts[y][4] for y in ys]).drop_duplicates(["cik", "year"])
    for g in GROUPS:
        u = used[used.grp == g]
        m = u[u.true_age.notna() & (u.true_age >= u.age)]
        comp[g] = dict(firm_years=len(u), matched=len(m), ages=np.clip(m.true_age.values.astype(int), 0, MAX_AGE))
    u = used[~used.known]
    m = u[u.true_age.notna() & (u.true_age >= 0)]
    comp["reference"] = dict(firm_years=len(u), matched=len(m), ages=np.clip(m.true_age.values.astype(int), 0, MAX_AGE))
    out["composition"] = comp
    by_age = {}
    for a in range(0, 28):
        u = used[used.known & (used.age == a)]
        m = u[u.true_age.notna() & (u.true_age >= u.age)]
        by_age[a] = np.clip(m.true_age.values.astype(int), 0, MAX_AGE)
    out["composition_by_age"] = by_age
    a_ = used[used.known]
    mm = a_[a_.true_age.notna() & (a_.true_age >= a_.age)]
    out["age_at_filing"] = (mm.drop_duplicates("cik").true_age - mm.drop_duplicates("cik").age).values
    return out


def curve(p: jl.Params, mo: dict, unmatched_at_ss: bool = True) -> dict:
    """The model's gaps by single year since the first filing (0 to 27), from the true ages of the matched firm-years."""
    m = model_profile(p, mo["composition"], unmatched_at_ss)
    ages = sorted(mo["composition_by_age"])
    mk = np.array([np.mean(m["annual_mk"][mo["composition_by_age"][a]]) / m["mk_ref"] - 1 for a in ages])
    gm = np.array([np.mean(m["annual_gm"][mo["composition_by_age"][a]]) / m["gm_ref"] - 1 for a in ages])
    return dict(age=np.array(ages) + 0.5, marketing=mk, margin=gm)


def _annual(path: dict, years: int):
    """Annual ratios by age in years (ratio of sums over the four quarters): marketing over sales and gross margin."""
    T = 4 * years
    rs = path["relative_sales"][:T]
    mk = path["marketing_to_sales"][:T] * rs
    cost = rs * (1 - path["margin"][:T])
    S = rs.reshape(years, 4).sum(1)
    return mk.reshape(years, 4).sum(1) / S, 1 - cost.reshape(years, 4).sum(1) / S


def model_profile(p: jl.Params, comp: dict, unmatched_at_ss: bool = True) -> dict:
    """Model gaps for each age group relative to the reference group, from the true-age composition of the groups."""
    e = jl.firm_path(p, None, T=4 * (MAX_AGE + 1))
    if not e["ok"]:
        return None
    mk, gm = _annual(e, MAX_AGE + 1)
    ss = jl.steady_state(p)
    ref = comp["reference"]
    w_m = ref["matched"] / ref["firm_years"] if unmatched_at_ss else 1.0
    mk_ref = w_m * np.mean(mk[ref["ages"]]) + (1 - w_m) * ss["marketing_to_sales"]
    gm_ref = w_m * np.mean(gm[ref["ages"]]) + (1 - w_m) * ss["margin"]
    out_mk, out_gm = [], []
    for g in GROUPS:
        a = comp[g]["ages"]
        out_mk.append(np.mean(mk[a]) / mk_ref - 1)
        out_gm.append(np.mean(gm[a]) / gm_ref - 1)
    return dict(marketing=np.array(out_mk), margin=np.array(out_gm), path=e, mk_ref=mk_ref, gm_ref=gm_ref,
                annual_mk=mk, annual_gm=gm)


def _resid(p, mo, W_half, unmatched_at_ss=True):
    m = model_profile(p, mo["composition"], unmatched_at_ss)
    if m is None:
        return np.full(len(mo["gaps"]), 1e3)
    return W_half @ (np.r_[m["marketing"], m["margin"]] - mo["gaps"])


def gmm(mo: dict = None, free=("x", "delta", "alpha"), fixed: dict = None, theta: float = 6.0, weight: str = "optimal",
        starts=None, unmatched_at_ss: bool = True) -> dict:
    """GMM estimates of the free parameters, standard errors, J statistic."""
    mo = moments() if mo is None else mo
    fixed = {} if fixed is None else dict(fixed)
    V = mo["cov"]
    W = np.linalg.inv(V) if weight == "optimal" else np.diag(1 / np.diag(V))
    W_half = np.linalg.cholesky(W).T

    tf = dict(x=(lambda z: 0.95 / (1 + np.exp(-z)), lambda v: np.log(v / (0.95 - v))),
              delta=(np.exp, np.log),
              alpha=(lambda z: 0.995 / (1 + np.exp(-z)), lambda v: np.log(v / (0.995 - v))),
              eta=(np.exp, np.log))

    def build(z):
        kw = dict(theta=theta)
        kw.update(fixed)
        for k, zz in zip(free, z):
            kw[k] = tf[k][0](zz)
        return jl.Params(**kw)

    starts = starts or [dict(x=0.6, delta=0.008, alpha=0.6, eta=theta), dict(x=0.75, delta=0.004, alpha=0.85, eta=theta),
                        dict(x=0.5, delta=0.015, alpha=0.3, eta=theta)]
    best = None
    for s in starts:
        z0 = np.array([tf[k][1](s[k]) for k in free])
        r = least_squares(lambda z: _resid(build(z), mo, W_half, unmatched_at_ss), z0, method="lm", xtol=1e-12, ftol=1e-12)
        if best is None or np.sum(r.fun ** 2) < np.sum(best.fun ** 2):
            best = r
    p = build(best.x)
    est = np.array([getattr(p, k) if k != "eta" else p.et for k in free])
    # standard errors: (D' W D)^-1 with D the Jacobian of the model moments in the parameters
    h = np.array([dict(x=1e-4, delta=1e-6, alpha=1e-4, eta=1e-3)[k] for k in free])
    D = np.zeros((len(mo["gaps"]), len(free)))
    for i, k in enumerate(free):
        up = dict(fixed, theta=theta, **{kk: vv for kk, vv in zip(free, est)})
        dn = dict(up)
        up[k] += h[i]; dn[k] -= h[i]
        mu_, md_ = model_profile(jl.Params(**up), mo["composition"], unmatched_at_ss), model_profile(jl.Params(**dn), mo["composition"], unmatched_at_ss)
        D[:, i] = (np.r_[mu_["marketing"], mu_["margin"]] - np.r_[md_["marketing"], md_["margin"]]) / (2 * h[i])
    if weight == "optimal":
        cov = np.linalg.inv(D.T @ W @ D)
    else:
        B = np.linalg.inv(D.T @ W @ D)
        cov = B @ D.T @ W @ V @ W @ D @ B
    se = np.sqrt(np.diag(cov))
    m = model_profile(p, mo["composition"], unmatched_at_ss)
    J = float(np.sum(best.fun ** 2))
    dof = len(mo["gaps"]) - len(free)
    from scipy.stats import chi2
    return dict(params=p, est=dict(zip(free, est)), se=dict(zip(free, se)), cov=cov, J=J, dof=dof, p_value=float(chi2.sf(J, dof)) if weight == "optimal" else np.nan,
                marketing=m["marketing"], margin=m["margin"], model=m)


# ---------------------------------------------------------------------------------------------------------------------
# Robustness, run in parallel (module-level functions so that worker processes can import them)
# ---------------------------------------------------------------------------------------------------------------------
ESTIMATE = dict(x=0.73, delta=0.0063, alpha=0.79)          # rounded estimates used in the paper


def _robust_job(job):
    kind, value, mo = job
    if kind == "alpha":
        r = gmm(mo, free=("x", "delta"), fixed=dict(alpha=value),
                starts=[dict(x=0.7, delta=0.006), dict(x=0.5, delta=0.02), dict(x=0.8, delta=0.003)])
    elif kind == "eta":
        r = gmm(mo, free=("x", "delta", "alpha"), fixed=dict(eta=value),
                starts=[dict(x=0.7, delta=0.006, alpha=0.9), dict(x=0.6, delta=0.01, alpha=0.6), dict(x=0.7, delta=0.006, alpha=0.3)])
    elif kind == "diag":
        r = gmm(mo, weight="diag")
    elif kind == "ref_like_matched":
        r = gmm(mo, unmatched_at_ss=False)
    elif kind == "theta":
        r = gmm(mo, theta=value)
    elif kind == "selling":
        r = gmm(moments(ys=("sell_s", "gm")))
    return (kind, value), dict(est={k: float(v) for k, v in r["est"].items()}, se={k: float(v) for k, v in r["se"].items()},
                               J=float(r["J"]), dof=r["dof"])


def robustness(mo: dict, workers: int = 12) -> dict:
    """The profile of the fit in alpha (eta = theta), the fit with loyal buyers of their own elasticity eta, and the
    other specifications of the text, in parallel."""
    from concurrent.futures import ProcessPoolExecutor
    jobs = ([("alpha", a, mo) for a in (0.05, 0.3, 0.5, 0.65, 0.8, 0.9, 0.95, 0.99)]
            + [("eta", e, mo) for e in (3.0, 4.5, 5.25, 7.5, 9.0, 12.0)]
            + [("diag", None, mo), ("ref_like_matched", None, mo), ("theta", 3.0, mo), ("theta", 10.0, mo), ("selling", None, mo)])
    with ProcessPoolExecutor(max_workers=workers) as ex:
        return dict(ex.map(_robust_job, jobs))
