"""Round 19: one demand system for the whole paper (goodwill as a weight of the variety in the household's bundle).

    C = ( sum_i (1 + d_i)^(1/theta) c_i^((theta-1)/theta) )^(theta/(theta-1))

so that a variety with goodwill d_i sells (1 + d_i) times its brand-free purchases at any price:
    demand          y_i = (1 + d_i) f_i,   f_i = (p_i / P)^-theta Y,   P = (sum_j p_j^(1-theta))^(1/(1-theta))
    goodwill ratio  x_i = d_i / (1 + d_i)                       (the part of the purchases that goodwill brings)
    shares          s_i = (p_i / P)^(1-theta) = p_i f_i / (P Y)  (shares of brand-free spending, summing to one)

Goodwill, divided by the contest:
    d_i' = (1 - delta) d_i + psi q_i / sbar_i,    q_i = rho_i s_i^(1-alpha) m_i^alpha / sum_j rho_j s_j^(1-alpha) m_j^alpha
with sbar_i = (phi_i / Phi)^(1-theta) the share of firm i at equal markups (1/N with equal costs). With g_i = rho_i (m_i / (s_i P Y))^alpha
and gbar = sum_j s_j g_j, q_i = s_i g_i / gbar. A lower price wins more goodwill only through the share s_i in the contest:
the elasticity of the new goodwill to the price is eps = (theta - 1)(1 - alpha)(1 - q).

First-order conditions, with lam_i the value of a unit of goodwill (lam = (p - phi) f + beta (1 - delta) lam') and
nu_i = beta psi (g_i/gbar) lam_i' p_i / (sbar_i P Y) the value of the goodwill that one brand-free sale creates:
    price       p_i = theta/(theta - 1) * ( phi_i - (eps_i/theta) (1 - x_i) nu_i )
    marketing   m_i = alpha (1 - q_i) nu_i f_i
Steady state: x = (psi/delta) Gt / (1 + (psi/delta) Gt), Gt = q / sbar,  L = 1/(theta + kappa eps x),
    m/(py) = alpha (1 - q) kappa x L,  pi/(py) = (1 - alpha (1 - q) kappa x) L,   kappa = beta delta / (1 - beta (1 - delta)).

eta (robustness only): loyal buyers with their own elasticity, loyal purchases d_i fbar_i (p_i/pbar_i)^-eta, where pbar_i is the
price at the industry's markup; eta = theta is the model. Then L = (1 - eps nu (1 - x)/p) / E, E = theta (1 - x) + eta x, and in
the steady state L = 1/(theta (1 - x) + eta x + kappa eps x).

Normalisations of the paths: marginal cost 1 at every firm; the market spends H_t per firm (unit mass of firms), so that an
industry firm's brand-free spending is (1 - x_t) H_t; values of goodwill are per buyer (divided by H_t).
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import numpy as np


@dataclass(frozen=True)
class Params:
    theta: float = 6.0       # elasticity of substitution
    beta: float = 0.99       # discount factor (a period is a quarter)
    delta: float = 0.0077    # depreciation of goodwill per quarter
    alpha: float = 0.5       # weight of marketing, relative to presence, in the contest
    x: float = 0.67          # steady-state goodwill ratio psi/(delta + psi)
    omega: float = 0.0       # part of the goodwill of earlier buyers that a new buyer takes over
    eta: float = None        # elasticity of loyal buyers to the price (None: theta, the model)

    @property
    def psi(self) -> float:
        return self.delta * self.x / (1 - self.x)

    @property
    def kappa(self) -> float:
        return self.beta * self.delta / (1 - self.beta * (1 - self.delta))

    @property
    def et(self) -> float:
        return self.theta if self.eta is None else self.eta

    def eps(self, q=0.0, alpha=None):
        a = self.alpha if alpha is None else alpha
        return (self.theta - 1) * (1 - a) * (1 - np.asarray(q, float))

    def with_(self, **kw) -> "Params":
        return replace(self, **kw)


# ---------------------------------------------------------------------------------------------------------------------
# Steady states, the propositions and the elasticities
# ---------------------------------------------------------------------------------------------------------------------
def steady_state(p: Params, alpha: float = None, N: float = np.inf, theta: float = None, x: float = None) -> dict:
    """Industry of N firms with equally effective marketing (each wins q = 1/N), closed form."""
    a = p.alpha if alpha is None else alpha
    th = p.theta if theta is None else theta
    xx = p.x if x is None else x
    q = 0.0 if np.isinf(N) else 1.0 / N
    et = th if p.eta is None else p.eta
    e = (th - 1) * (1 - a) * (1 - q)
    L = 1 / (th * (1 - xx) + et * xx + p.kappa * e * xx)
    m = a * p.kappa * (1 - q) * xx * L
    return dict(alpha=a, N=N, x=xx, eps=e, margin=L, markup=1 / (1 - L), marketing_to_sales=m, profit_to_sales=L - m,
                markup_total_cost=1 / (1 - (L - m)), dixit_stiglitz_profit=1 / th, dixit_stiglitz_markup=th / (th - 1))


def pass_through(p: Params, N: float = np.inf) -> dict:
    """Part of a change of the margin that reaches profit net of marketing over sales (eta = theta), u = 1 - 1/N:
        more decisive marketing   chi_alpha = -1/(theta - 1) - kappa x u
        less substitutable goods  chi_theta = 1 - alpha kappa x u
        fewer contestants         chi_N     = 1 + alpha theta / ((theta - 1)(1 - alpha))
        slower growth (omega = 1) chi_gamma = 1 + alpha theta / eps            (many firms)
    with finite-difference checks."""
    a, th, ka, x = p.alpha, p.theta, p.kappa, p.x
    u = 1.0 if np.isinf(N) else 1 - 1 / N
    out = dict(alpha=-1 / (th - 1) - ka * x * u, theta=1 - a * ka * x * u, N=1 + a * th / ((th - 1) * (1 - a)),
               growth=1 + a * th / ((th - 1) * (1 - a)))
    h = 1e-6

    def num(f):
        lo, hi = f(-h), f(h)
        return (hi["profit_to_sales"] - lo["profit_to_sales"]) / (hi["margin"] - lo["margin"])
    out["check_alpha"] = num(lambda e: steady_state(p, alpha=a + e, N=N))
    out["check_theta"] = num(lambda e: steady_state(p, theta=th + e, N=N))
    out["check_N"] = num(lambda e: steady_state(p, N=(50.0 if np.isinf(N) else N) + 1e3 * e))
    q1 = p.with_(omega=1.0)
    lo, hi = growth_steady_state(q1, -1e-6), growth_steady_state(q1, 1e-6)
    out["check_growth"] = (hi["profit_to_sales"] - lo["profit_to_sales"]) / (hi["margin"] - lo["margin"])
    return out


def elasticities(p: Params) -> dict:
    """Elasticity of a firm's sales to a lasting rise of its marketing (prices held): after a quarter alpha psi (1 - x),
    after a year alpha x (1 - (1 - delta)^4), in the long run alpha x."""
    a, x, de = p.alpha, p.x, p.delta
    return dict(quarter=a * p.psi * (1 - x), year=a * x * (1 - (1 - de) ** 4), long_run=a * x)


def growth_steady_state(p: Params, growth: float = 0.0) -> dict:
    """Balanced growth of the number of buyers at rate g a period, many firms with equally effective marketing.
    Goodwill is a weight per buyer; a new buyer takes over the part omega of the goodwill of earlier ones:
        d = a psi / (1 - a (1 - delta)),  a = (1 + omega g)/(1 + g),  x = d/(1 + d)
        K = beta psi (1 + omega g) / (1 - beta (1 - delta)(1 + omega g))
        L = 1/(E + eps K (1 - x)),  m/(py) = alpha K (1 - x) L,  pi/(py) = (1 - alpha K (1 - x)) L,  E = theta (1-x) + eta x."""
    g, om = growth, p.omega
    a = (1 + om * g) / (1 + g)
    R = p.beta * (1 - p.delta) * (1 + om * g)
    if R >= 1 or a * (1 - p.delta) >= 1:
        return None
    K = p.beta * p.psi * (1 + om * g) / (1 - R)
    d = a * p.psi / (1 - a * (1 - p.delta))
    x = d / (1 + d)
    E = p.theta * (1 - x) + p.et * x
    L = 1 / (E + p.eps() * K * (1 - x))
    m = p.alpha * K * (1 - x) * L
    return dict(x=x, K=K, margin=L, markup=1 / (1 - L), marketing_to_sales=m, profit_to_sales=L - m)


def threshold_growth(p: Params) -> float:
    """Growth a period above which profits are negative in balanced growth (inf if never)."""
    top = (1 / (p.beta * (1 - p.delta)) - 1) / p.omega if p.omega > 0 else 50.0
    f = lambda g: growth_steady_state(p, g)["profit_to_sales"]
    lo, hi = 0.0, top * (1 - 1e-9)
    if f(hi) > 0:
        return float("inf")
    if f(lo) < 0:
        return 0.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
    return 0.5 * (lo + hi)


def threshold_growth_closed(p: Params) -> float:
    """omega = 1: gamma_bar = (r + delta (1 - alpha x)) / (1 - delta (1 - alpha x)), r = 1/beta - 1."""
    r = 1 / p.beta - 1
    c = p.delta * (1 - p.alpha * p.x)
    return (r + c) / (1 - c)


def growth_slopes(p: Params, growth=(0.013, 0.044, 0.062, 0.105)) -> dict:
    """Slopes of profit, marketing and the margin (over sales) on the yearly growth of the market across balanced-growth
    paths, at the average growth of the four quartiles of industries of listed firms."""
    rows = [growth_steady_state(p, (1 + g) ** 0.25 - 1) for g in growth]
    if any(r is None for r in rows):
        return None
    return {k: float(np.polyfit(list(growth), [r[v] for r in rows], 1)[0])
            for k, v in (("profit", "profit_to_sales"), ("marketing", "marketing_to_sales"), ("margin", "margin"))}


# ---------------------------------------------------------------------------------------------------------------------
# An industry of many identical firms: x does not depend on prices, so one forward and one backward pass solve the path
# ---------------------------------------------------------------------------------------------------------------------
def industry_path(p: Params, H, d0: float = 0.0, end=None, pad: int = 1600) -> dict:
    """Perfect-foresight path of an industry of many firms with equally effective marketing, for the number of buyers
    H[0..T-1] (constant after the last period), from goodwill d0 (0: an industry that is born). Marginal cost 1; eta = theta.
        d_{t+1} = a_t ((1 - delta) d_t + psi),   a_t = (1 + omega g_t)/(1 + g_t),   x_t = d_t/(1 + d_t)
        lt_t = L_t (1 - x_t) + beta (1 - delta) c_t lt_{t+1},   c_t = 1 + omega g_t      (value of goodwill per buyer)
        nu_t = beta psi c_t lt_{t+1}                                          (goodwill won per dollar of sales)
        L_t = (1 - eps nu_t)/theta,   m/(py) = alpha nu_t."""
    H = np.asarray(H, float)
    T0 = len(H)
    if pad:                                  # the market stays at its last size long enough for goodwill to settle
        H = np.r_[H, np.full(pad, H[-1])]
    T = len(H)
    th, al, b, de, psi = p.theta, p.alpha, p.beta, p.delta, p.psi
    e = p.eps()
    g = np.r_[H[1:] / H[:-1] - 1, 0.0]
    carry = 1 + p.omega * g
    dilute = carry / (1 + g)
    d = np.empty(T + 1)
    d[0] = d0
    for t in range(T):
        d[t + 1] = dilute[t] * ((1 - de) * d[t] + psi)
    x = d[:T] / (1 + d[:T])
    ss = steady_state(p)
    lt = np.empty(T + 1)
    if end is None:          # after T the industry converges to its steady state from d_T; approximate by the steady state
        lt[T] = ss["margin"] * (1 - p.x) / (1 - b * (1 - de))
    else:
        lt[T] = end
    L, nu = np.empty(T), np.empty(T)
    for t in range(T - 1, -1, -1):
        nu[t] = b * psi * carry[t] * lt[t + 1]
        L[t] = (1 - e * nu[t]) / th
        lt[t] = L[t] * (1 - x[t]) + b * (1 - de) * carry[t] * lt[t + 1]
    ms = al * nu
    k = T0 if pad else T
    return dict(H=H[:k], growth=g[:k], x=x[:k], d=d[:k], markup=1 / (1 - L[:k]), margin=L[:k], marketing_to_sales=ms[:k],
                profit_to_sales=(L - ms)[:k], sales=H[:k].copy(), profit_vs_standard=(L - ms)[:k] * th, lam=lt[:k + 1], nu=nu[:k],
                carry=carry[:k], dilute=dilute[:k], ok=True, full=dict(H=H, x=x, markup=1 / (1 - L), lam=lt, carry=carry, dilute=dilute))


def birth_path(p: Params, T: int = 2000) -> dict:
    """An industry born without goodwill in a market of constant size."""
    return industry_path(p, np.ones(T))


# ---------------------------------------------------------------------------------------------------------------------
# One firm, too small to move its industry
# ---------------------------------------------------------------------------------------------------------------------
def _margin(p: Params, V, d, pbar, start=None):
    """Price-cost margin from the price condition (1 + D) - L (theta + eta D) = eps V, D = d r^(theta - eta), r = p/pbar.
    Newton steps from `start` (the margin of the last iteration), bisection if they fail."""
    th, et, e = p.theta, p.et, p.eps()
    if p.eta is None or abs(et - th) < 1e-14:
        return (1 - e * V / (1 + d)) / th
    k = th - et
    def f(L):
        D = d * (1 / ((1 - L) * pbar)) ** k
        return (1 + D) - L * (th + et * D) - e * V
    def fp(L):
        D = d * (1 / ((1 - L) * pbar)) ** k
        dD = D * k / (1 - L)
        return dD - (th + et * D) - L * et * dD
    if start is not None and np.isfinite(start):
        L = start
        for _ in range(30):
            step = f(L) / fp(L)
            L_new = L - step
            if not (-20 < L_new < 0.999):
                break
            if abs(L_new - L) < 1e-15:
                return L_new
            L = L_new
        if abs(f(L)) < 1e-12 and fp(L) < 0:
            return L
    lo, hi = -20.0, 0.999
    if not (f(lo) > 0 > f(hi)):
        return np.nan
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
        if hi - lo < 1e-15:
            break
    return 0.5 * (lo + hi)


def firm_path(p: Params, ind: dict = None, T: int = 600, rho: float = 1.0, d0: float = 0.0, tol: float = 1e-12,
              maxit: int = 5000, check: bool = False) -> dict:
    """One firm of effectiveness rho (relative to the others) and initial goodwill d0, too small to move its industry, on
    the path `ind` of an industry of otherwise identical firms (industry_path), or, if ind is None, in an industry at its
    steady state (the entrant of the life cycle, T periods). Marginal cost 1 everywhere.

    Per period, with r = p/pbar its price relative to the industry's and lt' its value of a unit of goodwill per buyer:
        G   = rho^(1/(1-alpha)) (lt'/ltbar')^(alpha/(1-alpha))        efficiency relative to the industry
        V   = beta psi c G lt' / (1 - xbar)                          goodwill won per dollar of normal brand-free spending
        L   = (1 - eps V/(1 + d))/theta                              price condition (eta = theta)
        m/(py) = alpha V (1 - x),  x = d/(1 + d)
        d'  = a ((1 - delta) d + psi G r^(1-theta))
        lt  = L r^(1-eta) (1 - xbar) + beta (1 - delta) c lt'
    Sales are relative to those of an industry firm: (1 - xbar)(r^(1-theta) + d r^(1-eta))."""
    th, al, b, de, psi, et = p.theta, p.alpha, p.beta, p.delta, p.psi, p.et
    if ind is None:
        ss = steady_state(p)
        pbar = np.full(T, ss["markup"])
        xbar = np.full(T, p.x)
        ltbar = np.full(T + 1, ss["margin"] * (1 - p.x) / (1 - b * (1 - de)))
        carry = np.ones(T)
        dilute = np.ones(T)
    else:
        src = ind.get("full", ind)
        T = len(src["H"])
        pbar, xbar, ltbar = np.asarray(src["markup"], float), np.asarray(src["x"], float), np.asarray(src["lam"], float)
        carry, dilute = np.asarray(src["carry"], float), np.asarray(src["dilute"], float)
    scale = rho ** (1 / (1 - al))
    lt = ltbar.copy()
    ok = False
    L = np.full(T, np.nan)
    for it in range(maxit):
        d = d0
        Lprev = L
        L = np.empty(T); r = np.empty(T); G = np.empty(T); V = np.empty(T); dd = np.empty(T)
        for t in range(T):
            G[t] = scale * (lt[t + 1] / ltbar[t + 1]) ** (al / (1 - al))
            V[t] = b * psi * carry[t] * G[t] * lt[t + 1] / (1 - xbar[t])
            L[t] = _margin(p, V[t], d, pbar[t], Lprev[t])
            r[t] = 1 / ((1 - L[t]) * pbar[t])
            dd[t] = d
            d = dilute[t] * ((1 - de) * d + psi * G[t] * r[t] ** (1 - th))
        new = np.empty(T + 1)
        # after the last period the firm keeps its last relative position (T long enough for it to have converged)
        new[T] = L[-1] * r[-1] ** (1 - et) * (1 - xbar[-1]) / (1 - b * (1 - de))
        for t in range(T - 1, -1, -1):
            new[t] = L[t] * r[t] ** (1 - et) * (1 - xbar[t]) + b * (1 - de) * carry[t] * new[t + 1]
        err = np.max(np.abs(new[1:] - lt[1:]) / np.abs(new[1:]))
        lt = 0.5 * lt + 0.5 * new
        if err < tol:
            ok = True
            break
    D = dd * r ** (th - et)
    x = D / (1 + D)
    ms = al * V * (1 - x)
    out = dict(ok=ok, iterations=it + 1, price=1 / (1 - L), r=r, margin=L, x=x, d=dd, G=G, V=V, marketing_to_sales=ms,
               profit_to_sales=L - ms, relative_sales=(1 - xbar) * (r ** (1 - th) + dd * r ** (1 - et)), T=T, lam=lt)
    if ind is not None and "full" in ind:    # back to the length of the industry path
        k = len(ind["H"])
        for key in ("price", "r", "margin", "x", "d", "G", "V", "marketing_to_sales", "profit_to_sales", "relative_sales"):
            out[key] = out[key][:k]
        out["T"] = k
    if ind is None:
        ss = steady_state(p)
        out["incumbent"] = dict(price=ss["markup"], margin=ss["margin"], marketing_to_sales=ss["marketing_to_sales"],
                                profit_to_sales=ss["profit_to_sales"], x=p.x)
    if check:
        out.update(global_check(p, out, pbar, xbar))
    return out


def one_period_objective(p: Params, r, d, V, pbar, xbar):
    """Objective of a small firm in one period, per buyer, at the relative price r, with its marketing chosen optimally
    given the price and the value of goodwill next period: static profit plus the net value of the contest."""
    th, al, et = p.theta, p.alpha, p.et
    r = np.asarray(r, float)
    return (r * pbar - 1) * (1 - xbar) * (r ** (-th) + d * r ** (-et)) / pbar + (1 - al) * V * (1 - xbar) * r ** (1 - th)


def global_check(p: Params, path: dict, pbar, xbar, periods=None) -> dict:
    """Is the chosen price the best among all prices from 1% of marginal cost to 50 times it? (one-period deviation,
    marketing re-chosen, value of goodwill next period held)"""
    T = len(path["r"])
    periods = (0, 1, 2, 4, 8, 20, 40, T // 4, T // 2, T - 1) if periods is None else periods
    worst = 0.0
    for t in periods:
        grid_p = np.exp(np.linspace(np.log(0.01), np.log(50.0), 20001))
        rr = grid_p / pbar[t]
        v = one_period_objective(p, rr, path["d"][t], path["V"][t], pbar[t], xbar[t])
        v0 = one_period_objective(p, path["r"][t], path["d"][t], path["V"][t], pbar[t], xbar[t])
        worst = max(worst, float((v.max() - v0) / abs(v0)))
    return dict(global_max=bool(worst < 1e-7), gain_from_other_price=worst)


# ---------------------------------------------------------------------------------------------------------------------
# Steady state with firms that differ in the effectiveness of their marketing (many firms of each type)
# ---------------------------------------------------------------------------------------------------------------------
def steady_state_types(p: Params, rho, weight=None, tol: float = 1e-13, maxit: int = 20000, damp: float = 0.5) -> dict:
    """Types i with effectiveness rho_i and normal shares sbar_i (weight; equal by default, or proportional to
    A_i^(theta-1) with different costs). Many firms of each type. Fixed point in Gt_i = q_i / sbar_i:
        x_i = (psi/delta) Gt_i / (1 + (psi/delta) Gt_i),  L_i = 1/(theta + kappa eps x_i),  mu_i = 1/(1 - L_i)
        s_i / sbar_i = (mu_i / muhat)^(1 - theta),  muhat^(1-theta) = sum_j sbar_j mu_j^(1-theta)
        g_i/gbar = C rho_i^(1/(1-alpha)) (L_i s_i/sbar_i)^(alpha/(1-alpha)),  sum_j s_j g_j/gbar = 1
        Gt_i = (g_i/gbar)(s_i/sbar_i)."""
    rho = np.asarray(rho, float)
    w = np.ones_like(rho) / len(rho) if weight is None else np.asarray(weight, float) / np.sum(weight)
    th, al, ka, e = p.theta, p.alpha, p.kappa, p.eps()
    k = p.psi / p.delta
    Gt = np.ones_like(rho)
    ok = False
    for it in range(maxit):
        d = k * Gt
        x = d / (1 + d)
        L = 1 / (th + ka * e * x)
        mu = 1 / (1 - L)
        muhat = np.sum(w * mu ** (1 - th)) ** (1 / (1 - th))
        rel = (mu / muhat) ** (1 - th)
        s = w * rel
        z = rho ** (1 / (1 - al)) * (L * rel) ** (al / (1 - al))
        gg = z / np.sum(s * z)
        new = gg * rel
        err = np.max(np.abs(new / Gt - 1))
        Gt = Gt * (new / Gt) ** damp
        if err < tol:
            ok = True
            break
    d = k * Gt
    x = d / (1 + d)
    L = 1 / (th + ka * e * x)
    mu = 1 / (1 - L)
    muhat = np.sum(w * mu ** (1 - th)) ** (1 / (1 - th))
    rel = (mu / muhat) ** (1 - th)
    sales = w * rel * (1 + d)                       # spending on each type, relative units
    ms = p.alpha * ka * x * L
    return dict(ok=ok, iterations=it + 1, x=x, d=d, margin=L, markup=mu, marketing_to_sales=ms, profit_to_sales=L - ms,
                share=sales / sales.sum(), brand_free_share=w * rel, Gt=Gt)
