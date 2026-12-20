"""Figures for the corrected simulation (the paper's Figures 4.1-4.5) and
for the notebook's diagnostics. Static figures for print: colour plus line
style, so they stay readable in black and white and for colour-blind readers."""
from __future__ import annotations

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter

# Validated categorical palette (dataviz reference slots 1-3, light surface)
BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
GREY, INK = "#8c8c8c", "#191919"

STYLE = {
    "figure.dpi": 110,
    "savefig.dpi": 200,
    "font.size": 10,
    "axes.titlesize": 11,
    "axes.labelsize": 10,
    "axes.edgecolor": "#b0b0b0",
    "axes.linewidth": 0.8,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#e6e6e6",
    "grid.linewidth": 0.6,
    "legend.frameon": False,
    "lines.linewidth": 2.0,
    "xtick.color": "#555555",
    "ytick.color": "#555555",
}
plt.rcParams.update(STYLE)

LINE_A = dict(color=BLUE, lw=2.0, ls="-")
LINE_B = dict(color=ORANGE, lw=2.0, ls="-.")
LINE_C = dict(color=AQUA, lw=2.0, ls=":")
LINE_BASE = dict(color=GREY, lw=1.2, ls="--")
DOT = dict(marker="o", ms=6, color=INK, ls="none", zorder=5)


def _dot(ax, x, y, idx):
    if idx is not None:
        ax.plot([x[idx]], [y[idx]], **DOT)


def fig_markups(ss, base, path=None):
    """Paper Figure 4.1: goodwill ratio and markups against productivity."""
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    A, i0 = ss.A, ss.first_marketer
    ax[0].plot(A, ss.ratio, label="with marketing", **LINE_A)
    ax[0].plot(A, np.zeros_like(A), label="baseline (Dixit-Stiglitz)", **LINE_BASE)
    _dot(ax[0], A, ss.ratio, i0)
    ax[0].set(xlabel="productivity, $A(i)$", ylabel="goodwill ratio, $d(i)/y(i)$",
              title="a. Goodwill ratio")
    ax[1].plot(A, ss.mu, label="with marketing", **LINE_A)
    ax[1].plot(A, base["mu"], label="baseline (Dixit-Stiglitz)", **LINE_BASE)
    _dot(ax[1], A, ss.mu, i0)
    ax[1].set(xlabel="productivity, $A(i)$", ylabel=r"markup, $\mu(i)$",
              title="b. Markups")
    ax[0].legend(loc="upper left")
    fig.tight_layout()
    if path:
        fig.savefig(path, bbox_inches="tight")
    return fig


def fig_profits(ss, base, path=None):
    """Paper Figure 4.2: profits and market shares against productivity."""
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    A, i0 = ss.A, ss.first_marketer
    ax[0].plot(A, ss.profit, label="with marketing", **LINE_A)
    ax[0].plot(A, base["profit"], label="baseline (Dixit-Stiglitz)", **LINE_BASE)
    _dot(ax[0], A, ss.profit, i0)
    ax[0].set(xlabel="productivity, $A(i)$", ylabel=r"profit, $\pi(i)$", title="a. Profits")
    ax[0].legend(loc="upper left")
    N = len(A)
    ax[1].plot(A, 100 * ss.s, label="with marketing", **LINE_A)
    ax[1].plot(A, 100 * base["s"], label="baseline (Dixit-Stiglitz)", **LINE_BASE)
    ax[1].plot(A, np.full(N, 100 / N), label="symmetric firms, $1/N$", **LINE_C)
    _dot(ax[1], A, 100 * ss.s, i0)
    ax[1].set(xlabel="productivity, $A(i)$", ylabel=r"market share, $s(i)$, %",
              title="b. Market shares")
    ax[1].legend(loc="upper left")
    fig.tight_layout()
    if path:
        fig.savefig(path, bbox_inches="tight")
    return fig


def fig_compare(ss1, ss2, labels=("industry 1", "industry 2"), path=None, theta=6.0):
    """Paper Figures 4.3 and 4.4: six panels comparing two industries, firms
    sorted by productivity."""
    fig, ax = plt.subplots(2, 3, figsize=(13, 7))
    ax = ax.ravel()
    i = np.arange(len(ss1.A))
    panels = [
        (lambda s: s.A, "$A(i)$", "a. Productivity"),
        (lambda s: s.g, "$g(i)$", "b. Contest return per unit of marketing"),
        (lambda s: s.ratio, "$d(i)/y(i)$", "c. Goodwill ratio"),
        (lambda s: s.mu, r"$\mu(i)$", "d. Markups"),
        (lambda s: s.profit, r"$\pi(i)$", "e. Profits"),
        (lambda s: 100 * s.s, "$s(i)$, %", "f. Market shares"),
    ]
    for k, (f, yl, t) in enumerate(panels):
        a = ax[k]
        y1, y2 = f(ss1), f(ss2)
        a.plot(i, y1, label=labels[0], **LINE_A)
        a.plot(i, y2, label=labels[1], **LINE_B)
        if k == 1 or k == 2:
            a.axhline(0, **LINE_BASE)
        if k == 3:
            a.axhline(theta / (theta - 1), **LINE_BASE)
        _dot(a, i, y1, ss1.first_marketer)
        _dot(a, i, y2, ss2.first_marketer)
        a.set(ylabel=yl, title=t)
        if k >= 3:
            a.set_xlabel("firm $i$, sorted by productivity")
    ax[0].legend(loc="upper left")
    ax[5].yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    fig.tight_layout()
    if path:
        fig.savefig(path, bbox_inches="tight")
    return fig


def fig_theta_delta(ss, ss_delta, ss_theta, path=None):
    """Paper Figure 4.5: markups for a higher goodwill depreciation and for a
    lower elasticity of substitution."""
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    i = np.arange(len(ss.A))
    th0, th1 = ss.params.theta, ss_theta.params.theta
    ax[0].plot(i, ss.mu, label=rf"$\delta$ = {ss.params.delta:g}", **LINE_A)
    ax[0].plot(i, ss_delta.mu, label=rf"$\delta$ = {ss_delta.params.delta:g}", **LINE_B)
    ax[0].axhline(th0 / (th0 - 1), **LINE_BASE)
    _dot(ax[0], i, ss.mu, ss.first_marketer)
    _dot(ax[0], i, ss_delta.mu, ss_delta.first_marketer)
    ax[0].set(xlabel="firm $i$, sorted by productivity", ylabel=r"markup, $\mu(i)$",
              title="a. Goodwill depreciation")
    ax[0].legend(loc="upper left")
    ax[1].plot(i, ss.mu, label=rf"$\theta$ = {th0:g}", **LINE_A)
    ax[1].plot(i, ss_theta.mu, label=rf"$\theta$ = {th1:g}", **LINE_B)
    ax[1].axhline(th0 / (th0 - 1), color=BLUE, lw=0.9, ls="--")
    ax[1].axhline(th1 / (th1 - 1), color=ORANGE, lw=0.9, ls="--")
    _dot(ax[1], i, ss.mu, ss.first_marketer)
    _dot(ax[1], i, ss_theta.mu, ss_theta.first_marketer)
    ax[1].set(xlabel="firm $i$, sorted by productivity", ylabel=r"markup, $\mu(i)$",
              title="b. Elasticity of substitution")
    ax[1].legend(loc="upper left")
    fig.tight_layout()
    if path:
        fig.savefig(path, bbox_inches="tight")
    return fig


# ----------------------------------------------------------------------
# Figures 4.1-4.5 of the paper (model with shoppers and brand buyers)
# ----------------------------------------------------------------------
def ds_benchmark(A, theta):
    """Standard Dixit-Stiglitz industry (no brand buyers): markup, share of sales, profit
    as a share of industry sales."""
    r = np.asarray(A, float) ** (theta - 1)
    r = r / r.sum()
    return dict(mu=np.full_like(r, theta / (theta - 1)), r=r, profit=r / theta)


def figh_markups(ss, path=None):
    """Figure 4.1: share of brand buyers in a firm's sales, and markups, against productivity."""
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    th = ss.params.theta
    ax[0].plot(ss.A, ss.w, label="with marketing", **LINE_A)
    ax[0].plot(ss.A, np.zeros_like(ss.A), label="baseline (Dixit-Stiglitz)", **LINE_BASE)
    ax[0].set(xlabel="productivity, $A(i)$", ylabel="share of brand buyers in sales, $w(i)$",
              title="a. Reliance on brand buyers")
    ax[0].legend(loc="center right")
    ax[1].plot(ss.A, ss.mu, label="with marketing", **LINE_A)
    ax[1].plot(ss.A, np.full_like(ss.A, th / (th - 1)), label="baseline (Dixit-Stiglitz)", **LINE_BASE)
    ax[1].set(xlabel="productivity, $A(i)$", ylabel=r"markup, $\mu(i)$", title="b. Markups")
    ax[1].legend(loc="center right")
    fig.tight_layout()
    if path:
        fig.savefig(path, bbox_inches="tight")
    return fig


def figh_profits(ss, path=None):
    """Figure 4.2: profits and shares of industry sales against productivity."""
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ds = ds_benchmark(ss.A, ss.params.theta)
    N = len(ss.A)
    ax[0].plot(ss.A, 100 * (ss.L * ss.r - ss.m), label="with marketing", **LINE_A)
    ax[0].plot(ss.A, 100 * ds["profit"], label="baseline (Dixit-Stiglitz)", **LINE_BASE)
    ax[0].set(xlabel="productivity, $A(i)$", ylabel=r"profit, $\pi(i)$, % of industry sales", title="a. Profits")
    ax[0].legend(loc="upper left")
    ax[1].plot(ss.A, 100 * ss.r, label="with marketing", **LINE_A)
    ax[1].plot(ss.A, 100 * ds["r"], label="baseline (Dixit-Stiglitz)", **LINE_BASE)
    ax[1].plot(ss.A, np.full(N, 100 / N), label="symmetric firms, $1/N$", **LINE_C)
    ax[1].set(xlabel="productivity, $A(i)$", ylabel="share of industry sales, %", title="b. Market shares")
    ax[1].legend(loc="upper left")
    fig.tight_layout()
    if path:
        fig.savefig(path, bbox_inches="tight")
    return fig


def figh_compare(ss1, ss2, labels=("industry 1", "industry 2"), path=None):
    """Figures 4.3 and 4.4: six panels comparing two industries, firms sorted by productivity."""
    fig, ax = plt.subplots(2, 3, figsize=(13, 7))
    ax = ax.ravel()
    i = np.arange(len(ss1.A))
    th = ss1.params.theta
    panels = [
        (lambda s: s.A, "$A(i)$", "a. Productivity"),
        (lambda s: 100 * s.marketing_to_sales, "$m(i)/p(i)y(i)$, %", "b. Marketing relative to sales"),
        (lambda s: s.w, "$w(i)$", "c. Share of brand buyers in sales"),
        (lambda s: s.mu, r"$\mu(i)$", "d. Markups"),
        (lambda s: 100 * (s.L * s.r - s.m), r"$\pi(i)$, % of industry sales", "e. Profits"),
        (lambda s: 100 * s.r, "share of industry sales, %", "f. Market shares"),
    ]
    for k, (f, yl, t) in enumerate(panels):
        a = ax[k]
        a.plot(i, f(ss1), label=labels[0], **LINE_A)
        a.plot(i, f(ss2), label=labels[1], **LINE_B)
        if k == 3:
            a.axhline(th / (th - 1), **LINE_BASE)
        a.set(ylabel=yl, title=t)
        if k >= 3:
            a.set_xlabel("firm $i$, sorted by productivity")
    ax[0].legend(loc="upper left")
    ax[5].yaxis.set_major_formatter(FormatStrFormatter("%.2f"))
    fig.tight_layout()
    if path:
        fig.savefig(path, bbox_inches="tight")
    return fig


def figh_lam_theta(ss, ss_lam, ss_theta, path=None):
    """Figure 4.5: markups with fewer brand buyers and with a lower elasticity of substitution."""
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    i = np.arange(len(ss.A))
    th0, th1 = ss.params.theta, ss_theta.params.theta
    ax[0].plot(i, ss.mu, label=rf"$\Lambda$ = {ss.params.lam:g}", **LINE_A)
    ax[0].plot(i, ss_lam.mu, label=rf"$\Lambda$ = {ss_lam.params.lam:g}", **LINE_B)
    ax[0].axhline(th0 / (th0 - 1), **LINE_BASE)
    ax[0].set(xlabel="firm $i$, sorted by productivity", ylabel=r"markup, $\mu(i)$", title="a. Weight of brand buyers")
    ax[0].legend(loc="upper left")
    ax[1].plot(i, ss.mu, label=rf"$\theta$ = {th0:g}", **LINE_A)
    ax[1].plot(i, ss_theta.mu, label=rf"$\theta$ = {th1:g}", **LINE_B)
    ax[1].axhline(th0 / (th0 - 1), color=BLUE, lw=0.9, ls="--")
    ax[1].axhline(th1 / (th1 - 1), color=ORANGE, lw=0.9, ls="--")
    ax[1].set(xlabel="firm $i$, sorted by productivity", ylabel=r"markup, $\mu(i)$", title="b. Elasticity of substitution")
    ax[1].legend(loc="center right")
    fig.tight_layout()
    if path:
        fig.savefig(path, bbox_inches="tight")
    return fig


# ----------------------------------------------------------------------
# The model of the paper: Stone-Geary demand, goodwill built from purchases (jmp_sg.py)
# ----------------------------------------------------------------------
def _save(fig, path):
    fig.tight_layout()
    if path:
        fig.savefig(path, bbox_inches="tight")
    return fig


def figsg_lifecycle(path, path_static=None, file=None, quarters=24):
    """Figure 4.1: an industry from its birth. Goodwill ratio, markup, marketing and profit over sales."""
    th = path.params.theta
    t = np.arange(quarters + 1)
    fig, ax = plt.subplots(2, 2, figsize=(11, 7.4))
    panels = [("goodwill_ratio", "goodwill ratio, $d/y$", "a. Goodwill ratio", 0.0),
              ("markup", r"markup, $\mu$", "b. Markup", th / (th - 1)),
              ("marketing_to_sales", "marketing over sales", "c. Marketing", 0.0),
              ("profit_to_sales", "profit over sales", "d. Profit after marketing", 1 / th)]
    ind = path.industry()
    alt = path_static.industry() if path_static is not None else None
    for a, (key, ylabel, title, base) in zip(ax.ravel(), panels):
        a.plot(t, ind[key][:quarters + 1], label="with goodwill", **LINE_A)
        if alt is not None:
            a.plot(t, alt[key][:quarters + 1], label="if prices ignored the goodwill that sales create", **LINE_B)
        a.plot(t, np.full(len(t), base), label="standard model (Dixit-Stiglitz)", **LINE_BASE)
        a.set(xlabel="quarters since the industry was born", ylabel=ylabel, title=title)
    ax[0, 0].legend(loc="center right")
    return _save(fig, file)


def figsg_profits(path, file=None, quarters=32):
    """Figure 4.2: industry profit relative to the standard model, by quarter and accumulated."""
    p = path.params
    t = np.arange(quarters + 1)
    cost = path.sales / path.mu
    profit = (path.sales - cost - path.m).sum(1)
    standard = path.H / p.theta
    rel = profit / standard
    gap = np.cumsum(p.beta ** np.arange(len(profit)) * (profit - standard) / standard[0])
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].plot(t, rel[:quarters + 1], label="with goodwill", **LINE_A)
    ax[0].plot(t, np.ones(len(t)), label="standard model (Dixit-Stiglitz)", **LINE_BASE)
    ax[0].set(xlabel="quarters since the industry was born", ylabel="profit, standard model = 1", title="a. Profit in each quarter")
    ax[0].legend(loc="lower right")
    ax[1].plot(t, gap[:quarters + 1], **LINE_A)
    ax[1].plot(t, np.zeros(len(t)), **LINE_BASE)
    even = int(np.argmax(gap > 0)) if np.any(gap > 0) else None
    if even is not None and even <= quarters:
        ax[1].plot([even], [gap[even]], **DOT)
        ax[1].annotate(f"losses recovered\nafter {even} quarters", (even, gap[even]), xytext=(even + 2, gap[:quarters + 1].min() * 0.55),
                       fontsize=9, color=INK)
    ax[1].set(xlabel="quarters since the industry was born", ylabel="quarters of standard-model profit",
              title="b. Discounted profit accumulated, less the standard model's")
    return _save(fig, file)


def figsg_growth(path, path_durable, file=None, years=25):
    """Figure 4.3: an industry whose market grows along an S-curve, for two durabilities of goodwill."""
    th = path.params.theta
    n = min(4 * years, len(path.H))
    t = np.arange(n) / 4
    fig, ax = plt.subplots(2, 2, figsize=(11, 7.4))
    ax[0, 0].plot(t, path.H[:n], **LINE_A)
    ax[0, 0].set(xlabel="years since the industry was born", ylabel="market size, final size = 1", title="a. Market size")
    labels = (rf"$\delta={path.params.delta:g}$, $\psi={path.params.psi:g}$",
              rf"more durable goodwill: $\delta={path_durable.params.delta:g}$, $\psi={path_durable.params.psi:g}$")
    for a, key, ylabel, title, base in [(ax[0, 1], "goodwill_ratio", "goodwill ratio, $d/y$", "b. Goodwill ratio", None),
                                        (ax[1, 0], "markup", r"markup, $\mu$", "c. Markup", th / (th - 1)),
                                        (ax[1, 1], "marketing_to_sales", "marketing over sales", "d. Marketing", None)]:
        a.plot(t, path.industry()[key][:n], label=labels[0], **LINE_A)
        a.plot(t, path_durable.industry()[key][:n], label=labels[1], **LINE_B)
        if base is not None:
            a.plot(t, np.full(n, base), label="standard model (Dixit-Stiglitz)", **LINE_BASE)
        a.set(xlabel="years since the industry was born", ylabel=ylabel, title=title)
    ax[1, 1].set_ylim(0, None)
    ax[1, 0].legend(loc="lower right")
    return _save(fig, file)


def figsg_firms(ss_equal, ss_skill, file=None, label_skill="marketing more effective at productive firms"):
    """Figure 4.4: markups and marketing over sales against productivity."""
    th = ss_equal.params.theta
    A = ss_equal.A
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    ax[0].plot(A, ss_equal.mu, label="marketing equally effective at all firms", **LINE_A)
    ax[0].plot(A, ss_skill.mu, label=label_skill, **LINE_B)
    ax[0].plot(A, np.full_like(A, th / (th - 1)), label="standard model (Dixit-Stiglitz)", **LINE_BASE)
    ax[0].set(xlabel="productivity, $A(i)$", ylabel=r"markup, $\mu(i)$", title="a. Markups")
    ax[0].legend(loc="center right")
    ax[1].plot(A, ss_equal.marketing_to_sales, label="marketing equally effective at all firms", **LINE_A)
    ax[1].plot(A, ss_skill.marketing_to_sales, label=label_skill, **LINE_B)
    ax[1].set(xlabel="productivity, $A(i)$", ylabel="marketing over sales", title="b. Marketing", ylim=(0, None))
    ax[1].yaxis.set_major_formatter(FormatStrFormatter("%.3f"))
    return _save(fig, file)


def figsg_theta_delta(path, path_delta, path_theta, file=None, quarters=24):
    """Figure 4.5: markups over the life of an industry with faster depreciation of goodwill and
    with a lower elasticity of substitution."""
    t = np.arange(quarters + 1)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for a, other, name, title in [(ax[0], path_delta, rf"$\delta={path_delta.params.delta:g}$", "a. Depreciation of goodwill"),
                                  (ax[1], path_theta, rf"$\theta={path_theta.params.theta:g}$", "b. Elasticity of substitution")]:
        base = rf"$\delta={path.params.delta:g}$, $\theta={path.params.theta:g}$"
        a.plot(t, path.industry()["markup"][:quarters + 1], label=base, **LINE_A)
        a.plot(t, other.industry()["markup"][:quarters + 1], label=name, **LINE_B)
        for q, col in ((path, BLUE), (other, ORANGE)):
            th = q.params.theta
            a.plot(t, np.full(len(t), th / (th - 1)), color=col, lw=1.0, ls="--", alpha=0.7)
        a.set(xlabel="quarters since the industry was born", ylabel=r"markup, $\mu$", title=title)
        a.legend(loc="lower right")
    return _save(fig, file)


# ----------------------------------------------------------------------
# Evidence on the life cycle (jmp_data.py)
# ----------------------------------------------------------------------
def fig_age_gaps(tab, file=None, what="difference from mature firms"):
    """Figure 5.2: young firms against mature firms of the same industry and year, by years since
    the first filing. `tab` has a row per age group and, per outcome, the columns mean and se."""
    panels = [("adv_s", "advertising over sales", "a. Advertising"), ("sell_s", "selling expenses over sales", "b. Selling expenses"),
              ("gm", "gross margin", "c. Gross margin"), ("oi_s", "operating margin", "d. Operating margin")]
    fig, ax = plt.subplots(2, 2, figsize=(11, 7.0))
    x = np.arange(len(tab))
    for a, (key, ylabel, title) in zip(ax.ravel(), panels):
        m, s = tab[(key, "mean")].values, tab[(key, "se")].values
        a.errorbar(x, m, yerr=2 * s, color=BLUE, marker="o", ms=5, lw=1.5, capsize=3)
        a.plot(x, np.zeros(len(x)), **LINE_BASE)
        a.set_xticks(x)
        a.set_xticklabels(tab.index, fontsize=8.5)
        a.set(xlabel="years since the first filing", ylabel=ylabel + ",\n" + what, title=title)
    return _save(fig, file)


def fig_cases(series: dict, file=None):
    """Figure 5.3: gross margin and selling, general and administrative expenses over sales."""
    fig, ax = plt.subplots(1, len(series), figsize=(11, 3.9), sharey=True)
    for a, (name, g) in zip(ax, series.items()):
        a.plot(g.year, g.gm, label="gross margin", **LINE_A)
        a.plot(g.year, g.sga_s, label="SG&A over sales", **LINE_B)
        a.set(xlabel="fiscal year", title=name)
        a.set_xticks([2010, 2015, 2020, 2024])
        a.set_ylim(0, 0.8)
    ax[0].set_ylabel("share of sales")
    ax[0].legend(loc="upper right")
    return _save(fig, file)


# ----------------------------------------------------------------------
# The birth of an industry in a growing market (jmp_sg.industry_path) and four industries
# ----------------------------------------------------------------------
LINE_D = dict(color=INK, lw=1.6, ls=(0, (5, 1.5)))


def figsg_birth(take_over, no_take_over, file=None, years=25, theta=6.0):
    """Figure 6.1: an industry from its birth in a market that grows along an S-curve. New buyers
    take over the goodwill of the buyers before them, or arrive without goodwill."""
    n = 4 * years
    t = np.arange(n) / 4
    fig, ax = plt.subplots(2, 2, figsize=(11, 7.4))
    H = take_over["H"]
    ax[0, 0].plot(t, H[:n], **LINE_A)
    ax[0, 0].set(xlabel="years since the industry was born", ylabel="number of buyers, final number = 1", title="a. Size of the market")
    twin = ax[0, 0].twinx()
    twin.plot(t, (1 + take_over["growth"][:n]) ** 4 - 1, color=GREY, lw=1.2, ls=":")
    twin.set_ylabel("growth per year (dotted)", color="#555555")
    twin.grid(False)
    twin.spines["right"].set_visible(True)
    twin.set_ylim(0, None)
    labels = ("new buyers take over the habits of earlier buyers", "new buyers arrive without goodwill")
    for a, key, ylabel, title, base in [(ax[0, 1], "markup", "price over marginal cost", "b. Price", theta / (theta - 1)),
                                        (ax[1, 0], "marketing_to_sales", "marketing over sales", "c. Marketing", None),
                                        (ax[1, 1], "profit_to_sales", "profit over sales", "d. Profit after marketing", 1 / theta)]:
        a.plot(t, take_over[key][:n], label=labels[0], **LINE_A)
        a.plot(t, no_take_over[key][:n], label=labels[1], **LINE_B)
        if base is not None:
            a.plot(t, np.full(n, base), label="Dixit-Stiglitz", **LINE_BASE)
        a.set(xlabel="years since the industry was born", ylabel=ylabel, title=title)
    ax[0, 1].axhline(1.0, color=INK, lw=0.8)
    ax[0, 1].annotate("marginal cost", (years * 0.62, 1.0), xytext=(0, -11), textcoords="offset points", fontsize=8.5, color=INK)
    ax[1, 1].axhline(0.0, color=INK, lw=0.8)
    ax[0, 1].legend(loc="center right")
    return _save(fig, file)


def figsg_threshold(curves, strong, weak, file=None):
    """Figure 6.2: (a) profit over sales against the growth of the market, from the closed form;
    `curves` is a list of (label, growth per year, profit over sales, threshold per year).
    (b) two firms of the same industry that differ in the effectiveness of their marketing;
    `strong` and `weak` are (years, price over cost)."""
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for (label, g, prof, thr), style in zip(curves, (LINE_A, LINE_B, LINE_C)):
        ax[0].plot(g, prof, label=label, **style)
        ax[0].plot([thr], [0.0], marker="o", ms=5, color=style["color"], ls="none")
    ax[0].axhline(0.0, color=INK, lw=0.8)
    ax[0].axhline(1 / 6, **LINE_BASE)
    ax[0].annotate("Dixit-Stiglitz", (0.0, 1 / 6), xytext=(2, 4), textcoords="offset points", fontsize=8.5, color="#555555")
    ax[0].set(xlabel="growth of the number of buyers per year", ylabel="profit over sales", title="a. Profit and the growth of the market", ylim=(-0.25, 0.22))
    ax[0].legend(loc="lower left")
    ax[1].plot(strong[0], strong[1], label="more effective marketing", **LINE_A)
    ax[1].plot(weak[0], weak[1], label="less effective marketing", **LINE_B)
    ax[1].axhline(1.0, color=INK, lw=0.8)
    ax[1].axhline(6 / 5, **LINE_BASE)
    ax[1].set(xlabel="years since the industry was born", ylabel="price over marginal cost", title="b. Two firms of the same industry")
    ax[1].legend(loc="lower right")
    return _save(fig, file)


def fig_industries(d, firms: dict, file=None):
    """Figure 6.3: operating margin (top) and gross margin (bottom) of the main firms of four
    industries. `firms` maps each industry to the list of firms drawn."""
    styles = (LINE_A, LINE_B, LINE_C, LINE_D)
    fig, ax = plt.subplots(2, len(firms), figsize=(13, 6.6), sharex=True)
    for j, (ind, names) in enumerate(firms.items()):
        for name, st in zip(names, styles):
            g = d[(d.industry == ind) & (d.firm == name) & d.selling_year]
            ax[0, j].plot(g.year, g.oi_s.clip(-1.5, 1), label=name, **st)
            ax[1, j].plot(g.year, g.gm.clip(-0.5, 1), label=name, **st)
        ax[0, j].axhline(0.0, color=INK, lw=0.8)
        ax[1, j].axhline(0.0, color=INK, lw=0.8)
        ax[0, j].set_title(ind)
        ax[0, j].set_ylim(-1.55, 0.75)
        ax[1, j].set_ylim(-0.55, 0.95)
        ax[1, j].set_xlabel("fiscal year")
        ax[1, j].set_xticks([2008, 2012, 2016, 2020, 2024])
        ax[0, j].legend(loc="lower right", fontsize=8)
    ax[0, 0].set_ylabel("operating margin")
    ax[1, 0].set_ylabel("gross margin")
    return _save(fig, file)


def fig_markets(mm, file=None):
    """Figure 6.4: growth of each market (bars), the operating margin of its leading firm (line) and
    the share of its listed firms with an operating loss (dots)."""
    inds = ["Electric cars", "Smartphones", "Computers and chips", "Ride-hailing and delivery"]
    fig, ax = plt.subplots(2, 2, figsize=(11, 7.6))
    ax = ax.ravel()
    for k, (a, ind) in enumerate(zip(ax, inds)):
        g = mm[mm.industry == ind]
        a.bar(g.year, g.growth, color=BLUE, alpha=0.35, width=0.7, label="market growth (log change per year)")
        a.axhline(0.0, color=INK, lw=0.8)
        a.set_xlabel("year")
        a.set_ylim(-0.6, 2.2)
        tw = a.twinx()
        h = g.dropna(subset=["leader_margin"])
        tw.plot(h.year, h.leader_margin.clip(-1, 0.6), color=ORANGE, lw=2, marker="o", ms=3.5)
        a.set_title(f"{ind}\n(line: {h.leader.iloc[0] if len(h) else ''})", fontsize=10)
        tw.axhline(0.0, color=ORANGE, lw=0.6, ls=":")
        tw.set_ylim(-1.05, 0.65)
        tw.grid(False)
        tw.spines["right"].set_visible(True)
        a.set_xlim(2006.5, 2025.5)
        a.set_xticks([2008, 2012, 2016, 2020, 2024])
        if k % 2 == 0:
            a.set_ylabel("market growth", color=BLUE)
        else:
            tw.set_ylabel("operating margin of the leader", color=ORANGE)
    h1, l1 = ax[0].get_legend_handles_labels()
    fig.legend(h1 + [plt.Line2D([], [], color=ORANGE, lw=2, marker="o")], l1 + ["operating margin of the industry's leading firm (right axis)"],
               loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    if file:
        fig.savefig(file, bbox_inches="tight")
    return fig


def fig_demographics(g, markups, file=None, items=("TOTALEXP", "DRUGS", "EDUCATN", "APPAREL", "FOODAWAY"), labels=None):
    """Figure 6.5: (a) growth of demand predicted by the age structure, all spending and four categories;
    (b) the model's markup at the predicted growth of all spending."""
    labels = labels or {}
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    styles = (dict(color=INK, lw=2.4, ls="-"), LINE_A, LINE_B, LINE_C, dict(color=GREY, lw=1.6, ls="--"))
    for k, st in zip(items, styles):
        s = g[g.item == k].set_index("year").pred
        ax[0].plot(s.index, 100 * s.values, label=labels.get(k, k), **st)
    ax[0].axvline(2025, color=GREY, lw=0.8, ls=":")
    ax[0].set(xlabel="year", ylabel="predicted growth of demand, % per year", title="a. Demand growth from the age structure")
    ax[0].legend(loc="upper right", fontsize=8.5)
    for col, st in zip(markups.columns, (LINE_A, LINE_B, LINE_C)):
        ax[1].plot(markups.index, markups[col], label=col, **st)
    ax[1].axhline(1.2, **LINE_BASE)
    ax[1].annotate("Dixit-Stiglitz", (markups.index[0], 1.2), xytext=(2, 4), textcoords="offset points", fontsize=8.5, color="#555555")
    ax[1].set(xlabel="year", ylabel="markup", title="b. The model's markup at that growth", ylim=(1.15, 1.35))
    ax[1].legend(loc="upper right")
    return _save(fig, file)


def fig_betting(s, file=None, months=36):
    """Figure 6.5: online sports betting by months since a state's market opened: promotional credits
    per dollar wagered and the price net of promotions. `s` is jmp_betting.state_panel()."""
    styles = (LINE_A, LINE_B, LINE_C, LINE_D)
    fig, ax = plt.subplots(1, 2, figsize=(11, 4.2))
    for (state, g), st in zip(s.groupby("state"), styles):
        g = g[(g.age <= months) & (g.handle > 2e7)].sort_values("age")
        ax[0].plot(g.age, 100 * g.promo_handle, label=state, **st)
        smooth = g.net_hold.rolling(3, min_periods=1).mean()
        ax[1].plot(g.age, 100 * smooth, label=state, **st)
    ax[1].axhline(0.0, color=INK, lw=0.8)
    ax[0].set(xlabel="months since online betting opened in the state", ylabel="promotions per 100 dollars wagered", title="a. Promotions")
    ax[1].set(xlabel="months since online betting opened in the state", ylabel="revenue less promotions per 100 dollars wagered",
              title="b. Price net of promotions (three-month average)")
    ax[0].legend(loc="upper right")
    return _save(fig, file)


def fig_computers(t, file=None):
    """Figure 6.3: price-cost margin and growth of two industries born around 1958, by five-year period."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, what, title in zip(axes, ("margin", "growth"), ("a. Price-cost margin", "b. Growth of real shipments per year")):
        cols = list(t[what].columns)
        for col, st in zip(cols[:-1], (LINE_A, LINE_B)):
            ax.plot(t.index + 2, t[what][col], label=col, **st)
        ax.plot(t.index + 2, t[what][cols[-1]], label=cols[-1], **LINE_BASE)
        ax.axhline(0.0, color=INK, lw=0.8)
        ax.set(xlabel="five-year period (midpoint)", ylabel="", title=title)
    axes[0].legend(loc="upper left", fontsize=8.5)
    return _save(fig, file)


def fig_ev(sales, paths, file=None, theta=6.0, last=2030):
    """Figure 4.3: (a) yearly growth of world sales of electric cars; (b) the markup and (c) profit over
    sales of an industry born without goodwill in this market, for two depreciation rates of goodwill.
    `paths`: {label: DataFrame indexed by year with columns markup and profit}."""
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))
    g = sales.pct_change().dropna()
    ax[0].bar(g.index, 100 * g.values, color=BLUE, width=0.7)
    ax[0].set(xlabel="year", ylabel="percent", title="a. Growth of world sales of electric cars")
    ax[0].set_ylim(0, 160)
    for y, v in g.items():
        if v > 1.6:
            ax[0].annotate(f"{100 * v:.0f}%", (y, 152), ha="center", fontsize=8, color=INK)
    for (lab, df), st in zip(paths.items(), (LINE_A, LINE_B)):
        df = df.loc[:last]
        ax[1].plot(df.index, df.markup, label=lab, **st)
        ax[2].plot(df.index, df.profit, label=lab, **st)
    df = list(paths.values())[0].loc[:last]
    ax[1].plot(df.index, np.full(len(df), theta / (theta - 1)), label="Dixit-Stiglitz", **LINE_BASE)
    ax[2].plot(df.index, np.full(len(df), 1 / theta), label="Dixit-Stiglitz", **LINE_BASE)
    ax[1].axhline(1.0, color=INK, lw=0.8)
    ax[2].axhline(0.0, color=INK, lw=0.8)
    ax[1].set(xlabel="year", ylabel="price over marginal cost", title="b. Markup in the model")
    ax[2].set(xlabel="year", ylabel="profit over sales", title="c. Profit after marketing in the model")
    ax[1].legend(loc="lower right", fontsize=8.5)
    return _save(fig, file)


def figsg_contest(p, file=None, alphas=None, Ns=None):
    """Figure 4.2: the steady state of an industry against the decisiveness of marketing in the contest,
    alpha (many firms), and against the number of firms N (alpha of p). Closed forms of
    jmp_sg.contest_steady_state."""
    import jmp_sg as sg
    import pandas as pd
    # up to the bound alpha (1 + x) < 1 of Proposition 2, below which the steady state is known to be unique
    x = p.psi / (p.delta + p.psi)
    alphas = np.linspace(0.0, np.floor(100 / (1 + x)) / 100, 79) if alphas is None else alphas
    Ns = np.unique(np.round(np.geomspace(2, 100, 60))) if Ns is None else Ns
    A = pd.DataFrame([sg.contest_steady_state(p, a) for a in alphas])
    B = pd.DataFrame([sg.contest_steady_state(p, None, n) for n in Ns])
    ds_markup, ds_profit = p.theta / (p.theta - 1), 1 / p.theta
    if panels != "abc":
        return _contest_panels(A, B, p, ds_markup, ds_profit, panels, file)
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))
    ax[0].plot(A.alpha, A.markup, label="over marginal cost", **LINE_A)
    ax[0].plot(A.alpha, A.markup_total_cost, label="over marginal cost and marketing", **LINE_B)
    ax[0].plot(A.alpha, np.full(len(A), ds_markup), label="Dixit-Stiglitz", **LINE_BASE)
    ax[0].set(xlabel=r"decisiveness of marketing, $\alpha$", ylabel="markup", title="a. Markups")
    ax[0].legend(loc="upper left", fontsize=8.5)
    ax[1].plot(A.alpha, A.marketing_to_sales, label="marketing", **LINE_A)
    ax[1].plot(A.alpha, A.profit_to_sales, label="profit after marketing", **LINE_B)
    ax[1].plot(A.alpha, np.full(len(A), ds_profit), label="Dixit-Stiglitz profit", **LINE_BASE)
    ax[1].set(xlabel=r"decisiveness of marketing, $\alpha$", ylabel="share of sales", title="b. Marketing and profits")
    ax[1].legend(loc="center right", fontsize=8.5)
    ax[2].plot(B.N, B.margin, label="price-cost margin", **LINE_A)
    ax[2].plot(B.N, B.profit_to_sales, label="profit after marketing", **LINE_B)
    ax[2].plot(B.N, B.marketing_to_sales, label="marketing", **LINE_C)
    ax[2].set_xscale("log")
    ax[2].set(xlabel="number of firms in the contest", ylabel="share of sales", title="c. Fewer contestants")
    ax[2].legend(loc="center right", fontsize=8.5)
    return _save(fig, file)


def fig_tax(agg, file=None):
    """Gross margin, advertising and net income (with and without interest) of U.S. non-financial
    corporations from the IRS tables: SIC major industries 1978-1997 (gaps: totals that could not be
    cross-checked) and a balanced set of NAICS minor industries 2000-2023. Three panels, one scale each."""
    fig, ax = plt.subplots(1, 3, figsize=(10.8, 3.1))
    for era in ("SIC", "NAICS"):
        a = agg[agg.era == era].sort_values("year")
        ax[0].plot(a.year, 100 * a.gm, **LINE_A)
        ax[1].plot(a.year, 100 * a.adv, **LINE_A)
        ax[2].plot(a.year, 100 * a.npm, **LINE_A, label="net income" if era == "SIC" else None)
        ax[2].plot(a.year, 100 * a.pre_interest, **LINE_B, label="net income plus interest paid" if era == "SIC" else None)
    ax[0].set_title("(a) Gross margin, % of receipts")
    ax[1].set_title("(b) Advertising, % of receipts")
    ax[2].set_title("(c) Profit, % of receipts")
    ax[0].annotate("SIC industries", (1988, 27.4), fontsize=8.5, color=INK, ha="center")
    ax[0].annotate("NAICS industries", (2011, 36.4), fontsize=8.5, color=INK, ha="center")
    last = agg[agg.year == agg.year.max()].iloc[0]
    ax[2].annotate("net income", (agg.year.max() + 0.8, 100 * last.npm), fontsize=8.5, color=INK, ha="left", va="center")
    ax[2].annotate("plus interest", (agg.year.max() + 0.8, 100 * last.pre_interest), fontsize=8.5, color=INK, ha="left", va="center")
    ax[2].legend(loc="upper left", fontsize=8)
    for a in ax:
        a.axvspan(1997.5, 1999.5, color="#f2f2f2", lw=0)
        a.set_xlim(1976, 2025)
    ax[2].set_xlim(1976, 2036)
    ax[2].set_xticks([1980, 1990, 2000, 2010, 2020])
    ax[1].set_ylim(0, 2.0)
    ax[2].set_ylim(0, 14)
    fig.tight_layout()
    if file:
        fig.savefig(file, bbox_inches="tight")
    return fig


def fig_tax_br(agg, file=None):
    """Figure 5.1 (RED version): gross margin, advertising and operating profit before interest of U.S.
    non-financial corporations, all as percentages of business receipts (jmp_tax.aggregates_br). SIC era: all
    industries less finance (gaps: totals that could not be cross-checked); NAICS era: the 129 industries reported
    in every year, excluding finance, real estate and holding companies. Profits of 2014-2018 are over the
    industries whose totals are not suppressed (dotted)."""
    fig, ax = plt.subplots(1, 3, figsize=(10.8, 3.1))
    for era in ("SIC", "NAICS"):
        a = agg[agg.era == era].sort_values("year").set_index("year")
        ax[0].plot(a.index, 100 * a.gm, **LINE_A)
        ax[1].plot(a.index, 100 * a.adv, **LINE_A)
        if era == "SIC":
            ax[2].plot(a.index, 100 * a.op, **LINE_A, label="operating profit before interest")
            ax[2].plot(a.index, 100 * a.pre_interest_br, **LINE_B, label="net income plus interest paid")
        else:
            # domestic operating profit over the industries whose deductions or foreign income are not suppressed
            ax[2].plot(a.index, 100 * a.op, **LINE_A)
            ax[2].plot(a.index, 100 * a.pre_interest_br, **LINE_B)
    ax[0].set_title("(a) Gross margin, % of sales")
    ax[1].set_title("(b) Advertising, % of sales")
    ax[2].set_title("(c) Profit, % of sales")
    ax[0].annotate("SIC industries", (1991, 26.8), fontsize=8.5, color=INK, ha="center")
    ax[0].annotate("NAICS industries", (2011, 35.6), fontsize=8.5, color=INK, ha="center")
    ax[2].legend(loc="upper left", fontsize=7.5)
    for a_ in ax:
        a_.axvspan(1997.5, 1999.5, color="#f2f2f2", lw=0)
        a_.set_xlim(1976, 2025)
        a_.set_xticks([1980, 1990, 2000, 2010, 2020])
    ax[1].set_ylim(0, 2.0)
    ax[2].set_ylim(-3, 15)
    ax[2].axhline(0, color="#b0b0b0", lw=0.8)
    fig.tight_layout()
    if file:
        fig.savefig(file, bbox_inches="tight")
    return fig


def fig_lifecycle(tg, fitted, curve, file=None):
    """Round 18: the life of a firm. Gaps to mature firms of the same industry and year by years since the first
    filing: (a) marketing over sales (advertising, fitted; selling expenses, not fitted), (b) gross margin; data with
    95% intervals and the model at the estimates. `tg` is jmp_lifecycle.targets(), `fitted` jmp_lifecycle.fit(),
    `curve` a dict with yearly ages and the model's gaps (marketing, margin)."""
    from jmp_lifecycle import MID
    fig, ax = plt.subplots(1, 2, figsize=(10.2, 3.9))
    b, s = tg["adv_s"]
    ax[0].errorbar(MID, 100 * b, yerr=196 * s, fmt="o", color=INK, ms=5.5, capsize=3, lw=1.2, label="advertising, listed firms")
    b2, s2 = tg["sell_s"]
    ax[0].errorbar(MID + 0.35, 100 * b2, yerr=196 * s2, fmt="s", mfc="white", color=GREY, ms=5, capsize=3, lw=1.0, label="selling expenses (not fitted)")
    ax[0].plot(curve["age"], 100 * curve["marketing"], label="model", **LINE_A)
    if "marketing_eta0" in curve:
        ax[0].plot(curve["age"], 100 * curve["marketing_eta0"], label=r"model, loyal buyers ignore prices ($\eta=0$)", **LINE_B)
    ax[0].axhline(0, color="#b0b0b0", lw=0.8)
    ax[0].set(xlabel="years since the first filing", ylabel="% above mature firms", title="a. Marketing over sales", xlim=(0, 20.5), ylim=(-10, 135))
    ax[0].legend(loc="upper right", fontsize=8.5)
    b, s = tg["gm"]
    ax[1].errorbar(MID, 100 * b, yerr=196 * s, fmt="o", color=INK, ms=5.5, capsize=3, lw=1.2, label="listed firms")
    ax[1].plot(curve["age"], 100 * curve["margin"], label="model", **LINE_A)
    if "margin_eta0" in curve:
        ax[1].plot(curve["age"], 100 * curve["margin_eta0"], label=r"model, loyal buyers ignore prices ($\eta=0$)", **LINE_B)
    ax[1].axhline(0, color="#b0b0b0", lw=0.8)
    ax[1].set(xlabel="years since the first filing", ylabel="% relative to mature firms", title="b. Gross margin", xlim=(0, 20.5), ylim=(-30, 8))
    ax[1].legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    return _save(fig, file)


def fig_ev_tesla(ev, tesla, file=None, first=2011, last=2026):
    """Round 18: the market for electric cars at the estimated parameters against Tesla's accounts. (a) growth of
    world sales; (b) marketing over sales in the model and Tesla's selling, general and administrative expenses over
    sales; (c) profit over sales in the model and Tesla's operating margin. `ev` is jmp_lifecycle.electric_cars()."""
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))
    g = ev["sales"].pct_change().dropna()
    g = g.loc[first + 1:]
    ax[0].bar(g.index, 100 * g.values, color=BLUE, width=0.7)
    ax[0].set(xlabel="year", ylabel="percent", title="a. Growth of world sales of electric cars")
    ax[0].set_ylim(0, 160)
    y = ev["yearly"].loc[first:last]
    t = tesla.loc[first:last]
    ax[1].plot(y.index, 100 * y.marketing, label="model: marketing", **LINE_A)
    ax[1].plot(t.index, 100 * t.sga_s, label="Tesla: selling, general and administrative", marker="o", ms=4.5, color=INK, lw=1.0, ls="-")
    ax[1].set(xlabel="year", ylabel="% of sales", title="b. Costs of selling", ylim=(0, 55))
    ax[1].legend(loc="upper right", fontsize=8.5)
    ax[2].plot(y.index, 100 * y.profit, label="model: profit after marketing", **LINE_A)
    ax[2].plot(t.index, 100 * t.oi_s.clip(lower=-0.42), label="Tesla: operating margin", marker="o", ms=4.5, color=INK, lw=1.0, ls="-")
    low = [(yr_, v) for yr_, v in t.oi_s.items() if v < -0.42]
    for k, (yr_, v) in enumerate(low):
        ax[2].annotate(f"{100 * v:.0f}%", (yr_, -42), xytext=(4, 6 + 11 * (len(low) - 1 - k)), textcoords="offset points", ha="left", fontsize=8, color=INK)
    ax[2].axhline(0, color=INK, lw=0.8)
    ax[2].set(xlabel="year", ylabel="% of sales", title="c. Profit", ylim=(-45, 22))
    ax[2].legend(loc="lower right", fontsize=8.5)
    for a in ax[1:]:
        a.set_xlim(first - 0.5, last + 0.5)
    fig.tight_layout()
    return _save(fig, file)


# ---------------------------------------------------------------------------------------------------------------------
# Round 19: one model throughout (jmp_loyal), at the estimates of jmp_estimate
# ---------------------------------------------------------------------------------------------------------------------
def fig_contest19(p, file=None, alphas=None, Ns=None, panels="abc"):
    """The steady state of an industry against the decisiveness of marketing, alpha (many firms), and against the number
    of firms in the contest (alpha of p), at the parameters p (jmp_loyal.Params). panels: any of "a", "b", "c"."""
    import jmp_loyal as jl
    import pandas as pd
    alphas = np.linspace(0.0, 0.99, 100) if alphas is None else alphas
    Ns = np.unique(np.round(np.geomspace(2, 100, 60))) if Ns is None else Ns
    A = pd.DataFrame([jl.steady_state(p, alpha=a) for a in alphas])
    B = pd.DataFrame([jl.steady_state(p, N=n) for n in Ns])
    ds_markup, ds_profit = p.theta / (p.theta - 1), 1 / p.theta
    if panels != "abc":
        return _contest_panels(A, B, p, ds_markup, ds_profit, panels, file)
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))
    ax[0].plot(A.alpha, A.markup, label="over marginal cost", **LINE_A)
    ax[0].plot(A.alpha, A.markup_total_cost, label="over marginal cost and marketing", **LINE_B)
    ax[0].plot(A.alpha, np.full(len(A), ds_markup), label="Dixit-Stiglitz", **LINE_BASE)
    ax[0].set(xlabel=r"decisiveness of marketing, $\alpha$", ylabel="markup", title="a. Markups")
    ax[0].legend(loc="lower left", fontsize=8.5)
    ax[1].plot(A.alpha, A.marketing_to_sales, label="marketing", **LINE_A)
    ax[1].plot(A.alpha, A.profit_to_sales, label="profit after marketing", **LINE_B)
    ax[1].plot(A.alpha, np.full(len(A), ds_profit), label="Dixit-Stiglitz profit", **LINE_BASE)
    ax[1].set(xlabel=r"decisiveness of marketing, $\alpha$", ylabel="share of sales", title="b. Marketing and profits")
    ax[1].legend(loc="center left", fontsize=8.5)
    ax[2].plot(B.N, B.margin, label="price-cost margin", **LINE_A)
    ax[2].plot(B.N, B.profit_to_sales, label="profit after marketing", **LINE_B)
    ax[2].plot(B.N, B.marketing_to_sales, label="marketing", **LINE_C)
    ax[2].set_xscale("log")
    ax[2].set(xlabel="number of firms in the contest", ylabel="share of sales", title="c. Fewer contestants")
    ax[2].legend(loc="center right", fontsize=8.5)
    for a_ in ax[:2]:
        a_.axvline(p.alpha, color="#b0b0b0", lw=0.8)
    fig.tight_layout()
    return _save(fig, file)


def _contest_panels(A, B, p, ds_markup, ds_profit, panels, file):
    """Panels a and b (markups; marketing and profits against alpha) or panel c (against the number of firms) alone."""
    fig, ax = plt.subplots(1, len(panels), figsize=(4.4 * len(panels), 3.9), squeeze=False)
    ax = ax[0]
    for j, k in enumerate(panels):
        a_ = ax[j]
        if k == "a":
            a_.plot(A.alpha, A.markup, label="over marginal cost", **LINE_A)
            a_.plot(A.alpha, A.markup_total_cost, label="over marginal cost and marketing", **LINE_B)
            a_.plot(A.alpha, np.full(len(A), ds_markup), label="Dixit-Stiglitz", **LINE_BASE)
            a_.set(xlabel=r"decisiveness of marketing, $\alpha$", ylabel="markup", title="a. Markups")
            a_.legend(loc="lower left", fontsize=8.5); a_.axvline(p.alpha, color="#b0b0b0", lw=0.8)
        elif k == "b":
            a_.plot(A.alpha, A.marketing_to_sales, label="marketing", **LINE_A)
            a_.plot(A.alpha, A.profit_to_sales, label="profit after marketing", **LINE_B)
            a_.plot(A.alpha, np.full(len(A), ds_profit), label="Dixit-Stiglitz profit", **LINE_BASE)
            a_.set(xlabel=r"decisiveness of marketing, $\alpha$", ylabel="share of sales", title="b. Marketing and profits")
            a_.legend(loc="center left", fontsize=8.5); a_.axvline(p.alpha, color="#b0b0b0", lw=0.8)
        else:
            a_.plot(B.N, B.margin, label="price-cost margin", **LINE_A)
            a_.plot(B.N, B.profit_to_sales, label="profit after marketing", **LINE_B)
            a_.plot(B.N, B.marketing_to_sales, label="marketing", **LINE_C)
            a_.set_xscale("log")
            a_.set(xlabel="number of firms in the contest", ylabel="share of sales", title="Fewer contestants" if len(panels) == 1 else "c. Fewer contestants")
            a_.legend(loc="center right", fontsize=8.5)
    fig.tight_layout()
    return _save(fig, file)


def fig_selling_ga(labels, sell, ga, overhead=None, file=None, overhead_label=r"general and administrative if overhead, $\lambda=0.4$"):
    """Within firms, selling expenses and general and administrative expenses over sales by years since the first filing,
    relative to the sixteenth and later years: coefficients with 95% intervals; overhead: the gap it would give (dashed)."""
    x = np.arange(len(labels), dtype=float)
    fig, ax = plt.subplots(1, 1, figsize=(5.6, 3.9))
    ax.axhline(0, color="#b0b0b0", lw=0.8)
    (b1, s1), (b2, s2) = sell, ga
    ax.errorbar(x - 0.08, 100 * np.asarray(b1), yerr=196 * np.asarray(s1), fmt="o", color=BLUE, ms=7, capsize=3, lw=1.4, label="selling expenses", zorder=5)
    ax.errorbar(x + 0.08, 100 * np.asarray(b2), yerr=196 * np.asarray(s2), fmt="s", mfc="white", mew=1.6, color=ORANGE, ms=7, capsize=3, lw=1.4,
                label="general and administrative expenses", zorder=5)
    if overhead is not None:
        ax.plot(x, 100 * np.asarray(overhead), label=overhead_label, **LINE_BASE)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    lo = min(100 * (np.asarray(b2) - 1.96 * np.asarray(s2)).min(), 100 * (np.asarray(b1) - 1.96 * np.asarray(s1)).min())
    hi = max(100 * (np.asarray(b1) + 1.96 * np.asarray(s1)).max(), 100 * np.max(overhead) if overhead is not None else 0)
    ax.set_ylim(lo - 1.0, hi + 0.42 * (hi - lo))
    ax.set(xlabel="years since the first filing (relative to 16 and more)", ylabel="points of sales")
    ax.legend(loc="upper right", fontsize=8.5)
    fig.tight_layout()
    return _save(fig, file)


def fig_lifecycle19(mo, fitted, curve, curve_alt=None, file=None, label_alt=r"loyal buyers who ignore prices ($\eta=0$)"):
    """The life of a firm: gaps to firms listed before electronic filing (same industry and year) by years since the first
    filing; data with 95% intervals; the model at the estimates (curve) and an alternative (curve_alt)."""
    import jmp_estimate as je
    mid = np.array([1.5, 4.5, 8.5, 13.5, 18.5, 24.0])
    k = len(je.GROUPS)
    fig, ax = plt.subplots(1, 2, figsize=(10.2, 3.9))
    b, s = mo["gaps"][:k], mo["se"][:k]
    ax[0].errorbar(mid, 100 * b, yerr=196 * s, fmt="o", color=INK, ms=5.5, capsize=3, lw=1.2, label="advertising, listed firms")
    b2, s2 = mo["sell_s"]
    ax[0].errorbar(mid + 0.35, 100 * b2, yerr=196 * s2, fmt="s", mfc="white", color=GREY, ms=5, capsize=3, lw=1.0, label="selling expenses (not fitted)")
    ax[0].plot(curve["age"], 100 * curve["marketing"], label="model", **LINE_A)
    if curve_alt is not None:
        ax[0].plot(curve_alt["age"], 100 * curve_alt["marketing"], label="model, " + label_alt, **LINE_B)
    ax[0].axhline(0, color="#b0b0b0", lw=0.8)
    ax[0].set(xlabel="years since the first filing", ylabel="% above established firms", title="a. Marketing over sales", xlim=(0, 27.5), ylim=(-35, 125))
    ax[0].legend(loc="upper right", fontsize=8.5)
    b, s = mo["gaps"][k:], mo["se"][k:]
    ax[1].errorbar(mid, 100 * b, yerr=196 * s, fmt="o", color=INK, ms=5.5, capsize=3, lw=1.2, label="listed firms")
    ax[1].plot(curve["age"], 100 * curve["margin"], label="model", **LINE_A)
    if curve_alt is not None:
        ax[1].plot(curve_alt["age"], 100 * curve_alt["margin"], label="model, " + label_alt, **LINE_B)
    ax[1].axhline(0, color="#b0b0b0", lw=0.8)
    ax[1].set(xlabel="years since the first filing", ylabel="% relative to established firms", title="b. Gross margin", xlim=(0, 27.5), ylim=(-30, 12))
    ax[1].legend(loc="lower right", fontsize=8.5)
    fig.tight_layout()
    return _save(fig, file)


def fig_ev_tesla19(yearly, band, tesla, sales, file=None, first=2011, last=2026, omega=0.15, omega_range=(0.0, 0.38)):
    """The market for electric cars at the estimates (omega from the cross-industry slope, with the range of its 95% interval
    shaded) against Tesla's accounts. `yearly` is the industry at omega; `band` a dict with yearly min and max over the range."""
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.9))
    g = sales.pct_change().dropna()
    g = g.loc[first + 1:]
    ax[0].bar(g.index, 100 * g.values, color=BLUE, width=0.7)
    ax[0].set(xlabel="year", ylabel="percent", title="a. Growth of world sales of electric cars")
    ax[0].set_ylim(0, 160)
    y = yearly.loc[first:last]
    t = tesla.loc[first:last]
    lo, hi = band["marketing_lo"].loc[first:last], band["marketing_hi"].loc[first:last]
    ax[1].fill_between(lo.index, 100 * lo, 100 * hi, color=BLUE, alpha=0.15, lw=0,
                       label=rf"model, $\omega$ from {omega_range[0]:g} to {omega_range[1]:g}")
    ax[1].plot(y.index, 100 * y.marketing, label=rf"model: marketing, $\omega={omega:g}$", **LINE_A)
    ax[1].plot(t.index, 100 * t.sga_s, label="Tesla: selling, general and administrative", marker="o", ms=4.5, color=INK, lw=1.0, ls="-")
    ax[1].set(xlabel="year", ylabel="% of sales", title="b. Costs of selling", ylim=(0, 55))
    ax[1].legend(loc="upper right", fontsize=8.5)
    lo, hi = band["profit_lo"].loc[first:last], band["profit_hi"].loc[first:last]
    ax[2].fill_between(lo.index, 100 * lo, 100 * hi, color=BLUE, alpha=0.15, lw=0)
    ax[2].plot(y.index, 100 * y.profit, label=rf"model: profit after marketing, $\omega={omega:g}$", **LINE_A)
    ax[2].plot(t.index, 100 * t.oi_s.clip(lower=-0.42), label="Tesla: operating margin", marker="o", ms=4.5, color=INK, lw=1.0, ls="-")
    low = [(yr_, v) for yr_, v in t.oi_s.items() if v < -0.42]
    for k, (yr_, v) in enumerate(low):
        ax[2].annotate(f"{100 * v:.0f}%", (yr_, -42), xytext=(4, 6 + 11 * (len(low) - 1 - k)), textcoords="offset points", ha="left", fontsize=8, color=INK)
    ax[2].axhline(0, color=INK, lw=0.8)
    ax[2].set(xlabel="year", ylabel="% of sales", title="c. Profit", ylim=(-45, 22))
    ax[2].legend(loc="upper left", fontsize=8.5)
    for a in ax[1:]:
        a.set_xlim(first - 0.5, last + 0.5)
    fig.tight_layout()
    return _save(fig, file)


def fig_ai19(t, H, users_t, users, paths: dict, ds_markup, file=None, last=2033):
    """The market for AI assistants under the model of the paper: (a) users; (b) price over marginal cost for several
    omega, against the standard model; (c) marketing and profit after marketing for the first omega in `paths`."""
    keep = t <= last
    fig, ax = plt.subplots(1, 3, figsize=(10.8, 3.1))
    ax[0].plot(t[keep], H[keep] / 1000, **LINE_A, label="logistic fit")
    ax[0].plot(users_t, users / 1000, marker="o", ms=6, color=INK, ls="none", label="announced")
    ax[0].set_title("(a) ChatGPT weekly users, billions")
    ax[0].legend(loc="lower right", fontsize=8)
    styles = [LINE_A, LINE_B, LINE_C]
    for (lab, r), st in zip(paths.items(), styles):
        ax[1].plot(t[keep], r["markup"][:len(t)][keep], **st, label=lab)
    ax[1].axhline(ds_markup, **LINE_BASE)
    ax[1].annotate("standard model", (2029.6, ds_markup), xytext=(0, 4), textcoords="offset points", fontsize=8, color=INK)
    ax[1].set_title("(b) Price over marginal cost")
    ax[1].legend(loc="lower right", fontsize=7.5)
    lab0, r0 = next(iter(paths.items()))
    ax[2].plot(t[keep], 100 * r0["marketing_to_sales"][:len(t)][keep], **LINE_A, label="marketing")
    ax[2].plot(t[keep], 100 * r0["profit_to_sales"][:len(t)][keep], **LINE_B, label="profit after marketing")
    ax[2].axhline(0, color="#b0b0b0", lw=0.8)
    ax[2].set_title("(c) % of sales, " + lab0)
    ax[2].legend(loc="center right", fontsize=8)
    for x_ in ax:
        x_.set_xlim(2022.5, last)
        x_.set_xticks([2023, 2025, 2027, 2029, 2031, 2033])
    fig.tight_layout()
    return _save(fig, file)
