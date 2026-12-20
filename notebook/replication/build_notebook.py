"""Builds jmp_simulation.ipynb: one section per replication script, in the order of the paper. Run from the notebook folder:
    python replication/build_notebook.py && jupyter nbconvert --to notebook --execute --inplace jmp_simulation.ipynb"""
import os, sys
import nbformat as nbf
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
SECTIONS = [
    ("r00_industry_groups", "0. The industry groups and the sample (Section 4.1, Online Appendix O.1)",
     "Rebuilds the 1,857 industry groups of the Compustat ratios from the concentration signal in the files, checks them against `data/firms_public/cz_industry_ids.parquet`, and follows the firms with a founding year from Ritter's file to the 8,119 of Section 4.1.", []),
    ("r01_model", "1. The model at the estimates (Sections 3 and 5, Table 1, Figure 3, Online Appendix O.4)",
     "Steady state, pass-through coefficients, welfare and the tax, the steady state in percent of sales, interest rate, heterogeneity, the bounds used in the proofs, and the 90% bands over the covariance of the estimates.",
     ["fig1_contest.png"]),
    ("r02_lifecycle", "2. The life of a firm, within firms (Section 4, Figure 1, Table 1, Online Appendix O.2)",
     "The estimates of $x$, $\\delta$ and $\\alpha$ from changes within firms (Compustat ratios 1980-2024 with founding years), the other specifications of Table O.1, the tests, the slope of the margin on selling costs, the checks by age at listing and the control for log sales.",
     ["fig2_within.png"]),
    ("r03_tax", "3. Where rises in margins went: tax data (Section 5.2, Table 2, Online Appendix O.1 and O.3)",
     "Slopes of every line on advertising, the part that reaches profits and its tests, samples, tax laws, long differences, mixes of sources, the accounting identities and the real-rate accounting of Section 5.3.", []),
    ("r04_other_evidence", "4. Other tests (Sections 3.2 and 4.1, Online Appendix O.2.3)",
     "Size elasticities, slopes across and within industries, and the tests without power.", []),
    ("r05_cohort_profile", "5. The profile across cohorts (Online Appendix O.2.2, Figure O.1)",
     "Firms by years since their first filing against firms listed before electronic filing; the estimates that this profile gives; cohorts, changes within firms from 2013 to 2024, disclosure.", []),
    ("r10_overhead", "6. Overhead that grows less than in proportion to sales (Section 4.3, Online Appendix O.2, Table O.3)",
     "The estimates with overhead of elasticity $1-\\lambda$ to sales, overhead without goodwill, and the two estimates of $\\lambda$ (firms older than forty; firms that listed aged 15 or more).", []),
    ("r11_selling_ga", "7. Selling against general and administrative expenses (Section 4.3, Figure 2, Online Appendix O.2, Table O.2)",
     "Profiles by years since the first filing with firm and industry-year effects, the overhead elasticity fitted to general and administrative expenses, their response to sales among firms listed before electronic filing, and Figure 2.",
     ["fig_selling_ga.png"]),
    ("r12_overhead_sample", "8. Long differences and the sample (Sections 4.1 and 4.3, Online Appendix O.1 and O.2)",
     "The response of SG&A to sales among firms older than forty over 1 to 20 years, for rises and falls of sales; the sample from the founding years to the estimation; how the levels of firms older than forty are computed; the two rows of Table O.3 at $\\lambda=0.4$.", []),
    ("r13_rates_markov", "9. Rates, the tax placebo, buyers with their own elasticity and a Markov duopoly (Sections 3.2, 5.2 and 5.3, Tables 2 and 3, Online Appendix O.2 to O.4)",
     "The rate table (levels, pass-through, ex-ante proxy, bands, overhead row), the model along the rates of 1978-2023, advertising against rent in the tax data and the coefficients at the periods' rates, the eta rows, the contest's effect across specifications, and a Markov-perfect duopoly.", []),
    ("r14_reference_groups", "10. Another reference group, the band of the contest's effect, and the rate without marketing (Sections 4.2 and 5, Online Appendix O.2)",
     "The age profile relative to ages 21-40 (and 31-40) on firms with an observed founding year, the 90% band of the contest's effect on the markup, and the fall of the rate in the same industry without marketing.", []),
    ("polish_v6", "11. The accounting bound on eta, the newborn firm, what identifies alpha, and welfare with advertising only (Sections 1, 4.2, 4.4, 5.1, 5.3 and 5.4, Table 1, Online Appendix O.2 and O.4, Tables O.4, O.5 and O.6)",
     "The GMM estimated again at eta/theta of 0.5 to 2 and at the continuous cutoffs where the marketing of the model equals the SG&A excluding R&D, or the advertising, of established listed firms; the newborn firm of the model before the within-firm regression; alpha from the moments of ages up to five, leave-one-out and joint drops; the advertising-only cost of the contest in a contest whose marketing is advertising, tax recoveries, the ceiling of the markup; the fall of the rate with and without marketing; the bands over the 4,000 draws of Table 1. Writes `replication/output/polish_v6.json`, which the checks below read. About 20 minutes.", []),
]
nb = nbf.v4.new_notebook()
C = nb.cells
C.append(nbf.v4.new_markdown_cell("""# Customer Contests and the Life Cycle of Markups: replication

This notebook reproduces the numbers and the figures of the paper and of its online appendix, section by section. Each section runs one script of `replication/` in a fresh process, prints what it prints, and shows the figure that it saves in `figures/`. The logs are also written to `replication/output/`.

**Baseline** (`jmp_baseline.py`): $x=0.79$, $\\delta=0.017$ a quarter, $\\alpha=0.62$, from changes within firms (`jmp_within.py`); $\\theta=2.66$, at which the margin of the model is the gross margin of established listed firms, 33.6%; $\\beta=0.99$. Every implied number of the paper is computed at these rounded values.

**Modules**: `jmp_loyal.py` (the model), `jmp_within.py` (estimation from changes within firms), `jmp_estimate.py` (the profile across cohorts), `jmp_tax.py` (tax data), `jmp_data.py`, `jmp_figures.py` and the other `jmp_*.py` files of this folder.

The last section checks the headline numbers against the values printed in the paper."""))
C.append(nbf.v4.new_code_cell("""import os, sys, subprocess, time
from IPython.display import Image, display
ROOT = os.getcwd(); assert os.path.exists(os.path.join(ROOT, "replication")), "run this notebook from the notebook folder"
sys.path.insert(0, ROOT)
os.makedirs("replication/output", exist_ok=True)

def run(name):
    \"\"\"Runs replication/<name>.py in a fresh process, prints its output and saves it to replication/output/<name>.log.\"\"\"
    t0 = time.time()
    r = subprocess.run([sys.executable, "-I", os.path.join("replication", name + ".py")], capture_output=True, text=True, cwd=ROOT)
    open(os.path.join("replication", "output", name + ".log"), "w").write(r.stdout)
    print(r.stdout)
    assert r.returncode == 0, r.stderr[-3000:]
    print(f"[{name}: {time.time() - t0:.0f} seconds]")

def show(*files):
    for f in files:
        display(Image(os.path.join("replication", "output", f)))"""))
for name, title, text, figs in SECTIONS:
    C.append(nbf.v4.new_markdown_cell(f"## {title}\n\n{text}\n\nScript: `replication/{name}.py`."))
    C.append(nbf.v4.new_code_cell(f'run("{name}")'))
    if figs:
        C.append(nbf.v4.new_code_cell("show(" + ", ".join(f'"{f}"' for f in figs) + ")"))
C.append(nbf.v4.new_markdown_cell("## 12. The headline numbers of the paper\n\nComputed here from the baseline and compared with the values printed in the abstract, the text and Tables 1 to 3, and, for the numbers of `polish_v6.py`, with the phrases of the two `.tex` files."))
C.append(nbf.v4.new_code_cell("""import numpy as np
import jmp_loyal as jl, jmp_baseline as b, jmp_within as w
s, s0 = jl.steady_state(b.P), jl.steady_state(b.P, alpha=1e-12)
dv = w.derived(b.P, b.ADV_SHARE); ch = b.chis()
def rate(r1, r2):   # change between steady states at two annual rates, beta = (1 + r)^(-1/4), points of sales
    a, z = jl.steady_state(b.P.with_(beta=(1 + r1) ** -0.25)), jl.steady_state(b.P.with_(beta=(1 + r2) ** -0.25))
    return {k: 100 * (z[k] - a[k]) for k in ("margin", "marketing_to_sales", "profit_to_sales")}
paper = {  # value printed in the paper: (computed, decimals)
    "markup 1.51": (s["markup"], 1.51, 2), "markup without marketing 1.40": (s0["markup"], 1.40, 2), "Dixit-Stiglitz markup 1.60": (b.THETA / (b.THETA - 1), 1.60, 2),
    "margin 33.6%": (100 * s["margin"], 33.6, 1), "marketing 10.3% of sales": (100 * s["marketing_to_sales"], 10.3, 1), "profit 23.3%": (100 * s["profit_to_sales"], 23.3, 1),
    "profit without marketing 28.7%": (100 * s0["profit_to_sales"], 28.7, 1), "half-life 10 years": (dv["half_life"], 10, 0),
    "chi_alpha lasting -1.10": (ch["alpha"], -1.10, 2), "chi_alpha passing -0.60": (ch["alpha_pass"], -0.60, 2), "chi_theta 0.69": (ch["theta"], 0.69, 2), "chi_Z 3.6": (ch["Z"], 3.6, 1), "marketing per point of margin, 1 - chi_Z = -2.61": (1 - ch["Z"], -2.61, 2),
    "cost of the contest, all marketing 11.8%": (dv["welfare_all"], 11.8, 1), "cost, measured advertising 4.9%": (w.derived(b.P, 0.028 / s["marketing_to_sales"])["welfare_adv"], 4.9, 1),
    "cost, markup alone 2.2%": (dv["welfare_markup_only"], 2.2, 1), "markup over production and marketing cost 1.30": (s["markup_total_cost"], 1.30, 2),
    "contest effect 10.4 points": (100 * (s["markup"] - s0["markup"]), 10.4, 1),
    "kappa 0.63": (b.P.kappa, 0.63, 2), "long-run elasticity 0.49": (b.ALPHA * b.X, 0.49, 2),
    "rate 5.7 to 2.5%: profit -3.7": (rate(0.057, 0.025)["profit_to_sales"], -3.7, 1), "rate 5.7 to 2.5%: marketing +2.7": (rate(0.057, 0.025)["marketing_to_sales"], 2.7, 1),
    "rate 3.9 to 0.7%: profit -5.2": (rate(0.039, 0.007)["profit_to_sales"], -5.2, 1), "rate 3.9 to 0.7%: margin -1.4": (rate(0.039, 0.007)["margin"], -1.4, 1),
}
import json, re
P6 = json.load(open(os.path.join("replication", "output", "polish_v6.json")))
cu, W6, ce6, rt6, nb6, ex6 = P6["cutoffs"], P6["welfare"], P6["ceiling"], P6["rates"], P6["newborn"], P6["extras"]
ks, ka = "SG&A excl. R&D of firms aged 41+", "advertising of firms aged 41+"
paper.update({
    "eta bound: effect at the advertising cutoff 1.4": (cu[ka]["contest_pts"], 1.4, 1), "eta bound: effect at the SG&A cutoff 14.9": (cu[ks]["contest_pts"], 14.9, 1),
    "eta/theta at the SG&A cutoff 0.81": (cu[ks]["eta_over_theta"], 0.81, 2), "eta/theta at the advertising cutoff 1.75": (cu[ka]["eta_over_theta"], 1.75, 2),
    "alpha, ages 0-5, both moments 0.62": (P6["alpha_young"]["SG&A and margin, ages 0-5"]["alpha"], 0.62, 2),
    "alpha, SG&A ages 0-5 alone 0.58": (P6["alpha_young"]["SG&A ages 0-5 alone"]["alpha"], 0.58, 2),
    "alpha, margin ages 0-5 alone 0.97": (P6["alpha_young"]["margin ages 0-5 alone"]["alpha"], 0.97, 2),
    "leave-one-out alpha min 0.45": (P6["loo"]["min"], 0.45, 2), "leave-one-out alpha max 0.67": (P6["loo"]["max"], 0.67, 2),
    "largest move above age five 0.035": (P6["loo"]["max_move_above_5"], 0.035, 3),
    "alpha without the margins above five 0.96": (P6["joint"]["all margin moments after age 5 dropped (SG&A at all ages, margin at 0-5)"]["alpha"], 0.96, 2),
    "cost, advertising only (listed firms) 3.4%": (W6["(c) consistent, listed firms aged 41+ (Compustat)"]["cost"], 3.4, 1),
    "cost, advertising only (all corporations) 1.4%": (W6["(c) consistent, all non-financial corporations 2021-23 (tax data)"]["cost"], 1.4, 1),
    "alpha of the advertising contest 0.17": (W6["(c) consistent, listed firms aged 41+ (Compustat)"]["alpha"], 0.17, 2),
    "tax recovers in the limit 81% (all marketing)": (W6["(a) all marketing combative, at the estimates"]["rec_limit"], 81, 0),
    "tax recovers half at tau 1.68": (W6["(a) all marketing combative, at the estimates"]["tau_half"], 1.68, 2),
    "ceiling of the contest's effect 20.0 points": (ce6["max_effect"], 20.0, 1), "effect at alpha 0.99: 19.7": (ce6["effect_099"], 19.7, 1),
    "alpha 0.62 -> 0.99: +9.2 points": (ce6["add_062_099"], 9.2, 1), "alpha 0.62 -> 0.99: profit -4.2": (ce6["dprofit_062_099"], -4.2, 1),
    "rate 5.7 to 2.5%, without marketing: profit -2.1": (rt6["profit0"], -2.1, 1),
    "band of the contest's effect, 4,000 draws: 5.2 to 14.1": (ex6["effect_band"][2], 14.1, 1),
    "newborn: marketing at age 0, 40.3%": (nb6["ages"][0]["marketing"], 40.3, 1), "newborn: losses in 11 of 24 quarters": (nb6["q_neg"], 11, 0),
    "profile across cohorts, contest effect 3 points": (ex6["profile across cohorts, theta 6 (jmp_baseline.OLD)"]["effect"], 3, 0),
})
TEX = {f: re.sub(r"\\s+", " ", open(os.path.join("..", "drafts", f)).read()) for f in ("jmp.tex", "online_appendix.tex") if os.path.exists(os.path.join("..", "drafts", f))}
printed = [("jmp.tex", r"between 1.4 and 14.9 points"), ("jmp.tex", r"more than 20.0 points"), ("jmp.tex", r"(19.7 at $\\alpha=0.99$)"),
           ("jmp.tex", r"would add 9.2 points"), ("jmp.tex", r"by 2.1 of the 3.7 points"), ("jmp.tex", r"costs 3.4\\% of consumption"),
           ("jmp.tex", r"thus 1.4 to 11.8\\% of consumption"), ("jmp.tex", r"5.2 to 14.1"), ("jmp.tex", r"alone gives $\\alpha=0.97$"),
           ("jmp.tex", r"$\\alpha$ is 0.96 (0.34)"), ("jmp.tex", r"Below $\\eta=0.81\\,\\theta$"), ("online_appendix.tex", r"40.3\\% of its sales")]
for f, snip in (printed if len(TEX) == 2 else []):
    ok = snip in TEX[f]
    print(f"{'ok ' if ok else 'NO '} printed in {f}: {snip}")
    if not ok:
        raise AssertionError(snip)
if len(TEX) < 2:
    print("the .tex files of the paper are not in this folder: the printed phrases are not checked")
bad = []
for k, (v, target, dec) in paper.items():
    ok = round(float(v), dec) == round(target, dec)
    print(f"{'ok ' if ok else 'NO '} {k:45s} computed {v:.4f}")
    bad += [] if ok else [k]
assert not bad, bad
print("\\nall headline numbers match the paper")"""))
nbf.write(nb, os.path.join(ROOT, "jmp_simulation.ipynb"))
print("written", len(C), "cells")
