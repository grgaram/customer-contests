# Replication: Customer Contests and the Life Cycle of Markups

Run everything from the `notebook/` folder.

```
python replication/build_notebook.py
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=7200 jmp_simulation.ipynb
```

or one script at a time, `python -I replication/r02_lifecycle.py`. Each script prints its numbers with the place in the paper, and the notebook saves the output to `replication/output/<script>.log`. Figures go to `figures/` (PDF, the figures of the paper) and to `replication/output/` (PNG, shown in the notebook).

| Script | Paper | Figures | Minutes |
|---|---|---|---|
| `r00_industry_groups.py` | Section 4.1 and Online Appendix O.1: rebuilds the 1,857 industry groups (`data/firms_public/cz_industry_ids.parquet`) and the steps from Ritter's founding years to the sample | | 0.1 |
| `r01_model.py` | Sections 3 and 5, Table 1 (implied numbers, bands), Online Appendix O.4 (proofs' bounds, Table O.10) | Figure 3 (`sg74_contest`, panels a and b), Figure O.3 (`sg74_contest_n`) | 1 |
| `r02_lifecycle.py` | Section 4, Table 1 (estimates), Online Appendix O.2 (Table O.1) | Figure 1 (`sg74_within`) | 15 |
| `r03_tax.py` | Section 5.2 (Table 2), Section 5.3 (real rates), Online Appendix O.1 and O.3 (Tables O.7, O.8) | Figure O.2 (`tax_aggregates`) | |
| `r04_other_evidence.py` | Section 3.2 (size), Section 4.1 (data), Online Appendix O.2.3 | | |
| `r05_cohort_profile.py` | Online Appendix O.2.2 | Figure O.1 (`sg71_lifecycle`) | |
| `r10_overhead.py` | Section 4.3 (overhead), Online Appendix O.2 (Table O.3) | | 2 |
| `r11_selling_ga.py` | Section 4.3 (selling against general and administrative expenses), Online Appendix O.2 (Table O.2) | Figure 2 (`selling_ga`) | 0.1 |
| `r12_overhead_sample.py` | Sections 4.1 and 4.3 (long differences, sample, levels), Online Appendix O.1 and O.2; the two rows of Table O.3 at lambda 0.4 (writes `output/overhead_lambda04.pkl`) | | 2 |
| `r13_rates_markov.py` | Section 5.3 and Table 3 (rates, pass-through, bands, the 1978-2023 path), Table 2 (placebo, coefficients at the periods' rates), Online Appendix O.2 (eta), O.3 (Table O.9) and O.4 (Markov duopoly); needs `r02` and `r12` first | | 2 |
| `r14_reference_groups.py` | Section 4.2 and Online Appendix O.2 (Table O.1: ages up to 40 relative to 21-40, and 31-40), Section 5.1 (90% band of the contest's effect, 5.2 to 14.0 points), Section 5.3 and Table O.9 (the fall of the rate without marketing); writes `output/reference_groups.csv` | | 4 |
| `polish_v6.py` | Sections 1, 4.2, 4.4, 5.1, 5.3 and 5.4, Table 1 (bands over 4,000 draws, advertising-only cost), Online Appendix O.2 (Tables O.4 eta with the continuous cutoffs, O.5 newborn firm, O.6 what identifies alpha) and O.4 (welfare with advertising only, tax recoveries, the ceiling of the markup); writes `output/polish_v6.json`, read by the checks of the notebook | | 20 |


## Modules
- `jmp_baseline.py`: the baseline of the paper, x 0.79, delta 0.017, alpha 0.62, theta 2.66, beta 0.99, the covariance of the estimates and draws from it. Every implied number in the paper is computed at these rounded values.
- `jmp_loyal.py`: the model (steady states, paths of an industry and of a firm, balanced growth).
- `jmp_within.py`: estimation from changes within firms (sample, regressions with firm and industry-year effects, moments, GMM, the instrumented slope, the checks by age at listing).
- `jmp_estimate.py`: the profile across cohorts of SEC filers and its GMM (Online Appendix O.2.2).
- `jmp_tax.py`, `jmp_data.py`, `jmp_figures.py`, `jmp_listed.py`, `jmp_demand.py`, `jmp_tests16.py`, `jmp_sg.py`: tax data, listed firms, figures and the other tests.

## Data
The inputs and how to obtain the licensed ones are described in the README at the root of the package. The scripts read the Compustat
ratios and industry groups (`data/firms_public/`), the founding years of initial public offerings (`data/ritter/`), the tax data
(`data/irs/`), the SEC data (`data/sec/`), the rates (`data/rates_raw_r24/`), the concentration ratios (`data/census/`) and, in part 7
of `r04`, the product-market estimates of Atalay et al. (`data/dopper/tables/`).

## Section numbers
Some scripts print the section numbers of an earlier version of the paper; the table above gives their place in the paper and the online appendix.
