# Customer Contests and the Life Cycle of Markups

Replication package for the paper by Aram Grigoryan: the code, the digitized tax tables and the public data, with instructions for
the licensed data.

## Contents
- `notebook/`: the code. `jmp_simulation.ipynb` runs the scripts of `notebook/replication/` in the order of the paper and checks the
  headline numbers at the end; it is saved with the output of the run behind the paper. `notebook/replication/README.md` maps every
  script to the sections, tables and figures it produces; `notebook/replication/output/` holds the logs and intermediate files of
  that run; `notebook/figures/` the figures.
- `build/`: the scripts that build the licensed inputs from their sources (below).
- `data/`: the inputs that can be shared.
  - `irs/`: corporation income statements by industry, Statistics of Income of the Internal Revenue Service. The tables of
    1978-1993 exist only as scanned reports and were digitized by the author (`irs_ocr_panel_long.csv`); 1994-2023 come from the
    published tables (`irs_t6_1994_2003.csv`, `irs_minor_2000_2023.csv`); `irs_sic_analysis.csv` is the 1978-1997 panel.
  - `sec/`: annual reports of U.S. listed firms, fiscal years 2009-2024, from the Financial Statement Data Sets and XBRL frames of the
    Securities and Exchange Commission (`sec_all_industries.csv`, `raw_r23_frames/`), the date of each filer's first electronic filing
    (`sec_first_filing.csv`), filers' former names (`fsds_names.csv`) and mentions of App Tracking Transparency in filings
    (`att/att_mentions.json`).
  - `rates_raw_r24/`: ten-year Treasury yield and consumer price index (FRED, Federal Reserve Bank of St. Louis).
  - `census/cr4_soi.csv`: four-firm concentration ratios of the Economic Censuses 2002-2022, matched to the industries of the tax data.

## Licensed and third-party data (not included)
Firm-level files built from Compustat and CRSP, and data compiled by other authors, are not redistributed. To rebuild them, from the
root of the package:

1. **Compustat ratios of listed firms, 1980-2024** (`data/firms_public/cz_firmyear.parquet`). Download `Predictors.parquet` and
   `Placebos.parquet` of the firm-level signals of Chen and Zimmermann, "Open Source Cross-Sectional Asset Pricing" (release 2026.10,
   https://www.openassetpricing.com), and run
   `python -I build/cz_panel.py Predictors.parquet Placebos.parquet data/firms_public/cz_firmyear.parquet`.
2. **Industry groups** (`data/firms_public/cz_industry_ids.parquet`): from `notebook/`, run `python -I replication/r00_industry_groups.py`,
   which builds them from the ratios and writes the file when it does not exist.
3. **Founding years of U.S. initial public offerings** (`data/ritter/ipo_founding.csv`). Download `IPO-age.xlsx`, Jay R. Ritter's
   "Founding dates for firms going public in the U.S. during 1975-2025" (https://site.warrington.ufl.edu/ritter/ipo-data/), and run
   `python -I build/prep_ritter.py IPO-age.xlsx data/ritter/ipo_founding.csv`.
4. **Match of SEC filers to those founding years** (`data/ritter/sec_ritter_match.csv`): run
   `python -I build/match_ritter.py data/ritter/ipo_founding.csv data/sec/sec_first_filing.csv data/sec/sec_all_industries.csv data/sec/fsds_names.csv data/ritter/sec_ritter_match.csv`.
5. **Price elasticities and markups by product market** (`data/dopper/tables/atalay_elasticities.csv`, `atalay_markups.csv`; used only
   by part 7 of `r04`, a test in Online Appendix O.2.3): the category estimates of Atalay, Frost, Sorensen, Sullivan and Zhu (2026),
   Nielsen 2006-2018, one row per product market, with columns `market,e2006,e2010,e2014,e2018,ew2006,ew2010,ew2014,ew2018` and
   `market,med2006,medw2006,mean2006,meanw2006,med2018,medw2018,mean2018,meanw2018`.

On the versions named above, steps 1, 3 and 4 reproduce the files used in the paper exactly.

## How to run
```
python3.12 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cd notebook
python replication/build_notebook.py
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=-1 jmp_simulation.ipynb
```
The full run takes about an hour; `r02` and `r10` fit in parallel processes. A single script runs from `notebook/` with
`python -I replication/<script>.py`. Without the licensed data, `r01` (the model), `r03` (the tax data), `r11` (selling against general
and administrative expenses) and `r13` (rates) run as they are; the other scripts need the files of steps 1-4, and `r04` also those of
step 5. `r10` and `r13` read intermediate files that `r02` and `r12` write to `notebook/replication/output/`; those of the run behind
the paper are included.
