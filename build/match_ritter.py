"""Match SEC filers (CIK) to Ritter's IPOs by normalized name, with the first EDGAR filing as a check.
Usage, from the root of the package:
  python -I build/match_ritter.py data/ritter/ipo_founding.csv data/sec/sec_first_filing.csv data/sec/sec_all_industries.csv \
      data/sec/fsds_names.csv data/ritter/sec_ritter_match.csv
data/sec/fsds_names.csv: the filers' names and former names (columns cik, name, former) of the quarterly sub.txt files of the SEC
Financial Statement Data Sets, 2009-2025."""
import sys, site, re, glob
sys.path.append(site.getusersitepackages())
import pandas as pd, numpy as np
ipo_p, ff_p, all_p, names_p, out_p = sys.argv[1:6]
STOP = {"INC", "CORP", "CORPORATION", "CO", "COMPANY", "LTD", "LIMITED", "HOLDINGS", "HOLDING", "GROUP", "THE", "PLC",
        "LLC", "LP", "INCORPORATED", "HLDGS", "HLDG", "INTL", "INTERNATIONAL", "NV", "SA", "AG", "DE", "NEW", "CL", "A", "COS"}
def norm(s):
    s = re.sub(r"[^A-Z0-9 ]", " ", str(s).upper().replace("&", " AND "))
    w = [t for t in s.split() if t not in STOP]
    return " ".join(w)
ipo = pd.read_csv(ipo_p, parse_dates=["offer_date"])
ipo = ipo[ipo.founding.between(1600, 2030) & (ipo.age_at_ipo >= 0)].copy()
ipo["key"] = ipo.name.map(norm)
ff = pd.read_csv(ff_p)
ff["first_year"] = pd.to_datetime(ff.first_filing).dt.year
names = ff[["cik", "name"]].copy()
# former names from the Financial Statement Data Sets
fs = pd.read_csv(names_p, dtype=str).drop_duplicates()
fs["cik"] = pd.to_numeric(fs.cik, errors="coerce")
alln = pd.concat([names, fs[["cik", "name"]], fs[["cik", "former"]].rename(columns={"former": "name"})]).dropna().drop_duplicates()
alln["key"] = alln.name.map(norm)
alln = alln[alln.key.str.len() >= 3]
sample = pd.read_csv(all_p, usecols=["cik"]).cik.unique()
alln = alln[alln.cik.isin(sample)]
# exact key match first; then prefix match on the first 15 characters (Ritter truncates long names)
m1 = alln.merge(ipo[["key", "offer_year", "founding", "age_at_ipo", "name"]].rename(columns={"name": "ipo_name"}), on="key")
ipo["k15"] = ipo.key.str[:15]; alln["k15"] = alln.key.str[:15]
m2 = alln.merge(ipo[["k15", "offer_year", "founding", "age_at_ipo", "name"]].rename(columns={"name": "ipo_name"}), on="k15")
m = pd.concat([m1.assign(how="exact"), m2.assign(how="prefix")]).drop_duplicates(["cik", "offer_year", "founding"])
m = m.merge(ff[["cik", "first_year"]], on="cik", how="left")
# plausibility: the first electronic filing comes no more than 3 years before the IPO and, for IPOs after 1996, at most 1 year after
m["lag"] = m.first_year - m.offer_year
post = m.offer_year >= 1997
m = m[(m.lag >= -3) & ((post & (m.lag <= 1)) | (~post & (m.first_year <= 1996)))]
# one IPO per firm: the closest one, exact matches first
m["rank"] = (m.how != "exact").astype(int)
m = m.sort_values(["cik", "rank", "lag"], key=lambda c: c.abs() if c.name == "lag" else c).drop_duplicates("cik")
m[["cik", "name", "ipo_name", "offer_year", "founding", "age_at_ipo", "first_year", "how"]].to_csv(out_p, index=False)
print("matched firms:", len(m), "of", len(sample))
print(m.groupby(m.first_year <= 1996).age_at_ipo.describe())
print(m.sample(15, random_state=1)[["name", "ipo_name", "offer_year", "first_year", "founding"]].to_string())
