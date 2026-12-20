"""Founding years of U.S. IPOs (Jay Ritter's IPO-age.xlsx, 1975-2026) to data/ritter/ipo_founding.csv.
Usage, from the root of the package:  python -I build/prep_ritter.py <IPO-age.xlsx> data/ritter/ipo_founding.csv"""
import sys, site
sys.path.append(site.getusersitepackages())
import pandas as pd
src, out = sys.argv[1], sys.argv[2]
df = pd.read_excel(src, sheet_name=0)
df = df.iloc[:, :12]
df.columns = ["offer_date", "name", "ticker", "cusip", "adr", "vc", "dual", "shares", "internet", "permno", "founding", "rollup"]
df = df[pd.to_numeric(df.offer_date, errors="coerce").notna()].copy()
df["offer_date"] = pd.to_datetime(df.offer_date.astype(int).astype(str), format="%Y%m%d", errors="coerce")
df["offer_year"] = df.offer_date.dt.year
df["founding"] = pd.to_numeric(df.founding, errors="coerce")
df["age_at_ipo"] = df.offer_year - df.founding
df = df[["offer_date", "offer_year", "name", "ticker", "cusip", "permno", "founding", "age_at_ipo", "adr", "rollup"]]
df.to_csv(out, index=False)
print(df.shape)
print(df.groupby(pd.cut(df.offer_year, [1974, 1984, 1992, 1996, 2003, 2010, 2017, 2026])).age_at_ipo.describe())
