"""The industry groups of the Compustat sample (data/firms_public/cz_industry_ids.parquet), rebuilt from the data on disk, and the
steps from the founding years of Ritter's file to the estimation sample of Section 4.1.

The groups were first built by data/scripts_round14/cz_industry.py from the monthly signal file of Chen and Zimmermann (release
2026.10, about 3 GB, not kept). The December value of a year of the signal Herf (Hou and Robinson 2006: the Herfindahl index of sales
within the firm's three-digit SIC industry) is in data/firms_public/cz_firmyear.parquet, with the same data year (the December file of
year Y holds the accounts of Y - 1), so the groups can be rebuilt exactly from it:
  1. a cell is the firms that share the same value of Herf (to ten decimals) in a data year: a three-digit SIC industry, identified
     by its concentration index; cells with Herf missing or at least 0.999 (one firm) and cells of fewer than three firms are dropped;
  2. cells are linked from one year to the next when at least two firms, and at least half of the smaller cell, move together
     (union-find), so that an industry keeps its identifier over years; the identifiers are the sorted roots.
Run from the notebook folder:  python -I replication/r00_industry_groups.py [--write]  (--write replaces cz_industry_ids.parquet; the file is
written if it does not exist)."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); os.chdir(ROOT)
import warnings; warnings.filterwarnings("ignore")
import numpy as np, pandas as pd

DATA = os.path.join(ROOT, "..", "data")


def build(x):
    m = x[["permno", "year", "Herf"]].copy()
    m = m[m.Herf.notna() & (m.Herf < 0.999)]
    m["cell"] = m.year.astype(str) + "_" + m.Herf.round(10).astype(str)
    m = m[m.groupby("cell").permno.transform("size") >= 3]
    members = m.groupby("cell").permno.apply(set)
    cyear = m.groupby("cell").year.first()
    parent = {c: c for c in members.index}

    def find(c):
        while parent[c] != c:
            parent[c] = parent[parent[c]]; c = parent[c]
        return c
    by_year = {y: list(cyear[cyear == y].index) for y in sorted(cyear.unique())}
    for y in sorted(by_year)[:-1]:
        if y + 1 not in by_year:
            continue
        nxt = m[m.year == y + 1].set_index("permno").cell
        for c in by_year[y]:
            f = [p for p in members[c] if p in nxt.index]
            if not f:
                continue
            cnt = nxt.loc[f].value_counts()
            c2, k = cnt.index[0], cnt.iloc[0]
            if k >= 2 and k >= 0.5 * min(len(members[c]), len(members[c2])):
                parent[find(c2)] = find(c)
    m["ind"] = m.cell.map(find)
    ids = {k: i for i, k in enumerate(sorted(m.ind.unique()))}
    m["ind"] = m.ind.map(ids).astype("int64")
    return m[["permno", "year", "ind"]].reset_index(drop=True), len(members)


if __name__ == "__main__":
    x = pd.read_parquet(os.path.join(DATA, "firms_public", "cz_firmyear.parquet"))
    new, ncells = build(x)
    print(f"== Rebuilt: {ncells} cells, {new.ind.nunique()} industries, {len(new)} firm-years of {new.permno.nunique()} firms, data years {new.year.min()}-{new.year.max()}")
    IDS = os.path.join(DATA, "firms_public", "cz_industry_ids.parquet")
    if not os.path.exists(IDS):                      # first run after rebuilding the Compustat ratios (see the README): write the groups
        new.to_parquet(IDS); print(f"   {IDS} did not exist: written")
    old = pd.read_parquet(IDS)
    a = old.merge(new, on=["permno", "year"], how="outer", suffixes=("_file", "_new"), indicator=True)
    same_rows = (a._merge == "both").all()
    both = a[a._merge == "both"]
    same_ids = bool((both.ind_file == both.ind_new).all())
    # same partition within years, whatever the labels
    pairs = both.groupby(["year", "ind_file"]).ind_new.nunique().max() == 1 and both.groupby(["year", "ind_new"]).ind_file.nunique().max() == 1
    print(f"   against data/firms_public/cz_industry_ids.parquet ({len(old)} firm-years, {old.ind.nunique()} industries): same firm-years {same_rows}, "
          f"same identifiers {same_ids}, same industries within every year {pairs}")
    if "--write" in sys.argv:
        new.to_parquet(os.path.join(DATA, "firms_public", "cz_industry_ids.parquet")); print("   written")

    print("\n== Firms with a founding year: from Ritter's file to the estimation sample (Section 4.1)")
    r = pd.read_csv(os.path.join(DATA, "ritter", "ipo_founding.csv")); r["permno"] = pd.to_numeric(r.permno, errors="coerce")
    r = r[r.permno.notna() & r.founding.between(1600, 2030)].sort_values("offer_date").drop_duplicates("permno")
    F = set(r.permno.astype(int)); inC = x[x.permno.isin(F)]
    print(f"   founding years for {len(F)} CRSP numbers; in the Compustat ratios {inC.permno.nunique()}")
    g = inC.merge(new, on=["permno", "year"], how="left")
    ever = g.groupby("permno").ind.apply(lambda s: s.notna().any())
    lost = set(ever[~ever].index)
    L = inC[inC.permno.isin(lost)].copy()
    herf_any = L.groupby("permno").Herf.apply(lambda s: s.notna().any())
    # why firms that have Herf are never in a group: a cell of one or two firms, or Herf >= 0.999
    Lh = L[L.permno.isin(herf_any[herf_any].index) & L.Herf.notna()].copy()
    Lh["cell"] = Lh.year.astype(str) + "_" + Lh.Herf.round(10).astype(str)
    allc = x[x.Herf.notna()].assign(cell=lambda d: d.year.astype(str) + "_" + d.Herf.round(10).astype(str)).groupby("cell").permno.size()
    Lh["size"] = Lh.cell.map(allc)
    why = Lh.groupby("permno").agg(mono=("Herf", lambda s: (s >= 0.999).all()), small=("size", lambda s: (s < 3).all()))
    acc = L.groupby("permno")[["gm", "sga_xrd"]].apply(lambda d: d.notna().any().any())
    print(f"   never in an industry group: {len(lost)} firms; of them {int((~herf_any).sum())} never have the concentration index (no Compustat accounts in the signal file: "
          f"{int((~acc.reindex(list(herf_any[~herf_any].index)).fillna(False)).sum())} of these have neither a gross margin nor SG&A), "
          f"{int(herf_any.sum())} have it only in cells of one or two firms or with Herf of 0.999 or more ({int(why.small.sum())} small cells only, {int(why.mono.sum())} one-firm industries only)")
    kept = set(ever[ever].index)
    k1 = g[g.permno.isin(kept) & g.ind.notna()]
    k2 = k1[k1.year.between(1980, 2024)]
    fy = r.set_index("permno").founding
    k3 = k2[k2.year - k2.permno.map(fy) >= 0]
    print(f"   with an industry in some year {len(kept)} firms; in data years 1980-2024 {k2.permno.nunique()}; at ages 0 or more {k3.permno.nunique()} (the 8,119 of Section 4.1)")
    print("\ndone: r00_industry_groups")
