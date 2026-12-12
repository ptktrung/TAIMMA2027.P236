"""Step 1 of experiment v2. Computes six REAL profiling features for each of the eight UCI Online Retail
attributes in each of T=500 chronological windows. Output: real_profiles.npy with shape (500, 8, 6).
Features: 0 null ratio, 1 type mismatch rate, 2 distribution shift score, 3 cardinality ratio,
          4 latency change, 5 row drop rate.
Run from the Taimma.BDP root:  python Claude_Working/05_experiment_v2/extract_real_profiles.py"""
import numpy as np, pandas as pd, os
T = 500
COLS = ["InvoiceNo", "StockCode", "Description", "Quantity", "InvoiceDate", "UnitPrice", "CustomerID", "Country"]
df = pd.read_csv("Online_Retail.csv", dtype=str, low_memory=False)[COLS]
dt = pd.to_datetime(df["InvoiceDate"], errors="coerce")
q = pd.to_numeric(df["Quantity"], errors="coerce"); p = pd.to_numeric(df["UnitPrice"], errors="coerce")
invalid = pd.DataFrame({
    "InvoiceNo": ~df["InvoiceNo"].str.fullmatch(r"\d+", na=False),
    "StockCode": ~df["StockCode"].str.fullmatch(r"\d{5}[A-Za-z]{0,2}", na=False),
    "Description": df["Description"].str.contains(r"[a-z?]", na=False),
    "Quantity": q.isna() | (q <= 0),
    "InvoiceDate": dt.isna(),
    "UnitPrice": p.isna() | (p <= 0),
    "CustomerID": ~df["CustomerID"].str.fullmatch(r"\d+(\.0)?", na=False),
    "Country": df["Country"].eq("Unspecified"),
})
null = df.isna()
for c in COLS: invalid[c] = invalid[c] & ~null[c]
enc = pd.DataFrame({c: df[c].str.len().astype(float) for c in COLS})
enc["Quantity"] = q; enc["UnitPrice"] = p; enc["InvoiceDate"] = dt.dt.hour + dt.dt.minute / 60.0
idx = np.array_split(np.arange(len(df)), T)
out = np.zeros((T, 8, 6), dtype=np.float64); center = np.zeros((T, 8)); span = np.zeros(T)
for t, ix in enumerate(idx):
    n = len(ix)
    for j, c in enumerate(COLS):
        nu = null[c].values[ix].mean(); inv = invalid[c].values[ix].sum() / max(1, (~null[c].values[ix]).sum())
        out[t, j, 0] = nu; out[t, j, 1] = inv
        out[t, j, 3] = df[c].iloc[ix].nunique(dropna=True) / n
        out[t, j, 5] = (null[c].values[ix] | invalid[c].values[ix]).mean()
        center[t, j] = np.nanmedian(enc[c].values[ix])
    d = dt.iloc[ix]; span[t] = max((d.max() - d.min()).total_seconds() / 3600.0, 1e-3)
W = 20
for t in range(T):
    lo = max(0, t - W)
    if t == 0: continue
    mu = center[lo:t].mean(0); sd = center[lo:t].std(0) + 1e-6 + 0.05 * np.abs(mu)
    out[t, :, 2] = np.clip(np.abs(center[t] - mu) / sd, 0, 5) / 5.0
    out[t, :, 4] = np.clip(abs(np.log(span[t] / np.median(span[lo:t]))), 0, 3) / 3.0
np.save(os.path.join("Claude_Working", "05_experiment_v2", "real_profiles.npy"), out.astype(np.float32))
print("saved", out.shape); np.set_printoptions(precision=3, suppress=True)
print("mean per attribute x feature:\n", out.mean(0)); print("std:\n", out.std(0))
