"""Figure 1: S&P 500 daily returns in 2020. Reads --csv (Date, Close) or downloads ^GSPC with yfinance."""
import argparse, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser()
ap.add_argument("--csv", default=None)
ap.add_argument("--out", default="covidReturns.png")
a = ap.parse_args()

if a.csv:
    sp = pd.read_csv(a.csv, parse_dates=["Date"]).set_index("Date")
else:
    import yfinance as yf
    sp = yf.download("^GSPC", start="2020-01-01", end="2020-12-31", auto_adjust=False, progress=False)
    if isinstance(sp.columns, pd.MultiIndex):
        sp.columns = sp.columns.get_level_values(0)
    sp.to_csv(os.path.splitext(a.out)[0] + "_data.csv")
sp = sp.sort_index()
sp["returns"] = sp["Close"].pct_change()
sp = sp.dropna(subset=["returns"])

plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 400, "savefig.bbox": "tight"})
fig, ax = plt.subplots(figsize=(4.7, 2.4), layout="constrained")
ax.bar(sp.index, sp["returns"], color="steelblue", width=1, alpha=0.8)
ax.axvline(pd.Timestamp("2020-02-20"), color="#B2182B", linestyle=(0, (4, 2)), lw=0.9, label="Crash begins (Feb 20)")
ax.axvline(pd.Timestamp("2020-03-23"), color="#1B5E20", linestyle=(0, (1, 1.5)), lw=1.1, label="Market bottom (Mar 23)")
ax.set_xlabel("Date (2020)")
ax.set_ylabel("Daily return")
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
ax.xaxis.set_major_locator(matplotlib.dates.MonthLocator(bymonth=[1, 3, 5, 7, 9, 11]))
ax.xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b"))
ax.margins(x=0.01)
ax.legend(loc="upper right", frameon=False)
fig.savefig(a.out)
print("wrote", a.out, "| largest fall %.1f%% on %s, largest gain %.1f%% on %s" % (100 * sp.returns.min(), sp.returns.idxmin().date(), 100 * sp.returns.max(), sp.returns.idxmax().date()))
