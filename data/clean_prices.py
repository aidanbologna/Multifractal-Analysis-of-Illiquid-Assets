"""
Clean the Fidelity price files (Section 4.2).

Put this script and sample_stocks.csv in the AllPriceInfo folder, next to
PriceHistory, and run:   python clean_prices.py

Reads    PriceHistory/<group>/<TICKER>.csv      the files as downloaded
Writes   CleanPrices/<group>/<TICKER>.csv       Date, Close, Filled
         CleanPrices/cleaning_log.csv           what was changed, stock by stock

The original files are never changed. The cleaned files load in the MFDFA code
without edits, because the price column is still called "Close".

Steps
  1. Keep only stocks that sample_stocks.csv does not mark "drop".
  2. End every series on 2026-03-30. The last downloaded row was a midday price.
  3. Fill days that have no row with the previous close (a zero-return day).
  4. Correct payouts that Fidelity's prices show as crashes or jumps: ten special
     dividends, and SITC's spin-off of Curbline.
"""
from pathlib import Path
import sys

import pandas as pd

HERE = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parent
PRICES = HERE / "PriceHistory"
STOCKS = HERE / "sample_stocks.csv"
OUT = HERE / "CleanPrices"

LAST_DAY = "2026-03-30"
CALENDAR_STOCK = "AAPL"               # trades every day, so its dates are the calendar

# {ticker: [(first day without the payout, what the day-before close is worth
#            once the payout is taken out)]}, oldest first.
# A number means "subtract this many dollars from the close in the file".
# ("set", x) means "the close in the file is wrong, use x instead".
PAYOUTS = {
    "CIX":  [("2022-08-19", 1.75), ("2024-08-19", 2.00), ("2025-08-18", 1.00)],
    "MBI":  [("2023-12-26", 8.00)],
    "SITC": [
        # SITC closed at $60.50, then gave out two Curbline shares worth $22.29 each.
        ("2024-10-01", ("set", 60.50 - 2 * 22.29)),
        ("2025-06-30", 1.50), ("2025-09-02", 3.25),
        ("2025-10-31", 1.00), ("2025-12-15", 1.00),
    ],
    "WEYS": [("2024-11-18", 2.00), ("2025-11-17", 2.00)],
}

GROUP = {
    "nano-cap": "NanoCap",
    "micro-cap": "MicroCap",
    "small-cap (above $300M)": "SmallCap",
    "large-cap control": "LargeCap",
}


def read_close(path):
    """Return the Close column as numbers, indexed by trading day."""
    df = pd.read_csv(path)
    day = pd.to_datetime(df["Date"], utc=True).dt.strftime("%Y-%m-%d")
    close = pd.to_numeric(df["Close"].astype(str).str.replace(",", "", regex=False))
    return pd.Series(close.values, index=day.values, name="Close")


def correct_payouts(close, payouts):
    """Rescale earlier prices so the payout itself is not counted as a return."""
    for day, change in payouts:
        i = close.index.get_loc(day)
        before = close.iloc[i - 1]
        fair = change[1] if isinstance(change, tuple) else before - change
        close.iloc[:i] *= fair / before
    return close


def main():
    files = {p.stem: p for p in PRICES.rglob("*.csv")}
    stocks = pd.read_csv(STOCKS)
    stocks = stocks[~stocks["suggested_label"].str.startswith("drop")]

    calendar = [d for d in read_close(files[CALENDAR_STOCK]).index if d <= LAST_DAY]
    log = []

    for ticker, label in zip(stocks["ticker"], stocks["suggested_label"]):
        raw = read_close(files[ticker])
        kept = raw[raw.index <= LAST_DAY]

        # Same calendar for every stock. A missing day repeats the last close.
        close = kept.reindex([d for d in calendar if d >= kept.index[0]])
        filled = close.isna()
        close = correct_payouts(close.ffill(), PAYOUTS.get(ticker, []))

        folder = OUT / GROUP[label]
        folder.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {"Date": close.index, "Close": close.round(6).values, "Filled": filled.astype(int).values}
        ).to_csv(folder / f"{ticker}.csv", index=False)

        log.append(
            {
                "ticker": ticker,
                "group": GROUP[label],
                "first_day": close.index[0],
                "last_day": close.index[-1],
                "rows_downloaded": len(raw),
                "rows_cut_at_end": len(raw) - len(kept),
                "days_filled": int(filled.sum()),
                "payouts_corrected": len(PAYOUTS.get(ticker, [])),
                "prices": len(close),
                "returns": len(close) - 1,
            }
        )

    log = pd.DataFrame(log)
    log.to_csv(OUT / "cleaning_log.csv", index=False)
    summary = log.groupby("group").agg(
        stocks=("ticker", "count"),
        fewest_prices=("prices", "min"),
        most_prices=("prices", "max"),
        days_filled=("days_filled", "sum"),
        payouts_corrected=("payouts_corrected", "sum"),
    )
    print(summary.to_string())
    print(f"\n{len(log)} cleaned files written to {OUT}")


if __name__ == "__main__":
    main()
