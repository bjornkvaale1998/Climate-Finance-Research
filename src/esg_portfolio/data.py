from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from ib_insync import IB, Stock, util


def load_esg_scores(path: str | Path, year: int | None = None) -> pd.Series:
    esg = pd.read_csv(path, index_col=0)
    esg.index = esg.index.astype(int)
    if year is None:
        year = int(esg.index.max())
    scores = esg.loc[year]
    return scores[scores > 0].astype(float)


def log_returns(prices: pd.DataFrame) -> pd.DataFrame:
    return np.log(prices / prices.shift(1)).dropna(how="any")


def annualized_inputs(returns: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    return returns.mean().to_numpy() * 252.0, returns.cov().to_numpy() * 252.0


def align_prices_to_esg(prices: pd.DataFrame, esg_scores: pd.Series) -> tuple[pd.DataFrame, pd.Series]:
    cols = [c for c in prices.columns if c in esg_scores.index]
    return prices[cols].dropna(how="all"), esg_scores.loc[cols]


def download_adjusted_close_ibkr(
    tickers: list[str],
    duration: str = "2 Y",
    bar_size: str = "1 day",
    what_to_show: str = "TRADES",
    host: str = "127.0.0.1",
    port: int = 7497,
    client_id: int = 17,
    exchange: str = "SMART",
    currency: str = "USD",
    min_non_null: int = 2,
    pause_seconds: float = 0.35,
) -> tuple[pd.DataFrame, list[str]]:
    """Download close prices from IBKR one ticker at a time."""
    ib = IB()
    ib.connect(host, port, clientId=client_id, timeout=20)
    series = []
    failed = []
    try:
        for ticker in tickers:
            try:
                if not ib.isConnected():
                    ib.connect(host, port, clientId=client_id, timeout=20)
                contract = Stock(ticker, exchange, currency)
                qualified = ib.qualifyContracts(contract)
                if not qualified:
                    failed.append(ticker)
                    continue
                bars = ib.reqHistoricalData(
                    qualified[0],
                    endDateTime="",
                    durationStr=duration,
                    barSizeSetting=bar_size,
                    whatToShow=what_to_show,
                    useRTH=True,
                    formatDate=1,
                    keepUpToDate=False,
                )
                if not bars:
                    failed.append(ticker)
                    continue
                df = util.df(bars)
                close = df.set_index("date")["close"].rename(ticker)
                close.index = pd.to_datetime(close.index).tz_localize(None)
                if close.dropna().shape[0] < min_non_null:
                    failed.append(ticker)
                    continue
                series.append(close)
                ib.sleep(pause_seconds)
            except Exception:
                failed.append(ticker)
                ib.sleep(pause_seconds)
    finally:
        if ib.isConnected():
            ib.disconnect()
    prices = pd.concat(series, axis=1).sort_index() if series else pd.DataFrame()
    prices = prices.dropna(how="all")
    return prices, failed
