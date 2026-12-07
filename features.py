import numpy as np
import pandas as pd


def compute_rsi(series: pd.Series, period: int = 14) -> float:
    delta = series.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    return float(rsi.iloc[-1]) if not pd.isna(rsi.iloc[-1]) else 50.0


def compute_atr(df: pd.DataFrame, period: int = 14) -> float:
    close = df["Close"]
    high = df["High"] if "High" in df else close
    low = df["Low"] if "Low" in df else close
    prev_close = close.shift(1)

    tr = pd.concat(
        [
            (high - low).abs(),
            (high - prev_close).abs(),
            (low - prev_close).abs(),
        ],
        axis=1,
    ).max(axis=1)
    atr = tr.ewm(alpha=1 / period, adjust=False).mean()
    val = atr.iloc[-1]
    return float(val) if not pd.isna(val) else float(close.iloc[-1] * 0.025)


def extract_features(
    hist_df: pd.DataFrame,
    tickers: list[str],
    benchmark: str,
    min_price_usd: float = 2.0,
    min_avg_vol: float = 100_000.0,
) -> dict:
    if hist_df.empty or not isinstance(hist_df.columns, pd.MultiIndex):
        return {"benchmark_chg": 0.0, "stocks": {}}

    level_0 = set(hist_df.columns.get_level_values(0))

    # Benchmark daily % change (QQQ / SPY)
    bench_chg = 0.0
    if benchmark in level_0:
        b_close = hist_df[benchmark]["Close"].dropna()
        if len(b_close) >= 2:
            bench_chg = float((b_close.iloc[-1] / b_close.iloc[-2] - 1) * 100)

    features = {}
    for sym in tickers:
        if sym not in level_0:
            continue

        df = hist_df[sym].dropna(subset=["Close", "Volume"])
        if len(df) < 50:
            continue

        close = df["Close"]
        vol = df["Volume"]

        curr_price = float(close.iloc[-1])
        prev_price = float(close.iloc[-2])
        avg_vol_20 = float(vol.rolling(20).mean().iloc[-1])

        # Liquidity & penny-stock guard for full INDmoney catalog sweeps
        if curr_price < min_price_usd or avg_vol_20 < min_avg_vol:
            continue

        day_chg_pct = ((curr_price / prev_price) - 1) * 100
        rel_strength_pct = day_chg_pct - bench_chg

        sma_50 = float(close.rolling(50).mean().iloc[-1])
        sma_200 = float(close.rolling(200).mean().iloc[-1]) if len(close) >= 200 else sma_50
        dist_50dma_pct = ((curr_price / sma_50) - 1) * 100

        rel_vol = float(vol.iloc[-1] / avg_vol_20) if avg_vol_20 > 0 else 1.0

        high_52w = float(close.max())
        drawdown_52w_pct = ((high_52w - curr_price) / high_52w) * 100

        atr_14 = compute_atr(df, period=14)
        atr_pct = (atr_14 / curr_price) * 100 if curr_price > 0 else 0.0

        features[sym] = {
            "price_usd": round(curr_price, 2),
            "day_chg_pct": round(day_chg_pct, 2),
            "rel_strength_pct": round(rel_strength_pct, 2),
            "above_200dma": curr_price > sma_200,
            "dist_50dma_pct": round(dist_50dma_pct, 2),
            "rel_vol": round(rel_vol, 2),
            "rsi_14": round(compute_rsi(close), 1),
            "drawdown_52w_pct": round(drawdown_52w_pct, 2),
            "atr_14": round(atr_14, 2),
            "atr_pct": round(atr_pct, 2),
        }

    return {"benchmark_chg": round(bench_chg, 2), "stocks": features}