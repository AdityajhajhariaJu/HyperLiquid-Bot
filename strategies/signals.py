""" Trading Strategies Module
=========================
Implements four core strategies, each producing a Signal dict:

    {
        "symbol": str,
        "action": "buy" | "sell" | "hold",
        "strength": float (0.0 - 1.0),
        "strategy": str,
        "reason": str,
    }

Strategies:
 1. EMA Crossover — trend following with volume confirmation
 2. RSI Mean Reversion — counter-trend with trend filter
 3. Bollinger Band Breakout — volatility expansion entries
 4. VWAP Reversion — institutional mean-reversion
"""

import pandas as pd
from loguru import logger

from utils.indicators import (
    ema,
    rsi,
    bollinger_bands,
    vwap,
    volume_sma,
)


class BaseStrategy:
    """Base class for all strategies."""

    name: str = "base"

    def __init__(self, params: dict):
        self.params = params
        self.enabled = params.get("enabled", True)
        self.weight = params.get("weight", 0.25)
        self.timeframe = params.get("timeframe", "5m")
        self.assets = params.get("assets", [])

    def generate_signal(self, symbol: str, df: pd.DataFrame) -> dict:
        return {
            "symbol": symbol,
            "action": "hold",
            "strength": 0.0,
            "strategy": self.name,
            "reason": "",
        }

    def _hold(self, symbol: str, reason: str = "") -> dict:
        return {
            "symbol": symbol,
            "action": "hold",
            "strength": 0.0,
            "strategy": self.name,
            "reason": reason,
        }

    def _signal(self, symbol: str, action: str, strength: float, reason: str) -> dict:
        return {
            "symbol": symbol,
            "action": action,
            "strength": max(0.0, min(strength, 1.0)),
            "strategy": self.name,
            "reason": reason,
        }


# ------------------------------------------------------------------
# EMA Crossover
# ------------------------------------------------------------------


class EMACrossoverStrategy(BaseStrategy):
    name = "ema_crossover"

    def generate_signal(self, symbol: str, df: pd.DataFrame) -> dict:
        if len(df) < 50:
            return self._hold(symbol, "Insufficient data")

        fast_p = self.params.get("fast_period", 9)
        slow_p = self.params.get("slow_period", 21)
        vol_threshold = self.params.get("volume_threshold", 1.5)
        use_volume = self.params.get("volume_confirmation", True)

        close = df["close"]
        fast = ema(close, fast_p)
        slow = ema(close, slow_p)

        curr_fast = fast.iloc[-1]
        curr_slow = slow.iloc[-1]
        prev_fast = fast.iloc[-2]
        prev_slow = slow.iloc[-2]

        vol_avg = volume_sma(df, 20).iloc[-1]
        curr_vol = df["volume"].iloc[-1]
        volume_ok = (not use_volume) or (curr_vol > vol_avg * vol_threshold)

        gap_pct = abs(curr_fast - curr_slow) / curr_slow if curr_slow > 0 else 0.0
        strength = min(gap_pct / 0.01, 1.0)

        if (
            prev_fast <= prev_slow
            and curr_fast > curr_slow
            and volume_ok
        ):
            return self._signal(
                symbol,
                "buy",
                strength,
                f"EMA bullish cross (fast={curr_fast:.2f} > slow={curr_slow:.2f}, vol={curr_vol:.0f})",
            )

        if (
            prev_fast >= prev_slow
            and curr_fast < curr_slow
            and volume_ok
        ):
            return self._signal(
                symbol,
                "sell",
                strength,
                f"EMA bearish cross (fast={curr_fast:.2f} < slow={curr_slow:.2f}, vol={curr_vol:.0f})",
            )

        return self._hold(symbol, "No crossover")


# ------------------------------------------------------------------
# RSI Mean Reversion
# ------------------------------------------------------------------


class RSIMeanReversionStrategy(BaseStrategy):
    name = "rsi_mean_reversion"

    def generate_signal(self, symbol: str, df: pd.DataFrame) -> dict:
        if len(df) < 60:
            return self._hold(symbol, "Insufficient data")

        rsi_period = self.params.get("rsi_period", 14)
        oversold = self.params.get("oversold", 30)
        overbought = self.params.get("overbought", 70)
        trend_period = self.params.get("trend_filter_period", 50)

        close = df["close"]
        rsi_vals = rsi(close, rsi_period)
        trend_ema = ema(close, trend_period)

        curr_rsi = rsi_vals.iloc[-1]
        curr_price = close.iloc[-1]
        curr_trend = trend_ema.iloc[-1]

        if pd.isna(curr_rsi):
            return self._hold(symbol, "RSI not ready")

        if curr_rsi <= oversold and curr_price > curr_trend:
            depth = (oversold - curr_rsi) / oversold
            strength = min(0.5 + depth, 1.0)
            return self._signal(
                symbol,
                "buy",
                strength,
                f"RSI oversold ({curr_rsi:.1f}) in uptrend (price={curr_price:.2f} > EMA={curr_trend:.2f})",
            )

        if curr_rsi >= overbought and curr_price < curr_trend:
            depth = (curr_rsi - overbought) / (100 - overbought)
            strength = min(0.5 + depth, 1.0)
            return self._signal(
                symbol,
                "sell",
                strength,
                f"RSI overbought ({curr_rsi:.1f}) in downtrend (price={curr_price:.2f} < EMA={curr_trend:.2f})",
            )

        return self._hold(symbol, f"RSI neutral ({curr_rsi:.1f})")


# ------------------------------------------------------------------
# Bollinger Breakout
# ------------------------------------------------------------------


class BollingerBreakoutStrategy(BaseStrategy):
    name = "bollinger_breakout"

    def generate_signal(self, symbol: str, df: pd.DataFrame) -> dict:
        if len(df) < 40:
            return self._hold(symbol, "Insufficient data")

        period = self.params.get("bb_period", 20)
        std_dev = self.params.get("bb_std", 2.0)
        confirm_candles = self.params.get("confirmation_candles", 2)

        close = df["close"]
        upper, middle, lower = bollinger_bands(close, period, std_dev)

        recent_closes = close.iloc[-confirm_candles:]
        recent_upper = upper.iloc[-confirm_candles:]
        recent_lower = lower.iloc[-confirm_candles:]

        bandwidth = (upper.iloc[-1] - lower.iloc[-1]) / middle.iloc[-1]
        strength = min(bandwidth / 0.06, 1.0)

        if all(recent_closes > recent_upper):
            return self._signal(
                symbol,
                "buy",
                strength,
                f"BB breakout UP ({confirm_candles} candles above upper band, BW={bandwidth:.3f})",
            )

        if all(recent_closes < recent_lower):
            return self._signal(
                symbol,
                "sell",
                strength,
                f"BB breakout DOWN ({confirm_candles} candles below lower band, BW={bandwidth:.3f})",
            )

        return self._hold(symbol, "Price within Bollinger Bands")


# ------------------------------------------------------------------
# VWAP Reversion
# ------------------------------------------------------------------


class VWAPReversionStrategy(BaseStrategy):
    name = "vwap_reversion"

    def generate_signal(self, symbol: str, df: pd.DataFrame) -> dict:
        if len(df) < 30:
            return self._hold(symbol, "Insufficient data")

        dev_threshold = self.params.get("deviation_threshold", 0.015)

        close = df["close"]
        vwap_vals = vwap(df)

        curr_price = close.iloc[-1]
        curr_vwap = vwap_vals.iloc[-1]

        if pd.isna(curr_vwap) or curr_vwap == 0:
            return self._hold(symbol, "VWAP not available")

        deviation = (curr_price - curr_vwap) / curr_vwap
        excess = abs(deviation) - dev_threshold
        if excess <= 0:
            return self._hold(symbol, f"Price near VWAP (dev={deviation:.4f})")

        strength = min(excess / dev_threshold, 1.0)

        if deviation < -dev_threshold:
            return self._signal(
                symbol,
                "buy",
                strength,
                f"Price below VWAP (dev={deviation:.4f}, VWAP={curr_vwap:.2f})",
            )

        if deviation > dev_threshold:
            return self._signal(
                symbol,
                "sell",
                strength,
                f"Price above VWAP (dev={deviation:.4f}, VWAP={curr_vwap:.2f})",
            )

        return self._hold(symbol, f"VWAP deviation too small ({deviation:.4f})")


STRATEGY_MAP = {
    "ema_crossover": EMACrossoverStrategy,
    "rsi_mean_reversion": RSIMeanReversionStrategy,
    "bollinger_breakout": BollingerBreakoutStrategy,
    "vwap_reversion": VWAPReversionStrategy,
}


def create_strategies(config: dict) -> list:
    """Instantiate all enabled strategies from configuration."""
    strategies = []
    for name, params in config.get("strategies", {}).items():
        if not params.get("enabled", True):
            continue
        cls = STRATEGY_MAP.get(name)
        if cls:
            strategies.append(cls(params))
            logger.info(
                f"Strategy loaded: {name} (weight={params.get('weight', 0.25)}, "
                f"assets={params.get('assets', [])})"
            )
        else:
            logger.warning(f"Unknown strategy: {name}")
    return strategies
