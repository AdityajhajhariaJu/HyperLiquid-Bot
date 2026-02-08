""" Market Data Feed Module
=======================
Handles all market data retrieval from Hyperliquid:
- OHLCV candle data (multiple timeframes)
- Real-time orderbook snapshots
- Funding rates
- Account state (positions, balances)

Uses the Hyperliquid Python SDK for REST calls.
"""

import time
from typing import Optional, Dict

import pandas as pd
from loguru import logger

try:
    from hyperliquid.info import Info
    from hyperliquid.utils import constants
except ImportError:
    logger.warning(
        "hyperliquid SDK not installed. Install via: pip install hyperliquid-python-sdk"
    )
    Info = None
    constants = None


class MarketDataFeed:
    """Provides unified access to Hyperliquid market data."""

    INTERVAL_MAP = {
        "1m": 60,
        "3m": 180,
        "5m": 300,
        "15m": 900,
        "30m": 1800,
        "1h": 3600,
        "4h": 14400,
        "1d": 86400,
    }

    def __init__(self, config: dict):
        self.config = config
        self.use_testnet = config["api"].get("use_testnet", True)

        if self.use_testnet:
            base_url = config["api"].get(
                "testnet_url", constants.TESTNET_API_URL if constants else ""
            )
        else:
            base_url = config["api"].get(
                "mainnet_url", constants.MAINNET_API_URL if constants else ""
            )

        if Info is not None:
            self.info = Info(base_url, skip_ws=True)
        else:
            self.info = None
            logger.error("Hyperliquid SDK not available — data feed will not function.")

        self._cache: Dict[str, object] = {}
        self._cache_ttl: Dict[str, float] = {}

    # ------------------------------------------------------------------
    # OHLCV
    # ------------------------------------------------------------------
    def get_candles(self, symbol: str, interval: str = "5m", limit: int = 200) -> pd.DataFrame:
        cache_key = f"candles_{symbol}_{interval}"
        cached = self._get_cached(
            cache_key, ttl=self.INTERVAL_MAP.get(interval, 300) // 2
        )
        if cached is not None:
            return cached

        try:
            interval_seconds = self.INTERVAL_MAP.get(interval, 300)
            start_time = int((time.time() - interval_seconds * limit) * 1000)
            end_time = int(time.time() * 1000)

            raw = self.info.candles_snapshot(symbol, interval, start_time, end_time)
            if not raw:
                logger.warning(f"No candle data returned for {symbol} @ {interval}")
                return pd.DataFrame()

            df = pd.DataFrame(raw)
            df = df.rename(
                columns={
                    "t": "timestamp",
                    "o": "open",
                    "h": "high",
                    "l": "low",
                    "c": "close",
                    "v": "volume",
                }
            )
            for col in ["open", "high", "low", "close", "volume"]:
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors="coerce")
            if "timestamp" in df.columns:
                df["timestamp"] = pd.to_datetime(df["timestamp"], unit="ms")
            df = df[["timestamp", "open", "high", "low", "close", "volume"]].dropna()
            df = df.sort_values("timestamp").reset_index(drop=True)

            self._set_cache(cache_key, df)
            return df
        except Exception as e:
            logger.error(f"Error fetching candles for {symbol}: {e}")
            return pd.DataFrame()

    # ------------------------------------------------------------------
    # Orderbook
    # ------------------------------------------------------------------
    def get_orderbook(self, symbol: str) -> dict:
        try:
            book = self.info.l2_snapshot(symbol)
            return {
                "bids": [[float(p["px"]), float(p["sz"])] for p in book.get("levels", [[]])[0]],
                "asks": [[float(p["px"]), float(p["sz"])] for p in book.get("levels", [[]])[1]],
            }
        except Exception as e:
            logger.error(f"Error fetching orderbook for {symbol}: {e}")
            return {"bids": [], "asks": []}

    def get_mid_price(self, symbol: str) -> Optional[float]:
        book = self.get_orderbook(symbol)
        if book["bids"] and book["asks"]:
            return (book["bids"][0][0] + book["asks"][0][0]) / 2
        return None

    def get_all_mids(self) -> dict:
        try:
            mids = self.info.all_mids()
            return {k: float(v) for k, v in mids.items()}
        except Exception as e:
            logger.error(f"Error fetching all mids: {e}")
            return {}

    # ------------------------------------------------------------------
    # Funding & Account
    # ------------------------------------------------------------------
    def get_funding_rate(self, symbol: str) -> Optional[float]:
        try:
            meta = self.info.meta()
            for asset in meta.get("universe", []):
                if asset.get("name") == symbol:
                    return float(asset.get("funding", 0))
            return None
        except Exception as e:
            logger.error(f"Error fetching funding rate for {symbol}: {e}")
            return None

    def get_account_state(self, address: str) -> dict:
        try:
            return self.info.user_state(address)
        except Exception as e:
            logger.error(f"Error fetching account state: {e}")
            return {}

    def get_equity(self, address: str) -> float:
        state = self.get_account_state(address)
        try:
            return float(state.get("marginSummary", {}).get("accountValue", 0))
        except (TypeError, ValueError):
            return 0.0

    def get_open_positions(self, address: str) -> list:
        state = self.get_account_state(address)
        positions = []
        for pos in state.get("assetPositions", []):
            p = pos.get("position", {})
            size = float(p.get("szi", 0))
            if size != 0:
                positions.append(
                    {
                        "symbol": p.get("coin", ""),
                        "size": size,
                        "entry_price": float(p.get("entryPx", 0)),
                        "unrealized_pnl": float(p.get("unrealizedPnl", 0)),
                        "leverage": float(p.get("leverage", {}).get("value", 1)),
                        "liquidation_price": float(p.get("liquidationPx", 0) or 0),
                        "side": "long" if size > 0 else "short",
                    }
                )
        return positions

    # ------------------------------------------------------------------
    # Cache helpers
    # ------------------------------------------------------------------
    def _get_cached(self, key: str, ttl: int = 60):
        if key in self._cache and key in self._cache_ttl:
            if time.time() - self._cache_ttl[key] < ttl:
                return self._cache[key]
        return None

    def _set_cache(self, key: str, value):
        self._cache[key] = value
        self._cache_ttl[key] = time.time()
