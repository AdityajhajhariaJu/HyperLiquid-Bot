""" Order Executor Module
=====================
Responsible for all interactions with Hyperliquid's trading API:
- Placing market and limit orders
- Setting leverage
- Cancelling orders
- Managing stop-loss and take-profit orders (via trigger orders)

All operations include retry logic with exponential backoff and detailed logging
for auditability.
"""

import time
import math
from typing import Optional, Literal

from loguru import logger

try:
    from hyperliquid.exchange import Exchange
    from hyperliquid.info import Info
    from hyperliquid.utils import constants
    from eth_account import Account
except ImportError:
    logger.warning("Required packages not installed.")
    Exchange = None
    Info = None
    constants = None
    Account = None


class OrderExecutor:
    """Handles order execution against Hyperliquid."""

    def __init__(self, config: dict):
        self.config = config
        self.max_leverage = config["trading"]["max_leverage"]
        self.max_retries = config["system"]["max_api_retries"]
        self.retry_delay = config["system"]["retry_base_delay"]
        self.slippage = config["trading"]["slippage_tolerance_pct"]

        self.assets_config = config.get("assets", {})

        self.exchange = None
        self.info = None
        self.address = None

        self._init_sdk()

    def _init_sdk(self):
        if Exchange is None or Account is None:
            logger.error("Hyperliquid SDK or eth_account not installed.")
            return

        private_key = self.config["api"]["private_key"]
        if private_key == "YOUR_PRIVATE_KEY_HERE":
            logger.error("Private key not configured! Update config.yaml.")
            return

        try:
            account = Account.from_key(private_key)
            self.address = account.address

            use_testnet = self.config["api"].get("use_testnet", True)
            base_url = (
                self.config["api"].get("testnet_url", constants.TESTNET_API_URL)
                if use_testnet
                else self.config["api"].get("mainnet_url", constants.MAINNET_API_URL)
            )

            self.exchange = Exchange(account, base_url)
            self.info = Info(base_url, skip_ws=True)

            env_label = "TESTNET" if use_testnet else "MAINNET"
            logger.info(
                f"Order executor initialized on {env_label} for {self.address}"
            )
        except Exception as e:
            logger.error(f"Failed to initialize Hyperliquid SDK: {e}")

    # ------------------------------------------------------------------
    # Leverage
    # ------------------------------------------------------------------
    def set_leverage(self, symbol: str, leverage: int, cross: bool = False) -> bool:
        asset_max = self.assets_config.get(symbol, {}).get(
            "max_leverage", self.max_leverage
        )
        effective_max = min(self.max_leverage, asset_max)
        leverage = min(max(leverage, 1), effective_max)

        try:
            result = self._retry(
                lambda: self.exchange.update_leverage(leverage, symbol, is_cross=cross)
            )
            logger.info(
                f"Leverage set to {leverage}x for {symbol} ({'cross' if cross else 'isolated'})"
            )
            return True
        except Exception as e:
            logger.error(f"Failed to set leverage for {symbol}: {e}")
            return False

    # ------------------------------------------------------------------
    # Market Orders
    # ------------------------------------------------------------------
    def place_market_order(
        self,
        symbol: str,
        side: Literal["buy", "sell"],
        size_usd: float,
        leverage: int = None,
        reduce_only: bool = False,
    ) -> Optional[dict]:
        min_size = self.assets_config.get(symbol, {}).get("min_size_usd", 10.0)
        if size_usd < min_size:
            logger.warning(
                f"Order size ${size_usd:.2f} below minimum ${min_size:.2f} for {symbol}"
            )
            return None

        if leverage is not None:
            self.set_leverage(symbol, leverage)

        try:
            mids = self.info.all_mids()
            price = float(mids.get(symbol, 0))
            if price == 0:
                logger.error(f"Cannot get price for {symbol}")
                return None

            if side == "buy":
                limit_price = price * (1 + self.slippage)
            else:
                limit_price = price * (1 - self.slippage)

            tick_size = self.assets_config.get(symbol, {}).get("tick_size", 0.001)
            size_tokens = size_usd / price
            size_tokens = math.floor(size_tokens / tick_size) * tick_size
            if size_tokens <= 0:
                logger.warning(f"Calculated size is 0 for {symbol}")
                return None

            is_buy = side == "buy"
            order_type = {"limit": {"tif": "Ioc"}}

            result = self._retry(
                lambda: self.exchange.order(
                    symbol,
                    is_buy,
                    size_tokens,
                    limit_price,
                    order_type,
                    reduce_only=reduce_only,
                )
            )

            status = result.get("status", "unknown")
            if status == "ok":
                fills = (
                    result.get("response", {})
                    .get("data", {})
                    .get("statuses", [])
                )
                logger.info(
                    f"Market {'BUY' if is_buy else 'SELL'} {size_tokens:.6f} {symbol} "
                    f"@ ~${price:.2f} (${size_usd:.2f} notional) — {status}"
                )
                return {
                    "symbol": symbol,
                    "side": side,
                    "size_tokens": size_tokens,
                    "size_usd": size_usd,
                    "price": price,
                    "limit_price": limit_price,
                    "status": status,
                    "fills": fills,
                    "timestamp": time.time(),
                }
            else:
                logger.error(f"Order failed for {symbol}: {result}")
                return None
        except Exception as e:
            logger.error(f"Error placing market order for {symbol}: {e}")
            return None

    # ------------------------------------------------------------------
    # Stop-Loss & Take-Profit
    # ------------------------------------------------------------------
    def place_stop_loss(
        self,
        symbol: str,
        side: Literal["buy", "sell"],
        size_tokens: float,
        trigger_price: float,
    ) -> Optional[dict]:
        try:
            is_buy = side == "buy"
            order_type = {
                "trigger": {
                    "triggerPx": trigger_price,
                    "isMarket": True,
                    "tpsl": "sl",
                }
            }
            result = self._retry(
                lambda: self.exchange.order(
                    symbol,
                    is_buy,
                    abs(size_tokens),
                    trigger_price,
                    order_type,
                    reduce_only=True,
                )
            )
            logger.info(
                f"Stop-loss set for {symbol}: trigger @ ${trigger_price:.2f}"
            )
            return result
        except Exception as e:
            logger.error(f"Error placing stop-loss for {symbol}: {e}")
            return None

    def place_take_profit(
        self,
        symbol: str,
        side: Literal["buy", "sell"],
        size_tokens: float,
        trigger_price: float,
    ) -> Optional[dict]:
        try:
            is_buy = side == "buy"
            order_type = {
                "trigger": {
                    "triggerPx": trigger_price,
                    "isMarket": True,
                    "tpsl": "tp",
                }
            }
            result = self._retry(
                lambda: self.exchange.order(
                    symbol,
                    is_buy,
                    abs(size_tokens),
                    trigger_price,
                    order_type,
                    reduce_only=True,
                )
            )
            logger.info(
                f"Take-profit set for {symbol}: trigger @ ${trigger_price:.2f}"
            )
            return result
        except Exception as e:
            logger.error(f"Error placing take-profit for {symbol}: {e}")
            return None

    # ------------------------------------------------------------------
    # Close Position
    # ------------------------------------------------------------------
    def close_position(self, symbol: str, size_tokens: float, side: str) -> Optional[dict]:
        close_side = "sell" if side == "long" else "buy"
        try:
            mids = self.info.all_mids()
            price = float(mids.get(symbol, 0))
            size_usd = abs(size_tokens) * price
            return self.place_market_order(
                symbol, close_side, size_usd, reduce_only=True
            )
        except Exception as e:
            logger.error(f"Error closing position for {symbol}: {e}")
            return None

    # ------------------------------------------------------------------
    # Cancel Orders
    # ------------------------------------------------------------------
    def cancel_all_orders(self, symbol: str) -> bool:
        try:
            open_orders = self.info.open_orders(self.address)
            cancelled = 0
            for order in open_orders:
                if order.get("coin") == symbol:
                    oid = order.get("oid")
                    if oid is not None:
                        self.exchange.cancel(symbol, oid)
                        cancelled += 1
            logger.info(f"Cancelled {cancelled} orders for {symbol}")
            return True
        except Exception as e:
            logger.error(f"Error cancelling orders for {symbol}: {e}")
            return False

    # ------------------------------------------------------------------
    # Retry Logic
    # ------------------------------------------------------------------
    def _retry(self, func, retries: int = None):
        retries = retries or self.max_retries
        last_exception = None
        for attempt in range(retries + 1):
            try:
                return func()
            except Exception as e:
                last_exception = e
                if attempt < retries:
                    delay = self.retry_delay * (2**attempt)
                    logger.warning(
                        f"API call failed (attempt {attempt + 1}/{retries + 1}): {e}. "
                        f"Retrying in {delay}s..."
                    )
                    time.sleep(delay)
        raise last_exception
