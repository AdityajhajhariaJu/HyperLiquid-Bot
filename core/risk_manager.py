""" Risk Manager Module
===================
Central risk management layer that enforces:
- Position sizing based on account equity
- Maximum leverage enforcement (hard cap at 15x)
- Daily drawdown limits with automatic halt
- Maximum concurrent position limits
- Trailing stop-loss management
- Partial take-profit execution
- Correlation-based exposure limits

Every trade signal must pass through the RiskManager before execution.
"""

import time
from typing import Optional

import pandas as pd
from loguru import logger


class RiskManager:
    """Enforces all risk rules. Call evaluate_trade() before execution."""

    def __init__(self, config: dict):
        self.config = config
        self.trading_cfg = config["trading"]
        self.risk_cfg = config["risk"]
        self.assets_cfg = config.get("assets", {})

        # Daily drawdown tracking
        self._day_start_equity: Optional[float] = None
        self._day_start_time: float = 0
        self._is_halted: bool = False

        # Cooldown per asset
        self._last_trade_time: dict = {}

        # Trailing stops: {symbol: {entry, peak/trough, side}}
        self._trailing_state: dict = {}

        logger.info("RiskManager initialized")

    # ------------------------------------------------------------------
    # Trade Evaluation
    # ------------------------------------------------------------------
    def evaluate_trade(
        self,
        symbol: str,
        side: str,
        signal_strength: float,
        current_equity: float,
        open_positions: list,
        strategy_weight: float = 1.0,
    ) -> dict:
        """Evaluate whether a trade should be taken and compute size.

        Returns dict:
          approved: bool
          size_usd: float
          leverage: int
          reason: str
        """

        # Drawdown halt
        if self._check_drawdown_halt(current_equity):
            return self._reject("Daily drawdown limit reached — trading halted")

        # Cooldown
        min_interval = self.trading_cfg.get("min_trade_interval", 60)
        last_time = self._last_trade_time.get(symbol, 0)
        if time.time() - last_time < min_interval:
            return self._reject(f"Cooldown active for {symbol} ({min_interval}s)")

        # Max concurrent positions
        max_positions = self.trading_cfg.get("max_concurrent_positions", 5)
        if len(open_positions) >= max_positions:
            existing = [p for p in open_positions if p["symbol"] == symbol]
            if not existing:
                return self._reject(
                    f"Max concurrent positions reached ({max_positions})"
                )

        # Existing position same direction
        for pos in open_positions:
            if pos["symbol"] == symbol:
                pos_side = "buy" if pos["side"] == "long" else "sell"
                if pos_side == side:
                    return self._reject(
                        f"Already have a {pos['side']} position on {symbol}"
                    )

        # Position size before min / leverage adjustments
        max_pct = self.trading_cfg.get("max_position_pct", 0.10)
        effective_pct = max_pct * signal_strength * strategy_weight
        effective_pct = max(effective_pct, 0.01)  # at least 1%
        size_usd = current_equity * effective_pct

        # Asset minimum notional
        min_size = self.assets_cfg.get(symbol, {}).get("min_size_usd", 10.0)

        # Enforce raw minimum first
        if size_usd < min_size:
            size_usd = min_size

        # Leverage
        default_lev = self.trading_cfg.get("default_leverage", 5)
        asset_max_lev = self.assets_cfg.get(symbol, {}).get("max_leverage", 15)
        global_max_lev = self.trading_cfg.get("max_leverage", 15)

        leverage = int(
            default_lev
            + (min(asset_max_lev, global_max_lev) - default_lev) * signal_strength
        )
        leverage = max(1, min(leverage, global_max_lev, asset_max_lev))

        # Cap by max_notional
        max_notional = current_equity * max_pct * leverage
        if size_usd * leverage > max_notional:
            size_usd = max_notional / leverage

        # Re‑enforce minimum with small buffer (5%) to avoid edge rejections
        min_with_buffer = min_size * 1.05
        if size_usd < min_with_buffer:
            size_usd = min_with_buffer

        # Safety: if even buffered min exceeds allowed notional, reject
        hard_max = current_equity * max_pct * leverage
        if hard_max > 0 and size_usd * leverage > hard_max:
            return self._reject(
                f"Min order ${min_with_buffer:.2f} exceeds max allowed "
                f"${hard_max:.2f} for {symbol} — equity too low"
            )

        logger.debug(
            f"Trade approved: {side} {symbol} | Size: ${size_usd:.2f} | "
            f"Leverage: {leverage}x | Signal: {signal_strength:.2f}"
        )

        return {
            "approved": True,
            "size_usd": round(size_usd, 2),
            "leverage": leverage,
            "reason": "approved",
        }

    # ------------------------------------------------------------------
    # Exits
    # ------------------------------------------------------------------
    def compute_exit_levels(self, symbol: str, side: str, entry_price: float) -> dict:
        sl_pct = self.risk_cfg.get("default_stop_loss_pct", 0.02)
        tp_pct = self.risk_cfg.get("default_take_profit_pct", 0.04)

        if side == "buy":
            stop_loss = entry_price * (1 - sl_pct)
            take_profit = entry_price * (1 + tp_pct)
        else:
            stop_loss = entry_price * (1 + sl_pct)
            take_profit = entry_price * (1 - tp_pct)

        partial_levels = []
        if self.risk_cfg.get("partial_take_profit_enabled", False):
            for level in self.risk_cfg.get("partial_tp_levels", []):
                pct = level["pct"]
                close_pct = level["close_pct"]
                if side == "buy":
                    tp_price = entry_price * (1 + pct)
                else:
                    tp_price = entry_price * (1 - pct)
                partial_levels.append({"price": tp_price, "close_pct": close_pct})

        return {
            "stop_loss": round(stop_loss, 6),
            "take_profit": round(take_profit, 6),
            "partial_tp_levels": partial_levels,
        }

    # ------------------------------------------------------------------
    # Trailing Stops
    # ------------------------------------------------------------------
    def update_trailing_stop(
        self, symbol: str, side: str, entry_price: float, current_price: float
    ) -> Optional[float]:
        if not self.risk_cfg.get("trailing_stop_enabled", True):
            return None

        trail_pct = self.risk_cfg.get("trailing_stop_pct", 0.015)
        key = symbol
        if key not in self._trailing_state:
            self._trailing_state[key] = {
                "entry": entry_price,
                "peak": current_price,
                "trough": current_price,
                "side": side,
            }
        state = self._trailing_state[key]

        if side in ("buy", "long"):
            if current_price > state["peak"]:
                state["peak"] = current_price
            trailing_stop = state["peak"] * (1 - trail_pct)
            return round(trailing_stop, 6)
        else:
            if current_price < state["trough"]:
                state["trough"] = current_price
            trailing_stop = state["trough"] * (1 + trail_pct)
            return round(trailing_stop, 6)

    def clear_trailing_stop(self, symbol: str):
        self._trailing_state.pop(symbol, None)

    # ------------------------------------------------------------------
    # Daily Drawdown
    # ------------------------------------------------------------------
    def _check_drawdown_halt(self, current_equity: float) -> bool:
        now = time.time()

        if now - self._day_start_time > 86400:
            self._day_start_equity = current_equity
            self._day_start_time = now
            self._is_halted = False
            return False

        if self._day_start_equity is None:
            self._day_start_equity = current_equity
            self._day_start_time = now
            return False

        max_dd = self.trading_cfg.get("max_daily_drawdown_pct", 0.05)
        drawdown = (
            self._day_start_equity - current_equity
        ) / self._day_start_equity
        if drawdown >= max_dd:
            if not self._is_halted:
                logger.warning(
                    f"DAILY DRAWDOWN LIMIT HIT: {drawdown:.2%} >= {max_dd:.2%}. "
                    f"Trading halted until next day."
                )
            self._is_halted = True
            return True
        return False

    def is_halted(self) -> bool:
        return self._is_halted

    # ------------------------------------------------------------------
    # Cooldown & Correlation
    # ------------------------------------------------------------------
    def record_trade(self, symbol: str):
        self._last_trade_time[symbol] = time.time()

    def check_correlation(self, symbol: str, open_positions: list, price_history: dict) -> bool:
        max_correlated = self.risk_cfg.get("max_correlated_positions", 3)
        threshold = self.risk_cfg.get("correlation_threshold", 0.7)

        if symbol not in price_history or len(price_history[symbol]) < 20:
            return True

        correlated_count = 0
        for pos in open_positions:
            pos_sym = pos["symbol"]
            if pos_sym in price_history and len(price_history[pos_sym]) >= 20:
                corr = price_history[symbol].corr(price_history[pos_sym])
                if abs(corr) > threshold:
                    correlated_count += 1
                    if correlated_count >= max_correlated:
                        logger.info(
                            f"Correlation check failed for {symbol}: "
                            f"{correlated_count} correlated positions (threshold: {max_correlated})"
                        )
                        return False
        return True

    # ------------------------------------------------------------------
    # Helper
    # ------------------------------------------------------------------
    @staticmethod
    def _reject(reason: str) -> dict:
        logger.debug(f"Trade rejected: {reason}")
        return {"approved": False, "size_usd": 0.0, "leverage": 0, "reason": reason}
