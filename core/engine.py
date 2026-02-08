""" Trading Engine — Central Orchestrator
======================================
This is the main loop that:
 1. Fetches market data at each tick
 2. Runs all enabled strategies to generate signals
 3. Passes signals through the RiskManager
 4. Executes approved trades via the OrderExecutor
 5. Manages open positions (trailing stops, take-profits)
 6. Feeds results to the LearningModule
 7. Saves state for crash recovery

The engine runs as a single synchronous loop with configurable tick interval
(default: 30 seconds).
"""

import time
import signal
from typing import Optional, List, Dict

import pandas as pd
from loguru import logger

from core.market_data import MarketDataFeed
from core.order_executor import OrderExecutor
from core.risk_manager import RiskManager
from core.learning import LearningModule
from core.state_manager import StateManager
from strategies.signals import create_strategies


class TradingEngine:
    """Main trading bot engine."""

    def __init__(self, config: dict):
        """Initialize all components.

        Args:
            config: Parsed YAML configuration.
        """
        self.config = config
        self.running = False

        # Initialize components
        logger.info("=" * 60)
        logger.info("HYPERLIQUID TRADING BOT — INITIALIZING")
        logger.info("=" * 60)

        self.data_feed = MarketDataFeed(config)
        self.executor = OrderExecutor(config)
        self.risk_manager = RiskManager(config)
        self.learning = LearningModule(config)
        self.state_manager = StateManager(config)

        # Load strategies
        self.strategies = create_strategies(config)
        if not self.strategies:
            logger.error("No strategies loaded! Check config.")

        # Position tracking (augmented with our metadata)
        # {symbol: {strategy, side, entry_price, entry_time, size_tokens, size_usd, leverage}}
        self._managed_positions: Dict[str, dict] = {}
        for pos in self.state_manager.get_tracked_positions():
            sym = pos.get("symbol")
            if sym:
                self._managed_positions[sym] = pos

        # Price history cache for correlation checks
        self._price_history: Dict[str, pd.Series] = {}

        # Setup graceful shutdown
        signal.signal(signal.SIGINT, self._shutdown_handler)
        signal.signal(signal.SIGTERM, self._shutdown_handler)

        logger.info(f"Engine initialized with {len(self.strategies)} strategies")
        logger.info(
            f"Managed positions restored: {list(self._managed_positions.keys())}"
        )

    # =========================================================================
    # MAIN LOOP
    # =========================================================================
    def run(self):
        """Main trading loop. Runs continuously until interrupted."""
        self.running = True
        tick_interval = 30  # seconds between strategy evaluations

        logger.info("=" * 60)
        logger.info("TRADING ENGINE STARTED")
        logger.info(f"Tick interval: {tick_interval}s")
        logger.info(
            f"Testnet: {self.config['api'].get('use_testnet', True)}"
        )
        logger.info("=" * 60)

        # Store session start equity
        if self.executor.address:
            equity = self.data_feed.get_equity(self.executor.address)
            self.state_manager.save_state(session_start_equity=equity)
            logger.info(f"Starting equity: ${equity:.2f}")

        while self.running:
            try:
                self._tick()
                self.state_manager.heartbeat()
                time.sleep(tick_interval)
            except KeyboardInterrupt:
                break
            except Exception as e:
                logger.error(f"Error in main loop: {e}", exc_info=True)
                # Don't crash — wait and retry
                time.sleep(10)

        self._shutdown()

    # =========================================================================
    # SINGLE TICK
    # =========================================================================
    def _tick(self):
        """Execute one cycle of the trading loop."""
        if not self.executor.address:
            logger.error("No wallet address — cannot trade")
            return

        # 1. Get account state
        equity = self.data_feed.get_equity(self.executor.address)
        if equity <= 0:
            logger.warning("Account equity is 0 — skipping tick")
            return

        live_positions = self.data_feed.get_open_positions(self.executor.address)

        # 2. Manage existing positions (trailing stops, exits)
        self._manage_open_positions(live_positions)

        # 3. Check if halted
        if self.risk_manager.is_halted():
            logger.debug(
                "Trading halted (drawdown limit) — skipping signal generation"
            )
            return

        # 4. Run strategies and generate signals
        signals = self._generate_signals()

        # 5. Evaluate and execute signals
        for sig in signals:
            if sig["action"] == "hold":
                continue
            self._process_signal(sig, equity, live_positions)

        # 6. Periodically adjust strategy weights
        self.learning.adjust_weights()

    # =========================================================================
    # SIGNAL GENERATION
    # =========================================================================
    def _generate_signals(self) -> list:
        """Run all strategies on their configured assets and return signals."""
        signals = []
        for strategy in self.strategies:
            for symbol in strategy.assets:
                # Check if asset is enabled
                asset_cfg = self.config.get("assets", {}).get(symbol, {})
                if not asset_cfg.get("enabled", True):
                    continue

                # Fetch candle data for the strategy's timeframe
                df = self.data_feed.get_candles(symbol, strategy.timeframe, limit=200)
                if df.empty:
                    continue

                # Update price history for correlation checks
                self._price_history[symbol] = df["close"]

                # Generate signal
                try:
                    sig = strategy.generate_signal(symbol, df)
                    if sig["action"] != "hold":
                        logger.info(
                            f"Signal: {sig['strategy']} → {sig['action'].upper()} {sig['symbol']} "
                            f"(strength={sig['strength']:.2f}) — {sig['reason']}"
                        )
                        signals.append(sig)
                except Exception as e:
                    logger.error(f"Error in {strategy.name} for {symbol}: {e}")

        return signals

    # =========================================================================
    # SIGNAL PROCESSING & EXECUTION
    # =========================================================================
    def _process_signal(self, sig: dict, equity: float, live_positions: list):
        """Evaluate a signal through risk management and execute if approved."""
        symbol = sig["symbol"]
        action = sig["action"]  # "buy" or "sell"
        strategy_name = sig["strategy"]

        # Get strategy weight from learning module
        weight = self.learning.get_weight(strategy_name)

        # Risk evaluation
        evaluation = self.risk_manager.evaluate_trade(
            symbol=symbol,
            side=action,
            signal_strength=sig["strength"],
            current_equity=equity,
            open_positions=live_positions,
            strategy_weight=weight,
        )

        if not evaluation["approved"]:
            logger.debug(f"Trade rejected: {evaluation['reason']}")
            return

        # Correlation check
        if not self.risk_manager.check_correlation(
            symbol, live_positions, self._price_history
        ):
            logger.info(f"Correlation check blocked trade on {symbol}")
            return

        # Execute the trade
        size_usd = evaluation["size_usd"]
        leverage = evaluation["leverage"]

        logger.info(
            f"EXECUTING: {action.upper()} {symbol} | "
            f"Size: ${size_usd:.2f} | Leverage: {leverage}x | "
            f"Strategy: {strategy_name}"
        )

        result = self.executor.place_market_order(
            symbol=symbol,
            side=action,
            size_usd=size_usd,
            leverage=leverage,
        )

        if result and result.get("status") == "ok":
            entry_price = result["price"]

            # Compute exit levels
            exits = self.risk_manager.compute_exit_levels(symbol, action, entry_price)

            # Place stop-loss (opposite side of position)
            sl_side = "sell" if action == "buy" else "buy"
            self.executor.place_stop_loss(
                symbol,
                sl_side,
                result["size_tokens"],
                exits["stop_loss"],
            )

            # Place take-profit
            self.executor.place_take_profit(
                symbol,
                sl_side,
                result["size_tokens"],
                exits["take_profit"],
            )

            # Track the position
            position_info = {
                "symbol": symbol,
                "strategy": strategy_name,
                "side": action,
                "entry_price": entry_price,
                "entry_time": time.time(),
                "size_tokens": result["size_tokens"],
                "size_usd": size_usd,
                "leverage": leverage,
                "stop_loss": exits["stop_loss"],
                "take_profit": exits["take_profit"],
            }
            self._managed_positions[symbol] = position_info
            self.state_manager.add_position(position_info)
            self.risk_manager.record_trade(symbol)

            logger.info(
                f"Position opened: {action.upper()} {symbol} @ ${entry_price:.2f} | "
                f"SL: ${exits['stop_loss']:.2f} | TP: ${exits['take_profit']:.2f}"
            )
        else:
            logger.warning(f"Order execution failed for {symbol}")

    # =========================================================================
    # MANAGE OPEN POSITIONS
    # =========================================================================
    def _manage_open_positions(self, live_positions: list):
        """Manage open positions: trailing stops, closed detection, journaling."""
        live_symbols = {p["symbol"] for p in live_positions}

        # Detect positions that have been closed externally (SL/TP on exchange)
        closed_symbols = []
        for symbol, managed in list(self._managed_positions.items()):
            if symbol not in live_symbols:
                self._record_closed_trade(managed, exit_reason="sl_tp_triggered")
                closed_symbols.append(symbol)

        for sym in closed_symbols:
            self._managed_positions.pop(sym, None)
            self.state_manager.remove_position(sym)
            self.risk_manager.clear_trailing_stop(sym)

        # Update trailing stops for active positions
        for pos in live_positions:
            symbol = pos["symbol"]
            if symbol not in self._managed_positions:
                continue

            managed = self._managed_positions[symbol]

            # Use mark/mid price when available
            current_price = self.data_feed.get_mid_price(symbol) or abs(
                pos.get("entry_price", 0)
            )
            side = managed.get("side", "buy")
            entry_price = managed.get("entry_price", 0)

            new_trailing = self.risk_manager.update_trailing_stop(
                symbol, side, entry_price, current_price
            )
            if new_trailing is not None:
                # Trigger trailing stop logic in engine (optional: explicit close)
                if side in ("buy", "long") and current_price <= new_trailing:
                    logger.info(
                        f"Trailing stop triggered for {symbol} LONG @ ${current_price:.2f}"
                    )
                    self._close_managed_position(symbol, "trailing_stop")
                elif side in ("sell", "short") and current_price >= new_trailing:
                    logger.info(
                        f"Trailing stop triggered for {symbol} SHORT @ ${current_price:.2f}"
                    )
                    self._close_managed_position(symbol, "trailing_stop")

    def _close_managed_position(self, symbol: str, reason: str):
        """Close a position we're managing."""
        managed = self._managed_positions.get(symbol)
        if not managed:
            return

        side = "long" if managed["side"] == "buy" else "short"
        result = self.executor.close_position(symbol, managed["size_tokens"], side)
        if result:
            self._record_closed_trade(managed, exit_reason=reason)
            self._managed_positions.pop(symbol, None)
            self.state_manager.remove_position(symbol)
            self.risk_manager.clear_trailing_stop(symbol)

    def _record_closed_trade(self, managed: dict, exit_reason: str):
        """Record a closed trade in the journal and learning module."""
        symbol = managed["symbol"]
        exit_price = self.data_feed.get_mid_price(symbol) or 0
        entry_price = managed.get("entry_price", 0)
        side = managed.get("side", "buy")

        if entry_price > 0:
            if side == "buy":
                pnl_pct = (exit_price - entry_price) / entry_price
            else:
                pnl_pct = (entry_price - exit_price) / entry_price
        else:
            pnl_pct = 0

        pnl_usd = (
            pnl_pct * managed.get("size_usd", 0) * managed.get("leverage", 1)
        )
        duration = time.time() - managed.get("entry_time", time.time())

        trade = {
            "symbol": symbol,
            "strategy": managed.get("strategy", "unknown"),
            "side": side,
            "entry_price": entry_price,
            "exit_price": exit_price,
            "size_usd": managed.get("size_usd", 0),
            "leverage": managed.get("leverage", 1),
            "pnl_usd": round(pnl_usd, 2),
            "pnl_pct": round(pnl_pct, 4),
            "exit_reason": exit_reason,
            "entry_time": managed.get("entry_time", 0),
            "exit_time": time.time(),
            "duration_seconds": round(duration),
        }

        # Log to journal
        self.state_manager.log_trade(trade)

        # Feed to learning module
        self.learning.record_trade(trade)

        emoji = "✅" if pnl_usd >= 0 else "❌"
        logger.info(
            f"{emoji} Trade closed: {side.upper()} {symbol} | "
            f"PnL: ${pnl_usd:.2f} ({pnl_pct:.2%}) | Reason: {exit_reason} | "
            f"Duration: {duration:.0f}s"
        )

    # =========================================================================
    # SHUTDOWN
    # =========================================================================
    def _shutdown_handler(self, signum, frame):
        """Handle shutdown signals gracefully."""
        logger.info(f"Shutdown signal received ({signum})")
        self.running = False

    def _shutdown(self):
        """Graceful shutdown — save state, log summary."""
        logger.info("=" * 60)
        logger.info("SHUTTING DOWN TRADING ENGINE")
        logger.info("=" * 60)

        # Save final state
        self.state_manager.save_state(
            is_halted=self.risk_manager.is_halted()
        )

        # Print performance summary
        summary = self.learning.get_performance_summary()
        if summary:
            logger.info("Performance Summary:")
            for name, metrics in summary.items():
                logger.info(
                    f" {name}: {metrics['total_trades']} trades | "
                    f"Win rate: {metrics['win_rate']:.1%} | "
                    f"PnL: ${metrics['total_pnl_usd']:.2f} | "
                    f"Sharpe: {metrics['sharpe_ratio']:.2f} | "
                    f"Weight: {metrics['current_weight']:.1%}"
                )

        logger.info("Bot state saved. Shutdown complete.")
