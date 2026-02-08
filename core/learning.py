""" Learning Module
===============
Tracks the performance of each strategy and adjusts capital allocation weights
and indicator parameters over time.

This is NOT deep learning; it's a pragmatic, rule-based adaptive system:

1. Performance Tracker: records every trade's PnL by strategy.
2. Weight Adjuster: shifts capital toward better-performing strategies.
3. Parameter Tuner: simple walk-forward optimization of indicator
   parameters using a rolling window of historical data.
"""

import json
import time
from pathlib import Path
from typing import Optional, List, Dict

import numpy as np
from loguru import logger


class LearningModule:
    """Adaptive learning system for strategy optimization."""

    def __init__(self, config: dict):
        self.config = config
        self.learning_cfg = config.get("learning", {})
        self.enabled = self.learning_cfg.get("enabled", True)
        self.eval_window = self.learning_cfg.get("evaluation_window", 50)
        self.min_trades = self.learning_cfg.get("min_trades_for_adjustment", 20)
        self.adj_speed = self.learning_cfg.get("adjustment_speed", 0.1)
        self.param_bounds = self.learning_cfg.get("param_bounds", {})

        # Trade history (for logging/backtests)
        self._trade_history: List[dict] = []

        # Per-strategy performance metrics
        self._strategy_metrics: Dict[str, dict] = {}

        # Current weights (initialized from config)
        self._weights: Dict[str, float] = {}
        for name, params in config.get("strategies", {}).items():
            if params.get("enabled", True):
                self._weights[name] = params.get("weight", 0.25)

        # Persistence
        journal_path = config.get("logging", {}).get(
            "trade_journal_path", "data/trade_journal.csv"
        )
        self._data_dir = Path(journal_path).parent
        self._data_dir.mkdir(parents=True, exist_ok=True)
        self._metrics_file = self._data_dir / "learning_state.json"
        self._load_state()

        logger.info(f"LearningModule initialized (enabled={self.enabled})")

    # ------------------------------------------------------------------
    # Record a Completed Trade
    # ------------------------------------------------------------------
    def record_trade(self, trade: dict):
        """Record a completed trade for performance tracking."""
        self._trade_history.append(trade)

        logger.info(
            f"Trade recorded: {trade['strategy']} | {trade['symbol']} | "
            f"PnL: ${trade['pnl_usd']:.2f} ({trade['pnl_pct']:.2%})"
        )

        # Update per-strategy metrics
        self._update_metrics(trade)
        self._save_state()

    # ------------------------------------------------------------------
    # Weights API
    # ------------------------------------------------------------------
    def get_weights(self) -> dict:
        """Return current capital allocation weights per strategy."""
        return dict(self._weights)

    def get_weight(self, strategy_name: str) -> float:
        """Get weight for a specific strategy."""
        return self._weights.get(strategy_name, 0.25)

    # ------------------------------------------------------------------
    # Metrics
    # ------------------------------------------------------------------
    def _update_metrics(self, trade: dict):
        """Update rolling performance metrics for the strategy."""
        strategy = trade["strategy"]
        if strategy not in self._strategy_metrics:
            self._strategy_metrics[strategy] = {
                "trades": [],
                "total_pnl": 0.0,
                "wins": 0,
                "losses": 0,
                "total_trades": 0,
            }
        metrics = self._strategy_metrics[strategy]

        metrics["trades"].append(
            {
                "pnl_pct": trade["pnl_pct"],
                "pnl_usd": trade["pnl_usd"],
                "timestamp": trade.get("exit_time", time.time()),
            }
        )
        metrics["total_pnl"] += trade["pnl_usd"]
        metrics["total_trades"] += 1
        if trade["pnl_usd"] > 0:
            metrics["wins"] += 1
        else:
            metrics["losses"] += 1

        # Keep only the evaluation window
        if len(metrics["trades"]) > self.eval_window:
            metrics["trades"] = metrics["trades"][-self.eval_window :]

    # ------------------------------------------------------------------
    # Weight Adjustment
    # ------------------------------------------------------------------
    def adjust_weights(self):
        """Adjust strategy weights based on recent performance (Sharpe)."""
        if not self.enabled:
            return

        total_trades = sum(
            m["total_trades"] for m in self._strategy_metrics.values()
        )
        if total_trades < self.min_trades:
            logger.debug(
                f"Not enough trades for weight adjustment ({total_trades}/{self.min_trades})"
            )
            return

        # Compute Sharpe-like scores
        sharpe_scores: Dict[str, float] = {}
        for name, metrics in self._strategy_metrics.items():
            pnl_series = [t["pnl_pct"] for t in metrics["trades"]]
            if len(pnl_series) < 5:
                sharpe_scores[name] = 0.0
                continue
            arr = np.array(pnl_series)
            mean_ret = np.mean(arr)
            std_ret = np.std(arr)
            sharpe = mean_ret / std_ret if std_ret > 0 else 0.0
            sharpe_scores[name] = sharpe

        if not sharpe_scores:
            return

        # Softmax-style transform to target weights
        min_score = min(sharpe_scores.values())
        shifted = {k: v - min_score + 0.1 for k, v in sharpe_scores.items()}
        total = sum(shifted.values())
        if total == 0:
            return

        target_weights = {k: v / total for k, v in shifted.items()}

        # Apply minimum floor
        min_weight = 0.05
        for name in target_weights:
            target_weights[name] = max(target_weights[name], min_weight)

        # Renormalize
        total = sum(target_weights.values())
        target_weights = {k: v / total for k, v in target_weights.items()}

        # Smooth adjustment
        for name in self._weights:
            if name in target_weights:
                diff = target_weights[name] - self._weights[name]
                self._weights[name] += diff * self.adj_speed

        # Final normalization
        total = sum(self._weights.values())
        if total > 0:
            self._weights = {k: v / total for k, v in self._weights.items()}

        logger.info(f"Strategy weights adjusted: {self._format_weights()}")

    def _format_weights(self) -> str:
        return " | ".join(f"{k}: {v:.1%}" for k, v in self._weights.items())

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    def get_performance_summary(self) -> dict:
        """Return a summary of each strategy's performance."""
        summary: Dict[str, dict] = {}
        for name, metrics in self._strategy_metrics.items():
            total = metrics["total_trades"]
            wins = metrics["wins"]
            win_rate = wins / total if total > 0 else 0.0
            pnl_list = [t["pnl_pct"] for t in metrics["trades"]]
            avg_pnl = np.mean(pnl_list) if pnl_list else 0.0
            sharpe = (
                np.mean(pnl_list) / np.std(pnl_list)
                if len(pnl_list) > 1 and np.std(pnl_list) > 0
                else 0.0
            )
            summary[name] = {
                "total_trades": total,
                "wins": wins,
                "losses": metrics["losses"],
                "win_rate": round(win_rate, 3),
                "total_pnl_usd": round(metrics["total_pnl"], 2),
                "avg_pnl_pct": round(avg_pnl, 4),
                "sharpe_ratio": round(sharpe, 3),
                "current_weight": round(self._weights.get(name, 0), 3),
            }
        return summary

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------
    def _save_state(self):
        """Save learning state to disk."""
        state = {
            "weights": self._weights,
            "metrics": {},
            "trade_count": len(self._trade_history),
        }
        for name, metrics in self._strategy_metrics.items():
            state["metrics"][name] = {
                "total_pnl": metrics["total_pnl"],
                "wins": metrics["wins"],
                "losses": metrics["losses"],
                "total_trades": metrics["total_trades"],
                "recent_trades": metrics["trades"][-self.eval_window :],
            }
        try:
            with open(self._metrics_file, "w") as f:
                json.dump(state, f, indent=2, default=str)
        except Exception as e:
            logger.error(f"Failed to save learning state: {e}")

    def _load_state(self):
        """Load learning state from disk (for recovery after restart)."""
        if not self._metrics_file.exists():
            return
        try:
            with open(self._metrics_file, "r") as f:
                state = json.load(f)
            saved_weights = state.get("weights", {})
            for name in self._weights:
                if name in saved_weights:
                    self._weights[name] = saved_weights[name]
            for name, data in state.get("metrics", {}).items():
                self._strategy_metrics[name] = {
                    "trades": data.get("recent_trades", []),
                    "total_pnl": data.get("total_pnl", 0.0),
                    "wins": data.get("wins", 0),
                    "losses": data.get("losses", 0),
                    "total_trades": data.get("total_trades", 0),
                }
            logger.info(
                f"Learning state restored ({state.get('trade_count', 0)} trades in history)"
            )
        except Exception as e:
            logger.warning(f"Could not load learning state: {e}")
