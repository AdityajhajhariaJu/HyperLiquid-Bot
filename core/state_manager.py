""" State Manager Module
====================
Handles bot state persistence for crash recovery:
- Saves/loads open positions, pending signals, and runtime state
- Ensures the bot can resume cleanly after restart
- Trade journal (CSV) for auditing and analysis
"""

import json
import csv
import time
from pathlib import Path
from loguru import logger


class StateManager:
    """Persists bot state to disk and manages the trade journal."""

    def __init__(self, config: dict):
        self.config = config
        self.state_file = Path(config["system"]["state_file"])
        self.state_file.parent.mkdir(parents=True, exist_ok=True)

        journal_path = config.get("logging", {}).get(
            "trade_journal_path", "data/trade_journal.csv"
        )
        self.journal_file = Path(journal_path)
        self.journal_file.parent.mkdir(parents=True, exist_ok=True)

        self._state: dict = {
            "open_positions": [],
            "pending_signals": [],
            "last_heartbeat": 0,
            "daily_pnl": 0,
            "session_start_equity": 0,
            "is_halted": False,
        }

        self._load_state()
        self._ensure_journal_header()

    # ------------------------------------------------------------------
    # State Persistence
    # ------------------------------------------------------------------
    def save_state(self, **kwargs):
        """Save current state to disk. Pass any key-value pairs to update."""
        self._state.update(kwargs)
        self._state["last_heartbeat"] = time.time()
        try:
            with open(self.state_file, "w") as f:
                json.dump(self._state, f, indent=2, default=str)
        except Exception as e:
            logger.error(f"Failed to save state: {e}")

    def get_state(self) -> dict:
        """Return current in-memory state."""
        return dict(self._state)

    def _load_state(self):
        """Load state from disk if available."""
        if self.state_file.exists():
            try:
                with open(self.state_file, "r") as f:
                    saved = json.load(f)
                self._state.update(saved)
                elapsed = time.time() - self._state.get("last_heartbeat", 0)
                logger.info(
                    f"State restored from disk (last heartbeat {elapsed:.0f}s ago)"
                )
            except Exception as e:
                logger.warning(f"Could not load state file: {e}")

    # ------------------------------------------------------------------
    # Trade Journal (CSV)
    # ------------------------------------------------------------------
    def _ensure_journal_header(self):
        """Create journal CSV with header if it doesn't exist."""
        if not self.journal_file.exists():
            with open(self.journal_file, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(
                    [
                        "timestamp",
                        "symbol",
                        "strategy",
                        "side",
                        "entry_price",
                        "exit_price",
                        "size_usd",
                        "leverage",
                        "pnl_usd",
                        "pnl_pct",
                        "exit_reason",
                        "duration_seconds",
                    ]
                )

    def log_trade(self, trade: dict):
        """Append a completed trade to the CSV journal."""
        try:
            with open(self.journal_file, "a", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(
                    [
                        time.strftime("%Y-%m-%d %H:%M:%S"),
                        trade.get("symbol", ""),
                        trade.get("strategy", ""),
                        trade.get("side", ""),
                        trade.get("entry_price", 0),
                        trade.get("exit_price", 0),
                        trade.get("size_usd", 0),
                        trade.get("leverage", 0),
                        trade.get("pnl_usd", 0),
                        trade.get("pnl_pct", 0),
                        trade.get("exit_reason", ""),
                        trade.get("duration_seconds", 0),
                    ]
                )
        except Exception as e:
            logger.error(f"Failed to log trade to journal: {e}")

    # ------------------------------------------------------------------
    # Open Position Tracking
    # ------------------------------------------------------------------
    def add_position(self, position: dict):
        """Track a new open position."""
        self._state["open_positions"].append(position)
        self.save_state()

    def remove_position(self, symbol: str):
        """Remove a closed position from tracking."""
        self._state["open_positions"] = [
            p for p in self._state["open_positions"] if p.get("symbol") != symbol
        ]
        self.save_state()

    def get_tracked_positions(self) -> list:
        """Return list of tracked open positions."""
        return list(self._state.get("open_positions", []))

    # ------------------------------------------------------------------
    # Heartbeat
    # ------------------------------------------------------------------
    def heartbeat(self):
        """Update heartbeat timestamp."""
        self.save_state()
