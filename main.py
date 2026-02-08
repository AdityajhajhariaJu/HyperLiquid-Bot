#!/usr/bin/env python3
"""
Hyperliquid Autonomous Trading Bot
===================================
Entry point. Loads configuration and starts the trading engine.

Usage:
  python main.py                 # Use default config
  python main.py --config my.yaml  # Use custom config
  python main.py --dry-run         # Force testnet mode
"""

import sys
import argparse
from pathlib import Path

import yaml
from loguru import logger

from core.engine import TradingEngine


def setup_logging(config: dict):
    """Configure loguru logging based on config."""
    log_cfg = config.get("logging", {})
    level = log_cfg.get("level", "INFO")

    # Remove default handler and add custom
    logger.remove()
    logger.add(
        sys.stderr,
        level=level,
        format=(
            "<green>{time:YYYY-MM-DD HH:mm:ss}</green> | "
            "<level>{level: <8}</level> | "
            "<cyan>{name}</cyan>:<cyan>{function}</cyan> | "
            "<level>{message}</level>"
        ),
    )

    if log_cfg.get("log_to_file", True):
        log_dir = Path(log_cfg.get("log_dir", "logs"))
        log_dir.mkdir(parents=True, exist_ok=True)
        logger.add(
            str(log_dir / "bot_{time:YYYY-MM-DD}.log"),
            rotation="1 day",
            retention="30 days",
            level=level,
            format=(
                "{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | "
                "{name}:{function} | {message}"
            ),
        )


def load_config(path: str) -> dict:
    """Load YAML config file."""
    config_path = Path(path)
    if not config_path.exists():
        logger.error(f"Config file not found: {config_path}")
        logger.info("Copy config/config_example.yaml to config/config.yaml and configure it.")
        sys.exit(1)

    with open(config_path, "r") as f:
        config = yaml.safe_load(f)

    logger.info(f"Configuration loaded from {config_path}")
    return config


def validate_config(config: dict):
    """Validate critical configuration values."""
    errors = []

    # Check API key pk
    pk = config.get("api", {}).get("private_key", "")
    if not pk or pk == "YOUR_PRIVATE_KEY_HERE":
        errors.append("API private key not configured")

    # Check leverage cap
    max_lev = config.get("trading", {}).get("max_leverage", 0)
    if max_lev > 15:
        logger.warning(f"Max leverage {max_lev} exceeds 15 — capping at 15")
        config["trading"]["max_leverage"] = 15

    # Check strategy weights sum
    total_weight = sum(
        s.get("weight", 0)
        for s in config.get("strategies", {}).values()
        if s.get("enabled", True)
    )
    if abs(total_weight - 1.0) > 0.01:
        logger.warning(
            f"Strategy weights sum to {total_weight:.2f} (expected ~1.0). "
            f"Weights will be normalized."
        )

    if errors:
        for e in errors:
            logger.error(f"Config error: {e}")
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description="Hyperliquid Trading Bot")
    parser.add_argument(
        "--config",
        default="config/config.yaml",
        help="Path to config YAML file",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Force testnet mode regardless of config",
    )
    args = parser.parse_args()

    # Load and validate config
    config = load_config(args.config)
    if args.dry_run:
        config["api"]["use_testnet"] = True
        logger.info("DRY RUN MODE: forced testnet")

    setup_logging(config)
    validate_config(config)

    # Print startup banner
    logger.info("=" * 60)
    logger.info(" HYPERLIQUID AUTONOMOUS TRADING BOT")
    logger.info(
        f" Mode: {'TESTNET' if config['api'].get('use_testnet') else 'MAINNET'}"
    )
    logger.info(f" Max leverage: {config['trading']['max_leverage']}x")
    logger.info(
        f" Max position: {config['trading']['max_position_pct']:.0%} of equity"
    )
    logger.info(
        f" Max daily DD: {config['trading']['max_daily_drawdown_pct']:.0%}"
    )
    enabled = [
        k for k, v in config.get("strategies", {}).items() if v.get("enabled")
    ]
    logger.info(f" Strategies: {', '.join(enabled)}")
    assets = [
        k for k, v in config.get("assets", {}).items() if v.get("enabled")
    ]
    logger.info(f" Assets: {', '.join(assets)}")
    logger.info("=" * 60)

    # Start the engine
    engine = TradingEngine(config)
    engine.run()


if __name__ == "__main__":
    main()
