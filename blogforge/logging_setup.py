"""Logging for the app and the CLI: console + a rotating file in logs/."""
from __future__ import annotations

import logging
import os
from logging.handlers import RotatingFileHandler

from blogforge import config

_FORMAT = "%(asctime)s %(levelname)-7s %(name)s: %(message)s"


def setup_logging(level: str | None = None) -> logging.Logger:
    """Configure the 'blogforge' logger once (safe to call on every Streamlit rerun)."""
    logger = logging.getLogger("blogforge")
    if getattr(logger, "_blogforge_configured", False):
        return logger
    logger.setLevel((level or os.getenv("LOG_LEVEL", "INFO")).upper())
    logger.propagate = False

    console = logging.StreamHandler()
    console.setFormatter(logging.Formatter(_FORMAT, "%H:%M:%S"))
    logger.addHandler(console)

    log_dir = config.PROJECT_ROOT / "logs"
    try:
        log_dir.mkdir(exist_ok=True)
        fh = RotatingFileHandler(log_dir / "blogforge.log", maxBytes=2_000_000, backupCount=3, encoding="utf-8")
        fh.setFormatter(logging.Formatter(_FORMAT))
        logger.addHandler(fh)
    except OSError:
        logger.warning("Could not open logs/blogforge.log; logging to console only.")

    logger._blogforge_configured = True  # type: ignore[attr-defined]
    return logger
