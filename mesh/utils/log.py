"""Shared logging setup using loguru.

Usage in scripts:
    from mesh.utils.log import setup_logging
    logger = setup_logging("train_seed")

    # or with a log file:
    logger = setup_logging("train_seed", log_file="outputs/train.log")
"""

from __future__ import annotations

import sys
from pathlib import Path

from loguru import logger


def setup_logging(
    name: str = "",
    log_file: str | Path | None = None,
    level: str = "INFO",
) -> "logger":
    """Configure loguru with a consistent format.

    Removes default handler and adds stderr + optional file handler.
    Returns the loguru logger (module-level singleton).
    """
    logger.remove()

    fmt = "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | <level>{level: <8}</level> | "
    if name:
        fmt += f"<cyan>{name}</cyan> | "
    fmt += "<level>{message}</level>"

    logger.add(sys.stderr, format=fmt, level=level, colorize=True)

    if log_file:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_fmt = "{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | "
        if name:
            file_fmt += f"{name} | "
        file_fmt += "{message}"
        logger.add(str(log_path), format=file_fmt, level=level, colorize=False)

    return logger
