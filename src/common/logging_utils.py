"""Structured logging configuration for console and file outputs."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Optional


def setup_logging(
    level: str = "INFO",
    log_file: Optional[str | Path] = None,
    logger_name: str = "data_gatekeeper",
) -> logging.Logger:
    """Configure root/package logger with INFO, WARNING, and ERROR handlers."""
    logger = logging.getLogger(logger_name)
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logger.setLevel(numeric_level)
    logger.propagate = False

    # Clear existing handlers to avoid duplicate messages across re-initializations
    if logger.handlers:
        for handler in list(logger.handlers):
            handler.close()
            logger.removeHandler(handler)

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    stream_handler = logging.StreamHandler()
    stream_handler.setLevel(numeric_level)
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path, encoding="utf-8")
        file_handler.setLevel(numeric_level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


def get_logger(name: str = "data_gatekeeper") -> logging.Logger:
    """Return a child logger under the data_gatekeeper hierarchy."""
    if name.startswith("data_gatekeeper"):
        return logging.getLogger(name)
    return logging.getLogger(f"data_gatekeeper.{name}")


def close_file_handlers(logger_name: str = "data_gatekeeper") -> None:
    """Flush and close any FileHandlers attached to the pipeline logger."""
    logger = logging.getLogger(logger_name)
    for handler in list(logger.handlers):
        if isinstance(handler, logging.FileHandler):
            handler.flush()
            handler.close()
            logger.removeHandler(handler)
