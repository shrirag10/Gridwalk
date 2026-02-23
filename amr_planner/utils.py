# -*- coding: utf-8 -*-
"""
AMR Planner - Utilities
=======================
Shared logging setup and utility functions.
"""

import logging
from pathlib import Path


def setup_logging(log_file: str = 'amr_planner.log', level: int = logging.INFO) -> logging.Logger:
    """Configure logging for the AMR planner."""
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger('amr_planner')


def ensure_directory(path: str) -> Path:
    """Ensure a directory exists, creating if necessary."""
    p = Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p
