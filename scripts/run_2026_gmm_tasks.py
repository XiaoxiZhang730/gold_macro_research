#!/usr/bin/env python3
"""Thin entry point: delegate to :func:`analysis.gmm_regime.refresh_and_classify_2026`."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

_gold_model_dir = Path(__file__).resolve().parent.parent
if str(_gold_model_dir) not in sys.path:
    sys.path.insert(0, str(_gold_model_dir))

from analysis.gmm_regime import refresh_and_classify_2026


def main() -> None:
    logging.basicConfig(level=logging.INFO)
    refresh_and_classify_2026()


if __name__ == "__main__":
    main()
