"""Unit tests for PineaHome."""
import sys
from pathlib import Path

PINEA_HOME_DIR = Path(__file__).resolve().parent.parent
if str(PINEA_HOME_DIR) not in sys.path:
    sys.path.insert(0, str(PINEA_HOME_DIR))
