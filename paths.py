import sys
from pathlib import Path

if getattr(sys, "frozen", False):
    # Bundled read-only assets (config/, app.py, modules)
    BUNDLE_DIR = Path(sys._MEIPASS)
    # Persistent directory right next to Stocks-Analyzer.exe for data/, output/, and .env
    APP_DIR = Path(sys.executable).resolve().parent
else:
    BUNDLE_DIR = Path(__file__).resolve().parent
    APP_DIR = BUNDLE_DIR

CONFIG_DIR = BUNDLE_DIR / "config"
DATA_DIR = APP_DIR / "data"
OUTPUT_DIR = APP_DIR / "output"
ENV_FILE = APP_DIR / ".env"