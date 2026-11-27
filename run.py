import argparse
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from exporter import main

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stocks-Analyzer — INDmoney US Market Triage Pipeline")
    parser.add_argument("--ui", action="store_true", help="Launch interactive Streamlit web interface")
    parser.add_argument("--no-open", action="store_true", help="Do not auto-open HTML dashboard in browser")
    parser.add_argument("--verbose", "-v", action="store_true", help="Print full score table for top candidates")
    parser.add_argument("--tech-only", action="store_true", help="Scan core US Tech / Nasdaq-100 subset (~10s)")
    parser.add_argument("--sync-catalog", action="store_true", help="Force refresh INDmoney public US stock catalog")
    parser.add_argument(
        "--llm-mode",
        choices=["free_first", "local_only", "paid_only", "offline_only"],
        default="free_first",
        help="Routing priority mode (default: free_first)",
    )
    parser.add_argument("--model", type=str, default=None, help="Force a specific model ID from --list-models")
    parser.add_argument("--refresh-models", action="store_true", help="Force refresh available models from APIs/Ollama")
    parser.add_argument("--list-models", action="store_true", help="List isolated .env key status & discovered models")

    args = parser.parse_args()

    if args.ui:
        app_file = Path(__file__).resolve().parent / "app.py"
        subprocess.run([sys.executable, "-m", "streamlit", "run", str(app_file)])
        sys.exit(0)

    main(
        verbose=args.verbose,
        no_open=args.no_open,
        tech_only=args.tech_only,
        sync_catalog=args.sync_catalog,
        llm_mode=args.llm_mode,
        forced_model=args.model,
        refresh_models=args.refresh_models,
        list_models=args.list_models,
    )