import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def main():
    try:
        import PyInstaller  # noqa: F401
    except ImportError:
        print("[*] Installing PyInstaller...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "pyinstaller"])

    sep = ";" if sys.platform.startswith("win") else ":"

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onedir",
        "--name",
        "Stocks-Analyzer",
        "--paths",
        str(ROOT),
        "--paths",
        str(ROOT / "src"),
        # Bundle config folder & app.py
        "--add-data",
        f"{ROOT / 'config'}{sep}config",
        "--add-data",
        f"{ROOT / 'app.py'}{sep}.",
        # Hidden imports across root & src/
        "--hidden-import",
        "ingest_us",
        "--hidden-import",
        "universe_us",
        "--hidden-import",
        "universe_in",
        "--hidden-import",
        "features",
        "--hidden-import",
        "scorer",
        "--hidden-import",
        "llm_router",
        "--hidden-import",
        "exporter",
        "--hidden-import",
        "paths",
        "--hidden-import",
        "yfinance",
        "--hidden-import",
        "curl_cffi",
        # Collect Streamlit static web assets & package metadata
        "--collect-all",
        "streamlit",
        "--copy-metadata",
        "streamlit",
        "--copy-metadata",
        "yfinance",
        str(ROOT / "launcher.py"),
    ]

    print("[*] Building Stocks-Analyzer.exe...")
    subprocess.check_call(cmd)

    dist_dir = ROOT / "dist" / "Stocks-Analyzer"
    # Copy .env.example (and .env if present) next to the .exe
    for env_name in (".env", ".env.example"):
        src_env = ROOT / env_name
        if src_env.exists():
            shutil.copy2(src_env, dist_dir / env_name)

    (dist_dir / "data").mkdir(exist_ok=True)
    (dist_dir / "output").mkdir(exist_ok=True)

    print(f"\nBuild complete! Executable ready at:\n  {dist_dir / 'Stocks-Analyzer.exe'}")


if __name__ == "__main__":
    main()