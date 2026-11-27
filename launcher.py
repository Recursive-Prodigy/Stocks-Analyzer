import os
import socket
import sys
import threading
import time
import traceback
import webbrowser
from pathlib import Path


if getattr(sys, "frozen", False):
    BASE_DIR = Path(sys._MEIPASS)
    APP_DIR = Path(sys.executable).resolve().parent
else:
    BASE_DIR = Path(__file__).resolve().parent
    APP_DIR = BASE_DIR

os.chdir(APP_DIR)
sys.path.insert(0, str(BASE_DIR))
sys.path.insert(0, str(BASE_DIR / "src"))

if sys.stdout is None:
    sys.stdout = open(os.devnull, "w", encoding="utf-8")
if sys.stderr is None:
    sys.stderr = open(os.devnull, "w", encoding="utf-8")


def _find_free_port(preferred: int = 8501) -> int:
    for port in range(preferred, preferred + 20):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) != 0:
                return port
    return preferred


def _open_browser_when_ready(port: int):
    url = f"http://localhost:{port}"
    for _ in range(30):
        time.sleep(0.5)
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                webbrowser.open(url)
                return
    webbrowser.open(url)


def run():
    if "--cli" in sys.argv:
        sys.argv.remove("--cli")
        import argparse
        from exporter import main as cli_main

        parser = argparse.ArgumentParser()
        parser.add_argument("--verbose", "-v", action="store_true")
        parser.add_argument("--no-open", action="store_true")
        parser.add_argument("--tech-only", action="store_true")
        parser.add_argument("--sync-catalog", action="store_true")
        parser.add_argument("--llm-mode", default="free_first")
        parser.add_argument("--model", default=None)
        parser.add_argument("--refresh-models", action="store_true")
        parser.add_argument("--list-models", action="store_true")
        args = parser.parse_args()
        cli_main(
            verbose=args.verbose,
            no_open=args.no_open,
            tech_only=args.tech_only,
            sync_catalog=args.sync_catalog,
            llm_mode=args.llm_mode,
            forced_model=args.model,
            refresh_models=args.refresh_models,
            list_models=args.list_models,
        )
        return

    port = _find_free_port(8501)
    threading.Thread(target=_open_browser_when_ready, args=(port,), daemon=True).start()

    from streamlit.web import bootstrap

    app_path = str(BASE_DIR / "app.py")
    flag_options = {
        "global.developmentMode": False,
        "server.port": port,
        "server.address": "127.0.0.1",
        "server.headless": True,
        "browser.gatherUsageStats": False,
    }
    bootstrap.load_config_options(flag_options=flag_options)
    bootstrap.run(app_path, False, [], flag_options)


if __name__ == "__main__":
    try:
        run()
    except SystemExit as e:
        if e.code not in (None, 0):
            err_file = APP_DIR / "startup_error.log"
            err_file.write_text(traceback.format_exc(), encoding="utf-8")
            print(f"\n[!] Exited with code {e.code}. See startup_error.log")
            input("Press Enter to close...")
    except Exception:
        err_file = APP_DIR / "startup_error.log"
        err_text = traceback.format_exc()
        err_file.write_text(err_text, encoding="utf-8")
        print("\n[!] Startup Error:\n", err_text)
        input("Press Enter to close...")