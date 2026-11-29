"""Unified Local Launcher — Starts both the Flask Web App and Tkinter Desktop App.

Designed to be invoked from a Desktop shortcut (via pythonw.exe) or launch_app.bat:
  1. Verifies model artifacts exist in artifacts/cyby24/.
  2. Starts Flask (src/app.py) silently in the background if port 5000 is not already active.
  3. Waits for http://127.0.0.1:5000/health and opens the browser.
  4. Launches the native Tkinter Desktop GUI (src/tk_app.py).
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts" / "cyby24"
LOGS_DIR = PROJECT_ROOT / "logs"
HOST = "127.0.0.1"
PORT = int(os.environ.get("PORT", 5000))
BASE_URL = f"http://{HOST}:{PORT}"


def _is_port_open(host: str, port: int, timeout: float = 0.5) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _wait_for_server(url: str, timeout_s: float = 20.0) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(f"{url}/health", timeout=1.5) as resp:
                if resp.status == 200:
                    return True
        except Exception:
            time.sleep(0.35)
    return False


def _resolve_python_exe() -> Path:
    venv_py = PROJECT_ROOT / ".venv" / "Scripts" / "python.exe"
    if venv_py.exists():
        return venv_py
    return Path(sys.executable)


def ensure_web_app_running(open_browser: bool = True) -> None:
    """Starts the Flask server in the background if not already running, then opens browser."""
    already_running = _is_port_open(HOST, PORT)

    if not already_running:
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        log_path = LOGS_DIR / "web_server.log"
        log_file = open(log_path, "a", encoding="utf-8")

        env = os.environ.copy()
        env["NO_BROWSER"] = "1"
        env["PORT"] = str(PORT)

        creation_flags = (
            getattr(subprocess, "CREATE_NO_WINDOW", 0)
            | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
        )
        try:
            subprocess.Popen(
                [str(_resolve_python_exe()), str(PROJECT_ROOT / "src" / "app.py")],
                cwd=str(PROJECT_ROOT),
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                close_fds=True,
                creationflags=creation_flags,
            )
        finally:
            log_file.close()
        _wait_for_server(BASE_URL, timeout_s=20.0)

    if open_browser and os.environ.get("NO_BROWSER", "").strip().lower() not in ("1", "true", "yes"):
        try:
            webbrowser.open_new(BASE_URL)
        except Exception:
            pass


def main() -> None:
    # Ensure stdout/stderr exist under pythonw.exe
    if sys.stdout is None:
        sys.stdout = open(os.devnull, "w", encoding="utf-8")
    if sys.stderr is None:
        sys.stderr = open(os.devnull, "w", encoding="utf-8")

    web_only = "--web-only" in sys.argv[1:]

    if not (ARTIFACTS_DIR / "model_meta.json").exists():
        if web_only:
            return
        import tkinter as tk
        from tkinter import messagebox

        root = tk.Tk()
        root.withdraw()
        messagebox.showerror(
            "Missing Model Artifacts",
            f"Required model files were not found in:\n{ARTIFACTS_DIR}\n\n"
            "Please run src/cyby24_enhanced_engine.py first.",
        )
        root.destroy()
        return

    ensure_web_app_running(open_browser=not web_only)
    if web_only:
        return

    # Launch Desktop GUI in-process
    src_dir = str(PROJECT_ROOT / "src")
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)
    import tk_app

    tk_app.main()


if __name__ == "__main__":
    main()
