"""Run both development servers on macOS/Linux and stop them together."""

import os
from pathlib import Path
import signal
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]


def main():
    python = ROOT / "backend/.venv/bin/python"
    vite = ROOT / "frontend/node_modules/vite/bin/vite.js"
    if not python.exists() or not vite.exists():
        print("請先依照 docs/working_rules.md 安裝前後端依賴。", file=sys.stderr)
        return 1

    processes = []
    stopping = False

    def request_stop(signum, frame):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGINT, request_stop)
    signal.signal(signal.SIGTERM, request_stop)
    exit_code = 0
    try:
        for command, directory in [
            ([str(python), "-m", "uvicorn", "app.main:app", "--reload",
              "--host", "127.0.0.1", "--port", "8000"], ROOT / "backend"),
            (["node", str(vite)], ROOT / "frontend"),
        ]:
            processes.append(subprocess.Popen(
                command, cwd=directory, start_new_session=True,
            ))
        print("前端：http://localhost:5173\n後端文件：http://127.0.0.1:8000/docs\n按 Ctrl+C 停止全部服務。", flush=True)
        while not stopping:
            for process in processes:
                status = process.poll()
                if status is not None:
                    print("開發服務已退出，正在停止全部服務。", file=sys.stderr)
                    exit_code = status if status > 0 else 1
                    stopping = True
                    break
            if not stopping:
                time.sleep(0.2)
    except OSError as error:
        print(f"無法啟動開發服務：{error}", file=sys.stderr)
        exit_code = 1
    finally:
        for process in processes:
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
        for process in processes:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
