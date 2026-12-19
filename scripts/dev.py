"""Run both development servers on macOS/Linux and stop them together."""

import os
from pathlib import Path
import signal
import subprocess
import sys
import time


ROOT = Path(__file__).resolve().parents[1]


def main():
    python = ROOT / ".venv-separation/bin/python"
    vite = ROOT / "frontend/node_modules/vite/bin/vite.js"
    if not python.exists() or not vite.exists():
        print("請先依照 docs/working_rules.md 安裝前後端依賴。", file=sys.stderr)
        return 1

    env = os.environ.copy()
    local_39_model = ROOT / "model/best_39.local.pt"
    local_model = ROOT / "model/best.local.pt"
    local_gate = ROOT / "model/key_gate.local.pt"
    if env.get("KEY_MODEL"):
        env["KEY_MODEL"] = str(Path(env["KEY_MODEL"]).expanduser().resolve())
    elif local_39_model.is_file() and local_gate.is_file():
        env["KEY_MODEL"] = str(local_39_model.resolve())
    elif local_model.is_file():
        env["KEY_MODEL"] = str(local_model.resolve())
    if env.get("KEY_GATE_MODEL"):
        env["KEY_GATE_MODEL"] = str(Path(env["KEY_GATE_MODEL"]).expanduser().resolve())
    elif local_gate.is_file():
        env["KEY_GATE_MODEL"] = str(local_gate.resolve())
    audio_dir = ROOT / "making_data"
    model_cwd = audio_dir if (audio_dir / "checkpoints/MossFormer2_SE_48K/last_best_checkpoint").is_file() else ROOT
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
            ([str(python), str(ROOT / "model/api_server.py"),
              "--host", "127.0.0.1", "--port", "8000"], model_cwd),
            (["node", str(vite)], ROOT / "frontend"),
        ]:
            processes.append(subprocess.Popen(
                command, cwd=directory, env=env, start_new_session=True,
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
