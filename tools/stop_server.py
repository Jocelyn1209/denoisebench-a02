"""停止所有由 app.py 启动的 A02 服务（含丢失 server.json 的残留进程）。"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
SERVER_FILE = BASE_DIR / "runtime" / "server.json"
PORT_RANGE = range(5000, 5011)


def _health_ok(port: int) -> bool:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/api/health", timeout=0.8) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return resp.status == 200 and data.get("service") == "A02"
    except (OSError, ValueError, TypeError):
        return False


def _listening_pids() -> dict[int, int]:
    try:
        output = subprocess.check_output(
            ["netstat", "-ano", "-p", "tcp"], text=True, errors="ignore", timeout=5
        )
    except (OSError, subprocess.SubprocessError):
        return {}
    ports: dict[int, int] = {}
    for line in output.splitlines():
        parts = line.split()
        if len(parts) < 5 or ":" not in parts[1]:
            continue
        port_text = parts[1].rsplit(":", 1)[1]
        if not port_text.isdigit():
            continue
        try:
            pid = int(parts[-1])
        except ValueError:
            continue
        if pid > 0:
            ports[int(port_text)] = pid
    return ports


def _recorded_server() -> tuple[int, int]:
    try:
        data = json.loads(SERVER_FILE.read_text(encoding="utf-8"))
        return int(data.get("pid", 0)), int(data.get("port", 0))
    except (OSError, ValueError, TypeError, json.JSONDecodeError):
        return 0, 0


def main() -> int:
    requested = [int(arg) for arg in sys.argv[1:] if arg.isdigit()]
    ports = requested or list(PORT_RANGE)
    targets: dict[int, int] = {}
    recorded_pid, recorded_port = _recorded_server()

    if recorded_pid > 0 and recorded_port in ports and _health_ok(recorded_port):
        targets[recorded_pid] = recorded_port

    listening = _listening_pids()
    for port in ports:
        if _health_ok(port):
            pid = listening.get(port)
            if pid:
                targets[pid] = port

    if not targets:
        print("未发现运行中的 A02 服务。")
        if SERVER_FILE.exists() and (recorded_pid <= 0 or recorded_port in ports):
            SERVER_FILE.unlink(missing_ok=True)
        return 0

    failures = 0
    for pid, port in targets.items():
        try:
            os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            print(f"端口 {port} 的服务进程已退出。")
        except PermissionError:
            print(f"权限不足，无法停止端口 {port} 的进程（PID {pid}）。")
            failures += 1
        else:
            for _ in range(30):
                try:
                    os.kill(pid, 0)
                except OSError:
                    break
                time.sleep(0.1)
            print(f"已停止 A02 服务（PID {pid}，端口 {port}）。")

    if recorded_pid in targets or recorded_pid <= 0:
        SERVER_FILE.unlink(missing_ok=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
