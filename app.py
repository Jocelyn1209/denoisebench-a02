"""A02 系统启动入口：单实例复用 + 端口自适应 + 自动打开浏览器 + 日志落盘。"""

from __future__ import annotations

import atexit
import json
import logging
import os
from logging.handlers import RotatingFileHandler
import socket
import sys
import threading
import time
import urllib.request
import webbrowser

from a02 import config, create_app

SERVER_FILE = config.RUNTIME_DIR / "server.json"


def _pick_port(start: int = 5000, end: int = 5010) -> int:
    for port in range(start, end + 1):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            try:
                sock.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _read_server() -> dict:
    try:
        data = json.loads(SERVER_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _health_info(port: int) -> dict:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{int(port)}/api/health", timeout=0.6) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return data if isinstance(data, dict) and resp.status == 200 else {}
    except (OSError, ValueError, TypeError):
        return {}


def _health_ok(port: int) -> bool:
    info = _health_info(port)
    return info.get("service") == "A02" and info.get("version") == config.APP_VERSION


def _write_server(port: int, url: str) -> None:
    config.ensure_dirs()
    payload = {
        "pid": os.getpid(),
        "port": port,
        "url": url,
        "started": time.strftime("%Y-%m-%d %H:%M:%S"),
    }
    tmp = SERVER_FILE.with_name(".server.json.tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, SERVER_FILE)


def _cleanup_server() -> None:
    data = _read_server()
    if data.get("pid") == os.getpid():
        try:
            SERVER_FILE.unlink()
        except OSError:
            pass


def _open_browser(url: str) -> None:
    try:
        webbrowser.open(url)
    except Exception:  # noqa: BLE001 - 浏览器不可用不应影响服务
        pass


def _configure_logging() -> None:
    config.ensure_dirs()
    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    file_handler = RotatingFileHandler(
        config.LOG_FILE, maxBytes=2 * 1024 * 1024, backupCount=3, encoding="utf-8"
    )
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler(sys.stdout)
    stream_handler.setFormatter(formatter)
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.handlers.clear()
    root.addHandler(file_handler)
    root.addHandler(stream_handler)
    logging.getLogger("werkzeug").setLevel(logging.WARNING)


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except (AttributeError, OSError):
            pass
    _configure_logging()
    no_browser = "--no-browser" in sys.argv or os.environ.get("A02_NO_BROWSER") == "1"

    existing = _read_server()
    if existing.get("port") and _health_ok(existing["port"]):
        url = existing.get("url") or f"http://127.0.0.1:{existing['port']}/"
        print("=" * 62)
        print("  A02 服务已在运行，直接打开现有窗口")
        print(f"  访问地址：{url}")
        print("  关闭方式：运行“停止演示.bat”")
        print("=" * 62)
        if not no_browser:
            _open_browser(url)
        return

    app = create_app()
    port = _pick_port()
    url = f"http://127.0.0.1:{port}/"
    _write_server(port, url)
    atexit.register(_cleanup_server)
    if not no_browser:
        threading.Timer(1.0, lambda: _open_browser(url)).start()
    print("=" * 62)
    print("  A02 多种噪声条件下的图像去噪与性能评价系统")
    print(f"  访问地址：{url}")
    print("  关闭方式：运行“停止演示.bat”，或关闭本窗口 / 按 Ctrl+C")
    print("=" * 62)
    try:
        app.run(host="127.0.0.1", port=port, debug=False, use_reloader=False, threaded=True)
    finally:
        _cleanup_server()


if __name__ == "__main__":
    main()
