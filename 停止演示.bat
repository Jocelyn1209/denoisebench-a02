@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo 正在停止 A02 图像去噪与性能评价系统...
python tools\stop_server.py
if errorlevel 1 (
  echo.
  echo 停止失败，请查看上方提示。
) else (
  echo.
  echo 服务已停止，本窗口 3 秒后关闭。
  timeout /t 3 >nul
)
