@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo 正在启动 A02 图像去噪与性能评价系统...
python app.py
if errorlevel 1 (
  echo.
  echo 启动失败，请检查上方错误信息，或确认已安装 Python 与 requirements.txt 中的依赖。
  pause
)
