@echo off
chcp 65001 >nul
title A02 公网访问
echo ============================================================
echo   净像评测台 DenoiseBench - 公网访问
echo ============================================================
echo.
echo [1/3] 检查本地系统是否已启动...
powershell -NoProfile -Command "try { $h = Invoke-RestMethod 'http://127.0.0.1:5000/api/health' -TimeoutSec 3; if ($h.service -ne 'A02') { exit 1 } } catch { exit 1 }"
if errorlevel 1 (
    echo.
    echo 本地系统未运行，请先双击「启动演示.bat」，等待浏览器打开后再运行本脚本。
    echo.
    pause
    exit /b 1
)
echo 本地系统运行正常。
echo.
echo [2/3] 准备隧道密钥...
if not exist "%USERPROFILE%\.ssh\a02_tunnel" (
    ssh-keygen -q -t ed25519 -N "" -f "%USERPROFILE%\.ssh\a02_tunnel" -C a02-tunnel
)
echo 密钥就绪。
echo.
echo [3/3] 正在建立公网隧道，请稍候...
echo 下面输出的 https 地址就是可以发给别人的网址。
echo 本窗口关闭后公网网址失效，重新打开本脚本会生成新网址。
echo.
ssh -T -i "%USERPROFILE%\.ssh\a02_tunnel" -o StrictHostKeyChecking=no -o UserKnownHostsFile=NUL -o ServerAliveInterval=30 -o ExitOnForwardFailure=yes -R 80:127.0.0.1:5000 nokey@localhost.run
echo.
echo 隧道已断开。
pause
