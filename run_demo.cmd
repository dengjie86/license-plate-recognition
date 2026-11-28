@echo off
setlocal EnableExtensions DisableDelayedExpansion
powershell.exe -NoLogo -NoProfile -STA -ExecutionPolicy Bypass -File "%~dp0scripts\run_demo.ps1" %*
set "demo_status=%errorlevel%"
if not "%demo_status%"=="0" if "%~1"=="" pause
exit /b %demo_status%
