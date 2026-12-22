@echo off
rem AllYolo installer for Windows: double-click it, or run "install.bat -Yes" / "install.bat -NoModels".
rem It runs install.ps1 with PowerShell (the script itself is not signed, so it is allowed for this run only).
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -File "%~dp0install.ps1" %*
