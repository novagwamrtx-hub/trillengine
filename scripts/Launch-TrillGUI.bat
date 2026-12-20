@echo off
rem TrillEngine Hunt - double-click to open the desktop GUI (no console window).
rem Extra arguments pass through, e.g.  Launch-TrillGUI.bat --port 8800
setlocal EnableExtensions
set "HERE=%~dp0"
set "APP=%HERE%trill_gui.py"
set "PYW="

rem 1) System pythonw (same interpreter family as the colab CLI); skip the Store alias stub.
for /f "delims=" %%P in ('where pythonw 2^>nul ^| findstr /v /i "WindowsApps"') do (
  if not defined PYW (
    "%%P" -c "import fastapi, uvicorn" >nul 2>nul && set "PYW=%%P"
  )
)

rem 2) Fall back to the project venv.
if not defined PYW if exist "%HERE%..\.venv\Scripts\pythonw.exe" set "PYW=%HERE%..\.venv\Scripts\pythonw.exe"

if defined PYW (
  start "TrillEngine" "%PYW%" "%APP%" %*
  exit /b 0
)

rem 3) Last resort: console python, keep the window open on failure.
python "%APP%" %*
if errorlevel 1 pause
