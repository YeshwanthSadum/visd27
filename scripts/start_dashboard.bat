@echo off
rem VISD27: start the dashboard server (if not running) and open it in the browser.
rem Usage: start_dashboard.bat [port]   (default 8000)
rem Close the "VISD27 server" window to stop the server.
setlocal
cd /d "%~dp0.."
set "PORT=%~1"
if "%PORT%"=="" set "PORT=8000"
set "URL=http://127.0.0.1:%PORT%/"
set "PY=python"
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
if defined VISD_PYTHON set "PY=%VISD_PYTHON%"
rem Keep local calls off any HTTP proxy
set "no_proxy=localhost,127.0.0.1"
set "NO_PROXY=localhost,127.0.0.1"

rem Already running? Just open it.
curl.exe -s -o nul --noproxy "*" --max-time 2 "%URL%api/status" && goto open

rem Ollama is only needed for the VLM; start it if it is not running.
curl.exe -s -o nul --noproxy "*" --max-time 2 http://127.0.0.1:11434/api/version || (
  if exist "%LOCALAPPDATA%\Programs\Ollama\ollama app.exe" start "" "%LOCALAPPDATA%\Programs\Ollama\ollama app.exe"
)

rem Build the dashboard once if it is missing.
if not exist "dashboard\dist\index.html" (
  echo Building the dashboard...
  pushd dashboard && call npm run build && popd
)

echo Starting the VISD27 server (loading models takes 10-30 s)...
start "VISD27 server - close this window to stop" cmd /k ""%PY%" ui\server.py --port %PORT%"

rem Wait up to 2 minutes for the server to answer.
for /l %%i in (1,1,120) do (
  curl.exe -s -o nul --noproxy "*" --max-time 2 "%URL%api/status" && goto open
  timeout /t 1 /nobreak >nul
)
echo The server did not start within 2 minutes. Check the "VISD27 server" window for errors.
pause
exit /b 1

:open
start "" "%URL%"
exit /b 0
