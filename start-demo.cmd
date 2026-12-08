@echo off
setlocal
cd /d "%~dp0"

echo Starting Docker Desktop...
docker desktop start >nul 2>nul

echo Building and starting MaskLab...
docker compose -p kursach-finalize up -d --build --wait
if errorlevel 1 (
  echo.
  echo MaskLab failed to start. Open Docker Desktop and try again.
  pause
  exit /b 1
)

start "" "http://localhost:8501"
echo.
echo MaskLab is ready at http://localhost:8501
echo The dashboard is bound to this computer only.
pause
