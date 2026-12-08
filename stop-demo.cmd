@echo off
setlocal
cd /d "%~dp0"
docker compose -p kursach-finalize down
echo MaskLab stopped. PostgreSQL data is preserved.
pause
