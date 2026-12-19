@echo off
rem Double-click to start everything a 4-FAW run needs, then get a prompt to run tests in.
rem It uses the settings in faw.env next to this file (see faw.env.example).
title 4-FAW
cd /d "%~dp0"
if not exist "backend\.venv\Scripts\activate.bat" (
  echo 4-FAW's environment isn't set up yet. Follow "4. This app" in README.md first.
  pause
  exit /b 1
)
call "backend\.venv\Scripts\activate.bat"
faw start
echo.
echo Type a command and press Enter, for example:
echo   faw m1c
echo   faw m1c --reuse data\experiments\m1c-20261219-050912
echo   faw stop        (stops what faw start started)
echo.
cmd /k
