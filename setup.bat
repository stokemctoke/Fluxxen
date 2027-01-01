@echo off
rem Fluxxen on Windows. Double-click it to install (the first time) and start.
rem   setup.bat                 install if needed, then start
rem   setup.bat install         install or repair the packages (safe to run again, for example after an update)
rem   setup.bat start [opts]    start it; options go to scripts\launch.py, such as --port 7861 or --copy Q6
rem   setup.bat update          get the latest code (with git) and update the packages
rem   setup.bat help            list the start options
setlocal
cd /d "%~dp0"
set "PATH=%USERPROFILE%\.local\bin;%PATH%"
set "MODE=%~1"
if "%MODE%"=="" set "MODE=auto"
rem setup.bat --port 7861 starts with that option
if "%MODE:~0,1%"=="-" (set "MODE=auto" & set "KEEP_FIRST=1")

if /i "%MODE%"=="auto" goto auto
if /i "%MODE%"=="install" goto install_only
if /i "%MODE%"=="start" goto start
if /i "%MODE%"=="update" goto update
if /i "%MODE%"=="help" goto help
echo Unknown mode "%MODE%". Use install, start, update or help.
exit /b 1

:auto
if not exist "venv\.installed" call :install
if errorlevel 1 goto failed
goto start

:install_only
call :install
if errorlevel 1 goto failed
echo.
echo Fluxxen is installed. Double-click setup.bat to start it.
goto done

:update
where git >nul 2>nul
if errorlevel 1 (
  echo Updating needs git. If you used the ZIP, download the new one instead: see the README.
  goto failed
)
git pull --ff-only
if errorlevel 1 goto failed
call :install
if errorlevel 1 goto failed
echo.
echo Fluxxen is up to date. Double-click setup.bat to start it.
goto done

:start
if not exist "venv\.installed" call :install
if not exist "venv\.installed" goto failed
rem Everything after the mode is passed on, such as: setup.bat start --port 7861
set "ARGS="
if not defined KEEP_FIRST shift
:collect
if "%~1"=="" goto launch
set ARGS=%ARGS% %1
shift
goto collect
:launch
"venv\Scripts\python.exe" scripts\launch.py --open%ARGS%
set "RC=%ERRORLEVEL%"
if not "%RC%"=="0" if not defined FLUXXEN_NO_PAUSE pause
exit /b %RC%

:help
if exist "venv\Scripts\python.exe" ("venv\Scripts\python.exe" scripts\launch.py --help) else (findstr /b "rem " "%~f0")
exit /b 0

:install
where uv >nul 2>nul
if errorlevel 1 (
  echo Installing uv, which manages Python for Fluxxen...
  powershell -NoProfile -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
)
where uv >nul 2>nul
if errorlevel 1 (
  echo Could not install uv. Check your internet connection and try again.
  exit /b 1
)
if not exist "venv\Scripts\python.exe" uv venv --python 3.12 venv
if errorlevel 1 exit /b 1
"venv\Scripts\python.exe" scripts\install_packages.py
if errorlevel 1 exit /b 1
if exist ".venv" echo The old .venv folder isn't used any more. You can delete it to free the space.
exit /b 0

:failed
echo.
echo Fluxxen didn't start. See the message above.
if not defined FLUXXEN_NO_PAUSE pause
exit /b 1

:done
if not defined FLUXXEN_NO_PAUSE pause
exit /b 0
