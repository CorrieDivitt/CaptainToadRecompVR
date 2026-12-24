@echo off
rem Template for the top of the release zip: this file next to the folder "launcher". Starts launcher\launcher.ps1 in Windows PowerShell
rem (no admin rights needed). If anything fails this window stays open and says where the log is.
rem After the Start file of the Sky Odyssey beta launcher (MIT), see launcher\NOTICES.md.
rem Paths are only used inside quotes and without blocks, so spaces, ' ( ) & and accents are safe.
setlocal DisableDelayedExpansion
set "HERE=%~dp0"
set "T1=%HERE:.zip\=#%"
if not "%T1%"=="%HERE%" goto :unzipfirst
if not exist "%HERE%launcher\launcher.ps1" goto :nofiles
set "LOGDIR=%HERE%logs"
if not exist "%LOGDIR%" mkdir "%LOGDIR%" >nul 2>&1
(type nul >> "%LOGDIR%\launcher_stderr.txt") 2>nul
if not exist "%LOGDIR%\launcher_stderr.txt" set "LOGDIR=%TEMP%"
set "ERRF=%LOGDIR%\launcher_stderr.txt"
set "PSEXE=%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe"
set "TT_PS1=%HERE%launcher\launcher.ps1"
set "TT_ROOT=%HERE%."
set "TT_FROM_CMD=1"
set "PSModulePath="
set "GUARD=$ErrorActionPreference='Stop'; try { & $env:TT_PS1 -InstallRoot $env:TT_ROOT; exit $LASTEXITCODE } catch { [Console]::Error.WriteLine(($_ | Out-String) + $_.ScriptStackTrace + [Environment]::NewLine + $_.Exception.ToString()); exit 9 }"
echo Starting... this window shows errors if there are any.
"%PSEXE%" -NoProfile -STA -ExecutionPolicy Bypass -Command "%GUARD%" 2> "%ERRF%"
set "RC=%ERRORLEVEL%"
if "%RC%"=="0" exit /b 0
echo.
echo The launcher did not start or stopped with an error (code %RC%).
echo.
type "%ERRF%" 2>nul
echo.
echo Please send these files to whoever gave you the game (folder "%LOGDIR%"):
echo   launcher_stderr.txt and launcher.log
echo and, if you can, a screenshot of this window.
echo.
if not defined TT_NOPAUSE pause
exit /b %RC%

:unzipfirst
echo.
echo You started this from INSIDE the zip file, so the other files are missing.
echo Right-click the zip, choose Extract All, pick a folder with a short path (for example C:\Games),
echo then start this file in that folder.
echo.
if not defined TT_NOPAUSE pause
exit /b 4

:nofiles
echo.
echo The folder "launcher" is not next to this file. Unzip the whole zip into a folder of its own
echo and start this file from there.
echo.
if not defined TT_NOPAUSE pause
exit /b 4
