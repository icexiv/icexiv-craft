@echo off
chcp 65001 >nul
setlocal
cd /d "%~dp0"

if not defined RUSTUP_HOME set "RUSTUP_HOME=D:\rust\.rustup"
if not defined CARGO_HOME set "CARGO_HOME=D:\rust\.cargo"
if exist "%CARGO_HOME%\bin" set "PATH=%CARGO_HOME%\bin;%PATH%"

set "EXE=%~dp0target\release\icexiv-craft-helper.exe"
set "REBUILD=0"
set "FORWARD_ARGS="

:parse_args
if "%~1"=="" goto :args_done
if /i "%~1"=="--rebuild" (
    set "REBUILD=1"
) else (
    if defined FORWARD_ARGS (
        set "FORWARD_ARGS=%FORWARD_ARGS% "%~1""
    ) else (
        set "FORWARD_ARGS="%~1""
    )
)
shift
goto :parse_args

:args_done
if "%REBUILD%"=="1" goto :build
if not exist "%EXE%" goto :build
goto :launch

:build
echo [icexiv-craft-helper] 正在编译 Release 版本，请稍候...
cargo build --release -p icexiv-craft-helper
if errorlevel 1 (
    echo.
    echo [错误] 编译失败，按任意键退出...
    pause >nul
    exit /b 1
)

:launch
start "" "%EXE%" %FORWARD_ARGS%
exit
