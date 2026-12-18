@echo off
setlocal EnableExtensions DisableDelayedExpansion
pushd "%~dp0" || exit /b 1

if defined VIRTUAL_ENV goto run
call "%~dp0scripts\find-conda.bat"
if errorlevel 1 goto run
call "%HYPERPLANE_SWEEP_CONDA_BAT%" activate hyperplane-sweep
if errorlevel 1 (
    >&2 echo Could not activate hyperplane-sweep. Run install.bat to set it up.
    popd
    exit /b 1
)

:run
python reproduce.py %*
set "reproduce_exit=%errorlevel%"
popd
exit /b %reproduce_exit%
