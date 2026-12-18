@echo off
rem Set the Conda batch path in the caller's local environment.
set "HYPERPLANE_SWEEP_CONDA_BAT="
if defined CONDA_BAT if exist "%CONDA_BAT%" (
    set "HYPERPLANE_SWEEP_CONDA_BAT=%CONDA_BAT%"
    exit /b 0
)

for %%F in (conda.bat) do if not "%%~$PATH:F"=="" (
    set "HYPERPLANE_SWEEP_CONDA_BAT=%%~$PATH:F"
    exit /b 0
)

for %%D in ("%USERPROFILE%" "%LOCALAPPDATA%" "%ProgramData%") do (
    for %%N in (Miniconda3 Anaconda3 Miniforge3) do if exist "%%~D\%%N\condabin\conda.bat" (
        set "HYPERPLANE_SWEEP_CONDA_BAT=%%~D\%%N\condabin\conda.bat"
        exit /b 0
    )
)
exit /b 1
