@echo off
setlocal EnableExtensions DisableDelayedExpansion
call "%~dp0scripts\find-conda.bat"
if errorlevel 1 (
    >&2 echo Conda was not found. Install Miniconda or run install.bat from your Conda Prompt.
    >&2 echo On Windows 11, you can install Miniconda with winget install --id Anaconda.Miniconda3 --exact
    exit /b 1
)

pushd "%~dp0" || exit /b 1
rem Use Conda Forge for the channel check before Conda reads environment.yml.
set "CONDA_DEFAULT_CHANNELS=https://conda.anaconda.org/conda-forge"
set "CONDA_DLL_SEARCH_MODIFICATION_ENABLE=1"
call "%HYPERPLANE_SWEEP_CONDA_BAT%" env update --file environment.yml
if errorlevel 1 goto failed
call "%HYPERPLANE_SWEEP_CONDA_BAT%" run --no-capture-output --name hyperplane-sweep hyperplane-sweep --help >nul
if errorlevel 1 goto failed

echo Installation complete. Production runs require a physical NVIDIA CUDA GPU. Verify with nvidia-smi and hyperplane-sweep hardware before running.
popd
exit /b 0

:failed
set "install_exit=%errorlevel%"
>&2 echo Setup failed. See the error above, then run install.bat again.
popd
exit /b %install_exit%
