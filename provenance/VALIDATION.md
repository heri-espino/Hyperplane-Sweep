# Development validation receipt

Performed in the packaging container, 2026-12-14. Python bytecode compilation passed. Tests were run with `PYTHONPATH=src NUMBA_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 NUMBA_DISABLE_JIT=1` in two groups (4 passed and 3 passed). Seven total test functions cover rank/coloring, signed scoring, 25 randomized exact-arc comparisons against enumerated intervals, parallel candidate equivalence, EVA/checkpoint restoration, six methods with direction-budget truncation, and paired contrasts. This is reference-mode validation only. The first compiled Numba pytest run timed out after two completed tests, so compiled performance/correctness is not certified. No CUDA device/CuPy was available; hybrid and CUDA are untested prototypes.

A separate reference-mode smoke run on a six-vertex synthetic bipartite graph generated all 12 expected trajectories (2 starts x 6 methods); repeating with `--resume` preserved complete coverage. `--profile paper --dry-run` reported 20,448 G-set and 360 large-graph trajectories; definitive execution was blocked. Smoke results are not publication evidence. Graph downloads and clean-environment installation were not verified. No remote repo creation or push occurred. No legacy numerical results imported.

## Benchmark rank and paired starts

Reference-mode suite: 9 passed, including explicit rank-policy and all 48 seed-stream tests. The dry run read the draft YAML and reported 20,448 G-set and 4,320 SNAP/DIMACS10 trajectories (24,768 total, 86 factors; master seed 2026). New 12-trajectory smoke and resume passed with shared-start hashes checked. A separate 48-start synthetic execution and resume completed 288 trajectories; all six receipts within each start agreed on the initial-normal hash, partition hash, seed identity and cut, and the 48 initial-normal hashes were distinct. See `paired48_validation.json`. These results cover synthetic graphs in reference mode. The 360-trajectory count above applies to the initial packaging dry run. No active workflow was modified or dispatched.

## Native Biq Mac and paired inference

All 11 reference-mode tests passed (NUMBA_DISABLE_JIT=1), including exact signed-rank ties and zeros, Holm adjustment, and signed real native graph parsing. Full archive, actual historical plot data and compiled/GPU validation remain pending.
Synthetic median and Holm PDF/PNG generation passed.

## Descriptive experiment names

On 2026-12-18, all 11 tests passed in reference mode. Validation used the local source snapshot, which has no Git metadata. The environment was macOS 26.4 (arm64) with Python 3.11.18, pytest 9.2.0, NumPy 2.4.6, SciPy 1.17.1, Numba 0.68.1, llvmlite 0.50.0, PyYAML 6.0.5, psutil 7.2.2, and threadpoolctl 3.8.0.

```bash
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src NUMBA_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 NUMBA_DISABLE_JIT=1 python -m pytest -q -p no:cacheprovider
```

All nine protocol IDs matched their experiment and results directory names. The README index resolved to both directories for each experiment.

## Windows Conda installer

On 2026-12-18, the installer’s Conda commands were validated on macOS 26.4 (arm64) with Conda 26.3.2 and Python 3.12.16. The source snapshot has no Git metadata. The commands created and updated a fresh environment from a repository path containing spaces, and the installed environment passed `pip check`, CLI help, and the paper dry run. The dry run reported 76,032 planned trajectories and disabled paper execution. All 11 tests passed using `NUMBA_DISABLE_JIT=1 NUMBA_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 python -m pytest -q`. Key dependencies were NumPy 2.4.6, SciPy 1.18.1, Numba 0.68.1, llvmlite 0.50.0, PyYAML 6.0.5, psutil 7.2.2, threadpoolctl 3.8.0, pytest 9.2.0, and Matplotlib 3.11.2. Native Windows batch execution remains unverified.

### Windows 11 x64 setup

On 2026-12-18, Conda 26.3.2 on macOS 26.4 (arm64) ran a cross-platform `conda env create --file environment.yml --platform win-64 --dry-run --json` against this local snapshot. The first attempt failed with `CondaToSNonInteractiveError` for the configured `pkgs/msys2` default channel. Setting `CONDA_CHANNELS=conda-forge` still left the configured defaults in the preflight check. With the installer's scoped `CONDA_DEFAULT_CHANNELS=https://conda.anaconda.org/conda-forge` setting, the solve succeeded and selected the Conda Forge win-64 Python 3.12.16 build and pip 26.3.1. A separate pip download resolved 21 compatible wheels for Windows x64 and CPython 3.12 from the project dependency ranges.

The revised Conda settings also passed an environment update and CLI help check on macOS. All 11 reference-mode tests passed with the Python 3.12.16 environment above. The batch files use CRLF and reference the same Conda environment. Native Windows 11 execution remains unverified.

## First-version metadata

On 2026-12-19, an isolated editable install on macOS 26.4 (arm64) with Python 3.12.16 and the dependencies from the Windows installer validation confirmed that the installed distribution, Python package, project metadata, and citation report version 0.1.0. All 11 reference-mode tests passed. The paper dry run reported 264 factors and 76,032 planned trajectories with execution disabled.
