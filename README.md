# Hyperplane Sweep

Development migration for a reproducible weighted Max-Cut (k=2) study. The scientific protocol is **draft**, not frozen; no new publication results are claimed. Original exploratory repository: https://github.com/heri-espino/maxkcut. New numerical campaign starts from fresh factors and seeds after validation.

## Install and validate

### Windows 11 with Conda

On Windows 11 x64, install Miniconda if you do not already have Conda. You can use WinGet or the [official Windows Miniconda installer](https://docs.conda.io/projects/conda/en/stable/user-guide/install/windows.html).

```powershell
winget install --id Anaconda.Miniconda3 --exact
```

Open Windows Terminal in the repository folder and run these commands.

```powershell
.\install.bat
.\reproduce.bat --profile smoke
.\reproduce.bat --profile smoke --resume
.\reproduce.bat --profile paper --dry-run
```

`install.bat` creates or updates the `hyperplane-sweep` environment from `environment.yml` and installs the project with its test and analysis dependencies. The scripts look for Conda on `PATH` and in common per-user and system install locations. For a custom installation, use its Conda Prompt. `reproduce.bat` activates the project environment for that invocation, or uses your active Python virtual environment if you have one.

### With Python and venv

```bash
python -m venv .venv
# activate the environment; on Windows use .venv\Scripts\activate
python -m pip install -e ".[test,analysis]"
python -m pytest -q
python reproduce.py --profile smoke
python reproduce.py --profile smoke --resume
python reproduce.py --profile paper --dry-run
```

CUDA prototype: `python -m pip install -e ".[cuda12]"` and `python reproduce.py --profile smoke --backend cuda --output results/validation/cuda`. A CUDA device/driver is required. Hybrid and memmap are experimental. The paper profiles deliberately reject execution until the release gates are completed. No old local data are required for CPU smoke tests.

## Where things live

| Location | Purpose |
|---|---|
| `src/hyperplane_sweep/eva/` | Relaxation solver and backend/storage/stop policies |
| `src/hyperplane_sweep/rounding/hyperplane_sweep/` | Exact grouped arc events and three sweep strategies |
| `src/hyperplane_sweep/rounding/` | GW, spherical K-means, common runner |
| `src/hyperplane_sweep/benchmarks/` | Seeds, orchestration, persistence and paired analysis |
| `configs/` | Versioned draft protocol and dataset manifests |
| `experiments/` | Scientific questions, planned protocols and entry points |
| `results/` | New evidence only; no legacy output mixed into it |
| `manuscript/` | New paper scaffold; historical paper linked in provenance |
| `provenance/` | Pinned historical source map and validation receipts |
| `docs/` | Protocol, operational guides and release gates |

See [scientific protocol](docs/EXPERIMENTAL_PROTOCOL.md), [release gates](docs/RELEASE_GATES.md), [handoff](HANDOFF.md), and [source migration](provenance/SOURCE_MAP.md).

## Experiments

| Experiment | Results |
|---|---|
| [EVA solver validation](experiments/eva_validation/README.md) | [Results](results/eva_validation/README.md) |
| [G-set rounding benchmark](experiments/gset_rounding/README.md) | [Results](results/gset_rounding/README.md) |
| [SNAP/DIMACS10 rounding benchmark](experiments/snap_dimacs10_rounding/README.md) | [Results](results/snap_dimacs10_rounding/README.md) |
| [Fixed direction budget comparison](experiments/fixed_direction_budget/README.md) | [Results](results/fixed_direction_budget/README.md) |
| [Equal wall-time comparison](experiments/equal_time_budget/README.md) | [Results](results/equal_time_budget/README.md) |
| [Stopping policy sensitivity](experiments/stopping_sensitivity/README.md) | [Results](results/stopping_sensitivity/README.md) |
| [Extended direction budgets](experiments/extended_budget/README.md) | [Results](results/extended_budget/README.md) |
| [Native Biq Mac Max-Cut benchmark](experiments/biqmac_native_maxcut/README.md) | [Results](results/biqmac_native_maxcut/README.md) |
| [Graph-level paired inference](experiments/paired_inference/README.md) | [Results](results/paired_inference/README.md) |

## Benchmark rank policy

G-set uses the prescribed rank; all 15 SNAP/DIMACS10 graphs use rank 100. Both benchmarks use 48 paired rounding starts with master seed 2026; 20,448 G-set + 4,320 SNAP/DIMACS10 = 24,768 trajectories in one primary regime. Each graph/start derives a distinct stream shared by all six methods. The current E058 pilot is external development evidence, not imported results. See [E058 provenance](provenance/E058_RANK100.md).

## Development revision 3
Adds native Biq Mac (178 graphs, proposed 48 paired starts), exact graph-level Wilcoxon/Holm inference and E059-inspired median and significance plots. Total proposed primary campaign: 264 factors and 76,032 trajectories (51,264 Biq Mac plus 24,768 G-set/SNAP). See `provenance/E059_E061.md`. Full execution remains blocked. Historical pilot evidence is not new numerical evidence.
