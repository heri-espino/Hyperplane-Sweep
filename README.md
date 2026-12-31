# Hyperplane Sweep

Hyperplane Sweep 0.1.0 is the first project version for a reproducible weighted Max-Cut (k=2) study. The scientific protocol is **draft**, not frozen; no new publication results are claimed. Original exploratory repository: https://github.com/heri-espino/maxkcut. New numerical campaign starts from fresh factors and seeds after validation.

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

See [scientific protocol](docs/EXPERIMENTAL_PROTOCOL.md), [release gates](docs/RELEASE_GATES.md), [handoff](HANDOFF.md), [source migration](provenance/SOURCE_MAP.md), and [reusable EVA artifacts](docs/EVA_ARTIFACTS.md).

## Experiments

| Experiment | Results |
|---|---|
| [EVA solver validation](experiments/eva_validation/README.md) | [Results](results/eva_validation/README.md) |
| [G-set rounding benchmark](experiments/gset_rounding/README.md) | [Results](results/gset_rounding/README.md) |
| [SNAP/DIMACS10 rounding benchmark](experiments/snap_dimacs10_rounding/README.md) | [Results](results/snap_dimacs10_rounding/README.md) |
| [SNAP experiment008 — 100-iteration follow-up](experiments/snap_dimacs10/experiment008/README.md) | [Results](results/snap_dimacs10/experiment008/) |
| [Fixed direction budget comparison](experiments/fixed_direction_budget/README.md) | [Results](results/fixed_direction_budget/README.md) |
| [Equal wall-time comparison](experiments/equal_time_budget/README.md) | [Results](results/equal_time_budget/README.md) |
| [Stopping policy sensitivity](experiments/stopping_sensitivity/README.md) | [Results](results/stopping_sensitivity/README.md) |
| [Extended direction budgets](experiments/extended_budget/README.md) | [Results](results/extended_budget/README.md) |
| [Native Biq Mac Max-Cut benchmark](experiments/biqmac_native_maxcut/README.md) | [Results](results/biqmac_native_maxcut/README.md) |
| [Graph-level paired inference](experiments/paired_inference/README.md) | [Results](results/paired_inference/README.md) |

## Benchmark plan

The draft uses the prescribed rank for G-set and fixed rank 100 for all 15 SNAP/DIMACS10 graphs. Both cohorts use 48 paired rounding starts with master seed 2026. Each graph and start has a distinct stream shared across all six methods. The [E058 pilot](provenance/E058_RANK100.md) documents external development evidence.

The draft also proposes 48 paired starts for each of the 178 native Biq Mac graphs, pending the catalog and reference audit. Across the three cohorts, the proposed primary campaign totals 264 factors and 76,032 trajectories, comprising 20,448 for G-set, 4,320 for SNAP/DIMACS10, and 51,264 for Biq Mac. The repository includes exact graph-level Wilcoxon inference with Holm adjustment and median and significance plots. See the [Biq Mac and inference provenance](provenance/E059_E061.md) and [release gates](docs/RELEASE_GATES.md).

## Central VM provisioning

Use the [Provision Windows experiment environments workflow](.github/workflows/provision-windows.yml) on main to create/update the user-owned CUDA environment and test the physical GPU independently of the experiment branch. See [VM provisioning instructions](docs/VM_PROVISIONING.md). The existing numerical protocol and release gates are unchanged.
