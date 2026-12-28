"""Versioned stopping policies for rounding trajectories."""
from dataclasses import dataclass


@dataclass(frozen=True)
class RoundingConfig:
    # Production G-Set/SNAP policy: stop only when both iteration and elapsed-time
    # stagnation thresholds are met, or when the hard wall-clock cap is reached.
    regime: str = "combined_patience"
    iteration_patience: int = 10
    patience_seconds: float = 60.0
    max_rounds: int = 500000
    direction_budget: int = 100000000
    wall_seconds: float = 1000.0
    # PHS candidate evaluations use this many concurrent CPU worker threads.
    workers: int = 32
    # Retained only for explicit low-level direction-budget experiments.
    certified_optimum: float | None = None
    optimality_tolerance: float = 1e-8
    checkpoint_every_rounds: int = 10
    checkpoint_seconds: float = 30.0
