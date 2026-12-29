"""Versioned stopping policies for rounding trajectories."""
from dataclasses import dataclass


@dataclass(frozen=True)
class RoundingConfig:
    # G-Set/SNAP protocol v7: stop after the configured number of
    # consecutive non-improving native iterations; wall time is telemetry only.
    regime: str = "patience"
    iteration_patience: int = 10
    gw_patience_enabled: bool = True  # False in the G-Set v9 protocol
    patience_seconds: float = 60.0
    max_rounds: int = 500000
    direction_budget: int = 100000000
    wall_seconds: float = 1000.0
    workers: int = 32
    # Independently audited mathematical certificate, if one is available.
    certified_optimum: float | None = None
    optimality_tolerance: float = 1e-8
    # Published benchmark optimum: reaching it stops only this method/seed.
    # This is not an independently generated mathematical certificate.
    reference_target: float | None = None
    stop_on_reference_target: bool = False
    reference_target_tolerance: float = 1e-6
    reference_target_status: str | None = None
    reference_target_source: str | None = None
    reference_target_source_url: str | None = None
    reference_target_registry_sha256: str | None = None
    checkpoint_every_rounds: int = 10
    checkpoint_seconds: float = 30.0
