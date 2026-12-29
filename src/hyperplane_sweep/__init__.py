"""Weighted Max-Cut research implementation; research software."""
__version__ = "0.8.1.dev0"
from .graph import Graph
from .eva import solve_eva, EVAConfig
from .rounding import run_rounding, RoundingConfig
