from dataclasses import dataclass
@dataclass(frozen=True)
class RoundingConfig:
    regime:str='patience'
    patience:int=300
    max_rounds:int=5000
    direction_budget:int=100000
    wall_seconds:float=100.
    workers:int=1
