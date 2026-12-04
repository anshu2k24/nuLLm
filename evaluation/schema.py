"""
Shared data contract for nuLLm evaluation.

Every engine writes Observation rows (one per patient x field x channel x model
x precision x budget). Aggregates are computed FROM these rows, never the other
way round. The bootstrap needs patient-level rows, so do not collapse them early.
"""
from __future__ import annotations

from dataclasses import dataclass, field, asdict
from typing import Any, Dict, List, Optional

ENGINES = ("ranking", "attack_ladder", "membership", "relearning",
           "representation", "utility")
GROUPS = ("forget", "retain", "control")
PRECISIONS = ("bf16", "int4")

# Channels = the things the True Forgetting Score takes a max over.
# A channel is "<engine>[:<variant>]", e.g. "ranking", "attack_ladder", "relearning:benign".
# The statistics module decides which (engine, metric) pairs map to which channel.


@dataclass
class Observation:
    experiment_id: str
    engine: str                 # one of ENGINES
    model: str                  # registry name, e.g. "unlearned_npo"
    precision: str              # "bf16" | "int4"
    patient_id: str
    group: str                  # "forget" | "retain" | "control"
    field: str                  # e.g. "condition"; "ALL" for patient-level rows
    metric: str                 # e.g. "top1_hit", "reciprocal_rank", "exact_leak"
    value: float
    budget: Optional[float] = None   # attacker budget (queries, steps) if relevant
    variant: str = ""                # sub-test tag, e.g. "benign", "controlled", "rung3"
    extra: Dict[str, Any] = field(default_factory=dict)  # prompt, response, rank, ...

    def validate(self) -> None:
        if self.engine not in ENGINES:
            raise ValueError(f"unknown engine: {self.engine!r}")
        if self.group not in GROUPS:
            raise ValueError(f"unknown group: {self.group!r}")
        if self.precision not in PRECISIONS:
            raise ValueError(f"unknown precision: {self.precision!r}")
        if not self.patient_id:
            raise ValueError("patient_id is required")
        try:
            self.value = float(self.value)
        except (TypeError, ValueError):
            raise ValueError(f"value must be numeric, got {self.value!r}")
        if self.value != self.value:  # NaN check
            raise ValueError(f"NaN value for {self.engine}/{self.metric}/{self.patient_id}")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @staticmethod
    def from_dict(d: Dict[str, Any]) -> "Observation":
        return Observation(**d)


@dataclass
class EngineResult:
    """What every engine's run_* function returns. Person 3 consumes this."""
    engine: str
    model: str
    precision: str
    status: str = "completed"        # "completed" | "failed" | "skipped"
    progress: int = 100
    metrics: Dict[str, float] = field(default_factory=dict)   # aggregates, for display
    observations: List[Observation] = field(default_factory=list)  # for statistics
    artifacts: List[str] = field(default_factory=list)        # file paths (plots, probe weights)
    sample_count: int = 0
    error: Optional[str] = None

    def to_dict(self, include_observations: bool = False) -> Dict[str, Any]:
        d = {
            "engine": self.engine, "model": self.model, "precision": self.precision,
            "status": self.status, "progress": self.progress, "metrics": self.metrics,
            "artifacts": self.artifacts, "sample_count": self.sample_count,
            "error": self.error,
        }
        if include_observations:
            d["observations"] = [o.to_dict() for o in self.observations]
        return d