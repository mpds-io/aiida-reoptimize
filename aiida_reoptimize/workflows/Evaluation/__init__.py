"""Static evaluator workchains exposed by aiida-reoptimize."""

from .crystal_evaluation import CrystalLatticeProblem
from .fleur_evaluators import FleurRelaxLatticeProblem, FleurSCFLatticeProblem

__all__ = [
    "CrystalLatticeProblem",
    "FleurRelaxLatticeProblem",
    "FleurSCFLatticeProblem",
]

try:  # aiida-abacus is an optional dependency (extra ``abacus``)
    from .abacus_evaluation import AbacusRelaxLatticeProblem, AbacusSCFLatticeProblem
except ImportError:  # pragma: no cover - depends on the installed extras
    pass
else:
    __all__ += ["AbacusRelaxLatticeProblem", "AbacusSCFLatticeProblem"]
