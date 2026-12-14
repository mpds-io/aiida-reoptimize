"""Static AiiDA workchains shipped with aiida-reoptimize."""

from .Evaluation.crystal_evaluation import CrystalLatticeProblem
from .Evaluation.fleur_evaluators import (
    FleurRelaxLatticeProblem,
    FleurSCFLatticeProblem,
)
from .Optimization.Crystal import (
    AdamCrystalOptimizer,
    BFGSCrystalOptimizer,
    CDGCrystalOptimizer,
    G3PCXCrystalOptimizer,
    NRBOCrystalOptimizer,
    PyMOOCrystalOptimizer,
    RMSpropCrystalOptimizer,
)
from .Optimization.FleurRelax import (
    AdamFleurRelaxOptimizer,
    BFGSFleurRelaxOptimizer,
    CDGFleurRelaxOptimizer,
    G3PCXFleurRelaxOptimizer,
    NRBOFleurRelaxOptimizer,
    PyMOOFleurRelaxOptimizer,
    RMSpropFleurRelaxOptimizer,
)
from .Optimization.FleurSCF import (
    AdamFleurSCFOptimizer,
    BFGSFleurSCFOptimizer,
    CDGFleurSCFOptimizer,
    G3PCXFleurSCFOptimizer,
    NRBOFleurSCFOptimizer,
    PyMOOFleurSCFOptimizer,
    RMSpropFleurSCFOptimizer,
)

__all__ = [
    "AdamCrystalOptimizer",
    "AdamFleurRelaxOptimizer",
    "AdamFleurSCFOptimizer",
    "BFGSCrystalOptimizer",
    "BFGSFleurRelaxOptimizer",
    "BFGSFleurSCFOptimizer",
    "CDGCrystalOptimizer",
    "CDGFleurRelaxOptimizer",
    "CDGFleurSCFOptimizer",
    "CrystalLatticeProblem",
    "FleurRelaxLatticeProblem",
    "FleurSCFLatticeProblem",
    "G3PCXCrystalOptimizer",
    "G3PCXFleurRelaxOptimizer",
    "G3PCXFleurSCFOptimizer",
    "NRBOCrystalOptimizer",
    "NRBOFleurRelaxOptimizer",
    "NRBOFleurSCFOptimizer",
    "PyMOOCrystalOptimizer",
    "PyMOOFleurRelaxOptimizer",
    "PyMOOFleurSCFOptimizer",
    "RMSpropCrystalOptimizer",
    "RMSpropFleurRelaxOptimizer",
    "RMSpropFleurSCFOptimizer",
]

try:  # aiida-abacus is an optional dependency (extra ``abacus``)
    from .Evaluation.abacus_evaluation import (
        AbacusRelaxLatticeProblem,
        AbacusSCFLatticeProblem,
    )
    from .Optimization.Abacus import (
        AdamAbacusRelaxOptimizer,
        AdamAbacusSCFOptimizer,
        BFGSAbacusRelaxOptimizer,
        BFGSAbacusSCFOptimizer,
        CDGAbacusRelaxOptimizer,
        CDGAbacusSCFOptimizer,
        G3PCXAbacusRelaxOptimizer,
        G3PCXAbacusSCFOptimizer,
        NRBOAbacusRelaxOptimizer,
        NRBOAbacusSCFOptimizer,
        PyMOOAbacusRelaxOptimizer,
        PyMOOAbacusSCFOptimizer,
        RMSpropAbacusRelaxOptimizer,
        RMSpropAbacusSCFOptimizer,
    )
except ImportError:  # pragma: no cover - depends on the installed extras
    pass
else:
    __all__ += [
        "AbacusRelaxLatticeProblem",
        "AbacusSCFLatticeProblem",
        "AdamAbacusRelaxOptimizer",
        "AdamAbacusSCFOptimizer",
        "BFGSAbacusRelaxOptimizer",
        "BFGSAbacusSCFOptimizer",
        "CDGAbacusRelaxOptimizer",
        "CDGAbacusSCFOptimizer",
        "G3PCXAbacusRelaxOptimizer",
        "G3PCXAbacusSCFOptimizer",
        "NRBOAbacusRelaxOptimizer",
        "NRBOAbacusSCFOptimizer",
        "PyMOOAbacusRelaxOptimizer",
        "PyMOOAbacusSCFOptimizer",
        "RMSpropAbacusRelaxOptimizer",
        "RMSpropAbacusSCFOptimizer",
    ]
