"""Static optimizer workchains exposed by aiida-reoptimize."""

from .Crystal import (
    AdamCrystalOptimizer,
    BFGSCrystalOptimizer,
    CDGCrystalOptimizer,
    G3PCXCrystalOptimizer,
    NRBOCrystalOptimizer,
    PyMOOCrystalOptimizer,
    RMSpropCrystalOptimizer,
)
from .FleurRelax import (
    AdamFleurRelaxOptimizer,
    BFGSFleurRelaxOptimizer,
    CDGFleurRelaxOptimizer,
    G3PCXFleurRelaxOptimizer,
    NRBOFleurRelaxOptimizer,
    PyMOOFleurRelaxOptimizer,
    RMSpropFleurRelaxOptimizer,
)
from .FleurSCF import (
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
    from .Abacus import (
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
