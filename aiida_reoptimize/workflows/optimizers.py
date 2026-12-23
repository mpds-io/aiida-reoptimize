"""Engine-free optimizer facades bound per submission via the ``engine`` input."""

from ..optimizers.convex.GD import (
    AdamOptimizer as _AdamOptimizer,
)
from ..optimizers.convex.GD import (
    ConjugateGradientOptimizer as _ConjugateGradientOptimizer,
)
from ..optimizers.convex.GD import (
    RMSpropOptimizer as _RMSpropOptimizer,
)
from ..optimizers.convex.QN import BFGSOptimizer as _BFGSOptimizer
from ..optimizers.PyMOO.PyMOO import PyMOO_Optimizer as _PyMOO_Optimizer
from ._common import EngineFacade, FixedPyMOOAlgorithmMixin


class AdamOptimizer(EngineFacade, _AdamOptimizer):
    """Adam optimizer for any registered engine."""


class CDGOptimizer(EngineFacade, _ConjugateGradientOptimizer):
    """Conjugate-gradient optimizer for any registered engine."""


class RMSpropOptimizer(EngineFacade, _RMSpropOptimizer):
    """RMSprop optimizer for any registered engine."""


class BFGSOptimizer(EngineFacade, _BFGSOptimizer):
    """BFGS optimizer for any registered engine."""


class PyMOOOptimizer(EngineFacade, _PyMOO_Optimizer):
    """PyMOO optimizer for any registered engine."""


class G3PCXOptimizer(FixedPyMOOAlgorithmMixin, EngineFacade, _PyMOO_Optimizer):
    """G3PCX optimizer for any registered engine."""

    fixed_algorithm_name = "G3PCX"


class NRBOOptimizer(FixedPyMOOAlgorithmMixin, EngineFacade, _PyMOO_Optimizer):
    """NRBO optimizer for any registered engine."""

    fixed_algorithm_name = "NRBO"
