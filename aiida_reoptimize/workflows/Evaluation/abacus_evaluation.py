"""Static evaluator workchains for ABACUS-based lattice calculations."""

from aiida.orm import List
from aiida_abacus.workflows.base import AbacusBaseWorkChain
from aiida_abacus.workflows.relax import AbacusRelaxWorkChain

from ...base.Evaluation import StaticEvalLatticeProblem


class AbacusSCFLatticeProblem(StaticEvalLatticeProblem):
    """Evaluate lattice perturbations with the ABACUS base (SCF) workchain.

    Inputs inherited from :class:`StaticEvalLatticeProblem`:

    - ``structure``: source crystal structure.
    - ``targets``: list of lattice parameter perturbations.
    - ``calculator_parameters``: inputs forwarded to ``AbacusBaseWorkChain``.
      The ABACUS calculation inputs live in the ``abacus`` namespace, so the
      code is referenced via ``codes = {"abacus.code": "abacus@<host>"}``.
    - ``structure_keyword``: path to the structure input in the builder
      (defaults to ``["abacus", "structure"]``).

    The top-level ``kpoints_mesh`` entry of ``calculator_parameters``
    (e.g. ``[8, 8, 8]``) is turned into a ``KpointsData`` node matched to
    every generated structure and attached at the ``kpoints`` input, mirroring
    how the MPDS ABACUS workflows (mpds-aiida) request explicit meshes.
    Alternatively, pass ``kpoints_distance`` to let the workchain pick the
    mesh automatically.
    """

    calculator_workchain = AbacusBaseWorkChain
    kpoints_keyword = ("kpoints",)

    @classmethod
    def define(cls, spec):
        super().define(spec)
        # ABACUS calculation inputs are exposed under the `abacus` namespace,
        # so the generated structure has to be injected there.
        spec.inputs["structure_keyword"].default = lambda: List(["abacus", "structure"])


class AbacusRelaxLatticeProblem(StaticEvalLatticeProblem):
    """Evaluate lattice perturbations with the ABACUS relax workchain.

    Inputs inherited from :class:`StaticEvalLatticeProblem`:

    - ``structure``: source crystal structure.
    - ``targets``: list of lattice parameter perturbations.
    - ``calculator_parameters``: inputs forwarded to ``AbacusRelaxWorkChain``.
      The ABACUS calculation inputs live in the ``base.abacus`` namespace, so
      the code is referenced via ``codes = {"base.abacus.code": "abacus@<host>"}``.
    - ``structure_keyword``: path to the structure input in the builder
      (defaults to ``["structure"]``).

    The top-level ``kpoints_mesh`` entry of ``calculator_parameters``
    (e.g. ``[8, 8, 8]``) is turned into a ``KpointsData`` node matched to
    every generated structure and attached at the ``base.kpoints`` input.
    MPDS-style relax runs also set the top-level ``meta_convergence = False``
    and ``max_meta_convergence_iterations = 1`` entries of
    ``calculator_parameters`` — both are top-level inputs of
    ``AbacusRelaxWorkChain``, not nested under ``base`` — to run a single
    ABACUS ``cell-relax`` per evaluation.
    """

    calculator_workchain = AbacusRelaxWorkChain
    kpoints_keyword = ("base", "kpoints")
