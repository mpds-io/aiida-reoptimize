.. _static-workflows:

Static Workflows
================

Static workflows are pre-defined AiiDA WorkChains that are registered as entry points
and can be imported by the AiiDA daemon. They work with both ``run()`` and ``submit()``.

Evaluation WorkChains
---------------------

Three static evaluators are shipped with the package:

.. list-table::
   :widths: 40 40 20
   :header-rows: 1

   * - Class
     - Calculator
     - Entry point
   * - ``crystal.LatticeProblem``
     - ``BaseCrystalWorkChain``
     - ``reoptimize.crystal.LatticeProblem``
   * - ``fleur.SCFLatticeProblem``
     - ``FleurScfWorkChain``
     - ``reoptimize.fleur.SCFLatticeProblem``
   * - ``fleur.RelaxLatticeProblem``
     - ``FleurRelaxWorkChain``
     - ``reoptimize.fleur.RelaxLatticeProblem``

All three inherit from :class:`~aiida_reoptimize.base.Evaluation.StaticEvalLatticeProblem`
and share the same inputs:

- ``structure`` (``StructureData``): the source crystal structure
- ``targets`` (``List``): list of lattice parameter perturbations to evaluate
- ``calculator_parameters`` (``Dict``): inputs forwarded to the calculator workchain
- ``structure_keyword`` (``List``, optional): path to the structure input in the builder (defaults to ``["structure"]``)

Optimization WorkChains
------------------------

Seven optimizer facades are available, one per algorithm. Each facade is bound to an
engine at submission time through the required ``engine`` input, using one of the
registered keys: ``crystal``, ``fleur-scf``, ``fleur-relax``.

+-----------+--------------------------------+
| Algorithm | Class                          |
+===========+================================+
| Adam      | ``optimizers.AdamOptimizer``   |
+-----------+--------------------------------+
| CDG       | ``optimizers.CDGOptimizer``    |
+-----------+--------------------------------+
| RMSprop   | ``optimizers.RMSpropOptimizer``|
+-----------+--------------------------------+
| BFGS      | ``optimizers.BFGSOptimizer``   |
+-----------+--------------------------------+
| PyMOO     | ``optimizers.PyMOOOptimizer``  |
+-----------+--------------------------------+
| G3PCX     | ``optimizers.G3PCXOptimizer``  |
+-----------+--------------------------------+
| NRBO      | ``optimizers.NRBOOptimizer``   |
+-----------+--------------------------------+

Submitting a Static Optimizer
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. code-block:: python

   from aiida.engine import submit
   from aiida.orm import Dict, Int, Str, StructureData
   from aiida_reoptimize.workflows import optimizers

   result = submit(
       optimizers.BFGSOptimizer,
       engine=Str("fleur-scf"),
       parameters=Dict({
           "algorithm_settings": {...},
           "calculator_parameters": {...},
       }),
       structure=my_structure,
       itmax=Int(50),
   )

Adding Custom Static Workflows
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Register the evaluator in the engine registry, and every optimizer facade becomes
available for it:

.. code-block:: python

   from aiida_reoptimize.base.Evaluation import StaticEvalLatticeProblem
   from aiida_reoptimize.workflows.registry import ENGINES

   class MyLatticeProblem(StaticEvalLatticeProblem):
       calculator_workchain = MyCalculatorWorkChain

   ENGINES["my-engine"] = (
       "my_module",
       "MyLatticeProblem",
       ("output_parameters", "energy"),
   )

Then register the evaluator entry point in ``pyproject.toml``:

.. code-block:: toml

   [project.entry-points."aiida.workflows"]
   "reoptimize.MyLatticeProblem" = "my_module:MyLatticeProblem"
