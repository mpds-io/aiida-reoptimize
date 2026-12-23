Workflows
=========

Evaluation
----------

.. autoclass:: aiida_reoptimize.workflows.crystal.evaluators.LatticeProblem
   :members:

.. autoclass:: aiida_reoptimize.workflows.fleur.evaluators.SCFLatticeProblem
   :members:

.. autoclass:: aiida_reoptimize.workflows.fleur.evaluators.RelaxLatticeProblem
   :members:

Registry
--------

.. autofunction:: aiida_reoptimize.workflows.registry.bind_engine

Common Helpers
--------------

.. autofunction:: aiida_reoptimize.workflows._common.output_path_extractor

.. autoclass:: aiida_reoptimize.workflows._common.EngineFacade
   :members:

.. autoclass:: aiida_reoptimize.workflows._common.FixedPyMOOAlgorithmMixin
   :members:

Optimizers
----------

.. autoclass:: aiida_reoptimize.workflows.optimizers.AdamOptimizer
   :members:

.. autoclass:: aiida_reoptimize.workflows.optimizers.CDGOptimizer
   :members:

.. autoclass:: aiida_reoptimize.workflows.optimizers.RMSpropOptimizer
   :members:

.. autoclass:: aiida_reoptimize.workflows.optimizers.BFGSOptimizer
   :members:

.. autoclass:: aiida_reoptimize.workflows.optimizers.PyMOOOptimizer
   :members:

.. autoclass:: aiida_reoptimize.workflows.optimizers.G3PCXOptimizer
   :members:

.. autoclass:: aiida_reoptimize.workflows.optimizers.NRBOOptimizer
   :members:
