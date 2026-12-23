# Tasks

## 1. Registry and facade machinery

- [x] 1.1 Create `workflows/registry.py` with the `ENGINES` mapping (`crystal`, `fleur-scf`, `fleur-relax`) and lazy `bind_engine`. Verify: `python -c "from aiida_reoptimize.workflows.registry import bind_engine"` succeeds.
- [x] 1.2 Rewrite `workflows/_common.py`: replace `StaticOptimizerBinding` with `EngineFacade` (engine port + validator + runtime binding), keep `FixedPyMOOAlgorithmMixin` and `output_path_extractor`, drop the generic re-exports. Verify: `python -c "from aiida_reoptimize.workflows._common import EngineFacade, FixedPyMOOAlgorithmMixin"` succeeds.
- [x] 1.3 Remove the evaluator/extractor asserts from `_OptimizerBase.define` and `_PyMOO_Base.define`. Verify: `grep -n "assert cls.evaluator_workchain" aiida_reoptimize/optimizers/` returns nothing.

## 2. Facades and namespaces

- [x] 2.1 Create `workflows/optimizers.py` with the seven facades. Verify: `python -c "from aiida_reoptimize.workflows.optimizers import AdamOptimizer, CDGOptimizer, RMSpropOptimizer, BFGSOptimizer, PyMOOOptimizer, G3PCXOptimizer, NRBOOptimizer"` succeeds.
- [x] 2.2 Delete `fleur/scf.py`, `fleur/relax.py`, `crystal/optimizers.py`; rewrite `fleur/__init__.py` and `crystal/__init__.py` to evaluators only; add `optimizers` to `workflows/__init__.py`. Verify: `python -c "from aiida_reoptimize.workflows import fleur, crystal, optimizers"` and `fleur.__all__ == ['RelaxLatticeProblem', 'SCFLatticeProblem']`.

## 3. Entry points

- [x] 3.1 Rewrite the `aiida.workflows` block in `pyproject.toml` to the seven `reoptimize.<Optimizer>` facades plus the three evaluator points. Verify: every entry point target imports and `grep -c "reoptimize\." pyproject.toml` returns 10.

## 4. Docs and examples

- [x] 4.1 Update `README.md`, `docs/source/api/workflows.rst`, `docs/source/getting-started.rst`, `docs/source/static-workflows.rst`, and the example scripts to the facade form. Verify: `grep -rn "SCFOptimizer\|RelaxOptimizer\|crystal.optimizers\|fleur.scf\|fleur.relax" README.md docs/ examples/` returns nothing.

## 5. Verification

- [x] 5.1 Import smoke: `python -c "import aiida_reoptimize.workflows"`, every entry point target resolves, and `ruff check` passes on the changed files. Additionally: `sphinx-build` passes, and an end-to-end run on a temporary sqlite profile runs `AdamOptimizer` (exit 0, converged to the dummy minimum) and `G3PCXOptimizer` (exit 0) through a registered dummy engine, with an unknown engine key rejected at submission.

## Workflow follow-up

- Archive `engine-namespaced-workflows` first, then this change: the delta MODIFIES requirements that only exist after the first change archives.
