# Proposal

## Why

Every static optimizer is re-declared per engine as a copy class that only freezes `evaluator_workchain` and `extractor_path` onto one generic algorithm. That is 24 hand-written classes across `fleur/scf.py`, `fleur/relax.py`, and `crystal/optimizers.py`, none containing logic, and every new algorithm or engine multiplies them again (the pending L-BFGS branch would add four more). The workchain specs are already engine-independent — the evaluator is only touched at run time — so the binding can move from class definition to submission.

## What Changes

- **BREAKING** Replace the per-engine optimizer classes with one facade per algorithm in `workflows/optimizers.py` (Adam, CDG, RMSprop, BFGS, PyMOO, G3PCX, NRBO), bound to an engine at submission via a required `engine` input.
- **BREAKING** Delete `fleur/scf.py`, `fleur/relax.py`, and `crystal/optimizers.py`; the `fleur` and `crystal` namespaces keep only their evaluators.
- Add `workflows/registry.py`: engine keys (`crystal`, `fleur-scf`, `fleur-relax`) mapped to evaluator workchain and output path, imported lazily. `workflows/_common.py` replaces `StaticOptimizerBinding` with `EngineFacade`.
- Drop the `evaluator_workchain`/`extractor` asserts in `_OptimizerBase.define` and `_PyMOO_Base.define`; the engine port validator rejects unknown keys at submission instead.
- **BREAKING** Entry points become `reoptimize.<Optimizer>` for the seven facades plus the three evaluator points (28 -> 10).
- Update `pyproject.toml`, README, docs pages, and example scripts mechanically.

## Capabilities

### Modified Capabilities
- `engine-workflows`: namespaces expose evaluators only; optimizers are engine-free facades submitted with an `engine` key.

## Impact

- Code: `aiida_reoptimize/workflows/` plus three assert lines in `aiida_reoptimize/optimizers/`. `base/`, `problems/`, `structure/` untouched.
- API: `fleur.AdamSCFOptimizer`-style imports become `workflows.optimizers.AdamOptimizer` with `engine=Str("fleur-scf")`.
- Users: docs and examples updated in place; `process_type` records the algorithm, the engine lives in inputs, labels, and child nodes.
- Risk: previously submitted processes reference removed entry points. Accepted for this young project.
