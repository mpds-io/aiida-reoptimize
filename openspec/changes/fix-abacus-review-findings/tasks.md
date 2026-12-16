# Tasks

## 1. Reject mis-addressed calculator parameters on dynamic builder namespaces

- [x] 1.1 In `aiida_reoptimize/structure/dynamic_structure.py`, extend `StructureCalculator._set_builder_input` with a pre-check: when `obj` is a `ProcessBuilderNamespace`, collect `declared = [name for name in dir(obj) if not name.startswith('_')]`; if `declared` and `key not in declared`, raise `StructureGenerationError` naming the rejected key and its dotted path before any `setattr`. Verify by building an `AbacusRelaxWorkChain` builder with `{"base": {"abacus": {...}, "meta_convergence": False}}`: it raises naming `base.meta_convergence` (design D1/D2).
- [x] 1.2 Extend `tests/test_abacus_integration.py`: (a) the docstring-shaped relax flags (`base.meta_convergence`, `base.max_meta_convergence_iterations`) raise `StructureGenerationError` at `get_builder` time naming the dotted key; (b) an evaluator-level test where `AbacusRelaxLatticeProblem.generate_structures` with those parameters returns exit 493 `ERROR_STRUCTURE_GENERATION_FAILED`; (c) arbitrary keys on a pure dynamic namespace (`abacus.pseudos = {"Si": <node>}`) still land on the builder; (d) top-level `meta_convergence` / `max_meta_convergence_iterations` still assemble a valid builder. Run `pytest tests/test_abacus_integration.py` — all pass.

## 2. Align the relax guidance with the real builder shape

- [x] 2.1 Fix the `AbacusRelaxLatticeProblem` docstring in `aiida_reoptimize/workflows/Evaluation/abacus_evaluation.py`: the MPDS-style relax flags `meta_convergence = False` and `max_meta_convergence_iterations = 1` are top-level `calculator_parameters` entries, not nested under `base`. Verify by reading the corrected docstring against the port list of the installed `aiida_abacus` (`AbacusRelaxWorkChain.spec().inputs`).
- [x] 2.2 Set `"meta_convergence": False` and `"max_meta_convergence_iterations": 1` at the top level of `calculator_parameters` in `examples/abacus_relax/adam.py`. Verify by assembling the example's exact `calculator_parameters` through `StructureCalculator` with `AbacusRelaxWorkChain` and asserting `builder.meta_convergence` is `Bool(False)`.
- [x] 2.3 Update the `.. note::` in `docs/source/structure-utils.rst`: drop the "(in non-dynamic namespaces)" qualifier and state that unknown keys are rejected on every namespace that declares ports, while pure dynamic mappings (`pseudos`, `monitors`) accept arbitrary keys. Verify with `sphinx-build docs/source <out>` — no new warnings.

## 3. Repair the add-abacus-integration spec delta format

- [x] 3.1 In `openspec/changes/add-abacus-integration/specs/abacus-support/spec.md`, move the seven requirements under a `## ADDED Requirements` section (wording unchanged). Verify with `openspec validate --changes`: `add-abacus-integration` passes with no errors, `fix-abacus-review-findings` passes with only the archive-ordering INFO note.

## 4. Integration checks

- [x] 4.1 Run the full suite and lint: `pytest tests/` (all pass) and `ruff check .` plus `ruff format --check .` (clean). Confirm no regression for FLEUR/CRYSTAL evaluators (their unknown-key tests still pass unchanged).
