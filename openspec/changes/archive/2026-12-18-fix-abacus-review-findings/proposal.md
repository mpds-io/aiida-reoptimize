# Proposal

## Why

A review of the two ABACUS commits on `feat/abacus` (`22b2450` "feat: abacus integration" and `60985a4` "feat: align ABACUS support with the MPDS ABACUS workflows") found one shipped bug and one generic gap that turns calculator-parameter typos into late, cryptic failures. The `AbacusRelaxLatticeProblem` docstring tells users to nest the MPDS relax flags under `base.*`, but `meta_convergence` and `max_meta_convergence_iterations` are top-level ports of `AbacusRelaxWorkChain`: following the docstring verbatim passes structure generation (the `base` namespace is dynamic, so the bogus key is silently swallowed) and then crashes at submission with an opaque dynamic-port validation error, or would be silently ignored for AiiDA-typed values. The same mistake class is easy to make because `StructureCalculator._set_builder_input` accepts unknown keys on any dynamic AiiDA input namespace (aiida-abacus declares `abacus`, `base`, and `base_final_scf` dynamic). Everything else in the two commits was verified sound: the full test suite passes, ruff is clean, the docs build, all 16 new entry points resolve, the example parameter sets validate against the real `aiida_abacus` ports, `uv.lock` matches `pyproject.toml`, and no dead code or debug leftovers were found.

## What Changes

- Fix the `AbacusRelaxLatticeProblem` docstring: the MPDS-style relax flags `meta_convergence = False` and `max_meta_convergence_iterations = 1` are top-level `calculator_parameters` entries, not nested under `base`.
- Harden `StructureCalculator._set_builder_input`: a key that is not a declared port of the target builder namespace raises `StructureGenerationError` naming the dotted path, also when the namespace is dynamic (today such keys are silently swallowed there and fail at submission, or are silently ignored). Namespaces without declared ports — pure dynamic mappings such as `abacus.pseudos` or `abacus.monitors` — keep accepting arbitrary keys.
- Update the `docs/source/structure-utils.rst` note, which currently documents the silent-swallow as a limitation ("unknown ports (in non-dynamic namespaces)").
- Set the MPDS-style relax flags in `examples/abacus_relax/adam.py` so the example matches the corrected guidance.
- Extend `tests/test_abacus_integration.py`: the docstring-shaped `base.meta_convergence` now fails at generation time with `StructureGenerationError` naming the key; arbitrary keys on pure-dynamic namespaces (`pseudos`) still pass; top-level relax flags still pass; the existing suite and ruff keep passing.

No dead code was found in the reviewed commits; nothing is removed.

## Capabilities

### New Capabilities

### Modified Capabilities

- `abacus-support`: the "Nested calculator parameters" requirement changes — the rejection of undeclared parameter keys extends to dynamic namespaces that declare ports, while namespaces without declared ports keep accepting arbitrary keys. (The capability is introduced by the in-flight `add-abacus-integration` change and does not exist in the main specs yet; this change must be synced after that one.)

## Impact

- `aiida_reoptimize/structure/dynamic_structure.py`: `_set_builder_input` gains a declared-ports check. Behavioral change: unknown keys on dynamic namespaces with declared ports now raise `StructureGenerationError` at builder-generation time (exit 493 for static evaluators) instead of failing at submission with a cryptic message or being silently ignored.
- `aiida_reoptimize/workflows/Evaluation/abacus_evaluation.py`: docstring correction only.
- `docs/source/structure-utils.rst`: note rewording.
- `examples/abacus_relax/adam.py`: adds the two MPDS-style relax flags.
- `tests/test_abacus_integration.py`: new tests.
- CRYSTAL and FLEUR evaluators are unaffected in behavior (their top-level namespaces are not dynamic, so unknown keys already raise); the FLEUR relax `scf` / `final_scf` namespaces gain the same typo protection.
- Ordering: this delta must be synced/archived after `add-abacus-integration`, which creates the `abacus-support` capability in the main specs.
