# Design

## Context

`StructureCalculator.get_builder` sets calculator parameters on an AiiDA process builder through `_set_builder_input` (added by the `add-abacus-integration` change): dict values that target a `ProcessBuilderNamespace` are assigned key by key, and plain values go through `setattr`, which the builder validates. AiiDA's `ProcessBuilderNamespace.__setattr__` raises for unknown keys on *non-dynamic* namespaces ("Unknown builder parameter"), but *silently stores* unknown keys on dynamic namespaces. aiida-abacus declares its exposed namespaces dynamic (`abacus`, `base`, `base_final_scf`), and aiida-fleur's `FleurRelaxWorkChain` does the same for `scf` / `final_scf`. As a result, a mis-addressed parameter under those namespaces is swallowed at generation time and either crashes at submission with `Invalid type ... for dynamic port value: expected Data` (raw Python values) or rides along ignored (AiiDA-typed values). The shipped `AbacusRelaxLatticeProblem` docstring demonstrates the trap: it directs the MPDS relax flags to `base.meta_convergence` / `base.max_meta_convergence_iterations`, which are top-level ports of `AbacusRelaxWorkChain`. See proposal.md for the review scope.

Namespace introspection facts (verified against aiida-core 2.6.4 and aiida-abacus 0.3.1): `ProcessBuilder` and `ProcessBuilderNamespace` both expose `__dir__` returning `_valid_fields` (the declared port names) plus underscore-prefixed instance attributes; pure dynamic mappings such as `abacus.pseudos` and `abacus.monitors` declare no ports; `abacus.metadata.options` declares its option ports.

## Goals / Non-Goals

**Goals:**

- Mis-addressed calculator parameters fail at builder-generation time with a `StructureGenerationError` that names the key and its dotted path, on every kind of builder namespace.
- Arbitrary keys on pure dynamic mappings (pseudopotentials, monitors, and similar future cases) keep working.
- The relax-evaluator guidance, the relax example, and the `structure-utils.rst` note match the real builder shapes.
- The in-flight `add-abacus-integration` change becomes archivable with the current CLI.

**Non-Goals:**

- Changing how AiiDA itself validates dynamic namespaces (upstream behavior).
- Supporting magnetic-moment structures for ABACUS or new ABACUS inputs (unchanged from `add-abacus-integration`).
- Refactoring the 16-name re-export lists duplicated across the `workflows` package inits (consistent with the FLEUR/CRYSTAL pattern; out of scope).

## Decisions

### D1: Detect declared ports via `dir()`, reject undeclared keys before `setattr`

**Choice**: In `_set_builder_input`, when the target `obj` is a `ProcessBuilderNamespace`, compute `declared = [name for name in dir(obj) if not name.startswith('_')]`. If `declared` is non-empty and `key` is not in it, raise `StructureGenerationError` naming the rejected key and its dotted path — before the dict-recursion branch and before `setattr`.

**Rationale**: `ProcessBuilderNamespace.__dir__` is public introspection returning exactly the declared port names. For non-dynamic namespaces the pre-check only replaces AiiDA's "Unknown builder parameter" message with the clearer dotted-path one (both already surface as `StructureGenerationError`). For dynamic namespaces it is the only way to catch the swallow, since `setattr` succeeds there.

**Alternatives considered**: reading `obj._valid_fields` or `obj._port_namespace.ports` (underscore-private AiiDA internals; `dir()` is the public equivalent); detecting the failure after `setattr` (impossible — on dynamic namespaces the store succeeds).

### D2: Namespaces without declared ports keep accepting arbitrary keys

**Choice**: The pre-check fires only when the namespace declares at least one port (`declared` non-empty). Namespaces like `abacus.pseudos`, `abacus.monitors`, and other pure dynamic mappings accept any key unchanged.

**Rationale**: A dynamic namespace that declares ports (`abacus`, `base`, `scf`) is a fixed input set that happens to tolerate extras; a namespace declaring nothing exists precisely to carry arbitrary keys (element symbols, monitor names). Rejecting everything unknown would break pseudopotential and monitor mappings.

**Alternative considered**: rejecting unknown keys on every dynamic namespace (breaks `pseudos` / `monitors`); logging a warning instead of raising (keeps the late, cryptic submission failure for raw values and the silent ignore for Data values).

### D3: Correct the relax-flag guidance to the top-level ports

**Choice**: The `AbacusRelaxLatticeProblem` docstring names `meta_convergence` and `max_meta_convergence_iterations` as top-level `calculator_parameters` entries; `examples/abacus_relax/adam.py` sets them accordingly; the `structure-utils.rst` note drops the "(in non-dynamic namespaces)" qualifier and states the behavior guaranteed by D1/D2.

**Rationale**: Both flags are top-level ports of `AbacusRelaxWorkChain` (verified against the installed `aiida_abacus` 0.3.1 spec). With D1, the old docstring wording would now fail fast at generation time — the guidance and the mechanism must agree.

### D4: Repair the `add-abacus-integration` spec delta format

**Choice**: Move the requirements of that change under a `## ADDED Requirements` section (content unchanged), so `openspec validate` parses them and the change can be archived.

**Rationale**: The current CLI ignores bare `### Requirement:` headers outside delta sections (`openspec validate` reports "No delta sections found" for that change), so it cannot currently be archived — and this change's `MODIFIED` requirement can only sync once that archive creates the `abacus-support` main spec. This is a mechanical format fix to artifacts shipped in the reviewed commits.

## Risks / Trade-offs

- [Behavior change for pass-through keys] → A calculator that deliberately consumed unknown keys on a declared-ports dynamic namespace would now fail at generation. No such consumer exists today (aiida-abacus `abacus` / `base` / `base_final_scf` and FLEUR relax `scf` / `final_scf` ignore extra keys), and the new failure is early with the dotted path in the message.
- [Introspection relies on AiiDA internals exposed via `__dir__`] → `ProcessBuilderNamespace.__dir__` returning `_valid_fields` is stable across aiida-core 2.x; the new tests pin the behavior and would catch a change on upgrade.
- [Archive ordering] → This change's delta syncs only after `add-abacus-integration` is archived (its spec creates `abacus-support`); recorded in the proposal and enforced by D4 making that archive possible.

## Migration Plan

Single commit: harden `_set_builder_input`, fix the docstring / example / docs note, repair the old delta format, extend the tests. No stored data or persisted workflows are affected; in-flight workchains are untouched. Rollback is reverting the commit.

## Open Questions

None.
