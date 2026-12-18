# abacus-support Specification

## Purpose

ABACUS as a supported simulation engine for static lattice optimization: evaluator and optimizer workchains bound to the internal `aiida-penteract` fork (providing the `aiida_abacus` module), shipped as the optional `abacus` extra so FLEUR/CRYSTAL-only installations keep working.

## Requirements

### Requirement: ABACUS static evaluators
The package SHALL provide static evaluator workchains `AbacusSCFLatticeProblem` (bound to `AbacusBaseWorkChain`) and `AbacusRelaxLatticeProblem` (bound to `AbacusRelaxWorkChain`) that inherit from `StaticEvalLatticeProblem`, are registered as `aiida.workflows` entry points, and inject the generated structure into the calculator builder at the code-specific structure path.

#### Scenario: SCF evaluator injects structure into the abacus namespace
- **WHEN** `AbacusSCFLatticeProblem` is submitted with a `structure`, `targets`, and `calculator_parameters` containing `codes = {"abacus.code": "abacus@<host>"}`
- **THEN** each generated structure is placed at `abacus.structure` of the `AbacusBaseWorkChain` builder and the code is placed at `abacus.code`

#### Scenario: Relax evaluator injects structure at the top level
- **WHEN** `AbacusRelaxLatticeProblem` is submitted with `codes = {"base.abacus.code": "abacus@<host>"}`
- **THEN** the generated structure is placed at the top-level `structure` port of the `AbacusRelaxWorkChain` builder and the code is placed at `base.abacus.code`

### Requirement: Optional ABACUS dependency
The package SHALL ship the internal `aiida-penteract` fork (providing the `aiida_abacus` module under the `aiida-abacus` distribution name) as the optional `abacus` extra instead of a hard dependency, and the ABACUS imports of the `aiida_reoptimize.workflows` package SHALL be guarded so that importing the package succeeds when no `aiida_abacus` module is installed, while the FLEUR and CRYSTAL workchains remain importable.

#### Scenario: FLEUR/CRYSTAL-only installation
- **WHEN** the package is installed without the `abacus` extra and without any `aiida_abacus` provider
- **THEN** `aiida_reoptimize.workflows` imports successfully, its `__all__` contains no ABACUS names, and the FLEUR/CRYSTAL entry points resolve

#### Scenario: Installation with the patched fork
- **WHEN** the `abacus` extra is installed (or `aiida_abacus` is otherwise provided by the `aiida-penteract` fork)
- **THEN** the ABACUS evaluators and optimizers import against the fork, and no second `aiida_abacus` is pulled in by aiida-reoptimize

### Requirement: ABACUS static optimizers
The package SHALL provide for each of the seven shipped algorithms (Adam, CDG, RMSprop, BFGS, PyMOO, G3PCX, NRBO) a static optimizer workchain for ABACUS SCF and one for ABACUS relax, all registered as `aiida.workflows` entry points and reading the objective value from `("misc", "total_energy")`.

#### Scenario: Optimizer reads the total energy
- **WHEN** an ABACUS evaluation finishes successfully
- **THEN** the bound extractor returns `outputs["misc"]["total_energy"]` (total energy in eV) as the objective value

#### Scenario: Failed evaluations are penalized
- **WHEN** an ABACUS calculation fails or the `misc` output is missing
- **THEN** the extractor returns the configured penalty value instead

### Requirement: Nested calculator parameters
`StructureCalculator` SHALL set dictionary-valued calculator parameters that target an AiiDA input namespace key by key instead of replacing the whole namespace, and SHALL raise `StructureGenerationError` naming the parameter and its dotted path when a key is not a declared port of the builder namespace it targets — including namespaces that accept dynamic keys — so that mis-addressed parameters fail at builder-generation time (exit `ERROR_STRUCTURE_GENERATION_FAILED` for static evaluators) instead of at submission time or being silently ignored. Namespaces without declared ports (pure dynamic mappings, e.g. pseudopotential or monitor mappings) SHALL keep accepting arbitrary keys.

#### Scenario: Partial namespace parameters are accepted
- **WHEN** calculator parameters contain `{"abacus": {"parameters": {...}}}` without the required `structure` sub-port
- **THEN** the builder accepts each sub-key individually and the structure is injected afterwards without port validation errors

#### Scenario: Unknown parameter is reported as a structure generation failure
- **WHEN** calculator parameters contain a key that is not a declared port of the calculator builder or of the nested namespace it addresses (e.g. `base.meta_convergence` for `AbacusRelaxWorkChain`, whose `meta_convergence` input is a top-level port)
- **THEN** `StructureCalculator.get_builder` raises `StructureGenerationError` naming the rejected key and its dotted path, before any structure is generated or submitted

#### Scenario: Arbitrary keys on pure dynamic namespaces are accepted
- **WHEN** a calculator parameter targets a dynamic namespace that declares no ports (e.g. a pseudopotential mapping keyed by element symbol)
- **THEN** the key is accepted and set on the builder unchanged

#### Scenario: Correctly addressed parameters pass unchanged
- **WHEN** calculator parameters address declared ports, including top-level ports of the relax workchain (e.g. `meta_convergence` and `max_meta_convergence_iterations`) and nested ones (e.g. `base.abacus.parameters`)
- **THEN** the builder is assembled without errors and every value reaches its port

### Requirement: Dotted code references
The `codes` mapping of `calculator_parameters` SHALL accept dotted paths that address nested calculator namespaces, while flat keys keep placing codes at the top level.

#### Scenario: Nested code reference
- **WHEN** `calculator_parameters` contains `codes = {"abacus.code": "abacus@localhost"}`
- **THEN** the loaded `Code` node ends up at `calculator_parameters["abacus"]["code"]` before the builder is assembled

#### Scenario: Flat code reference stays unchanged
- **WHEN** `calculator_parameters` contains `codes = {"fleur": "fleur@host"}`
- **THEN** the loaded `Code` node ends up at the top level of the calculator parameters, as before

### Requirement: ABACUS examples and documentation
The package SHALL ship runnable examples for ABACUS SCF (Adam, CDG) and ABACUS relax (Adam via `OptimizerBuilder`), and its documentation SHALL list the ABACUS evaluators, optimizers, entry points, code referencing conventions, the `misc.total_energy` objective, the `abacus` optional extra, and the MPDS deployment notes (patched fork instead of the extra, `flat_output` under yascheduler, SCF-convergence caveat).

#### Scenario: User submits a static ABACUS optimization
- **WHEN** a user follows the static-workflows documentation or an ABACUS example
- **THEN** they can submit e.g. `BFGSAbacusSCFOptimizer` via `submit()` with a code referenced as `"abacus.code"` and obtain lattice parameters minimizing the total energy
