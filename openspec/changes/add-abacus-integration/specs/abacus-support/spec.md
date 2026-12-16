## ADDED Requirements

### Requirement: ABACUS static evaluators
The package SHALL provide static evaluator workchains `AbacusSCFLatticeProblem` (bound to `AbacusBaseWorkChain`) and `AbacusRelaxLatticeProblem` (bound to `AbacusRelaxWorkChain`) that inherit from `StaticEvalLatticeProblem`, are registered as `aiida.workflows` entry points, and inject the generated structure into the calculator builder at the code-specific structure path.

#### Scenario: SCF evaluator injects structure into the abacus namespace
- **WHEN** `AbacusSCFLatticeProblem` is submitted with a `structure`, `targets`, and `calculator_parameters` containing `codes = {"abacus.code": "abacus@<host>"}`
- **THEN** each generated structure is placed at `abacus.structure` of the `AbacusBaseWorkChain` builder and the code is placed at `abacus.code`

#### Scenario: Relax evaluator injects structure at the top level
- **WHEN** `AbacusRelaxLatticeProblem` is submitted with `codes = {"base.abacus.code": "abacus@<host>"}`
- **THEN** the generated structure is placed at the top-level `structure` port of the `AbacusRelaxWorkChain` builder and the code is placed at `base.abacus.code`

### Requirement: Optional ABACUS dependency
The package SHALL ship `aiida-abacus` as the optional `abacus` extra instead of a hard dependency, and the ABACUS imports of the `aiida_reoptimize.workflows` package SHALL be guarded so that importing the package succeeds when no `aiida_abacus` module is installed, while the FLEUR and CRYSTAL workchains remain importable.

#### Scenario: FLEUR/CRYSTAL-only installation
- **WHEN** the package is installed without the `abacus` extra and without any `aiida_abacus` provider
- **THEN** `aiida_reoptimize.workflows` imports successfully, its `__all__` contains no ABACUS names, and the FLEUR/CRYSTAL entry points resolve

#### Scenario: MPDS deployment with the patched fork
- **WHEN** an installation provides `aiida_abacus` through a patched fork (e.g. the internal aiida-penteract repo pinned by mpds-aiida)
- **THEN** the ABACUS evaluators and optimizers import against the fork, and no second `aiida_abacus` is pulled in by aiida-reoptimize

### Requirement: Explicit k-point meshes
Static evaluators that declare a `kpoints_keyword` SHALL accept a top-level `kpoints_mesh` entry (list of three mesh divisions) in `calculator_parameters`, and SHALL attach to every generated builder a `KpointsData` node whose cell matches the generated structure and whose mesh is the requested one, placed at the `kpoints_keyword` path of the calculator builder.

#### Scenario: SCF evaluation with an explicit mesh
- **WHEN** `AbacusSCFLatticeProblem` receives `calculator_parameters` with `kpoints_mesh = [8, 8, 8]`
- **THEN** every generated builder carries a `KpointsData` at `kpoints` with mesh `[8, 8, 8]` and the cell of the generated (distorted) structure

#### Scenario: Relax evaluation with an explicit mesh
- **WHEN** `AbacusRelaxLatticeProblem` receives `calculator_parameters` with `kpoints_mesh = [8, 8, 8]`
- **THEN** every generated builder carries the `KpointsData` at `base.kpoints`

#### Scenario: Evaluator without k-points support rejects the mesh
- **WHEN** an evaluator without a `kpoints_keyword` receives `kpoints_mesh` in `calculator_parameters`
- **THEN** the evaluator exits with `ERROR_STRUCTURE_GENERATION_FAILED` and submits no calculators

#### Scenario: No mesh requested
- **WHEN** `calculator_parameters` contain no `kpoints_mesh`
- **THEN** the k-points input of the calculator builder is left unset and `kpoints_distance` (if given) keeps its usual meaning

### Requirement: ABACUS static optimizers
The package SHALL provide for each of the seven shipped algorithms (Adam, CDG, RMSprop, BFGS, PyMOO, G3PCX, NRBO) a static optimizer workchain for ABACUS SCF and one for ABACUS relax, all registered as `aiida.workflows` entry points and reading the objective value from `("misc", "total_energy")`.

#### Scenario: Optimizer reads the total energy
- **WHEN** an ABACUS evaluation finishes successfully
- **THEN** the bound extractor returns `outputs["misc"]["total_energy"]` (total energy in eV) as the objective value

#### Scenario: Failed evaluations are penalized
- **WHEN** an ABACUS calculation fails or the `misc` output is missing
- **THEN** the extractor returns the configured penalty value instead

### Requirement: Nested calculator parameters
`StructureCalculator` SHALL set dictionary-valued calculator parameters that target an AiiDA input namespace key by key instead of replacing the whole namespace, and SHALL raise `StructureGenerationError` when the builder rejects a parameter.

#### Scenario: Partial namespace parameters are accepted
- **WHEN** calculator parameters contain `{"abacus": {"parameters": {...}}}` without the required `structure` sub-port
- **THEN** the builder accepts each sub-key individually and the structure is injected afterwards without port validation errors

#### Scenario: Unknown parameter is reported as a structure generation failure
- **WHEN** calculator parameters contain a key that is not a port of the calculator builder
- **THEN** `StructureCalculator.get_builder` raises `StructureGenerationError` naming the rejected key

### Requirement: Dotted code references
The `codes` mapping of `calculator_parameters` SHALL accept dotted paths that address nested calculator namespaces, while flat keys keep placing codes at the top level.

#### Scenario: Nested code reference
- **WHEN** `calculator_parameters` contains `codes = {"abacus.code": "abacus@localhost"}`
- **THEN** the loaded `Code` node ends up at `calculator_parameters["abacus"]["code"]` before the builder is assembled

#### Scenario: Flat code reference stays unchanged
- **WHEN** `calculator_parameters` contains `codes = {"fleur": "fleur@host"}`
- **THEN** the loaded `Code` node ends up at the top level of the calculator parameters, as before

### Requirement: ABACUS examples and documentation
The package SHALL ship runnable examples for ABACUS SCF (Adam, CDG) and ABACUS relax (Adam via `OptimizerBuilder`), and its documentation SHALL list the ABACUS evaluators, optimizers, entry points, code referencing conventions, the `misc.total_energy` objective, the `abacus` optional extra, the `kpoints_mesh` convention, and the MPDS deployment notes (patched fork instead of the extra, `flat_output` under yascheduler, SCF-convergence caveat).

#### Scenario: User submits a static ABACUS optimization
- **WHEN** a user follows the static-workflows documentation or an ABACUS example
- **THEN** they can submit e.g. `BFGSAbacusSCFOptimizer` via `submit()` with a code referenced as `"abacus.code"` and obtain lattice parameters minimizing the total energy
