# Spec Delta

## MODIFIED Requirements

### Requirement: Engine namespaces
The workflows package SHALL expose evaluator workchains per engine namespace and optimizer facades under the `optimizers` namespace, all importable directly from `aiida_reoptimize.workflows`.

#### Scenario: Importing the fleur namespace
- **WHEN** a user runs `from aiida_reoptimize.workflows import fleur`
- **THEN** the fleur engine's evaluator workchains are accessible as attributes of `fleur`

#### Scenario: Importing the crystal namespace
- **WHEN** a user runs `from aiida_reoptimize.workflows import crystal`
- **THEN** the crystal engine's evaluator workchain is accessible as an attribute of `crystal`

#### Scenario: Importing the optimizer facades
- **WHEN** a user runs `from aiida_reoptimize.workflows import optimizers`
- **THEN** one facade per algorithm (Adam, CDG, RMSprop, BFGS, PyMOO, G3PCX, NRBO) is accessible as an attribute of `optimizers`

### Requirement: Namespace-only public surface
The workflows package SHALL expose only the engine namespaces, the `optimizers` namespace, and no flat per-class re-exports.

#### Scenario: Flat class re-exports are absent
- **WHEN** a user inspects the public names of `aiida_reoptimize.workflows`
- **THEN** only the namespaces are listed and no individual workchain class is re-exported

### Requirement: Engine-free class names
Public classes inside the workflows package SHALL NOT embed the engine name; the engine context SHALL be carried by the namespace or the `engine` input.

#### Scenario: Optimizer facade names carry no engine word
- **WHEN** a user reads the public names of the `optimizers` namespace (e.g. `optimizers.AdamOptimizer`)
- **THEN** no exposed name contains an engine word

#### Scenario: Evaluator class names carry no engine word
- **WHEN** a user reads the public names of the `fleur` and `crystal` namespaces (e.g. `fleur.SCFLatticeProblem`, `crystal.LatticeProblem`)
- **THEN** no exposed name contains the word "Fleur" or "Crystal"

### Requirement: Namespaced AiiDA entry points
The project SHALL register each optimizer facade as `reoptimize.<Optimizer>` and each evaluator as `reoptimize.<engine>.<LatticeProblem>`.

#### Scenario: Submitting an optimizer by entry point
- **WHEN** a user submits a workchain to the AiiDA daemon by entry point name
- **THEN** names of the form `reoptimize.AdamOptimizer` resolve to the corresponding facade class

#### Scenario: Submitting an evaluator by entry point
- **WHEN** a user submits an evaluator to the AiiDA daemon by entry point name
- **THEN** names of the form `reoptimize.fleur.SCFLatticeProblem` and `reoptimize.crystal.LatticeProblem` resolve to the corresponding workchain classes

#### Scenario: Per-engine optimizer entry points are gone
- **WHEN** a user looks up an entry point of the form `reoptimize.fleur.AdamSCFOptimizer` or `reoptimize.crystal.AdamOptimizer`
- **THEN** no entry point with that name is registered

## REMOVED Requirements

### Requirement: Engine namespace content
**Reason:** optimizers are no longer members of engine namespaces; they are engine-free facades and their availability per engine is governed by the engine registry.

## ADDED Requirements

### Requirement: Optimizer facades
Each optimizer facade SHALL accept a required `engine` input and SHALL resolve its evaluator workchain and extractor from the engine registry when it runs; an unknown engine key SHALL be rejected at submission.

#### Scenario: Submitting a facade for an engine
- **WHEN** a user submits `optimizers.AdamOptimizer` with `engine=Str("crystal")` and the algorithm inputs
- **THEN** the workchain evaluates targets with the crystal evaluator and extracts energies along its registered output path

#### Scenario: Unknown engine key is rejected at submission
- **WHEN** a user submits a facade with an `engine` key that is not in the registry
- **THEN** submission fails with a validation error and no process is created

### Requirement: Engine registry
The engine registry SHALL map each engine key to its evaluator workchain and output path, and SHALL import the evaluator lazily so that a missing engine plugin only fails when its key is used.

#### Scenario: Resolving a registered engine
- **WHEN** a facade resolves the key `fleur-scf`
- **THEN** it obtains `SCFLatticeProblem` and the `("output_scf_wc_para", "total_energy")` output path

#### Scenario: Adding an engine
- **WHEN** a new engine key is added to the registry with its evaluator and output path
- **THEN** every optimizer facade becomes submittable for that engine with no other change

#### Scenario: Missing engine plugin stays isolated
- **WHEN** the `aiida_reoptimize.workflows` package is imported without an engine plugin installed
- **THEN** the import succeeds and only facades submitted with that engine's key fail at resolution
