# Spec Delta

## MODIFIED Requirements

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
