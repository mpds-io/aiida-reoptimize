# Design

## Context

The engine-namespaced-workflows refactor left one class per (engine, algorithm): 24 hand-written binding classes that only set `evaluator_workchain` and `extractor_path` on a generic algorithm via multiple inheritance. The workchain specs never use those attributes - `run_evaluator` and the optimization loop read them from `self` at run time - so the binding can move from class definition to submission. The maintainer chose the facade option: one engine-free class per algorithm, engine selected per run.

## Goals / Non-Goals

**Goals:**

- One optimizer class per algorithm; engines become data in one registry.
- Adding an algorithm or an engine is a one-line change.
- Engine plugins load lazily; a missing plugin only fails when its key is submitted.

**Non-Goals:**

- No change to any algorithm, evaluator, or the dynamic `OptimizerBuilder` path.
- No support for engines outside the registry; no per-engine optimizer subclasses.

## Decisions

**D1 - Facade per algorithm, engine as an input.** `workflows/optimizers.py` declares seven facades, each `class X(EngineFacade, <generic algorithm>)`. `EngineFacade.define` adds a required `engine` Str port; `EngineFacade.initialize` sets `self.evaluator_workchain` and `self.extractor` as instance attributes before the algorithm's own `initialize` runs. The MRO order is the same trick the deleted binding classes used, so no algorithm code changes. Rejected alternative: keep per-engine classes and generate them from the registry - the maintainer wants the copies gone, not generated.

**D2 - Registry as the single engine story.** `workflows/registry.py` maps a key to (evaluator module path, class, output path): `crystal`, `fleur-scf`, `fleur-relax`. `bind_engine` imports the evaluator module lazily via `import_module`, so plugin imports happen at first use and users register custom engines with any importable module path.

**D3 - Submission-time validation.** The `engine` port carries an AiiDA port validator (two-argument signature, returns a message string) that rejects unknown keys before a process is created. This avoids exit-code plumbing and works uniformly for the GD and PyMOO families, whose `initialize` methods propagate exit codes differently.

**D4 - Core asserts dropped.** `evaluator_workchain is not None` and `extractor is not None` asserts in `_OptimizerBase.define` and `_PyMOO_Base.define` are removed: the facades define those attributes as `None` at class level by design. The `OptimizerBuilder` dynamic path binds class attributes itself and never relied on the asserts.

**D5 - Entry points flatten.** `reoptimize.<Optimizer>` for the seven facades, `reoptimize.<engine>.<LatticeProblem>` for the three evaluators - 28 entries become 10. The facade module path `aiida_reoptimize.workflows.optimizers:<Class>` stays daemon-importable, which is the one hard AiiDA constraint on this design.

**D6 - Namespaces keep evaluators.** `fleur` and `crystal` re-export only their evaluators; `workflows/__init__` adds the `optimizers` namespace. `_common.py` stops re-exporting generic algorithm classes - the facades import them from their home modules - and keeps `EngineFacade`, `FixedPyMOOAlgorithmMixin`, and the output-path walker.

## Risks / Trade-offs

- [`process_type` records only the algorithm] -> the engine is visible in inputs, run labels, and child nodes; accepted by the maintainer.
- [Historical processes reference removed entry points] -> they will not load their workchain classes; accepted for this young project, same as the previous rename.
- [Port validator signature is AiiDA-version-sensitive] -> the two-argument form returning `str | None` matches aiida-core 2.6 (local) and 2.9 (server).
