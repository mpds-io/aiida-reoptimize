"""Shared machinery for static optimization workchains."""

from aiida.orm import Str

from ..base.Extractors import BasicExtractor
from .registry import ENGINES, bind_engine


def output_path_extractor(path):
    """Build a node-output extractor that walks a nested key path."""

    def _extract(outputs):
        value = outputs
        for key in path:
            value = value[key]
        return value

    return _extract


def _validate_engine(value, _):
    if value.value not in ENGINES:
        return f"Unknown engine '{value.value}'. Registered engines: {', '.join(sorted(ENGINES))}."


class EngineFacade:
    """Bind a generic optimizer to an engine through the ``engine`` input.

    The evaluator and extractor are resolved from the ``engine`` input on
    every access, so they survive process reloads between outline steps.
    """

    @classmethod
    def define(cls, spec):
        super().define(spec)
        spec.input(
            "engine",
            valid_type=Str,
            required=True,
            validator=_validate_engine,
            help=f"Engine key, one of: {', '.join(sorted(ENGINES))}.",
        )

    @property
    def evaluator_workchain(self):
        return bind_engine(self.inputs.engine.value)[0]

    @property
    def extractor(self):
        path = bind_engine(self.inputs.engine.value)[1]
        return BasicExtractor(node_extractor=output_path_extractor(path))


class FixedPyMOOAlgorithmMixin:
    """Mixin that pins a static optimizer WorkChain to a single PyMOO algorithm.

    Subclasses must set the ``fixed_algorithm_name`` class attribute to the
    desired algorithm string (e.g. ``"G3PCX"`` or ``"NRBO"``).
    """

    fixed_algorithm_name = ""

    @classmethod
    def define(cls, spec):
        super().define(spec)
        spec.inputs["algorithm_name"].default = lambda: Str(cls.fixed_algorithm_name)
        spec.inputs["algorithm_name"].help = f"Fixed PyMOO algorithm name ({cls.fixed_algorithm_name})."

    def initialize(self):
        exit_code = super().initialize()
        if exit_code is not None:
            return exit_code
        self.ctx.algorithm_name = self.fixed_algorithm_name


__all__ = ["EngineFacade", "FixedPyMOOAlgorithmMixin"]
