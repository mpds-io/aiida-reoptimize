"""Exercise cell-mode propagation without submitting external calculations."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from aiida import load_profile
from aiida.engine import Runner, WorkChain
from aiida.orm import Dict, Int, List, Str, StructureData
from ase import Atoms

from aiida_reoptimize.base import BasicExtractor, OptimizerBuilder, StaticEvalLatticeProblem
from aiida_reoptimize.optimizers.convex.QN import BFGSOptimizer
from aiida_reoptimize.optimizers.PyMOO.PyMOO import PyMOO_Optimizer


def setUpModule():
    load_profile()


class StructureOnlyCalculator(WorkChain):
    @classmethod
    def define(cls, spec):
        super().define(spec)
        spec.input("structure", valid_type=StructureData)


class LatticeEvaluator(StaticEvalLatticeProblem):
    calculator_workchain = StructureOnlyCalculator


class StaticBFGS(BFGSOptimizer):
    evaluator_workchain = LatticeEvaluator
    extractor = BasicExtractor(lambda outputs: outputs)


class StaticPyMOO(PyMOO_Optimizer):
    evaluator_workchain = LatticeEvaluator
    extractor = BasicExtractor(lambda outputs: outputs)


class TestCellModeWorkflows(unittest.TestCase):
    def setUp(self):
        self.runner = Runner()
        self.addCleanup(self.runner.close)
        self.reference = Atoms("Mg", cell=np.eye(3) * 3, pbc=True)
        self.structure = StructureData(ase=self.reference)
        self.values = [3.1, 2.9, 3.2, 88, 92, 85]

    def process(self, cls, **inputs):
        process = self.runner.instantiate_process(cls, **inputs)
        self.addCleanup(process.close)
        return process

    def test_static_gradient_and_population_optimizers_infer_six_parameters(self):
        for cls, extra in ((StaticBFGS, {}), (StaticPyMOO, {"algorithm_name": Str("GA")})):
            with self.subTest(optimizer=cls.__name__):
                process = self.process(
                    cls,
                    structure=self.structure,
                    cell_mode="unrestricted",
                    parameters=Dict({"bounds": [[2.7, 3.3]] * 3 + [[80, 100]] * 3}),
                    itmax=Int(1),
                    **extra,
                )
                self.assertIsNone(process.initialize())
                if cls is StaticBFGS:
                    np.testing.assert_allclose(process.ctx.parameters, [3, 3, 3, 90, 90, 90])
                    self.assertEqual(len(process.generate_targets().get_list()), 7)
                else:
                    self.assertEqual(process.define_problem().n_var, 6)

    def test_optimizer_forwards_mode_and_evaluator_generates_distorted_cell(self):
        process = self.process(StaticBFGS, structure=self.structure, cell_mode=Str("unrestricted"), parameters=Dict({}))
        node = SimpleNamespace(pk=123, is_finished_ok=True)
        targets = List([self.values])
        with patch(
            "aiida_reoptimize.optimizers.OptimizerBase.run_get_node", return_value=({"evaluation_results": []}, node)
        ) as run:
            process.run_evaluator(targets, calculator_parameters=Dict({}))
        evaluator = self.process(LatticeEvaluator, **run.call_args.kwargs)
        self.assertIsNone(evaluator.generate_structures())
        generated = evaluator.ctx.builders[0].structure.get_ase()
        np.testing.assert_allclose(generated.cell.cellpar(), self.values)

    def test_direct_evaluator_defaults_to_bravais(self):
        evaluator = self.process(
            LatticeEvaluator, structure=self.structure, targets=List([[3.2]]), calculator_parameters=Dict({})
        )
        self.assertIsNone(evaluator.generate_structures())
        np.testing.assert_allclose(evaluator.ctx.builders[0].structure.get_ase().cell.cellpar(), [3.2] * 3 + [90] * 3)

    def test_invalid_candidate_returns_evaluator_generation_error(self):
        evaluator = self.process(
            LatticeEvaluator,
            structure=self.structure,
            cell_mode="unrestricted",
            targets=List([[3, 3, 3, 10, 10, 170]]),
            calculator_parameters=Dict({}),
        )
        with self.assertLogs(level="ERROR"):
            result = evaluator.generate_structures()
        self.assertEqual(result.status, evaluator.exit_codes.ERROR_STRUCTURE_GENERATION_FAILED.status)

    def test_factory_defaults_inference_and_runtime_override_stay_consistent(self):
        for factory_mode, runtime_mode in (("unrestricted", None), ("bravais", "unrestricted")):
            with self.subTest(factory_mode=factory_mode, runtime_mode=runtime_mode):
                factory = OptimizerBuilder.from_ase(
                    optimizer_workchain=BFGSOptimizer,
                    calculator_workchain=StructureOnlyCalculator,
                    extractor=BasicExtractor(lambda outputs: outputs),
                    calculator_parameters={},
                    bulk=self.reference,
                    cell_mode=factory_mode,
                )
                extra = {"cell_mode": runtime_mode} if runtime_mode else {}
                process = self.process(factory.get_optimizer(), parameters=Dict({}), **extra)
                self.assertIsNone(process.initialize())
                np.testing.assert_allclose(process.ctx.parameters, [3, 3, 3, 90, 90, 90])
                evaluator = self.process(
                    factory.evaluator_workchain, targets=List([self.values]), cell_mode="unrestricted"
                )
                with patch.object(evaluator, "submit", return_value=SimpleNamespace()) as submit:
                    evaluator.evaluate()
                generated = submit.call_args.args[0].structure.get_ase()
                np.testing.assert_allclose(generated.cell.cellpar(), self.values)

    def test_mpds_factory_passes_mode_to_structure_calculator(self):
        with patch.object(OptimizerBuilder, "_process_MPDS_query", return_value=self.reference):
            factory = OptimizerBuilder.from_MPDS(
                optimizer_workchain=BFGSOptimizer,
                calculator_workchain=StructureOnlyCalculator,
                extractor=BasicExtractor(lambda outputs: outputs),
                calculator_parameters={},
                mpds_query="Mg/194",
                cell_mode="unrestricted",
            )
        np.testing.assert_allclose(
            factory.evaluator_workchain.problem_builder.dynamic_structure.initial_parameters(), [3, 3, 3, 90, 90, 90]
        )

    def test_builders_accept_plain_strings_and_existing_nodes(self):
        factory = OptimizerBuilder.from_ase(
            optimizer_workchain=BFGSOptimizer,
            calculator_workchain=StructureOnlyCalculator,
            extractor=BasicExtractor(lambda outputs: outputs),
            calculator_parameters={},
            bulk=self.reference,
        )
        for cls in (StaticBFGS, LatticeEvaluator, factory.evaluator_workchain):
            for mode in ("unrestricted", Str("unrestricted")):
                with self.subTest(workchain=cls.__name__, input_type=type(mode).__name__):
                    builder = cls.get_builder()
                    builder.cell_mode = mode
                    self.assertIsInstance(builder.cell_mode, Str)
                    self.assertEqual(builder.cell_mode.value, "unrestricted")
                    if isinstance(mode, Str):
                        self.assertIs(builder.cell_mode, mode)
            with (
                self.subTest(workchain=cls.__name__, invalid_mode=True),
                self.assertRaisesRegex(ValueError, "cell_mode must be one of"),
            ):
                cls.get_builder().cell_mode = "unrestriced"

    def test_unknown_mode_is_rejected_by_aiida_input_validation(self):
        for mode in ("unrestriced", Str("unrestriced")):
            with (
                self.subTest(input_type=type(mode).__name__),
                self.assertRaisesRegex(ValueError, "cell_mode must be one of"),
            ):
                self.process(StaticBFGS, structure=self.structure, parameters=Dict({}), cell_mode=mode)
