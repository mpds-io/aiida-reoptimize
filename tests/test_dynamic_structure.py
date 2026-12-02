import unittest
from unittest.mock import patch

import numpy as np
from aiida import load_profile
from ase import Atoms
from ase.cell import Cell
from ase.lattice import BCT, MCL, ORC

from aiida_reoptimize.structure.dynamic_structure import (
    DynamicStructure,
    ParameterVectorMismatchError,
    StructureCalculator,
    StructureGenerationError,
    _merge_magnetic_calc_parameters,
)
from aiida_reoptimize.structure.magmoms_utils import (
    MagneticMomentPreservationError,
    ase_to_structure_preserving_cell_and_magmoms,
)


def setUpModule():
    load_profile()


class BuilderWithCalcParameters:
    def __init__(self):
        self.calc_parameters = None
        self.structure = None


class BuilderWithoutCalcParameters:
    def __init__(self):
        self.structure = None


class CalculatorWithCalcParameters:
    @staticmethod
    def get_builder():
        return BuilderWithCalcParameters()


class CalculatorWithoutCalcParameters:
    @staticmethod
    def get_builder():
        return BuilderWithoutCalcParameters()


class TestDynamicStructure(unittest.TestCase):
    @staticmethod
    def atoms_for_lattice(lattice):
        return Atoms("Mg", scaled_positions=[[0.0, 0.0, 0.0]], cell=lattice.tocell(), pbc=True)

    def assert_cell_allclose(self, atoms, expected):
        np.testing.assert_allclose(atoms.cell.array, expected, atol=1e-12)

    def test_orc_boundary_equal_axes_generates_structure(self):
        dynamic_structure = DynamicStructure(self.atoms_for_lattice(ORC(1.0, 2.0, 3.0)))

        generated = dynamic_structure([2.0, 2.0, 3.0])

        self.assert_cell_allclose(generated, np.diag([2.0, 2.0, 3.0]))

    def test_orc_unsorted_axes_are_not_reordered_by_standardization(self):
        dynamic_structure = DynamicStructure(self.atoms_for_lattice(ORC(1.0, 2.0, 3.0)))

        generated = dynamic_structure([2.5, 1.5, 3.0])

        self.assert_cell_allclose(generated, np.diag([2.5, 1.5, 3.0]))

    def test_bct_candidate_keeps_frozen_lattice_cell(self):
        dynamic_structure = DynamicStructure(self.atoms_for_lattice(BCT(2.0, 3.0)))

        generated = dynamic_structure([2.0, 3.0])

        self.assert_cell_allclose(generated, BCT(2.0, 3.0).tocell().array)

    def test_mcl_right_angle_candidate_keeps_frozen_lattice_cell(self):
        lattice = MCL(1.0, 2.0, 3.0, 80.0)
        dynamic_structure = DynamicStructure(self.atoms_for_lattice(lattice))

        generated = dynamic_structure([1.0, 2.0, 3.0, 90.0])

        self.assert_cell_allclose(generated, lattice._cell(1.0, 2.0, 3.0, 90.0))

    def test_reference_structure_is_not_mutated(self):
        reference = self.atoms_for_lattice(ORC(1.0, 2.0, 3.0))
        original_cell = reference.cell.array.copy()
        original_positions = reference.get_positions().copy()

        DynamicStructure(reference)([2.0, 2.0, 3.0])

        np.testing.assert_allclose(reference.cell.array, original_cell, atol=1e-12)
        np.testing.assert_allclose(reference.get_positions(), original_positions, atol=1e-12)

    def test_unrestricted_cubic_cell_can_break_all_cell_symmetry(self):
        reference = Atoms("Fe2", scaled_positions=[[0.1, 0.2, 0.3], [0.5, 0.5, 0.5]], cell=np.eye(3) * 3, pbc=True)
        reference.set_initial_magnetic_moments([1, -1])
        with patch.object(Cell, "get_bravais_lattice", side_effect=AssertionError("Symmetry detection is forbidden")):
            dynamic = DynamicStructure(reference, cell_mode="unrestricted")
        self.assertEqual(dynamic.parameter_names, ("a", "b", "c", "alpha", "beta", "gamma"))
        np.testing.assert_allclose(dynamic.initial_parameters(), [3, 3, 3, 90, 90, 90])
        values = [3.1, 2.9, 3.2, 88, 92, 85]
        generated = dynamic(values)
        np.testing.assert_allclose(generated.cell.cellpar(), values)
        np.testing.assert_allclose(generated.get_scaled_positions(), reference.get_scaled_positions())
        np.testing.assert_allclose(generated.get_initial_magnetic_moments(), [1, -1])
        np.testing.assert_allclose(reference.cell.array, np.eye(3) * 3)

    def test_unrestricted_keeps_reference_basis_orientation_and_handedness(self):
        for reflection in (1, -1):
            with self.subTest(reflection=reflection):
                reference = Atoms(
                    "Mg", scaled_positions=[[0.1, 0.2, 0.3]], cell=Cell.fromcellpar([4, 3, 2, 85, 95, 80]), pbc=True
                )
                reference.rotate(37, "z", rotate_cell=True)
                reference.cell[0] *= reflection
                dynamic = DynamicStructure(reference, cell_mode="unrestricted")
                same = dynamic(dynamic.initial_parameters())
                np.testing.assert_allclose(same.cell.array, reference.cell.array, atol=1e-12)
                np.testing.assert_allclose(same.positions, reference.positions, atol=1e-12)
                candidate = dynamic([4.1, 2.9, 2.2, 88, 92, 85])
                self.assertEqual(candidate.cell.handedness, reference.cell.handedness)
                self.assertAlmostEqual(np.dot(candidate.cell[0], reference.cell[0]), 4.1 * 4)

    def test_unrestricted_rejects_invalid_candidate_cells(self):
        dynamic = DynamicStructure(Atoms("Mg", cell=np.eye(3) * 3, pbc=True), cell_mode="unrestricted")
        for values in (
            [0, 3, 3, 90, 90, 90],
            [-1, 3, 3, 90, 90, 90],
            [np.nan, 3, 3, 90, 90, 90],
            [3, 3, 3, np.inf, 90, 90],
            [3, 3, 3, 0, 90, 90],
            [3, 3, 3, 180, 90, 90],
            [3, 3, 3, 10, 10, 170],
            [3, 3, 3, 60, 60, 120],
            [1e-200, 1e-200, 1e-200, 90, 90, 90],
        ):
            with (
                self.subTest(values=values),
                self.assertLogs(level="ERROR"),
                self.assertRaises(StructureGenerationError),
            ):
                dynamic(values)

    def test_unrestricted_rejects_wrong_vector_size_and_invalid_reference(self):
        dynamic = DynamicStructure(Atoms("Mg", cell=np.eye(3) * 3, pbc=True), cell_mode="unrestricted")
        with self.assertRaisesRegex(ParameterVectorMismatchError, "expected 6 values"):
            dynamic([3])
        with self.assertRaisesRegex(ValueError, "non-singular 3D reference"):
            DynamicStructure(Atoms("Mg", cell=[3, 3, 0]), cell_mode="unrestricted")

    def test_unrestricted_builder_preserves_distortion_and_magnetic_moments(self):
        reference = Atoms("Fe2", scaled_positions=[[0, 0, 0], [0.5, 0.5, 0.5]], cell=np.eye(3) * 3, pbc=True)
        reference.set_initial_magnetic_moments([1, -1])
        calculator = StructureCalculator(reference, CalculatorWithCalcParameters, {}, cell_mode="unrestricted")
        values = [3.1, 2.9, 3.2, 88, 92, 85]
        builder = calculator.get_builder(values)
        generated = builder.structure.get_ase()
        np.testing.assert_allclose(generated.cell.cellpar(), values)
        np.testing.assert_allclose(generated.get_scaled_positions(), reference.get_scaled_positions())
        self.assertEqual([site.kind_name for site in builder.structure.sites], ["Fe1", "Fe2"])
        self.assertEqual(builder.calc_parameters.get_dict()["atom_magmom_Fe2"]["bmu"], -1)

    def test_wrong_vector_length_raises(self):
        dynamic_structure = DynamicStructure(self.atoms_for_lattice(ORC(1.0, 2.0, 3.0)))

        with self.assertRaises(ParameterVectorMismatchError):
            dynamic_structure([1.0, 2.0])

    def test_wrong_vector_length_error_includes_lattice_diagnostics(self):
        dynamic_structure = DynamicStructure(self.atoms_for_lattice(ORC(1.0, 2.0, 3.0)))

        with self.assertRaises(ParameterVectorMismatchError) as ctx:
            dynamic_structure([1.0, 2.0, 3.0, 4.0])

        message = str(ctx.exception)
        self.assertIn("Parameter vector length mismatch", message)
        self.assertIn("Structure generation diagnostics:", message)
        self.assertIn("expected_parameter_names: ('a', 'b', 'c')", message)
        self.assertIn("candidate_length: 4", message)
        self.assertIn("extra_value_count: 1", message)
        self.assertIn("<extra_3>=4.0", message)

    def test_structure_calculator_reports_target_index_on_vector_mismatch(self):
        reports = []
        structure_calculator = StructureCalculator(
            structure=self.atoms_for_lattice(ORC(1.0, 2.0, 3.0)),
            calculator=CalculatorWithCalcParameters,
            calculator_parameters={},
            reporter=reports.append,
        )

        with self.assertRaises(ParameterVectorMismatchError):
            structure_calculator.get_builder([1.0, 2.0, 3.0, 4.0], target_index=7)

        self.assertEqual(len(reports), 1)
        self.assertIn("Structure calculator diagnostics:", reports[0])
        self.assertIn("target_index: 7", reports[0])
        self.assertIn("calculator_workchain:", reports[0])
        self.assertIn("extra_value_count: 1", reports[0])

    def test_structure_input_path_error_includes_diagnostics(self):
        structure_calculator = StructureCalculator(
            structure=self.atoms_for_lattice(ORC(1.0, 2.0, 3.0)),
            calculator=CalculatorWithCalcParameters,
            calculator_parameters={},
            structure_keyword=("missing", "structure"),
        )

        with self.assertRaises(StructureGenerationError) as ctx:
            structure_calculator.get_builder([2.0, 2.0, 3.0], target_index=2)

        message = str(ctx.exception)
        self.assertIn("Cannot find 'missing' in structure input path", message)
        self.assertIn("stage: 'structure_input_injection'", message)
        self.assertIn("target_index: 2", message)

    def test_ase_initial_magmoms_survive_dynamic_structure_generation(self):
        reference = Atoms(
            "Fe2",
            scaled_positions=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
            cell=ORC(1.0, 2.0, 3.0).tocell(),
            pbc=True,
        )
        reference.set_initial_magnetic_moments([1.0, -1.0])

        generated = DynamicStructure(reference)([2.0, 2.0, 3.0])

        self.assertIn("initial_magmoms", generated.arrays)
        np.testing.assert_allclose(generated.get_initial_magnetic_moments(), [1.0, -1.0])

    def test_magnetic_structure_conversion_preserves_cell_positions_and_kinds(self):
        atoms = Atoms(
            "Fe2",
            scaled_positions=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
            cell=np.diag([2.5, 1.5, 3.0]),
            pbc=True,
        )
        atoms.set_initial_magnetic_moments([1.0, -1.0])

        structure, calc_parameters, kind_magmoms = ase_to_structure_preserving_cell_and_magmoms(atoms)

        np.testing.assert_allclose(structure.cell, atoms.cell.array, atol=1e-12)
        np.testing.assert_allclose([site.position for site in structure.sites], atoms.get_positions(), atol=1e-12)
        self.assertEqual([site.kind_name for site in structure.sites], ["Fe1", "Fe2"])
        self.assertEqual(kind_magmoms, {"Fe1": 1.0, "Fe2": -1.0})
        self.assertEqual(calc_parameters["comp"], {"jspins": 2})
        self.assertEqual(calc_parameters["atom_magmom_Fe1"]["id"], 26.1)
        self.assertEqual(calc_parameters["atom_magmom_Fe1"]["bmu"], 1.0)
        self.assertEqual(calc_parameters["atom_magmom_Fe2"]["id"], 26.2)
        self.assertEqual(calc_parameters["atom_magmom_Fe2"]["bmu"], -1.0)

    def test_zero_initial_magmoms_do_not_require_magnetic_calc_parameters(self):
        atoms = Atoms(
            "Fe2",
            scaled_positions=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
            cell=np.diag([2.0, 2.0, 3.0]),
            pbc=True,
        )
        atoms.set_initial_magnetic_moments([0.0, 0.0])

        _, calc_parameters, kind_magmoms = ase_to_structure_preserving_cell_and_magmoms(atoms)

        self.assertEqual(calc_parameters, {})
        self.assertEqual(kind_magmoms, {"Fe1": 0.0})

    def test_magnetic_calc_parameter_merge_preserves_user_atom_settings(self):
        merged = _merge_magnetic_calc_parameters(
            {
                "atom": {"element": "Fe", "rmt": 2.2, "lmax": 8},
                "comp": {"kmax": 3.7},
            },
            {
                "atom_magmom_Fe1": {"element": "Fe", "id": 26.1, "bmu": 1.0},
                "comp": {"jspins": 2},
            },
        )

        self.assertEqual(merged["comp"], {"kmax": 3.7, "jspins": 2})
        self.assertEqual(
            merged["atom_magmom_Fe1"],
            {"element": "Fe", "rmt": 2.2, "lmax": 8, "id": 26.1, "bmu": 1.0},
        )

    def test_structure_calculator_injects_magnetic_calc_parameters(self):
        atoms = Atoms(
            "Fe2",
            scaled_positions=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
            cell=ORC(1.0, 2.0, 3.0).tocell(),
            pbc=True,
        )
        atoms.set_initial_magnetic_moments([1.0, -1.0])
        structure_calculator = StructureCalculator(
            structure=atoms,
            calculator=CalculatorWithCalcParameters,
            calculator_parameters={"calc_parameters": {"atom": {"element": "Fe", "jri": 981}}},
        )

        builder = structure_calculator.get_builder([2.0, 2.0, 3.0])
        calc_parameters = builder.calc_parameters.get_dict()

        np.testing.assert_allclose(builder.structure.cell, np.diag([2.0, 2.0, 3.0]), atol=1e-12)
        self.assertEqual([site.kind_name for site in builder.structure.sites], ["Fe1", "Fe2"])
        self.assertEqual(calc_parameters["atom_magmom_Fe1"]["jri"], 981)
        self.assertEqual(calc_parameters["atom_magmom_Fe1"]["bmu"], 1.0)
        self.assertEqual(calc_parameters["atom_magmom_Fe2"]["bmu"], -1.0)
        self.assertEqual(calc_parameters["comp"], {"jspins": 2})

    def test_noncollinear_initial_magmoms_raise(self):
        atoms = Atoms(
            "Fe2",
            scaled_positions=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
            cell=np.diag([2.0, 2.0, 3.0]),
            pbc=True,
        )
        atoms.set_initial_magnetic_moments([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])

        with self.assertRaises(MagneticMomentPreservationError):
            ase_to_structure_preserving_cell_and_magmoms(atoms)

    def test_magnetic_structure_requires_calc_parameters_port(self):
        atoms = Atoms(
            "Fe2",
            scaled_positions=[[0.0, 0.0, 0.0], [0.5, 0.5, 0.5]],
            cell=ORC(1.0, 2.0, 3.0).tocell(),
            pbc=True,
        )
        atoms.set_initial_magnetic_moments([1.0, -1.0])
        structure_calculator = StructureCalculator(
            structure=atoms,
            calculator=CalculatorWithoutCalcParameters,
            calculator_parameters={},
        )

        with self.assertRaises(MagneticMomentPreservationError):
            structure_calculator.get_builder([2.0, 2.0, 3.0])

    def test_orc_to_tet_symmetry_change_generates_valid_structure(self):
        dynamic_structure = DynamicStructure(self.atoms_for_lattice(ORC(1.0, 2.0, 3.0)))

        generated = dynamic_structure([2.0, 2.0, 3.0])

        self.assert_cell_allclose(generated, np.diag([2.0, 2.0, 3.0]))

    def test_orc_to_cub_symmetry_change_generates_valid_structure(self):
        dynamic_structure = DynamicStructure(self.atoms_for_lattice(ORC(1.0, 2.0, 3.0)))

        generated = dynamic_structure([2.0, 2.0, 2.0])

        self.assert_cell_allclose(generated, np.diag([2.0, 2.0, 2.0]))

    def test_mcl_to_orc_symmetry_change_generates_valid_structure(self):
        lattice = MCL(1.0, 2.0, 3.0, 80.0)
        dynamic_structure = DynamicStructure(self.atoms_for_lattice(lattice))

        generated = dynamic_structure([1.0, 2.0, 3.0, 90.0])

        self.assert_cell_allclose(generated, lattice._cell(1.0, 2.0, 3.0, 90.0))


if __name__ == "__main__":
    unittest.main()
