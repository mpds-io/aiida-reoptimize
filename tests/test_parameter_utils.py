import unittest
from unittest.mock import patch

import numpy as np
from ase import Atoms
from ase.cell import Cell
from ase.lattice import ORC

from aiida_reoptimize.optimizers.parameter_utils import (
    OptimizationParameterError,
    prepare_optimization_parameters,
)


class TestParameterUtils(unittest.TestCase):
    @staticmethod
    def atoms_for_lattice(lattice):
        return Atoms("Mg", scaled_positions=[[0.0, 0.0, 0.0]], cell=lattice.tocell(), pbc=True)

    def test_mismatched_initial_parameters_use_structure_inferred_values(self):
        reports = []
        atoms = self.atoms_for_lattice(ORC(1.0, 2.0, 3.0))

        normalized = prepare_optimization_parameters(
            {"initial_parameters": [1.0, 2.0, 3.0, 90.0]},
            structure=atoms,
            require_bounds=False,
            require_initial_parameters=True,
            reporter=reports.append,
        )

        self.assertEqual(normalized["dimensions"], 3)
        np.testing.assert_allclose(normalized["initial_parameters"], [1.0, 2.0, 3.0])
        self.assertEqual(len(reports), 1)
        self.assertIn("Using structure-inferred initial_parameters instead", reports[0])
        self.assertIn("expected_parameter_names: ('a', 'b', 'c')", reports[0])
        self.assertIn("provided_count: 4", reports[0])
        self.assertIn("<extra_3>=90.0", reports[0])

    def test_bounds_mismatch_error_includes_lattice_diagnostics(self):
        reports = []
        atoms = self.atoms_for_lattice(ORC(1.0, 2.0, 3.0))

        with self.assertRaises(OptimizationParameterError) as ctx:
            prepare_optimization_parameters(
                {
                    "initial_parameters": [1.0, 2.0, 3.0, 90.0],
                    "bounds": [[0.5, 1.5], [1.5, 2.5], [2.5, 3.5], [80.0, 100.0]],
                },
                structure=atoms,
                require_bounds=True,
                require_initial_parameters=False,
                reporter=reports.append,
            )

        message = str(ctx.exception)
        self.assertIn("Length mismatch: 'bounds' contains 4 entries but 3 parameters were inferred", message)
        self.assertIn("Optimization parameter diagnostics:", message)
        self.assertIn("lattice_name: 'ORC'", message)
        self.assertIn("expected_parameter_names: ('a', 'b', 'c')", message)
        self.assertEqual(len(reports), 1)

    def test_initial_parameters_are_inferred_from_structure_when_missing(self):
        atoms = self.atoms_for_lattice(ORC(1.0, 2.0, 3.0))

        normalized = prepare_optimization_parameters(
            {},
            structure=atoms,
            require_bounds=False,
            require_initial_parameters=True,
        )

        self.assertEqual(normalized["dimensions"], 3)
        np.testing.assert_allclose(normalized["initial_parameters"], [1.0, 2.0, 3.0])

    def test_unrestricted_cubic_structure_has_six_variables_and_bounds(self):
        atoms = Atoms("Mg", cell=np.eye(3) * 3, pbc=True)
        with patch.object(Cell, "get_bravais_lattice", side_effect=AssertionError("Symmetry detection is forbidden")):
            normalized = prepare_optimization_parameters(
                {"bounds": 0.1},
                structure=atoms,
                cell_mode="unrestricted",
                require_bounds=True,
                require_initial_parameters=True,
            )
        self.assertEqual(normalized["dimensions"], 6)
        np.testing.assert_allclose(normalized["initial_parameters"], [3, 3, 3, 90, 90, 90])
        np.testing.assert_allclose(normalized["bounds"], [[2.7, 3.3]] * 3 + [[81, 99]] * 3)

    def test_unrestricted_initial_parameters_are_not_replaced_by_cubic_values(self):
        values = [3.1, 2.9, 3.2, 88, 92, 85]
        normalized = prepare_optimization_parameters(
            {"initial_parameters": values, "bounds": [[2, 4]] * 3 + [[80, 100]] * 3},
            structure=Atoms("Mg", cell=np.eye(3) * 3, pbc=True),
            cell_mode="unrestricted",
            require_bounds=True,
            require_initial_parameters=True,
        )
        np.testing.assert_allclose(normalized["initial_parameters"], values)

    def test_unrestricted_wrong_vector_length_is_explicit_error(self):
        with self.assertRaisesRegex(OptimizationParameterError, "requires six initial_parameters"):
            prepare_optimization_parameters(
                {"initial_parameters": [3]},
                structure=Atoms("Mg", cell=np.eye(3) * 3, pbc=True),
                cell_mode="unrestricted",
                require_bounds=False,
                require_initial_parameters=True,
            )

    def test_unknown_cell_mode_is_rejected(self):
        with self.assertRaisesRegex(OptimizationParameterError, "cell_mode must be one of"):
            prepare_optimization_parameters(
                {"initial_parameters": [3]},
                cell_mode="unrestriced",
                require_bounds=False,
                require_initial_parameters=True,
            )


if __name__ == "__main__":
    unittest.main()
