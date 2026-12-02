"""Cell parameterizations shared by structure generation and optimizer setup."""

import numpy as np
from ase.cell import Cell

CELL_MODES = ("bravais", "unrestricted")


def validate_cell_mode(value, _port=None):
    """Return an AiiDA input validation error, or ``None`` for a supported mode."""
    mode = getattr(value, "value", value)
    if mode not in CELL_MODES:
        return f"cell_mode must be one of {CELL_MODES}; got {mode!r}."
    return None


class UnrestrictedCell:
    """Six cell parameters without lattice classification or axis reordering.

    Lengths are in angstroms and angles in degrees. The reference cell's
    orientation and handedness are retained through a fixed orthogonal map.
    """

    name = "unrestricted"
    parameters = ("a", "b", "c", "alpha", "beta", "gamma")

    def __init__(self, cell):
        reference = Cell(cell)
        if not np.all(np.isfinite(reference.array)) or np.linalg.matrix_rank(reference.array) != 3:
            raise ValueError("Unrestricted mode requires a finite, non-singular 3D reference cell.")
        self._initial = dict(zip(self.parameters, reference.cellpar().tolist(), strict=True))
        canonical = self._canonical_cell(list(self._initial.values()))
        self._orientation = np.linalg.solve(canonical, reference.array)

    def vars(self):
        """Return the six parameters of the supplied reference cell."""
        return self._initial.copy()

    @staticmethod
    def _canonical_cell(values):
        values = np.asarray(values, dtype=float)
        if not np.all(np.isfinite(values)):
            raise ValueError("Unrestricted cell parameters must be finite numbers.")
        if np.any(values[:3] <= 0):
            raise ValueError("Unrestricted cell lengths must be positive.")
        if np.any(values[3:] <= 0) or np.any(values[3:] >= 180):
            raise ValueError("Unrestricted cell angles must be strictly between 0 and 180 degrees.")
        cosines = np.cos(np.deg2rad(values[3:]))
        volume_factor = 1 + 2 * np.prod(cosines) - np.sum(cosines**2)
        if volume_factor <= 1e-12:
            raise ValueError("Unrestricted cell angles define an impossible or nearly singular cell.")
        cell = Cell.fromcellpar(values).array
        volume = np.linalg.det(cell)
        if not np.all(np.isfinite(cell)) or not np.isfinite(volume) or volume <= 0:
            raise ValueError("Unrestricted cell parameters must produce a finite cell with positive volume.")
        return cell

    def _cell(self, a, b, c, alpha, beta, gamma):
        return self._canonical_cell([a, b, c, alpha, beta, gamma]) @ self._orientation


def get_cell_parameterization(cell, cell_mode="bravais"):
    """Return the initial Bravais lattice or a symmetry-independent cell model."""
    error = validate_cell_mode(cell_mode)
    if error is not None:
        raise ValueError(error)
    if cell_mode == "unrestricted":
        return UnrestrictedCell(cell)
    return cell.get_bravais_lattice()
