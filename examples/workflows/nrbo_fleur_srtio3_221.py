from aiida import load_profile
from aiida.engine import submit
from aiida.orm import Dict, Int, Str, StructureData
from ase.spacegroup import crystal

from aiida_reoptimize.workflows.optimizers import NRBOOptimizer

load_profile()

# Cubic SrTiO3, space group Pm-3m (221)
a = 3.905
atoms = crystal(
    ["Sr", "Ti", "O"],
    basis=[(0.0, 0.0, 0.0), (0.5, 0.5, 0.5), (0.5, 0.5, 0.0)],
    spacegroup=221,
    cellpar=[a, a, a, 90, 90, 90],
)

optimizer_parameters = {
    "engine": Str("fleur-scf"),
    "itmax": Int(100),
    "structure": StructureData(ase=atoms),
    "parameters": Dict(
        {
            "bounds": [[a * 0.8, a * 1.2]],
            "algorithm_settings": {"pop_size": 5},
            "calculator_parameters": {
                "codes": {
                    "inpgen": "inpgen@local_machine",
                    "fleur": "fleur@yascheduler",
                },
                "options": {
                    "resources": {
                        "num_machines": 1,
                        "num_mpiprocs_per_machine": 2,
                        "num_cores_per_mpiproc": 4,
                    },
                    "max_wallclock_seconds": 6 * 60 * 60,
                },
            },
        }
    ),
}

result = submit(NRBOOptimizer, **optimizer_parameters)
print(f"Submitted NRBOOptimizer: {result.pk}")
