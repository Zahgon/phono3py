"""NJC23 (Green-Kubo) plugin for phono3py conductivity.

Importing this package registers the ``"NJC23-rta"`` and ``"NJC23-lbte"``
methods with the conductivity factory so that
``conductivity_calculator("NJC23-rta", ...)`` and
``conductivity_calculator("NJC23-lbte", ...)`` work out of the box.

"""

from phono3py.conductivity.build_components import VariantContext
from phono3py.conductivity.factory import register_variant
from phono3py.conductivity.heat_capacity_solvers import (
    HeatCapacityMatrixSolver,
)
from phono3py.conductivity.interband_kappa_solvers import (
    InterBandLBTEKappaSolver,
    InterBandRTAKappaSolver,
)
from phono3py.conductivity.njc23.kappa_solvers import compute_njc23_mode_kappa
from phono3py.conductivity.velocity_solvers import VelocityMatrixSolver










register_variant(
    "NJC23",
    make_velocity_solver=_make_velocity_solver,
    make_cv_solver=_make_cv_solver,
    make_rta_kappa_solver=_make_rta_kappa_solver,
    make_lbte_kappa_solver=_make_lbte_kappa_solver,
)
