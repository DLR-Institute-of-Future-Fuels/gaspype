from .constants import R, F
from ._operations import oxygen_partial_pressure
from ._main import fluid, elements
from .typing import FloatArray

# Each O2 molecule is transported as two ions and each ion has a charged of 2e
z_O2 = 4


def voltage_potential(f1: fluid | elements, f2: fluid | elements, t: float, p: float = 1e5) -> FloatArray:
    p1 = oxygen_partial_pressure(f1, t, p)
    p2 = oxygen_partial_pressure(f2, t, p)
    return R * t / (z_O2 * F) * f1.fs.np.log(p2 / p1)  # type: ignore[no-any-return]
