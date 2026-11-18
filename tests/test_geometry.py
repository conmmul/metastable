import numpy as np

from confdpo.geometry import burial, displacement, interface


def _helix(n, shift=0.0):
    t = np.arange(n)
    return np.c_[2.3 * np.cos(t * 1.7), 2.3 * np.sin(t * 1.7), 1.5 * t + shift]


def test_displacement_ignores_rigid_motion_and_flags_a_moved_residue():
    a = _helix(30)
    th = 0.7
    R = np.array([[np.cos(th), -np.sin(th), 0], [np.sin(th), np.cos(th), 0], [0, 0, 1]])
    b = a @ R + np.array([5.0, -3.0, 2.0])
    assert np.nanmax(displacement(a, b)) < 1e-6
    b2 = b.copy(); b2[10] += np.array([0, 0, 12.0])
    d = displacement(a, b2)
    assert np.nanargmax(d) == 10 and d[10] > 5


def test_displacement_nan_where_unresolved():
    a, b = _helix(10), _helix(10)
    b[3] = np.nan
    assert np.isnan(displacement(a, b)[3]) and np.isfinite(displacement(a, b)[4])


def test_burial_and_interface_counts():
    ca = {"P0": _helix(10), "P1": _helix(10) + np.array([3.0, 0, 0]), "P2": _helix(10) + np.array([200.0, 0, 0])}
    assert burial(ca, "P0")[5] > interface(ca, "P0")[5] >= 1
    far = interface({"P0": ca["P0"], "P2": ca["P2"]}, "P0")
    assert (far == 0).all()
    ca["P0"][2] = np.nan
    assert np.isnan(burial(ca, "P0")[2])
