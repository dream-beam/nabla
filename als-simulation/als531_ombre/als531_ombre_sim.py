"""
Ray tracing model of ALS beamline 5.3.1, with ombre (differentiable shadow4).

Same beamline as ``als531_shadow4_sim.py``: M1 toroid, slits, Si(111) channel-cut monochromator, hexapod mirror and
camera, with the same ten degrees of freedom. It is used by the IOC (``als531_ombre_ioc.py``), and directly by the
notebook for the gradients.

Differences with ``als531_shadow4_sim.py``:

* The ``*_deg`` degrees of freedom are in degrees. Before December 2026, that model used them as radians.
* The rays of the source are generated once, and the ray tracing is compiled (first call: a few seconds).
"""
from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np

import ombre as S4

DEFAULT_DOF_VALUES = {
    "m1_rel_pitch_deg": 0.0,
    "m1_bending_m": 2400.0,
    "mono_height_m": 0.0,
    "mono_angle_rel_angle_deg": 0.0,
    "hexapod_rel_x_m": 0.0,
    "hexapod_rel_y_m": 0.0,
    "hexapod_rel_z_m": 0.0,
    "hexapod_rel_Rx_deg": 0.0,
    "hexapod_rel_Ry_deg": 0.0,
    "hexapod_rel_Rz_deg": 0.0,
}
DOF_NAMES = list(DEFAULT_DOF_VALUES)

# Simulated camera
CAMERA_NX = 1200                # pixels
CAMERA_NY = 1000
CAMERA_PIXEL_SIZE_M = 2.4e-6
CAMERA_MAGNIFICATION = 0.25
CAMERA_X_M = CAMERA_NX * CAMERA_PIXEL_SIZE_M / CAMERA_MAGNIFICATION     # field of view
CAMERA_Y_M = CAMERA_NY * CAMERA_PIXEL_SIZE_M / CAMERA_MAGNIFICATION

ENERGY_EV = 8000.0
NRAYS = 20_000
M1_GRAZING = 0.005              # rad
BRAGG = np.pi / 2 - 1.321032031
MONO_CRYSTAL_DISTANCE_M = 0.025 # between the two reflections
HEXAPOD_GRAZING = 0.010         # rad


@functools.lru_cache(maxsize=4)
def source(nrays: int = NRAYS, seed: int = 1):
    """The beam of the source."""
    s = S4.SourceGeometrical(name="Geometrical Source", nrays=nrays, seed=seed)
    s.set_spatial_type_gaussian(sigma_h=250e-6, sigma_v=20e-6)
    s.set_depth_distribution_off()
    s.set_angular_distribution_gaussian(sigdix=20e-6, sigdiz=20e-6)
    s.set_energy_distribution_singleline(ENERGY_EV, unit="eV")
    s.set_polarization(polarization_degree=1.0, phase_diff=0.0, coherent_beam=0)
    return s.get_beam()


def _mirror(kind, oe, beam, p, grazing, movements=None, azimuthal=0.0):
    normal = np.pi / 2 - grazing
    coordinates = S4.ElementCoordinates(p=p, q=0, angle_radial=normal, angle_azimuthal=azimuthal, angle_radial_out=normal)
    return kind(optical_element=oe, coordinates=coordinates, movements=movements, input_beam=beam).trace_beam()[0]


def _slit(beam, p, half_x=None, half_y=None, q=0):
    shape = None if half_x is None else S4.Rectangle(-half_x, half_x, -half_y, half_y)
    return S4.S4ScreenElement(optical_element=S4.S4Screen(boundary_shape=shape),
                              coordinates=S4.ElementCoordinates(p=p, q=q), input_beam=beam).trace_beam()[0]


def _crystal():
    return S4.S4PlaneCrystal(material="Si", miller_index_h=1, miller_index_k=1, miller_index_l=1, is_thick=1,
                             thickness=0.001)


def channel_cut_movements(height, pitch):
    """
    Movements of the two faces of the channel-cut monochromator: (first, second), each in its own frame.

    Both faces belong to one crystal, that is rotated about the center of the first surface (pitch, in rad), then raised
    (height, in m, perpendicular to the incoming beam). The exit direction does not change. The pitch raises the exit beam
    by 2 gap sin(theta) pitch (3 um per mrad), and the height only moves the footprint along the faces.
    """
    # in the frame of the first crystal: y along its surface, z along its normal
    height_y, height_z = height * np.sin(BRAGG), height * np.cos(BRAGG)
    # center of the second surface, from the pivot, and how the rotation moves it
    y, z = MONO_CRYSTAL_DISTANCE_M * np.cos(BRAGG), MONO_CRYSTAL_DISTANCE_M * np.sin(BRAGG)
    cos1, sin = -2 * jnp.sin(pitch / 2) ** 2, jnp.sin(pitch)
    swing_y, swing_z = y * cos1 + z * sin, z * cos1 - y * sin
    first = dict(offset_y=height_y, offset_z=height_z, rotation_x=pitch)
    # the second crystal faces the first (azimuth of 180 deg): x and z are reversed
    second = dict(offset_y=height_y + swing_y, offset_z=-(height_z + swing_z), rotation_x=-pitch)
    return first, second


def trace(dofs: dict, beam):
    """
    Traces the beamline. Returns the beam at the camera, that can be differentiated.

    dofs: values that are different from DEFAULT_DOF_VALUES.
    """
    unknown = set(dofs) - set(DOF_NAMES)
    if unknown:
        raise KeyError("Unknown degrees of freedom: %s" % sorted(unknown))
    d = {**DEFAULT_DOF_VALUES, **dofs}
    rad = {name: jnp.deg2rad(value) for name, value in d.items() if name.endswith("_deg")}
    moves = functools.partial(S4.S4BeamlineElementMovements, f_move=1)

    m1 = S4.S4ToroidMirror(name="M1", boundary_shape=S4.Rectangle(-0.01, 0.01, -0.25, 0.25), surface_calculation=1,
                           min_radius=0.06, maj_radius=d["m1_bending_m"])
    beam = _mirror(S4.S4ToroidMirrorElement, m1, beam, 12.0, M1_GRAZING, moves(rotation_x=rad["m1_rel_pitch_deg"]))
    beam = _slit(beam, 0.5, 0.5, 250e-6)                        # M1 slits
    beam = _slit(beam, 8.5, 5e-3, 5e-3)                         # differential pump slits

    first, second = channel_cut_movements(d["mono_height_m"], rad["mono_angle_rel_angle_deg"])
    beam = _mirror(S4.S4PlaneCrystalElement, _crystal(), beam, 3.0, BRAGG, moves(**first))
    beam = _mirror(S4.S4PlaneCrystalElement, _crystal(), beam, MONO_CRYSTAL_DISTANCE_M, BRAGG, moves(**second),
                   azimuthal=np.pi)
    beam = _slit(beam, 0.075, 0.5, 5e-3)                        # white beam slits
    beam = _slit(beam, 0.5, 0.5, 0.5)                           # beam defining slits

    hexapod = S4.S4PlaneMirror(name="hexapod", boundary_shape=S4.Rectangle(-0.152, 0.152, -0.152, 0.152))
    beam = _mirror(S4.S4PlaneMirrorElement, hexapod, beam, 1.0, HEXAPOD_GRAZING,
                   moves(offset_x=d["hexapod_rel_x_m"], offset_y=d["hexapod_rel_y_m"], offset_z=d["hexapod_rel_z_m"],
                         rotation_x=rad["hexapod_rel_Rx_deg"], rotation_y=rad["hexapod_rel_Ry_deg"],
                         rotation_z=rad["hexapod_rel_Rz_deg"]),
                   azimuthal=np.pi)                             # facing up: the frame is upside down after the mono
    return _slit(beam, 1.0, q=1.0)                              # camera


def beam_statistics(x, y, w):
    """
    Statistics of the rays at the camera: positions x, y in m, and intensities w.

    power_density is the flux divided by 2 pi sigma_x sigma_y: the peak of a gaussian beam, per mm^2.
    """
    flux = w.sum()
    ok = flux > 0
    n = jnp.where(ok, flux, 1.0)
    x0, y0 = (w * x).sum() / n, (w * y).sum() / n
    var_x, var_y = (w * (x - x0) ** 2).sum() / n, (w * (y - y0) ** 2).sum() / n
    tiny = 1e-16        # (10 nm)^2: avoids the division by zero without rays
    sx, sy = jnp.sqrt(var_x + tiny), jnp.sqrt(var_y + tiny)
    return {"flux": flux, "center_x_mm": 1e3 * x0, "center_y_mm": 1e3 * y0, "sigma_x_mm": 1e3 * sx,
            "sigma_y_mm": 1e3 * sy, "power_density": jnp.where(ok, flux / (2e6 * jnp.pi * sx * sy), 0.0)}


def statistics(dofs: dict, beam) -> dict:
    """Beam statistics for the given degrees of freedom. Differentiable."""
    b = trace(dofs, beam)
    x, y = b.get_column(1), b.get_column(3)
    seen = (jnp.abs(x) < CAMERA_X_M / 2) & (jnp.abs(y) < CAMERA_Y_M / 2)
    return beam_statistics(x, y, jnp.where(seen, b.get_weights(), 0.0))


@functools.lru_cache(maxsize=4)
def _compiled(nrays, seed):
    beam = source(nrays, seed)

    def run(values):
        b = trace(dict(zip(DOF_NAMES, values)), beam)
        return b.get_column(1), b.get_column(3), b.get_weights()

    return jax.jit(run)


def simulate(dofs: dict | None = None, nrays: int = NRAYS, seed: int = 1) -> dict:
    """
    What the camera sees.

    Returns a dictionary with ``image``, of shape (CAMERA_NY, CAMERA_NX), and the beam statistics.
    """
    d = {**DEFAULT_DOF_VALUES, **(dofs or {})}
    x, y, w = (np.asarray(q) for q in _compiled(nrays, seed)(jnp.array([float(d[name]) for name in DOF_NAMES])))
    ix = np.floor((x / CAMERA_X_M + 0.5) * CAMERA_NX)
    iy = np.floor((y / CAMERA_Y_M + 0.5) * CAMERA_NY)
    seen = (ix >= 0) & (ix < CAMERA_NX) & (iy >= 0) & (iy < CAMERA_NY) & (w > 0)    # also rejects NaN
    ix, iy, w = ix[seen].astype(int), iy[seen].astype(int), w[seen]
    image = np.bincount(iy * CAMERA_NX + ix, weights=w, minlength=CAMERA_NX * CAMERA_NY).reshape(CAMERA_NY, CAMERA_NX)
    stats = {name: float(value) for name, value in beam_statistics(x[seen], y[seen], w).items()}
    return {"image": image, **stats}
