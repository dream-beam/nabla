"""
Tests of the model and of the IOC. ``pytest`` starts its own IOC, with another prefix.
"""
import os
import pathlib
import subprocess
import sys
import threading
import time

# a private port: servers that share the port 5064 of a computer hide each other
PORT = str(20000 + os.getpid() % 20000)
os.environ.update(EPICS_CA_ADDR_LIST="127.0.0.1", EPICS_CA_AUTO_ADDR_LIST="NO", EPICS_CA_SERVER_PORT=PORT,
                  EPICS_CAS_SERVER_PORT=PORT)

import jax
import numpy as np
import pytest

import als531_ombre_sim as sim
from als531_devices import connect

HERE = pathlib.Path(__file__).parent
PREFIX = "TEST%d:" % os.getpid()


@pytest.fixture(scope="module")
def beamline():
    log = open(HERE / "ioc_test.log", "w")
    ioc = subprocess.Popen([sys.executable, "als531_ombre_ioc.py", "--prefix", PREFIX, "--interfaces", "127.0.0.1"],
                           cwd=HERE, stdout=log, stderr=subprocess.STDOUT)
    try:
        yield connect(PREFIX, timeout=90)
    finally:
        ioc.terminate()
        ioc.wait(10)
        log.close()
        (HERE / "ioc_test.log").unlink()


@pytest.fixture
def twin(beamline):
    """Devices at the default positions, with the live mode off."""
    from ophyd import EpicsSignal, EpicsSignalRO
    dofs, camera = beamline
    camera.live = EpicsSignal(PREFIX + "SIM:Live", name="live", put_complete=True)
    camera.used = EpicsSignalRO(PREFIX + "SIM:DOF_USED", name="used", auto_monitor=False)
    camera.done = EpicsSignalRO(PREFIX + "cam1:Done", name="done", auto_monitor=False)
    for signal in (camera.live, camera.used, camera.done):
        signal.wait_for_connection(timeout=10)
    camera.live.set(0).wait(10)
    for name, value in sim.DEFAULT_DOF_VALUES.items():
        dofs[name].set(value).wait(10)
    camera.trigger().wait(10)
    return dofs, camera


def count(camera):
    return camera.counter.get(use_monitor=False)


def assert_frame_is(camera, positions):
    """The image, the statistics and the positions belong together."""
    expected = sim.simulate(positions)
    np.testing.assert_allclose(camera.used.get(), [{**sim.DEFAULT_DOF_VALUES, **positions}[n] for n in sim.DOF_NAMES])
    np.testing.assert_allclose(camera.flux.get(), expected["flux"], rtol=1e-9)
    np.testing.assert_allclose(camera.center_y_mm.get(), expected["center_y_mm"], rtol=1e-9)
    np.testing.assert_allclose(camera.get_image(), expected["image"], atol=1e-9)


def test_moving_does_not_trace(twin):
    dofs, camera = twin
    before = count(camera)
    for i in range(20):
        dofs["m1_bending_m"].put(2300.0 + i)
        dofs["m1_rel_pitch_deg"].put(1e-5 * i)
    time.sleep(0.5)
    assert count(camera) == before


def test_one_image_with_all_the_new_positions(twin):
    dofs, camera = twin
    before = count(camera)
    for i in range(10):
        positions = {"m1_bending_m": 2300.0 + 50 * i, "m1_rel_pitch_deg": 4e-5 * i, "hexapod_rel_Rx_deg": 1e-3 * i}
        for name, value in positions.items():
            dofs[name].put(value)           # without waiting, as in the notebooks
        camera.trigger().wait(10)
        assert_frame_is(camera, positions)
    assert count(camera) == before + 10


def test_moving_during_an_image_does_not_change_it(twin):
    dofs, camera = twin
    status = camera.trigger()
    time.sleep(0.005)
    for i in range(50):
        dofs["m1_bending_m"].put(2000.0 + i)
    status.wait(10)
    used = dict(zip(sim.DOF_NAMES, camera.used.get()))
    assert used["m1_bending_m"] in [2400.0] + [2000.0 + i for i in range(50)]
    np.testing.assert_allclose(camera.flux.get(), sim.simulate(used)["flux"])


def test_many_clients(twin):
    """Triggers at the same time share images, and each one gets an image started after its request."""
    dofs, camera = twin
    before = count(camera)
    statuses, errors = [], []

    def client():
        try:
            statuses.append(camera.trigger())
        except Exception as error:
            errors.append(error)

    threads = [threading.Thread(target=client) for _ in range(30)]
    for t in threads: t.start()
    for t in threads: t.join()
    for s in statuses: s.wait(20)
    assert not errors and len(statuses) == 30
    assert 1 <= count(camera) - before < 30
    assert camera.done.get() == 1


def test_done_stays_low_until_the_last_image(twin):
    dofs, camera = twin
    statuses = []
    for i in range(5):
        dofs["m1_bending_m"].put(2500.0 + i)
        statuses.append(camera.trigger())
        time.sleep(0.02)
    deadline = time.time() + 20
    while camera.done.get() != 1:
        assert time.time() < deadline
        time.sleep(0.001)
    assert_frame_is(camera, {"m1_bending_m": 2504.0})
    for s in statuses: s.wait(10)


def test_polling_done_without_put_completion(twin):
    """The simplest client: write everything without waiting, then poll Done."""
    dofs, camera = twin
    before = count(camera)
    for i in range(40):
        dofs["m1_bending_m"].put(2200.0 + 10 * i)
        camera.acquire.put(1, use_complete=False)
        deadline = time.time() + 20
        while camera.done.get() != 1:
            assert time.time() < deadline
        assert camera.used.get()[1] == 2200.0 + 10 * i
    assert count(camera) == before + 40


def test_live_mode(twin):
    dofs, camera = twin
    camera.live.set(1).wait(10)
    before = count(camera)
    for i in range(100):
        dofs["m1_bending_m"].put(2400.0 + i)
    deadline = time.time() + 20
    while camera.used.get()[1] != 2499.0 or camera.done.get() != 1:
        assert time.time() < deadline
        time.sleep(0.02)
    assert_frame_is(camera, {"m1_bending_m": 2499.0})       # the last position is always shown
    assert 1 <= count(camera) - before < 100                # without calculating all of them
    camera.live.set(0).wait(10)


def test_bluesky_scan(twin):
    from bluesky import RunEngine
    from bluesky.plans import scan
    dofs, camera = twin
    events = []
    RunEngine({})(scan([camera], dofs["m1_rel_pitch_deg"], -5e-4, 5e-4, 7),
                  lambda name, doc: events.append(doc["data"]) if name == "event" else None)
    assert len(events) == 7
    for e in events:
        expected = sim.simulate({"m1_rel_pitch_deg": e["m1_rel_pitch_deg"]})
        np.testing.assert_allclose(e["cam_center_y_mm"], expected["center_y_mm"])
        np.testing.assert_allclose(e["cam_power_density"], expected["power_density"])


def test_no_beam(twin):
    dofs, camera = twin
    dofs["hexapod_rel_Rx_deg"].set(10.0).wait(10)
    camera.trigger().wait(10)
    assert camera.flux.get() == 0 and camera.power_density.get() == 0
    assert camera.status_message.get() == "OK"


def test_gradient():
    names = ["m1_rel_pitch_deg", "m1_bending_m", "mono_angle_rel_angle_deg", "mono_height_m", "hexapod_rel_Ry_deg"]
    x, step = np.array([1e-4, 2300.0, 1e-4, 1e-3, 1e-2]), np.array([1e-8, 1e-2, 1e-8, 1e-8, 1e-6])
    beam = sim.source(2000)

    def f(u):
        s = sim.statistics(dict(zip(names, u)), beam)
        return s["power_density"] * (1 + s["center_x_mm"] + s["center_y_mm"])
    numeric = [(f(x + e) - f(x - e)) / (2 * h) for e, h in zip(np.diag(step), step)]
    # atol: the height of the channel cut has no effect, only numerical noise is left
    np.testing.assert_allclose(jax.grad(f)(x), numeric, rtol=1e-4, atol=0.1)


@pytest.mark.parametrize("height, pitch_deg", [(1e-3, 0.0), (0.0, 1e-4), (-2e-3, 2e-4)])
def test_channel_cut(height, pitch_deg):
    """The exit beam keeps its direction, and its height only depends on the pitch."""
    beam = sim.source(2000)

    def camera(**dofs):
        b = sim.trace(dofs, beam)
        seen = np.asarray(b.get_weights()) > 0
        return [np.where(seen, b.get_column(i), np.nan) for i in (3, 6)]
    (z0, slope0), (z, slope) = camera(), camera(mono_height_m=height, mono_angle_rel_angle_deg=pitch_deg)
    gap = sim.MONO_CRYSTAL_DISTANCE_M * np.sin(sim.BRAGG)
    exit_shift = 2 * gap * np.sin(sim.BRAGG) * np.deg2rad(pitch_deg)
    np.testing.assert_allclose(np.nanmax(np.abs(slope - slope0)), 0, atol=1e-12)
    np.testing.assert_allclose(np.abs(np.nanmean(z - z0)), exit_shift, atol=1e-11)
