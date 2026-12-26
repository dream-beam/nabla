#!/usr/bin/env python
"""
caproto IOC of the ALS 5.3.1 digital twin, with ombre.

Behaves as a beamline with an areaDetector camera:

* Writing a degree of freedom (``ALS531S4:DOF:*``) only moves the "motor". Nothing is calculated.
* Writing 1 to ``ALS531S4:cam1:Acquire`` takes one image, with the positions at that moment. The write completes
  (``caput -c``, ``put_complete=True`` in ophyd) when the image and the statistics are ready to be read.

So any number of motors can be moved, in any order, for the price of one ray tracing, and an image never mixes old and
new positions. For a live view, for example to move motors by hand from a screen, write 1 to ``ALS531S4:SIM:Live``:
an image is then taken after each move (when the moves are faster than the ray tracing, only the last one counts).

PVs (prefix ``ALS531S4:``)::

    DOF:M1_REL_PITCH_DEG ...        ten degrees of freedom, see als531_ombre_sim.DOF_NAMES
    cam1:Acquire                    1: take an image. Goes back to 0 when it is ready
    cam1:Acquire_RBV                1 while images are being calculated
    cam1:Done                       0 while an image is being calculated or is waiting, 1 otherwise
    cam1:ArrayCounter_RBV           number of images
    cam1:ArraySizeX_RBV, ArraySizeY_RBV
    cam1:AcquireTime                not used by the simulation
    cam1:StatusMessage_RBV          "OK", or the error of the last image
    image1:ArrayData                image, by rows
    Stats1:*_RBV                    Flux, CenterX, CenterY, SigmaX, SigmaY (mm), PowerDensity (mm^-2)
    SIM:DOF_USED                    the ten positions used for the last image
    SIM:INTENSITY_TOTAL             same as Stats1:Flux_RBV
    SIM:Live                        1: take an image after each move

Run with::

    python als531_ombre_ioc.py --list-pvs
"""
from __future__ import annotations

import asyncio
import logging
import math
import os
import platform
from concurrent.futures import ThreadPoolExecutor
from textwrap import dedent

MACOS = platform.system() == "Darwin"
if MACOS:   # the broadcast of the beacons is restricted
    os.environ["EPICS_CAS_AUTO_BEACON_ADDR_LIST"] = "no"

import caproto.server.common
import numpy as np
from caproto import ChannelType
from caproto.server import PVGroup, SubGroup, ioc_arg_parser, pvproperty, run

from als531_ombre_sim import CAMERA_NX, CAMERA_NY, DEFAULT_DOF_VALUES, DOF_NAMES, simulate

if MACOS:
    async def _no_beacon(*args, **kwargs):
        pass
    caproto.server.common.broadcast_beacon_loop = _no_beacon

logger = logging.getLogger("als531_ombre_ioc")


def _dof_pv(name):
    async def putter(group, instance, value):
        return group.parent.move(name, value)

    return pvproperty(value=float(DEFAULT_DOF_VALUES[name]), name=name.upper(), put=putter, precision=9,
                      units=name.rsplit("_", 1)[1], doc=name)


DOFGroup = type("DOFGroup", (PVGroup,), {name: _dof_pv(name) for name in DOF_NAMES})


def _readback(name, value=0.0, **kwargs):
    return pvproperty(value=value, name=name, read_only=True, **kwargs)


class CameraGroup(PVGroup):
    acquire = pvproperty(value=0, name="cam1:Acquire", doc="1: take an image")
    acquire_rbv = _readback("cam1:Acquire_RBV", 0)
    done = _readback("cam1:Done", 1)
    acquire_time = pvproperty(value=1.0, name="cam1:AcquireTime", doc="Not used by the simulation")
    array_counter_rbv = _readback("cam1:ArrayCounter_RBV", 0)
    array_size_x_rbv = _readback("cam1:ArraySizeX_RBV", CAMERA_NX)
    array_size_y_rbv = _readback("cam1:ArraySizeY_RBV", CAMERA_NY)
    status_message = _readback("cam1:StatusMessage_RBV", "OK", dtype=ChannelType.STRING)
    array_data = _readback("image1:ArrayData", [0.0], dtype=float, max_length=CAMERA_NX * CAMERA_NY)

    @acquire.putter
    async def acquire(self, instance, value):
        if value:
            await self.parent.take_image()
        return 0


class StatsGroup(PVGroup):
    flux = _readback("Flux_RBV")
    center_x_mm = _readback("CenterX_RBV", units="mm")
    center_y_mm = _readback("CenterY_RBV", units="mm")
    sigma_x_mm = _readback("SigmaX_RBV", units="mm")
    sigma_y_mm = _readback("SigmaY_RBV", units="mm")
    power_density = _readback("PowerDensity_RBV", units="mm^-2")


class SimGroup(PVGroup):
    intensity_total = _readback("INTENSITY_TOTAL")
    dof_used = _readback("DOF_USED", [float(DEFAULT_DOF_VALUES[name]) for name in DOF_NAMES], max_length=len(DOF_NAMES))
    live = pvproperty(value=0, name="Live", doc="1: take an image after each move")


class ALS531OmbreIOC(PVGroup):
    """ALS 5.3.1 digital twin."""

    dof = SubGroup(DOFGroup, prefix="DOF:")
    cam = SubGroup(CameraGroup, prefix="")
    stats = SubGroup(StatsGroup, prefix="Stats1:")
    sim = SubGroup(SimGroup, prefix="SIM:")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._positions = dict(DEFAULT_DOF_VALUES)
        self._executor = ThreadPoolExecutor(max_workers=1)      # the server keeps answering during the ray tracing
        self._camera = asyncio.Lock()                           # one image at a time
        self._next = None                                       # the image that has not started yet, if any
        self._waiting = set()

    def move(self, name, value):
        value = float(np.squeeze(value))
        if not math.isfinite(value):
            raise ValueError("%s: the position must be a finite number" % name)
        self._positions[name] = value
        if self.sim.live.value:
            task = asyncio.get_running_loop().create_task(self._take_live_image())
            self._waiting.add(task)     # asyncio does not keep a reference to the tasks
            task.add_done_callback(self._waiting.discard)
        return value

    async def _take_live_image(self):
        try:
            await self.take_image()
        except Exception:
            pass    # already in the log and in StatusMessage_RBV

    async def take_image(self):
        """
        Returns when an image, started after this call, is ready.

        All the requests received while the camera is busy wait for the same image, the next one.
        """
        if self._next is None:
            self._next = asyncio.get_running_loop().create_task(self._run())
        image = self._next
        # before anything else: a client that writes Acquire and immediately reads Done must see 0
        await self.cam.done.write(0)
        await asyncio.shield(image)

    async def _run(self):
        async with self._camera:
            self._next = None                       # from here on, new requests need another image
            positions = dict(self._positions)       # and new positions do not change this one
            await self.cam.acquire_rbv.write(1)
            message = "OK"
            try:
                result = await asyncio.get_running_loop().run_in_executor(self._executor, simulate, positions)
                # the counter is written last: when it changes, everything else is up to date
                await self.cam.array_data.write(result["image"].ravel())
                for name in self.stats.attr_pvdb:
                    await getattr(self.stats, name).write(result[name])
                await self.sim.intensity_total.write(result["flux"])
                await self.sim.dof_used.write([positions[name] for name in DOF_NAMES])
                await self.cam.array_counter_rbv.write(self.cam.array_counter_rbv.value + 1)
            except Exception as error:
                logger.exception("The ray tracing failed")
                message = str(error)[:39] or type(error).__name__
                raise       # the client that wrote Acquire gets the error
            finally:
                await self.cam.status_message.write(message)
                if self._next is None:              # otherwise another image is waiting
                    await self.cam.acquire_rbv.write(0)
                    await self.cam.done.write(1)
                    if self._next is not None:      # requested during the last two lines
                        await self.cam.done.write(0)


def main():
    ioc_options, run_options = ioc_arg_parser(default_prefix="ALS531S4:", desc=dedent(__doc__))
    logger.warning("Compiling the ray tracing...")
    simulate()
    ioc = ALS531OmbreIOC(**ioc_options)
    run(ioc.pvdb, **run_options)


if __name__ == "__main__":
    main()
