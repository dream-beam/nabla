"""ophyd devices for the ALS 5.3.1 digital twin (als531_ombre_ioc.py)."""
import os

import numpy as np
import ophyd

ophyd.set_cl(os.environ.get("OPHYD_CONTROL_LAYER", "caproto"))

from ophyd import Component as Cpt
from ophyd import Device, EpicsSignal, EpicsSignalRO

from als531_ombre_sim import DOF_NAMES

PREFIX = "ALS531S4:"


class Camera(Device):
    """
    Camera with statistics.

    trigger() finishes when the image taken with the current positions, and its statistics, are ready. The image is
    not in the documents (10 MB): use get_image().
    """
    acquire = Cpt(EpicsSignal, "cam1:Acquire", kind="omitted", put_complete=True)
    counter = Cpt(EpicsSignalRO, "cam1:ArrayCounter_RBV", kind="normal")
    status_message = Cpt(EpicsSignalRO, "cam1:StatusMessage_RBV", kind="omitted", string=True)
    size_x = Cpt(EpicsSignalRO, "cam1:ArraySizeX_RBV", kind="config")
    size_y = Cpt(EpicsSignalRO, "cam1:ArraySizeY_RBV", kind="config")
    array_data = Cpt(EpicsSignalRO, "image1:ArrayData", kind="omitted", auto_monitor=False)

    flux = Cpt(EpicsSignalRO, "Stats1:Flux_RBV", kind="hinted", auto_monitor=False)
    center_x_mm = Cpt(EpicsSignalRO, "Stats1:CenterX_RBV", kind="normal", auto_monitor=False)
    center_y_mm = Cpt(EpicsSignalRO, "Stats1:CenterY_RBV", kind="normal", auto_monitor=False)
    sigma_x_mm = Cpt(EpicsSignalRO, "Stats1:SigmaX_RBV", kind="normal", auto_monitor=False)
    sigma_y_mm = Cpt(EpicsSignalRO, "Stats1:SigmaY_RBV", kind="normal", auto_monitor=False)
    power_density = Cpt(EpicsSignalRO, "Stats1:PowerDensity_RBV", kind="hinted", auto_monitor=False)

    def trigger(self):
        # not set(): it would wait for the value to become 1, and Acquire goes back to 0
        status = ophyd.status.DeviceStatus(self, timeout=60)
        self.acquire.put(1, use_complete=True, callback=lambda **kw: status.set_finished())
        return status

    def get_image(self):
        """The last image, with shape (ny, nx)."""
        return np.asarray(self.array_data.get()).reshape(int(self.size_y.get()), int(self.size_x.get()))


def connect(prefix=PREFIX, timeout=30):
    """Returns (dofs, camera). dofs is a dictionary of signals: dofs["m1_bending_m"].set(2400)."""
    dofs = {name: EpicsSignal(prefix + "DOF:" + name.upper(), name=name, put_complete=True) for name in DOF_NAMES}
    camera = Camera(prefix, name="cam")
    for device in [*dofs.values(), camera]:
        device.wait_for_connection(timeout=timeout)
    return dofs, camera
