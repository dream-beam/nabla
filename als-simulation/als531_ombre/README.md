# ALS 5.3.1 digital twin with ombre

New version of `als531_shadow4`: ray tracing with [ombre](https://github.com/dream-beam/ombre) (differentiable shadow4), and
optimization with [Bluesky Adaptive](https://blueskyproject.io/bluesky-adaptive) (formerly Blop).

```bash
pip install -r requirements.txt
python als531_ombre_ioc.py                                  # terminal 1
jupyter lab als531_ombre_bluesky_adaptive.ipynb             # terminal 2
pytest                                                      # starts its own IOC
```

| File | |
|---|---|
| `als531_ombre_sim.py` | model of the beamline: `simulate()` for the image, `statistics()` for the gradients |
| `als531_ombre_ioc.py` | caproto IOC |
| `als531_devices.py` | ophyd devices |
| `als531_ombre_bluesky_adaptive.ipynb` | alignment of M1, with Bluesky Adaptive and with the gradient |
| `test_als531_ombre.py` | tests of the model and of the concurrency |

## What is different for a client

* **Moving a motor does not calculate anything.** Write 1 to `cam1:Acquire` to take an image. In `als531_shadow4` each
  write started a ray tracing, so an image after moving three motors was calculated twice, the first time with only some
  of the new positions. For a live view, set `SIM:Live` to 1.
* **The write to `cam1:Acquire` completes when the image is ready** (`caput -c`, or `put_complete=True` in ophyd), so
  there is nothing to poll. `cam1:Done` still works: it is 0 from the write to the end of the last image requested.
* **`*_DEG` are degrees.** They were used as radians. To repeat an old scan, multiply its values by 57.3. The default M1
  pitch is now 0 (it was -0.0001, that is 100 urad as it was used: no beam after the monochromator).
* **`MONO_HEIGHT_M` and `MONO_ANGLE_REL_ANGLE_DEG` move the whole channel-cut crystal**, that rotates about its first
  surface. They moved only the first crystal. The height does not move the exit beam, and its default is now 0.
* **The hexapod mirror is at 10 mrad** (it was at 45 deg) and faces up, and the camera faces the source.
* **The statistics are PVs** (`Stats1:*`), calculated from the rays in the field of view and in mm. Their definition is not
  the one of the old notebook (pixels, threshold at 10 % of the maximum): the values cannot be compared.
* `SIM:DOF_USED` gives the positions of the last image.

Two IOCs on the same computer can hide each other, because they share the UDP port of EPICS. Stop the old one first.

The image agrees with `als531_shadow4_sim.py` within 3 nm (that model has offsets of 1 nm in most of the elements).
