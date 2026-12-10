"""Channel Access server for the offline tests: serves real frames of the XTCAV screen (conftest.snapshots: the
2026-03-23 shift's raw shots) under the camera's PV name, and with each frame the PV values the archive recorded with it
and stand-ins for the rest (conftest.served): the RF setpoints and readbacks, the XTCAV, bunch-length, beam and slow PVs.
The RF setpoints can be written (actuate.py's writes).

    python tests/soft_ioc.py

Each line on stdin is a mode: "replay" serves the frames as recorded, "nobeam" dark frames (the background), "edge"
the frames moved so the beam touches the screen's left edge, "mpsfault" dark frames with the MPS state faulted. The IOC publishes the first frame with its PVs, prints
"ready", then publishes the others at 5 Hz, each with its own pulse ID (72 apart, as at 5 Hz) and its PVs with the same
timestamp, and keeps the last; the setpoints are written with every frame, so they update while it publishes. The test
sets the addresses and ports through the environment, all on 127.0.0.1.
"""
import asyncio
import sys
import time

import numpy as np
from caproto import ChannelDouble, ChannelEnum, ChannelInteger, ChannelType
from caproto.server import PVGroup, pvproperty, run

from conftest import MPS_LABELS, N_FRAMES, background, served, snapshots
from lcls_lps_deploy import pvs, screen

EPICS_EPOCH = 631152000
recorded = snapshots(N_FRAMES)
images = {"replay": [np.asarray(s[pvs.CAMERA], np.int16) for s in recorded]}
images["nobeam"] = [np.round(background()).astype(np.int16).ravel()] * N_FRAMES
images["mpsfault"] = images["nobeam"]
images["edge"] = [np.roll(a.reshape(1024, 1024), -(screen.crop(a, background()).x or 0), axis=1).ravel()
                  for a in images["replay"]]      # the beam's centre moved to the first column
values = [served(s) for s in recorded]
INTEGERS = (pvs.CAMERA_COUNTER, *[name for name in pvs.CAMERA_SETTINGS if name.endswith("_RBV")])
channels = {name: ChannelInteger(value=int(v)) if name in INTEGERS else ChannelDouble(value=v)
            for name, v in values[0].items()}
channels.update({name: ChannelEnum(value=ok, enum_strings=MPS_LABELS[name]) for name, ok in pvs.MPS.items()})


def stamp(t: float, pulse_id: int) -> tuple[int, int]:
    """An EPICS timestamp for POSIX time `t`, with `pulse_id` in the nanoseconds' low 17 bits."""
    sec, ns = int(t), (int((t - int(t)) * 1e9) & ~0x1ffff) | pulse_id
    if ns >= 1_000_000_000:
        ns = ((999_999_999 & ~0x1ffff) - 0x20000) | pulse_id
    return sec - EPICS_EPOCH, ns


class Camera(PVGroup):
    image = pvproperty(name=pvs.CAMERA, dtype=ChannelType.INT, value=images["replay"][0], max_length=1024 * 1024,
                       read_only=True)

    async def publish(self, k, mode, pulse_id):
        """Frame `k`'s PVs, then the frame, all with one timestamp."""
        ts = stamp(time.time(), pulse_id)
        for name, value in values[k].items():
            await channels[name].write(int(value) if name in INTEGERS else value, timestamp=ts)
        for name, ok in pvs.MPS.items():
            await channels[name].write(MPS_LABELS[name][0] if mode == "mpsfault" else ok, timestamp=ts)
        await self.image.write(images[mode][k], timestamp=ts)

    @image.startup
    async def image(self, instance, async_lib):
        pulse_id = 0
        while mode := (await asyncio.get_running_loop().run_in_executor(None, sys.stdin.readline)).strip():
            await self.publish(0, mode, pulse_id)
            print("ready", flush=True)
            for k in range(1, N_FRAMES):
                await async_lib.library.sleep(0.2)
                pulse_id = (pulse_id + 72) % 131040
                await self.publish(k, mode, pulse_id)


run({**Camera(prefix="").pvdb, **channels}, interfaces=["127.0.0.1"])
