"""Every PV the package may read, and the few it may write (v2), as literal strings.

PV names appear nowhere else in the package or the notebook (tests/test_read_only.py checks), so each
stage's PR shows exactly which PVs it adds. Only actuate.py writes, and only what WRITE lists.

LCLS: the names are those of Zihan Zhu's BO notebook (Live_test_LPS_BO-20260323_ZZ.ipynb) and of the PVs his archive
recorded with each shot (lcls-mbrl meas_shot_table.csv). None was checked by hand on lcls-srv01 yet: check_pvs() is the
first check.
"""

# The XTCAV dump screen OTRS:DMPH:695: 1024 x 1024, 12 bit, a flat int16 array as published, rows energy and columns
# time (img[E, t]). Zihan's notebook reads it and the archive records it. Read one frame at a time (machine.frames), not
# monitored: a frame is 2 MB.
CAMERA = "OTRS:DMPH:695:Image:ArrayData"
CAMERA_COUNTER = "OTRS:DMPH:695:Image:UniqueId_RBV"    # the IOC's frame counter, read before and after capture_test()

# Camera readbacks, read before each capture. The part after the last colon is the key machine.camera_settings()
# returns and screen.TRAINED's. The archive has no ROI or orientation PV of this camera, so none is read: its image
# was 1024 x 1024 on every shift.
CAMERA_SETTINGS = {
    "OTRS:DMPH:695:RESOLUTION": "pixel size (um; 27.23 on 2024-06, 27.47 since)",
    "OTRS:DMPH:695:Image:ArraySize0_RBV": "image: number of columns",
    "OTRS:DMPH:695:Image:ArraySize1_RBV": "image: number of rows",
}

# The XTCAV (TCAV:DMPH:360) amplitude and phase readbacks, monitored during each step's capture: the LCLS XTCAV doesn't
# toggle, so on or off is all a step needs (acquire.py). The live names, Zihan 12-09; the archive recorded others
# (TCAV:DMPH:360:0:FB_FAST_* on 2024-06, TCAV:DMP0:360:0:FB_FAST_* later, reading None by 2026-03-23), and none of these
# two, so the XTCAV-on threshold (session.TCAV_ON) is set on the day from the amplitude check_pvs() reads.
TCAV = {
    "TCAV:DMPH:360:0:AACTCUHBR": "XTCAV amplitude readback",
    "TCAV:DMPH:360:0:PACTCUHBR": "XTCAV phase readback, deg",
}
TCAV_AMPLITUDES = [name for name in TCAV if "AACT" in name]

# The six RF knobs: their setpoints (WRITE) and readbacks, monitored during each step's capture. The archive's knob
# columns are the L1S and L1X readbacks (per shot; the L1X phase jitters about 0.2 deg) and the L2 setpoints (L2 phase
# isn't available at 120 Hz).
RF = {
    "ACCL:LI21:1:L1S_ADES": "L1S amplitude setpoint, MeV",
    "ACCL:LI21:1:L1S_PDES": "L1S phase setpoint, deg",
    "ACCL:LI21:180:L1X_ADES": "L1X amplitude setpoint, MeV",
    "ACCL:LI21:180:L1X_PDES": "L1X phase setpoint, deg",
    "ACCL:LI22:1:ADES": "L2 amplitude setpoint, MeV",
    "ACCL:LI22:1:PDES": "L2 phase setpoint, deg",
    "ACCL:LI21:1:L1S_A": "L1S amplitude readback, MeV",
    "ACCL:LI21:1:L1S_P": "L1S phase readback, deg",
    "ACCL:LI21:180:L1X_A": "L1X amplitude readback, MeV",
    "ACCL:LI21:180:L1X_P": "L1X phase readback, deg",
    "ACCL:LI22:1:A_SUM": "L2 amplitude readback (sum), MeV",
    "ACCL:LI22:1:P_SUM": "L2 phase readback (sum), deg",
}

# Bunch length: the BC1 and BC2 monitors (beam rate), monitored during each step's capture. Their absolute levels
# aren't comparable across shifts, only their changes within one.
BLEN = {
    "BLEN:LI21:265:AIMAXCUHBR": "BC1 bunch length monitor",
    "BLEN:LI24:886:BIMAXCUHBR": "BC2 bunch length monitor",
}

# Beam PVs, monitored during each step's capture: what Zihan's evaluation read after each setting (the loss, the four
# energy BPMs, the beam permit) and what his archive recorded with each shot (the charge, the undulator loss, the FEL
# pulse energy, the screen's own scalars). The charge read 0 on every shift but 2026-03-23 (158-177 pC). The screen's
# scalars were read once per evaluation and have wild outliers (negative rms, 1e4): recorded only.
BEAM = {
    "TORO:CLTH:108:TMIT": "charge toroid, electrons",
    "BPMS:IN20:731:X": "injector energy BPM x, mm",
    "BPMS:LI21:233:X": "BC1 energy BPM x, mm",
    "BPMS:LI24:801:X": "BC2 energy BPM x, mm",
    "BPMS:LTUH:250:X": "LTU energy BPM x, mm",
    "LION:LI24:708:VACT": "LI24 loss (Zihan's 'loss')",
    "CBLM:UNDS:2610:I1_LOSS": "undulator beam loss monitor",
    "BCS:IN20:1:BEAMPERM": "beam permit",
    "GDET:FEE1:361:ENRC": "FEL pulse energy, gas detector, mJ",
    "OTRS:DMPH:695:SUM": "screen intensity sum (camera IOC)",
    "OTRS:DMPH:695:X": "screen x centroid (camera IOC)",
    "OTRS:DMPH:695:Y": "screen y centroid (camera IOC)",
    "OTRS:DMPH:695:XRMS": "screen x rms (camera IOC)",
    "OTRS:DMPH:695:YRMS": "screen y rms (camera IOC)",
}

# Slow PVs, read once before each step's capture, not monitored: the longitudinal feedback's setpoints and states, and
# the setpoints' SETDATA_0 and the soft PVs the archive recorded with each shot (meanings not confirmed). S3DES and
# S5DES are the BC1 and BC2 current setpoints (shift medians 200-240 and 2770-4000). The A4 states read near the L2
# amplitude and the A5 states near the L2 phase. A PV that doesn't answer is recorded as None.
SLOW = {
    "FBCK:FB04:LG01:S3DES": "BC1 current setpoint",
    "FBCK:FB04:LG01:S5DES": "BC2 current setpoint",
    **{f"FBCK:FB04:LG01:A{a}P{p}_S": f"longitudinal feedback state A{a}P{p}" for a in (4, 5) for p in (1, 2, 3, 4)},
    "ACCL:LI21:1:L1S_ADES:SETDATA_0": "L1S amplitude SETDATA_0",
    "ACCL:LI21:1:L1S_PDES:SETDATA_0": "L1S phase SETDATA_0",
    "ACCL:LI22:1:ADES:SETDATA_0": "L2 amplitude SETDATA_0",
    "ACCL:LI22:1:PDES:SETDATA_0": "L2 phase SETDATA_0",
    "SIOC:SYS0:ML04:AO401": "soft PV in the archive (read 2200-3300, as the BC2 current setpoint)",
    "SIOC:SYS0:ML04:AO403": "soft PV in the archive (read 225)",
    "SIOC:SYS0:ML01:AO971": "soft PV in the archive (read about 45-49)",
}

# The BC1 and BC2 current setpoints, which pre_shift() reads against the policy's envelope
BC_CURRENT = ["FBCK:FB04:LG01:S3DES", "FBCK:FB04:LG01:S5DES"]

# The monitor notebook's plots (monitor.py): which of the PVs each step records it draws over the session.
MONITOR = {"charge": "TORO:CLTH:108:TMIT",
           "BC1 bunch length": "BLEN:LI21:265:AIMAXCUHBR",
           "BC2 bunch length": "BLEN:LI24:886:BIMAXCUHBR",
           "RF readbacks": {"L1S_A": "ACCL:LI21:1:L1S_A", "L1S_P": "ACCL:LI21:1:L1S_P", "L1X_A": "ACCL:LI21:180:L1X_A",
                            "L1X_P": "ACCL:LI21:180:L1X_P", "L2_A": "ACCL:LI22:1:A_SUM", "L2_P": "ACCL:LI22:1:P_SUM"}}

# v2 writes, the only ones actuate.py makes: the six RF setpoints, absolute, one PV per kind, as Zihan's notebook
# writes them (no ramp, no multiknob). Per kind: its PV, its unit, the largest single write at a step setting of 1 (one
# policy action: the manifest's action_step) and the default net move allowed per armed session (the low end of the
# training env's budget range, lcls_rl/env.py). arm() takes the session's budget and step setting: the largest write
# is then the step here times the setting, which stays within STEP_SCALE (the trained range). Zihan: phase steps of
# 0.25-0.5 deg are reasonable; large amplitude steps can trip MPS (the LEMs are mismatched at the new energy), so the
# amplitudes' limits wait for his numbers (docs/LCLS_DIFFERENCES.md, open questions).
WRITE = {"L1S_A": {"pv": "ACCL:LI21:1:L1S_ADES", "unit": "MeV", "step": 0.5, "budget": 1.0},
         "L1S_P": {"pv": "ACCL:LI21:1:L1S_PDES", "unit": "deg", "step": 0.5, "budget": 1.0},
         "L1X_A": {"pv": "ACCL:LI21:180:L1X_ADES", "unit": "MeV", "step": 0.5, "budget": 1.0},
         "L1X_P": {"pv": "ACCL:LI21:180:L1X_PDES", "unit": "deg", "step": 0.5, "budget": 3.0},
         "L2_A": {"pv": "ACCL:LI22:1:ADES", "unit": "MeV", "step": 5.0, "budget": 20.0},
         "L2_P": {"pv": "ACCL:LI22:1:PDES", "unit": "deg", "step": 0.5, "budget": 1.0}}
STEP_SCALE = (0.3, 1.5)
AMPLITUDE_STEP_SCALE = (0.1, 1.5)     # the amplitudes' safe step is known only on the day (Ryan 12-08); the installed
                                      # six-knob policy trained at 0.3-1.5: below that use_goal() warns
# Ryan 12-08: the session limits, the same for MBRL and BO: phases +-1 deg (L1X +-3 deg, the budgets above) and writes
# of 0.25 deg: arm with step_scale 0.5 per kind; 1.0 (0.5 deg) only when tools/day_check.py says the day is shallow

# PV name -> what it is
# The machine protection state, as Zihan's Badger environment checks it before each evaluation (check_fault_status;
# Ryan 12-09): each name and the enum label it reads when the beam may be used. session.step waits for both.
MPS = {"IOC:BSY0:MP01:PC_RATE": "120 Hz", "BCS:MCC0:1:BEAMPMSV": "OK"}

READ: dict[str, str] = {
    CAMERA: "XTCAV screen image, flat 1024 x 1024 array",
    CAMERA_COUNTER: "XTCAV screen frame counter",
    **{name: f"XTCAV screen {what}" for name, what in CAMERA_SETTINGS.items()},
    **{name: f"{what}" for name, what in {**TCAV, **RF, **BLEN, **BEAM, **SLOW}.items()},
    "IOC:BSY0:MP01:PC_RATE": "MPS beam rate (enum; '120 Hz' to read)",
    "BCS:MCC0:1:BEAMPMSV": "BCS beam permit (enum; 'OK' to read)",
}

# Each shot's label, as Zihan's notebook takes it (evaluate_LPS_nn_new's pvname_list): every PV read once right after
# the frame, saved with it as his values_<time>_<k>_data.npy (session.step). His two images are left out: the XTCAV
# frame is the one read (saved under CAMERA), and the injector camera's image (CAMR:IN20:186:IMAGE) is not a label.
SNAPSHOT = [
    "CAMR:IN20:186:RESOLUTION", "FBCK:FB04:LG01:A5P2_S", "PATT:SYS1:1:NSECHSTBR", "TCAV:DMP0:360:0:FB_FAST_PACTCUHBR",
    "TCAV:DMP0:360:0:FB_FAST_AACTCUHBR", "OTRS:DMPH:695:Image:TimeStamp_RBV", "OTRS:DMPH:695:YRMS",
    "FBCK:FB04:LG01:A4P4_S", "SIOC:SYS0:ML04:AO401", "ACCL:LI22:1:A_SUM", "SIOC:SYS0:ML01:AO971",
    "CBLM:UNDS:2610:I1_LOSS", "OTRS:DMPH:695:RESOLUTION", "ACCL:LI21:180:L1X_A", "OTRS:DMPH:695:Image:UniqueId_RBV",
    "FBCK:FB04:LG01:S3DES", "ACCL:LI21:1:L1S_PDES:SETDATA_0", "ACCL:LI22:1:ADES:SETDATA_0", "ACCL:LI21:1:L1S_P",
    "PATT:SYS1:1:SECHSTBR", "OTRS:DMPH:695:Y", "ACCL:LI22:1:PDES", "OTRS:DMPH:695:Image:ArraySize0_RBV",
    "TORO:CLTH:108:TMIT", "ACCL:LI22:1:ADES", "BPMS:LI24:801:X", "BLEN:LI21:265:AIMAXCUHBR", "SIOC:SYS0:ML04:AO403",
    "FBCK:FB04:LG01:A5P3_S", "FBCK:FB04:LG01:A4P1_S", "FBCK:FB04:LG01:A5P1_S", "ACCL:LI21:1:L1S_A",
    "CAMR:IN20:186:N_OF_ROW", "OTRS:DMPH:695:Image:ArraySize1_RBV", "OTRS:DMPH:695:Image:TimeStampStr",
    "ACCL:LI21:180:L1X_P", "LION:LI24:708:VACT", "OTRS:DMPH:695:SUM", "OTRS:DMPH:695:X", "FBCK:FB04:LG01:A4P2_S",
    "BLEN:LI24:886:BIMAXCUHBR", "OTRS:DMPH:695:RESOLUTION.EGU", "CAMR:IN20:186:N_OF_COL", "FBCK:FB04:LG01:A5P4_S",
    "ACCL:LI22:1:PDES:SETDATA_0", "FBCK:FB04:LG01:A4P3_S", "FBCK:FB04:LG01:S5DES", "ACCL:LI21:1:L1S_ADES:SETDATA_0",
    "OTRS:DMPH:695:XRMS", "GDET:FEE1:361:ENRC", "ACCL:LI22:1:P_SUM"]
READ.update({name: "per-shot label (Zihan's pvname_list)" for name in SNAPSHOT if name not in READ})
