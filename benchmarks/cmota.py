"""Current-mirror (symmetrical) OTA with cascoded output, 45 nm PTM BSIM4.

NMOS input pair M1/M2 with PMOS diode loads M3/M4, mirrored with ratio B into
PMOS output devices M5/M6 (via PMOS cascodes M5c/M6c), NMOS output mirror M7/M8
with NMOS cascodes M7c/M8c, tail M0 mirrored from diode M9 (ideal reference Ib).
Cascode gate biases from ideal level shifters relative to the mirror gates.
Same analyses / validity checks as opamp.py and fcota.py.
"""
from __future__ import annotations

import os
from typing import Dict, Optional

import numpy as np

from .base import MODEL_DIR, Problem, Spec, Var, run_ngspice

VDD = 1.2
VCM = 0.6
CL = 1e-12
DEVICES = ["m0", "m1", "m2", "m3", "m4", "m5", "m6", "m5c", "m6c", "m7", "m8", "m7c", "m8c", "m9"]


def netlist(p: Dict[str, float]) -> str:
    u = 1e-6
    lib = os.path.join(MODEL_DIR, "ptm45_bulk.lib")
    margins = "\n".join(
        f"let mg_{d} = abs(@{d}[vds]) - abs(@{d}[vdsat])\necho \"RES mg_{d} $&mg_{d}\""
        for d in DEVICES)
    return f"""* current-mirror OTA
.include {lib}
VDD vdd 0 {VDD}
VCM cm 0 {VCM}
Vin inp cm dc 0 ac 1
Lfb out inn 1e9
Cfb inn cm 1
Ib vdd vbn DC {p['Ib']*1e-6}
M9 vbn vbn 0 0 nmos W={p['W9']*u} L={p['L0']*u}
M0 tail vbn 0 0 nmos W={p['W0']*u} L={p['L0']*u}
M1 x inn tail 0 nmos W={p['W1']*u} L={p['L1']*u}
M2 y inp tail 0 nmos W={p['W1']*u} L={p['L1']*u}
M3 x x vdd vdd pmos W={p['W3']*u} L={p['L3']*u}
M4 y y vdd vdd pmos W={p['W3']*u} L={p['L3']*u}
M5 p5 x vdd vdd pmos W={p['W3']*p['B']*u} L={p['L3']*u}
M6 p6 y vdd vdd pmos W={p['W3']*p['B']*u} L={p['L3']*u}
EPC vpc 0 vol='V(x)-{p['Offp']}'
EPC2 vpc2 0 vol='V(y)-{p['Offp']}'
M5c z vpc p5 vdd pmos W={p['W5c']*u} L={p['L5c']*u}
M6c out vpc2 p6 vdd pmos W={p['W5c']*u} L={p['L5c']*u}
M7c z vnc n7 0 nmos W={p['W7c']*u} L={p['L7c']*u}
M8c out vnc n8 0 nmos W={p['W7c']*u} L={p['L7c']*u}
M7 n7 z 0 0 nmos W={p['W7']*u} L={p['L7']*u}
M8 n8 z 0 0 nmos W={p['W7']*u} L={p['L7']*u}
VNC vnc 0 {p['Vnc']}
CL out 0 {CL}
.control
set noaskquit
op
let pwr = -i(VDD)*{VDD}
echo "RES pwr $&pwr"
let iout = abs(@m6[id])
echo "RES iout $&iout"
let vd6 = abs(@m6[vdsat])
let vd6c = abs(@m6c[vdsat])
let vd8 = abs(@m8[vdsat])
let vd8c = abs(@m8c[vdsat])
echo "RES vd6 $&vd6"
echo "RES vd6c $&vd6c"
echo "RES vd8 $&vd8"
echo "RES vd8c $&vd8c"
{margins}
ac dec 20 1 50G
let mag = vdb(out)
let ph = 180/PI*cph(v(out))
meas ac a0 find mag at=1
meas ac ph0 find ph at=1
meas ac ugbw when mag=0 cross=1
meas ac phu find ph when mag=0 cross=1
meas ac ugbw2 when mag=0 cross=2
echo "RES a0 $&a0"
echo "RES ph0 $&ph0"
echo "RES ugbw $&ugbw"
echo "RES phu $&phu"
echo "RES ugbw2 $&ugbw2"
noise v(out) Vin lin 1 1Meg 1Meg
setplot noise1
let in1m = inoise_spectrum
echo "RES in1m $&in1m"
.endc
.end
"""


class CurrentMirrorOTA(Problem):
    name = "cmota"
    vars = [
        Var("W1", 0.5, 100.0), Var("L1", 0.09, 1.0),
        Var("W0", 0.5, 100.0), Var("L0", 0.09, 1.0), Var("W9", 0.5, 20.0),
        Var("W3", 0.5, 50.0), Var("L3", 0.09, 1.0),
        Var("B", 1.0, 8.0),                                  # mirror ratio
        Var("W5c", 0.5, 200.0), Var("L5c", 0.09, 1.0),
        Var("W7", 0.5, 200.0), Var("L7", 0.09, 1.0),
        Var("W7c", 0.5, 200.0), Var("L7c", 0.09, 1.0),
        Var("Ib", 2.0, 100.0),
        Var("Offp", 0.05, 0.6, log=False),
        Var("Vnc", 0.3, 1.0, log=False),
    ]
    specs = [
        Spec("gain_db", ">=", 50.0, scale=20.0),
        Spec("ugbw_mhz", ">=", 200.0, log=True),
        Spec("pm_deg", ">=", 60.0, scale=60.0),
        Spec("swing_v", ">=", 0.5, scale=0.5),
        Spec("sr_vus", ">=", 100.0, log=True),
        Spec("noise_nv", "<=", 25.0, log=True),
        Spec("min_margin_v", ">=", 0.05, scale=0.2),
    ]
    vec_specs = [s_ for s_ in specs if s_.metric != "min_margin_v"] + \
        [Spec(f"mg_{d}", ">=", 0.05, scale=0.2) for d in DEVICES]
    objective_metric = "power_uw"
    objective_sense = "min"
    objective_ref = 1000.0

    def simulate(self, p: Dict[str, float]) -> Optional[Dict[str, float]]:
        r = run_ngspice(netlist(p))
        need = ["pwr", "a0", "iout", "vd6", "vd6c", "vd8", "vd8c"]
        if any(k not in r for k in need):
            return None
        m: Dict[str, float] = {"power_uw": r["pwr"] * 1e6}
        ph0 = r.get("ph0", np.nan)
        valid_dc = np.isfinite(ph0) and abs(ph0) <= 30.0
        m["valid_loop"] = 1.0 if valid_dc else 0.0
        m["gain_db"] = r["a0"] if valid_dc else min(r["a0"], 0.0)
        pm = np.nan
        if valid_dc and "ugbw" in r and "phu" in r and r["a0"] > 0 and "ugbw2" not in r:
            pm = 180.0 + (r["phu"] - ph0)
        if np.isfinite(pm) and 0.0 <= pm <= 180.0:
            m["ugbw_mhz"], m["pm_deg"] = r["ugbw"] / 1e6, pm
        else:
            m["ugbw_mhz"] = r["ugbw"] / 1e6 if (valid_dc and "ugbw" in r) else 0.0
            m["pm_deg"] = 0.0
        m["swing_v"] = VDD - r["vd6"] - r["vd6c"] - r["vd8"] - r["vd8c"]
        m["sr_vus"] = r["iout"] / CL / 1e6
        m["noise_nv"] = r.get("in1m", np.inf) * 1e9
        margins = [r.get(f"mg_{d}", -1.0) for d in DEVICES]
        m["min_margin_v"] = float(min(margins))
        for d_, mg in zip(DEVICES, margins):
            m[f"mg_{d_}"] = float(mg)
        m["vout_dc"] = r.get("vout", np.nan)
        return m
