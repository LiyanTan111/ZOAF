"""Two-stage Miller-compensated op-amp, transistor level, 45 nm PTM BSIM4.

Topology follows the AutoCkt/DNN-Opt two-stage op-amp (NMOS input pair,
PMOS mirror load, PMOS common-source second stage, NMOS current-source load,
Miller cap with nulling resistor).  Unlike AutoCkt (which only varies device
multipliers on a grid), every W and L is a continuous design variable.

Analysis: OP (power, saturation margins, slew estimate) + open-loop AC via
the large-L / large-C DC-feedback trick (gain, UGBW, phase margin)
+ input-referred noise.
"""
from __future__ import annotations

import os
from typing import Dict, Optional

import numpy as np

from .base import MODEL_DIR, Problem, Spec, Var, run_ngspice

VDD = 1.2
VCM = 0.6
CL = 5e-12

DEVICES = ["m1", "m2", "m3", "m4", "m5", "m6", "m7", "m8"]


def netlist(p: Dict[str, float]) -> str:
    u = 1e-6
    lib = os.path.join(MODEL_DIR, "ptm45_bulk.lib")
    margins = "\n".join(
        f"let mg_{d} = abs(@{d}[vds]) - abs(@{d}[vdsat])\necho \"RES mg_{d} $&mg_{d}\""
        for d in DEVICES)
    return f"""* two-stage opamp
.include {lib}
VDD vdd 0 {VDD}
VCM cm 0 {VCM}
Vin inp cm dc 0 ac 1
Lfb out inn 1e9
Cfb inn cm 1
M1 x inn tail 0 nmos W={p['W1']*u} L={p['L1']*u}
M2 y inp tail 0 nmos W={p['W1']*u} L={p['L1']*u}
M3 x x vdd vdd pmos W={p['W3']*u} L={p['L3']*u}
M4 y x vdd vdd pmos W={p['W3']*u} L={p['L3']*u}
M5 tail vb 0 0 nmos W={p['W5']*u} L={p['Lb']*u}
M8 vb vb 0 0 nmos W={p['W8']*u} L={p['Lb']*u}
M6 out y vdd vdd pmos W={p['W6']*u} L={p['L6']*u}
M7 out vb 0 0 nmos W={p['W7']*u} L={p['Lb']*u}
Ib vdd vb DC {p['Ib']*1e-6}
Rz y nz {p['Rz']*1e3}
Cc nz out {p['Cc']*1e-12}
CL out 0 {CL}
.control
set noaskquit
op
let pwr = -i(VDD)*{VDD}
echo "RES pwr $&pwr"
let vout = v(out)
echo "RES vout $&vout"
let id5 = abs(@m5[id])
let id7 = abs(@m7[id])
echo "RES id5 $&id5"
echo "RES id7 $&id7"
let vds6 = abs(@m6[vdsat])
let vds7 = abs(@m7[vdsat])
echo "RES vdsat6 $&vds6"
echo "RES vdsat7 $&vds7"
{margins}
ac dec 20 1 20G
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


class TwoStageOpAmp(Problem):
    name = "opamp"
    vars = [
        Var("W1", 0.5, 50.0), Var("L1", 0.09, 1.0),
        Var("W3", 0.5, 50.0), Var("L3", 0.09, 1.0),
        Var("W5", 0.5, 50.0),
        Var("W6", 1.0, 200.0), Var("L6", 0.09, 1.0),
        Var("W7", 0.5, 100.0),
        Var("W8", 0.5, 20.0), Var("Lb", 0.09, 1.0),
        Var("Ib", 2.0, 100.0),          # uA
        Var("Cc", 0.1, 10.0),           # pF
        Var("Rz", 0.01, 20.0),          # kOhm
    ]
    specs = [
        Spec("gain_db", ">=", 55.0, scale=20.0),
        Spec("ugbw_mhz", ">=", 50.0, log=True),
        Spec("pm_deg", ">=", 60.0, scale=60.0),
        Spec("swing_v", ">=", 0.8, scale=0.8),
        Spec("sr_vus", ">=", 30.0, log=True),
        Spec("noise_nv", "<=", 30.0, log=True),
        Spec("min_margin_v", ">=", 0.05, scale=0.2),
    ]
    # lifted per-device saturation constraints (multi-output information)
    vec_specs = [s_ for s_ in specs if s_.metric != "min_margin_v"] + \
        [Spec(f"mg_{d}", ">=", 0.05, scale=0.2) for d in DEVICES]
    objective_metric = "power_uw"
    objective_sense = "min"
    objective_ref = 1000.0     # 1 mW

    def simulate(self, p: Dict[str, float]) -> Optional[Dict[str, float]]:
        r = run_ngspice(netlist(p))
        need = ["pwr", "a0", "vdsat6", "vdsat7", "id5", "id7"]
        if any(k not in r for k in need):
            return None
        m: Dict[str, float] = {}
        m["power_uw"] = r["pwr"] * 1e6
        # Validity of the small-signal loop (guards against optimisers exploiting
        # measurement loopholes):
        #  * low-frequency phase must be ~0 deg (non-inverting at DC); otherwise
        #    the DC-feedback equilibrium is a positive-feedback (metastable) point
        #  * exactly one 0-dB crossing; PM must lie in [0, 180] deg
        ph0 = r.get("ph0", np.nan)
        valid_dc = np.isfinite(ph0) and abs(ph0) <= 30.0
        m["valid_loop"] = 1.0 if valid_dc else 0.0
        m["gain_db"] = r["a0"] if valid_dc else min(r["a0"], 0.0)
        pm = np.nan
        if valid_dc and "ugbw" in r and "phu" in r and r["a0"] > 0 and "ugbw2" not in r:
            pm = 180.0 + (r["phu"] - ph0)
        if np.isfinite(pm) and 0.0 <= pm <= 180.0:
            m["ugbw_mhz"] = r["ugbw"] / 1e6
            m["pm_deg"] = pm
        else:
            m["ugbw_mhz"] = r["ugbw"] / 1e6 if (valid_dc and "ugbw" in r) else 0.0
            m["pm_deg"] = 0.0
        m["swing_v"] = VDD - r["vdsat6"] - r["vdsat7"]
        cc = p["Cc"] * 1e-12
        m["sr_vus"] = min(r["id5"] / cc, r["id7"] / (cc + CL)) / 1e6
        m["noise_nv"] = r.get("in1m", np.inf) * 1e9
        margins = [r.get(f"mg_{d}", -1.0) for d in DEVICES]
        m["min_margin_v"] = float(min(margins))
        for d_, mg in zip(DEVICES, margins):
            m[f"mg_{d_}"] = float(mg)
        m["vout_dc"] = r.get("vout", np.nan)
        return m
