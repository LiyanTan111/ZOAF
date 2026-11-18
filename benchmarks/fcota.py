"""Folded-cascode OTA, transistor level, 45 nm PTM BSIM4 (held-out benchmark).

NMOS input pair, PMOS current sources + PMOS cascodes on the folding branches,
NMOS low-voltage cascode current mirror at the bottom, single-ended output
driving CL.  Tail current from a diode mirror (ideal reference Ib); the three
cascode/current-source gate biases are design variables (as in most sizing
benchmarks).

Analysis and validity checks follow opamp.py: OP (power, per-device
saturation margins, output swing, slew estimate), open-loop AC with the
large-L/large-C DC-feedback trick (gain, UGBW, PM with DC-phase / single-crossing
checks), input-referred noise at 1 MHz.
"""
from __future__ import annotations

import os
from typing import Dict, Optional

import numpy as np

from .base import MODEL_DIR, Problem, Spec, Var, run_ngspice

VDD = 1.2
VCM = 0.65
CL = 2e-12
DEVICES = ["m0", "m1", "m2", "m3", "m4", "m5", "m6", "m7", "m8", "m9", "m10", "m11", "m12", "m13"]


def netlist(p: Dict[str, float]) -> str:
    u = 1e-6
    lib = os.path.join(MODEL_DIR, "ptm45_bulk.lib")
    margins = "\n".join(
        f"let mg_{d} = abs(@{d}[vds]) - abs(@{d}[vdsat])\necho \"RES mg_{d} $&mg_{d}\""
        for d in DEVICES)
    return f"""* folded cascode OTA
.include {lib}
VDD vdd 0 {VDD}
VCM cm 0 {VCM}
Vin inp cm dc 0 ac 1
Lfb out inn 1e9
Cfb inn cm 1
Ib vdd vbn DC {p['Ib']*1e-6}
M11 vbn vbn 0 0 nmos W={p['W11']*u} L={p['Lb']*u}
M13 vbp vbn 0 0 nmos W={p['W13']*u} L={p['Lb']*u}
M12 vbp vbp vdd vdd pmos W={p['W12']*u} L={p['L3']*u}
* ideal level shifters (bias generator) for the cascode gates
EBPC2 vbpc2 0 vol='V(vbp)-{p['Offp']}'
EBNC vbnc 0 vol='V(vbn)+{p['Offn']}'

M0 tail vbn 0 0 nmos W={p['W0']*u} L={p['Lb']*u}
M1 a inp tail 0 nmos W={p['W1']*u} L={p['L1']*u}
M2 b inn tail 0 nmos W={p['W1']*u} L={p['L1']*u}
M3 a vbp vdd vdd pmos W={p['W3']*u} L={p['L3']*u}
M4 b vbp vdd vdd pmos W={p['W3']*u} L={p['L3']*u}
M5 c vbpc2 a vdd pmos W={p['W5']*u} L={p['L5']*u}
M6 out vbpc2 b vdd pmos W={p['W5']*u} L={p['L5']*u}
M7 c vbnc e 0 nmos W={p['W7']*u} L={p['L7']*u}
M8 out vbnc f 0 nmos W={p['W7']*u} L={p['L7']*u}
M9 e c 0 0 nmos W={p['W9']*u} L={p['L9']*u}
M10 f c 0 0 nmos W={p['W9']*u} L={p['L9']*u}
CL out 0 {CL}
.control
set noaskquit
op
let pwr = -i(VDD)*{VDD}
echo "RES pwr $&pwr"
let vout = v(out)
echo "RES vout $&vout"
let itail = abs(@m0[id])
let ifold = abs(@m6[id])
echo "RES itail $&itail"
echo "RES ifold $&ifold"
let vd4 = abs(@m4[vdsat])
let vd6 = abs(@m6[vdsat])
let vd8 = abs(@m8[vdsat])
let vd10 = abs(@m10[vdsat])
echo "RES vdsat4 $&vd4"
echo "RES vdsat6 $&vd6"
echo "RES vdsat8 $&vd8"
echo "RES vdsat10 $&vd10"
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


class FoldedCascodeOTA(Problem):
    name = "fcota"
    vars = [
        Var("W1", 0.5, 100.0), Var("L1", 0.09, 1.0),        # input pair
        Var("W0", 0.5, 100.0),                              # tail
        Var("W11", 0.5, 20.0), Var("Lb", 0.09, 1.0),        # bias diode / tail L
        Var("W3", 0.5, 100.0), Var("L3", 0.09, 1.0),        # PMOS current sources
        Var("W5", 0.5, 100.0), Var("L5", 0.09, 1.0),        # PMOS cascodes
        Var("W7", 0.5, 100.0), Var("L7", 0.09, 1.0),        # NMOS cascodes
        Var("W9", 0.5, 100.0), Var("L9", 0.09, 1.0),        # NMOS mirror
        Var("W12", 0.5, 50.0), Var("W13", 0.5, 50.0),       # PMOS bias mirror
        Var("Ib", 2.0, 100.0),                              # uA reference
        Var("Offp", 0.05, 0.6, log=False),                  # V, PMOS cascode gate below vbp
        Var("Offn", 0.05, 0.6, log=False),                  # V, NMOS cascode gate above vbn
    ]
    specs = [
        Spec("gain_db", ">=", 50.0, scale=20.0),
        Spec("ugbw_mhz", ">=", 100.0, log=True),
        Spec("pm_deg", ">=", 60.0, scale=60.0),
        Spec("swing_v", ">=", 0.5, scale=0.5),
        Spec("sr_vus", ">=", 50.0, log=True),
        Spec("noise_nv", "<=", 20.0, log=True),
        Spec("min_margin_v", ">=", 0.05, scale=0.2),
    ]
    vec_specs = [s_ for s_ in specs if s_.metric != "min_margin_v"] + \
        [Spec(f"mg_{d}", ">=", 0.05, scale=0.2) for d in DEVICES]
    objective_metric = "power_uw"
    objective_sense = "min"
    objective_ref = 1000.0

    def simulate(self, p: Dict[str, float]) -> Optional[Dict[str, float]]:
        r = run_ngspice(netlist(p))
        need = ["pwr", "a0", "itail", "ifold", "vdsat4", "vdsat6", "vdsat8", "vdsat10"]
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
        m["swing_v"] = VDD - r["vdsat4"] - r["vdsat6"] - r["vdsat8"] - r["vdsat10"]
        m["sr_vus"] = min(r["itail"], 2 * r["ifold"]) / CL / 1e6
        m["noise_nv"] = r.get("in1m", np.inf) * 1e9
        margins = [r.get(f"mg_{d}", -1.0) for d in DEVICES]
        m["min_margin_v"] = float(min(margins))
        for d_, mg in zip(DEVICES, margins):
            m[f"mg_{d_}"] = float(mg)
        m["vout_dc"] = r.get("vout", np.nan)
        return m
