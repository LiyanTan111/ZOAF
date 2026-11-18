"""Two-stage inductively-degenerated cascode LNA, 5-6 GHz, 45 nm PTM BSIM4 (26 variables).

Stage 1 is the single-stage benchmark of `lna.py` (input match Lg / Ls / Cex, cascode M1/M2, load
spiral Ld1 with shunt Cd1).  Instead of the 50-Ohm output match, stage 1 drives stage 2 through an
inter-stage coupling capacitor Cc.  Stage 2 is a second inductively-degenerated cascode (M3/M4,
source spiral Ls2 for gain control and stability, load spiral Ld2 with shunt Cd2 and series Cout
forming the 50-Ohm output match).  Each stage has its own Vds-matched cascode bias mirror
(Iref_k = Ib_k / NMIR, gate fed through RB, bias nodes bypassed), exactly as in `lna.py`.

All spirals use the physical square-spiral model of `lna.py` (modified Wheeler inductance,
Yue-Wong parasitics, skin-effect ladder).  Analyses and metrics are identical to `lna.py`:
S-parameters over 5-6 GHz (11 points), Edwards-Sinsky mu over 0.5-20 GHz, IEEE noise figure from
`.noise`, OP margins.

Specs (worst case over 5.0-6.0 GHz; stability over 0.5-20 GHz):
  S11 <= -10 dB, S21 >= 30 dB, NF <= 2.5 dB, S22 <= -10 dB, mu >= 1,
  min(Vds - Vdsat of M1..M4, mirror compliance of both stages) >= 50 mV.
Objective: total DC power from VDD (minimise).
"""
from __future__ import annotations

import os
from typing import Dict, Optional, Tuple

import numpy as np

from .base import MODEL_DIR, Problem, Spec, Var
from .lna import (CBYP, CIN, CPAD, F0, F_HI, F_LO, F_STAB_HI, F_STAB_LO, KB, N_BAND, NMIR, RB,
                  STAB_PPD, T0, VCOMP, VDD, Z0, _cplx, _mos, _sp, db20, run_ngspice_vec, spiral,
                  spiral_netlist, spiral_q)

S21_MIN, NF_MAX = 30.0, 2.5


def build(p: Dict[str, float]) -> Tuple[str, Dict[str, Dict[str, float]]]:
    lib = os.path.join(MODEL_DIR, "ptm45_bulk.lib")
    ind = {
        "g": spiral(p["ng"], p["wg"], p["dg"]),
        "s": spiral(p["ns"], p["ws"], p["ds"]),
        "d1": spiral(p["nd1"], p["wd1"], p["dd1"]),
        "s2": spiral(p["ns2"], p["ws2"], p["ds2"]),
        "d2": spiral(p["nd2"], p["wd2"], p["dd2"]),
    }
    W1, W2, W3, W4 = (p[k] * 1e-6 for k in ("W1", "W2", "W3", "W4"))
    Ib1, Ib2 = p["Ib1"] * 1e-3, p["Ib2"] * 1e-3
    sparams = "\n".join(_cplx(f"b{ij}", f"S_{ij[0]}_{ij[1]}") for ij in ("11", "21", "12", "22"))
    sparams_w = "\n".join(_cplx(f"w{ij}", f"S_{ij[0]}_{ij[1]}") for ij in ("11", "21", "12", "22"))
    stab = """let sdl = S_1_1*S_2_2 - S_1_2*S_2_1
let s11c = real(S_1_1) - j(imag(S_1_1))
let s22c = real(S_2_2) - j(imag(S_2_2))
let mum1 = (1 - mag(S_1_1)^2)/(mag(S_2_2 - sdl*s11c) + mag(S_1_2*S_2_1)) - 1
let mu2m1 = (1 - mag(S_2_2)^2)/(mag(S_1_1 - sdl*s22c) + mag(S_1_2*S_2_1)) - 1
let kst = (1 - mag(S_1_1)^2 - mag(S_2_2)^2 + mag(sdl)^2)/(2*mag(S_1_2*S_2_1))
let dmag = mag(sdl)
echo "VEC mum1 $&mum1"
echo "VEC mu2m1 $&mu2m1"
echo "VEC kst $&kst"
echo "VEC dmag $&dmag"
"""
    net = f"""* two-stage inductively degenerated cascode LNA
.include {lib}
VDD vdd 0 {VDD}
V1 rfin 0 dc 0 ac 1 portnum 1 z0 {Z0}
V2 rfout 0 dc 0 ac 0 portnum 2 z0 {Z0}
CPI rfin 0 {CPAD}
CIN rfin a {CIN}
{spiral_netlist("g", "a", "g", ind["g"])}
* ---- stage 1 bias mirror
IREF1 vdd vc {Ib1 / NMIR:.6e}
{_mos("MB2", "vc", "vc", "vb", W2 / NMIR)}
{_mos("MB1", "vb", "vb", "0", W1 / NMIR)}
CBYP1 vb 0 {CBYP}
CBYPC1 vc 0 {CBYP}
RBIAS1 vb g {RB}
* ---- stage 1
{_mos("M1", "d1", "g", "sx", W1)}
CEX g sx {p["Cex"] * 1e-15:.6e}
{spiral_netlist("s", "sx", "0", ind["s"])}
{_mos("M2", "d2", "vc", "d1", W2)}
{spiral_netlist("d1", "vdd", "d2", ind["d1"])}
CD1 d2 0 {p["Cd1"] * 1e-15:.6e}
CC d2 g2 {p["Cc"] * 1e-12:.6e}
* ---- stage 2 bias mirror
IREF2 vdd vc2 {Ib2 / NMIR:.6e}
{_mos("MB4", "vc2", "vc2", "vb2", W4 / NMIR)}
{_mos("MB3", "vb2", "vb2", "0", W3 / NMIR)}
CBYP2 vb2 0 {CBYP}
CBYPC2 vc2 0 {CBYP}
RBIAS2 vb2 g2 {RB}
* ---- stage 2
{_mos("M3", "d3", "g2", "sx2", W3)}
{spiral_netlist("s2", "sx2", "0", ind["s2"])}
{_mos("M4", "d4", "vc2", "d3", W4)}
{spiral_netlist("d2", "vdd", "d4", ind["d2"])}
CD2 d4 0 {p["Cd2"] * 1e-15:.6e}
COUT d4 rfout {p["Cout"] * 1e-12:.6e}
CPO rfout 0 {CPAD}
.control
set noaskquit
op
let pwr = -i(VDD)*{VDD}
echo "RES pwr $&pwr"
let mgc1 = {VDD} - v(vc) - {VCOMP}
let mgc2 = {VDD} - v(vc2) - {VCOMP}
echo "RES mgc1 $&mgc1"
echo "RES mgc2 $&mgc2"
let mg1 = @m1[vds] - @m1[vdsat]
let mg2 = @m2[vds] - @m2[vdsat]
let mg3 = @m3[vds] - @m3[vdsat]
let mg4 = @m4[vds] - @m4[vdsat]
echo "RES mg1 $&mg1"
echo "RES mg2 $&mg2"
echo "RES mg3 $&mg3"
echo "RES mg4 $&mg4"
sp lin {N_BAND} {F_LO} {F_HI}
let fb = real(frequency)
echo "VEC fb $&fb"
{sparams}
sp dec {STAB_PPD} {F_STAB_LO} {F_STAB_HI}
let fw = real(frequency)
echo "VEC fw $&fw"
{sparams_w}
{stab}
noise v(rfout) V1 lin {N_BAND} {F_LO} {F_HI}
setplot previous
let inz = inoise_spectrum
echo "VEC inz $&inz"
.endc
.end
"""
    return net, ind


def _spiral_vars(t: str, nmin: float, nmax: float):
    return [Var(f"n{t}", nmin, nmax, log=False, unit="turns"),
            Var(f"w{t}", 3.0, 20.0, unit="um"),
            Var(f"d{t}", 20.0, 200.0, unit="um")]


class TwoStageLNA(Problem):
    name = "lna2"
    vars = ([Var("W1", 10.0, 400.0, unit="um"), Var("W2", 10.0, 400.0, unit="um"),
             Var("Ib1", 0.5, 15.0, unit="mA"), Var("Cex", 5.0, 2000.0, unit="fF"),
             Var("Cd1", 5.0, 2000.0, unit="fF"), Var("Cc", 0.1, 5.0, unit="pF")]
            + _spiral_vars("g", 1.5, 8.0) + _spiral_vars("s", 1.0, 4.0) + _spiral_vars("d1", 1.5, 8.0)
            + [Var("W3", 10.0, 400.0, unit="um"), Var("W4", 10.0, 400.0, unit="um"),
               Var("Ib2", 0.5, 15.0, unit="mA"), Var("Cd2", 5.0, 2000.0, unit="fF"),
               Var("Cout", 0.1, 5.0, unit="pF")]
            + _spiral_vars("s2", 1.0, 4.0) + _spiral_vars("d2", 1.5, 8.0))
    specs = [
        Spec("s11_db", "<=", -10.0, scale=10.0),
        Spec("s21_db", ">=", S21_MIN, scale=10.0),
        Spec("nf_db", "<=", NF_MAX, scale=2.0),
        Spec("s22_db", "<=", -10.0, scale=10.0),
        Spec("mu_min", ">=", 1.0, scale=0.5),
        Spec("min_margin_v", ">=", 0.05, scale=0.2),
    ]
    objective_metric = "power_mw"
    objective_sense = "min"
    objective_ref = 20.0       # 20 mW

    def __init__(self):
        sp = []
        for kf in range(N_BAND):
            wq = 1.0 / N_BAND
            sp += [Spec(f"s11_db_{kf}", "<=", -10.0, scale=10.0, weight=wq),
                   Spec(f"s21_db_{kf}", ">=", S21_MIN, scale=10.0, weight=wq),
                   Spec(f"nf_db_{kf}", "<=", NF_MAX, scale=2.0, weight=wq),
                   Spec(f"s22_db_{kf}", "<=", -10.0, scale=10.0, weight=wq)]
        sp += [Spec("mu_min", ">=", 1.0, scale=0.5)]
        sp += [Spec(k, ">=", 0.05, scale=0.2) for k in ("mg1_v", "mg2_v", "mg3_v", "mg4_v",
                                                        "mgc1_v", "mgc2_v")]
        self.vec_specs = sp

    def simulate(self, p: Dict[str, float]) -> Optional[Dict[str, float]]:
        net, ind = build(p)
        sc, vec = run_ngspice_vec(net)
        need_sc = ["pwr", "mg1", "mg2", "mg3", "mg4", "mgc1", "mgc2"]
        need_v = ["fb", "fw", "inz", "mum1", "mu2m1", "kst", "dmag"] + [
            f"{a}{ij}{c}" for a in "bw" for ij in ("11", "21", "12", "22") for c in "ri"]
        if any(k not in sc for k in need_sc) or any(k not in vec for k in need_v):
            return None
        if len(vec["fb"]) != N_BAND or len(vec["inz"]) != N_BAND:
            return None
        b = {ij: _sp(vec, "b", ij) for ij in ("11", "21", "12", "22")}
        allv = np.concatenate([np.abs(v) for v in b.values()]
                              + [vec[x] for x in ("inz", "mum1", "mu2m1", "dmag")])
        if not np.all(np.isfinite(allv)):
            return None
        nf = 10 * np.log10(1.0 + vec["inz"] ** 2 / (4 * KB * T0 * Z0))
        mu = 1.0 + vec["mum1"]
        m: Dict[str, float] = {}
        m["power_mw"] = sc["pwr"] * 1e3
        m["s11_db"] = float(np.max(db20(b["11"])))
        m["s21_db"] = float(np.min(db20(b["21"])))
        m["s22_db"] = float(np.max(db20(b["22"])))
        m["s12_db"] = float(np.max(db20(b["12"])))
        m["nf_db"] = float(np.max(nf))
        m["mu_min"] = float(np.min(mu))
        m["k_min"] = float(np.min(vec["kst"]))
        for k in ("mg1", "mg2", "mg3", "mg4", "mgc1", "mgc2"):
            m[f"{k}_v"] = sc[k]
        m["min_margin_v"] = float(min(sc[k] for k in ("mg1", "mg2", "mg3", "mg4", "mgc1", "mgc2")))
        for kf in range(N_BAND):
            m[f"s11_db_{kf}"] = float(db20(b["11"][kf]))
            m[f"s21_db_{kf}"] = float(db20(b["21"][kf]))
            m[f"s22_db_{kf}"] = float(db20(b["22"][kf]))
            m[f"nf_db_{kf}"] = float(nf[kf])
        for t in ind:
            m[f"L{t}_nh"] = ind[t]["L"] * 1e9
            m[f"Q{t}"] = spiral_q(ind[t], F0)
        return m
