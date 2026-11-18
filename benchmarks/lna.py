"""Inductively degenerated cascode LNA, 5-6 GHz, 45 nm PTM (BSIM4), d = 15.

Topology (single-ended, 50-ohm ports, VDD = 1.2 V)::

      VDD ---------+-------------+                      VDD
                   |             |                       |
                  Ld (spiral)   Cd                     Iref = Ib/NMIR
                   |             |                       |
                   +---- d2 -----+---||--+-- RFout    vc +---+-----||-- GND
                   |               Cout  |  (port 2)     |   |  Cbyp
         vc ---| M2 (cascode)          Cpad          MB2 |-+-+  (W2/NMIR)
                   |                                     |
                   d1                                 vb +---+-----||-- GND
                   |                                     |   |  Cbyp
 RFin --+--||-- Lg (spiral) --+-- g --| M1           MB1 |-+-+  (W1/NMIR)
 (port1)|  Cin                |       |                  |
       Cpad                  Cex      sx                GND
                              |       |
                              +-------+       vb --- RB (10 kOhm) --- g
                                      |
                                     Ls (spiral)
                                      |
                                     GND

M1 is the common-source input device (L = 45 nm, finger width WF = 2 um) and M2 the cascode.
Lg, Ls and Cex set the input match; Ld, Cd and Cout form the 50-Ohm output match.  A Vds-matched
cascode mirror (MB1, MB2, ratio NMIR) biases M1 and M2, and the reference source keeps
VCOMP = 0.2 V of headroom.  Both RF ports carry a 50 fF pad capacitance; capacitors, supply and
ground are ideal.

Spiral inductors: each spiral is sized by its number of turns n, trace width w and inner
diameter d_in.  The inductance follows the modified Wheeler formula (Mohan et al., JSSC 1999)
and the parasitics follow the Yue-Wong pi model (JSSC 1998).  The series branch is an R-L ladder
fitted to the skin-effect resistance at F0 = 5.5 GHz and 20 GHz, so the model holds over the
0.5-20 GHz stability sweep.  Process constants are in TECH; mutual coupling is neglected.

Analyses (one ngspice run): operating point (power, Vds - Vdsat margins, mirror headroom);
S-parameters at 11 points over 5-6 GHz; the Edwards-Sinsky stability factor mu over 0.5-20 GHz;
input-referred noise from `.noise`, converted to the IEEE noise figure
F = 1 + inoise^2 / (4 k T0 Z0).

Specs (worst case over the band): S11 <= -10 dB, S21 >= 20 dB, NF <= 2.2 dB, S22 <= -10 dB,
mu >= 1 over 0.5-20 GHz, every margin >= 50 mV.  Objective: DC power from VDD.
"""
from __future__ import annotations

import os
import re
import subprocess
import tempfile
from typing import Dict, Optional, Tuple

import numpy as np

from .base import MODEL_DIR, NGSPICE, Problem, Spec, Var

# ------------------------------------------------------------------ constants
VDD = 1.2
Z0 = 50.0
F0 = 5.5e9                       # band centre (inductor model reference)
F_LO, F_HI, N_BAND = 5.0e9, 6.0e9, 11
F_STAB_LO, F_STAB_HI, STAB_PPD = 0.5e9, 20e9, 25
F_FIT_HI = 20e9                  # 2nd fitting frequency of the skin-effect ladder
LMIN = 45e-9                     # channel length of all RF devices
WF = 2e-6                        # finger width
NMIR = 20.0                      # mirror ratio W1/WB1 = W2/WB2 = Ib/Iref
VCOMP = 0.2                      # compliance voltage reserved for the Iref source
RB = 10e3                        # gate bias resistor
CBYP = 5e-12                     # bias-node bypass cap
CIN = 10e-12                     # input DC-block cap
CPAD = 50e-15                    # RF pad capacitance (each port)
KB = 1.380649e-23
T0 = 290.0                       # IEEE noise reference temperature

MU0 = 4e-7 * np.pi
EPS0 = 8.8541878128e-12
TECH = dict(
    rho_m=2.2e-8,        # Ohm m   top thick Cu (incl. barrier)
    t_m=1.5e-6,          # m       top metal thickness -> 14.7 mOhm/sq
    s=2.0e-6,            # m       turn spacing (fixed)
    eps_r=3.9,           #         inter-metal dielectric
    t_ox=5.0e-6,         # m       spiral to substrate
    t_ox_u=1.0e-6,       # m       spiral to underpass
    rho_sub=0.10,        # Ohm m   (10 Ohm cm)
    t_sub_eff=100e-6,    # m       effective substrate depth
    eps_si=11.9,
)
K1_SQ, K2_SQ = 2.34, 2.75        # Mohan et al. 1999, square spiral


# ------------------------------------------------------------------ inductor model
def _r_skin(f: float, rdc: float) -> float:
    """Yue-Wong series resistance at frequency f (skin effect), given R_DC."""
    t = TECH["t_m"]
    delta = np.sqrt(TECH["rho_m"] / (np.pi * f * MU0))
    return rdc * t / (delta * (1.0 - np.exp(-t / delta)))


def spiral(n: float, w_um: float, din_um: float) -> Dict[str, float]:
    """Square planar spiral -> pi-model element values (SI units)."""
    s = TECH["s"]
    w = w_um * 1e-6
    din = din_um * 1e-6
    dout = din + 2 * n * w + 2 * max(n - 1.0, 0.0) * s
    davg = 0.5 * (dout + din)
    rho = (dout - din) / (dout + din)
    L = K1_SQ * MU0 * n * n * davg / (1.0 + K2_SQ * rho)
    length = 4.0 * n * davg
    eps_ox = TECH["eps_r"] * EPS0
    rdc = TECH["rho_m"] * length / (w * TECH["t_m"])
    r0 = _r_skin(F0, rdc)
    rh = _r_skin(F_FIT_HI, rdc)
    # ladder fit: R(f) = Rdc + R1 x^2/(1+x^2), x = w L1 / R1
    d0, dh = r0 - rdc, rh - rdc
    k = F_FIT_HI / F0
    r = dh / d0
    x0sq = (k * k - r) / (k * k * (r - 1.0))
    R1 = d0 * (1.0 + x0sq) / x0sq
    L1 = np.sqrt(x0sq) * R1 / (2 * np.pi * F0)
    L0 = L - L1 / (1.0 + x0sq)
    area = length * w
    gsub = 1.0 / (TECH["rho_sub"] * TECH["t_sub_eff"])
    csub = TECH["eps_si"] * EPS0 / TECH["t_sub_eff"]
    return dict(
        L=L, L0=L0, R0=rdc, R1=R1, L1=L1, Rf0=r0,
        Cs=n * w * w * eps_ox / TECH["t_ox_u"],
        Cox=0.5 * area * eps_ox / TECH["t_ox"],
        Csub=0.5 * area * csub,
        Rsub=2.0 / (area * gsub),
        dout=dout, din=din, length=length,
    )


def spiral_z1(e: Dict[str, float], f: np.ndarray) -> np.ndarray:
    """One-port input impedance of the pi model with the far terminal grounded."""
    w = 2 * np.pi * np.asarray(f, dtype=float)
    jw = 1j * w
    zser = e["R0"] + jw * e["L0"] + 1.0 / (1.0 / e["R1"] + 1.0 / (jw * e["L1"]))
    ys = 1.0 / zser + jw * e["Cs"]
    zsh = 1.0 / (jw * e["Cox"]) + 1.0 / (1.0 / e["Rsub"] + jw * e["Csub"])
    return 1.0 / (ys + 1.0 / zsh)


def spiral_q(e: Dict[str, float], f: float) -> float:
    z = spiral_z1(e, np.array([f]))[0]
    return float(z.imag / z.real)


def spiral_netlist(tag: str, p: str, q: str, e: Dict[str, float]) -> str:
    """pi-model sub-netlist between nodes p and q (q may be '0')."""
    lines = [
        f"R0{tag} {p} {tag}_a {e['R0']:.6e}",
        f"L0{tag} {tag}_a {tag}_b {e['L0']:.6e}",
        f"R1{tag} {tag}_b {q} {e['R1']:.6e}",
        f"L1{tag} {tag}_b {q} {e['L1']:.6e}",
        f"CS{tag} {p} {q} {e['Cs']:.6e}",
    ]
    for side, node in (("p", p), ("q", q)):
        if node == "0":
            continue
        lines += [
            f"CO{tag}{side} {node} {tag}_{side}s {e['Cox']:.6e}",
            f"RB{tag}{side} {tag}_{side}s 0 {e['Rsub']:.6e}",
            f"CB{tag}{side} {tag}_{side}s 0 {e['Csub']:.6e}",
        ]
    return "\n".join(lines)


# ------------------------------------------------------------------ ngspice I/O
_RES = re.compile(r'^"?RES\s+(\S+)\s+([^"\s]+)')
_VEC = re.compile(r'^"?VEC\s+(\S+)\s+([^"]*)"?\s*$')


def run_ngspice_vec(netlist: str, timeout: float = 30.0
                    ) -> Tuple[Dict[str, float], Dict[str, np.ndarray]]:
    """Like base.run_ngspice but also parses `VEC <name> v0 v1 ...` lines."""
    with tempfile.NamedTemporaryFile("w", suffix=".cir", delete=False,
                                     dir=os.environ.get("ZOAF_TMP", None)) as fh:
        fh.write(netlist)
        path = fh.name
    try:
        out = subprocess.run([NGSPICE, "-b", path], capture_output=True, text=True,
                             timeout=timeout).stdout
    except subprocess.TimeoutExpired:
        return {}, {}
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass
    sc: Dict[str, float] = {}
    vec: Dict[str, np.ndarray] = {}
    for line in out.splitlines():
        line = line.strip()
        m = _RES.match(line)
        if m:
            try:
                sc[m.group(1)] = float(m.group(2))
            except ValueError:
                pass
            continue
        m = _VEC.match(line)
        if m:
            try:
                vec[m.group(1)] = np.array([float(t) for t in m.group(2).split()])
            except ValueError:
                pass
    return sc, vec


# ------------------------------------------------------------------ netlist
def _mos(name: str, d: str, g: str, s: str, w: float) -> str:
    nf = max(1.0, w / WF)
    return f"{name} {d} {g} {s} 0 nmos W={w:.6e} L={LMIN:.3e} nf={nf:.6g}"


def _cplx(tag: str, vec: str) -> str:
    return (f"let {tag}r = real({vec})\nlet {tag}i = imag({vec})\n"
            f"echo \"VEC {tag}r $&{tag}r\"\necho \"VEC {tag}i $&{tag}i\"")


def build(p: Dict[str, float]) -> Tuple[str, Dict[str, Dict[str, float]]]:
    lib = os.path.join(MODEL_DIR, "ptm45_bulk.lib")
    ind = {
        "g": spiral(p["ng"], p["wg"], p["dg"]),
        "s": spiral(p["ns"], p["ws"], p["ds"]),
        "d": spiral(p["nd"], p["wd"], p["dd"]),
    }
    W1 = p["W1"] * 1e-6
    W2 = p["W2"] * 1e-6
    Ib = p["Ib"] * 1e-3
    sparams = "\n".join(_cplx(f"{pre}{ij}", f"S_{ij[0]}_{ij[1]}")
                        for pre in ("b",) for ij in ("11", "21", "12", "22"))
    sparams_w = "\n".join(_cplx(f"w{ij}", f"S_{ij[0]}_{ij[1]}")
                          for ij in ("11", "21", "12", "22"))
    # stability factors in double precision inside ngspice (mu - 1 is echoed so
    # that the 6 printed significant digits resolve the margin, not the 1)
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
    net = f"""* inductively degenerated cascode LNA
.include {lib}
VDD vdd 0 {VDD}
V1 rfin 0 dc 0 ac 1 portnum 1 z0 {Z0}
V2 rfout 0 dc 0 ac 0 portnum 2 z0 {Z0}
CPI rfin 0 {CPAD}
CIN rfin a {CIN}
{spiral_netlist("g", "a", "g", ind["g"])}
IREF vdd vc {Ib / NMIR:.6e}
{_mos("MB2", "vc", "vc", "vb", W2 / NMIR)}
{_mos("MB1", "vb", "vb", "0", W1 / NMIR)}
CBYP vb 0 {CBYP}
CBYPC vc 0 {CBYP}
RBIAS vb g {RB}
{_mos("M1", "d1", "g", "sx", W1)}
CEX g sx {p["Cex"] * 1e-15:.6e}
{spiral_netlist("s", "sx", "0", ind["s"])}
{_mos("M2", "d2", "vc", "d1", W2)}
{spiral_netlist("d", "vdd", "d2", ind["d"])}
CD d2 0 {p["Cd"] * 1e-15:.6e}
COUT d2 rfout {p["Cout"] * 1e-12:.6e}
CPO rfout 0 {CPAD}
.control
set noaskquit
op
let pwr = -i(VDD)*{VDD}
echo "RES pwr $&pwr"
let id1 = @m1[id]
echo "RES id1 $&id1"
let mgc = {VDD} - v(vc) - {VCOMP}
echo "RES mgc $&mgc"
let mg1 = @m1[vds] - @m1[vdsat]
let mg2 = @m2[vds] - @m2[vdsat]
echo "RES mg1 $&mg1"
echo "RES mg2 $&mg2"
let gm1 = @m1[gm]
echo "RES gm1 $&gm1"
let vgs1 = @m1[vgs]
echo "RES vgs1 $&vgs1"
let vds1 = @m1[vds]
echo "RES vds1 $&vds1"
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


# ------------------------------------------------------------------ metrics
def _sp(vec: Dict[str, np.ndarray], pre: str, ij: str) -> np.ndarray:
    return vec[f"{pre}{ij}r"] + 1j * vec[f"{pre}{ij}i"]


def stability(s11, s21, s12, s22):
    delta = s11 * s22 - s12 * s21
    k = (1 - abs(s11) ** 2 - abs(s22) ** 2 + abs(delta) ** 2) / (2 * abs(s12 * s21) + 1e-300)
    mu = (1 - abs(s11) ** 2) / (abs(s22 - delta * np.conj(s11)) + abs(s12 * s21))
    mu2 = (1 - abs(s22) ** 2) / (abs(s11 - delta * np.conj(s22)) + abs(s12 * s21))
    return k, abs(delta), mu, mu2


def db20(x):
    return 20 * np.log10(np.maximum(np.abs(x), 1e-30))


class CascodeLNA(Problem):
    name = "lna"
    vars = [
        Var("W1", 10.0, 400.0, unit="um"),       # M1 total width
        Var("W2", 10.0, 400.0, unit="um"),       # M2 total width
        Var("Ib", 0.5, 15.0, unit="mA"),         # M1 bias current (NMIR * Iref)
        Var("Cex", 5.0, 2000.0, unit="fF"),      # extra gate-source cap
        Var("Cd", 5.0, 2000.0, unit="fF"),       # drain shunt cap
        Var("Cout", 0.1, 5.0, unit="pF"),        # series output cap
        Var("ng", 1.5, 8.0, log=False, unit="turns"),   # Lg spiral
        Var("wg", 3.0, 20.0, unit="um"),
        Var("dg", 20.0, 200.0, unit="um"),
        Var("ns", 1.0, 4.0, log=False, unit="turns"),   # Ls spiral
        Var("ws", 3.0, 20.0, unit="um"),
        Var("ds", 20.0, 200.0, unit="um"),
        Var("nd", 1.5, 8.0, log=False, unit="turns"),   # Ld spiral
        Var("wd", 3.0, 20.0, unit="um"),
        Var("dd", 20.0, 200.0, unit="um"),
    ]
    specs = [
        Spec("s11_db", "<=", -10.0, scale=10.0),
        Spec("s21_db", ">=", 20.0, scale=10.0),
        Spec("nf_db", "<=", 2.2, scale=2.0),
        Spec("s22_db", "<=", -10.0, scale=10.0),
        Spec("mu_min", ">=", 1.0, scale=0.5),
        Spec("min_margin_v", ">=", 0.05, scale=0.2),
    ]
    objective_metric = "power_mw"
    objective_sense = "min"
    objective_ref = 10.0       # 10 mW

    def __init__(self):
        # `specs` (worst case over the band) define feasibility.  The optimiser sees the lifted
        # constraints: one per band point and one per device margin.
        sp = []
        for kf in range(N_BAND):
            wq = 1.0 / N_BAND
            sp += [Spec(f"s11_db_{kf}", "<=", -10.0, scale=10.0, weight=wq),
                   Spec(f"s21_db_{kf}", ">=", 20.0, scale=10.0, weight=wq),
                   Spec(f"nf_db_{kf}", "<=", 2.2, scale=2.0, weight=wq),
                   Spec(f"s22_db_{kf}", "<=", -10.0, scale=10.0, weight=wq)]
        sp += [Spec("mu_min", ">=", 1.0, scale=0.5),
               Spec("mg1_v", ">=", 0.05, scale=0.2),
               Spec("mg2_v", ">=", 0.05, scale=0.2),
               Spec("mgc_v", ">=", 0.05, scale=0.2)]
        self.vec_specs = sp

    def simulate(self, p: Dict[str, float]) -> Optional[Dict[str, float]]:
        net, ind = build(p)
        sc, vec = run_ngspice_vec(net)
        need_sc = ["pwr", "mg1", "mg2", "mgc"]
        need_v = ["fb", "fw", "inz", "mum1", "mu2m1", "kst", "dmag"] + [f"{a}{ij}{c}" for a in "bw"
                                         for ij in ("11", "21", "12", "22") for c in "ri"]
        if any(k not in sc for k in need_sc) or any(k not in vec for k in need_v):
            return None
        if len(vec["fb"]) != N_BAND or len(vec["inz"]) != N_BAND:
            return None
        b = {ij: _sp(vec, "b", ij) for ij in ("11", "21", "12", "22")}
        w = {ij: _sp(vec, "w", ij) for ij in ("11", "21", "12", "22")}
        allv = np.concatenate([np.abs(v) for v in list(b.values()) + list(w.values())]
                              + [vec[x] for x in ("inz", "mum1", "mu2m1", "dmag")])
        if not np.all(np.isfinite(allv)):
            return None
        F = 1.0 + vec["inz"] ** 2 / (4 * KB * T0 * Z0)
        nf = 10 * np.log10(F)
        # stability factors computed by ngspice in double precision
        mu = 1.0 + vec["mum1"]
        mu2 = 1.0 + vec["mu2m1"]
        k = vec["kst"]
        dlt = vec["dmag"]
        m: Dict[str, float] = {}
        m["power_mw"] = sc["pwr"] * 1e3
        m["s11_db"] = float(np.max(db20(b["11"])))
        m["s21_db"] = float(np.min(db20(b["21"])))
        m["s22_db"] = float(np.max(db20(b["22"])))
        m["s12_db"] = float(np.max(db20(b["12"])))
        m["nf_db"] = float(np.max(nf))
        m["nf_mid_db"] = float(nf[N_BAND // 2])
        m["s21_mid_db"] = float(db20(b["21"][N_BAND // 2]))
        m["mu_min"] = float(np.min(mu))
        m["mu2_min"] = float(np.min(mu2))
        m["k_min"] = float(np.min(k))
        m["delta_max"] = float(np.max(dlt))
        m["mg1_v"] = sc["mg1"]
        m["mg2_v"] = sc["mg2"]
        m["mgc_v"] = sc["mgc"]
        m["min_margin_v"] = float(min(sc["mg1"], sc["mg2"], sc["mgc"]))
        # per-frequency values (epigraph form of the worst-case-in-band specs)
        for kf in range(N_BAND):
            m[f"s11_db_{kf}"] = float(db20(b["11"][kf]))
            m[f"s21_db_{kf}"] = float(db20(b["21"][kf]))
            m[f"s22_db_{kf}"] = float(db20(b["22"][kf]))
            m[f"nf_db_{kf}"] = float(nf[kf])
        m["id1_ma"] = sc.get("id1", np.nan) * 1e3
        m["gm1_ms"] = sc.get("gm1", np.nan) * 1e3
        m["vgs1_v"] = sc.get("vgs1", np.nan)
        for t in "gsd":
            m[f"L{t}_nh"] = ind[t]["L"] * 1e9
            m[f"Q{t}"] = spiral_q(ind[t], F0)
            m[f"dout{t}_um"] = ind[t]["dout"] * 1e6
        m["area_mm2"] = float(sum(ind[t]["dout"] ** 2 for t in "gsd") * 1e6)
        return m
