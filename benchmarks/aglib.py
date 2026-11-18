"""AnalogGym amplifiers on SkyWater SKY130 (tt, 27 C), simulated with ngspice-44.

Topologies, device groupings and variable ranges are taken unchanged from
AnalogGym (Li et al., ICCAD 2024; github.com/CODA-Team/AnalogGym, BSD-3):
netlists in  AnalogGym/Amplifier/spice_netlist/<name>, variable bounds from
RGNN_RL/ckt_graphs.py (W in [0.5, 10] um, L in [0.5, 5] um, M in [1, 50],
bias current in [1, 30] uA), spec targets from the same file (PM >= 60 deg,
DC gain >= 130 dB, GBW >= 1.2 MHz, CMRR/PSRR >= 80 dB, CL = 100 pF, VDD = 1.8 V,
VCM = 0.25*VDD).

Two parameterisations of the *same* circuit and specs:
  grouped  : AnalogGym's own variables (one W/L/M per device group);
  perdev   : every transistor gets its own W/L/M, except devices that must match
             (differential-pair halves and the two sides of symmetric loads /
             cascodes), which share one set -- the protocol of tSS-BO (DATE'24).
             The grouped design space is a subset of the perdev space.

Testbench (one DUT instance in unity-gain follower; 1 OP + 4 AC sweeps, ~0.7 s/call):
  OP   : power from the DUT supply, systematic offset v(out)-VCM, per-device
         saturation margins |vds|-|vdsat| (reported, not constrained by default).
  AC 1 : loop gain by series voltage injection at the inverting (gate) input,
         T = -v(out)/v(inn) (Middlebrook; exact here since the injection point
         drives a MOS gate), 1 uHz..1 GHz; a0 and phase reference at 1 uHz
         (|phase| <= 30 deg required); UGBW = first 0-dB crossing; PM = smallest
         margin over up to three 0-dB crossings (see simulate()).
  AC 2-4: AnalogGym's closed-loop definitions: CM signal on both inputs,
         ac on VDD, ac on GND; CMRR/PSRR+/PSRR- = -(gain to output in dB).
"""
from __future__ import annotations

import os
import re
import tempfile
from typing import Dict, List, Optional, Tuple

import numpy as np

from .base import MODEL_DIR, NGSPICE, Problem, Spec, Var, run_ngspice

# AnalogGym checkout (netlists + variable files), the sky130 PDK unzipped from AnalogGym/PDK,
# and ngspice >= 44 (AnalogGym warns that older versions are inaccurate for sky130)
AG_DIR = os.environ.get("ANALOGGYM_DIR", "AnalogGym/AnalogGym/Amplifier")
SKY130_DIR = os.environ.get("SKY130_DIR", "AnalogGym/PDK/sky130_pdk")
NGSPICE44 = os.environ.get("NGSPICE44", NGSPICE)
SKY_LIB = os.path.join(tempfile.gettempdir(), f"zoaf_sky130_tt_{os.getpid()}.spice")


def _write_sky_lib():
    if not os.path.exists(SKY_LIB):
        tpl = open(os.path.join(MODEL_DIR, "sky130_tt_core.spice.in")).read()
        tmp = f"{SKY_LIB}.{os.getpid()}"
        with open(tmp, "w") as fh:
            fh.write(tpl.replace("{PDK}", os.path.abspath(SKY130_DIR)))
        os.replace(tmp, SKY_LIB)

VDD = 1.8
VCM = 0.25 * VDD
CL = 100e-12

# matched pairs for the per-device parameterisation (first name is the representative)
PAIRS: Dict[str, List[Tuple[str, str]]] = {
    "Leung_DFCFC2_Pin_3": [("xm9", "xm8"), ("xm6", "xm5"), ("xm17", "xm16"), ("xm21", "xm20")],
}

_FET_RE = re.compile(
    r"^(x\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+(\S+)\s+sky130_fd_pr__([np])fet_01v8\s+"
    r"l='([^']*)'\s+w='([^']*)'\s+m='([^']*)'", re.I)
_PAS_RE = re.compile(r"^([CRI]\S*)\s+(\S+)\s+(\S+)\s+'([^']*)'", re.I)


def _split_factor(expr: str) -> Tuple[str, float]:
    """'MOSFET_..*4' or '4*MOSFET_..' or 'MOSFET_..' -> (param, factor)."""
    parts = expr.split("*")
    if len(parts) == 1:
        return parts[0].strip(), 1.0
    a, b = parts[0].strip(), parts[1].strip()
    if re.match(r"^[0-9.eE+-]+$", a):
        return b, float(a)
    return a, float(b)


def parse(circuit: str):
    txt = open(os.path.join(AG_DIR, "spice_netlist", circuit)).read()
    sub, pins, fets, pas = None, None, [], []
    for line in txt.splitlines():
        s = line.strip()
        if not s or s.startswith("*"):
            continue
        if s.lower().startswith(".subckt"):
            tok = s.split()
            sub, pins = tok[1], tok[2:]
            continue
        m = _FET_RE.match(s)
        if m:
            name, d, g, src, b, typ, l, w, mm = m.groups()
            lp, _ = _split_factor(l)
            wp, wf = _split_factor(w)
            mp, mf = _split_factor(mm)
            group = re.sub(r"_L_", "_", lp)        # MOSFET_0_8_BIASCM_PMOS
            fets.append(dict(name=name.lower(), d=d, g=g, s=src, b=b, typ=typ, group=group,
                             wf=wf, mf=mf))
            continue
        m = _PAS_RE.match(s)
        if m:
            name, n1, n2, par = m.groups()
            pas.append(dict(name=name, n1=n1, n2=n2, par=par, kind=name[0].upper()))
    if sub is None or not fets:
        raise ValueError(f"could not parse AnalogGym netlist {circuit}")
    return sub, pins, fets, pas


def _short(group: str) -> str:
    # MOSFET_0_8_BIASCM_PMOS -> BIASCM_PMOS_0_8
    m = re.match(r"MOSFET_(\d+)_(\d+)_(.+)", group)
    return f"{m.group(3)}_{m.group(1)}_{m.group(2)}" if m else group


class AnalogGymAmp(Problem):
    objective_metric = "power_uw"
    objective_sense = "min"
    objective_ref = 300.0          # AnalogGym power target 0.3 mW

    def __init__(self, circuit: str, mode: str = "grouped", gain_db: float = 130.0,
                 vos_mv: float = 0.06, pm_min: float = 60.0, rej_db: float = 80.0):
        self.circuit, self.mode = circuit, mode
        self.sub, self.pins, self.fets, self.pas = parse(circuit)
        tag = circuit.split("_")[1].lower()
        self.name = tag + ("_pd" if mode == "perdev" else "")
        # ---- entities (each owns one W/L/M triple)
        if mode == "grouped":
            ent_of = {f["name"]: _short(f["group"]) for f in self.fets}
        elif mode == "perdev":
            rep = {}
            for a, b in PAIRS.get(circuit, []):
                rep[b] = a
            ent_of = {f["name"]: rep.get(f["name"], f["name"]) for f in self.fets}
        else:
            raise ValueError(mode)
        self.ent_of = ent_of
        ents = []
        for f in self.fets:
            e = ent_of[f["name"]]
            if e not in ents:
                ents.append(e)
        vs: List[Var] = []
        for e in ents:
            vs += [Var(f"W_{e}", 0.5, 10.0), Var(f"L_{e}", 0.5, 5.0), Var(f"M_{e}", 1.0, 50.0)]
        for p in self.pas:
            if p["kind"] == "C":
                vs.append(Var(p["par"], 0.1, 20.0, unit="pF"))
            elif p["kind"] == "R":
                vs.append(Var(p["par"], 0.5, 100.0, unit="kOhm"))
            elif p["kind"] == "I":
                vs.append(Var(p["par"], 1.0, 30.0, unit="uA"))
        # de-duplicate (a passive parameter may be used twice)
        seen, self.vars = set(), []
        for v in vs:
            if v.name not in seen:
                seen.add(v.name)
                self.vars.append(v)
        self.devices = [f["name"] for f in self.fets]
        self.specs = [
            Spec("gain_db", ">=", gain_db, scale=20.0),
            Spec("ugbw_mhz", ">=", 1.2, log=True),
            Spec("pm_deg", ">=", pm_min, scale=60.0),
            Spec("cmrr_db", ">=", rej_db, scale=20.0),
            Spec("psrrp_db", ">=", rej_db, scale=20.0),
            Spec("psrrn_db", ">=", rej_db, scale=20.0),
            Spec("vos_abs_mv", "<=", vos_mv, scale=1.0),
            Spec("sr_vus", ">=", 0.6, log=True),          # AnalogGym sr_target
            Spec("settle_us", "<=", 1.0, log=True, cap=4.0),  # AnalogGym settlingTime_target; cap 4
            # decades > max penalty (5 us * 1.8 V / 3 mV = 3000 us), so oscillating designs are never clipped
        ]
        # |vos| <= t is lifted into the two smooth one-sided constraints -t <= vos <= t
        self.vec_specs = [s for s in self.specs if s.metric != "vos_abs_mv"] + \
            [Spec("vos_mv", "<=", vos_mv, scale=1.0), Spec("vos_mv", ">=", -vos_mv, scale=1.0)]
        nd = len(self.devices)
        self._nd = nd

    # ------------------------------------------------------------------ netlist
    def subckt(self, p: Dict[str, float]) -> str:
        lines = [f".subckt {self.sub} " + " ".join(self.pins)]
        for f in self.fets:
            e = self.ent_of[f["name"]]
            W, L, M = p[f"W_{e}"], p[f"L_{e}"], p[f"M_{e}"]
            lines.append(f"{f['name']} {f['d']} {f['g']} {f['s']} {f['b']} sky130_fd_pr__{f['typ']}fet_01v8 "
                         f"l={L:.6g} w={W * f['wf']:.6g} m={M * f['mf']:.6g}")
        for q in self.pas:
            v = p[q["par"]]
            if q["kind"] == "C":
                lines.append(f"{q['name']} {q['n1']} {q['n2']} {v * 1e-12:.6g}")
            elif q["kind"] == "R":
                lines.append(f"{q['name']} {q['n1']} {q['n2']} {v * 1e3:.6g}")
            else:
                lines.append(f"{q['name']} {q['n1']} {q['n2']} {v * 1e-6:.6g}")
        lines.append(".ends")
        return "\n".join(lines)

    def netlist(self, p: Dict[str, float]) -> str:
        margins = "\n".join(
            f"let mg_{d} = abs(@m.xop1.{d}.msky130_fd_pr__{f['typ']}fet_01v8[vds])"
            f" - abs(@m.xop1.{d}.msky130_fd_pr__{f['typ']}fet_01v8[vdsat])\n"
            f"echo \"RES mg_{d} $&mg_{d}\""
            for d, f in zip(self.devices, self.fets))
        return f"""* AnalogGym {self.circuit} ({self.mode})
.param mc_mm_switch=0
.param mc_pr_switch=0
.include {SKY_LIB}
{self.subckt(p)}
VDD1 vdd1 0 {VDD} ac 0
VSS1 vss1 0 0 ac 0
VCM cm 0 DC {VCM} AC 0 PULSE(0.3 0.5 1u 1n 1n 5u 100u)
* unity-gain follower; loop broken for AC by a series voltage injection at the
* (high-impedance, gate) inverting input: v(inn) = v(out) + v_inj
Vinj inn out dc 0 ac 1
Xop1 vss1 vdd1 inn cm out {self.sub}
CL1 out 0 {CL}
.control
set noaskquit
op
let pwr = -i(VDD1)*{VDD}
echo "RES pwr $&pwr"
let vos = v(out)-v(cm)
echo "RES vos $&vos"
{margins}
ac dec 20 1e-6 1G
let lg = -v(out)/v(inn)
let mag = db(lg)
let ph = 180/PI*cph(lg)
meas ac a0 find mag at=1e-6
meas ac ph0 find ph at=1e-6
meas ac ugbw when mag=0 cross=1
meas ac phu find ph when mag=0 cross=1
meas ac ugbw2 when mag=0 cross=2
meas ac phu2 find ph when mag=0 cross=2
meas ac ugbw3 when mag=0 cross=3
meas ac phu3 find ph when mag=0 cross=3
meas ac ugbw4 when mag=0 cross=4
echo "RES a0 $&a0"
echo "RES ph0 $&ph0"
echo "RES ugbw $&ugbw"
echo "RES phu $&phu"
echo "RES ugbw2 $&ugbw2"
echo "RES phu2 $&phu2"
echo "RES ugbw3 $&ugbw3"
echo "RES phu3 $&phu3"
echo "RES ugbw4 $&ugbw4"
* AnalogGym closed-loop definitions: CM (same ac on both inputs), PSRR+, PSRR-
alter @VCM[acmag] = 1
ac dec 1 1e-6 1e-5
meas ac acm find vdb(out) at=1e-6
echo "RES acm $&acm"
alter @VCM[acmag] = 0
alter @Vinj[acmag] = 0
alter @VDD1[acmag] = 1
ac dec 1 1e-6 1e-5
meas ac avdd find vdb(out) at=1e-6
echo "RES avdd $&avdd"
alter @VDD1[acmag] = 0
alter @VSS1[acmag] = 1
ac dec 1 1e-6 1e-5
meas ac avss find vdb(out) at=1e-6
echo "RES avss $&avss"
* AnalogGym transient: follower, 0.3 -> 0.5 V step at 1 us, back at 6 us (TB_Amplifier_Tran)
tran 5n 11u
meas tran tmr when v(out)=0.4 rise=1 from=1u to=6u
meas tran tmf when v(out)=0.4 fall=1 from=6u to=11u
meas tran lr1 when v(out)=0.505 cross=LAST from=1u to=6u
meas tran lr2 when v(out)=0.495 cross=LAST from=1u to=6u
meas tran lf1 when v(out)=0.303 cross=LAST from=6u to=11u
meas tran lf2 when v(out)=0.297 cross=LAST from=6u to=11u
meas tran ver find v(out) at=5.99u
meas tran vef find v(out) at=10.99u
meas tran mxr max v(out) from=5u to=6u
meas tran mnr min v(out) from=5u to=6u
meas tran mxf max v(out) from=10u to=11u
meas tran mnf min v(out) from=10u to=11u
meas tran vr5 find v(out) at=5u
meas tran vf10 find v(out) at=10u
meas tran xr max v(out) from=1u to=6u
meas tran nf min v(out) from=6u to=11u
echo "RES vr5 $&vr5"
echo "RES vf10 $&vf10"
echo "RES xr $&xr"
echo "RES nf $&nf"
echo "RES tmr $&tmr"
echo "RES tmf $&tmf"
echo "RES lr1 $&lr1"
echo "RES lr2 $&lr2"
echo "RES lf1 $&lf1"
echo "RES lf2 $&lf2"
echo "RES ver $&ver"
echo "RES vef $&vef"
echo "RES mxr $&mxr"
echo "RES mnr $&mnr"
echo "RES mxf $&mxf"
echo "RES mnf $&mnf"
.endc
.end
"""

    def simulate(self, p: Dict[str, float]) -> Optional[Dict[str, float]]:
        _write_sky_lib()
        r = run_ngspice(self.netlist(p), timeout=60.0, ngspice=NGSPICE44)
        if "pwr" not in r or "a0" not in r:
            return None
        m: Dict[str, float] = {"power_uw": r["pwr"] * 1e6}
        ph0 = r.get("ph0", np.nan)
        valid_dc = np.isfinite(ph0) and abs(ph0) <= 30.0
        m["valid_loop"] = 1.0 if valid_dc else 0.0
        a0 = r["a0"]
        m["gain_db"] = a0 if valid_dc else min(a0, 0.0)
        # Phase margin.  With D = phase(T(f_c)) - phase(T(0)) the continuous (unwrapped)
        # phase change from DC to a 0-dB crossing f_c, the margin to the -1 point is
        # 180 - |D|: net lag (D < 0) gives the usual 180 + D, net lead (D > 0; LHP
        # feed-forward zeros) gives the distance to +180 deg; |D| > 180 gives a negative
        # (unstable) margin.  Continuous in the design; with several crossings the
        # smallest margin is used (conservative).  Invalid (PM := 0) only when the loop
        # measurement itself is meaningless: bad DC phase reference, a0 <= 0, no
        # crossing, or > 3 crossings.  (Open-loop RHP poles are not detected by any
        # phase-margin rule; final designs are re-checked by a closed-loop transient.)
        pm = np.nan
        if valid_dc and "ugbw" in r and "phu" in r and a0 > 0 and "ugbw4" not in r:
            pm = min(180.0 - abs(r[k] - ph0) for k in ("phu", "phu2", "phu3") if k in r)
        m["n_cross"] = float(sum(k in r for k in ("ugbw", "ugbw2", "ugbw3", "ugbw4")))
        if np.isfinite(pm):
            m["ugbw_mhz"], m["pm_deg"] = r["ugbw"] / 1e6, max(pm, -180.0)
        else:
            m["ugbw_mhz"] = r["ugbw"] / 1e6 if (valid_dc and "ugbw" in r) else 0.0
            m["pm_deg"] = 0.0
        # closed-loop gains from CM / VDD / GND to the output are 1/CMRR, 1/PSRR (AnalogGym)
        for k, src in (("cmrr_db", "acm"), ("psrrp_db", "avdd"), ("psrrn_db", "avss")):
            m[k] = -r[src] if (valid_dc and src in r) else 0.0
        # ---- AnalogGym transient specs: slew rate (mean of rise/fall, 0.1 V / time to the
        # 0.4 V midpoint) and settling time (max of rise/fall, +-1 % band).  A design that
        # has not settled by the end of a 5 us half-period (incl. any oscillation) gets the
        # penalty  settle = 5 us * max(|end error|, ripple) / band  (continuous at
        # err = band, never clipped -- near a Hopf boundary the limit-cycle amplitude shrinks
        # continuously, so this points towards stability).
        # If the midpoint is never reached, extrapolate linearly from the largest
        # excursion towards it within the 5 us half-period (SR = excursion / 5 us; equals
        # 0.1 V / 5 us when the midpoint is reached exactly at the end -> continuous).
        def _sr(tm, t0, exc):
            if tm in r and r[tm] > t0:
                return 0.1 / ((r[tm] - t0) * 1e6)
            return max(exc, 1e-6) / 5.0
        m["sr_vus"] = 0.5 * (_sr("tmr", 1e-6, r.get("xr", 0.3) - 0.3) +
                             _sr("tmf", 6e-6, 0.5 - r.get("nf", 0.5)))
        def _settle(l1, l2, t0, ve, mx, mn, target):
            band = 0.01 * target
            if ve not in r or mx not in r or mn not in r:
                return 50.0
            err = max(abs(r[ve] - target), r[mx] - r[mn])
            if err > band:
                return 5.0 * err / band
            last = max([r[k] for k in (l1, l2) if k in r] or [t0])
            return max(last - t0, 0.0) * 1e6
        m["settle_us"] = max(_settle("lr1", "lr2", 1e-6, "ver", "mxr", "mnr", 0.5),
                             _settle("lf1", "lf2", 6e-6, "vef", "mxf", "mnf", 0.3))
        # Sustained closed-loop oscillation.  Ripple in the last 1 us of each half-period
        # beyond what a monotonic creep explains, larger than the (smaller) 1 % band.  The
        # loop-gain PM is meaningless for such a loop (open-loop RHP poles from the inner
        # loops make the AC reading look healthy, e.g. 145 deg), so PM is penalised.
        def _ripple(mx, mn, ve, v0):
            if not all(k in r for k in (mx, mn, ve, v0)):
                return 0.0
            return (r[mx] - r[mn]) - abs(r[ve] - r[v0])
        # The penalty is continuous (a step would flip under finite-difference probes):
        # PM is reduced linearly in the ripple excess rx: no change for rx <= 3 mV, -240 deg
        # (i.e. at the cap) for rx >= 33 mV.
        rx = max(_ripple("mxr", "mnr", "ver", "vr5"), _ripple("mxf", "mnf", "vef", "vf10"))
        m["osc"] = 1.0 if rx > 0.003 else 0.0
        m["ripple_mv"] = rx * 1e3
        m["pm_ac_deg"] = m["pm_deg"]
        m["pm_deg"] = max(-180.0, m["pm_deg"] - 240.0 * min(1.0, max(0.0, (rx - 0.003) / 0.030)))
        vos = r.get("vos", np.nan) * 1e3
        m["vos_mv"] = vos
        m["vos_abs_mv"] = abs(vos)
        margins = [r.get(f"mg_{d}", -1.0) for d in self.devices]
        m["min_margin_v"] = float(min(margins))
        for d_, mg in zip(self.devices, margins):
            m[f"mg_{d_}"] = float(mg)
        return m
