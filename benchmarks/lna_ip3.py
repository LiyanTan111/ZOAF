"""LNA benchmarks with a linearity spec (input-referred third-order intercept, IIP3).

Same circuits, variables and specs as `lna.py` / `lna2.py`, plus IIP3 >= target.

IIP3 is measured by a two-tone transient in a second ngspice run:
  * the S-parameter port sources are replaced by a 50-Ohm source carrying two equal tones at
    f1 = 5.4 GHz and f2 = 5.5 GHz (inside the 5-6 GHz band, spacing 100 MHz) and a 50-Ohm load;
  * available power per tone Pin = target - 25 dB (small-signal regime: IM3 grows 3 dB / dB);
  * after one 10 ns period of settling, one exact 10 ns period (common period of all tones and
    of the IM3 products 2f1-f2 = 5.3 GHz, 2f2-f1 = 5.6 GHz) is sampled on a uniform 2 ps grid and
    the four output amplitudes are read by DFT;
  * IIP3 = Pin + (P_fund - P_IM3) / 2   (output powers averaged over the two tones / products).
Failed or non-convergent transients give IIP3 = NaN (spec counted as violated).
"""
from __future__ import annotations

import os
import re
import subprocess
import tempfile
from typing import Dict, Optional

import numpy as np

from .base import Spec
from .lna import NGSPICE, CascodeLNA, build as build1
from .lna2 import TwoStageLNA, build as build2

F1, F2, FB = 5.4e9, 5.5e9, 100e6
TSTEP = 2e-12


def two_tone(net: str, pin_dbm: float, timeout: float = 60.0) -> Dict[str, float]:
    head = net.split(".control")[0]
    a = np.sqrt(8 * 50.0 * 1e-3 * 10 ** (pin_dbm / 10))          # EMF amplitude per tone
    head = re.sub(r"^V1 .*$", f"VS1 tts ttm 0 sin(0 {a:.6e} {F1:.6e})\n"
                              f"VS2 ttm 0 0 sin(0 {a:.6e} {F2:.6e})\nRS tts rfin 50", head, flags=re.M)
    head = re.sub(r"^V2 .*$", "RL rfout 0 50", head, flags=re.M)
    T = 1.0 / FB
    fd, out = tempfile.mkstemp(suffix=".txt")
    os.close(fd)
    net2 = head + f""".control
set noaskquit
tran {TSTEP:.3e} {2 * T:.6e} {T:.6e} {TSTEP:.3e}
linearize v(rfout)
wrdata {out} v(rfout)
.endc
.end
"""
    with tempfile.NamedTemporaryFile("w", suffix=".cir", delete=False) as fh:
        fh.write(net2)
        path = fh.name
    nan = dict(iip3_dbm=np.nan, g2t_db=np.nan)
    try:
        subprocess.run([NGSPICE, "-b", path], capture_output=True, text=True, timeout=timeout)
        d = np.loadtxt(out, ndmin=2)
    except Exception:
        return nan
    finally:
        for f in (path, out):
            try:
                os.unlink(f)
            except OSError:
                pass
    if d.shape[0] < 100 or d.shape[1] < 2:
        return nan
    t, v = d[:-1, 0], d[:-1, 1]                                   # one full period
    if not np.all(np.isfinite(v)):
        return nan
    def pdbm(f):
        amp = 2 * abs(np.mean(v * np.exp(-2j * np.pi * f * t)))
        return 10 * np.log10(max(amp, 1e-30) ** 2 / (2 * 50.0) / 1e-3)
    pf = 0.5 * (pdbm(F1) + pdbm(F2))
    pi = 0.5 * (pdbm(2 * F1 - F2) + pdbm(2 * F2 - F1))
    return dict(iip3_dbm=float(pin_dbm + (pf - pi) / 2), g2t_db=float(pf - pin_dbm))


class _IP3:
    ip3_min = -10.0

    def _add_spec(self):
        s = Spec("iip3_dbm", ">=", self.ip3_min, scale=10.0)
        self.specs = list(type(self).specs) + [s]
        self.vec_specs = list(self.vec_specs) + [s]

    def simulate(self, p: Dict[str, float]) -> Optional[Dict[str, float]]:
        m = super().simulate(p)
        if m is None:
            return None
        net, _ = self._build(p)
        m.update(two_tone(net, self.ip3_min - 25.0))
        return m


class CascodeLNAIP3(_IP3, CascodeLNA):
    name = "lna"
    ip3_min = -10.0
    _build = staticmethod(build1)

    def __init__(self):
        CascodeLNA.__init__(self)
        self._add_spec()


class TwoStageLNAIP3(_IP3, TwoStageLNA):
    name = "lna2"
    ip3_min = -25.0
    _build = staticmethod(build2)

    def __init__(self):
        TwoStageLNA.__init__(self)
        self._add_spec()
