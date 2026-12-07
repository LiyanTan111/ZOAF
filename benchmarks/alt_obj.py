"""Alternative design-objective benchmarks (Table V of the paper).

Three circuits from the main suite with identical netlists, variable bounds,
and original specifications, optimizing non-power objectives under a DC power
constraint:

    tcfc_ugbw      TCFC (d = 24, sky130)         maximize UGBW (MHz), power <= 100 uW
    lna2_area      2-stage LNA (d = 26, 45 nm)   minimize inductor area (mm^2), power <= 10 mW
    dfcfc2_pd_fom  DFCFC2-pd (d = 69, sky130)    maximize FoM_S = UGBW*CL/P, power <= 300 uW
"""
from __future__ import annotations

from typing import Dict, Optional

from .aglib import CL, AnalogGymAmp
from .base import Spec
from .lna_ip3 import TwoStageLNAIP3


class TCFCMaxUGBW(AnalogGymAmp):
    """24-variable sky130 TCFC amplifier: maximize UGBW subject to power <= 100 uW."""

    objective_metric = "inv_ugbw"
    objective_ref = 10.0

    def __init__(self):
        super().__init__(circuit="Peng_TCFC_Pin_3", mode="grouped")
        self.name = "tcfc_ugbw"
        pwr_spec = Spec("power_uw", "<=", 100.0, log=True)
        self.specs = list(self.specs) + [pwr_spec]
        self.vec_specs = list(self.vec_specs) + [pwr_spec]

    def simulate(self, p: Dict[str, float]) -> Optional[Dict[str, float]]:
        m = super().simulate(p)
        if m is None:
            return None
        ugbw = m.get("ugbw_mhz", 0.0)
        m["inv_ugbw"] = float(10.0 / max(ugbw, 0.05))
        return m


class TwoStageLNAMinArea(TwoStageLNAIP3):
    """26-variable 45 nm two-stage LNA: minimize total spiral inductor area, power <= 10 mW."""

    objective_metric = "area_mm2"
    objective_ref = 0.25

    def __init__(self):
        super().__init__()
        self.name = "lna2_area"
        pwr_spec = Spec("power_mw", "<=", 10.0, log=True)
        self.specs = list(self.specs) + [pwr_spec]
        self.vec_specs = list(self.vec_specs) + [pwr_spec]

    def simulate(self, p: Dict[str, float]) -> Optional[Dict[str, float]]:
        m = super().simulate(p)
        if m is None:
            return None
        _, ind = self._build(p)
        m["area_mm2"] = float(sum(ind[t]["dout"] ** 2 for t in ind) * 1e6)
        return m


class DFCFC2PerDevMaxFoM(AnalogGymAmp):
    """69-variable sky130 DFCFC2-pd amplifier: maximize FoM_S = UGBW*CL/P, power <= 300 uW."""

    objective_metric = "inv_fom_s"
    objective_ref = 5.0

    def __init__(self):
        super().__init__(circuit="Leung_DFCFC2_Pin_3", mode="perdev")
        self.name = "dfcfc2_pd_fom"
        pwr_spec = Spec("power_uw", "<=", 300.0, log=True)
        self.specs = list(self.specs) + [pwr_spec]
        self.vec_specs = list(self.vec_specs) + [pwr_spec]

    def simulate(self, p: Dict[str, float]) -> Optional[Dict[str, float]]:
        m = super().simulate(p)
        if m is None:
            return None
        ugbw = m.get("ugbw_mhz", 0.0)
        pwr_uw = m.get("power_uw", 0.0)
        if ugbw > 0.0 and pwr_uw > 0.0:
            fom_s = (ugbw * (CL * 1e12)) / (pwr_uw * 1e-3)
        else:
            fom_s = 0.0
        m["fom_s"] = float(fom_s)
        m["inv_fom_s"] = float(5000.0 / max(fom_s, 50.0))
        return m
