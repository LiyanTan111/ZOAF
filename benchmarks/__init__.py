"""Sizing benchmarks of the paper (transistor level, ngspice).

    Primary power-minimization suite:
        opamp           two-stage Miller op-amp                            d = 13
        lna             cascode LNA, 5-6 GHz, spiral inductors, IIP3 spec  d = 15
        cmota           current-mirror OTA                                 d = 17
        fcota           folded-cascode OTA                                 d = 18
        smc             AnalogGym SMC, grouped variables                   d = 23
        tcfc            AnalogGym TCFC, grouped variables                  d = 24
        lna2            two-stage cascode LNA, 5-6 GHz, IIP3 spec          d = 26
        dfcfc2_pd       AnalogGym DFCFC2, one W/L/M per transistor         d = 69

    Alternative-objective suite (power constrained):
        tcfc_ugbw       TCFC, maximize UGBW (power <= 100 uW)              d = 24
        lna2_area       2-stage LNA, minimize inductor area (power <= 10 mW) d = 26
        dfcfc2_pd_fom   DFCFC2-pd, maximize FoM_S (power <= 300 uW)        d = 69
"""

PRIMARY_NAMES = ["opamp", "lna", "cmota", "fcota", "smc", "tcfc", "lna2", "dfcfc2_pd"]
ALT_OBJ_NAMES = ["tcfc_ugbw", "lna2_area", "dfcfc2_pd_fom"]
NAMES = PRIMARY_NAMES + ALT_OBJ_NAMES


def get_problem(name: str):
    if name == "opamp":
        from .opamp import TwoStageOpAmp
        return TwoStageOpAmp()
    if name == "lna":
        from .lna_ip3 import CascodeLNAIP3
        return CascodeLNAIP3()
    if name == "cmota":
        from .cmota import CurrentMirrorOTA
        return CurrentMirrorOTA()
    if name == "fcota":
        from .fcota import FoldedCascodeOTA
        return FoldedCascodeOTA()
    if name == "lna2":
        from .lna_ip3 import TwoStageLNAIP3
        return TwoStageLNAIP3()
    if name in ("smc", "tcfc", "dfcfc2_pd"):
        from .aglib import AnalogGymAmp
        circuit = {"smc": "Fan_SMC_Pin_3", "tcfc": "Peng_TCFC_Pin_3", "dfcfc2_pd": "Leung_DFCFC2_Pin_3"}
        return AnalogGymAmp(circuit[name], "perdev" if name.endswith("_pd") else "grouped")
    if name == "tcfc_ugbw":
        from .alt_obj import TCFCMaxUGBW
        return TCFCMaxUGBW()
    if name == "lna2_area":
        from .alt_obj import TwoStageLNAMinArea
        return TwoStageLNAMinArea()
    if name == "dfcfc2_pd_fom":
        from .alt_obj import DFCFC2PerDevMaxFoM
        return DFCFC2PerDevMaxFoM()
    raise KeyError(f"unknown benchmark {name!r}; choose from {NAMES}")
