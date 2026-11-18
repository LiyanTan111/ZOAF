"""The eight sizing benchmarks of the paper (transistor level, ngspice).

    45 nm PTM (BSIM4), models/ptm45_bulk.lib
        opamp       two-stage Miller op-amp                            d = 13
        lna         cascode LNA, 5-6 GHz, spiral inductors, IIP3 spec  d = 15
        cmota       current-mirror OTA                                 d = 17
        fcota       folded-cascode OTA                                 d = 18
        lna2        two-stage cascode LNA, 5-6 GHz, IIP3 spec          d = 26
    SkyWater sky130, three-stage amplifiers from AnalogGym
        smc         SMC, AnalogGym's grouped variables                 d = 23
        tcfc        TCFC, AnalogGym's grouped variables                d = 24
        dfcfc2_pd   DFCFC2, one W/L/M per transistor                   d = 69
"""

NAMES = ["opamp", "lna", "cmota", "fcota", "smc", "tcfc", "lna2", "dfcfc2_pd"]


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
    raise KeyError(f"unknown benchmark {name!r}; choose from {NAMES}")
