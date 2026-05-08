#!/usr/bin/env python3
"""
Simulation of a multi-stage active amplifier with 10 optimizable parameters.

Circuit topology:
- Input buffer stage (op-amp 1) with gain control
- Main amplifier stage (op-amp 2) with gain and frequency compensation
- Output stage (op-amp 3) with impedance matching

Parameters: [R1, R2, R3, R4, R5, R6, R7, R8, C1, C2]
  R1, R2: Stage 1 gain control (Gain1 = 1 + R2/R1)
  R3, R4: Stage 2 gain control (Gain2 = 1 + R4/R3)
  R5, R6: Stage 3 gain control (Gain3 = 1 + R6/R5)
  R7:     Inter-stage coupling resistor (kΩ)
  R8:     Output load resistor (kΩ)
  C1, C2: Frequency compensation capacitors (nF)
"""

import numpy as np
import logging
logging.getLogger('PySpice.Spice.NgSpice.Shared.NgSpiceShared').setLevel(logging.ERROR)
from PySpice.Spice.Netlist import Circuit
from PySpice.Unit import *

GAIN_A = 1e5  # Open-loop gain for ideal VCVS op-amp model

# Parameter bounds for optimization (SI units: kΩ for R, nF for C)
param_bounds = [
    (0.1, 50.0),   # R1 kΩ
    (0.5, 200.0),  # R2 kΩ
    (0.1, 50.0),   # R3 kΩ
    (0.5, 200.0),  # R4 kΩ
    (0.1, 50.0),   # R5 kΩ
    (0.5, 200.0),  # R6 kΩ
    (0.1, 50.0),   # R7 kΩ  coupling
    (1.0, 100.0),  # R8 kΩ  load
    (0.1, 100.0),  # C1 nF
    (0.1, 100.0),  # C2 nF
]

default_params = [1.0, 5.0, 1.0, 10.0, 2.0, 4.0, 5.0, 10.0, 10.0, 5.0]


# ============================================================================
# Core helpers (shared by all objective functions)
# ============================================================================

def _build_circuit(params):
    """Build the 3-stage amplifier circuit from a 10-element parameter list."""
    assert len(params) == 10, "Expected 10 parameters"
    R1, R2, R3, R4, R5, R6, R7, R8, C1, C2 = params

    c = Circuit('Multi-Stage Amplifier')
    c.V('input', 'vin', c.gnd, 'DC 0V AC 1V')
    c.R('input_couple', 'vin', 'stage1_in', 1 @ u_Ohm)

    # Stage 1: Gain = 1 + R2/R1
    c.VCVS('opamp1', 'stage1_out', c.gnd, 'stage1_in', 'stage1_neg', GAIN_A)
    c.R('R2', 'stage1_out', 'stage1_neg', R2 @ u_kOhm)
    c.R('R1', 'stage1_neg', c.gnd, R1 @ u_kOhm)
    c.C('C1', 'stage1_out', 'stage1_neg', C1 @ u_nF)
    c.R('couple12', 'stage1_out', 'stage2_in', R7 @ u_kOhm)

    # Stage 2: Gain = 1 + R4/R3
    c.VCVS('opamp2', 'stage2_out', c.gnd, 'stage2_in', 'stage2_neg', GAIN_A)
    c.R('R4', 'stage2_out', 'stage2_neg', R4 @ u_kOhm)
    c.R('R3', 'stage2_neg', c.gnd, R3 @ u_kOhm)
    c.C('C2', 'stage2_out', 'stage2_neg', C2 @ u_nF)
    c.R('couple23', 'stage2_out', 'stage3_in', 100 @ u_Ohm)

    # Stage 3: Gain = 1 + R6/R5
    c.VCVS('opamp3', 'out', c.gnd, 'stage3_in', 'stage3_neg', GAIN_A)
    c.R('R6', 'out', 'stage3_neg', R6 @ u_kOhm)
    c.R('R5', 'stage3_neg', c.gnd, R5 @ u_kOhm)
    c.R('R8_load', 'out', c.gnd, R8 @ u_kOhm)

    return c


def _run_ac(params, f_start=1, f_stop=1e6, n_pts=200):
    """
    Run AC analysis and return (freq, gain_db, phase_deg).
    Returns (None, None, None) on failure.
    """
    try:
        circuit = _build_circuit(params)
        sim = circuit.simulator(temperature=25, nominal_temperature=25)
        ac = sim.ac(
            start_frequency=f_start @ u_Hz,
            stop_frequency=f_stop @ u_Hz,
            number_of_points=n_pts,
            variation='dec',
        )
        freq = np.array(ac.frequency, dtype=float)
        vout = np.array(ac.out.as_ndarray(), dtype=complex)
        gain_db = 20 * np.log10(np.maximum(np.abs(vout), 1e-15))
        phase_deg = np.degrees(np.unwrap(np.angle(vout)))
        return freq, gain_db, phase_deg
    except Exception as e:
        logging.getLogger(__name__).debug("AC sim failed: %s", e)
        return None, None, None


# ============================================================================
# Objective functions
# ============================================================================

def simulate_multi_stage_amplifier_gain(params):
    """Maximize DC gain (linear, not dB)."""
    freq, gain_db, _ = _run_ac(params, f_start=1, f_stop=1e4, n_pts=50)
    if freq is None:
        return -1e12
    return float(10 ** (gain_db[0] / 20))


def simulate_multi_stage_bandwidth(params):
    """Maximize -3 dB bandwidth (Hz)."""
    freq, gain_db, _ = _run_ac(params, f_start=1, f_stop=1e7, n_pts=200)
    if freq is None:
        return -1e12

    dc_gain_db = gain_db[0]
    target = dc_gain_db - 3.0
    logf = np.log10(freq + 1e-30)

    for i in range(1, len(gain_db)):
        if gain_db[i] < target:
            x1, x2 = logf[i - 1], logf[i]
            g1, g2 = gain_db[i - 1], gain_db[i]
            log_bw = x1 + (target - g1) * (x2 - x1) / (g2 - g1 + 1e-30)
            return float(10 ** log_bw)

    return float(freq[-1])  # beyond sweep range


def simulate_multi_stage_gbp(params):
    """Maximize Gain-Bandwidth Product."""
    freq, gain_db, _ = _run_ac(params, f_start=1, f_stop=1e7, n_pts=200)
    if freq is None:
        return -1e12

    dc_gain_lin = float(10 ** (gain_db[0] / 20))
    target = gain_db[0] - 3.0
    logf = np.log10(freq + 1e-30)

    bw = float(freq[-1])
    for i in range(1, len(gain_db)):
        if gain_db[i] < target:
            x1, x2 = logf[i - 1], logf[i]
            g1, g2 = gain_db[i - 1], gain_db[i]
            log_bw = x1 + (target - g1) * (x2 - x1) / (g2 - g1 + 1e-30)
            bw = float(10 ** log_bw)
            break

    gbp = dc_gain_lin * bw
    return gbp if np.isfinite(gbp) and gbp > 0 else -1e12


def simulate_multi_stage_power_efficiency(params):
    """Maximize gain-per-watt efficiency."""
    freq, gain_db, _ = _run_ac(params, f_start=1e3, f_stop=1e3, n_pts=1)
    if freq is None:
        return -1e12

    R1, R2, R3, R4, R5, R6, R7, R8 = [p * 1e3 for p in params[:8]]  # kΩ → Ω
    gain_lin = float(10 ** (gain_db[0] / 20))

    # Static quiescent power: 3 op-amps × 5 V × 1 mA
    static_power = 3 * 5.0 * 1e-3

    # Resistor dissipation (small-signal, Vin = 1 V RMS)
    g1 = 1 + params[1] / params[0]
    g2 = 1 + params[3] / params[2]
    v1 = 1.0 * g1
    v2 = v1 * g2
    res_power = (1.0 / max(R1, 1e-3)) ** 2 * (R1 + R2)
    res_power += (v1 / max(R3, 1e-3)) ** 2 * (R3 + R4)
    res_power += (v2 / max(R5, 1e-3)) ** 2 * (R5 + R6)
    res_power += 1.0 ** 2 / max(R7, 1e-3)

    load_power = gain_lin ** 2 / max(R8, 1e-3)
    total_power = max(static_power + res_power + load_power, 1e-9)

    return gain_lin / total_power


def simulate_multi_stage_flatness(params):
    """Maximize passband flatness (returns negative RMS deviation → closer to 0 is flatter)."""
    freq, gain_db, _ = _run_ac(params, f_start=1, f_stop=1e5, n_pts=200)
    if freq is None:
        return -1e12

    rms_dev = float(np.std(gain_db))
    return -rms_dev  # Negative for maximization


def simulate_multi_stage_stability_margin(params):
    """Maximize phase margin (degrees)."""
    freq, gain_db, phase_deg = _run_ac(params, f_start=1, f_stop=1e6, n_pts=200)
    if freq is None:
        return -1e12

    mag_lin = 10 ** (gain_db / 20)
    logf = np.log10(freq + 1e-30)

    # Find unity-gain crossover
    if mag_lin[0] < 1:
        return 0.0
    if mag_lin[-1] >= 1:
        phi = phase_deg[-1]
    else:
        idx = np.where(mag_lin < 1)[0][0]
        x1, x2 = logf[idx - 1], logf[idx]
        y1, y2 = mag_lin[idx - 1], mag_lin[idx]
        x_cross = x1 + (1 - y1) * (x2 - x1) / (y2 - y1 + 1e-30)
        p1, p2 = phase_deg[idx - 1], phase_deg[idx]
        phi = p1 + (x_cross - x1) * (p2 - p1) / (x2 - x1 + 1e-30)

    pm = float(np.clip(180.0 + phi, 0.0, 180.0))
    return pm


def simulate_multi_objective_weighted(params, weights=None, method='weighted_sum'):
    """
    Multi-objective scalarization.

    Methods: 'weighted_sum', 'weighted_product', 'compromise', 'lexicographic'
    All sub-objectives are resolved from a single AC simulation sweep.
    """
    freq, gain_db, phase_deg = _run_ac(params, f_start=1, f_stop=1e7, n_pts=200)
    if freq is None:
        return -1e12

    dc_gain_lin = float(10 ** (gain_db[0] / 20))
    mag_lin = 10 ** (gain_db / 20)
    logf = np.log10(freq + 1e-30)

    # Bandwidth
    target = gain_db[0] - 3.0
    bw = float(freq[-1])
    for i in range(1, len(gain_db)):
        if gain_db[i] < target:
            x1, x2 = logf[i - 1], logf[i]
            g1, g2 = gain_db[i - 1], gain_db[i]
            bw = float(10 ** (x1 + (target - g1) * (x2 - x1) / (g2 - g1 + 1e-30)))
            break

    # Flatness (RMS std)
    rms_dev = float(np.std(gain_db))
    flatness_score = 1.0 / (1.0 + rms_dev)

    # Phase margin
    if mag_lin[0] < 1:
        pm = 0.0
    elif mag_lin[-1] >= 1:
        pm = float(np.clip(180.0 + phase_deg[-1], 0.0, 180.0))
    else:
        idx = np.where(mag_lin < 1)[0][0]
        x1, x2 = logf[idx - 1], logf[idx]
        y1, y2 = mag_lin[idx - 1], mag_lin[idx]
        x_c = x1 + (1 - y1) * (x2 - x1) / (y2 - y1 + 1e-30)
        p1, p2 = phase_deg[idx - 1], phase_deg[idx]
        phi = p1 + (x_c - x1) * (p2 - p1) / (x2 - x1 + 1e-30)
        pm = float(np.clip(180.0 + phi, 0.0, 180.0))

    # Power efficiency
    eff = simulate_multi_stage_power_efficiency(params)
    eff = max(eff, 1e-12)

    if weights is None:
        weights = {'gain': 0.25, 'bandwidth': 0.25, 'efficiency': 0.2,
                   'flatness': 0.15, 'stability': 0.15}

    score = {
        'gain':      max(dc_gain_lin, 1e-12),
        'bandwidth': max(bw,          1e-12),
        'efficiency':eff,
        'flatness':  flatness_score,
        'stability': max(pm,          1e-12),
    }

    if method == 'weighted_sum':
        norm = {
            'gain':      np.log10(score['gain'] + 1e-12),
            'bandwidth': np.log10(score['bandwidth'] + 1e-12),
            'efficiency':np.log(score['efficiency'] + 1e-12),
            'flatness':  score['flatness'],
            'stability': score['stability'] / 180.0,
        }
        return sum(weights[k] * norm[k] for k in weights)

    elif method == 'weighted_product':
        norm = {
            'gain':      max(score['gain']       / 1e3, 1e-6),
            'bandwidth': max(score['bandwidth']  / 1e5, 1e-6),
            'efficiency':max(score['efficiency'] / 10,  1e-6),
            'flatness':  max(score['flatness'],         1e-6),
            'stability': max(score['stability']  / 90,  1e-6),
        }
        prod = 1.0
        for k, w in weights.items():
            prod *= norm[k] ** w
        return prod

    elif method == 'compromise':
        ideal = {'gain': 1e3, 'bandwidth': 1e6, 'efficiency': 10.0,
                 'flatness': 1.0, 'stability': 90.0}
        dist = sum(weights[k] * ((ideal[k] - score[k]) / (ideal[k] + 1e-12)) ** 2
                   for k in weights)
        return -dist

    elif method == 'lexicographic':
        norm = {
            'gain':      np.log10(score['gain'] + 1e-12),
            'bandwidth': np.log10(score['bandwidth'] + 1e-12),
            'efficiency':np.log(score['efficiency'] + 1e-12),
            'flatness':  score['flatness'],
            'stability': score['stability'] / 180.0,
        }
        order = ['efficiency', 'stability', 'flatness', 'gain', 'bandwidth']
        val = 0.0
        for k in order[::-1]:
            val = val * 1e3 + norm[k]
        return val

    else:
        raise ValueError(f"Unknown method: {method}")


# ============================================================================
# Quick test
# ============================================================================

if __name__ == "__main__":
    print("Testing Multi-Stage Amplifier Simulation")
    print("=" * 50)

    p = default_params
    print("Parameters: R1-R8 (kΩ), C1-C2 (nF):", p)

    gain = simulate_multi_stage_amplifier_gain(p)
    R1, R2, R3, R4, R5, R6 = p[0], p[1], p[2], p[3], p[4], p[5]
    th = (1 + R2/R1) * (1 + R4/R3) * (1 + R6/R5)
    print(f"DC gain (sim): {gain:.2f}  theoretical: {th:.2f}")

    bw = simulate_multi_stage_bandwidth(p)
    print(f"-3dB bandwidth: {bw:.1f} Hz")

    pm = simulate_multi_stage_stability_margin(p)
    print(f"Phase margin:   {pm:.1f} deg")
