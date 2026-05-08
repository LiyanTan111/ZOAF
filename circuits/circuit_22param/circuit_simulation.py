"""
22-Parameter Two-Stage Active Amplifier Circuit Simulation
===========================================================

Circuit Architecture:
- Two non-inverting active gain stages (ideal op-amp based)
- Input RC frontend (3 params)
- Interstage RC coupling/shaping (3 params)
- Output load/decoupling (2 params)
- Power supply decoupling with ESR (4 params)
- Notch filter branch (2 params)
- Lead-lag compensation (2 params)
- Each gain stage: Rin, Rf, Cf (6 params total)

Total: 22 optimizable parameters

Usage:
------
from circuit_simulation import simulate_circuit, extract_metrics, default_params

# Run simulation
analysis = simulate_circuit(default_params, verbose=True)
metrics = extract_metrics(analysis, verbose=True)

# Access metrics
print(f"DC Gain: {metrics['dc_gain_db']:.2f} dB")
print(f"Bandwidth: {metrics['bandwidth_hz']/1e3:.1f} kHz")
print(f"GBP: {metrics['gbp_hz']/1e6:.2f} MHz")
"""

import logging
import numpy as np
import warnings
warnings.filterwarnings('ignore')

import PySpice.Logging.Logging as Logging
Logging.setup_logging(logging_level='ERROR')

from PySpice.Spice.Netlist import Circuit, SubCircuitFactory
from PySpice.Unit import *


# ============================================================================
# Subcircuit Definitions
# ============================================================================

class IdealOpAmp(SubCircuitFactory):
    """Ideal op-amp: Vout = gain * (V+ - V-), output referenced to VEE."""
    NAME = 'idealop'
    NODES = ('inp', 'inn', 'out', 'vcc', 'vee')

    def __init__(self, gain=1e6):
        super().__init__()
        self.VCVS(1, 'out', 'vee', 'inp', 'inn', gain)


class NonInvGainStage(SubCircuitFactory):
    """
    Generic non-inverting amplifier stage.  Gain = 1 + Rf/Rin.

    Instantiated twice (as 'gainstage_a' and 'gainstage_b') with different
    default values; the NAME is set per-instance so PySpice keeps them separate.
    """
    NODES = ('vin', 'vout', 'vcc', 'vee')

    def __init__(self, name, Rin=10@u_kOhm, Rf=100@u_kOhm, Cf=10@u_pF):
        self.NAME = name
        super().__init__()
        self.X('op', 'idealop', 'nplus', 'nminus', 'vout', 'vcc', 'vee')
        self.R('inp', 'vin',   'nplus',  1@u_Ohm)   # negligible series R
        self.R('fb',  'vout',  'nminus', Rf)
        self.C('comp','vout',  'nminus', Cf)
        self.R('gnd', 'nminus','vee',    Rin)


# ============================================================================
# Circuit Builder
# ============================================================================

def build_circuit(p):
    """
    Build a 22-parameter two-stage amplifier with comprehensive filtering.
    
    Parameters:
    -----------
    p : dict
        Dictionary containing all 22 parameters with PySpice units.
        
    Returns:
    --------
    circuit : PySpice.Spice.Netlist.Circuit
        Complete circuit ready for simulation.
    """
    c = Circuit('ZO_22D_Chain')
    
    # Register subcircuits
    c.subcircuit(IdealOpAmp(gain=1e6))
    c.subcircuit(NonInvGainStage('gainstage_a', Rin=p['Rin_A'], Rf=p['Rf_A'], Cf=p['Cf_A']))
    c.subcircuit(NonInvGainStage('gainstage_b', Rin=p['Rin_B'], Rf=p['Rf_B'], Cf=p['Cf_B']))
    
    # ========================================
    # Power Supply with Decoupling (4 params)
    # ========================================
    c.V('CC', 'VCC_RAW', c.gnd, p['VCC'])
    
    # VCC rail decoupling with ESR
    c.R('vcc_esr', 'VCC_RAW', 'VCC_D', p['R_vcc_esr'])
    c.C('vcc_dec', 'VCC_D', c.gnd, p['C_vcc'])
    
    # VEE (ground) rail decoupling with ESR
    c.R('vee_esr', c.gnd, 'VEE_D', p['R_vee_esr'])
    c.C('vee_dec', 'VEE_D', c.gnd, p['C_vee'])
    
    # ========================================
    # Input Source and Frontend (3 params)
    # ========================================
    # AC source for frequency response analysis
    # Explicitly set ac_magnitude=1V for AC analysis (independent of transient amplitude)
    c.SinusoidalVoltageSource('in', 'VIN', c.gnd, amplitude=p['Vin_ac_amp'], ac_magnitude=1@u_V)
    
    # Source impedance
    c.R('src', 'VIN', 'N_INPAD', p['R_src'])
    
    # Input pad resistance and shunt capacitance
    c.R('inpad', 'N_INPAD', 'N_INSHP', p['R_inpad'])
    c.C('inshp', 'N_INSHP', c.gnd, p['C_in_shunt'])
    
    # ========================================
    # Gain Stage A (using pre-configured subcircuit)
    # ========================================
    c.X('A', 'gainstage_a', 'N_INSHP', 'N_AOUT', 'VCC_D', 'VEE_D')
    
    # ========================================
    # Interstage Coupling/Shaping (3 params)
    # ========================================
    c.R('is', 'N_AOUT', 'N_IS', p['R_is'])
    c.C('is1', 'N_IS', c.gnd, p['C_is1'])
    c.C('is2', 'N_IS', c.gnd, p['C_is2'])
    
    # ========================================
    # Notch Filter Branch (2 params)
    # ========================================
    c.R('notch', 'N_IS', 'N_NOT', p['R_notch'])
    c.C('notch', 'N_NOT', c.gnd, p['C_notch'])
    
    # ========================================
    # Gain Stage B (using pre-configured subcircuit)
    # ========================================
    c.X('B', 'gainstage_b', 'N_IS', 'N_BOUT', 'VCC_D', 'VEE_D')
    
    # ========================================
    # Lead-Lag Compensation (2 params)
    # ========================================
    c.R('lead', 'N_BOUT', 'N_LEAD', p['R_lead'])
    c.C('lead', 'N_LEAD', c.gnd, p['C_lead'])
    
    # ========================================
    # Output Load/Decoupling (2 params)
    # ========================================
    c.R('load', 'N_LEAD', 'N_LOAD', p['R_load'])
    c.C('load', 'N_LOAD', c.gnd, p['C_load'])
    
    # Output probe point
    c.R('probe', 'N_LOAD', 'OUT', 1@u_Ohm)  # Minimal resistance for probing
    
    return c


# ============================================================================
# Default Parameters
# ============================================================================

default_params = {
    # Supply voltage and AC source amplitude
    'VCC': 5@u_V,
    'Vin_ac_amp': 0.1@u_V,  # 100mV AC for small-signal analysis
    
    # Supply decoupling with ESR (4 params)
    'R_vcc_esr': 0.1@u_Ohm,
    'C_vcc': 10@u_uF,
    'R_vee_esr': 0.1@u_Ohm,
    'C_vee': 10@u_uF,
    
    # Input frontend (3 params)
    'R_src': 50@u_Ohm,
    'R_inpad': 1@u_kOhm,
    'C_in_shunt': 100@u_pF,
    
    # Gain Stage A (3 params)
    'Rin_A': 10@u_kOhm,
    'Rf_A': 100@u_kOhm,    # Gain ≈ 1 + 100k/10k = 11 (20.8 dB)
    'Cf_A': 10@u_pF,
    
    # Interstage coupling (3 params)
    'R_is': 1@u_kOhm,
    'C_is1': 220@u_pF,
    'C_is2': 1@u_nF,
    
    # Notch filter (2 params)
    'R_notch': 3.3@u_kOhm,
    'C_notch': 470@u_pF,   # Notch freq ≈ 1/(2π*R*C) ≈ 103 kHz
    
    # Gain Stage B (3 params)
    'Rin_B': 5.6@u_kOhm,
    'Rf_B': 56@u_kOhm,     # Gain ≈ 1 + 56k/5.6k = 11 (20.8 dB)
    'Cf_B': 8.2@u_pF,
    
    # Lead-lag compensation (2 params)
    'R_lead': 100@u_Ohm,
    'C_lead': 100@u_pF,
    
    # Output load (2 params)
    'R_load': 1@u_kOhm,
    'C_load': 100@u_pF,
}


# Parameter bounds for optimization (22 parameters, SI units without PySpice units)
param_bounds = {
    # Supply decoupling with ESR (4 params)
    'R_vcc_esr': (0.01, 1.0),      # 10mΩ to 1Ω
    'C_vcc': (1e-6, 100e-6),        # 1µF to 100µF
    'R_vee_esr': (0.01, 1.0),
    'C_vee': (1e-6, 100e-6),
    
    # Input frontend (3 params)
    'R_src': (10, 1000),            # 10Ω to 1kΩ
    'R_inpad': (100, 10e3),         # 100Ω to 10kΩ
    'C_in_shunt': (10e-12, 1e-9),  # 10pF to 1nF
    
    # Gain Stage A (3 params)
    'Rin_A': (1e3, 100e3),          # 1kΩ to 100kΩ
    'Rf_A': (10e3, 1e6),            # 10kΩ to 1MΩ
    'Cf_A': (1e-12, 100e-12),       # 1pF to 100pF
    
    # Interstage coupling (3 params)
    'R_is': (100, 10e3),            # 100Ω to 10kΩ
    'C_is1': (10e-12, 1e-9),        # 10pF to 1nF
    'C_is2': (100e-12, 10e-9),      # 100pF to 10nF
    
    # Notch filter (2 params)
    'R_notch': (1e3, 100e3),        # 1kΩ to 100kΩ
    'C_notch': (10e-12, 10e-9),     # 10pF to 10nF
    
    # Gain Stage B (3 params)
    'Rin_B': (1e3, 100e3),
    'Rf_B': (10e3, 1e6),
    'Cf_B': (1e-12, 100e-12),
    
    # Lead-lag compensation (2 params)
    'R_lead': (10, 1e3),            # 10Ω to 1kΩ
    'C_lead': (10e-12, 1e-9),
    
    # Output load (2 params)
    'R_load': (100, 10e3),
    'C_load': (10e-12, 1e-9),
}


# ============================================================================
# Simulation Function
# ============================================================================

def simulate_circuit(params, verbose=False):
    """
    Run AC analysis on the 22-parameter circuit.
    
    Parameters:
    -----------
    params : dict
        Parameter dictionary with PySpice units.
    verbose : bool
        Print simulation details.
        
    Returns:
    --------
    analysis : PySpice analysis result
        Contains frequency and complex voltage data.
    """
    try:
        # Build circuit
        circuit = build_circuit(params)
        
        # Create simulator
        simulator = circuit.simulator(temperature=25, nominal_temperature=25)
        
        # AC sweep: 10 Hz to 100 MHz, decade sweep
        analysis = simulator.ac(
            start_frequency=10@u_Hz,
            stop_frequency=100@u_MHz,
            number_of_points=100,
            variation='dec'
        )
        
        if verbose:
            print(f"Simulation completed: {len(analysis.frequency)} frequency points")
        
        return analysis
    
    except Exception as e:
        print(f"Simulation error: {e}")
        return None


# ============================================================================
# Performance Metrics Extraction
# ============================================================================

def extract_metrics(analysis, verbose=False):
    """
    Extract performance metrics from AC analysis.
    
    Metrics:
    --------
    - DC gain (dB)
    - -3dB bandwidth (Hz)
    - Gain-bandwidth product (GBP)
    - Peak gain (dB)
    - Gain flatness (dB variation in passband)
    - Unity-gain frequency
    
    NOTE: AC analysis uses ac_magnitude=1V (explicitly set in SinusoidalVoltageSource).
    The 'amplitude' parameter is only for transient analysis.
    Gain calculation: Vout / 1.0V
    
    Returns:
    --------
    dict : Dictionary containing all metrics
    """
    if analysis is None:
        return None
    
    try:
        # Extract output voltage and frequency
        vout = np.array(analysis['OUT'], dtype=complex)
        freq = np.array(analysis.frequency, dtype=float)
        
        # Compute gain magnitude
        # AC magnitude is explicitly set to 1V in SinusoidalVoltageSource
        gain_abs = np.abs(vout) / 1.0  # Voltage gain (ac_magnitude = 1V)
        gain_db = 20 * np.log10(gain_abs + 1e-12)
        
        # Phase (degrees) - use unwrap to avoid discontinuities
        phase_rad = np.unwrap(np.angle(vout))
        phase = np.degrees(phase_rad)
        
        # DC gain (gain at lowest frequency)
        dc_gain = gain_db[0]
        
        # Peak gain
        peak_gain = np.max(gain_db)
        peak_freq = freq[np.argmax(gain_db)]
        
        # -3dB bandwidth
        target_gain = dc_gain - 3
        bw_idx = np.where(gain_db < target_gain)[0]
        if len(bw_idx) > 0:
            bandwidth = freq[bw_idx[0]]
        else:
            bandwidth = freq[-1]  # Beyond measurement range
        
        # Unity-gain frequency (|H| = 1, i.e., 0 dB)
        unity_idx = np.where(gain_db <= 0)[0]
        if len(unity_idx) > 0:
            # Interpolate for better accuracy
            idx = unity_idx[0]
            if idx > 0:
                # Linear interpolation between points
                f1, f2 = freq[idx-1], freq[idx]
                g1, g2 = gain_db[idx-1], gain_db[idx]
                unity_gain_freq = f1 + (0 - g1) * (f2 - f1) / (g2 - g1)
            else:
                unity_gain_freq = freq[idx]
        else:
            unity_gain_freq = bandwidth * (10 ** (dc_gain / 20))  # Fallback estimate
        
        # Gain-bandwidth product
        gbp_estimate = (10 ** (dc_gain / 20)) * bandwidth
        gbp_unity = unity_gain_freq  # More accurate for multi-pole
        
        # Gain flatness (variation from 1kHz to bandwidth/10)
        flat_start = np.argmin(np.abs(freq - 1e3))
        flat_end = np.argmin(np.abs(freq - bandwidth/10))
        if flat_end > flat_start:
            flatness = np.max(gain_db[flat_start:flat_end]) - np.min(gain_db[flat_start:flat_end])
        else:
            flatness = 0
        
        # Phase at unity gain
        if len(unity_idx) > 0:
            phase_at_unity = phase[unity_idx[0]]
        else:
            phase_at_unity = phase[-1]
        
        metrics = {
            'dc_gain_db': dc_gain,
            'peak_gain_db': peak_gain,
            'peak_freq_hz': peak_freq,
            'bandwidth_hz': bandwidth,
            'gbp_hz': gbp_unity,
            'gbp_estimate_hz': gbp_estimate,
            'unity_gain_freq_hz': unity_gain_freq,
            'flatness_db': flatness,
            'phase_at_unity_deg': phase_at_unity,
            'freq': freq,
            'gain_db': gain_db,
            'phase_deg': phase
        }
        
        if verbose:
            print(f"DC Gain: {dc_gain:.2f} dB  (linear: {10**(dc_gain/20):.2f}×)")
            print(f"Peak Gain: {peak_gain:.2f} dB @ {peak_freq/1e3:.1f} kHz")
            print(f"Bandwidth (-3dB): {bandwidth/1e3:.1f} kHz")
            print(f"Unity-Gain Freq: {unity_gain_freq/1e6:.2f} MHz")
            print(f"GBP (from unity): {gbp_unity/1e6:.2f} MHz")
            print(f"GBP (DC×BW estimate): {gbp_estimate/1e6:.2f} MHz")
            print(f"Flatness: {flatness:.2f} dB")
            print(f"Phase @ Unity: {phase_at_unity:.1f}° (closed-loop)")
        
        return metrics
    
    except Exception as e:
        print(f"Metric extraction error: {e}")
        import traceback
        traceback.print_exc()
        return None


# ============================================================================
# Utility Functions
# ============================================================================

def params_to_pyspice(x_raw, param_names):
    """
    Convert raw parameter array to PySpice parameter dict with units.
    
    Parameters:
    -----------
    x_raw : array-like
        Raw parameter values in SI units.
    param_names : list
        List of parameter names corresponding to x_raw.
        
    Returns:
    --------
    dict : Parameter dictionary with PySpice units.
    """
    p = {
        'VCC': 5@u_V,
        'Vin_ac_amp': 0.1@u_V,
    }
    
    # Map parameter units
    unit_map = {
        'R_vcc_esr': u_Ohm, 'C_vcc': u_F, 'R_vee_esr': u_Ohm, 'C_vee': u_F,
        'R_src': u_Ohm, 'R_inpad': u_Ohm, 'C_in_shunt': u_F,
        'Rin_A': u_Ohm, 'Rf_A': u_Ohm, 'Cf_A': u_F,
        'R_is': u_Ohm, 'C_is1': u_F, 'C_is2': u_F,
        'R_notch': u_Ohm, 'C_notch': u_F,
        'Rin_B': u_Ohm, 'Rf_B': u_Ohm, 'Cf_B': u_F,
        'R_lead': u_Ohm, 'C_lead': u_F,
        'R_load': u_Ohm, 'C_load': u_F,
    }
    
    for i, name in enumerate(param_names):
        p[name] = float(x_raw[i]) @ unit_map[name]
    
    return p


def get_optimizable_params():
    """
    Get list of optimizable parameter names (excluding VCC and Vin_ac_amp).
    
    Returns:
    --------
    list : List of 22 optimizable parameter names.
    """
    return [k for k in default_params.keys() if k not in ['VCC', 'Vin_ac_amp']]


# ============================================================================
# Main Test
# ============================================================================

if __name__ == '__main__':
    print("="*70)
    print("22-Parameter Two-Stage Active Amplifier - Circuit Simulation")
    print("="*70)
    print()
    
    # Get optimizable parameters
    opt_params = get_optimizable_params()
    print(f"Total optimizable parameters: {len(opt_params)}")
    print()
    
    # Run simulation with default parameters
    print("Running AC analysis with default parameters...")
    print()
    analysis = simulate_circuit(default_params, verbose=True)
    
    if analysis is not None:
        print()
        print("Extracting performance metrics...")
        print()
        metrics = extract_metrics(analysis, verbose=True)
        
        if metrics is not None:
            print()
            print("="*70)
            print("SIMULATION COMPLETE")
            print("="*70)
            print()
            print("Expected cascade gain: 11 × 11 = 121 (41.7 dB)")
            print(f"Measured DC gain: {metrics['dc_gain_db']:.2f} dB")
            print()
    else:
        print("Simulation failed!")
