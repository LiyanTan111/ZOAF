import numpy as np
from copy import deepcopy


def _ac_response(circuit_builder, p, f_start, f_stop, n_pts, variation='dec'):
    from PySpice.Unit import u_Hz
    
    c = circuit_builder(p)
    sim = c.simulator(temperature=25, nominal_temperature=25)
    
    ac = sim.ac(
        start_frequency=f_start@u_Hz,
        stop_frequency=f_stop@u_Hz,
        number_of_points=n_pts,
        variation=variation
    )
    
    f = np.array(ac.frequency)
    vout = np.array(ac['OUT'])
    
    # Robust VIN handling (PySpice version compatibility)
    try:
        vin = np.array(ac['VIN'])
    except KeyError:
        vin = np.ones_like(vout)
    
    H = vout / vin
    G = 20 * np.log10(np.maximum(np.abs(H), 1e-15))
    
    return f, G


def ripple_and_peaking(circuit_builder, p, f_start=10, f_stop=10e6, n_pts=400,
                       passband=(1e3, 1e5), f0=1e4):
    f, G = _ac_response(circuit_builder, p, f_start, f_stop, n_pts)
    
    i0 = int(np.argmin(np.abs(f - f0)))
    G0 = float(G[i0])
    
    f1, f2 = passband
    pb = (f >= f1) & (f <= f2)
    
    # Robust ripple using 5-95% quantiles to reduce noise/glitch sensitivity
    if np.any(pb):
        q95, q05 = np.percentile(G[pb], [95, 5])
        ripple = float(q95 - q05)
    else:
        ripple = float('inf')
    
    # Peaking: maximum gain above G0 in the PASSBAND (detects resonance peak)
    # If you want "post-passband peaking", change to: hp = (f > f2)
    peaking = float(max(G[pb].max() - G0, 0.0)) if np.any(pb) else 0.0
    
    return ripple, peaking, G0


def overshoot_pct(circuit_builder, p,
                  f_start=10, f_stop=10e6, n_pts=600,
                  passband=(1e3, 1e5), f0=1e4):
    """
    Estimate overshoot (%) from AC peaking for a quasi-2nd-order low-pass.
    
    More robust than slope-based methods for multi-pole systems.
    
    Steps:
      1) Find mid-band gain G0 at f0 (in passband).
      2) Find peak gain within passband.
      3) r = |H|_peak / |H|_mid; if r<=1 -> OS=0.
      4) Map r to damping ratio zeta via r = 1/(2*zeta*sqrt(1-zeta^2)).
      5) OS% = 100 * exp(-pi*zeta/sqrt(1 - zeta^2)).
    
    Returns: Estimated overshoot percentage (0-100)
    """
    f, G = _ac_response(circuit_builder, p, f_start, f_stop, n_pts)
    f1, f2 = passband
    pb = (f >= f1) & (f <= f2)
    if not np.any(pb):
        return 0.0  # no passband window in sweep

    # Mid-band gain at f0
    i0 = int(np.argmin(np.abs(f - f0)))
    G0 = float(G[i0])

    # Peak gain in the chosen band
    Gp = float(G[pb].max())

    # Convert dB difference to linear ratio r
    r = 10 ** ((Gp - G0) / 20.0)

    if r <= 1.0:  # no peaking => no overshoot
        return 0.0

    # Solve zeta from r = 1/(2*zeta*sqrt(1-zeta^2))
    # Closed-form for zeta^2: (r - sqrt(r^2 - 1)) / (2r)
    zeta_sq = (r - np.sqrt(max(r*r - 1.0, 0.0))) / (2.0 * r)
    zeta_sq = np.clip(zeta_sq, 1e-8, 0.9999)  # numeric safety
    zeta = float(np.sqrt(zeta_sq))

    os_pct = 100.0 * np.exp(-np.pi * zeta / np.sqrt(max(1.0 - zeta*zeta, 1e-12)))
    return float(os_pct)


def load_sensitivity_dB(circuit_builder, p, f0=1e4, load_key='R_load', alpha=0.2):
    from PySpice.Unit import u_Hz
    
    def single_freq_gain_dB(pp):
        c = circuit_builder(pp)
        sim = c.simulator(temperature=25, nominal_temperature=25)
        ac = sim.ac(start_frequency=f0@u_Hz, stop_frequency=f0@u_Hz,
                    number_of_points=1, variation='lin')
        
        vout = np.array(ac['OUT']).ravel()[0]
        vin = np.array(ac['VIN']).ravel()[0] if 'VIN' in ac.nodes else 1.0+0j
        
        H = vout / vin
        return float(20 * np.log10(max(abs(H), 1e-15)))
    
    G0 = single_freq_gain_dB(p)
    
    p_plus = deepcopy(p)
    p_minus = deepcopy(p)
    
    if load_key not in p:
        raise KeyError(f"Parameter '{load_key}' not found in p")
    
    load_val = p[load_key]
    if hasattr(load_val, 'value'):
        # PySpice unit object - can multiply directly
        p_plus[load_key] = load_val * (1 + alpha)
        p_minus[load_key] = load_val * (1 - alpha)
    else:
        # Plain number
        from PySpice.Unit import u_Ohm
        load_numeric = float(load_val)
        p_plus[load_key] = load_numeric * (1 + alpha) @ u_Ohm
        p_minus[load_key] = load_numeric * (1 - alpha) @ u_Ohm
    
    Gp = single_freq_gain_dB(p_plus)
    Gm = single_freq_gain_dB(p_minus)
    
    LS = float(max(abs(Gp - G0), abs(Gm - G0)))
    
    return LS


def compute_four_metrics(circuit_builder, p, f_start=10, f_stop=10e6, n_pts=400,
                         passband=(1e3, 1e5), f0=1e4, load_key='R_load', alpha=0.2):
    """
    Compute all four advanced metrics in one call.
    
    Args:
        circuit_builder: Function to build circuit from parameters
        p: PySpice parameter dictionary
        f_start, f_stop, n_pts: AC analysis frequency sweep parameters
        passband: (f1, f2) tuple defining passband for ripple/peaking/overshoot
        f0: Reference frequency for mid-band gain
        load_key: Parameter name for load resistance
        alpha: Load variation fraction for sensitivity analysis
    
    Returns:
        dict with keys: G0_dB, Ripple_dB, Peaking_dB, Overshoot_pct, LoadSensitivity_dB
    """
    ripple, peaking, G0 = ripple_and_peaking(circuit_builder, p, f_start, f_stop, n_pts, passband, f0)
    os_pct = overshoot_pct(circuit_builder, p, f_start, f_stop, n_pts, passband, f0)
    ls_db = load_sensitivity_dB(circuit_builder, p, f0, load_key, alpha)
    
    return {
        'G0_dB': G0,
        'Ripple_dB': ripple,
        'Peaking_dB': peaking,
        'Overshoot_pct': os_pct,
        'LoadSensitivity_dB': ls_db
    }
