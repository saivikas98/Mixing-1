import dataclasses
from dataclasses import dataclass, replace
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from scipy.integrate import solve_ivp
from scipy.optimize import minimize
from scipy.special import erf
from scipy.stats.qmc import LatinHypercube
from scipy.sparse import lil_matrix
from scipy.sparse.linalg import spsolve
import streamlit as st
import streamlit.components.v1 as components

# --- Optional External GitHub Backends (Graceful Degradation) ---
try:
    from fluids.geometry import TANK as FLUIDS_TANK
    from fluids.friction import friction_factor as fluids_friction_factor
    from fluids.drag import v_terminal as fluids_v_terminal
    HAS_FLUIDS = True
except ImportError:
    HAS_FLUIDS = False

try:
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
    from sklearn.preprocessing import StandardScaler
    HAS_SKLEARN = True
except ImportError:
    HAS_SKLEARN = False

try:
    import torch
    import torch.nn as nn
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False

try:
    from pinnfactory import NeuralNetwork as PF_NeuralNetwork, PINN as PF_PINN
    HAS_PINNFACTORY = True
except ImportError:
    HAS_PINNFACTORY = False


# ==============================================================================
# 1. DATA MODEL (ALL INTERNAL UNITS IN SI)
# ==============================================================================
@dataclass(frozen=True)
class VisiMixExtendedParams:
    # --- Vessel Geometry & Internals ---
    V_total: float = 0.200              # Total liquid volume [m^3]
    T_tank: float = 0.62                # Vessel internal diameter [m]
    P_headspace: float = 101325.0       # Headspace pressure [Pa]
    n_baffles: int = 0                  # Number of wall baffles
    baffle_width_ratio: float = 0.083   # Baffle width / T_tank
    off_center_ratio: float = 0.12      # Magnetic mixer radial offset e / T_tank
    blade_width_mag: float = 0.028      # Magnetic impeller blade height [m]
    stator_open_frac: float = 0.35      # Open slot fraction of stator wall [-]
    v_dead_crit: float = 0.05           # Critical velocity for stagnation [m/s]
    wall_roughness_m: float = 0.8e-6    # Electropolished SS316L Ra (0.8 um GMP)

    # --- Bottom-Mount Magnetic Mixer ---
    D_mag: float = 0.14                 # Impeller diameter [m]
    N_mag_rpm: float = 350.0            # Operating speed [RPM]
    Np_mag_turb: float = 1.6            # Turbulent power number [-]
    C_L_mag: float = 45.0               # Laminar Metzner-Otto constant
    Nq_mag_turb: float = 0.65           # Turbulent pumping number [-]
    k_s_mag: float = 11.5               # Metzner-Otto shear constant [-]

    # --- Bottom-Mount Rotor-Stator High-Shear Mixer ---
    D_rs: float = 0.085                 # Rotor outer diameter [m]
    delta_gap: float = 0.0005           # Radial shear gap [m]
    h_stator: float = 0.035             # Stator axial height [m]
    N_rs_rpm: float = 3000.0            # Operating speed [RPM]
    Np_rs_turb: float = 2.4             # Turbulent power number [-]
    C_L_rs: float = 120.0               # Laminar power constant [-]
    Nq_rs_turb: float = 0.22            # Screen-limited pumping number [-]
    phi_rs_gap: float = 0.78            # Fraction of R-S power dissipated in Z0
    K_suction_loss: float = 1.8         # Suction entry minor loss coefficient [-]

    # --- Fluid & Herschel-Bulkley-Arrhenius Rheology ---
    rho: float = 1020.0                 # Density [kg/m^3]
    cp: float = 3950.0                  # Specific heat capacity [J/(kg*K)]
    k_therm: float = 0.58               # Thermal conductivity [W/(m*K)]
    tau_y_ref: float = 1.5              # Yield stress at T_ref [Pa]
    K_ref: float = 0.35                 # Consistency index at T_ref [Pa*s^n]
    n_flow: float = 0.72                # Flow behavior index [-]
    E_a: float = 18000.0                # Activation energy [J/mol]
    T_ref: float = 298.15               # Reference temperature [K]
    m_reg: float = 100.0                # Papanastasiou regularization [s]

    # --- Antoine Vapor Pressure (Water Basis) ---
    ant_A: float = 8.07131
    ant_B: float = 1730.63
    ant_C: float = 233.426

    # --- Jacket & Heat Transfer ---
    T_j_in: float = 288.15              # Jacket inlet temp [K]
    m_dot_j: float = 0.35               # Jacket mass flow [kg/s]
    cp_j: float = 4184.0                # Jacket coolant cp [J/(kg*K)]
    V_jacket: float = 0.025             # Jacket holdup volume [m^3]
    rho_j: float = 1000.0               # Jacket coolant density [kg/m^3]
    h_jacket: float = 2200.0            # Jacket-side h [W/(m^2*K)]
    t_wall: float = 0.004               # SS316L wall thickness [m]
    k_wall: float = 16.0                # SS316L thermal conductivity [W/(m*K)]
    R_foul: float = 1.5e-4              # Fouling resistance [m^2*K/W]

    # --- Initial Conditions ---
    T_init: float = 298.15              # Initial batch temperature [K]
    C_pulse_zone: int = 5               # Tracer injection zone (5 = Upper Wall)

    # --- Multiphase & DLVO Interparticle Forces (SciML-Fluid-Particle) ---
    sigma_int: float = 0.015            # Interfacial tension [N/m]
    phi_disp: float = 0.10              # Dispersed phase volume fraction [-]
    mu_disp: float = 0.030              # Dispersed phase viscosity [Pa*s]
    rho_solid: float = 1350.0           # Solid particle density [kg/m^3]
    d_particle: float = 100e-6          # Mean particle diameter [m]
    w_solid_frac: float = 0.05          # Solid mass fraction [-]
    D_AB: float = 6.5e-10               # Solute diffusivity [m^2/s]
    S_zwietering: float = 6.2           # Zwietering geometry constant [-]
    zeta_mV: float = -28.0              # Surface zeta potential [mV] (DLVO stability)
    hamaker_J: float = 1.2e-20          # Hamaker constant A_H [J]
    ionic_strength_M: float = 0.01      # Background ionic strength [mol/L]


# ==============================================================================
# 2. CORE 6-COMPARTMENT DAE PHYSICS (WITH CALEBBELL/FLUIDS INTEGRATION)
# ==============================================================================
def vapor_pressure_antoine(T_K: float, p: VisiMixExtendedParams) -> float:
    T_C = T_K - 273.15
    P_mmHg = 10.0 ** (p.ant_A - p.ant_B / (T_C + p.ant_C))
    return P_mmHg * 133.322368


def apparent_viscosity(gamma_dot: float, T_K: float, p: VisiMixExtendedParams) -> float:
    R_gas = 8.3144626
    g = max(gamma_dot, 1e-4)
    arrh = np.exp((p.E_a / R_gas) * (1.0 / T_K - 1.0 / p.T_ref))
    tau_y_T = p.tau_y_ref * arrh
    K_T = p.K_ref * arrh
    tau = tau_y_T * (1.0 - np.exp(-p.m_reg * g)) + K_T * (g ** p.n_flow)
    return max(tau / g, 1e-4)


def power_number(Re: float, C_L: float, Np_turb: float) -> float:
    Re_safe = max(Re, 1e-3)
    Np_lam = C_L / Re_safe
    return (Np_lam**1.5 + Np_turb**1.5) ** (1.0 / 1.5)


def pumping_number(Re: float, Nq_turb: float) -> float:
    Re_safe = max(Re, 1e-3)
    return Nq_turb * (Re_safe / (Re_safe + 45.0))


def compute_geometry(p: VisiMixExtendedParams):
    """Uses CalebBell/fluids ASME torispherical TANK geometry when installed."""
    A_cross = 0.25 * np.pi * p.T_tank**2
    used_fluids = False

    if HAS_FLUIDS:
        try:
            L_cyl = max(1.4 * p.T_tank, 1.8 * p.V_total / A_cross)
            tank = FLUIDS_TANK(
                D=p.T_tank, L=L_cyl, horizontal=False,
                sideA="torispherical", sideB="torispherical",
            )
            H_liq = float(tank.h_from_V(p.V_total))
            SA_tot = float(tank.SA_from_h(H_liq))
            h_dish = float(tank.sideA_a)
            A_dish = float(tank.SA_from_h(min(h_dish, H_liq)))
            A_cyl_total = max(SA_tot - A_dish, 0.0)
            used_fluids = True
        except Exception:
            used_fluids = False

    if not used_fluids:
        H_liq = p.V_total / A_cross
        A_dish = 1.15 * A_cross
        A_cyl_total = np.pi * p.T_tank * H_liq

    V0 = max(np.pi * p.D_rs * (p.delta_gap * 4.0) * p.h_stator, 1e-4)
    V_rem = p.V_total - V0
    V = np.array([
        V0,
        0.04 * V_rem,
        0.22 * V_rem,
        0.24 * V_rem,
        0.25 * V_rem,
        0.25 * V_rem,
    ])
    A_jacket = np.array([0.0, 0.0, A_dish, 0.50 * A_cyl_total, 0.0, 0.50 * A_cyl_total])
    return V, A_jacket, H_liq


def fanning_friction(Re_w: float, p: VisiMixExtendedParams) -> float:
    """Uses CalebBell/fluids Churchill/Colebrook friction factor when installed."""
    Re_safe = max(Re_w, 1.0)
    if HAS_FLUIDS:
        try:
            # fluids returns Darcy friction factor; Fanning = Darcy / 4
            return float(fluids_friction_factor(Re=Re_safe, eD=p.wall_roughness_m / p.T_tank)) / 4.0
        except Exception:
            pass
    return 16.0 / Re_safe if Re_safe < 2000.0 else 0.079 * (Re_safe ** -0.25)


def compute_dlvo_stability(p: VisiMixExtendedParams, T_K: float, gamma_avg: float, mu_avg: float) -> dict:
    """
    SciML-Fluid-Particle (Oyegbile) interparticle DLVO + orthokinetic shear-agglomeration check.
    Returns Debye length [nm], energy barrier [k_B T], Fuchs stability ratio W, and collision efficiency alpha_agg.
    """
    k_B = 1.380649e-23
    e_ch = 1.6021766e-19
    N_A = 6.02214076e23
    eps_0 = 8.8541878e-12
    eps_r = 78.4  # Aqueous dielectric constant
    a_r = 0.5 * p.d_particle

    # Inverse Debye length kappa [1/m]
    I_m3 = max(p.ionic_strength_M, 1e-5) * 1000.0
    kappa = np.sqrt((2.0 * N_A * (e_ch**2) * I_m3) / (eps_0 * eps_r * k_B * T_K))
    debye_nm = (1.0 / kappa) * 1e9

    # Evaluate DLVO potential V_tot(h) = V_edl(h) + V_vdw(h) across separation h in [0.5 nm, 40 nm]
    h = np.geomspace(5e-10, 40e-9, 120)
    psi_0 = abs(p.zeta_mV) * 1e-3
    V_edl = 2.0 * np.pi * eps_0 * eps_r * a_r * (psi_0**2) * np.exp(-kappa * h)
    V_vdw = -(p.hamaker_J * a_r) / (12.0 * h)
    V_tot_kBT = (V_edl + V_vdw) / (k_B * T_K)
    barrier_kBT = float(max(np.max(V_tot_kBT), 0.0))

    # Orthokinetic hydrodynamic shear energy vs DLVO repulsion
    E_shear_kBT = (mu_avg * max(gamma_avg, 1e-3) * (a_r**3)) / (k_B * T_K)
    eff_barrier = max(barrier_kBT - 0.15 * np.log1p(E_shear_kBT), 0.0)
    alpha_agg = float(np.exp(-min(eff_barrier, 35.0)))

    if barrier_kBT > 20.0 and alpha_agg < 0.05:
        status = "ELECTROSTATICALLY STABLE"
    elif barrier_kBT > 8.0:
        status = "METASTABLE (Shear-sensitive agglomeration)"
    else:
        status = "UNSTABLE (Rapid orthokinetic agglomeration)"

    return {
        "debye_nm": float(debye_nm),
        "barrier_kBT": barrier_kBT,
        "alpha_agg": alpha_agg,
        "status": status,
    }


def solve_algebraic_state(T_zones: np.ndarray, T_j: float, p: VisiMixExtendedParams,
                          V: np.ndarray, A_jacket: np.ndarray, H_liq: float):
    N_mag = p.N_mag_rpm / 60.0
    N_rs = p.N_rs_rpm / 60.0

    mu = np.array([apparent_viscosity(100.0, T, p) for T in T_zones])
    gamma_rs = (np.pi * N_rs * p.D_rs) / p.delta_gap if N_rs > 0 else 1e-2
    gamma_mag = p.k_s_mag * N_mag if N_mag > 0 else 1e-2

    for _ in range(8):
        mu[0] = apparent_viscosity(gamma_rs, T_zones[0], p)
        Re_rs = p.rho * N_rs * (p.D_rs**2) / mu[0] if N_rs > 0 else 0.0
        Np_rs = power_number(Re_rs, p.C_L_rs, p.Np_rs_turb) if N_rs > 0 else 0.0
        Nq_rs = pumping_number(Re_rs, p.Nq_rs_turb) if N_rs > 0 else 0.0
        P_rs = Np_rs * p.rho * (N_rs**3) * (p.D_rs**5)
        Q_rs = Nq_rs * N_rs * (p.D_rs**3)

        mu[1] = apparent_viscosity(gamma_mag, T_zones[1], p)
        Re_mag = p.rho * N_mag * (p.D_mag**2) / mu[1] if N_mag > 0 else 0.0
        Np_mag = power_number(Re_mag, p.C_L_mag, p.Np_mag_turb) if N_mag > 0 else 0.0
        Nq_mag = pumping_number(Re_mag, p.Nq_mag_turb) if N_mag > 0 else 0.0
        P_mag = Np_mag * p.rho * (N_mag**3) * (p.D_mag**5)
        Q_mag = Nq_mag * N_mag * (p.D_mag**3)

        P_zone = np.array([
            p.phi_rs_gap * P_rs,
            0.35 * P_mag,
            0.25 * P_mag + 0.08 * (1.0 - p.phi_rs_gap) * P_rs,
            0.20 * P_mag + 0.92 * (1.0 - p.phi_rs_gap) * P_rs,
            0.10 * P_mag,
            0.10 * P_mag,
        ])
        eps = P_zone / (p.rho * V)

        mu_new = mu.copy()
        for i in [2, 3, 4, 5]:
            nu_i = mu[i] / p.rho
            gamma_i = np.sqrt(max(eps[i], 1e-9) / max(nu_i, 1e-7))
            mu_new[i] = apparent_viscosity(gamma_i, T_zones[i], p)
        mu = 0.5 * mu + 0.5 * mu_new

    R_gas = 8.3144626
    T_upper = 0.5 * (T_zones[4] + T_zones[5])
    tau_y_up = p.tau_y_ref * np.exp((p.E_a / R_gas) * (1.0 / T_upper - 1.0 / p.T_ref))

    if tau_y_up > 1e-4:
        F_mag = P_mag / max(np.pi * N_mag * p.D_mag, 1e-3) if N_mag > 0 else 0.0
        F_rs = 0.35 * (P_rs / max(np.pi * N_rs * p.D_rs, 1e-3)) if N_rs > 0 else 0.0
        D_c = p.D_mag * ((1.36 * (F_mag + F_rs)) / (np.pi * p.D_mag**2 * tau_y_up)) ** (1.0 / 3.0)
        H_c = min(0.45 * D_c, H_liq * 1.2)
    else:
        H_c = H_liq * 1.2

    cav_ratio = H_c / H_liq
    alpha_cav = 0.02 + 0.98 / (1.0 + np.exp(-12.0 * (cav_ratio - 0.55)))

    L_char = p.T_tank * 0.25
    A_int = 0.5 * np.pi * (0.5 * p.T_tank) * (0.5 * H_liq)
    A_horiz = 0.25 * np.pi * p.T_tank**2

    def q_turb(eps_a, eps_b, area):
        eps_m = 0.5 * (eps_a + eps_b)
        D_t = 0.05 * (eps_m * (L_char**4)) ** (1.0 / 3.0)
        return D_t * area / L_char

    Q_ex_23 = q_turb(eps[2], eps[3], A_int)
    Q_ex_45 = q_turb(eps[4], eps[5], A_int)
    Q_ex_24 = alpha_cav * q_turb(eps[2], eps[4], 0.5 * A_horiz)
    Q_ex_35 = alpha_cav * q_turb(eps[3], eps[5], 0.5 * A_horiz)

    Q = np.zeros((6, 6))
    f_up = 0.42

    Q[2, 0] += Q_rs
    Q[0, 3] += Q_rs
    Q[3, 2] += Q_rs

    Q_mag_low = (1.0 - f_up * alpha_cav) * Q_mag
    Q[2, 1] += Q_mag_low
    Q[1, 3] += Q_mag_low
    Q[3, 2] += Q_mag_low

    Q_mag_up = (f_up * alpha_cav) * Q_mag
    Q[2, 1] += Q_mag_up
    Q[1, 3] += Q_mag_up
    Q[3, 5] += Q_mag_up
    Q[5, 4] += Q_mag_up
    Q[4, 2] += Q_mag_up

    for a, b, q_val in [(2, 3, Q_ex_23), (4, 5, Q_ex_45), (2, 4, Q_ex_24), (3, 5, Q_ex_35)]:
        Q[a, b] += q_val
        Q[b, a] += q_val

    U_zones = np.zeros(6)
    for i in [2, 3, 5]:
        Pr_i = p.cp * mu[i] / p.k_therm
        mu_wall = apparent_viscosity(max(gamma_mag * 0.2, 1.0), 0.5 * (T_zones[i] + T_j), p)
        Re_eff = Re_mag * (mu[1] / mu[i])
        if i in [2, 3]:
            Re_eff += 0.3 * Re_rs * (mu[0] / mu[i])
        else:
            Re_eff *= alpha_cav
        Nu_i = 0.54 * (max(Re_eff, 1.0) ** 0.67) * (Pr_i ** 0.33) * ((mu[i] / mu_wall) ** 0.14)
        h_in = max(Nu_i * p.k_therm / p.T_tank, 25.0)
        U_zones[i] = 1.0 / (1.0 / h_in + p.t_wall / p.k_wall + 1.0 / p.h_jacket + p.R_foul)

    A_eye = 0.25 * np.pi * (0.55 * p.D_rs) ** 2
    v_suc = Q_rs / A_eye
    P_static_eye = p.P_headspace + p.rho * 9.81 * H_liq - 0.5 * p.rho * (v_suc**2) * (1.0 + p.K_suction_loss)
    P_vap_0 = vapor_pressure_antoine(T_zones[0], p)
    cavitation_margin_kPa = (P_static_eye - P_vap_0) / 1000.0
    dT_pass_rs = P_zone[0] / (p.rho * p.cp * max(Q_rs, 1e-7)) if N_rs > 0 else 0.0

    Q_wall_loss = U_zones * A_jacket * (T_zones - T_j)
    S_gen_total = float(np.sum(P_zone / T_zones) + np.sum(Q_wall_loss * (1.0 / T_j - 1.0 / T_zones)))

    nu_0 = mu[0] / p.rho
    tau_E_0 = 17.3 * np.sqrt(nu_0 / max(eps[0], 1e-6)) if N_rs > 0 else np.nan
    eta_0_um = ((nu_0**3 / max(eps[0], 1e-6)) ** 0.25) * 1e6 if N_rs > 0 else np.nan

    return {
        "Q": Q, "P_zone": P_zone, "P_mag": P_mag, "P_rs": P_rs,
        "Q_mag": Q_mag, "Q_rs": Q_rs, "eps": eps, "mu": mu,
        "Re_mag": Re_mag, "Re_rs": Re_rs, "U_zones": U_zones,
        "Q_wall_loss": Q_wall_loss, "H_c": H_c, "cav_ratio": cav_ratio,
        "alpha_cav": alpha_cav, "dT_pass_rs": dT_pass_rs,
        "cavitation_margin_kPa": cavitation_margin_kPa, "S_gen_total": S_gen_total,
        "tau_E_0_ms": tau_E_0 * 1000.0 if not np.isnan(tau_E_0) else np.nan,
        "eta_0_um": eta_0_um,
    }


def dae_rhs(t, y, p: VisiMixExtendedParams, V: np.ndarray, A_jacket: np.ndarray, H_liq: float):
    T_zones = y[0:6]
    T_j = y[6]
    C_zones = y[7:13]

    alg = solve_algebraic_state(T_zones, T_j, p, V, A_jacket, H_liq)
    Q = alg["Q"]
    P_zone = alg["P_zone"]
    Q_wall_loss = alg["Q_wall_loss"]

    dTdt = np.zeros(6)
    dCdt = np.zeros(6)
    for i in range(6):
        inflow_T = np.sum(Q[:, i] * T_zones)
        outflow_T = np.sum(Q[i, :]) * T_zones[i]
        inflow_C = np.sum(Q[:, i] * C_zones)
        outflow_C = np.sum(Q[i, :]) * C_zones[i]
        dTdt[i] = (inflow_T - outflow_T) / V[i] + (P_zone[i] - Q_wall_loss[i]) / (p.rho * p.cp * V[i])
        dCdt[i] = (inflow_C - outflow_C) / V[i]

    dTj_dt = (p.m_dot_j * p.cp_j * (p.T_j_in - T_j) + np.sum(Q_wall_loss)) / (p.rho_j * p.cp_j * p.V_jacket)
    return np.concatenate([dTdt, [dTj_dt], dCdt])


# ==============================================================================
# 3. VISIMIX-EQUIVALENT DIAGNOSTICS ENGINE
# ==============================================================================
def solve_swirl_velocity(M_total: float, mu_wall: float, H_liq: float, p: VisiMixExtendedParams) -> float:
    A_wet = np.pi * p.T_tank * H_liq + 1.15 * 0.25 * np.pi * p.T_tank**2
    W_b = p.baffle_width_ratio * p.T_tank
    A_baffle = W_b * H_liq
    r_baffle = 0.5 * p.T_tank - 0.5 * W_b
    C_D_baffle = 1.8
    C_off = 0.35 * (p.off_center_ratio / 0.15) if p.off_center_ratio > 0 else 0.0

    v_theta = 0.5
    for _ in range(8):
        Re_w = max(p.rho * v_theta * p.T_tank / max(mu_wall, 1e-4), 1.0)
        f_w = fanning_friction(Re_w, p)
        geom_drag = (
            f_w * A_wet * (0.5 * p.T_tank)
            + p.n_baffles * C_D_baffle * A_baffle * r_baffle
            + C_off * A_wet * (0.5 * p.T_tank)
        )
        v_new = np.sqrt(max(2.0 * M_total / (p.rho * max(geom_drag, 1e-6)), 0.0))
        v_theta = 0.5 * v_theta + 0.5 * v_new

    v_tip_mag = np.pi * (p.N_mag_rpm / 60.0) * p.D_mag
    return min(v_theta, 0.85 * max(v_tip_mag, 0.1))


def terminal_settling_velocity(p: VisiMixExtendedParams, mu_liq: float) -> float:
    """Uses CalebBell/fluids v_terminal when installed; falls back to Schiller-Naumann."""
    delta_rho = abs(p.rho_solid - p.rho)
    if delta_rho < 1e-3:
        return 0.0
    if HAS_FLUIDS:
        try:
            return float(fluids_v_terminal(D=p.d_particle, rhop=p.rho_solid, rho=p.rho, mu=max(mu_liq, 1e-4)))
        except Exception:
            pass
    g = 9.81
    v_t = (g * delta_rho * p.d_particle**2) / (18.0 * max(mu_liq, 1e-4))
    for _ in range(10):
        Re_p = max(p.rho * v_t * p.d_particle / max(mu_liq, 1e-4), 1e-6)
        C_D = (24.0 / Re_p) * (1.0 + 0.15 * (Re_p ** 0.687)) if Re_p < 1000 else 0.44
        v_new = np.sqrt((4.0 * g * p.d_particle * delta_rho) / (3.0 * p.rho * C_D))
        v_t = 0.5 * v_t + 0.5 * v_new
    return v_t


def compute_visimix_diagnostics(t_arr, y_arr, p: VisiMixExtendedParams, V, A_jacket, H_liq) -> dict:
    T_end = y_arr[0:6, -1]
    Tj_end = y_arr[6, -1]
    alg = solve_algebraic_state(T_end, Tj_end, p, V, A_jacket, H_liq)

    N_mag = p.N_mag_rpm / 60.0
    N_rs = p.N_rs_rpm / 60.0
    g = 9.81
    w_vol = V / p.V_total

    C_traj = y_arr[7:13, :]
    C_mean = np.sum(w_vol[:, None] * C_traj, axis=0)
    CoV = np.sqrt(np.sum(w_vol[:, None] * (C_traj - C_mean[None, :]) ** 2, axis=0)) / C_mean

    def interp_blend(target_cov):
        idx = np.where(CoV <= target_cov)[0]
        if len(idx) == 0:
            return np.nan
        k = idx[0]
        if k == 0:
            return 0.0
        frac = (CoV[k - 1] - target_cov) / max(CoV[k - 1] - CoV[k], 1e-12)
        return float(t_arr[k - 1] + frac * (t_arr[k] - t_arr[k - 1]))

    t_95 = interp_blend(0.05)
    t_99 = interp_blend(0.01)

    P_mag, P_rs = alg["P_mag"], alg["P_rs"]
    P_tot = P_mag + P_rs
    M_mag = P_mag / max(2.0 * np.pi * N_mag, 1e-6) if N_mag > 0 else 0.0
    M_rs = P_rs / max(2.0 * np.pi * N_rs, 1e-6) if N_rs > 0 else 0.0
    v_tip_mag = np.pi * N_mag * p.D_mag
    v_tip_rs = np.pi * N_rs * p.D_rs

    Fr_mag = (N_mag**2) * p.D_mag / g
    We_rs = p.rho * (N_rs**2) * (p.D_rs**3) / max(p.sigma_int, 1e-6)
    P_per_V_kW_m3 = (P_tot / 1000.0) / p.V_total
    P_per_m_W_kg = P_tot / (p.rho * p.V_total)

    Q = alg["Q"]
    A_cross = 0.25 * np.pi * p.T_tank**2
    A_rad_cyl = np.pi * (0.5 * p.T_tank) * (0.5 * H_liq)
    A_stator_slots = np.pi * p.D_rs * p.h_stator * p.stator_open_frac
    A_mag_discharge = np.pi * p.D_mag * p.blade_width_mag
    A_bottom_swept = 0.25 * np.pi * (p.T_tank**2) * 0.35

    v_jet_mag = alg["Q_mag"] / max(A_mag_discharge, 1e-6)
    v_jet_rs = alg["Q_rs"] / max(A_stator_slots, 1e-6)
    v_ax_up = Q[3, 5] / (0.5 * A_cross)
    v_ax_down = Q[4, 2] / (0.5 * A_cross)
    v_rad_low = (Q[2, 3] + Q[1, 3] + Q[0, 3]) / A_rad_cyl
    v_rad_up = (Q[5, 4] + Q[4, 5]) / A_rad_cyl
    v_bottom = (Q[2, 1] + Q[2, 0]) / A_bottom_swept

    mu_wall_avg = 0.5 * (alg["mu"][3] + alg["mu"][5])
    v_theta = solve_swirl_velocity(M_mag + 0.3 * M_rs, mu_wall_avg, H_liq, p)
    v_wall = np.sqrt(v_ax_up**2 + v_theta**2)
    v_surf = np.sqrt(v_rad_up**2 + (0.85 * v_theta) ** 2)

    v_zones = np.array([
        v_jet_rs,
        v_jet_mag,
        v_bottom,
        np.sqrt(v_ax_up**2 + v_rad_low**2 + (0.5 * v_theta) ** 2),
        np.sqrt(v_ax_down**2 + v_rad_up**2),
        np.sqrt(v_ax_up**2 + v_rad_up**2),
    ])

    t_circ_bulk = p.V_total / max(alg["Q_mag"] + alg["Q_rs"], 1e-9)
    t_turnover_rs = p.V_total / max(alg["Q_rs"], 1e-9) if N_rs > 0 else np.inf

    eps = alg["eps"]
    mu = alg["mu"]
    nu = mu / p.rho
    eps_avg = float(np.sum(w_vol * eps))
    eps_max = float(np.max(eps))
    eps_ratio = eps_max / max(eps_avg, 1e-9)

    gamma_zones = np.sqrt(np.maximum(eps, 1e-9) / np.maximum(nu, 1e-7))
    gamma_zones[0] = (np.pi * N_rs * p.D_rs) / p.delta_gap if N_rs > 0 else 0.0
    gamma_zones[1] = p.k_s_mag * N_mag if N_mag > 0 else 0.0
    tau_zones = mu * gamma_zones

    gamma_avg = float(np.sum(w_vol * gamma_zones))
    tau_avg = float(np.sum(w_vol * tau_zones))
    Re_w = max(p.rho * v_wall * p.T_tank / max(mu_wall_avg, 1e-4), 1.0)
    f_w = fanning_friction(Re_w, p)
    tau_wall = 0.5 * f_w * p.rho * (v_wall**2)
    gamma_wall = tau_wall / max(mu_wall_avg, 1e-4)

    L_turb = 0.1 * p.D_mag
    u_rms_max = (eps_max * (p.delta_gap * 2.0)) ** (1.0 / 3.0)
    u_rms_avg = (eps_avg * L_turb) ** (1.0 / 3.0)
    eta_zones_um = ((nu**3 / np.maximum(eps, 1e-9)) ** 0.25) * 1e6
    eta_min_um = float(np.min(eta_zones_um))
    eta_avg_um = float(np.sum(w_vol * eta_zones_um))
    D_t_avg = 0.05 * (eps_avg * (L_turb**4)) ** (1.0 / 3.0)
    tau_E_bulk_ms = float(17.3 * np.sqrt(np.mean(nu[2:]) / max(np.mean(eps[2:]), 1e-9)) * 1000.0)

    H_c = alg["H_c"]
    D_c = min(H_c / 0.45, p.T_tank)
    V_cav = min(0.25 * np.pi * (D_c**2) * H_c, p.V_total)
    dead_pct_cavern = max(0.0, (1.0 - V_cav / p.V_total) * 100.0) if p.tau_y_ref > 1e-4 else 0.0

    stagnant_mask = v_zones < p.v_dead_crit
    dead_pct_vel = float(np.sum(w_vol[stagnant_mask]) * 100.0)
    dead_zone_pct = max(dead_pct_cavern, dead_pct_vel)
    stagnant_zones = [f"Z{i}" for i in range(6) if stagnant_mask[i]]

    H_v = ((v_theta**2) / (2.0 * g)) * (1.0 + np.log(max(p.T_tank / p.D_mag, 1.1)))
    vortex_clearance_m = H_liq - H_v
    if H_v >= 0.85 * H_liq:
        air_entrainment = "HIGH RISK (Vortex reaches bottom impeller)"
    elif H_v >= 0.45 * H_liq or v_surf > 0.65:
        air_entrainment = "MODERATE (Surface dipping / micro-bubble risk)"
    else:
        air_entrainment = "LOW / SAFE"

    def classify_re(Re_val):
        if Re_val < 10:
            return "Laminar"
        elif Re_val < 1e4:
            return "Transitional"
        return "Turbulent"

    regime_mag = classify_re(alg["Re_mag"])
    regime_rs = classify_re(alg["Re_rs"])

    if v_theta > 1.5 * max(v_ax_up, v_rad_low):
        mixing_type = "Tangential Swirl-Dominated (Unbaffled / Weak Axial Turnover)"
    elif v_ax_up >= 0.7 * v_rad_low:
        mixing_type = "Balanced Axial-Radial Macro + Localized High-Shear"
    else:
        mixing_type = "Radial-Dominated Lower Loop + High-Shear Dispersion"

    A_tot_j = np.sum(A_jacket)
    U_avg = float(np.sum(alg["U_zones"] * A_jacket) / max(A_tot_j, 1e-6))
    Q_jacket_W = float(np.sum(alg["Q_wall_loss"]))
    R_ext = p.t_wall / p.k_wall + 1.0 / p.h_jacket + p.R_foul
    h_in_avg = 1.0 / max((1.0 / max(U_avg, 1e-3)) - R_ext, 1e-5)
    Nu_avg = h_in_avg * p.T_tank / p.k_therm
    Pr_avg = p.cp * float(np.sum(w_vol * mu)) / p.k_therm
    net_heat_W = P_tot - Q_jacket_W

    eps_emuls = max(eps[0], eps[1], 1e-6)
    gamma_emuls = max(gamma_zones[0], gamma_zones[1], 1e-4)
    mu_emuls = mu[0] if N_rs > 0 else mu[1]

    d_max_inert = 0.725 * ((p.sigma_int / p.rho) ** 0.6) * (eps_emuls ** -0.4)
    visc_ratio = p.mu_disp / max(mu_emuls, 1e-5)
    Ca_crit = 0.5 * (1.0 + 0.1 * np.log10(max(visc_ratio, 0.1)) ** 2)
    d_max_visc = (2.0 * p.sigma_int * Ca_crit) / max(mu_emuls * gamma_emuls, 1e-6)

    if d_max_inert * 1e6 > eta_min_um:
        d_max_m = d_max_inert
        breakup_regime = "Turbulent Inertial Subrange (Hinze-Kolmogorov)"
    else:
        d_max_m = min(d_max_inert, d_max_visc)
        breakup_regime = "Turbulent Viscous / Shear Subrange (Taylor)"

    d_32_um = 0.55 * d_max_m * 1e6
    d_max_um = d_max_m * 1e6
    interfacial_area_m2_m3 = 6.0 * p.phi_disp / max(d_32_um * 1e-6, 1e-9)

    nu_bulk = float(np.sum(w_vol[2:] * nu[2:]) / np.sum(w_vol[2:]))
    mu_bulk = nu_bulk * p.rho
    X_wt_pct = 100.0 * p.w_solid_frac / max(1.0 - p.w_solid_frac, 1e-6)
    delta_rho_rel = abs(p.rho_solid - p.rho) / p.rho

    if delta_rho_rel > 1e-4 and p.w_solid_frac > 0:
        N_js_rps = (
            p.S_zwietering
            * (nu_bulk ** 0.1)
            * ((g * delta_rho_rel) ** 0.45)
            * (X_wt_pct ** 0.13)
            * (p.d_particle ** 0.2)
            * (p.D_mag ** -0.85)
        )
        N_js_rpm = N_js_rps * 60.0
        N_ratio = p.N_mag_rpm / max(N_js_rpm, 1e-3)
        if N_ratio < 0.7:
            susp_quality = "SETTLED / FILLETING RISK"
        elif N_ratio < 1.0:
            susp_quality = "PARTIAL SUSPENSION"
        elif N_ratio < 1.35:
            susp_quality = "COMPLETE OFF-BOTTOM SUSPENSION"
        else:
            susp_quality = "UNIFORM / HOMOGENEOUS SUSPENSION"
    else:
        N_js_rpm, N_ratio, susp_quality = 0.0, np.inf, "NEUTRALLY BUOYANT / NO SOLIDS"

    v_settling = terminal_settling_velocity(p, mu_bulk)
    Sc = nu_bulk / max(p.D_AB, 1e-12)
    Re_eps_p = (eps_avg ** (1.0 / 3.0)) * (p.d_particle ** (4.0 / 3.0)) / max(nu_bulk, 1e-7)
    Sh_sl = 2.0 + 0.52 * (Re_eps_p ** 0.52) * (Sc ** (1.0 / 3.0))
    k_sl_m_s = Sh_sl * p.D_AB / max(p.d_particle, 1e-9)

    T_bulk_K = float(np.sum(w_vol * T_end))
    dlvo = compute_dlvo_stability(p, T_bulk_K, gamma_avg, mu_bulk)

    # FlowMLLab-style Conservation Gate Check
    mass_balance_err = float(np.max(np.abs(np.sum(Q, axis=0) - np.sum(Q, axis=1))))
    tracer_mass_err_pct = abs(float(C_mean[-1]) - 1.0) * 100.0

    return {
        "H_liq": H_liq, "V_zones": V, "CoV": CoV,
        "P_mag_W": P_mag, "P_rs_W": P_rs, "P_tot_W": P_tot,
        "M_mag_Nm": M_mag, "M_rs_Nm": M_rs,
        "P_per_V_kW_m3": P_per_V_kW_m3, "P_per_m_W_kg": P_per_m_W_kg,
        "v_tip_mag": v_tip_mag, "v_tip_rs": v_tip_rs,
        "Re_mag": alg["Re_mag"], "Re_rs": alg["Re_rs"], "Fr_mag": Fr_mag, "We_rs": We_rs,
        "v_jet_mag": v_jet_mag, "v_jet_rs": v_jet_rs,
        "v_ax_up": v_ax_up, "v_ax_down": v_ax_down,
        "v_rad_low": v_rad_low, "v_bottom": v_bottom,
        "v_theta": v_theta, "v_wall": v_wall, "v_surf": v_surf,
        "v_zones": v_zones, "t_circ_bulk_s": t_circ_bulk, "t_turnover_rs_s": t_turnover_rs,
        "eps_zones": eps, "eps_max": eps_max, "eps_avg": eps_avg, "eps_ratio": eps_ratio,
        "u_rms_max": u_rms_max, "u_rms_avg": u_rms_avg, "L_turb_mm": L_turb * 1000.0,
        "D_t_avg": D_t_avg, "eta_min_um": eta_min_um, "eta_avg_um": eta_avg_um,
        "gamma_zones": gamma_zones, "gamma_max": float(np.max(gamma_zones)),
        "gamma_avg": gamma_avg, "gamma_wall": gamma_wall,
        "tau_zones": tau_zones, "tau_max": float(np.max(tau_zones)),
        "tau_avg": tau_avg, "tau_wall": tau_wall,
        "mu_zones_cP": mu * 1000.0,
        "t_95_s": t_95, "t_99_s": t_99,
        "tau_E_gap_ms": alg["tau_E_0_ms"], "tau_E_bulk_ms": tau_E_bulk_ms,
        "dead_zone_pct": dead_zone_pct, "stagnant_zones": stagnant_zones,
        "H_c_ratio": alg["cav_ratio"], "alpha_cav": alg["alpha_cav"],
        "H_v_mm": H_v * 1000.0, "vortex_clearance_m": vortex_clearance_m,
        "air_entrainment": air_entrainment,
        "regime_mag": regime_mag, "regime_rs": regime_rs, "mixing_type": mixing_type,
        "U_avg": U_avg, "h_in_avg": h_in_avg, "Nu_avg": Nu_avg, "Pr_avg": Pr_avg,
        "Q_jacket_W": Q_jacket_W, "net_heat_W": net_heat_W,
        "dT_pass_rs_C": alg["dT_pass_rs"],
        "T_gap_C": float(T_end[0] - 273.15), "T_bulk_C": T_bulk_K - 273.15,
        "cavitation_margin_kPa": alg["cavitation_margin_kPa"], "S_gen_W_K": alg["S_gen_total"],
        "d_max_um": d_max_um, "d_32_um": d_32_um,
        "interfacial_area": interfacial_area_m2_m3, "breakup_regime": breakup_regime,
        "N_js_rpm": N_js_rpm, "N_over_Njs": N_ratio, "susp_quality": susp_quality,
        "v_settling_mm_s": v_settling * 1000.0, "Sh_sl": Sh_sl, "k_sl_mm_s": k_sl_m_s * 1000.0,
        "dlvo": dlvo,
        "mass_balance_err": mass_balance_err,
        "tracer_mass_err_pct": tracer_mass_err_pct,
    }


@st.cache_data(show_spinner=False)
def run_cached_dae(p_dict: dict, t_end_s: float):
    p = VisiMixExtendedParams(**p_dict)
    V, A_jacket, H_liq = compute_geometry(p)

    T0 = np.full(6, p.T_init)
    C0 = np.zeros(6)
    C0[p.C_pulse_zone] = p.V_total / V[p.C_pulse_zone]
    y0 = np.concatenate([T0, [p.T_j_in], C0])
    t_eval = np.linspace(0.0, t_end_s, 300)

    sol = solve_ivp(
        dae_rhs, (0.0, t_end_s), y0, method="BDF", t_eval=t_eval,
        args=(p, V, A_jacket, H_liq), rtol=1e-5, atol=1e-7,
    )

    mu_hist = np.zeros((len(sol.t), 6))
    s_gen_hist = np.zeros(len(sol.t))
    cav_hist = np.zeros(len(sol.t))
    for k in range(len(sol.t)):
        alg_k = solve_algebraic_state(sol.y[0:6, k], sol.y[6, k], p, V, A_jacket, H_liq)
        mu_hist[k, :] = alg_k["mu"] * 1000.0
        s_gen_hist[k] = alg_k["S_gen_total"]
        cav_hist[k] = alg_k["cavitation_margin_kPa"]

    diag = compute_visimix_diagnostics(sol.t, sol.y, p, V, A_jacket, H_liq)
    return sol.t, sol.y, mu_hist, s_gen_hist, cav_hist, diag


# ==============================================================================
# 4. LIVE 2D SVG CROSS-SECTION RENDERER
# ==============================================================================
def render_vessel_svg(p: VisiMixExtendedParams, T_zones_C: np.ndarray, T_j_C: float,
                      diag: dict, t_current_s: float) -> str:
    all_T = np.append(T_zones_C, T_j_C)
    T_min, T_max = float(np.min(all_T)), float(np.max(all_T))
    T_span = max(T_max - T_min, 1.0)
    cmap = plt.get_cmap("RdYlBu_r")

    def t_color(temp_c: float) -> str:
        return mcolors.to_hex(cmap(np.clip((temp_c - T_min) / T_span, 0.0, 1.0)))

    def text_contrast(hex_col: str) -> str:
        r, g, b = mcolors.to_rgb(hex_col)
        return "#0f172a" if (0.299 * r + 0.587 * g + 0.114 * b) > 0.52 else "#ffffff"

    c_z = [t_color(float(T_zones_C[i])) for i in range(6)]
    t_z = [text_contrast(c) for c in c_z]
    c_jac = t_color(float(T_j_C))

    cx, W, wall_w = 250.0, 260.0, 50.0
    x_l, x_r = cx - W / 2.0, cx + W / 2.0
    x_cl, x_cr = x_l + wall_w, x_r - wall_w
    y_top_head, y_surf, y_mid, y_cyl_bot, y_dish_bot = 55.0, 110.0, 255.0, 395.0, 445.0
    H_px = y_dish_bot - y_surf

    x_mag = cx - max(p.off_center_ratio, 0.10) * W * 1.15
    x_rs = cx + 0.24 * W

    H_liq_m = max(diag["H_liq"], 0.05)
    vortex_frac = float(np.clip((diag["H_v_mm"] / 1000.0) / H_liq_m, 0.0, 0.96))
    Hv_px = vortex_frac * H_px
    y_vortex_tip = y_surf + Hv_px

    vortex_curve = (
        f"M {x_l:.1f} {y_surf:.1f} "
        f"C {x_l + 45:.1f} {y_surf:.1f}, {x_mag - 28:.1f} {y_surf + 0.35*Hv_px:.1f}, {x_mag:.1f} {y_vortex_tip:.1f} "
        f"C {x_mag + 28:.1f} {y_surf + 0.35*Hv_px:.1f}, {x_r - 45:.1f} {y_surf:.1f}, {x_r:.1f} {y_surf:.1f}"
    )
    headspace_poly = (
        f"M {x_l:.1f} {y_top_head + 35:.1f} Q {cx:.1f} {y_top_head - 25:.1f}, {x_r:.1f} {y_top_head + 35:.1f} "
        f"L {x_r:.1f} {y_surf:.1f} "
        f"C {x_r - 45:.1f} {y_surf:.1f}, {x_mag + 28:.1f} {y_surf + 0.35*Hv_px:.1f}, {x_mag:.1f} {y_vortex_tip:.1f} "
        f"C {x_mag - 28:.1f} {y_surf + 0.35*Hv_px:.1f}, {x_l + 45:.1f} {y_surf:.1f}, {x_l:.1f} {y_surf:.1f} Z"
    )

    cav_frac = float(np.clip(diag["H_c_ratio"], 0.12, 1.05))
    y_cav_top = y_dish_bot - min(cav_frac, 1.0) * H_px
    cavern_svg = ""
    if p.tau_y_ref > 1e-4 or cav_frac < 0.98:
        cav_rx = W * 0.48
        cav_ry = max((y_dish_bot - y_cav_top) * 0.92, 24.0)
        cav_cy = y_dish_bot - 10.0
        cav_label_y = max(y_cav_top - 6.0, y_surf + 16.0)
        stagnant_overlay = ""
        if diag["dead_zone_pct"] >= 5.0 and y_cav_top > y_surf + 10:
            stagnant_overlay = (
                f'<rect x="{x_l}" y="{y_surf}" width="{W}" height="{max(y_cav_top - y_surf, 0):.1f}" '
                f'fill="url(#deadHatch)" opacity="0.45" clip-path="url(#vesselClip)"/>'
            )
        cavern_svg = f"""
        {stagnant_overlay}
        <path d="M {cx - cav_rx:.1f} {cav_cy:.1f} A {cav_rx:.1f} {cav_ry:.1f} 0 0 1 {cx + cav_rx:.1f} {cav_cy:.1f}"
              fill="none" stroke="#f59e0b" stroke-width="2.6" stroke-dasharray="7,5" clip-path="url(#vesselClip)"/>
        <rect x="{cx - 72:.1f}" y="{cav_label_y - 12:.1f}" width="144" height="17" rx="4" fill="#0f172a" fill-opacity="0.78"/>
        <text x="{cx:.1f}" y="{cav_label_y:.1f}" text-anchor="middle" fill="#fcd34d" font-size="10.5" font-weight="600">
          Cavern Hc/H = {diag['H_c_ratio']:.2f}
        </text>
        """

    baffles_svg = ""
    if p.n_baffles > 0:
        bw = max(p.baffle_width_ratio * W, 10.0)
        baffles_svg = f"""
        <rect x="{x_l + 3:.1f}" y="{y_surf + 15:.1f}" width="{bw:.1f}" height="{y_cyl_bot - y_surf - 25:.1f}" fill="#64748b" stroke="#1e293b" stroke-width="1.2" opacity="0.88"/>
        <rect x="{x_r - bw - 3:.1f}" y="{y_surf + 15:.1f}" width="{bw:.1f}" height="{y_cyl_bot - y_surf - 25:.1f}" fill="#64748b" stroke="#1e293b" stroke-width="1.2" opacity="0.88"/>
        """

    def vel_stroke(v: float, v_ref: float = 0.8):
        if v < 1e-3:
            return 0.0, 0.0
        return float(np.clip(1.6 + 4.4 * (v / max(v_ref, 0.1)), 1.6, 6.2)), float(np.clip(0.35 + 0.65 * (v / max(v_ref, 0.1)), 0.35, 0.96))

    w_ax_u, op_ax_u = vel_stroke(diag["v_ax_up"], 0.5)
    w_ax_d, op_ax_d = vel_stroke(diag["v_ax_down"], 0.5)
    w_jmag, op_jmag = vel_stroke(diag["v_jet_mag"], 2.5)
    w_jrs, op_jrs = vel_stroke(diag["v_jet_rs"], 5.0)
    w_swirl, op_swirl = vel_stroke(diag["v_theta"], 1.2)

    arrows = []
    if w_ax_u > 0:
        for ax_x in [x_l + wall_w * 0.5, x_r - wall_w * 0.5]:
            arrows.append(f'<line x1="{ax_x:.1f}" y1="{y_mid + 48:.1f}" x2="{ax_x:.1f}" y2="{y_mid - 52:.1f}" stroke="#0f172a" stroke-width="{w_ax_u:.1f}" opacity="{op_ax_u:.2f}" marker-end="url(#arrDark)"/>')
    if w_ax_d > 0:
        arrows.append(f'<line x1="{cx:.1f}" y1="{y_mid - 48:.1f}" x2="{cx:.1f}" y2="{y_mid + 52:.1f}" stroke="#0f172a" stroke-width="{w_ax_d:.1f}" opacity="{op_ax_d:.2f}" marker-end="url(#arrDark)"/>')
    if w_jmag > 0:
        arrows.append(f'<path d="M {x_mag - 14:.1f} {y_cyl_bot + 10:.1f} Q {x_l + 24:.1f} {y_cyl_bot + 4:.1f}, {x_l + 24:.1f} {y_cyl_bot - 36:.1f}" fill="none" stroke="#1e293b" stroke-width="{w_jmag:.1f}" opacity="{op_jmag:.2f}" marker-end="url(#arrDark)"/>')
        arrows.append(f'<line x1="{x_mag + 18:.1f}" y1="{y_cyl_bot + 12:.1f}" x2="{x_mag + 54:.1f}" y2="{y_cyl_bot + 2:.1f}" stroke="#1e293b" stroke-width="{w_jmag:.1f}" opacity="{op_jmag:.2f}" marker-end="url(#arrDark)"/>')
    if w_jrs > 0:
        arrows.append(f'<path d="M {x_rs + 18:.1f} {y_cyl_bot + 10:.1f} Q {x_r - 22:.1f} {y_cyl_bot + 4:.1f}, {x_r - 22:.1f} {y_cyl_bot - 42:.1f}" fill="none" stroke="#dc2626" stroke-width="{w_jrs:.1f}" opacity="{op_jrs:.2f}" marker-end="url(#arrRed)"/>')
        arrows.append(f'<line x1="{x_rs - 18:.1f}" y1="{y_cyl_bot + 10:.1f}" x2="{x_rs - 52:.1f}" y2="{y_cyl_bot - 4:.1f}" stroke="#dc2626" stroke-width="{w_jrs:.1f}" opacity="{op_jrs:.2f}" marker-end="url(#arrRed)"/>')
    if w_swirl > 0:
        arrows.append(f'<path d="M {cx - 50:.1f} {y_surf + 26:.1f} A 55 12 0 0 0 {cx + 50:.1f} {y_surf + 26:.1f}" fill="none" stroke="#0369a1" stroke-width="{min(w_swirl, 3.5):.1f}" stroke-dasharray="4,3" opacity="{op_swirl:.2f}" marker-end="url(#arrBlue)"/>')
    arrows_svg = "\n".join(arrows)

    cb_stops = "\n".join(f'<stop offset="{int(frac * 100)}%" stop-color="{mcolors.to_hex(cmap(1.0 - frac))}"/>' for frac in np.linspace(0.0, 1.0, 9))
    vessel_inner_path = f"M {x_l:.1f} {y_top_head + 35:.1f} Q {cx:.1f} {y_top_head - 25:.1f}, {x_r:.1f} {y_top_head + 35:.1f} L {x_r:.1f} {y_cyl_bot:.1f} Q {x_r:.1f} {y_dish_bot:.1f}, {cx:.1f} {y_dish_bot:.1f} Q {x_l:.1f} {y_dish_bot:.1f}, {x_l:.1f} {y_cyl_bot:.1f} Z"
    j_pad = 14.0
    jacket_path = (
        f"M {x_l - j_pad:.1f} {y_surf + 22:.1f} L {x_l - j_pad:.1f} {y_cyl_bot + 4:.1f} "
        f"Q {x_l - j_pad:.1f} {y_dish_bot + j_pad:.1f}, {cx:.1f} {y_dish_bot + j_pad:.1f} "
        f"Q {x_r + j_pad:.1f} {y_dish_bot + j_pad:.1f}, {x_r + j_pad:.1f} {y_cyl_bot + 4:.1f} "
        f"L {x_r + j_pad:.1f} {y_surf + 22:.1f} L {x_r:.1f} {y_surf + 22:.1f} L {x_r:.1f} {y_cyl_bot:.1f} "
        f"Q {x_r:.1f} {y_dish_bot:.1f}, {cx:.1f} {y_dish_bot:.1f} Q {x_l:.1f} {y_dish_bot:.1f}, {x_l:.1f} {y_cyl_bot:.1f} "
        f"L {x_l:.1f} {y_surf + 22:.1f} Z"
    )

    air_badge_col = "#dc2626" if "HIGH" in diag["air_entrainment"] else ("#d97706" if "MODERATE" in diag["air_entrainment"] else "#16a34a")
    T_mid_lbl = 0.5 * (T_min + T_max)

    return f"""
    <div style="display:flex; justify-content:center; background:#ffffff; border:1px solid #e2e8f0; border-radius:10px; padding:8px;">
    <svg viewBox="0 0 720 520" width="100%" style="max-width:860px; font-family:Inter, system-ui, -apple-system, sans-serif;">
      <defs>
        <clipPath id="vesselClip"><path d="{vessel_inner_path}"/></clipPath>
        <linearGradient id="tempGrad" x1="0%" y1="0%" x2="0%" y2="100%">{cb_stops}</linearGradient>
        <pattern id="deadHatch" width="10" height="10" patternTransform="rotate(45 0 0)" patternUnits="userSpaceOnUse">
          <line x1="0" y1="0" x2="0" y2="10" stroke="#475569" stroke-width="2.2"/>
        </pattern>
        <marker id="arrDark" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#0f172a"/></marker>
        <marker id="arrRed" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#dc2626"/></marker>
        <marker id="arrBlue" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#0369a1"/></marker>
      </defs>

      <text x="20" y="24" font-size="14" font-weight="700" fill="#0f172a">Live 6-Compartment GMP Vessel Cross-Section (t = {t_current_s:.0f} s)</text>
      <text x="20" y="41" font-size="11" fill="#475569">{p.V_total*1000:.0f} L | T = {p.T_tank:.2f} m | H = {H_liq_m:.2f} m | Baffles = {p.n_baffles} | Mag = {p.N_mag_rpm:.0f} RPM | R-S = {p.N_rs_rpm:.0f} RPM</text>

      <path d="{jacket_path}" fill="{c_jac}" stroke="#334155" stroke-width="1.8"/>
      <text x="{x_l - j_pad - 6:.1f}" y="{y_mid + 65:.1f}" text-anchor="end" font-size="10" font-weight="600" fill="#334155">Jacket</text>
      <text x="{x_l - j_pad - 6:.1f}" y="{y_mid + 78:.1f}" text-anchor="end" font-size="10" fill="#475569">{T_j_C:.1f} °C</text>

      <g clip-path="url(#vesselClip)">
        <rect x="{x_l}" y="{y_surf}" width="{wall_w}" height="{y_mid - y_surf}" fill="{c_z[5]}"/>
        <rect x="{x_cr}" y="{y_surf}" width="{wall_w}" height="{y_mid - y_surf}" fill="{c_z[5]}"/>
        <rect x="{x_cl}" y="{y_surf}" width="{x_cr - x_cl}" height="{y_mid - y_surf}" fill="{c_z[4]}"/>
        <rect x="{x_l}" y="{y_mid}" width="{wall_w}" height="{y_dish_bot - y_mid}" fill="{c_z[3]}"/>
        <rect x="{x_cr}" y="{y_mid}" width="{wall_w}" height="{y_dish_bot - y_mid}" fill="{c_z[3]}"/>
        <rect x="{x_cl}" y="{y_mid}" width="{x_cr - x_cl}" height="{y_dish_bot - y_mid}" fill="{c_z[2]}"/>

        <line x1="{x_l}" y1="{y_mid}" x2="{x_r}" y2="{y_mid}" stroke="#ffffff" stroke-width="1.2" stroke-dasharray="4,4" opacity="0.7"/>
        <line x1="{x_cl}" y1="{y_surf}" x2="{x_cl}" y2="{y_dish_bot}" stroke="#ffffff" stroke-width="1.2" stroke-dasharray="4,4" opacity="0.7"/>
        <line x1="{x_cr}" y1="{y_surf}" x2="{x_cr}" y2="{y_dish_bot}" stroke="#ffffff" stroke-width="1.2" stroke-dasharray="4,4" opacity="0.7"/>

        <ellipse cx="{x_mag:.1f}" cy="{y_cyl_bot + 16:.1f}" rx="34" ry="20" fill="{c_z[1]}" stroke="#0f172a" stroke-width="1.5" stroke-dasharray="3,2"/>
        <rect x="{x_rs - 24:.1f}" y="{y_cyl_bot - 4:.1f}" width="48" height="36" rx="8" fill="{c_z[0]}" stroke="#dc2626" stroke-width="2.2"/>

        <path d="{headspace_poly}" fill="#f1f5f9"/>
        <path d="{vortex_curve}" fill="none" stroke="#0284c7" stroke-width="2.2"/>
        {baffles_svg}
      </g>

      {cavern_svg}
      {arrows_svg}

      <rect x="{x_mag - 6:.1f}" y="{y_cyl_bot + 26:.1f}" width="12" height="38" fill="#475569" stroke="#0f172a" stroke-width="1.2"/>
      <polygon points="{x_mag - 24:.1f},{y_cyl_bot + 16:.1f} {x_mag + 24:.1f},{y_cyl_bot + 16:.1f} {x_mag + 18:.1f},{y_cyl_bot + 24:.1f} {x_mag - 18:.1f},{y_cyl_bot + 24:.1f}" fill="#94a3b8" stroke="#0f172a" stroke-width="1.3"/>
      <rect x="{x_mag - 16:.1f}" y="{y_dish_bot + j_pad + 2:.1f}" width="32" height="22" rx="3" fill="#334155"/>
      <text x="{x_mag:.1f}" y="{y_dish_bot + j_pad + 38:.1f}" text-anchor="middle" font-size="10" font-weight="600" fill="#1e293b">Mag Mixer (Z1)</text>

      <rect x="{x_rs - 5:.1f}" y="{y_cyl_bot + 22:.1f}" width="10" height="44" fill="#475569" stroke="#0f172a" stroke-width="1.2"/>
      <rect x="{x_rs - 16:.1f}" y="{y_cyl_bot + 4:.1f}" width="32" height="20" rx="3" fill="#cbd5e1" stroke="#0f172a" stroke-width="1.4"/>
      <line x1="{x_rs - 10:.1f}" y1="{y_cyl_bot + 6:.1f}" x2="{x_rs - 10:.1f}" y2="{y_cyl_bot + 22:.1f}" stroke="#0f172a" stroke-width="1.3"/>
      <line x1="{x_rs:.1f}" y1="{y_cyl_bot + 6:.1f}" x2="{x_rs:.1f}" y2="{y_cyl_bot + 22:.1f}" stroke="#0f172a" stroke-width="1.3"/>
      <line x1="{x_rs + 10:.1f}" y1="{y_cyl_bot + 6:.1f}" x2="{x_rs + 10:.1f}" y2="{y_cyl_bot + 22:.1f}" stroke="#0f172a" stroke-width="1.3"/>
      <rect x="{x_rs - 18:.1f}" y="{y_dish_bot + j_pad + 2:.1f}" width="36" height="24" rx="3" fill="#991b1b"/>
      <text x="{x_rs:.1f}" y="{y_dish_bot + j_pad + 38:.1f}" text-anchor="middle" font-size="10" font-weight="600" fill="#991b1b">Rotor-Stator (Z0)</text>

      <path d="{vessel_inner_path}" fill="none" stroke="#1e293b" stroke-width="2.6"/>

      <text x="{x_l + wall_w/2:.1f}" y="{y_surf + 68:.1f}" text-anchor="middle" font-size="10" font-weight="700" fill="{t_z[5]}">Z5</text>
      <text x="{x_l + wall_w/2:.1f}" y="{y_surf + 81:.1f}" text-anchor="middle" font-size="9.5" fill="{t_z[5]}">{T_zones_C[5]:.1f}°C</text>
      <text x="{cx:.1f}" y="{y_surf + 68:.1f}" text-anchor="middle" font-size="10.5" font-weight="700" fill="{t_z[4]}">Z4 Upper Core</text>
      <text x="{cx:.1f}" y="{y_surf + 82:.1f}" text-anchor="middle" font-size="10" fill="{t_z[4]}">{T_zones_C[4]:.1f}°C</text>
      <text x="{x_r - wall_w/2:.1f}" y="{y_mid + 70:.1f}" text-anchor="middle" font-size="10" font-weight="700" fill="{t_z[3]}">Z3</text>
      <text x="{x_r - wall_w/2:.1f}" y="{y_mid + 83:.1f}" text-anchor="middle" font-size="9.5" fill="{t_z[3]}">{T_zones_C[3]:.1f}°C</text>
      <text x="{cx:.1f}" y="{y_mid + 76:.1f}" text-anchor="middle" font-size="10.5" font-weight="700" fill="{t_z[2]}">Z2 Lower Core</text>
      <text x="{cx:.1f}" y="{y_mid + 90:.1f}" text-anchor="middle" font-size="10" fill="{t_z[2]}">{T_zones_C[2]:.1f}°C</text>

      <line x1="{x_l - 6:.1f}" y1="{y_surf:.1f}" x2="{x_mag:.1f}" y2="{y_surf:.1f}" stroke="#0284c7" stroke-width="1" stroke-dasharray="3,2"/>
      <line x1="{x_mag:.1f}" y1="{y_surf:.1f}" x2="{x_mag:.1f}" y2="{y_vortex_tip:.1f}" stroke="#0284c7" stroke-width="1.5"/>
      <text x="{cx:.1f}" y="{y_top_head + 28:.1f}" text-anchor="middle" font-size="10.5" font-weight="600" fill="#0369a1">Vortex Hv = {diag['H_v_mm']:.0f} mm ({vortex_frac*100:.0f}% of H)</text>

      <g transform="translate(430, 75)">
        <text x="0" y="0" font-size="11.5" font-weight="700" fill="#0f172a">Temperature [°C]</text>
        <rect x="0" y="10" width="18" height="150" rx="3" fill="url(#tempGrad)" stroke="#64748b" stroke-width="1"/>
        <text x="26" y="20" font-size="10.5" font-weight="600" fill="#0f172a">{T_max:.2f} °C (Max)</text>
        <text x="26" y="88" font-size="10" fill="#475569">{T_mid_lbl:.2f} °C</text>
        <text x="26" y="159" font-size="10.5" font-weight="600" fill="#0f172a">{T_min:.2f} °C (Min)</text>

        <rect x="0" y="180" width="265" height="225" rx="8" fill="#f8fafc" stroke="#cbd5e1" stroke-width="1.2"/>
        <text x="12" y="200" font-size="11.5" font-weight="700" fill="#0f172a">Live Hydro-Thermal Readout</text>
        <line x1="12" y1="208" x2="253" y2="208" stroke="#e2e8f0" stroke-width="1"/>
        <text x="12" y="226" font-size="10.5" fill="#334155">Z0 Shear Gap Temp:</text>
        <text x="253" y="226" text-anchor="end" font-size="10.5" font-weight="700" fill="#dc2626">{T_zones_C[0]:.2f} °C (+{diag['dT_pass_rs_C']:.2f} °C/pass)</text>
        <text x="12" y="245" font-size="10.5" fill="#334155">Z1 Mag Impeller Temp:</text>
        <text x="253" y="245" text-anchor="end" font-size="10.5" font-weight="600" fill="#0f172a">{T_zones_C[1]:.2f} °C</text>
        <text x="12" y="264" font-size="10.5" fill="#334155">Axial Vel (Up / Down):</text>
        <text x="253" y="264" text-anchor="end" font-size="10.5" font-weight="600" fill="#0f172a">{diag['v_ax_up']:.2f} / {diag['v_ax_down']:.2f} m/s</text>
        <text x="12" y="283" font-size="10.5" fill="#334155">Discharge Jets (Mag / R-S):</text>
        <text x="253" y="283" text-anchor="end" font-size="10.5" font-weight="600" fill="#0f172a">{diag['v_jet_mag']:.2f} / {diag['v_jet_rs']:.2f} m/s</text>
        <text x="12" y="302" font-size="10.5" fill="#334155">Tangential Swirl (v_θ):</text>
        <text x="253" y="302" text-anchor="end" font-size="10.5" font-weight="600" fill="#0369a1">{diag['v_theta']:.2f} m/s</text>
        <text x="12" y="321" font-size="10.5" fill="#334155">Dead Zone Volume:</text>
        <text x="253" y="321" text-anchor="end" font-size="10.5" font-weight="700" fill="{'#dc2626' if diag['dead_zone_pct'] >= 5 else '#16a34a'}">{diag['dead_zone_pct']:.1f}%</text>
        <text x="12" y="340" font-size="10.5" fill="#334155">Air Entrainment Risk:</text>
        <text x="253" y="340" text-anchor="end" font-size="10" font-weight="700" fill="{air_badge_col}">{diag['air_entrainment'].split(' (')[0]}</text>
        <line x1="12" y1="354" x2="253" y2="354" stroke="#e2e8f0" stroke-width="1"/>
        <line x1="12" y1="370" x2="36" y2="370" stroke="#0f172a" stroke-width="2.5" marker-end="url(#arrDark)"/>
        <text x="44" y="374" font-size="9.5" fill="#475569">Bulk Circulation (width ∝ velocity)</text>
        <line x1="12" y1="388" x2="36" y2="388" stroke="#dc2626" stroke-width="2.5" marker-end="url(#arrRed)"/>
        <text x="44" y="392" font-size="9.5" fill="#475569">Rotor-Stator High-Shear Jet</text>
      </g>
    </svg>
    </div>
    """


# ==============================================================================
# 5. FLOWMLLAB-STYLE GP SURROGATE + MULTI-SCALE PARETO OPTIMIZER
# ==============================================================================
def get_vessel_scales(base: VisiMixExtendedParams, ref_mag_20: float, ref_rs_20: float) -> dict:
    return {
        "20L": replace(
            base, V_total=0.020, T_tank=0.29, D_mag=0.065, blade_width_mag=0.015,
            D_rs=0.045, delta_gap=0.0005, h_stator=0.020, t_wall=0.003,
            m_dot_j=0.12, V_jacket=0.004, N_mag_rpm=ref_mag_20, N_rs_rpm=ref_rs_20,
        ),
        "200L": replace(
            base, V_total=0.200, T_tank=0.62, D_mag=0.140, blade_width_mag=0.028,
            D_rs=0.085, delta_gap=0.0005, h_stator=0.035, t_wall=0.004,
            m_dot_j=0.35, V_jacket=0.025,
        ),
        "1000L": replace(
            base, V_total=1.000, T_tank=1.06, D_mag=0.240, blade_width_mag=0.048,
            D_rs=0.140, delta_gap=0.0005, h_stator=0.055, t_wall=0.006,
            m_dot_j=0.90, V_jacket=0.085,
        ),
    }


def evaluate_setpoint_fast(p_scale: VisiMixExtendedParams, N_mag_rpm: float, N_rs_rpm: float,
                           t_horizon_s: float = 180.0) -> dict:
    p = replace(p_scale, N_mag_rpm=float(N_mag_rpm), N_rs_rpm=float(N_rs_rpm))
    V, A_jacket, H_liq = compute_geometry(p)

    T0 = np.full(6, p.T_init)
    C0 = np.zeros(6)
    C0[p.C_pulse_zone] = p.V_total / V[p.C_pulse_zone]
    y0 = np.concatenate([T0, [p.T_j_in], C0])
    t_eval = np.unique(np.concatenate([np.linspace(0.0, 30.0, 40), np.linspace(30.0, t_horizon_s, 40)]))

    sol = solve_ivp(
        dae_rhs, (0.0, t_horizon_s), y0, method="BDF", t_eval=t_eval,
        args=(p, V, A_jacket, H_liq), rtol=1e-4, atol=1e-6,
    )
    diag = compute_visimix_diagnostics(sol.t, sol.y, p, V, A_jacket, H_liq)
    t_95 = diag["t_95_s"] if not np.isnan(diag["t_95_s"]) else t_horizon_s * (1.0 + diag["CoV"][-1] / 0.05)

    w = V / p.V_total
    dT_bulk = float(np.sum(w * sol.y[0:6, -1]) - p.T_init)
    alg_0 = solve_algebraic_state(sol.y[0:6, 0], sol.y[6, 0], p, V, A_jacket, H_liq)
    cav_min = min(alg_0["cavitation_margin_kPa"], diag["cavitation_margin_kPa"])

    return {
        "N_mag_rpm": float(N_mag_rpm), "N_rs_rpm": float(N_rs_rpm),
        "t_95": float(t_95), "dT_pass": float(diag["dT_pass_rs_C"]),
        "eta_0": float(diag["eta_min_um"]), "eps_0": float(diag["eps_max"]),
        "d_32_um": float(diag["d_32_um"]), "dead_zone_pct": float(diag["dead_zone_pct"]),
        "H_v_mm": float(diag["H_v_mm"]), "N_over_Njs": float(diag["N_over_Njs"]),
        "cav_margin_kPa": float(cav_min), "alpha_cav": float(diag["alpha_cav"]),
        "dT_bulk": float(dT_bulk), "P_total_kW": float(diag["P_tot_W"] / 1000.0),
        "turnover_s": float(diag["t_turnover_rs_s"]), "S_gen": float(diag["S_gen_W_K"]),
    }


def run_flowmllab_gp_scaleup(p_scale, targets, mag_bounds, rs_bounds, weights, constraints,
                             n_lhs: int = 18, progress_cb=None):
    """
    FlowMLLab-inspired SciML Surrogate Optimization:
      1. Latin Hypercube DoE evaluated through the exact 6-compartment DAE
      2. Physical Validation Gate on every training sample (2nd Law + finite bounds)
      3. Matern-5/2 Gaussian Process fit per KPI -> dense 35x35 surface + 2-sigma UQ map
      4. Held-out validation check at the GP-predicted optimum against exact DAE
    """
    sampler = LatinHypercube(d=2, seed=42)
    u = sampler.random(n=n_lhs)
    X = np.column_stack([
        mag_bounds[0] + u[:, 0] * (mag_bounds[1] - mag_bounds[0]),
        rs_bounds[0] + u[:, 1] * (rs_bounds[1] - rs_bounds[0]),
    ])

    records = []
    for k, (nm, nr) in enumerate(X):
        res = evaluate_setpoint_fast(p_scale, nm, nr)
        if np.isfinite(res["t_95"]) and res["S_gen"] > 0.0:
            records.append(res)
        if progress_cb is not None:
            progress_cb((k + 1) / (n_lhs + 2))

    mag_grid = np.linspace(mag_bounds[0], mag_bounds[1], 32)
    rs_grid = np.linspace(rs_bounds[0], rs_bounds[1], 32)
    M, R = np.meshgrid(mag_grid, rs_grid)
    X_dense = np.column_stack([M.ravel(), R.ravel()])

    kpis = ["t_95", "dT_pass", "eta_0", "cav_margin_kPa", "alpha_cav", "dT_bulk"]
    X_train = np.array([[r["N_mag_rpm"], r["N_rs_rpm"]] for r in records])

    maps = {}
    if HAS_SKLEARN and len(records) >= 6:
        scaler = StandardScaler().fit(X_train)
        Xs_tr = scaler.transform(X_train)
        Xs_de = scaler.transform(X_dense)
        for k in kpis:
            y_tr = np.array([r[k] for r in records])
            kernel = ConstantKernel(1.0) * Matern(length_scale=[1.0, 1.0], nu=2.5) + WhiteKernel(1e-5)
            gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True, n_restarts_optimizer=2, random_state=42)
            gp.fit(Xs_tr, y_tr)
            mean, std = gp.predict(Xs_de, return_std=True)
            maps[k] = mean.reshape(M.shape)
            maps[f"{k}_std"] = std.reshape(M.shape)
    else:
        from scipy.interpolate import griddata
        for k in kpis:
            y_tr = np.array([r[k] for r in records])
            maps[k] = griddata(X_train, y_tr, (M, R), method="nearest")
            maps[f"{k}_std"] = np.zeros_like(M)

    e_t95 = (maps["t_95"] - targets["t_95"]) / max(targets["t_95"], 1e-3)
    e_dT = (maps["dT_pass"] - targets["dT_pass"]) / max(targets["dT_pass"], 1e-3)
    e_eta = (maps["eta_0"] - targets["eta_0"]) / max(targets["eta_0"], 1e-3)
    maps["loss"] = weights["t_95"] * e_t95**2 + weights["dT_pass"] * e_dT**2 + weights["eta_0"] * e_eta**2
    maps["feasible"] = (
        (maps["cav_margin_kPa"] >= constraints["min_cav_kPa"])
        & (maps["alpha_cav"] >= constraints["min_alpha_cav"])
        & (maps["dT_bulk"] <= constraints["max_dT_bulk"])
    ).astype(float)

    # Pick best feasible point on dense GP surface, then verify against exact DAE (FlowMLLab gate)
    masked_loss = np.where(maps["feasible"] > 0.5, maps["loss"], np.inf)
    if np.all(np.isinf(masked_loss)):
        idx_best = np.unravel_index(np.argmin(maps["loss"]), maps["loss"].shape)
    else:
        idx_best = np.unravel_index(np.argmin(masked_loss), maps["loss"].shape)

    nm_opt, nr_opt = float(M[idx_best]), float(R[idx_best])
    opt_exact = evaluate_setpoint_fast(p_scale, nm_opt, nr_opt)
    opt_exact["gp_pred_t95"] = float(maps["t_95"][idx_best])
    opt_exact["gp_2sigma_t95"] = float(2.0 * maps["t_95_std"][idx_best])
    opt_exact["gp_err_pct"] = abs(opt_exact["gp_pred_t95"] - opt_exact["t_95"]) / max(opt_exact["t_95"], 1e-6) * 100.0
    opt_exact["X_lhs"] = X_train

    if progress_cb is not None:
        progress_cb(1.0)
    return opt_exact, mag_grid, rs_grid, maps


# ==============================================================================
# 6. 6-COMPARTMENT PBE (PBEPACK FIXED-PIVOT + PBM_SCHEMES KOREN TVD)
# ==============================================================================
def build_pbe_grid(d_min_um: float = 0.5, d_max_um: float = 200.0, M: int = 22):
    d_um = np.geomspace(d_min_um, d_max_um, M)
    d_m = d_um * 1e-6
    v_m3 = (np.pi / 6.0) * (d_m ** 3)
    ratio = d_um[1] / d_um[0]
    d_edges_um = np.concatenate([[d_um[0] / np.sqrt(ratio)], d_um * np.sqrt(ratio)])

    # Kumar-Ramkrishna (1996) Fixed-Pivot Breakup Matrix
    W_break = np.zeros((M, M))
    splits = [(0.60, 0.50, 0.50), (0.40, 0.25, 0.75)]
    for m in range(1, M):
        v_parent = v_m3[m]
        for prob, f1, f2 in splits:
            for frac in (f1, f2):
                v_d = frac * v_parent
                if v_d <= v_m3[0]:
                    W_break[0, m] += prob * (v_d / v_parent)
                else:
                    j = int(np.clip(np.searchsorted(v_m3, v_d) - 1, 0, M - 2))
                    eta_j = (v_m3[j + 1] - v_d) / (v_m3[j + 1] - v_m3[j])
                    eta_jp1 = (v_d - v_m3[j]) / (v_m3[j + 1] - v_m3[j])
                    W_break[j, m] += prob * (eta_j * v_m3[j]) / v_parent
                    W_break[j + 1, m] += prob * (eta_jp1 * v_m3[j + 1]) / v_parent

    # Kumar-Ramkrishna (1996) Fixed-Pivot Coalescence Incidence Matrix
    pair_i, pair_j, sym_fac, d_eq_pair, geom_coll, C_cols = [], [], [], [], [], []
    for i in range(M):
        for j in range(i, M):
            v_sum = v_m3[i] + v_m3[j]
            if v_sum > v_m3[-1]:
                continue
            k = int(np.clip(np.searchsorted(v_m3, v_sum) - 1, 0, M - 2))
            eta_k = (v_m3[k + 1] - v_sum) / (v_m3[k + 1] - v_m3[k])
            eta_kp1 = (v_sum - v_m3[k]) / (v_m3[k + 1] - v_m3[k])

            col = np.zeros(M)
            col[i] -= v_m3[i]
            col[j] -= v_m3[j]
            col[k] += eta_k * v_m3[k]
            col[k + 1] += eta_kp1 * v_m3[k + 1]

            pair_i.append(i)
            pair_j.append(j)
            sym_fac.append(0.5 if i == j else 1.0)
            d_eq_pair.append((d_m[i] * d_m[j]) / (d_m[i] + d_m[j]))
            geom_coll.append(((d_m[i] + d_m[j]) ** 2) * np.sqrt(d_m[i] ** (2.0 / 3.0) + d_m[j] ** (2.0 / 3.0)))
            C_cols.append(col)

    return {
        "M": M, "d_um": d_um, "d_m": d_m, "v_m3": v_m3, "d_edges_um": d_edges_um,
        "W_break": W_break,
        "C_inc": np.column_stack(C_cols) if C_cols else np.zeros((M, 0)),
        "pair_i": np.array(pair_i, dtype=int), "pair_j": np.array(pair_j, dtype=int),
        "sym_fac": np.array(sym_fac), "d_eq4": np.array(d_eq_pair) ** 4,
        "geom_coll": np.array(geom_coll),
    }


def koren_flux_limiter(r: np.ndarray) -> np.ndarray:
    """High-resolution Koren TVD flux limiter (from pavaninguva/PBM_Schemes)."""
    return np.maximum(0.0, np.minimum(2.0 * r, np.minimum((1.0 + 2.0 * r) / 3.0, 2.0)))


def initial_lognormal_psd(d_edges_um: np.ndarray, dv50_init_um: float, gsd: float, phi_total: float) -> np.ndarray:
    ln_edges = np.log(d_edges_um)
    mu_ln = np.log(dv50_init_um)
    sig_ln = max(np.log(gsd), 0.08)
    cdf = 0.5 * (1.0 + erf((ln_edges - mu_ln) / (sig_ln * np.sqrt(2.0))))
    w = np.maximum(np.diff(cdf), 1e-15)
    return phi_total * (w / np.sum(w))


def compute_psd_stats(d_um: np.ndarray, d_edges_um: np.ndarray, phi_bins: np.ndarray) -> dict:
    w = np.maximum(phi_bins, 0.0)
    w_sum = float(np.sum(w))
    if w_sum <= 1e-15:
        return {"Dv10": np.nan, "Dv50": np.nan, "Dv90": np.nan, "Span": np.nan, "d32": np.nan}
    cdf = np.concatenate([[0.0], np.cumsum(w) / w_sum])
    dv10, dv50, dv90 = 10.0 ** np.interp([0.10, 0.50, 0.90], cdf, np.log10(d_edges_um))
    d32 = w_sum / float(np.sum(w / d_um))
    return {"Dv10": float(dv10), "Dv50": float(dv50), "Dv90": float(dv90), "Span": float((dv90 - dv10) / max(dv50, 1e-9)), "d32": float(d32)}


@st.cache_data(show_spinner=False)
def run_cached_pbe(p_dict: dict, t_dae: np.ndarray, y_dae: np.ndarray, dv50_init_um: float,
                   gsd_init: float, M_bins: int, C_b1: float, C_b2: float, C_c1: float, C_c2: float,
                   scheme: str = "Fixed-Pivot (pbepack)", use_dlvo_coal: bool = False):
    p = VisiMixExtendedParams(**p_dict)
    V, A_jacket, H_liq = compute_geometry(p)
    w_vol = V / p.V_total
    grid = build_pbe_grid(d_min_um=0.5, d_max_um=max(250.0, dv50_init_um * 3.5), M=M_bins)
    M = grid["M"]

    n_knots = min(25, len(t_dae))
    knot_idx = np.linspace(0, len(t_dae) - 1, n_knots, dtype=int)
    t_knots = t_dae[knot_idx]
    Q_knots = np.zeros((n_knots, 6, 6))
    eps_knots, mu_knots, gamma_knots = np.zeros((n_knots, 6)), np.zeros((n_knots, 6)), np.zeros((n_knots, 6))

    N_mag, N_rs = p.N_mag_rpm / 60.0, p.N_rs_rpm / 60.0
    for idx_k, k in enumerate(knot_idx):
        alg = solve_algebraic_state(y_dae[0:6, k], y_dae[6, k], p, V, A_jacket, H_liq)
        Q_knots[idx_k], eps_knots[idx_k], mu_knots[idx_k] = alg["Q"], alg["eps"], alg["mu"]
        nu_k = alg["mu"] / p.rho
        gam = np.sqrt(np.maximum(alg["eps"], 1e-9) / np.maximum(nu_k, 1e-7))
        gam[0] = (np.pi * N_rs * p.D_rs) / p.delta_gap if N_rs > 0 else 0.0
        gam[1] = p.k_s_mag * N_mag if N_mag > 0 else 0.0
        gamma_knots[idx_k] = gam

    d_m, v_m3 = grid["d_m"], grid["v_m3"]
    W_break, C_inc = grid["W_break"], grid["C_inc"]
    pi, pj, sym_fac, d_eq4, geom_coll = grid["pair_i"], grid["pair_j"], grid["sym_fac"], grid["d_eq4"], grid["geom_coll"]
    tau_surf = 4.0 * p.sigma_int / d_m
    dlvo_fac = compute_dlvo_stability(p, float(np.mean(y_dae[0:6, -1])), float(np.mean(gamma_knots[-1])), float(np.mean(mu_knots[-1])))["alpha_agg"] if use_dlvo_coal else 1.0
    is_tvd = "TVD" in scheme
    dln_v = np.log(v_m3[1] / v_m3[0])

    def interp_fields(t):
        if t <= t_knots[0]:
            return Q_knots[0], eps_knots[0], mu_knots[0], gamma_knots[0]
        if t >= t_knots[-1]:
            return Q_knots[-1], eps_knots[-1], mu_knots[-1], gamma_knots[-1]
        hi = int(np.searchsorted(t_knots, t))
        lo = hi - 1
        f = (t - t_knots[lo]) / max(t_knots[hi] - t_knots[lo], 1e-12)
        return (
            Q_knots[lo] + f * (Q_knots[hi] - Q_knots[lo]),
            eps_knots[lo] + f * (eps_knots[hi] - eps_knots[lo]),
            mu_knots[lo] + f * (mu_knots[hi] - mu_knots[lo]),
            gamma_knots[lo] + f * (gamma_knots[hi] - gamma_knots[lo]),
        )

    def pbe_rhs(t, y):
        phi = np.maximum(y.reshape((6, M)), 0.0)
        Q, eps, mu, gamma = interp_fields(t)
        phi_tot_z = np.sum(phi, axis=1, keepdims=True)

        Q_out = np.sum(Q, axis=1, keepdims=True)
        dphi_trans = (Q.T @ phi - Q_out * phi) / V[:, None]

        eps_col = np.maximum(eps[:, None], 1e-9)
        tau_turb = p.rho * ((eps_col * d_m[None, :]) ** (2.0 / 3.0))
        tau_shear = (mu * gamma)[:, None]
        tau_visc_d = p.mu_disp * np.sqrt(tau_turb / p.rho) / d_m[None, :]
        stress_ratio = (tau_surf[None, :] + 0.25 * tau_visc_d) / np.maximum(tau_turb + tau_shear, 1e-9)
        freq_scale = (eps_col ** (1.0 / 3.0)) / (d_m[None, :] ** (2.0 / 3.0)) + 0.05 * gamma[:, None]
        g_rate = (C_b1 / (1.0 + phi_tot_z)) * freq_scale * np.exp(-np.minimum(C_b2 * stress_ratio, 60.0))
        g_rate[:, 0] = 0.0

        if is_tvd:
            # High-Resolution Koren TVD Finite-Volume Advection in log-volume space (PBM_Schemes style)
            # Converts breakage rate into continuous downward volume-space drift velocity G_v = -g_rate * ln(2)
            vel = g_rate * np.log(2.0)  # Downward speed in ln(v) coordinate (>= 0)
            flux = np.zeros((6, M + 1))
            # Interior faces j = 1..M-1 (flow from right bin j to left bin j-1)
            for j in range(1, M):
                phi_U = phi[:, j]
                phi_D = phi[:, j - 1]
                phi_UU = phi[:, j + 1] if j + 1 < M else np.zeros(6)
                denom = np.where(np.abs(phi_D - phi_U) > 1e-15, phi_D - phi_U, 1e-15)
                r_grad = (phi_U - phi_UU) / denom
                lim = koren_flux_limiter(r_grad)
                phi_face = phi_U + 0.5 * lim * (phi_D - phi_U)
                flux[:, j] = vel[:, j] * np.maximum(phi_face, 0.0)
            dphi_break = (flux[:, 1:] - flux[:, :-1]) / dln_v
        else:
            death_b = g_rate * phi
            dphi_break = (death_b @ W_break.T) - death_b

        if len(pi) > 0 and C_c1 > 0.0:
            N_num = phi / v_m3[None, :]
            omega = (C_c1 * dlvo_fac * (eps_col ** (1.0 / 3.0)) / (1.0 + phi_tot_z)) * geom_coll[None, :]
            eff_arg = (C_c2 * (mu[:, None] * p.rho * eps_col) / (max(p.sigma_int, 1e-6) ** 2 * ((1.0 + phi_tot_z) ** 3))) * d_eq4[None, :]
            r_pairs = sym_fac[None, :] * omega * np.exp(-np.minimum(eff_arg, 60.0)) * N_num[:, pi] * N_num[:, pj]
            dphi_coal = r_pairs @ C_inc.T
        else:
            dphi_coal = 0.0

        return (dphi_trans + dphi_break + dphi_coal).ravel()

    phi_init_1d = initial_lognormal_psd(grid["d_edges_um"], dv50_init_um, gsd_init, p.phi_disp)
    y0 = np.tile(phi_init_1d, (6, 1)).ravel()
    t_eval = np.linspace(0.0, float(t_dae[-1]), 100)

    sol = solve_ivp(pbe_rhs, (0.0, float(t_dae[-1])), y0, method="BDF", t_eval=t_eval, rtol=1e-4, atol=1e-7)

    n_t = len(sol.t)
    phi_traj = np.maximum(sol.y.T.reshape((n_t, 6, M)), 0.0)
    phi_bulk = np.tensordot(phi_traj, w_vol, axes=([1], [0]))

    dv10_t, dv50_t, dv90_t, d32_t = np.zeros(n_t), np.zeros(n_t), np.zeros(n_t), np.zeros(n_t)
    dv50_zones_t = np.zeros((n_t, 6))
    for k in range(n_t):
        st_b = compute_psd_stats(grid["d_um"], grid["d_edges_um"], phi_bulk[k])
        dv10_t[k], dv50_t[k], dv90_t[k], d32_t[k] = st_b["Dv10"], st_b["Dv50"], st_b["Dv90"], st_b["d32"]
        for z in range(6):
            dv50_zones_t[k, z] = compute_psd_stats(grid["d_um"], grid["d_edges_um"], phi_traj[k, z])["Dv50"]

    vol_err_pct = abs(float(np.sum(phi_bulk[-1])) - p.phi_disp) / max(p.phi_disp, 1e-9) * 100.0
    return {
        "t": sol.t, "d_um": grid["d_um"], "d_edges_um": grid["d_edges_um"], "phi_bulk": phi_bulk,
        "Dv10": dv10_t, "Dv50": dv50_t, "Dv90": dv90_t, "d32": d32_t,
        "Dv50_zones": dv50_zones_t,
        "final_stats": compute_psd_stats(grid["d_um"], grid["d_edges_um"], phi_bulk[-1]),
        "vol_err_pct": vol_err_pct, "dlvo_fac": dlvo_fac,
    }


def run_pbepack_smoluchowski_benchmark() -> dict:
    """
    Kumar & Ramkrishna (1996) / pbepack Analytical Verification Test:
    Constant-kernel pure aggregation (beta_0 = 1e-12 m^3/s, N0 = 1e12 #/m^3).
    Exact analytical total number: N(t) = N0 / (1 + 0.5 * beta_0 * N0 * t),
    Exact total volume conservation: M1(t) = M1(0).
    """
    grid = build_pbe_grid(d_min_um=1.0, d_max_um=500.0, M=24)
    v = grid["v_m3"]
    C_inc = grid["C_inc"]
    pi, pj, sym_fac = grid["pair_i"], grid["pair_j"], grid["sym_fac"]

    N0 = 1e12
    beta0 = 1e-12
    phi0 = np.zeros(grid["M"])
    phi0[2] = N0 * v[2]

    def rhs(t, phi):
        N_num = np.maximum(phi, 0.0) / v
        r = sym_fac * beta0 * N_num[pi] * N_num[pj]
        return C_inc @ r

    t_eval = np.linspace(0.0, 2.0, 40)
    sol = solve_ivp(rhs, (0.0, 2.0), phi0, method="BDF", t_eval=t_eval, rtol=1e-7, atol=1e-14)
    N_num_t = np.sum(sol.y / v[:, None], axis=0)
    N_exact_t = N0 / (1.0 + 0.5 * beta0 * N0 * t_eval)
    M1_err_pct = abs(float(np.sum(sol.y[:, -1])) - float(np.sum(phi0))) / float(np.sum(phi0)) * 100.0
    N_err_pct = float(np.max(np.abs(N_num_t - N_exact_t) / N_exact_t)) * 100.0
    return {"t": t_eval, "N_num": N_num_t / N0, "N_exact": N_exact_t / N0, "M1_err_pct": M1_err_pct, "N_err_pct": N_err_pct}


# ==============================================================================
# 7. 2D AXISYMMETRIC THERMAL FIELD: SPARSE FD REFERENCE + PINNFACTORY/PYTORCH PINN
# ==============================================================================
def solve_2d_axisymmetric_fd(p: VisiMixExtendedParams, diag: dict, nr: int = 24, nz: int = 32):
    """
    Solves the 2D axisymmetric cylindrical steady-state thermal PDE:
        -(1/r) d/dr(r * k_eff * dT/dr) - d/dz(k_eff * dT/dz) = q_visc(r, z)
    with Robin jacket cooling on the outer wall (r = R) and bottom (z = 0),
    symmetry at r = 0, adiabatic free surface at z = H.
    """
    R = 0.5 * p.T_tank
    H = diag["H_liq"]
    r = np.linspace(0.0, R, nr)
    z = np.linspace(0.0, H, nz)
    dr, dz = r[1] - r[0], z[1] - z[0]

    # Effective thermal conductivity = molecular + turbulent eddy thermal diffusivity
    k_eff = p.k_therm + p.rho * p.cp * diag["D_t_avg"] * 0.35

    # Spatial viscous heat source q_visc(r, z) [W/m^3] localized at bottom mixers
    RR, ZZ = np.meshgrid(r, z, indexing="ij")
    r_rs, z_rs = 0.48 * R, 0.08 * H
    r_mag, z_mag = 0.25 * R, 0.08 * H
    sig_r, sig_z = 0.14 * R, 0.10 * H

    g_rs = np.exp(-((RR - r_rs) ** 2) / (2 * sig_r**2) - ((ZZ - z_rs) ** 2) / (2 * sig_z**2))
    g_mag = np.exp(-((RR - r_mag) ** 2) / (2 * sig_r**2) - ((ZZ - z_mag) ** 2) / (2 * sig_z**2))

    # Normalize integrated cylindrical volume source to match exact P_rs and P_mag
    dV_cyl = 2.0 * np.pi * np.maximum(RR, 0.25 * dr) * dr * dz
    q_visc = (diag["P_rs_W"] * g_rs / max(np.sum(g_rs * dV_cyl), 1e-9)) + (
        diag["P_mag_W"] * g_mag / max(np.sum(g_mag * dV_cyl), 1e-9)
    )

    U_w = diag["U_avg"]
    T_j_C = p.T_j_in - 273.15
    N = nr * nz
    A = lil_matrix((N, N))
    b = np.zeros(N)

    def idx(i, j):
        return i * nz + j

    for i in range(nr):
        for j in range(nz):
            k = idx(i, j)
            if i == nr - 1:  # Outer jacketed wall: -k_eff dT/dr = U_w (T - T_j)
                A[k, k] = k_eff / dr + U_w
                A[k, idx(i - 1, j)] = -k_eff / dr
                b[k] = U_w * T_j_C
            elif j == 0:     # Bottom jacketed dish: k_eff dT/dz = U_w (T - T_j)
                A[k, k] = k_eff / dz + U_w
                A[k, idx(i, j + 1)] = -k_eff / dz
                b[k] = U_w * T_j_C
            elif j == nz - 1:  # Adiabatic top surface
                A[k, k] = 1.0
                A[k, idx(i, j - 1)] = -1.0
                b[k] = 0.0
            elif i == 0:     # Axisymmetry r = 0: dT/dr = 0
                A[k, k] = 1.0
                A[k, idx(1, j)] = -1.0
                b[k] = 0.0
            else:            # Interior cylindrical Laplacian
                ri = r[i]
                c_rp = k_eff * (ri + 0.5 * dr) / (ri * dr**2)
                c_rm = k_eff * (ri - 0.5 * dr) / (ri * dr**2)
                c_z = k_eff / (dz**2)
                A[k, k] = c_rp + c_rm + 2.0 * c_z
                A[k, idx(i + 1, j)] = -c_rp
                A[k, idx(i - 1, j)] = -c_rm
                A[k, idx(i, j + 1)] = -c_z
                A[k, idx(i, j - 1)] = -c_z
                b[k] = q_visc[i, j]

    T_fd = spsolve(A.tocsr(), b).reshape((nr, nz))
    return r, z, T_fd, q_visc, k_eff


def train_2d_axisymmetric_pinn(p: VisiMixExtendedParams, diag: dict, r, z, T_fd, q_visc, k_eff, epochs: int = 350):
    """
    Trains a 2D axisymmetric thermal PINN (using PINNeAPPle/pinnfactory if installed,
    else pure PyTorch) and benchmarks against the Sparse FD reference (FlowMLLab protocol).
    """
    if not HAS_TORCH:
        return None, None, None

    torch.manual_seed(42)
    R, H = float(r[-1]), float(z[-1])
    T_j_C = p.T_j_in - 273.15
    T_scale = max(float(np.max(T_fd) - T_j_C), 1.0)
    U_w = diag["U_avg"]

    if HAS_PINNFACTORY:
        net = PF_NeuralNetwork(num_inputs=2, num_outputs=1, num_layers=3, num_neurons=32)
        model = PF_PINN(net)
        backend_name = "PINNeAPPle / pinnfactory"
    else:
        model = nn.Sequential(
            nn.Linear(2, 32), nn.Tanh(),
            nn.Linear(32, 32), nn.Tanh(),
            nn.Linear(32, 32), nn.Tanh(),
            nn.Linear(32, 1),
        )
        backend_name = "PyTorch PINN"

    # Normalized coordinates (r_hat, z_hat) in [0, 1]^2
    RR, ZZ = np.meshgrid(r / R, z / H, indexing="ij")
    pts_int = torch.tensor(np.column_stack([RR[1:-1, 1:-1].ravel(), ZZ[1:-1, 1:-1].ravel()]), dtype=torch.float32, requires_grad=True)
    q_int = torch.tensor(q_visc[1:-1, 1:-1].ravel(), dtype=torch.float32).unsqueeze(1)
    r_phys = torch.clamp(pts_int[:, 0:1] * R, min=1e-4)

    pts_wall = torch.tensor(np.column_stack([np.ones(len(z)), z / H]), dtype=torch.float32, requires_grad=True)
    pts_bot = torch.tensor(np.column_stack([r / R, np.zeros(len(r))]), dtype=torch.float32, requires_grad=True)
    pts_top = torch.tensor(np.column_stack([r / R, np.ones(len(r))]), dtype=torch.float32, requires_grad=True)
    pts_sym = torch.tensor(np.column_stack([np.zeros(len(z)), z / H]), dtype=torch.float32, requires_grad=True)

    opt = torch.optim.Adam(model.parameters(), lr=8e-3)
    loss_hist = []

    for _ in range(epochs):
        opt.zero_grad()
        # Interior PDE residual
        u = model(pts_int)
        T = T_j_C + T_scale * u
        grads = torch.autograd.grad(T, pts_int, torch.ones_like(T), create_graph=True)[0]
        dT_dr = grads[:, 0:1] / R
        dT_dz = grads[:, 1:2] / H
        d2T_dr2 = torch.autograd.grad(dT_dr, pts_int, torch.ones_like(dT_dr), create_graph=True)[0][:, 0:1] / R
        d2T_dz2 = torch.autograd.grad(dT_dz, pts_int, torch.ones_like(dT_dz), create_graph=True)[0][:, 1:2] / H
        res_pde = -k_eff * (d2T_dr2 + dT_dr / r_phys + d2T_dz2) - q_int
        loss_pde = torch.mean((res_pde / max(float(np.max(q_visc)), 1.0)) ** 2)

        # Wall Robin BC: k_eff dT/dr + U_w (T - T_j) = 0
        Tw = T_j_C + T_scale * model(pts_wall)
        dTw_dr = torch.autograd.grad(Tw, pts_wall, torch.ones_like(Tw), create_graph=True)[0][:, 0:1] / R
        loss_w = torch.mean(((k_eff * dTw_dr + U_w * (Tw - T_j_C)) / max(U_w * T_scale, 1.0)) ** 2)

        # Bottom Robin BC: -k_eff dT/dz + U_w (T - T_j) = 0
        Tb = T_j_C + T_scale * model(pts_bot)
        dTb_dz = torch.autograd.grad(Tb, pts_bot, torch.ones_like(Tb), create_graph=True)[0][:, 1:2] / H
        loss_b = torch.mean(((-k_eff * dTb_dz + U_w * (Tb - T_j_C)) / max(U_w * T_scale, 1.0)) ** 2)

        # Top & Symmetry Neumann BCs
        Tt = model(pts_top)
        dTt_dz = torch.autograd.grad(Tt, pts_top, torch.ones_like(Tt), create_graph=True)[0][:, 1:2]
        Ts = model(pts_sym)
        dTs_dr = torch.autograd.grad(Ts, pts_sym, torch.ones_like(Ts), create_graph=True)[0][:, 0:1]
        loss_bc = loss_w + loss_b + torch.mean(dTt_dz**2) + torch.mean(dTs_dr**2)

        loss = loss_pde + 5.0 * loss_bc
        loss.backward()
        opt.step()
        loss_hist.append(float(loss.item()))

    with torch.no_grad():
        pts_all = torch.tensor(np.column_stack([RR.ravel(), ZZ.ravel()]), dtype=torch.float32)
        T_pinn = (T_j_C + T_scale * model(pts_all)).numpy().reshape(RR.shape)

    rel_l2_pct = float(np.linalg.norm(T_pinn - T_fd) / max(np.linalg.norm(T_fd), 1e-6)) * 100.0
    return T_pinn, {"backend": backend_name, "rel_l2_pct": rel_l2_pct, "loss_hist": loss_hist}, loss_hist


def fmt_blend(val: float, t_end: float) -> str:
    return f"{val:.2f} s" if not np.isnan(val) else f"> {t_end:.0f} s"


def format_text_report(p: VisiMixExtendedParams, d: dict, t_end: float) -> str:
    dlvo = d["dlvo"]
    return "\n".join([
        "=" * 78,
        "GMP DUAL BOTTOM-MOUNT MIXER - VALIDATED VISIMIX & SCIML REPORT",
        "=" * 78,
        f"Backends: fluids={HAS_FLUIDS} | sklearn-GP={HAS_SKLEARN} | torch={HAS_TORCH} | pinnfactory={HAS_PINNFACTORY}",
        f"Vessel  : {p.V_total*1000:.1f} L | T = {p.T_tank:.2f} m | H = {d['H_liq']:.2f} m | Baffles = {p.n_baffles}",
        f"Speeds  : Magnetic = {p.N_mag_rpm:.0f} RPM | Rotor-Stator = {p.N_rs_rpm:.0f} RPM",
        "",
        "[1] MECHANICAL & DIMENSIONLESS",
        f"  Total Power: {d['P_tot_W']:.1f} W ({d['P_per_V_kW_m3']:.2f} kW/m3 | {d['P_per_m_W_kg']:.2f} W/kg)",
        f"  Mag Mixer  : {d['P_mag_W']:.1f} W | Torque {d['M_mag_Nm']:.2f} N-m | Tip {d['v_tip_mag']:.2f} m/s | Re {d['Re_mag']:.0f} ({d['regime_mag']})",
        f"  Rotor-Stat : {d['P_rs_W']:.1f} W | Torque {d['M_rs_Nm']:.2f} N-m | Tip {d['v_tip_rs']:.2f} m/s | Re {d['Re_rs']:.0f} ({d['regime_rs']})",
        "",
        "[2] VELOCITIES, TURBULENCE & MIXING",
        f"  Mixing Type : {d['mixing_type']}",
        f"  Blend Times : t_95 = {fmt_blend(d['t_95_s'], t_end)} | t_99 = {fmt_blend(d['t_99_s'], t_end)}",
        f"  Jets / Swirl: v_jet_mag = {d['v_jet_mag']:.2f} | v_jet_rs = {d['v_jet_rs']:.2f} | v_theta = {d['v_theta']:.2f} m/s",
        f"  Dissipation : eps_max = {d['eps_max']:.1f} | eps_avg = {d['eps_avg']:.2f} W/kg | eta_min = {d['eta_min_um']:.2f} um",
        f"  Dead Zones  : {d['dead_zone_pct']:.1f}% | Vortex Hv = {d['H_v_mm']:.1f} mm ({d['air_entrainment']})",
        "",
        "[3] HEAT TRANSFER, THERMODYNAMICS & DLVO STABILITY",
        f"  U_avg / h_in: {d['U_avg']:.1f} / {d['h_in_avg']:.1f} W/(m2-K) | Jacket Q = {d['Q_jacket_W']:.1f} W",
        f"  Shear Spike : +{d['dT_pass_rs_C']:.2f} C | Cavitation Margin = {d['cavitation_margin_kPa']:.1f} kPa | S_gen = {d['S_gen_W_K']:.4f} W/K",
        f"  Emulsion d32: {d['d_32_um']:.2f} um ({d['breakup_regime']})",
        f"  Solids N_js : {d['N_js_rpm']:.0f} RPM (N/Njs = {d['N_over_Njs']:.2f}x) | v_t = {d['v_settling_mm_s']:.2f} mm/s",
        f"  DLVO Status : {dlvo['status']} (Barrier = {dlvo['barrier_kBT']:.1f} kBT | Debye = {dlvo['debye_nm']:.1f} nm | alpha = {dlvo['alpha_agg']:.3f})",
        "=" * 78,
    ])


# ==============================================================================
# 8. STREAMLIT USER INTERFACE
# ==============================================================================
st.set_page_config(page_title="GMP Dual Mixer: Validated SciML, VisiMix & PBE", layout="wide")
st.title("GMP Dual Bottom-Mount Mixer: Validated Thermo-Fluid DAE, SciML & PBE (v2.0)")
st.caption("Integrated with CalebBell/fluids, FlowMLLab GP-UQ & Physical Gates, PBM_Schemes Koren TVD, pbepack V&V Benchmark, SciML-Fluid-Particle DLVO & PINNeAPPle/PyTorch 2D Field PINN")

with st.sidebar:
    st.header("Integrated GitHub Backends")
    b_col1, b_col2 = st.columns(2)
    b_col1.markdown(f"{'✅' if HAS_FLUIDS else '⚠️'} `CalebBell/fluids`")
    b_col2.markdown(f"{'✅' if HAS_SKLEARN else '⚠️'} `FlowMLLab GP-UQ`")
    b_col1.markdown(f"{'✅' if (HAS_PINNFACTORY or HAS_TORCH) else '⚠️'} `PINNeAPPle/Torch`")
    b_col2.markdown("✅ `PBM_Schemes / pbepack`")
    st.divider()

    preset = st.selectbox("Vessel Scale Preset", ["200 L (Clinical)", "20 L (Lab)", "1000 L (Commercial)"])
    preset_defaults = {
        "20 L (Lab)": (20.0, 0.29, 0.065, 0.045, 0.020, 3.0, 0.12, 500, 4500),
        "200 L (Clinical)": (200.0, 0.62, 0.140, 0.085, 0.035, 4.0, 0.35, 350, 3000),
        "1000 L (Commercial)": (1000.0, 1.06, 0.240, 0.140, 0.055, 6.0, 0.90, 220, 2000),
    }
    v_def, t_def, dm_def, dr_def, hs_def, tw_def, mj_def, nm_def, nr_def = preset_defaults[preset]

    with st.expander("1. Vessel Geometry & Internals", expanded=True):
        V_L = st.slider("Batch Volume [L]", 5.0, 2000.0, v_def, step=5.0)
        T_tank = st.slider("Tank Diameter T [m]", 0.20, 1.50, t_def, step=0.01)
        n_baffles = st.slider("Wall Baffles [-]", 0, 4, 0, step=1)
        off_center = st.slider("Mag Mixer Offset (e/T)", 0.0, 0.25, 0.12, step=0.01)
        P_head_bar = st.slider("Headspace Pressure [bar abs]", 0.20, 3.00, 1.01, step=0.05)

    with st.expander("2. Dual Bottom-Mount Mixers", expanded=True):
        N_mag_rpm = st.slider("Magnetic Mixer Speed [RPM]", 0, 1000, nm_def, step=10)
        D_mag = st.slider("Magnetic Impeller Dia [m]", 0.04, 0.35, dm_def, step=0.005)
        N_rs_rpm = st.slider("Rotor-Stator Speed [RPM]", 0, 6000, nr_def, step=50)
        D_rs = st.slider("Rotor Diameter [m]", 0.03, 0.20, dr_def, step=0.005)
        delta_gap_mm = st.slider("Rotor-Stator Shear Gap [mm]", 0.20, 1.50, 0.50, step=0.05)
        h_stator = st.slider("Stator Height [m]", 0.015, 0.080, hs_def, step=0.005)

    with st.expander("3. Fluid & Rheology (Herschel-Bulkley-Arrhenius)"):
        rho = st.number_input("Density [kg/m³]", 700.0, 1800.0, 1020.0, step=10.0)
        cp = st.number_input("Specific Heat cp [J/(kg·K)]", 1500.0, 4500.0, 3950.0, step=50.0)
        tau_y = st.slider("Yield Stress τ_y [Pa]", 0.0, 25.0, 1.5, step=0.25)
        K_ref = st.slider("Consistency Index K [Pa·sⁿ]", 0.001, 5.0, 0.35, step=0.05)
        n_flow = st.slider("Flow Behavior Index n [-]", 0.30, 1.20, 0.72, step=0.02)
        E_a_kJ = st.slider("Activation Energy E_a [kJ/mol]", 0.0, 50.0, 18.0, step=1.0)

    with st.expander("4. Thermal & Jacket Control"):
        T_init_C = st.slider("Initial Batch Temp [°C]", 5.0, 70.0, 25.0, step=1.0)
        T_j_in_C = st.slider("Jacket Coolant Inlet [°C]", 0.0, 60.0, 15.0, step=1.0)
        m_dot_j = st.slider("Jacket Coolant Flow [kg/s]", 0.05, 2.00, mj_def, step=0.05)
        h_jacket = st.slider("Jacket Film Coeff h_j [W/(m²·K)]", 500.0, 5000.0, 2200.0, step=100.0)
        t_wall_mm = st.slider("SS316L Wall Thickness [mm]", 2.0, 10.0, tw_def, step=0.5)
        t_end_s = st.slider("Simulation Horizon [s]", 60, 900, 300, step=30)

    with st.expander("5. Multiphase & DLVO Interparticle Forces"):
        sigma_mN = st.slider("Interfacial Tension σ [mN/m]", 1.0, 60.0, 15.0, step=1.0)
        phi_disp = st.slider("Dispersed Phase Fraction φ [-]", 0.01, 0.40, 0.10, step=0.01)
        mu_disp_cP = st.slider("Dispersed Viscosity [cP]", 1.0, 200.0, 30.0, step=5.0)
        rho_solid = st.number_input("API Solid Density [kg/m³]", 900.0, 2500.0, 1350.0, step=25.0)
        d_part_um = st.slider("Mean Particle Size [μm]", 10.0, 500.0, 100.0, step=10.0)
        w_solid_pct = st.slider("Solid Loading [wt%]", 0.0, 30.0, 5.0, step=1.0)
        zeta_mV = st.slider("Zeta Potential ζ [mV]", -60.0, 60.0, -28.0, step=2.0)
        ionic_M = st.slider("Ionic Strength [mol/L]", 0.001, 0.200, 0.010, step=0.005)

params = VisiMixExtendedParams(
    V_total=V_L / 1000.0, T_tank=T_tank, P_headspace=P_head_bar * 1e5,
    n_baffles=n_baffles, off_center_ratio=off_center,
    D_mag=D_mag, N_mag_rpm=float(N_mag_rpm), D_rs=D_rs,
    delta_gap=delta_gap_mm / 1000.0, h_stator=h_stator, N_rs_rpm=float(N_rs_rpm),
    rho=rho, cp=cp, tau_y_ref=tau_y, K_ref=K_ref, n_flow=n_flow, E_a=E_a_kJ * 1000.0,
    T_init=T_init_C + 273.15, T_j_in=T_j_in_C + 273.15, m_dot_j=m_dot_j,
    h_jacket=h_jacket, t_wall=t_wall_mm / 1000.0,
    sigma_int=sigma_mN / 1000.0, phi_disp=phi_disp, mu_disp=mu_disp_cP / 1000.0,
    rho_solid=rho_solid, d_particle=d_part_um * 1e-6, w_solid_frac=w_solid_pct / 100.0,
    zeta_mV=zeta_mV, ionic_strength_M=ionic_M,
)

with st.spinner("Solving coupled 6-compartment thermo-fluid DAE..."):
    t_arr, y_arr, mu_hist, s_gen_hist, cav_hist, diag = run_cached_dae(dataclasses.asdict(params), float(t_end_s))

c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("95% Blend Time (t₉₅)", fmt_blend(diag["t_95_s"], float(t_end_s)))
c2.metric("Shear-Gap Spike (ΔT)", f"+{diag['dT_pass_rs_C']:.2f} °C")
c3.metric("Kolmogorov Scale (η₀)", f"{diag['eta_min_um']:.2f} μm")
c4.metric("Dead Zone Volume", f"{diag['dead_zone_pct']:.1f}%", delta="Safe" if diag["dead_zone_pct"] < 5 else "Stagnant", delta_color="normal" if diag["dead_zone_pct"] < 5 else "inverse")
c5.metric("Cavitation Margin", f"{diag['cavitation_margin_kPa']:.1f} kPa", delta="Safe" if diag["cavitation_margin_kPa"] > 15 else "Risk", delta_color="normal" if diag["cavitation_margin_kPa"] > 15 else "inverse")
c6.metric("DLVO Barrier", f"{diag['dlvo']['barrier_kBT']:.1f} kBT")

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1. Live 2D SVG & 6-Zone DAE",
    "2. VisiMix + DLVO Report",
    "3. FlowMLLab GP-UQ Scale-Up",
    "4. PBE (pbepack vs Koren TVD)",
    "5. 2D PINN Field & V&V Gates",
])

# ==============================================================================
# TAB 1: LIVE 2D SVG + 6-ZONE DAE
# ==============================================================================
with tab1:
    zone_labels = ["Z0: Shear Gap", "Z1: Mag Impeller", "Z2: Lower Core", "Z3: Lower Wall", "Z4: Upper Core", "Z5: Upper Wall"]
    t_idx = st.slider("Scrub Simulation Time Step", 0, len(t_arr) - 1, len(t_arr) - 1, format="Step %d")
    t_cur = float(t_arr[t_idx])
    T_zones_cur_C = y_arr[0:6, t_idx] - 273.15
    T_j_cur_C = float(y_arr[6, t_idx] - 273.15)

    V_cur, A_jac_cur, H_liq_cur = compute_geometry(params)
    diag_cur = compute_visimix_diagnostics(t_arr[: max(t_idx + 1, 2)], y_arr[:, : max(t_idx + 1, 2)], params, V_cur, A_jac_cur, H_liq_cur)
    components.html(render_vessel_svg(params, T_zones_cur_C, T_j_cur_C, diag_cur, t_cur), height=540, scrolling=False)

    fig, axes = plt.subplots(2, 2, figsize=(13, 7.6))
    for i in range(6):
        axes[0, 0].plot(t_arr, y_arr[i, :] - 273.15, label=zone_labels[i], lw=2.0 if i == 0 else 1.2)
    axes[0, 0].plot(t_arr, y_arr[6, :] - 273.15, "--k", label="Jacket Out")
    axes[0, 0].axvline(t_cur, color="#64748b", ls=":", lw=1.2)
    axes[0, 0].set_title("Zonal Thermal Profiles")
    axes[0, 0].set_xlabel("Time [s]")
    axes[0, 0].set_ylabel("Temperature [°C]")
    axes[0, 0].legend(fontsize=8)
    axes[0, 0].grid(True, alpha=0.3)

    for i in range(6):
        axes[0, 1].plot(t_arr, y_arr[7 + i, :], label=zone_labels[i])
    axes[0, 1].axhline(1.0, color="k", ls=":", lw=1)
    if not np.isnan(diag["t_95_s"]):
        axes[0, 1].axvline(diag["t_95_s"], color="r", ls="--", label=f"t_95 = {diag['t_95_s']:.1f} s")
        axes[0, 1].set_xlim(0, min(t_end_s, max(diag["t_95_s"] * 2.5, 45.0)))
    axes[0, 1].set_title("Tracer Homogenization (Top Injection in Z5)")
    axes[0, 1].set_xlabel("Time [s]")
    axes[0, 1].set_ylabel("C / C_eq [-]")
    axes[0, 1].legend(fontsize=8)
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].semilogy(t_arr, mu_hist[:, 0], label="Z0: Shear Gap", lw=1.8)
    axes[1, 0].semilogy(t_arr, mu_hist[:, 2], label="Z2: Lower Core")
    axes[1, 0].semilogy(t_arr, mu_hist[:, 5], label="Z5: Upper Wall")
    axes[1, 0].set_title("Apparent Viscosity Across Zones [cP]")
    axes[1, 0].set_xlabel("Time [s]")
    axes[1, 0].set_ylabel("Viscosity [cP]")
    axes[1, 0].legend(fontsize=8)
    axes[1, 0].grid(True, alpha=0.3)

    ax4 = axes[1, 1]
    ax4_r = ax4.twinx()
    l1 = ax4.plot(t_arr, s_gen_hist, color="tab:red", label="Entropy Gen [W/K]")
    l2 = ax4_r.plot(t_arr, cav_hist, color="tab:blue", ls="--", label="Cavitation Margin [kPa]")
    ax4.set_title("Thermodynamic Feasibility (2nd Law & Cavitation)")
    ax4.set_xlabel("Time [s]")
    ax4.set_ylabel("Entropy Gen [W/K]", color="tab:red")
    ax4_r.set_ylabel("Cavitation Margin [kPa]", color="tab:blue")
    ax4.legend(l1 + l2, [l.get_label() for l in (l1 + l2)], fontsize=8)
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

# ==============================================================================
# TAB 2: VISIMIX + FLUIDS + DLVO REPORT
# ==============================================================================
with tab2:
    f1, f2, f3, f4 = st.columns(4)
    f1.info(f"**Mixing Type:** {diag['mixing_type']}")
    (f2.error if "HIGH" in diag["air_entrainment"] else f2.warning if "MODERATE" in diag["air_entrainment"] else f2.success)(
        f"**Vortex:** {diag['air_entrainment']} (Hv={diag['H_v_mm']:.0f} mm)"
    )
    (f3.warning if diag["N_over_Njs"] < 1.0 else f3.success)(f"**Solids:** {diag['susp_quality']} ({diag['N_over_Njs']:.2f}x Njs)")
    (f4.success if "STABLE" in diag["dlvo"]["status"] and "UNSTABLE" not in diag["dlvo"]["status"] else f4.warning)(
        f"**DLVO:** {diag['dlvo']['status']} (α={diag['dlvo']['alpha_agg']:.3f})"
    )

    col_l, col_r = st.columns(2)
    with col_l:
        st.dataframe(pd.DataFrame([
            ("Geometry Engine", "CalebBell/fluids ASME Torispherical" if HAS_FLUIDS else "Cylindrical/Dish Fallback"),
            ("Total Shaft Power / P/V", f"{diag['P_tot_W']:.1f} W ({diag['P_per_V_kW_m3']:.2f} kW/m³)"),
            ("Magnetic Mixer (P / M / v_tip)", f"{diag['P_mag_W']:.1f} W | {diag['M_mag_Nm']:.2f} N·m | {diag['v_tip_mag']:.2f} m/s"),
            ("Rotor-Stator (P / M / v_tip)", f"{diag['P_rs_W']:.1f} W | {diag['M_rs_Nm']:.2f} N·m | {diag['v_tip_rs']:.2f} m/s"),
            ("Reynolds (Mag / R-S)", f"{diag['Re_mag']:.0f} ({diag['regime_mag']}) / {diag['Re_rs']:.0f} ({diag['regime_rs']})"),
            ("Discharge Jets (Mag / R-S)", f"{diag['v_jet_mag']:.2f} / {diag['v_jet_rs']:.2f} m/s"),
            ("Axial (Up / Down) / Swirl v_θ", f"{diag['v_ax_up']:.3f} / {diag['v_ax_down']:.3f} / {diag['v_theta']:.3f} m/s"),
            ("Shear Rate (Max / Avg / Wall)", f"{diag['gamma_max']:.0f} / {diag['gamma_avg']:.1f} / {diag['gamma_wall']:.1f} s⁻¹"),
            ("Shear Stress (Max / Avg / Wall)", f"{diag['tau_max']:.1f} / {diag['tau_avg']:.2f} / {diag['tau_wall']:.2f} Pa"),
        ], columns=["Parameter", "Value"]), use_container_width=True, hide_index=True)

    with col_r:
        st.dataframe(pd.DataFrame([
            ("Blend Times (t₉₅ / t₉₉)", f"{fmt_blend(diag['t_95_s'], float(t_end_s))} / {fmt_blend(diag['t_99_s'], float(t_end_s))}"),
            ("Dissipation ε (Max / Avg)", f"{diag['eps_max']:.1f} / {diag['eps_avg']:.2f} W/kg ({diag['eps_ratio']:.0f}×)"),
            ("Kolmogorov η (Min / Avg)", f"{diag['eta_min_um']:.2f} / {diag['eta_avg_um']:.1f} μm"),
            ("Overall U / Internal h_in", f"{diag['U_avg']:.1f} / {diag['h_in_avg']:.1f} W/(m²·K)"),
            ("Jacket Cooling / Net Heat", f"{diag['Q_jacket_W']:.1f} W / {diag['net_heat_W']:+.1f} W"),
            ("Emulsion d_max / Sauter d₃₂", f"{diag['d_max_um']:.2f} / {diag['d_32_um']:.2f} μm"),
            ("Zwietering N_js / Settling v_t", f"{diag['N_js_rpm']:.0f} RPM / {diag['v_settling_mm_s']:.2f} mm/s"),
            ("Solid-Liquid k_sl (Sherwood)", f"{diag['k_sl_mm_s']:.3f} mm/s (Sh = {diag['Sh_sl']:.1f})"),
            ("DLVO Debye / Barrier / α_agg", f"{diag['dlvo']['debye_nm']:.1f} nm | {diag['dlvo']['barrier_kBT']:.1f} kBT | {diag['dlvo']['alpha_agg']:.3f}"),
        ], columns=["Parameter", "Value"]), use_container_width=True, hide_index=True)

    st.download_button("Download Engineering Report (.txt)", format_text_report(params, diag, float(t_end_s)), f"gmp_mixer_report_{int(V_L)}L.txt")

# ==============================================================================
# TAB 3: FLOWMLLAB-STYLE GP-UQ MULTI-SCALE OPTIMIZER
# ==============================================================================
with tab3:
    st.subheader("FlowMLLab-Style SciML Surrogate Scale-Up (20 L → 200 L → 1000 L)")
    st.caption("Trains a Matérn-5/2 Gaussian Process surrogate on Latin-Hypercube DAE samples with ±2σ uncertainty maps and an exact-DAE verification gate at the predicted optimum.")

    sc1, sc2, sc3 = st.columns(3)
    with sc1:
        ref_mag_20 = st.number_input("20 L Ref Mag Speed [RPM]", 100, 1000, 500, step=25)
        ref_rs_20 = st.number_input("20 L Ref R-S Speed [RPM]", 1000, 6000, 4500, step=100)
        n_lhs = st.slider("Latin-Hypercube DAE Samples / Scale", 10, 30, 16, step=2)
    with sc2:
        w_t95 = st.slider("Weight: Match t₉₅", 0.0, 5.0, 1.0, step=0.5)
        w_dT = st.slider("Weight: Match Shear-Gap ΔT_pass", 0.0, 5.0, 1.5, step=0.5)
        w_eta = st.slider("Weight: Match Kolmogorov η₀", 0.0, 5.0, 2.0, step=0.5)
    with sc3:
        min_cav = st.number_input("Min Cavitation Margin [kPa]", 0.0, 100.0, 15.0, step=5.0)
        min_alpha = st.slider("Min Cavern Factor α_cav", 0.1, 1.0, 0.80, step=0.05)
        max_dT_b = st.number_input("Max 3-min Bulk ΔT [°C]", 1.0, 20.0, 5.0, step=1.0)

    if st.button("Train FlowMLLab GP-UQ Surrogates & Optimize Scales", type="primary"):
        scales = get_vessel_scales(params, float(ref_mag_20), float(ref_rs_20))
        weights = {"t_95": w_t95, "dT_pass": w_dT, "eta_0": w_eta}
        constraints = {"min_cav_kPa": min_cav, "min_alpha_cav": min_alpha, "max_dT_bulk": max_dT_b}

        prog = st.progress(0.0, text="Evaluating 20 L Reference Baseline...")
        ref_20 = evaluate_setpoint_fast(scales["20L"], ref_mag_20, ref_rs_20)
        targets = {"t_95": ref_20["t_95"], "dT_pass": ref_20["dT_pass"], "eta_0": ref_20["eta_0"]}

        results = {"20L": ref_20}
        surr_store = {}
        bounds_map = {"200L": ((150, 550), (1500, 4200)), "1000L": ((100, 420), (1000, 3000))}

        for idx_s, (name, (mb, rb)) in enumerate(bounds_map.items()):
            bp = 0.05 + idx_s * 0.47
            opt_res, mg, rg, maps = run_flowmllab_gp_scaleup(
                scales[name], targets, mb, rb, weights, constraints, n_lhs=n_lhs,
                progress_cb=lambda f, b=bp, nm=name: prog.progress(min(b + f * 0.46, 0.99), text=f"Training {nm} GP-UQ Surrogate ({int(f*100)}%)..."),
            )
            results[name] = opt_res
            surr_store[name] = (mg, rg, maps)
        prog.progress(1.0, text="Surrogate Training & Exact-DAE Verification Complete!")

        rows = [
            ("Magnetic Mixer Speed [RPM]", "N_mag_rpm", "{:.0f}"),
            ("Rotor-Stator Speed [RPM]", "N_rs_rpm", "{:.0f}"),
            ("Exact DAE t₉₅ [s]", "t_95", "{:.2f}"),
            ("Shear-Gap ΔT_pass [°C]", "dT_pass", "+{:.2f}"),
            ("Kolmogorov η₀ [μm]", "eta_0", "{:.2f}"),
            ("Sauter Droplet d₃₂ [μm]", "d_32_um", "{:.2f}"),
            ("Dead Zone Volume [%]", "dead_zone_pct", "{:.1f}"),
            ("Cavitation Margin [kPa]", "cav_margin_kPa", "{:.1f}"),
            ("R-S Turnover [s/pass]", "turnover_s", "{:.1f}"),
            ("Total Shaft Power [kW]", "P_total_kW", "{:.2f}"),
        ]
        comp_df = pd.DataFrame([
            {"Metric": lbl, "20 L (Ref)": fmt.format(results["20L"][k]), "200 L (Opt)": fmt.format(results["200L"][k]), "1000 L (Opt)": fmt.format(results["1000L"][k])}
            for lbl, k, fmt in rows
        ])
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        st.info(
            f"**FlowMLLab Surrogate Gate (Held-Out Exact DAE Check):** "
            f"200 L GP Error = **{results['200L']['gp_err_pct']:.2f}%** (±2σ = {results['200L']['gp_2sigma_t95']:.2f} s) | "
            f"1000 L GP Error = **{results['1000L']['gp_err_pct']:.2f}%** (±2σ = {results['1000L']['gp_2sigma_t95']:.2f} s)"
        )

        fig_s, axes_s = plt.subplots(2, 2, figsize=(13.5, 9.2))
        for col_i, name in enumerate(["200L", "1000L"]):
            mg, rg, maps = surr_store[name]
            M, R = np.meshgrid(mg, rg)
            opt = results[name]

            # Top row: Mean Pareto Loss + Iso-contours + LHS sample points
            ax = axes_s[0, col_i]
            cf = ax.contourf(M, R, np.log10(maps["loss"] + 1e-4), levels=18, cmap="viridis_r", alpha=0.85)
            plt.colorbar(cf, ax=ax, label="log10(Loss)")
            if maps["t_95"].min() < targets["t_95"] < maps["t_95"].max():
                ax.contour(M, R, maps["t_95"], levels=[targets["t_95"]], colors="white", linewidths=1.8)
            if maps["dT_pass"].min() < targets["dT_pass"] < maps["dT_pass"].max():
                ax.contour(M, R, maps["dT_pass"], levels=[targets["dT_pass"]], colors="orange", linewidths=1.8, linestyles="--")
            if maps["eta_0"].min() < targets["eta_0"] < maps["eta_0"].max():
                ax.contour(M, R, maps["eta_0"], levels=[targets["eta_0"]], colors="cyan", linewidths=1.8, linestyles=":")
            if np.any(maps["feasible"] < 0.5):
                ax.contourf(M, R, maps["feasible"], levels=[-0.1, 0.5], colors="none", hatches=["///"], alpha=0.0)
            ax.scatter(opt["X_lhs"][:, 0], opt["X_lhs"][:, 1], c="white", s=22, alpha=0.7, label="LHS DAE Samples")
            ax.scatter([opt["N_mag_rpm"]], [opt["N_rs_rpm"]], color="red", edgecolor="white", s=160, marker="*", zorder=10, label="Verified Optimum")
            ax.set_title(f"{name} GP Surrogate Design Space")
            ax.set_xlabel("Mag Speed [RPM]")
            ax.set_ylabel("Rotor-Stator Speed [RPM]")
            ax.legend(fontsize=8, loc="lower right")

            # Bottom row: Epistemic 2-sigma Uncertainty Map for t_95
            ax_u = axes_s[1, col_i]
            cfu = ax_u.contourf(M, R, 2.0 * maps["t_95_std"], levels=16, cmap="magma")
            plt.colorbar(cfu, ax=ax_u, label="±2σ Epistemic Uncertainty in t₉₅ [s]")
            ax_u.scatter(opt["X_lhs"][:, 0], opt["X_lhs"][:, 1], c="cyan", s=20, alpha=0.8)
            ax_u.scatter([opt["N_mag_rpm"]], [opt["N_rs_rpm"]], color="lime", edgecolor="black", s=140, marker="*", zorder=10)
            ax_u.set_title(f"{name} GP Uncertainty Map (UQ)")
            ax_u.set_xlabel("Mag Speed [RPM]")
            ax_u.set_ylabel("Rotor-Stator Speed [RPM]")

        plt.tight_layout()
        st.pyplot(fig_s)
        plt.close(fig_s)

# ==============================================================================
# TAB 4: COUPLED PBE (PBEPACK FIXED-PIVOT vs PBM_SCHEMES KOREN TVD)
# ==============================================================================
with tab4:
    st.subheader("6-Compartment Particle / Droplet Size PBE")
    p1, p2, p3 = st.columns(3)
    with p1:
        pbe_scheme = st.selectbox("Discretization Scheme", ["Fixed-Pivot (Kumar-Ramkrishna / pbepack)", "High-Res Koren TVD (PBM_Schemes)"])
        use_dlvo = st.checkbox("Couple DLVO Stability α_agg into Coalescence", value=True)
    with p2:
        dv50_init = st.slider("Initial Feed Dv50 [μm]", 15.0, 200.0, 80.0, step=5.0)
        gsd_init = st.slider("Initial Spread (GSD)", 1.2, 2.5, 1.6, step=0.1)
    with p3:
        C_b1 = st.number_input("Breakup Rate C_b1", 0.001, 2.0, 0.04, step=0.01, format="%.3f")
        C_b2 = st.number_input("Breakup Barrier C_b2", 0.05, 2.0, 0.35, step=0.05, format="%.2f")
        C_c1 = st.number_input("Coalescence C_c1", 0.0, 1.0, 0.02, step=0.005, format="%.3f")

    with st.spinner("Integrating 6-zone PBE..."):
        pbe = run_cached_pbe(dataclasses.asdict(params), t_arr, y_arr, dv50_init, gsd_init, 22, C_b1, C_b2, C_c1, 2.0e9, pbe_scheme, use_dlvo)

    fs = pbe["final_stats"]
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Final Dv10", f"{fs['Dv10']:.2f} μm")
    k2.metric("Final Dv50", f"{fs['Dv50']:.2f} μm")
    k3.metric("Final Dv90", f"{fs['Dv90']:.2f} μm")
    k4.metric("PSD Span", f"{fs['Span']:.2f}")
    k5.metric("Sauter d₃₂", f"{fs['d32']:.2f} μm")
    k6.metric("Volume Drift", f"{pbe['vol_err_pct']:.4f}%")

    fig_p, ax_p = plt.subplots(1, 3, figsize=(14, 4.4))
    ax_p[0].plot(pbe["t"], pbe["Dv90"], "--r", label="Dv90")
    ax_p[0].plot(pbe["t"], pbe["Dv50"], "-b", lw=2.2, label="Dv50")
    ax_p[0].plot(pbe["t"], pbe["Dv10"], ":g", label="Dv10")
    ax_p[0].fill_between(pbe["t"], pbe["Dv10"], pbe["Dv90"], color="#93c5fd", alpha=0.22)
    ax_p[0].set_yscale("log")
    ax_p[0].set_title("Transient Dv10 / Dv50 / Dv90")
    ax_p[0].set_xlabel("Time [s]")
    ax_p[0].set_ylabel("Diameter [μm]")
    ax_p[0].legend(fontsize=8)
    ax_p[0].grid(True, which="both", alpha=0.25)

    for idx_t, lbl, col, ls in [(0, "t=0 s", "#94a3b8", "--"), (len(pbe["t"]) // 3, "Mid", "#f59e0b", "-."), (-1, "Final", "#2563eb", "-")]:
        pdf_pct = (pbe["phi_bulk"][idx_t] / max(np.sum(pbe["phi_bulk"][idx_t]), 1e-12)) * 100.0
        ax_p[1].semilogx(pbe["d_um"], pdf_pct, ls=ls, color=col, lw=2.0, label=lbl)
    ax_p[1].set_title(f"Volume PSD ({pbe_scheme.split(' (')[0]})")
    ax_p[1].set_xlabel("Diameter [μm]")
    ax_p[1].set_ylabel("Volume % / bin")
    ax_p[1].legend(fontsize=8)
    ax_p[1].grid(True, which="both", alpha=0.25)

    ax_p[2].plot(pbe["t"], pbe["Dv50_zones"][:, 0], "-r", lw=2.0, label="Z0 Gap")
    ax_p[2].plot(pbe["t"], pbe["Dv50_zones"][:, 2], "-b", label="Z2 Low Core")
    ax_p[2].plot(pbe["t"], pbe["Dv50_zones"][:, 5], "--k", label="Z5 Up Wall")
    ax_p[2].set_yscale("log")
    ax_p[2].set_title("Spatial Zonal Dv50 Lag")
    ax_p[2].set_xlabel("Time [s]")
    ax_p[2].set_ylabel("Dv50 [μm]")
    ax_p[2].legend(fontsize=8)
    ax_p[2].grid(True, which="both", alpha=0.25)

    plt.tight_layout()
    st.pyplot(fig_p)
    plt.close(fig_p)

# ==============================================================================
# TAB 5: 2D AXISYMMETRIC PINN FIELD (PINNEAPPLE) + PHYSICAL V&V GATES
# ==============================================================================
with tab5:
    st.subheader("2D Axisymmetric Continuous Thermal Field (Sparse FD vs. PINNeAPPle/PyTorch PINN)")
    st.caption("Solves the cylindrical (r, z) heat-transfer + viscous-dissipation PDE with Robin jacket cooling, then executes automated physical V&V gates.")

    r_fd, z_fd, T_fd, q_visc_fd, k_eff_fd = solve_2d_axisymmetric_fd(params, diag)

    col_p1, col_p2 = st.columns([1, 2])
    with col_p1:
        pinn_epochs = st.slider("PINN Training Epochs (CPU)", 150, 800, 350, step=50)
        run_pinn_btn = st.button("Train 2D Axisymmetric PINN & Compare to FD Reference", type="primary", disabled=not HAS_TORCH)
        if not HAS_TORCH:
            st.warning("Install `torch` (and optionally `pinnfactory`) to enable live PINN training. The Sparse FD 2D field is active below.")

    T_pinn, pinn_meta = None, None
    if run_pinn_btn and HAS_TORCH:
        with st.spinner(f"Training 2D Axisymmetric PINN ({pinn_epochs} epochs)..."):
            T_pinn, pinn_meta, _ = train_2d_axisymmetric_pinn(params, diag, r_fd, z_fd, T_fd, q_visc_fd, k_eff_fd, epochs=pinn_epochs)

    n_cols_plot = 3 if T_pinn is not None else 1
    fig_2d, ax_2d = plt.subplots(1, n_cols_plot, figsize=(5.2 * n_cols_plot, 4.6))
    if n_cols_plot == 1:
        ax_2d = [ax_2d]

    RR, ZZ = np.meshgrid(r_fd * 1000.0, z_fd * 1000.0, indexing="ij")
    cf0 = ax_2d[0].contourf(RR, ZZ, T_fd, levels=22, cmap="RdYlBu_r")
    plt.colorbar(cf0, ax=ax_2d[0], label="Temperature [°C]")
    ax_2d[0].set_title(f"Sparse FD Reference 2D Field\n(k_eff = {k_eff_fd:.2f} W/m·K)")
    ax_2d[0].set_xlabel("Radius r [mm]")
    ax_2d[0].set_ylabel("Height z [mm]")

    if T_pinn is not None:
        cf1 = ax_2d[1].contourf(RR, ZZ, T_pinn, levels=22, cmap="RdYlBu_r")
        plt.colorbar(cf1, ax=ax_2d[1], label="Temperature [°C]")
        ax_2d[1].set_title(f"{pinn_meta['backend']} Prediction\n(Rel L2 Error = {pinn_meta['rel_l2_pct']:.2f}%)")
        ax_2d[1].set_xlabel("Radius r [mm]")

        cf2 = ax_2d[2].contourf(RR, ZZ, np.abs(T_pinn - T_fd), levels=18, cmap="inferno")
        plt.colorbar(cf2, ax=ax_2d[2], label="|T_PINN - T_FD| [°C]")
        ax_2d[2].set_title("Absolute Field Error Map")
        ax_2d[2].set_xlabel("Radius r [mm]")

    plt.tight_layout()
    st.pyplot(fig_2d)
    plt.close(fig_2d)

    # Automated V&V Gate Dashboard (FlowMLLab + pbepack)
    st.subheader("Automated Physical Verification & Validation (V&V) Gates")
    smol = run_pbepack_smoluchowski_benchmark()
    vv_rows = [
        ("1. Inter-Zonal Mass Conservation (max |ΣQ_in - ΣQ_out|)", f"{diag['mass_balance_err']:.2e} m³/s", "PASS" if diag["mass_balance_err"] < 1e-12 else "FAIL"),
        ("2. Global Tracer Mass Conservation Error", f"{diag['tracer_mass_err_pct']:.4f} %", "PASS" if diag["tracer_mass_err_pct"] < 0.1 else "FAIL"),
        ("3. Second Law Thermodynamic Feasibility (S_gen > 0)", f"{diag['S_gen_W_K']:.4f} W/K", "PASS" if diag["S_gen_W_K"] > 0 else "FAIL"),
        ("4. pbepack / Kumar-Ramkrishna Analytical Volume Drift", f"{smol['M1_err_pct']:.6f} %", "PASS" if smol["M1_err_pct"] < 1e-3 else "FAIL"),
        ("5. pbepack Analytical Smoluchowski Number N(t) Error", f"{smol['N_err_pct']:.3f} %", "PASS" if smol["N_err_pct"] < 1.5 else "WARN"),
    ]
    if pinn_meta is not None:
        vv_rows.append(("6. PINNeAPPle 2D Field vs Sparse FD Relative L2 Error", f"{pinn_meta['rel_l2_pct']:.2f} %", "PASS" if pinn_meta["rel_l2_pct"] < 5.0 else "WARN"))

    st.dataframe(pd.DataFrame(vv_rows, columns=["Physical V&V Gate", "Measured Value", "Status"]), use_container_width=True, hide_index=True)
