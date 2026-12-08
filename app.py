import dataclasses
from dataclasses import dataclass, replace
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from scipy.integrate import solve_ivp
from scipy.optimize import minimize
from scipy.special import erf
import streamlit as st
import streamlit.components.v1 as components


# ==============================================================================
# 1. DATA MODEL (ALL INTERNAL UNITS IN SI)
# ==============================================================================
@dataclass(frozen=True)
class VisiMixExtendedParams:
    # --- Vessel Geometry & Internals ---
    V_total: float = 0.200              # Total liquid volume [m^3]
    T_tank: float = 0.62                # Vessel internal diameter [m]
    P_headspace: float = 101325.0       # Headspace pressure [Pa]
    n_baffles: int = 0                  # Number of wall baffles (0 = unbaffled GMP tank)
    baffle_width_ratio: float = 0.083   # Baffle width / T_tank
    off_center_ratio: float = 0.12      # Magnetic mixer radial offset e / T_tank
    blade_width_mag: float = 0.028      # Magnetic impeller blade height [m]
    stator_open_frac: float = 0.35      # Open slot fraction of stator wall [-]
    v_dead_crit: float = 0.05           # Critical velocity for stagnation [m/s]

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

    # --- Multiphase (Liquid-Liquid & Solid-Liquid) ---
    sigma_int: float = 0.015            # Interfacial tension [N/m]
    phi_disp: float = 0.10              # Dispersed phase volume fraction [-]
    mu_disp: float = 0.030              # Dispersed phase viscosity [Pa*s]
    rho_solid: float = 1350.0           # Solid particle density [kg/m^3]
    d_particle: float = 100e-6          # Mean particle diameter [m]
    w_solid_frac: float = 0.05          # Solid mass fraction [-]
    D_AB: float = 6.5e-10               # Solute diffusivity [m^2/s]
    S_zwietering: float = 6.2           # Zwietering geometry constant [-]


# ==============================================================================
# 2. CORE 6-COMPARTMENT DAE PHYSICS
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
    A_cross = 0.25 * np.pi * p.T_tank**2
    H_liq = p.V_total / A_cross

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

    A_dish = 1.15 * A_cross
    A_cyl_total = np.pi * p.T_tank * H_liq
    A_jacket = np.array([0.0, 0.0, A_dish, 0.50 * A_cyl_total, 0.0, 0.50 * A_cyl_total])
    return V, A_jacket, H_liq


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

    # Cavern Force Balance (Elson-Solomon)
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

    # Turbulent Exchange Flows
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

    # Mass-Conserving 6x6 Flow Matrix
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

    # Wall Heat Transfer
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

    # Thermodynamics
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
        f_w = 16.0 / Re_w if Re_w < 2000.0 else 0.079 * (Re_w ** -0.25)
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
    g = 9.81
    delta_rho = abs(p.rho_solid - p.rho)
    if delta_rho < 1e-3:
        return 0.0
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

    # Blend Times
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

    # Mechanical & Dimensionless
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

    # Velocities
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

    # Turbulence & Shear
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
    f_w = 16.0 / Re_w if Re_w < 2000.0 else 0.079 * (Re_w ** -0.25)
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

    # Dead Zones, Vortex & Regimes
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

    # Heat Transfer
    A_tot_j = np.sum(A_jacket)
    U_avg = float(np.sum(alg["U_zones"] * A_jacket) / max(A_tot_j, 1e-6))
    Q_jacket_W = float(np.sum(alg["Q_wall_loss"]))
    R_ext = p.t_wall / p.k_wall + 1.0 / p.h_jacket + p.R_foul
    h_in_avg = 1.0 / max((1.0 / max(U_avg, 1e-3)) - R_ext, 1e-5)
    Nu_avg = h_in_avg * p.T_tank / p.k_therm
    Pr_avg = p.cp * float(np.sum(w_vol * mu)) / p.k_therm
    net_heat_W = P_tot - Q_jacket_W

    # Liquid-Liquid Emulsion (Steady-State Hinze / Taylor Estimate)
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

    # Solid-Liquid Suspension (Zwietering)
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
        "T_gap_C": float(T_end[0] - 273.15), "T_bulk_C": float(np.sum(w_vol * T_end) - 273.15),
        "cavitation_margin_kPa": alg["cavitation_margin_kPa"], "S_gen_W_K": alg["S_gen_total"],
        "d_max_um": d_max_um, "d_32_um": d_32_um,
        "interfacial_area": interfacial_area_m2_m3, "breakup_regime": breakup_regime,
        "N_js_rpm": N_js_rpm, "N_over_Njs": N_ratio, "susp_quality": susp_quality,
        "v_settling_mm_s": v_settling * 1000.0, "Sh_sl": Sh_sl, "k_sl_mm_s": k_sl_m_s * 1000.0,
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
        dae_rhs,
        t_span=(0.0, t_end_s),
        y0=y0,
        method="BDF",
        t_eval=t_eval,
        args=(p, V, A_jacket, H_liq),
        rtol=1e-5,
        atol=1e-7,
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
def render_vessel_svg(
    p: VisiMixExtendedParams,
    T_zones_C: np.ndarray,
    T_j_C: float,
    diag: dict,
    t_current_s: float,
) -> str:
    """
    Generates a live 2D SVG cross-section of the GMP dual bottom-mount vessel:
      - 6 compartments color-coded by temperature (RdYlBu_r thermal scale)
      - Cooling jacket colored by jacket temperature
      - Free-surface vortex depression (H_v) and air-entrainment flag
      - Non-Newtonian cavern boundary (H_c / H_liq) and stagnant zone hatching
      - Circulation & discharge jet arrows scaled by local fluid velocity
    """
    all_T = np.append(T_zones_C, T_j_C)
    T_min = float(np.min(all_T))
    T_max = float(np.max(all_T))
    T_span = max(T_max - T_min, 1.0)
    cmap = plt.get_cmap("RdYlBu_r")

    def t_color(temp_c: float) -> str:
        norm = np.clip((temp_c - T_min) / T_span, 0.0, 1.0)
        return mcolors.to_hex(cmap(norm))

    def text_contrast(hex_col: str) -> str:
        r, g, b = mcolors.to_rgb(hex_col)
        lum = 0.299 * r + 0.587 * g + 0.114 * b
        return "#0f172a" if lum > 0.52 else "#ffffff"

    c_z = [t_color(float(T_zones_C[i])) for i in range(6)]
    t_z = [text_contrast(c) for c in c_z]
    c_jac = t_color(float(T_j_C))

    cx = 250.0
    W = 260.0
    x_l = cx - W / 2.0
    x_r = cx + W / 2.0
    wall_w = 50.0
    x_cl = x_l + wall_w
    x_cr = x_r - wall_w

    y_top_head = 55.0
    y_surf = 110.0
    y_mid = 255.0
    y_cyl_bot = 395.0
    y_dish_bot = 445.0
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
        f"M {x_l:.1f} {y_top_head + 35:.1f} "
        f"Q {cx:.1f} {y_top_head - 25:.1f}, {x_r:.1f} {y_top_head + 35:.1f} "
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
              fill="none" stroke="#f59e0b" stroke-width="2.6" stroke-dasharray="7,5"
              clip-path="url(#vesselClip)"/>
        <rect x="{cx - 72:.1f}" y="{cav_label_y - 12:.1f}" width="144" height="17" rx="4"
              fill="#0f172a" fill-opacity="0.78"/>
        <text x="{cx:.1f}" y="{cav_label_y:.1f}" text-anchor="middle" fill="#fcd34d"
              font-size="10.5" font-weight="600">Cavern Hc/H = {diag['H_c_ratio']:.2f}</text>
        """

    baffles_svg = ""
    if p.n_baffles > 0:
        bw = max(p.baffle_width_ratio * W, 10.0)
        baffles_svg = f"""
        <rect x="{x_l + 3:.1f}" y="{y_surf + 15:.1f}" width="{bw:.1f}" height="{y_cyl_bot - y_surf - 25:.1f}"
              fill="#64748b" stroke="#1e293b" stroke-width="1.2" opacity="0.88"/>
        <rect x="{x_r - bw - 3:.1f}" y="{y_surf + 15:.1f}" width="{bw:.1f}" height="{y_cyl_bot - y_surf - 25:.1f}"
              fill="#64748b" stroke="#1e293b" stroke-width="1.2" opacity="0.88"/>
        """

    def vel_stroke(v: float, v_ref: float = 0.8) -> tuple:
        if v < 1e-3:
            return 0.0, 0.0
        w_px = float(np.clip(1.6 + 4.4 * (v / max(v_ref, 0.1)), 1.6, 6.2))
        op = float(np.clip(0.35 + 0.65 * (v / max(v_ref, 0.1)), 0.35, 0.96))
        return w_px, op

    w_ax_u, op_ax_u = vel_stroke(diag["v_ax_up"], 0.5)
    w_ax_d, op_ax_d = vel_stroke(diag["v_ax_down"], 0.5)
    w_jmag, op_jmag = vel_stroke(diag["v_jet_mag"], 2.5)
    w_jrs, op_jrs = vel_stroke(diag["v_jet_rs"], 5.0)
    w_swirl, op_swirl = vel_stroke(diag["v_theta"], 1.2)

    arrows = []
    if w_ax_u > 0:
        for ax_x in [x_l + wall_w * 0.5, x_r - wall_w * 0.5]:
            arrows.append(
                f'<line x1="{ax_x:.1f}" y1="{y_mid + 48:.1f}" x2="{ax_x:.1f}" y2="{y_mid - 52:.1f}" '
                f'stroke="#0f172a" stroke-width="{w_ax_u:.1f}" opacity="{op_ax_u:.2f}" marker-end="url(#arrDark)"/>'
            )
    if w_ax_d > 0:
        arrows.append(
            f'<line x1="{cx:.1f}" y1="{y_mid - 48:.1f}" x2="{cx:.1f}" y2="{y_mid + 52:.1f}" '
            f'stroke="#0f172a" stroke-width="{w_ax_d:.1f}" opacity="{op_ax_d:.2f}" marker-end="url(#arrDark)"/>'
        )
    if w_jmag > 0:
        arrows.append(
            f'<path d="M {x_mag - 14:.1f} {y_cyl_bot + 10:.1f} Q {x_l + 24:.1f} {y_cyl_bot + 4:.1f}, {x_l + 24:.1f} {y_cyl_bot - 36:.1f}" '
            f'fill="none" stroke="#1e293b" stroke-width="{w_jmag:.1f}" opacity="{op_jmag:.2f}" marker-end="url(#arrDark)"/>'
        )
        arrows.append(
            f'<line x1="{x_mag + 18:.1f}" y1="{y_cyl_bot + 12:.1f}" x2="{x_mag + 54:.1f}" y2="{y_cyl_bot + 2:.1f}" '
            f'stroke="#1e293b" stroke-width="{w_jmag:.1f}" opacity="{op_jmag:.2f}" marker-end="url(#arrDark)"/>'
        )
    if w_jrs > 0:
        arrows.append(
            f'<path d="M {x_rs + 18:.1f} {y_cyl_bot + 10:.1f} Q {x_r - 22:.1f} {y_cyl_bot + 4:.1f}, {x_r - 22:.1f} {y_cyl_bot - 42:.1f}" '
            f'fill="none" stroke="#dc2626" stroke-width="{w_jrs:.1f}" opacity="{op_jrs:.2f}" marker-end="url(#arrRed)"/>'
        )
        arrows.append(
            f'<line x1="{x_rs - 18:.1f}" y1="{y_cyl_bot + 10:.1f}" x2="{x_rs - 52:.1f}" y2="{y_cyl_bot - 4:.1f}" '
            f'stroke="#dc2626" stroke-width="{w_jrs:.1f}" opacity="{op_jrs:.2f}" marker-end="url(#arrRed)"/>'
        )
    if w_swirl > 0:
        arrows.append(
            f'<path d="M {cx - 50:.1f} {y_surf + 26:.1f} A 55 12 0 0 0 {cx + 50:.1f} {y_surf + 26:.1f}" '
            f'fill="none" stroke="#0369a1" stroke-width="{min(w_swirl, 3.5):.1f}" stroke-dasharray="4,3" '
            f'opacity="{op_swirl:.2f}" marker-end="url(#arrBlue)"/>'
        )
    arrows_svg = "\n".join(arrows)

    cb_stops = "\n".join(
        f'<stop offset="{int(frac * 100)}%" stop-color="{mcolors.to_hex(cmap(1.0 - frac))}"/>'
        for frac in np.linspace(0.0, 1.0, 9)
    )

    vessel_inner_path = (
        f"M {x_l:.1f} {y_top_head + 35:.1f} "
        f"Q {cx:.1f} {y_top_head - 25:.1f}, {x_r:.1f} {y_top_head + 35:.1f} "
        f"L {x_r:.1f} {y_cyl_bot:.1f} "
        f"Q {x_r:.1f} {y_dish_bot:.1f}, {cx:.1f} {y_dish_bot:.1f} "
        f"Q {x_l:.1f} {y_dish_bot:.1f}, {x_l:.1f} {y_cyl_bot:.1f} Z"
    )
    j_pad = 14.0
    jacket_path = (
        f"M {x_l - j_pad:.1f} {y_surf + 22:.1f} "
        f"L {x_l - j_pad:.1f} {y_cyl_bot + 4:.1f} "
        f"Q {x_l - j_pad:.1f} {y_dish_bot + j_pad:.1f}, {cx:.1f} {y_dish_bot + j_pad:.1f} "
        f"Q {x_r + j_pad:.1f} {y_dish_bot + j_pad:.1f}, {x_r + j_pad:.1f} {y_cyl_bot + 4:.1f} "
        f"L {x_r + j_pad:.1f} {y_surf + 22:.1f} "
        f"L {x_r:.1f} {y_surf + 22:.1f} "
        f"L {x_r:.1f} {y_cyl_bot:.1f} "
        f"Q {x_r:.1f} {y_dish_bot:.1f}, {cx:.1f} {y_dish_bot:.1f} "
        f"Q {x_l:.1f} {y_dish_bot:.1f}, {x_l:.1f} {y_cyl_bot:.1f} "
        f"L {x_l:.1f} {y_surf + 22:.1f} Z"
    )

    air_badge_col = "#dc2626" if "HIGH" in diag["air_entrainment"] else ("#d97706" if "MODERATE" in diag["air_entrainment"] else "#16a34a")
    T_mid_lbl = 0.5 * (T_min + T_max)

    return f"""
    <div style="display:flex; justify-content:center; background:#ffffff; border:1px solid #e2e8f0; border-radius:10px; padding:8px;">
    <svg viewBox="0 0 720 520" width="100%" style="max-width:860px; font-family:Inter, system-ui, -apple-system, sans-serif;">
      <defs>
        <clipPath id="vesselClip">
          <path d="{vessel_inner_path}"/>
        </clipPath>
        <linearGradient id="tempGrad" x1="0%" y1="0%" x2="0%" y2="100%">
          {cb_stops}
        </linearGradient>
        <pattern id="deadHatch" width="10" height="10" patternTransform="rotate(45 0 0)" patternUnits="userSpaceOnUse">
          <line x1="0" y1="0" x2="0" y2="10" stroke="#475569" stroke-width="2.2"/>
        </pattern>
        <marker id="arrDark" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#0f172a"/>
        </marker>
        <marker id="arrRed" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="5.5" markerHeight="5.5" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#dc2626"/>
        </marker>
        <marker id="arrBlue" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse">
          <path d="M 0 1 L 10 5 L 0 9 z" fill="#0369a1"/>
        </marker>
      </defs>

      <!-- Title Banner -->
      <text x="20" y="24" font-size="14" font-weight="700" fill="#0f172a">
        Live 6-Compartment GMP Vessel Cross-Section (t = {t_current_s:.0f} s)
      </text>
      <text x="20" y="41" font-size="11" fill="#475569">
        {p.V_total*1000:.0f} L | T = {p.T_tank:.2f} m | H = {H_liq_m:.2f} m | Baffles = {p.n_baffles} | Mag = {p.N_mag_rpm:.0f} RPM | R-S = {p.N_rs_rpm:.0f} RPM
      </text>

      <!-- Outer Cooling Jacket -->
      <path d="{jacket_path}" fill="{c_jac}" stroke="#334155" stroke-width="1.8"/>
      <text x="{x_l - j_pad - 6:.1f}" y="{y_mid + 65:.1f}" text-anchor="end" font-size="10" font-weight="600" fill="#334155">
        Jacket
      </text>
      <text x="{x_l - j_pad - 6:.1f}" y="{y_mid + 78:.1f}" text-anchor="end" font-size="10" fill="#475569">
        {T_j_C:.1f} °C
      </text>

      <!-- 6 Compartments -->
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

        <!-- Z1: Magnetic Impeller Swept Zone -->
        <ellipse cx="{x_mag:.1f}" cy="{y_cyl_bot + 16:.1f}" rx="34" ry="20"
                 fill="{c_z[1]}" stroke="#0f172a" stroke-width="1.5" stroke-dasharray="3,2"/>

        <!-- Z0: Rotor-Stator Shear Gap Zone -->
        <rect x="{x_rs - 24:.1f}" y="{y_cyl_bot - 4:.1f}" width="48" height="36" rx="8"
              fill="{c_z[0]}" stroke="#dc2626" stroke-width="2.2"/>

        <!-- Headspace & Vortex Depression Mask -->
        <path d="{headspace_poly}" fill="#f1f5f9"/>
        <path d="{vortex_curve}" fill="none" stroke="#0284c7" stroke-width="2.2"/>

        {baffles_svg}
      </g>

      {cavern_svg}
      {arrows_svg}

      <!-- Bottom-Mount Magnetic Mixer Hardware -->
      <rect x="{x_mag - 6:.1f}" y="{y_cyl_bot + 26:.1f}" width="12" height="38" fill="#475569" stroke="#0f172a" stroke-width="1.2"/>
      <polygon points="{x_mag - 24:.1f},{y_cyl_bot + 16:.1f} {x_mag + 24:.1f},{y_cyl_bot + 16:.1f} {x_mag + 18:.1f},{y_cyl_bot + 24:.1f} {x_mag - 18:.1f},{y_cyl_bot + 24:.1f}"
               fill="#94a3b8" stroke="#0f172a" stroke-width="1.3"/>
      <rect x="{x_mag - 16:.1f}" y="{y_dish_bot + j_pad + 2:.1f}" width="32" height="22" rx="3" fill="#334155"/>
      <text x="{x_mag:.1f}" y="{y_dish_bot + j_pad + 38:.1f}" text-anchor="middle" font-size="10" font-weight="600" fill="#1e293b">
        Mag Mixer (Z1)
      </text>

      <!-- Bottom-Mount Rotor-Stator Hardware -->
      <rect x="{x_rs - 5:.1f}" y="{y_cyl_bot + 22:.1f}" width="10" height="44" fill="#475569" stroke="#0f172a" stroke-width="1.2"/>
      <rect x="{x_rs - 16:.1f}" y="{y_cyl_bot + 4:.1f}" width="32" height="20" rx="3" fill="#cbd5e1" stroke="#0f172a" stroke-width="1.4"/>
      <line x1="{x_rs - 10:.1f}" y1="{y_cyl_bot + 6:.1f}" x2="{x_rs - 10:.1f}" y2="{y_cyl_bot + 22:.1f}" stroke="#0f172a" stroke-width="1.3"/>
      <line x1="{x_rs:.1f}" y1="{y_cyl_bot + 6:.1f}" x2="{x_rs:.1f}" y2="{y_cyl_bot + 22:.1f}" stroke="#0f172a" stroke-width="1.3"/>
      <line x1="{x_rs + 10:.1f}" y1="{y_cyl_bot + 6:.1f}" x2="{x_rs + 10:.1f}" y2="{y_cyl_bot + 22:.1f}" stroke="#0f172a" stroke-width="1.3"/>
      <rect x="{x_rs - 18:.1f}" y="{y_dish_bot + j_pad + 2:.1f}" width="36" height="24" rx="3" fill="#991b1b"/>
      <text x="{x_rs:.1f}" y="{y_dish_bot + j_pad + 38:.1f}" text-anchor="middle" font-size="10" font-weight="600" fill="#991b1b">
        Rotor-Stator (Z0)
      </text>

      <!-- SS316L Vessel Wall Outline -->
      <path d="{vessel_inner_path}" fill="none" stroke="#1e293b" stroke-width="2.6"/>

      <!-- Zonal Temperature Labels -->
      <text x="{x_l + wall_w/2:.1f}" y="{y_surf + 68:.1f}" text-anchor="middle" font-size="10" font-weight="700" fill="{t_z[5]}">Z5</text>
      <text x="{x_l + wall_w/2:.1f}" y="{y_surf + 81:.1f}" text-anchor="middle" font-size="9.5" fill="{t_z[5]}">{T_zones_C[5]:.1f}°C</text>

      <text x="{cx:.1f}" y="{y_surf + 68:.1f}" text-anchor="middle" font-size="10.5" font-weight="700" fill="{t_z[4]}">Z4 Upper Core</text>
      <text x="{cx:.1f}" y="{y_surf + 82:.1f}" text-anchor="middle" font-size="10" fill="{t_z[4]}">{T_zones_C[4]:.1f}°C</text>

      <text x="{x_r - wall_w/2:.1f}" y="{y_mid + 70:.1f}" text-anchor="middle" font-size="10" font-weight="700" fill="{t_z[3]}">Z3</text>
      <text x="{x_r - wall_w/2:.1f}" y="{y_mid + 83:.1f}" text-anchor="middle" font-size="9.5" fill="{t_z[3]}">{T_zones_C[3]:.1f}°C</text>

      <text x="{cx:.1f}" y="{y_mid + 76:.1f}" text-anchor="middle" font-size="10.5" font-weight="700" fill="{t_z[2]}">Z2 Lower Core</text>
      <text x="{cx:.1f}" y="{y_mid + 90:.1f}" text-anchor="middle" font-size="10" fill="{t_z[2]}">{T_zones_C[2]:.1f}°C</text>

      <!-- Vortex Depth Callout -->
      <line x1="{x_l - 6:.1f}" y1="{y_surf:.1f}" x2="{x_mag:.1f}" y2="{y_surf:.1f}" stroke="#0284c7" stroke-width="1" stroke-dasharray="3,2"/>
      <line x1="{x_mag:.1f}" y1="{y_surf:.1f}" x2="{x_mag:.1f}" y2="{y_vortex_tip:.1f}" stroke="#0284c7" stroke-width="1.5"/>
      <text x="{cx:.1f}" y="{y_top_head + 28:.1f}" text-anchor="middle" font-size="10.5" font-weight="600" fill="#0369a1">
        Vortex Hv = {diag['H_v_mm']:.0f} mm ({vortex_frac*100:.0f}% of H)
      </text>

      <!-- RIGHT PANEL: Thermal Colorbar & Live Telemetry -->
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
# 5. MULTI-SCALE PARAMETER SWEEP & OPTIMIZER (20 L -> 200 L -> 1000 L)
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
    t_eval = np.unique(np.concatenate([np.linspace(0.0, 30.0, 45), np.linspace(30.0, t_horizon_s, 45)]))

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
        "N_mag_rpm": N_mag_rpm,
        "N_rs_rpm": N_rs_rpm,
        "t_95": float(t_95),
        "dT_pass": float(diag["dT_pass_rs_C"]),
        "eta_0": float(diag["eta_min_um"]),
        "eps_0": float(diag["eps_max"]),
        "d_32_um": float(diag["d_32_um"]),
        "dead_zone_pct": float(diag["dead_zone_pct"]),
        "H_v_mm": float(diag["H_v_mm"]),
        "N_over_Njs": float(diag["N_over_Njs"]),
        "cav_margin_kPa": float(cav_min),
        "alpha_cav": float(diag["alpha_cav"]),
        "dT_bulk": float(dT_bulk),
        "P_total_kW": float(diag["P_tot_W"] / 1000.0),
        "turnover_s": float(diag["t_turnover_rs_s"]),
        "S_gen": float(diag["S_gen_W_K"]),
    }


def run_scaleup_sweep(p_scale, targets, mag_grid, rs_grid, weights, constraints, progress_cb=None):
    n_m, n_r = len(mag_grid), len(rs_grid)
    maps = {k: np.zeros((n_r, n_m)) for k in ["t_95", "dT_pass", "eta_0", "loss", "feasible"]}

    def compute_loss(res):
        e_t95 = (res["t_95"] - targets["t_95"]) / max(targets["t_95"], 1e-3)
        e_dT = (res["dT_pass"] - targets["dT_pass"]) / max(targets["dT_pass"], 1e-3)
        e_eta = (res["eta_0"] - targets["eta_0"]) / max(targets["eta_0"], 1e-3)
        return weights["t_95"] * e_t95**2 + weights["dT_pass"] * e_dT**2 + weights["eta_0"] * e_eta**2

    def is_feasible(res):
        return (
            res["cav_margin_kPa"] >= constraints["min_cav_kPa"]
            and res["alpha_cav"] >= constraints["min_alpha_cav"]
            and res["dT_bulk"] <= constraints["max_dT_bulk"]
            and res["S_gen"] > 0.0
        )

    best_grid_res, best_grid_loss = None, np.inf
    step = 0
    total_steps = n_m * n_r

    for j, N_rs in enumerate(rs_grid):
        for i, N_mag in enumerate(mag_grid):
            res = evaluate_setpoint_fast(p_scale, N_mag, N_rs)
            feas = is_feasible(res)
            loss = compute_loss(res)
            maps["t_95"][j, i] = res["t_95"]
            maps["dT_pass"][j, i] = res["dT_pass"]
            maps["eta_0"][j, i] = res["eta_0"]
            maps["loss"][j, i] = loss
            maps["feasible"][j, i] = 1.0 if feas else 0.0

            if feas and loss < best_grid_loss:
                best_grid_loss = loss
                best_grid_res = res

            step += 1
            if progress_cb is not None:
                progress_cb(step / total_steps)

    if best_grid_res is None:
        idx_min = np.unravel_index(np.argmin(maps["loss"]), maps["loss"].shape)
        best_grid_res = evaluate_setpoint_fast(p_scale, mag_grid[idx_min[1]], rs_grid[idx_min[0]])

    def penalized_obj(x):
        N_m, N_r = x
        if N_m < mag_grid[0] or N_m > mag_grid[-1] or N_r < rs_grid[0] or N_r > rs_grid[-1]:
            return 1e6
        res = evaluate_setpoint_fast(p_scale, N_m, N_r)
        loss = compute_loss(res)
        if res["cav_margin_kPa"] < constraints["min_cav_kPa"]:
            loss += 50.0 * (constraints["min_cav_kPa"] - res["cav_margin_kPa"]) ** 2
        if res["alpha_cav"] < constraints["min_alpha_cav"]:
            loss += 500.0 * (constraints["min_alpha_cav"] - res["alpha_cav"]) ** 2
        if res["dT_bulk"] > constraints["max_dT_bulk"]:
            loss += 20.0 * (res["dT_bulk"] - constraints["max_dT_bulk"]) ** 2
        return loss

    opt = minimize(
        penalized_obj,
        x0=[best_grid_res["N_mag_rpm"], best_grid_res["N_rs_rpm"]],
        method="Nelder-Mead",
        options={"xatol": 8.0, "fatol": 2e-3, "maxiter": 25},
    )
    opt_res = evaluate_setpoint_fast(p_scale, opt.x[0], opt.x[1])
    opt_res["feasible"] = is_feasible(opt_res)
    return opt_res, maps


# ==============================================================================
# 6. 6-COMPARTMENT DISCRETIZED POPULATION BALANCE EQUATION (PBE) ENGINE
# ==============================================================================
def build_pbe_grid(d_min_um: float = 0.5, d_max_um: float = 200.0, M: int = 20):
    """
    Constructs a geometric droplet/particle grid and precomputes exact
    volume-conserving Fixed-Pivot matrices for binary breakup and coalescence.
    """
    d_um = np.geomspace(d_min_um, d_max_um, M)
    d_m = d_um * 1e-6
    v_m3 = (np.pi / 6.0) * (d_m ** 3)
    ratio = d_um[1] / d_um[0]
    d_edges_um = np.concatenate([[d_um[0] / np.sqrt(ratio)], d_um * np.sqrt(ratio)])

    # 1. Fixed-Pivot Breakup Transfer Matrix W_break[k, m]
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

    # 2. Fixed-Pivot Coalescence Incidence Matrix C_inc[k, pair_idx]
    pair_i, pair_j, sym_fac, d_eq_pair, geom_coll = [], [], [], [], []
    C_cols = []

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
        "M": M,
        "d_um": d_um,
        "d_m": d_m,
        "v_m3": v_m3,
        "d_edges_um": d_edges_um,
        "W_break": W_break,
        "C_inc": np.column_stack(C_cols) if C_cols else np.zeros((M, 0)),
        "pair_i": np.array(pair_i, dtype=int),
        "pair_j": np.array(pair_j, dtype=int),
        "sym_fac": np.array(sym_fac),
        "d_eq4": np.array(d_eq_pair) ** 4,
        "geom_coll": np.array(geom_coll),
    }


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
    log_d = np.log10(d_edges_um)
    dv10, dv50, dv90 = 10.0 ** np.interp([0.10, 0.50, 0.90], cdf, log_d)
    d32 = w_sum / float(np.sum(w / d_um))
    span = (dv90 - dv10) / max(dv50, 1e-9)
    return {"Dv10": float(dv10), "Dv50": float(dv50), "Dv90": float(dv90), "Span": float(span), "d32": float(d32)}


@st.cache_data(show_spinner=False)
def run_cached_pbe(
    p_dict: dict,
    t_dae: np.ndarray,
    y_dae: np.ndarray,
    dv50_init_um: float,
    gsd_init: float,
    M_bins: int,
    C_b1: float,
    C_b2: float,
    C_c1: float,
    C_c2: float,
):
    p = VisiMixExtendedParams(**p_dict)
    V, A_jacket, H_liq = compute_geometry(p)
    w_vol = V / p.V_total
    grid = build_pbe_grid(d_min_um=0.5, d_max_um=max(250.0, dv50_init_um * 3.5), M=M_bins)
    M = grid["M"]

    n_knots = min(25, len(t_dae))
    knot_idx = np.linspace(0, len(t_dae) - 1, n_knots, dtype=int)
    t_knots = t_dae[knot_idx]
    Q_knots = np.zeros((n_knots, 6, 6))
    eps_knots = np.zeros((n_knots, 6))
    mu_knots = np.zeros((n_knots, 6))
    gamma_knots = np.zeros((n_knots, 6))

    N_mag = p.N_mag_rpm / 60.0
    N_rs = p.N_rs_rpm / 60.0
    for idx_k, k in enumerate(knot_idx):
        alg = solve_algebraic_state(y_dae[0:6, k], y_dae[6, k], p, V, A_jacket, H_liq)
        Q_knots[idx_k] = alg["Q"]
        eps_knots[idx_k] = alg["eps"]
        mu_knots[idx_k] = alg["mu"]
        nu_k = alg["mu"] / p.rho
        gam = np.sqrt(np.maximum(alg["eps"], 1e-9) / np.maximum(nu_k, 1e-7))
        gam[0] = (np.pi * N_rs * p.D_rs) / p.delta_gap if N_rs > 0 else 0.0
        gam[1] = p.k_s_mag * N_mag if N_mag > 0 else 0.0
        gamma_knots[idx_k] = gam

    d_m = grid["d_m"]
    v_m3 = grid["v_m3"]
    W_break = grid["W_break"]
    C_inc = grid["C_inc"]
    pi, pj = grid["pair_i"], grid["pair_j"]
    sym_fac = grid["sym_fac"]
    d_eq4 = grid["d_eq4"]
    geom_coll = grid["geom_coll"]
    tau_surf = 4.0 * p.sigma_int / d_m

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

        death_b = g_rate * phi
        birth_b = death_b @ W_break.T
        dphi_break = birth_b - death_b

        if len(pi) > 0 and C_c1 > 0.0:
            N_num = phi / v_m3[None, :]
            omega = (C_c1 * (eps_col ** (1.0 / 3.0)) / (1.0 + phi_tot_z)) * geom_coll[None, :]
            eff_arg = (
                C_c2 * (mu[:, None] * p.rho * eps_col)
                / (max(p.sigma_int, 1e-6) ** 2 * ((1.0 + phi_tot_z) ** 3))
            ) * d_eq4[None, :]
            lam = np.exp(-np.minimum(eff_arg, 60.0))
            r_pairs = sym_fac[None, :] * omega * lam * N_num[:, pi] * N_num[:, pj]
            dphi_coal = r_pairs @ C_inc.T
        else:
            dphi_coal = 0.0

        return (dphi_trans + dphi_break + dphi_coal).ravel()

    phi_init_1d = initial_lognormal_psd(grid["d_edges_um"], dv50_init_um, gsd_init, p.phi_disp)
    y0 = np.tile(phi_init_1d, (6, 1)).ravel()
    t_eval = np.linspace(0.0, float(t_dae[-1]), 100)

    sol = solve_ivp(
        pbe_rhs, (0.0, float(t_dae[-1])), y0, method="BDF", t_eval=t_eval,
        rtol=1e-4, atol=1e-7,
    )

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

    phi_end = phi_traj[-1]
    _, eps_f, mu_f, gamma_f = interp_fields(float(sol.t[-1]))
    eps_col = np.maximum(eps_f[:, None], 1e-9)
    phi_tot_z = np.sum(phi_end, axis=1, keepdims=True)
    tau_turb = p.rho * ((eps_col * d_m[None, :]) ** (2.0 / 3.0))
    tau_shear = (mu_f * gamma_f)[:, None]
    tau_visc_d = p.mu_disp * np.sqrt(tau_turb / p.rho) / d_m[None, :]
    stress_ratio = (tau_surf[None, :] + 0.25 * tau_visc_d) / np.maximum(tau_turb + tau_shear, 1e-9)
    freq_scale = (eps_col ** (1.0 / 3.0)) / (d_m[None, :] ** (2.0 / 3.0)) + 0.05 * gamma_f[:, None]
    g_end = (C_b1 / (1.0 + phi_tot_z)) * freq_scale * np.exp(-np.minimum(C_b2 * stress_ratio, 60.0))
    g_end[:, 0] = 0.0
    break_flux_z = np.sum(g_end * phi_end, axis=1) / max(p.phi_disp, 1e-9)

    if len(pi) > 0 and C_c1 > 0.0:
        N_end = phi_end / v_m3[None, :]
        omega_e = (C_c1 * (eps_col ** (1.0 / 3.0)) / (1.0 + phi_tot_z)) * geom_coll[None, :]
        eff_e = (C_c2 * (mu_f[:, None] * p.rho * eps_col) / (max(p.sigma_int, 1e-6) ** 2 * ((1.0 + phi_tot_z) ** 3))) * d_eq4[None, :]
        r_end = sym_fac[None, :] * omega_e * np.exp(-np.minimum(eff_e, 60.0)) * N_end[:, pi] * N_end[:, pj]
        coal_flux_z = np.sum(r_end * (v_m3[pi] + v_m3[pj])[None, :], axis=1) / max(p.phi_disp, 1e-9)
    else:
        coal_flux_z = np.zeros(6)

    vol_err_pct = abs(float(np.sum(phi_bulk[-1])) - p.phi_disp) / max(p.phi_disp, 1e-9) * 100.0

    return {
        "t": sol.t,
        "d_um": grid["d_um"],
        "d_edges_um": grid["d_edges_um"],
        "phi_bulk": phi_bulk,
        "Dv10": dv10_t,
        "Dv50": dv50_t,
        "Dv90": dv90_t,
        "d32": d32_t,
        "Dv50_zones": dv50_zones_t,
        "final_stats": compute_psd_stats(grid["d_um"], grid["d_edges_um"], phi_bulk[-1]),
        "break_flux_z": break_flux_z,
        "coal_flux_z": coal_flux_z,
        "vol_err_pct": vol_err_pct,
    }


def fmt_blend(val: float, t_end: float) -> str:
    return f"{val:.2f} s" if not np.isnan(val) else f"> {t_end:.0f} s"


def format_text_report(p: VisiMixExtendedParams, d: dict, t_end: float) -> str:
    lines = [
        "=" * 78,
        "GMP DUAL BOTTOM-MOUNT MIXER - VISIMIX-EQUIVALENT ENGINEERING REPORT",
        "=" * 78,
        f"Vessel: {p.V_total*1000:.1f} L | T = {p.T_tank:.2f} m | H = {d['H_liq']:.2f} m | Baffles = {p.n_baffles}",
        f"Speeds: Magnetic = {p.N_mag_rpm:.0f} RPM | Rotor-Stator = {p.N_rs_rpm:.0f} RPM",
        "",
        "[1] MECHANICAL & DIMENSIONLESS",
        f"  Total Power: {d['P_tot_W']:.1f} W ({d['P_per_V_kW_m3']:.2f} kW/m3 | {d['P_per_m_W_kg']:.2f} W/kg)",
        f"  Mag Mixer  : {d['P_mag_W']:.1f} W | Torque {d['M_mag_Nm']:.2f} N-m | Tip {d['v_tip_mag']:.2f} m/s | Re {d['Re_mag']:.0f} ({d['regime_mag']})",
        f"  Rotor-Stat : {d['P_rs_W']:.1f} W | Torque {d['M_rs_Nm']:.2f} N-m | Tip {d['v_tip_rs']:.2f} m/s | Re {d['Re_rs']:.0f} ({d['regime_rs']})",
        f"  Fr_mag = {d['Fr_mag']:.3f} | We_rs = {d['We_rs']:.1f}",
        "",
        "[2] VELOCITIES & CIRCULATION",
        f"  Discharge Jets (Mag / R-S)  : {d['v_jet_mag']:.2f} / {d['v_jet_rs']:.2f} m/s",
        f"  Axial (Up / Down)           : {d['v_ax_up']:.3f} / {d['v_ax_down']:.3f} m/s",
        f"  Radial (Low) / Bottom Sweep : {d['v_rad_low']:.3f} / {d['v_bottom']:.3f} m/s",
        f"  Swirl / Wall / Surface      : {d['v_theta']:.3f} / {d['v_wall']:.3f} / {d['v_surf']:.3f} m/s",
        f"  Bulk Circ / R-S Turnover    : {d['t_circ_bulk_s']:.2f} s / {d['t_turnover_rs_s']:.1f} s/pass",
        "",
        "[3] TURBULENCE, SHEAR & MIXING",
        f"  Mixing Type     : {d['mixing_type']}",
        f"  Blend Times     : t_95 = {fmt_blend(d['t_95_s'], t_end)} | t_99 = {fmt_blend(d['t_99_s'], t_end)}",
        f"  Micromixing tauE: Gap = {d['tau_E_gap_ms']:.3f} ms | Bulk = {d['tau_E_bulk_ms']:.1f} ms",
        f"  Dissipation eps : Max = {d['eps_max']:.1f} W/kg | Avg = {d['eps_avg']:.2f} W/kg ({d['eps_ratio']:.0f}x)",
        f"  Kolmogorov eta  : Min = {d['eta_min_um']:.2f} um | Avg = {d['eta_avg_um']:.1f} um",
        f"  Shear Rate      : Max = {d['gamma_max']:.0f} s-1 | Avg = {d['gamma_avg']:.1f} s-1 | Wall = {d['gamma_wall']:.1f} s-1",
        f"  Shear Stress    : Max = {d['tau_max']:.1f} Pa | Avg = {d['tau_avg']:.2f} Pa | Wall = {d['tau_wall']:.2f} Pa",
        f"  Dead Zones      : {d['dead_zone_pct']:.1f}% (Stagnant: {d['stagnant_zones'] or 'None'} | H_c/H = {d['H_c_ratio']:.2f})",
        f"  Vortex / Air    : H_v = {d['H_v_mm']:.1f} mm | {d['air_entrainment']}",
        "",
        "[4] HEAT TRANSFER & THERMODYNAMICS",
        f"  U_avg / h_in    : {d['U_avg']:.1f} / {d['h_in_avg']:.1f} W/(m2-K) | Nu = {d['Nu_avg']:.1f} | Pr = {d['Pr_avg']:.1f}",
        f"  Jacket Cooling  : {d['Q_jacket_W']:.1f} W | Net Heat Load: {d['net_heat_W']:+.1f} W",
        f"  Shear-Gap Spike : +{d['dT_pass_rs_C']:.2f} C (T_gap = {d['T_gap_C']:.2f} C vs T_bulk = {d['T_bulk_C']:.2f} C)",
        f"  Cavitation / 2L : Margin = {d['cavitation_margin_kPa']:.1f} kPa | S_gen = {d['S_gen_W_K']:.4f} W/K",
        "",
        "[5] MULTIPHASE (EMULSION & SUSPENSION)",
        f"  Emulsion Breakup: {d['breakup_regime']}",
        f"  Droplet Size    : d_max = {d['d_max_um']:.2f} um | Sauter d_32 = {d['d_32_um']:.2f} um | a = {d['interfacial_area']:.0f} m2/m3",
        f"  Solid Suspension: N_js = {d['N_js_rpm']:.0f} RPM | N/N_js = {d['N_over_Njs']:.2f}x ({d['susp_quality']})",
        f"  Settling / Mass : v_t = {d['v_settling_mm_s']:.2f} mm/s | k_sl = {d['k_sl_mm_s']:.3f} mm/s (Sh = {d['Sh_sl']:.1f})",
        "=" * 78,
    ]
    return "\n".join(lines)


# ==============================================================================
# 7. STREAMLIT USER INTERFACE
# ==============================================================================
st.set_page_config(
    page_title="GMP Dual Bottom-Mount Mixer DAE, VisiMix & PBE Simulator",
    layout="wide",
)

st.title("GMP Dual Bottom-Mount Mixer: 6-Compartment Thermo-Fluid DAE & PBE")
st.caption("Coupled Hydrodynamics, Herschel-Bulkley-Arrhenius Rheology, Jacket Heat Transfer, Live 2D SVG Vessel Schematic, VisiMix Diagnostics, Multi-Scale Pareto Optimizer & Fixed-Pivot PBE")

# --- Sidebar Parameter Controls ---
with st.sidebar:
    st.header("Process & Equipment Inputs")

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

    with st.expander("5. Multiphase (Emulsion & Solids)"):
        sigma_mN = st.slider("Interfacial Tension σ [mN/m]", 1.0, 60.0, 15.0, step=1.0)
        phi_disp = st.slider("Dispersed Phase Fraction φ [-]", 0.01, 0.40, 0.10, step=0.01)
        mu_disp_cP = st.slider("Dispersed Viscosity [cP]", 1.0, 200.0, 30.0, step=5.0)
        rho_solid = st.number_input("API Solid Density [kg/m³]", 900.0, 2500.0, 1350.0, step=25.0)
        d_part_um = st.slider("Mean Particle Size [μm]", 10.0, 500.0, 100.0, step=10.0)
        w_solid_pct = st.slider("Solid Loading [wt%]", 0.0, 30.0, 5.0, step=1.0)

params = VisiMixExtendedParams(
    V_total=V_L / 1000.0,
    T_tank=T_tank,
    P_headspace=P_head_bar * 1e5,
    n_baffles=n_baffles,
    off_center_ratio=off_center,
    D_mag=D_mag,
    N_mag_rpm=float(N_mag_rpm),
    D_rs=D_rs,
    delta_gap=delta_gap_mm / 1000.0,
    h_stator=h_stator,
    N_rs_rpm=float(N_rs_rpm),
    rho=rho,
    cp=cp,
    tau_y_ref=tau_y,
    K_ref=K_ref,
    n_flow=n_flow,
    E_a=E_a_kJ * 1000.0,
    T_init=T_init_C + 273.15,
    T_j_in=T_j_in_C + 273.15,
    m_dot_j=m_dot_j,
    h_jacket=h_jacket,
    t_wall=t_wall_mm / 1000.0,
    sigma_int=sigma_mN / 1000.0,
    phi_disp=phi_disp,
    mu_disp=mu_disp_cP / 1000.0,
    rho_solid=rho_solid,
    d_particle=d_part_um * 1e-6,
    w_solid_frac=w_solid_pct / 100.0,
)

with st.spinner("Solving coupled 6-compartment thermo-fluid DAE..."):
    t_arr, y_arr, mu_hist, s_gen_hist, cav_hist, diag = run_cached_dae(
        dataclasses.asdict(params), float(t_end_s)
    )

# Top KPI Summary Bar
c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("95% Blend Time (t₉₅)", fmt_blend(diag["t_95_s"], float(t_end_s)))
c2.metric("Shear-Gap Spike (ΔT)", f"+{diag['dT_pass_rs_C']:.2f} °C")
c3.metric("Kolmogorov Scale (η₀)", f"{diag['eta_min_um']:.2f} μm")
c4.metric(
    "Dead Zone Volume",
    f"{diag['dead_zone_pct']:.1f}%",
    delta="Safe" if diag["dead_zone_pct"] < 5 else "Stagnant",
    delta_color="normal" if diag["dead_zone_pct"] < 5 else "inverse",
)
c5.metric(
    "Cavitation Margin",
    f"{diag['cavitation_margin_kPa']:.1f} kPa",
    delta="Safe" if diag["cavitation_margin_kPa"] > 15 else "Cavitation Risk",
    delta_color="normal" if diag["cavitation_margin_kPa"] > 15 else "inverse",
)
c6.metric("Steady-State d₃₂", f"{diag['d_32_um']:.2f} μm")

# Main 4 Tabs
tab1, tab2, tab3, tab4 = st.tabs([
    "1. Live 2D SVG & 6-Zone DAE",
    "2. VisiMix-Style Engineering Report",
    "3. Multi-Scale Sweep (20 L → 200 L → 1000 L)",
    "4. Particle / Droplet Size PBE (Dv10 / Dv50 / Dv90)",
])

# ==============================================================================
# TAB 1: LIVE 2D SVG CROSS-SECTION + TRANSIENT 6-ZONE DAE PLOTS
# ==============================================================================
with tab1:
    zone_labels = ["Z0: Shear Gap", "Z1: Mag Impeller", "Z2: Lower Core",
                   "Z3: Lower Wall", "Z4: Upper Core", "Z5: Upper Wall"]

    st.subheader("Live 2D GMP Vessel Cross-Section")
    t_idx = st.slider(
        "Scrub Simulation Time Step",
        min_value=0,
        max_value=len(t_arr) - 1,
        value=len(t_arr) - 1,
        format="Step %d",
        help="Slide to inspect temperature evolution across the 6 compartments from t = 0 to end of batch.",
    )
    t_cur = float(t_arr[t_idx])
    T_zones_cur_C = y_arr[0:6, t_idx] - 273.15
    T_j_cur_C = float(y_arr[6, t_idx] - 273.15)

    V_cur, A_jac_cur, H_liq_cur = compute_geometry(params)
    diag_cur = compute_visimix_diagnostics(
        t_arr[: max(t_idx + 1, 2)],
        y_arr[:, : max(t_idx + 1, 2)],
        params, V_cur, A_jac_cur, H_liq_cur,
    )

    svg_html = render_vessel_svg(params, T_zones_cur_C, T_j_cur_C, diag_cur, t_cur)
    components.html(svg_html, height=540, scrolling=False)

    st.subheader("Transient 6-Compartment Trajectories")
    fig, axes = plt.subplots(2, 2, figsize=(13, 8))

    for i in range(6):
        axes[0, 0].plot(t_arr, y_arr[i, :] - 273.15, label=zone_labels[i], lw=2.0 if i == 0 else 1.2)
    axes[0, 0].plot(t_arr, y_arr[6, :] - 273.15, "--k", label="Jacket Out")
    axes[0, 0].axvline(t_cur, color="#64748b", ls=":", lw=1.2)
    axes[0, 0].set_title("Zonal Thermal Profiles (Viscous Heating vs Jacket Cooling)")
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
    axes[0, 1].set_ylabel("Normalized Conc. C / C_eq [-]")
    axes[0, 1].legend(fontsize=8)
    axes[0, 1].grid(True, alpha=0.3)

    axes[1, 0].semilogy(t_arr, mu_hist[:, 0], label="Z0: Shear Gap", lw=1.8)
    axes[1, 0].semilogy(t_arr, mu_hist[:, 2], label="Z2: Lower Core")
    axes[1, 0].semilogy(t_arr, mu_hist[:, 5], label="Z5: Upper Wall")
    axes[1, 0].set_title("Apparent Viscosity Across Zones (Shear + Thermal Thinning)")
    axes[1, 0].set_xlabel("Time [s]")
    axes[1, 0].set_ylabel("Apparent Viscosity [cP]")
    axes[1, 0].legend(fontsize=8)
    axes[1, 0].grid(True, alpha=0.3)

    ax4 = axes[1, 1]
    ax4_r = ax4.twinx()
    l1 = ax4.plot(t_arr, s_gen_hist, color="tab:red", label="Entropy Gen Rate [W/K]")
    l2 = ax4_r.plot(t_arr, cav_hist, color="tab:blue", ls="--", label="Cavitation Margin [kPa]")
    ax4_r.axhline(15.0, color="tab:blue", ls=":", alpha=0.5)
    ax4.set_title("Thermodynamic Feasibility (2nd Law & Cavitation)")
    ax4.set_xlabel("Time [s]")
    ax4.set_ylabel("Entropy Gen [W/K]", color="tab:red")
    ax4_r.set_ylabel("Cavitation Margin [kPa]", color="tab:blue")
    lines = l1 + l2
    ax4.legend(lines, [l.get_label() for l in lines], fontsize=8, loc="best")
    ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.subheader(f"Zonal Hydrodynamic & Rheological Breakdown (t = {t_cur:.0f} s)")
    zonal_df = pd.DataFrame({
        "Zone": zone_labels,
        "Volume [L]": np.round(diag_cur["V_zones"] * 1000.0, 2),
        "Velocity [m/s]": np.round(diag_cur["v_zones"], 3),
        "Dissipation ε [W/kg]": np.round(diag_cur["eps_zones"], 2),
        "Shear Rate [1/s]": np.round(diag_cur["gamma_zones"], 1),
        "Shear Stress [Pa]": np.round(diag_cur["tau_zones"], 2),
        "Viscosity [cP]": np.round(diag_cur["mu_zones_cP"], 2),
        "Temp [°C]": np.round(T_zones_cur_C, 2),
    })
    st.dataframe(zonal_df, use_container_width=True, hide_index=True)

# ==============================================================================
# TAB 2: VISIMIX-STYLE ENGINEERING REPORT
# ==============================================================================
with tab2:
    st.subheader("Process Diagnostics & Risk Flags")
    f1, f2, f3, f4 = st.columns(4)
    f1.info(f"**Mixing Type:** {diag['mixing_type']}")
    if "HIGH" in diag["air_entrainment"]:
        f2.error(f"**Vortex / Air:** {diag['air_entrainment']} (Hv = {diag['H_v_mm']:.0f} mm)")
    elif "MODERATE" in diag["air_entrainment"]:
        f2.warning(f"**Vortex / Air:** {diag['air_entrainment']} (Hv = {diag['H_v_mm']:.0f} mm)")
    else:
        f2.success(f"**Vortex / Air:** {diag['air_entrainment']} (Hv = {diag['H_v_mm']:.0f} mm)")

    if diag["N_over_Njs"] < 1.0:
        f3.warning(f"**Solids:** {diag['susp_quality']} (N/Njs = {diag['N_over_Njs']:.2f}x)")
    else:
        f3.success(f"**Solids:** {diag['susp_quality']} (N/Njs = {diag['N_over_Njs']:.2f}x)")

    if diag["S_gen_W_K"] > 0 and diag["cavitation_margin_kPa"] > 15.0:
        f4.success(f"**Thermo / 2nd Law:** Feasible (S_gen = {diag['S_gen_W_K']:.3f} W/K)")
    else:
        f4.error(f"**Thermo Alert:** Cav Margin = {diag['cavitation_margin_kPa']:.1f} kPa")

    col_left, col_right = st.columns(2)
    with col_left:
        st.markdown("#### Mechanical, Velocities & Turbulence")
        mech_df = pd.DataFrame([
            ("Total Shaft Power / P/V", f"{diag['P_tot_W']:.1f} W  ({diag['P_per_V_kW_m3']:.2f} kW/m³)"),
            ("Magnetic Mixer (P / M / v_tip)", f"{diag['P_mag_W']:.1f} W | {diag['M_mag_Nm']:.2f} N·m | {diag['v_tip_mag']:.2f} m/s"),
            ("Rotor-Stator (P / M / v_tip)", f"{diag['P_rs_W']:.1f} W | {diag['M_rs_Nm']:.2f} N·m | {diag['v_tip_rs']:.2f} m/s"),
            ("Reynolds (Mag / R-S)", f"{diag['Re_mag']:.0f} ({diag['regime_mag']}) / {diag['Re_rs']:.0f} ({diag['regime_rs']})"),
            ("Froude (Fr) / Weber (We)", f"{diag['Fr_mag']:.3f} / {diag['We_rs']:.1f}"),
            ("Discharge Jets (Mag / R-S)", f"{diag['v_jet_mag']:.2f} m/s / {diag['v_jet_rs']:.2f} m/s"),
            ("Axial Vel (Up / Down)", f"{diag['v_ax_up']:.3f} m/s / {diag['v_ax_down']:.3f} m/s"),
            ("Swirl / Wall / Surface Vel", f"{diag['v_theta']:.3f} / {diag['v_wall']:.3f} / {diag['v_surf']:.3f} m/s"),
            ("Bulk Circ / R-S Turnover", f"{diag['t_circ_bulk_s']:.2f} s / {diag['t_turnover_rs_s']:.1f} s/pass"),
            ("Dissipation ε (Max / Avg)", f"{diag['eps_max']:.1f} / {diag['eps_avg']:.2f} W/kg ({diag['eps_ratio']:.0f}×)"),
            ("Shear Rate (Max / Avg / Wall)", f"{diag['gamma_max']:.0f} / {diag['gamma_avg']:.1f} / {diag['gamma_wall']:.1f} s⁻¹"),
            ("Shear Stress (Max / Avg / Wall)", f"{diag['tau_max']:.1f} / {diag['tau_avg']:.2f} / {diag['tau_wall']:.2f} Pa"),
        ], columns=["Parameter", "Value"])
        st.dataframe(mech_df, use_container_width=True, hide_index=True)

    with col_right:
        st.markdown("#### Mixing, Heat Transfer & Multiphase")
        thermo_df = pd.DataFrame([
            ("Blend Times (t₉₅ / t₉₉)", f"{fmt_blend(diag['t_95_s'], float(t_end_s))} / {fmt_blend(diag['t_99_s'], float(t_end_s))}"),
            ("Micromixing τ_E (Gap / Bulk)", f"{diag['tau_E_gap_ms']:.3f} ms / {diag['tau_E_bulk_ms']:.1f} ms"),
            ("Kolmogorov η (Min / Avg)", f"{diag['eta_min_um']:.2f} μm / {diag['eta_avg_um']:.1f} μm"),
            ("Cavern Height Ratio (H_c / H)", f"{diag['H_c_ratio']:.2f} (α_cav = {diag['alpha_cav']:.2f})"),
            ("Overall U / Internal Film h_in", f"{diag['U_avg']:.1f} / {diag['h_in_avg']:.1f} W/(m²·K)"),
            ("Wall Nusselt (Nu) / Prandtl (Pr)", f"{diag['Nu_avg']:.1f} / {diag['Pr_avg']:.1f}"),
            ("Jacket Cooling / Net Heat Load", f"{diag['Q_jacket_W']:.1f} W / {diag['net_heat_W']:+.1f} W"),
            ("Temp (Shear Gap vs Bulk)", f"{diag['T_gap_C']:.2f} °C vs {diag['T_bulk_C']:.2f} °C"),
            ("Emulsion Breakup Regime", diag["breakup_regime"]),
            ("Droplet Size (d_max / d₃₂)", f"{diag['d_max_um']:.2f} μm / {diag['d_32_um']:.2f} μm"),
            ("Interfacial Area Conc. (a)", f"{diag['interfacial_area']:.0f} m²/m³"),
            ("Zwietering N_js / k_sl (Sh)", f"{diag['N_js_rpm']:.0f} RPM / {diag['k_sl_mm_s']:.3f} mm/s (Sh={diag['Sh_sl']:.1f})"),
        ], columns=["Parameter", "Value"])
        st.dataframe(thermo_df, use_container_width=True, hide_index=True)

    report_txt = format_text_report(params, diag, float(t_end_s))
    st.download_button(
        label="Download Full VisiMix-Style Engineering Report (.txt)",
        data=report_txt,
        file_name=f"visimix_dae_report_{int(V_L)}L.txt",
        mime="text/plain",
    )

# ==============================================================================
# TAB 3: MULTI-SCALE SWEEP (20 L -> 200 L -> 1000 L)
# ==============================================================================
with tab3:
    st.subheader("GMP Multi-Scale Pareto Optimizer (20 L Baseline → 200 L & 1000 L)")
    st.write("Uses the current fluid rheology, jacket conditions, and baffle geometry from the sidebar to find optimal `(N_mag, N_rs)` setpoints across scales.")

    sc1, sc2, sc3 = st.columns(3)
    with sc1:
        ref_mag_20 = st.number_input("20 L Ref Mag Speed [RPM]", 100, 1000, 500, step=25)
        ref_rs_20 = st.number_input("20 L Ref R-S Speed [RPM]", 1000, 6000, 4500, step=100)
        grid_n = st.slider("Sweep Grid Resolution (N × N)", 4, 8, 5, step=1)
    with sc2:
        w_t95 = st.slider("Weight: Match t₉₅", 0.0, 5.0, 1.0, step=0.5)
        w_dT = st.slider("Weight: Match Shear-Gap ΔT_pass", 0.0, 5.0, 1.5, step=0.5)
        w_eta = st.slider("Weight: Match Kolmogorov η₀", 0.0, 5.0, 2.0, step=0.5)
    with sc3:
        min_cav = st.number_input("Constraint: Min Cavitation Margin [kPa]", 0.0, 100.0, 15.0, step=5.0)
        min_alpha = st.slider("Constraint: Min Cavern Factor α_cav", 0.1, 1.0, 0.80, step=0.05)
        max_dT_b = st.number_input("Constraint: Max 3-min Bulk ΔT [°C]", 1.0, 20.0, 5.0, step=1.0)

    if st.button("Run Multi-Scale Sweep & Pareto Optimization", type="primary"):
        scales = get_vessel_scales(params, float(ref_mag_20), float(ref_rs_20))
        weights = {"t_95": w_t95, "dT_pass": w_dT, "eta_0": w_eta}
        constraints = {"min_cav_kPa": min_cav, "min_alpha_cav": min_alpha, "max_dT_bulk": max_dT_b}

        prog = st.progress(0.0, text="Evaluating 20 L Reference Baseline...")
        ref_20 = evaluate_setpoint_fast(scales["20L"], ref_mag_20, ref_rs_20)
        targets = {"t_95": ref_20["t_95"], "dT_pass": ref_20["dT_pass"], "eta_0": ref_20["eta_0"]}

        sweep_specs = {
            "200L": (np.linspace(150, 550, grid_n), np.linspace(1500, 4200, grid_n)),
            "1000L": (np.linspace(100, 420, grid_n), np.linspace(1000, 3000, grid_n)),
        }

        results = {"20L": ref_20}
        maps_store = {}

        for idx_s, (name, (m_grid, r_grid)) in enumerate(sweep_specs.items()):
            base_p = 0.05 + idx_s * 0.47
            opt_res, maps = run_scaleup_sweep(
                scales[name], targets, m_grid, r_grid, weights, constraints,
                progress_cb=lambda frac, bp=base_p, nm=name: prog.progress(
                    min(bp + frac * 0.45, 0.99), text=f"Sweeping {nm} Design Space ({int(frac*100)}%)..."
                ),
            )
            results[name] = opt_res
            maps_store[name] = (m_grid, r_grid, maps)

        prog.progress(1.0, text="Multi-Scale Optimization Complete!")

        summary_rows = [
            ("Magnetic Mixer Speed [RPM]", "N_mag_rpm", "{:.0f}"),
            ("Rotor-Stator Speed [RPM]", "N_rs_rpm", "{:.0f}"),
            ("95% Blend Time t₉₅ [s]", "t_95", "{:.2f}"),
            ("Shear-Gap ΔT_pass [°C]", "dT_pass", "+{:.2f}"),
            ("Kolmogorov Scale η₀ [μm]", "eta_0", "{:.2f}"),
            ("Sauter Droplet d₃₂ [μm]", "d_32_um", "{:.2f}"),
            ("Dead Zone Volume [%]", "dead_zone_pct", "{:.1f}"),
            ("Vortex Depth H_v [mm]", "H_v_mm", "{:.1f}"),
            ("Bulk Temp Drift (3 min) [°C]", "dT_bulk", "{:+.2f}"),
            ("Cavitation Margin [kPa]", "cav_margin_kPa", "{:.1f}"),
            ("R-S Turnover Time [s/pass]", "turnover_s", "{:.1f}"),
            ("Total Shaft Power [kW]", "P_total_kW", "{:.2f}"),
        ]
        comp_df = pd.DataFrame([
            {
                "Metric": label,
                "20 L (Ref)": fmt.format(results["20L"][key]),
                "200 L (Opt)": fmt.format(results["200L"][key]),
                "1000 L (Opt)": fmt.format(results["1000L"][key]),
            }
            for label, key, fmt in summary_rows
        ])
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

        fig_s, axes_s = plt.subplots(1, 2, figsize=(13.5, 5.5))
        for ax, name in zip(axes_s, ["200L", "1000L"]):
            m_grid, r_grid, maps = maps_store[name]
            M, R = np.meshgrid(m_grid, r_grid)
            opt = results[name]

            cf = ax.contourf(M, R, np.log10(maps["loss"] + 1e-4), levels=16, cmap="viridis_r", alpha=0.85)
            plt.colorbar(cf, ax=ax, label="log10(Multi-Objective Loss)")

            if maps["t_95"].min() < targets["t_95"] < maps["t_95"].max():
                c_t = ax.contour(M, R, maps["t_95"], levels=[targets["t_95"]], colors="white", linewidths=2.0)
                ax.clabel(c_t, fmt=f"t95={targets['t_95']:.1f}s", fontsize=8)
            if maps["dT_pass"].min() < targets["dT_pass"] < maps["dT_pass"].max():
                c_d = ax.contour(M, R, maps["dT_pass"], levels=[targets["dT_pass"]], colors="orange", linewidths=2.0, linestyles="--")
                ax.clabel(c_d, fmt=f"dT={targets['dT_pass']:.2f}C", fontsize=8)
            if maps["eta_0"].min() < targets["eta_0"] < maps["eta_0"].max():
                c_e = ax.contour(M, R, maps["eta_0"], levels=[targets["eta_0"]], colors="cyan", linewidths=2.0, linestyles=":")
                ax.clabel(c_e, fmt=f"eta={targets['eta_0']:.1f}um", fontsize=8)

            if np.any(maps["feasible"] < 0.5):
                ax.contourf(M, R, maps["feasible"], levels=[-0.1, 0.5], colors="none", hatches=["///"], alpha=0.0)
                ax.contour(M, R, maps["feasible"], levels=[0.5], colors="red", linewidths=1.5)

            ax.scatter(
                [opt["N_mag_rpm"]], [opt["N_rs_rpm"]],
                color="red", edgecolor="white", s=160, marker="*", zorder=10,
                label=f"Optimal: {opt['N_mag_rpm']:.0f} / {opt['N_rs_rpm']:.0f} RPM",
            )
            ax.set_title(f"{name} Design Space (Hatched = Constraint Violation)")
            ax.set_xlabel("Magnetic Mixer Speed [RPM]")
            ax.set_ylabel("Rotor-Stator Speed [RPM]")
            ax.legend(loc="lower right", fontsize=8.5)
            ax.grid(True, alpha=0.25)

        plt.tight_layout()
        st.pyplot(fig_s)
        plt.close(fig_s)

# ==============================================================================
# TAB 4: COUPLED 6-COMPARTMENT PARTICLE / DROPLET SIZE PBE (Dv10 / Dv50 / Dv90)
# ==============================================================================
with tab4:
    st.subheader("Transient Particle / Droplet Size Distribution (6-Zone Coupled PBE)")
    st.caption(
        "Fixed-Pivot Population Balance Equation driven by live zonal dissipation ε(t), shear γ̇(t), "
        "viscosity μ(t), and circulation Q(t) from the 6-compartment DAE."
    )

    pbe_c1, pbe_c2, pbe_c3 = st.columns(3)
    with pbe_c1:
        dv50_init = st.slider("Initial Coarse Pre-Emulsion / Feed Dv50 [μm]", 15.0, 200.0, 80.0, step=5.0)
        gsd_init = st.slider("Initial Spread (Geometric Std Dev)", 1.2, 2.5, 1.6, step=0.1)
    with pbe_c2:
        C_b1 = st.number_input("Breakup Rate Const (C_b1)", 0.001, 2.0, 0.04, step=0.01, format="%.3f")
        C_b2 = st.number_input("Breakup Energy Barrier (C_b2)", 0.05, 2.0, 0.35, step=0.05, format="%.2f")
    with pbe_c3:
        C_c1 = st.number_input("Coalescence Collision Const (C_c1)", 0.0, 1.0, 0.02, step=0.005, format="%.3f")
        C_c2 = st.number_input("Film Drainage Barrier (C_c2)", 1e7, 1e11, 2.0e9, format="%.2e")

    with st.spinner("Integrating 6-zone Fixed-Pivot PBE (120 coupled ODEs)..."):
        pbe = run_cached_pbe(
            dataclasses.asdict(params), t_arr, y_arr,
            dv50_init, gsd_init, 20, C_b1, C_b2, C_c1, C_c2,
        )

    fs = pbe["final_stats"]
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Final Dv10", f"{fs['Dv10']:.2f} μm")
    k2.metric("Final Dv50", f"{fs['Dv50']:.2f} μm")
    k3.metric("Final Dv90", f"{fs['Dv90']:.2f} μm")
    k4.metric("PSD Span", f"{fs['Span']:.2f}")
    k5.metric("Sauter Mean d₃₂", f"{fs['d32']:.2f} μm")
    k6.metric("Volume Mass Error", f"{pbe['vol_err_pct']:.4f}%")

    fig_p, ax_p = plt.subplots(2, 2, figsize=(13, 8))

    ax_p[0, 0].plot(pbe["t"], pbe["Dv90"], "--", color="#ef4444", lw=1.6, label="Dv90")
    ax_p[0, 0].plot(pbe["t"], pbe["Dv50"], "-", color="#2563eb", lw=2.2, label="Dv50")
    ax_p[0, 0].plot(pbe["t"], pbe["Dv10"], ":", color="#10b981", lw=1.8, label="Dv10")
    ax_p[0, 0].plot(pbe["t"], pbe["d32"], "-.", color="#7c3aed", lw=1.5, label="Sauter d32")
    ax_p[0, 0].fill_between(pbe["t"], pbe["Dv10"], pbe["Dv90"], color="#93c5fd", alpha=0.22)
    ax_p[0, 0].set_title("Bulk Particle / Droplet Size Reduction Over Batch Time")
    ax_p[0, 0].set_xlabel("Batch Time [s]")
    ax_p[0, 0].set_ylabel("Diameter [μm]")
    ax_p[0, 0].set_yscale("log")
    ax_p[0, 0].legend(fontsize=8.5)
    ax_p[0, 0].grid(True, which="both", alpha=0.25)

    if np.isfinite(diag["t_turnover_rs_s"]) and diag["t_turnover_rs_s"] > 0:
        ax_top = ax_p[0, 0].twiny()
        ax_top.set_xlim(0, pbe["t"][-1] / diag["t_turnover_rs_s"])
        ax_top.set_xlabel("Cumulative Rotor-Stator Passes (t · Q_rs / V) [-]", fontsize=8.5)

    mid_i = len(pbe["t"]) // 3
    d_um = pbe["d_um"]
    for idx_t, lbl, col, ls in [
        (0, "Initial (t = 0 s)", "#94a3b8", "--"),
        (mid_i, f"Mid-Batch (t = {pbe['t'][mid_i]:.0f} s)", "#f59e0b", "-."),
        (-1, f"Final (t = {pbe['t'][-1]:.0f} s)", "#2563eb", "-"),
    ]:
        pdf_pct = (pbe["phi_bulk"][idx_t] / max(np.sum(pbe["phi_bulk"][idx_t]), 1e-12)) * 100.0
        ax_p[0, 1].semilogx(d_um, pdf_pct, ls=ls, color=col, lw=2.0, marker="o", ms=3.5, label=lbl)
    ax_p[0, 1].axvline(fs["Dv50"], color="#2563eb", ls=":", alpha=0.7)
    ax_p[0, 1].set_title("Volume-Weighted Size Distribution (PSD)")
    ax_p[0, 1].set_xlabel("Diameter [μm] (log scale)")
    ax_p[0, 1].set_ylabel("Volume Frequency [% per bin]")
    ax_p[0, 1].legend(fontsize=8.5)
    ax_p[0, 1].grid(True, which="both", alpha=0.25)

    ax_p[1, 0].plot(pbe["t"], pbe["Dv50_zones"][:, 0], color="#dc2626", lw=2.0, label="Z0: Rotor-Stator Gap")
    ax_p[1, 0].plot(pbe["t"], pbe["Dv50_zones"][:, 2], color="#0284c7", lw=1.6, label="Z2: Lower Core")
    ax_p[1, 0].plot(pbe["t"], pbe["Dv50_zones"][:, 5], color="#0f172a", lw=1.6, ls="--", label="Z5: Upper Wall")
    ax_p[1, 0].set_title("Spatial Homogeneity: Zonal Dv50 Lag (Z0 vs Z2 vs Z5)")
    ax_p[1, 0].set_xlabel("Batch Time [s]")
    ax_p[1, 0].set_ylabel("Local Zonal Dv50 [μm]")
    ax_p[1, 0].set_yscale("log")
    ax_p[1, 0].legend(fontsize=8.5)
    ax_p[1, 0].grid(True, which="both", alpha=0.25)

    z_short = ["Z0 Gap", "Z1 Mag", "Z2 LowC", "Z3 LowW", "Z4 UpC", "Z5 UpW"]
    x_pos = np.arange(6)
    ax_p[1, 1].bar(x_pos - 0.18, pbe["break_flux_z"] + 1e-7, width=0.35, color="#ef4444", label="Breakup Rate [1/s]")
    ax_p[1, 1].bar(x_pos + 0.18, pbe["coal_flux_z"] + 1e-7, width=0.35, color="#3b82f6", label="Coalescence Rate [1/s]")
    ax_p[1, 1].set_yscale("log")
    ax_p[1, 1].set_xticks(x_pos)
    ax_p[1, 1].set_xticklabels(z_short)
    ax_p[1, 1].set_title("End-of-Batch Zonal Breakup vs. Coalescence Intensity")
    ax_p[1, 1].set_ylabel("Normalized Volume Turnover Rate [1/s]")
    ax_p[1, 1].legend(fontsize=8.5)
    ax_p[1, 1].grid(True, axis="y", alpha=0.25)

    plt.tight_layout()
    st.pyplot(fig_p)
    plt.close(fig_p)

    pbe_df = pd.DataFrame({
        "Time_s": np.round(pbe["t"], 2),
        "Dv10_um": np.round(pbe["Dv10"], 3),
        "Dv50_um": np.round(pbe["Dv50"], 3),
        "Dv90_um": np.round(pbe["Dv90"], 3),
        "Sauter_d32_um": np.round(pbe["d32"], 3),
        "Z0_Gap_Dv50_um": np.round(pbe["Dv50_zones"][:, 0], 3),
        "Z5_Upper_Dv50_um": np.round(pbe["Dv50_zones"][:, 5], 3),
    })
    st.download_button(
        label="Download Transient Dv10 / Dv50 / Dv90 Trajectory (.csv)",
        data=pbe_df.to_csv(index=False),
        file_name=f"pbe_psd_trajectory_{int(V_L)}L.csv",
        mime="text/csv",
    )
