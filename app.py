import dataclasses
from dataclasses import dataclass, replace
import inspect
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from scipy.integrate import solve_ivp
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


def show_df(df: pd.DataFrame, container=None):
    """Streamlit 1.35 - 1.55+ compatible full-width dataframe renderer (no deprecation warnings)."""
    target = container if container is not None else st
    sig = inspect.signature(st.dataframe).parameters
    if "width" in sig:
        target.dataframe(df, width="stretch", hide_index=True)
    else:
        target.dataframe(df, use_container_width=True, hide_index=True)


# ==============================================================================
# 1. DATA MODEL (ALL INTERNAL UNITS IN SI)
# ==============================================================================
@dataclass(frozen=True)
class VisiMixExtendedParams:
    # --- High-Resolution Network-of-Zones Mesh (N_comp = N_r * N_z + 1) ---
    n_r: int = 8                        # Radial rings (2 to 16)
    n_z: int = 12                       # Axial layers (3 to 24)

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

    # --- Multiphase & DLVO Interparticle Forces ---
    sigma_int: float = 0.015            # Interfacial tension [N/m]
    phi_disp: float = 0.10              # Dispersed phase volume fraction [-]
    mu_disp: float = 0.030              # Dispersed phase viscosity [Pa*s]
    rho_solid: float = 1350.0           # Solid particle density [kg/m^3]
    d_particle: float = 100e-6          # Mean particle diameter [m]
    w_solid_frac: float = 0.05          # Solid mass fraction [-]
    D_AB: float = 6.5e-10               # Solute diffusivity [m^2/s]
    S_zwietering: float = 6.2           # Zwietering geometry constant [-]
    zeta_mV: float = -28.0              # Surface zeta potential [mV]
    hamaker_J: float = 1.2e-20          # Hamaker constant [J]
    ionic_strength_M: float = 0.01      # Background ionic strength [mol/L]


# ==============================================================================
# 2. VECTORIZED HIGH-RESOLUTION (N_r x N_z + 1) MESH & DAE PHYSICS
# ==============================================================================
def vapor_pressure_antoine(T_K: float, p: VisiMixExtendedParams) -> float:
    T_C = float(np.clip(T_K - 273.15, -20.0, 200.0))
    return (10.0 ** (p.ant_A - p.ant_B / (T_C + p.ant_C))) * 133.322368


def apparent_viscosity_vec(gamma_dot: np.ndarray, T_K: np.ndarray, p: VisiMixExtendedParams) -> np.ndarray:
    """Vectorized Herschel-Bulkley-Arrhenius viscosity with Papanastasiou regularization."""
    R_gas = 8.3144626
    g = np.maximum(gamma_dot, 1e-4)
    T_safe = np.maximum(T_K, 250.0)
    arrh = np.exp(np.clip((p.E_a / R_gas) * (1.0 / T_safe - 1.0 / p.T_ref), -20.0, 20.0))
    tau = (p.tau_y_ref * arrh) * (1.0 - np.exp(-p.m_reg * g)) + (p.K_ref * arrh) * (g ** p.n_flow)
    return np.maximum(tau / g, 1e-4)


def power_number(Re: float, C_L: float, Np_turb: float) -> float:
    Re_safe = max(Re, 1e-3)
    return ((C_L / Re_safe) ** 1.5 + Np_turb**1.5) ** (1.0 / 1.5)


def pumping_number(Re: float, Nq_turb: float) -> float:
    Re_safe = max(Re, 1e-3)
    return Nq_turb * (Re_safe / (Re_safe + 45.0))


def fanning_friction(Re_w: float, p: VisiMixExtendedParams) -> float:
    Re_safe = max(Re_w, 1.0)
    if HAS_FLUIDS:
        try:
            return float(fluids_friction_factor(Re=Re_safe, eD=p.wall_roughness_m / max(p.T_tank, 1e-3))) / 4.0
        except Exception:
            pass
    return 16.0 / Re_safe if Re_safe < 2000.0 else 0.079 * (Re_safe ** -0.25)


def build_compartment_mesh(p: VisiMixExtendedParams) -> dict:
    """
    Constructs an axisymmetric (N_r x N_z + 1) Network-of-Zones compartment mesh:
      - Index 0: Rotor-Stator Shear Gap (Z0)
      - Index 1 + i * N_z + j: Cylindrical ring i (0..N_r-1), axial layer j (0..N_z-1)
    Uses CalebBell/fluids ASME torispherical TANK geometry when available.
    """
    Nr, Nz = p.n_r, p.n_z
    N_bulk = Nr * Nz
    N_comp = N_bulk + 1
    R = 0.5 * p.T_tank
    A_cross = np.pi * R**2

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
            h_dish = float(getattr(tank, "sideA_a", 0.25 * p.T_tank))
            A_dish = float(tank.SA_from_h(min(h_dish, H_liq)))
            A_cyl_total = max(SA_tot - A_dish, 0.0)
            if H_liq > 0.0 and SA_tot > 0.0:
                used_fluids = True
        except Exception:
            used_fluids = False

    if not used_fluids:
        H_liq = p.V_total / A_cross
        A_dish = 1.15 * A_cross
        A_cyl_total = np.pi * p.T_tank * H_liq

    r_edges = np.linspace(0.0, R, Nr + 1)
    z_edges = np.linspace(0.0, H_liq, Nz + 1)
    r_mid = 0.5 * (r_edges[:-1] + r_edges[1:])
    z_mid = 0.5 * (z_edges[:-1] + z_edges[1:])
    dr = R / Nr
    dz = H_liq / Nz

    # Exact cylindrical ring volumes scaled to V_total - V0 (V0 safely capped <= 15% of batch)
    V0 = min(max(np.pi * p.D_rs * (p.delta_gap * 4.0) * p.h_stator, 1e-4), 0.15 * p.V_total)
    A_ring = np.pi * (r_edges[1:] ** 2 - r_edges[:-1] ** 2)
    V_bulk_2d = np.outer(A_ring, np.full(Nz, dz))
    V_bulk_2d *= (p.V_total - V0) / np.sum(V_bulk_2d)

    V = np.empty(N_comp)
    V[0] = V0
    V[1:] = V_bulk_2d.ravel()

    # Jacketed wall areas [m^2] (outer ring i=Nr-1 + bottom dish j=0)
    A_jac_2d = np.zeros((Nr, Nz))
    A_jac_2d[-1, :] += A_cyl_total / Nz
    A_jac_2d[:, 0] += A_dish * (A_ring / np.sum(A_ring))
    A_jacket = np.zeros(N_comp)
    A_jacket[1:] = A_jac_2d.ravel()

    RR, ZZ = np.meshgrid(r_mid, z_mid, indexing="ij")
    r_cell = RR.ravel()
    z_cell = ZZ.ravel()

    # Hardware cell indices
    i_mag = int(np.clip(round(max(p.off_center_ratio, 0.15) * 2.0 * (Nr - 1)), 0, Nr - 1))
    idx_mag = 1 + i_mag * Nz + 0
    i_rs_suc = int(np.clip(round(0.35 * (Nr - 1)), 0, max(Nr - 2, 0)))
    i_rs_jet = int(np.clip(round(0.75 * (Nr - 1)), min(i_rs_suc + 1, Nr - 1), Nr - 1))
    idx_rs_suc = 1 + i_rs_suc * Nz + 0
    idx_rs_jet = 1 + i_rs_jet * Nz + 0
    idx_top_wall = 1 + (Nr - 1) * Nz + (Nz - 1)

    # Spatial energy dissipation weights (normalized so sum == 1.0)
    r_mag_pos, z_mag_pos = r_mid[i_mag], z_mid[0]
    r_rs_pos, z_rs_pos = r_mid[i_rs_jet], z_mid[0]
    w_mag_raw = np.exp(-np.sqrt(((r_cell - r_mag_pos) / (0.45 * R)) ** 2 + ((z_cell - z_mag_pos) / (0.38 * H_liq)) ** 2))
    w_rs_raw = np.exp(-np.sqrt(((r_cell - r_rs_pos) / (0.30 * R)) ** 2 + ((z_cell - z_rs_pos) / (0.25 * H_liq)) ** 2))
    w_mag_eps = w_mag_raw / np.sum(w_mag_raw)
    w_rs_eps = w_rs_raw / np.sum(w_rs_raw)

    # Neighbor face arrays for vectorized assembly
    ii_ax, jj_ax = np.meshgrid(np.arange(Nr), np.arange(Nz - 1), indexing="ij")
    ax_a = (1 + ii_ax * Nz + jj_ax).ravel()
    ax_b = (1 + ii_ax * Nz + (jj_ax + 1)).ravel()
    A_ax_face = np.repeat(A_ring, Nz - 1)
    z_ax_norm = np.tile(z_edges[1:-1] / H_liq, Nr)

    ii_rad, jj_rad = np.meshgrid(np.arange(Nr - 1), np.arange(Nz), indexing="ij")
    rad_a = (1 + ii_rad * Nz + jj_rad).ravel()
    rad_b = (1 + (ii_rad + 1) * Nz + jj_rad).ravel()
    A_rad_face = np.repeat(2.0 * np.pi * r_edges[1:-1] * dz, Nz)

    # Rotor-Stator closed divergence-free return loop
    rs_loop_src = [idx_rs_suc, 0]
    rs_loop_dst = [0, idx_rs_jet]
    if i_rs_jet > i_rs_suc and Nz >= 2:
        rs_loop_src.append(1 + i_rs_jet * Nz + 0)
        rs_loop_dst.append(1 + i_rs_jet * Nz + 1)
        for i_step in range(i_rs_jet, i_rs_suc, -1):
            rs_loop_src.append(1 + i_step * Nz + 1)
            rs_loop_dst.append(1 + (i_step - 1) * Nz + 1)
        rs_loop_src.append(1 + i_rs_suc * Nz + 1)
        rs_loop_dst.append(1 + i_rs_suc * Nz + 0)
    elif i_rs_jet > i_rs_suc:
        for i_step in range(i_rs_jet, i_rs_suc, -1):
            rs_loop_src.append(1 + i_step * Nz + 0)
            rs_loop_dst.append(1 + (i_step - 1) * Nz + 0)
    else:
        rs_loop_src.append(idx_rs_jet)
        rs_loop_dst.append(idx_rs_suc)

    # Exact sparse Jacobian structure for BDF acceleration
    n_state = 2 * N_comp + 1
    S = lil_matrix((n_state, n_state), dtype=np.int8)
    nbrs = [set([k, 0, idx_mag]) for k in range(N_comp)]
    for a, b in zip(ax_a, ax_b):
        nbrs[a].add(b); nbrs[b].add(a)
    for a, b in zip(rad_a, rad_b):
        nbrs[a].add(b); nbrs[b].add(a)
    for a, b in zip(rs_loop_src, rs_loop_dst):
        nbrs[a].add(b); nbrs[b].add(a)

    for k in range(N_comp):
        for nb in nbrs[k]:
            S[k, nb] = 1
            S[N_comp + 1 + k, N_comp + 1 + nb] = 1
            S[N_comp + 1 + k, nb] = 1
        if A_jacket[k] > 0:
            S[k, N_comp] = 1
            S[N_comp, k] = 1
    S[N_comp, N_comp] = 1
    S[N_comp, 0] = 1
    S[N_comp, idx_mag] = 1

    # Vertex normalized coords for Stokes streamfunction
    RV, ZV = np.meshgrid(r_edges / R, z_edges / H_liq, indexing="ij")
    sin_r2 = np.sin(np.pi * (RV**2))
    sin_z = np.sin(np.pi * ZV)

    # 6 macro-zone mapping for PBE coarse-graining
    macro_map = np.zeros(N_comp, dtype=int)
    macro_map[0] = 0
    for i in range(Nr):
        for j in range(Nz):
            k = 1 + i * Nz + j
            if k == idx_mag:
                macro_map[k] = 1
            elif j < Nz // 2:
                macro_map[k] = 2 if i < max(Nr // 2, 1) else 3
            else:
                macro_map[k] = 4 if i < max(Nr // 2, 1) else 5

    return {
        "Nr": Nr, "Nz": Nz, "N_comp": N_comp, "R": R, "H_liq": H_liq,
        "dr": dr, "dz": dz, "r_edges": r_edges, "z_edges": z_edges,
        "r_mid": r_mid, "z_mid": z_mid, "r_cell": r_cell, "z_cell": z_cell,
        "V": V, "A_jacket": A_jacket, "A_dish": A_dish, "A_cyl_total": A_cyl_total,
        "idx_mag": idx_mag, "idx_rs_suc": idx_rs_suc, "idx_rs_jet": idx_rs_jet,
        "idx_top_wall": idx_top_wall, "w_mag_eps": w_mag_eps, "w_rs_eps": w_rs_eps,
        "ax_a": ax_a, "ax_b": ax_b, "A_ax_face": A_ax_face, "z_ax_norm": z_ax_norm,
        "rad_a": rad_a, "rad_b": rad_b, "A_rad_face": A_rad_face,
        "rs_loop_src": np.array(rs_loop_src, dtype=int),
        "rs_loop_dst": np.array(rs_loop_dst, dtype=int),
        "ZV": ZV, "sin_r2": sin_r2, "sin_z": sin_z,
        "jac_sparsity": S.tocsc(), "macro_map": macro_map,
        "used_fluids": used_fluids,
    }


def solve_algebraic_state(T_zones: np.ndarray, T_j: float, p: VisiMixExtendedParams, m: dict) -> dict:
    """
    Fully vectorized Index-1 DAE algebraic closure for arbitrary N_r x N_z + 1 compartments.
    Guarantees machine-precision mass conservation via discrete Stokes streamfunction psi(r, z).
    """
    N_comp = m["N_comp"]
    V, A_jacket, H_liq = m["V"], m["A_jacket"], m["H_liq"]
    idx_mag = m["idx_mag"]

    N_mag = p.N_mag_rpm / 60.0
    N_rs = p.N_rs_rpm / 60.0
    gamma_rs = (np.pi * N_rs * p.D_rs) / p.delta_gap if N_rs > 0 else 1e-2
    gamma_mag = p.k_s_mag * N_mag if N_mag > 0 else 1e-2

    mu = apparent_viscosity_vec(np.full(N_comp, 100.0), T_zones, p)

    for _ in range(6):
        mu[0] = float(apparent_viscosity_vec(np.array([gamma_rs]), np.array([T_zones[0]]), p)[0])
        Re_rs = p.rho * N_rs * (p.D_rs**2) / mu[0] if N_rs > 0 else 0.0
        Np_rs = power_number(Re_rs, p.C_L_rs, p.Np_rs_turb) if N_rs > 0 else 0.0
        Nq_rs = pumping_number(Re_rs, p.Nq_rs_turb) if N_rs > 0 else 0.0
        P_rs = Np_rs * p.rho * (N_rs**3) * (p.D_rs**5)
        Q_rs = Nq_rs * N_rs * (p.D_rs**3)

        mu[idx_mag] = float(apparent_viscosity_vec(np.array([gamma_mag]), np.array([T_zones[idx_mag]]), p)[0])
        Re_mag = p.rho * N_mag * (p.D_mag**2) / mu[idx_mag] if N_mag > 0 else 0.0
        Np_mag = power_number(Re_mag, p.C_L_mag, p.Np_mag_turb) if N_mag > 0 else 0.0
        Nq_mag = pumping_number(Re_mag, p.Nq_mag_turb) if N_mag > 0 else 0.0
        P_mag = Np_mag * p.rho * (N_mag**3) * (p.D_mag**5)
        Q_mag = Nq_mag * N_mag * (p.D_mag**3)

        P_zone = np.empty(N_comp)
        P_zone[0] = p.phi_rs_gap * P_rs
        P_zone[1:] = P_mag * m["w_mag_eps"] + (1.0 - p.phi_rs_gap) * P_rs * m["w_rs_eps"]
        eps = P_zone / (p.rho * V)

        nu = mu / p.rho
        gamma_all = np.sqrt(np.maximum(eps, 1e-9) / np.maximum(nu, 1e-7))
        gamma_all[0] = gamma_rs if N_rs > 0 else 0.0
        gamma_all[idx_mag] = gamma_mag if N_mag > 0 else 0.0
        mu = 0.5 * mu + 0.5 * apparent_viscosity_vec(gamma_all, T_zones, p)

    # Elson-Solomon Non-Newtonian Cavern Height H_c
    R_gas = 8.3144626
    upper_mask = m["z_cell"] >= 0.5 * H_liq
    T_upper = float(np.mean(T_zones[1:][upper_mask])) if np.any(upper_mask) else float(np.mean(T_zones[1:]))
    tau_y_up = p.tau_y_ref * np.exp(np.clip((p.E_a / R_gas) * (1.0 / max(T_upper, 250.0) - 1.0 / p.T_ref), -20.0, 20.0))

    if tau_y_up > 1e-4:
        F_mag = P_mag / max(np.pi * N_mag * p.D_mag, 1e-3) if N_mag > 0 else 0.0
        F_rs = 0.35 * (P_rs / max(np.pi * N_rs * p.D_rs, 1e-3)) if N_rs > 0 else 0.0
        D_c = p.D_mag * ((1.36 * (F_mag + F_rs)) / (np.pi * (p.D_mag**2) * tau_y_up)) ** (1.0 / 3.0)
        H_c = min(0.45 * D_c, H_liq * 1.2)
    else:
        H_c = H_liq * 1.2

    cav_ratio = H_c / H_liq
    alpha_cav = 0.02 + 0.98 / (1.0 + np.exp(-12.0 * (cav_ratio - 0.55)))

    # Discrete Stokes Streamfunction psi(r, z) -> Exact Divergence-Free Q
    f_cav_v = 0.02 + 0.98 / (1.0 + np.exp(12.0 * (m["ZV"] - cav_ratio)))
    psi = -Q_mag * m["sin_r2"] * m["sin_z"] * f_cav_v
    psi[0, :] = 0.0; psi[-1, :] = 0.0; psi[:, 0] = 0.0; psi[:, -1] = 0.0

    qz = (psi[1:, 1:-1] - psi[:-1, 1:-1]).ravel()
    qr = -(psi[1:-1, 1:] - psi[1:-1, :-1]).ravel()

    L_char = p.T_tank * 0.25
    eps_ax = 0.5 * (eps[m["ax_a"]] + eps[m["ax_b"]])
    f_cav_ax = 0.02 + 0.98 / (1.0 + np.exp(12.0 * (m["z_ax_norm"] - cav_ratio)))
    q_ex_ax = f_cav_ax * (0.05 * (eps_ax * (L_char**4)) ** (1.0 / 3.0)) * m["A_ax_face"] / m["dz"]

    eps_rad = 0.5 * (eps[m["rad_a"]] + eps[m["rad_b"]])
    q_ex_rad = (0.05 * (eps_rad * (L_char**4)) ** (1.0 / 3.0)) * m["A_rad_face"] / m["dr"]

    Q = np.zeros((N_comp, N_comp))
    Q[m["ax_a"], m["ax_b"]] += np.maximum(qz, 0.0) + q_ex_ax
    Q[m["ax_b"], m["ax_a"]] += np.maximum(-qz, 0.0) + q_ex_ax
    Q[m["rad_a"], m["rad_b"]] += np.maximum(qr, 0.0) + q_ex_rad
    Q[m["rad_b"], m["rad_a"]] += np.maximum(-qr, 0.0) + q_ex_rad
    np.add.at(Q, (m["rs_loop_src"], m["rs_loop_dst"]), Q_rs)

    # Wall Heat Transfer
    U_zones = np.zeros(N_comp)
    jac_mask = A_jacket > 0.0
    if np.any(jac_mask):
        mu_w_cells = mu[jac_mask]
        T_w_cells = T_zones[jac_mask]
        z_w_norm = m["z_cell"][jac_mask[1:]] / H_liq
        Pr_w = p.cp * mu_w_cells / p.k_therm
        mu_film = apparent_viscosity_vec(np.full(np.sum(jac_mask), max(gamma_mag * 0.2, 1.0)), 0.5 * (T_w_cells + T_j), p)
        f_cav_w = 0.02 + 0.98 / (1.0 + np.exp(12.0 * (z_w_norm - cav_ratio)))
        Re_eff = Re_mag * (mu[idx_mag] / mu_w_cells) * f_cav_w + np.where(z_w_norm < 0.5, 0.3 * Re_rs * (mu[0] / mu_w_cells), 0.0)
        Nu_w = 0.54 * (np.maximum(Re_eff, 1.0) ** 0.67) * (Pr_w ** 0.33) * ((mu_w_cells / mu_film) ** 0.14)
        h_in = np.maximum(Nu_w * p.k_therm / p.T_tank, 25.0)
        U_zones[jac_mask] = 1.0 / (1.0 / h_in + p.t_wall / p.k_wall + 1.0 / p.h_jacket + p.R_foul)

    # Thermodynamics
    A_eye = 0.25 * np.pi * (0.55 * p.D_rs) ** 2
    v_suc = Q_rs / max(A_eye, 1e-8)
    P_static_eye = p.P_headspace + p.rho * 9.81 * H_liq - 0.5 * p.rho * (v_suc**2) * (1.0 + p.K_suction_loss)
    cavitation_margin_kPa = (P_static_eye - vapor_pressure_antoine(float(T_zones[0]), p)) / 1000.0
    dT_pass_rs = P_zone[0] / (p.rho * p.cp * max(Q_rs, 1e-7)) if N_rs > 0 else 0.0

    Q_wall_loss = U_zones * A_jacket * (T_zones - T_j)
    S_gen_total = float(np.sum(P_zone / np.maximum(T_zones, 250.0)) + np.sum(Q_wall_loss * (1.0 / max(T_j, 250.0) - 1.0 / np.maximum(T_zones, 250.0))))

    nu_0 = mu[0] / p.rho
    tau_E_0_ms = 17.3 * np.sqrt(nu_0 / max(eps[0], 1e-6)) * 1000.0 if N_rs > 0 else np.nan
    eta_0_um = ((nu_0**3 / max(eps[0], 1e-6)) ** 0.25) * 1e6 if N_rs > 0 else np.nan

    return {
        "Q": Q, "qz": qz, "qr": qr, "P_zone": P_zone, "P_mag": P_mag, "P_rs": P_rs,
        "Q_mag": Q_mag, "Q_rs": Q_rs, "eps": eps, "mu": mu, "gamma": gamma_all,
        "Re_mag": Re_mag, "Re_rs": Re_rs, "U_zones": U_zones, "Q_wall_loss": Q_wall_loss,
        "H_c": H_c, "cav_ratio": cav_ratio, "alpha_cav": alpha_cav,
        "dT_pass_rs": dT_pass_rs, "cavitation_margin_kPa": cavitation_margin_kPa,
        "S_gen_total": S_gen_total, "tau_E_0_ms": tau_E_0_ms, "eta_0_um": eta_0_um,
    }


def dae_rhs(t, y, p: VisiMixExtendedParams, m: dict):
    N_comp, V = m["N_comp"], m["V"]
    T_zones = y[0:N_comp]
    T_j = y[N_comp]
    C_zones = y[N_comp + 1 : 2 * N_comp + 1]

    alg = solve_algebraic_state(T_zones, T_j, p, m)
    Q = alg["Q"]
    Q_out = np.sum(Q, axis=1)

    out = np.empty_like(y)
    out[0:N_comp] = (Q.T @ T_zones - Q_out * T_zones) / V + (alg["P_zone"] - alg["Q_wall_loss"]) / (p.rho * p.cp * V)
    out[N_comp] = (p.m_dot_j * p.cp_j * (p.T_j_in - T_j) + np.sum(alg["Q_wall_loss"])) / (p.rho_j * p.cp_j * p.V_jacket)
    out[N_comp + 1 :] = (Q.T @ C_zones - Q_out * C_zones) / V
    return out


def integrate_dae_safe(y0, t_span, t_eval, p, m, rtol=1e-4, atol=1e-6):
    """Runs sparse-Jacobian BDF with automatic Radau fallback if extreme rheology stalls BDF."""
    sol = solve_ivp(
        dae_rhs, t_span, y0, method="BDF", t_eval=t_eval,
        args=(p, m), jac_sparsity=m["jac_sparsity"], rtol=rtol, atol=atol,
    )
    if not sol.success or sol.y.shape[1] < 2:
        sol = solve_ivp(
            dae_rhs, t_span, y0, method="Radau", t_eval=t_eval,
            args=(p, m), jac_sparsity=m["jac_sparsity"], rtol=max(rtol, 1e-3), atol=max(atol, 1e-5),
        )
    return sol


# ==============================================================================
# 3. VISIMIX + DLVO DIAGNOSTICS ENGINE (CALIBRATED RANKINE VORTEX)
# ==============================================================================
def compute_dlvo_stability(p: VisiMixExtendedParams, T_K: float, gamma_avg: float, mu_avg: float) -> dict:
    k_B, e_ch, N_A, eps_0, eps_r = 1.380649e-23, 1.6021766e-19, 6.02214076e23, 8.8541878e-12, 78.4
    a_r = 0.5 * p.d_particle
    I_m3 = max(p.ionic_strength_M, 1e-5) * 1000.0
    kappa = np.sqrt((2.0 * N_A * (e_ch**2) * I_m3) / (eps_0 * eps_r * k_B * max(T_K, 250.0)))
    h = np.geomspace(5e-10, 40e-9, 100)
    psi_0 = abs(p.zeta_mV) * 1e-3
    V_tot_kBT = (2.0 * np.pi * eps_0 * eps_r * a_r * (psi_0**2) * np.exp(-kappa * h) - (p.hamaker_J * a_r) / (12.0 * h)) / (k_B * max(T_K, 250.0))
    barrier_kBT = float(max(np.max(V_tot_kBT), 0.0))
    E_shear_kBT = (mu_avg * max(gamma_avg, 1e-3) * (a_r**3)) / (k_B * max(T_K, 250.0))
    alpha_agg = float(np.exp(-min(max(barrier_kBT - 0.15 * np.log1p(E_shear_kBT), 0.0), 35.0)))
    status = "ELECTROSTATICALLY STABLE" if (barrier_kBT > 20.0 and alpha_agg < 0.05) else ("METASTABLE" if barrier_kBT > 8.0 else "UNSTABLE (Agglomeration)")
    return {"debye_nm": float((1.0 / kappa) * 1e9), "barrier_kBT": barrier_kBT, "alpha_agg": alpha_agg, "status": status}


def solve_swirl_velocity(M_total: float, mu_wall: float, H_liq: float, p: VisiMixExtendedParams) -> float:
    """
    Calibrated 1D angular momentum balance for tangential swirl velocity v_theta [m/s].
    Off-center mounting adds realistic ~1-2x wall-friction swirl damping; wall baffles crush swirl.
    """
    if M_total <= 1e-9:
        return 0.0
    A_wet = np.pi * p.T_tank * H_liq + 1.15 * 0.25 * np.pi * (p.T_tank**2)
    W_b = p.baffle_width_ratio * p.T_tank
    A_baffle = W_b * H_liq
    r_baffle = 0.5 * p.T_tank - 0.5 * W_b
    C_off = 0.008 * (p.off_center_ratio / 0.15) if p.off_center_ratio > 0 else 0.0

    v_theta = 0.5
    for _ in range(10):
        f_w = fanning_friction(p.rho * v_theta * p.T_tank / max(mu_wall, 1e-4), p)
        geom_drag = (f_w + C_off) * A_wet * (0.5 * p.T_tank) + p.n_baffles * 1.8 * A_baffle * r_baffle
        v_theta = 0.5 * v_theta + 0.5 * np.sqrt(max(2.0 * M_total / (p.rho * max(geom_drag, 1e-6)), 0.0))

    v_tip_mag = np.pi * (p.N_mag_rpm / 60.0) * p.D_mag
    v_tip_rs = np.pi * (p.N_rs_rpm / 60.0) * p.D_rs
    v_cap = max(0.85 * v_tip_mag, 0.25 * v_tip_rs, 0.05)
    return float(min(v_theta, v_cap))


def terminal_settling_velocity(p: VisiMixExtendedParams, mu_liq: float) -> float:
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
        v_t = 0.5 * v_t + 0.5 * np.sqrt((4.0 * g * p.d_particle * delta_rho) / (3.0 * p.rho * C_D))
    return v_t


def compute_visimix_diagnostics(t_arr, y_arr, p: VisiMixExtendedParams, m: dict) -> dict:
    N_comp, Nr, Nz, V, A_jacket, H_liq = m["N_comp"], m["Nr"], m["Nz"], m["V"], m["A_jacket"], m["H_liq"]
    T_end = y_arr[0:N_comp, -1]
    Tj_end = y_arr[N_comp, -1]
    alg = solve_algebraic_state(T_end, Tj_end, p, m)

    N_mag, N_rs, g = p.N_mag_rpm / 60.0, p.N_rs_rpm / 60.0, 9.81
    w_vol = V / p.V_total

    C_traj = y_arr[N_comp + 1 :, :]
    C_mean = np.sum(w_vol[:, None] * C_traj, axis=0)
    CoV = np.sqrt(np.sum(w_vol[:, None] * (C_traj - C_mean[None, :]) ** 2, axis=0)) / np.maximum(C_mean, 1e-12)

    def interp_blend(target_cov):
        idx = np.where(CoV <= target_cov)[0]
        if len(idx) == 0:
            return np.nan
        k = idx[0]
        if k == 0:
            return 0.0
        frac = (CoV[k - 1] - target_cov) / max(CoV[k - 1] - CoV[k], 1e-12)
        return float(t_arr[k - 1] + frac * (t_arr[k] - t_arr[k - 1]))

    t_95, t_99 = interp_blend(0.05), interp_blend(0.01)

    P_mag, P_rs = alg["P_mag"], alg["P_rs"]
    P_tot = P_mag + P_rs
    M_mag = P_mag / max(2.0 * np.pi * N_mag, 1e-6) if N_mag > 0 else 0.0
    M_rs = P_rs / max(2.0 * np.pi * N_rs, 1e-6) if N_rs > 0 else 0.0
    v_tip_mag, v_tip_rs = np.pi * N_mag * p.D_mag, np.pi * N_rs * p.D_rs

    vz_face = (alg["qz"] / np.maximum(m["A_ax_face"], 1e-9)).reshape((Nr, Nz - 1))
    vr_face = (alg["qr"] / np.maximum(m["A_rad_face"], 1e-9)).reshape((Nr - 1, Nz))

    vz_2d = np.zeros((Nr, Nz))
    vz_2d[:, 0] = 0.5 * vz_face[:, 0]
    vz_2d[:, -1] = 0.5 * vz_face[:, -1]
    if Nz > 2:
        vz_2d[:, 1:-1] = 0.5 * (vz_face[:, :-1] + vz_face[:, 1:])

    vr_2d = np.zeros((Nr, Nz))
    vr_2d[0, :] = 0.5 * vr_face[0, :]
    vr_2d[-1, :] = 0.5 * vr_face[-1, :]
    if Nr > 2:
        vr_2d[1:-1, :] = 0.5 * (vr_face[:-1, :] + vr_face[1:, :])

    v_jet_mag = alg["Q_mag"] / max(np.pi * p.D_mag * p.blade_width_mag, 1e-6)
    v_jet_rs = alg["Q_rs"] / max(np.pi * p.D_rs * p.h_stator * p.stator_open_frac, 1e-6)

    wall_cells = 1 + (Nr - 1) * Nz + np.arange(Nz)
    mu_wall_avg = float(np.mean(alg["mu"][wall_cells]))
    v_theta = solve_swirl_velocity(M_mag + 0.3 * M_rs, mu_wall_avg, H_liq, p)

    r_frac_2d = (m["r_mid"] / m["R"])[:, None]
    v_mag_2d = np.sqrt(vz_2d**2 + vr_2d**2 + (v_theta * r_frac_2d * 0.5) ** 2)
    v_zones = np.empty(N_comp)
    v_zones[0] = v_jet_rs
    v_zones[1:] = v_mag_2d.ravel()

    v_ax_up = float(np.max(vz_2d[-1, :]))
    v_ax_down = float(abs(np.min(vz_2d[0, :])))
    v_rad_low = float(np.max(np.abs(vr_2d[:, 0])))
    v_wall = float(np.sqrt(v_ax_up**2 + v_theta**2))
    v_surf = float(np.sqrt(np.mean(vr_2d[:, -1] ** 2) + (0.85 * v_theta) ** 2))

    eps, mu, gamma_z = alg["eps"], alg["mu"], alg["gamma"]
    nu = mu / p.rho
    tau_z = mu * gamma_z
    eps_avg, eps_max = float(np.sum(w_vol * eps)), float(np.max(eps))
    gamma_avg, tau_avg = float(np.sum(w_vol * gamma_z)), float(np.sum(w_vol * tau_z))

    f_w = fanning_friction(p.rho * v_wall * p.T_tank / max(mu_wall_avg, 1e-4), p)
    tau_wall = 0.5 * f_w * p.rho * (v_wall**2)
    gamma_wall = tau_wall / max(mu_wall_avg, 1e-4)

    L_turb = 0.1 * p.D_mag
    eta_zones_um = ((nu**3 / np.maximum(eps, 1e-9)) ** 0.25) * 1e6
    eta_min_um, eta_avg_um = float(np.min(eta_zones_um)), float(np.sum(w_vol * eta_zones_um))
    D_t_avg = 0.05 * (eps_avg * (L_turb**4)) ** (1.0 / 3.0)
    tau_E_bulk_ms = float(17.3 * np.sqrt(np.mean(nu[1:]) / max(np.mean(eps[1:]), 1e-9)) * 1000.0)

    H_c = alg["H_c"]
    V_cav = min(0.25 * np.pi * (min(H_c / 0.45, p.T_tank) ** 2) * H_c, p.V_total)
    dead_pct_cav = max(0.0, (1.0 - V_cav / p.V_total) * 100.0) if p.tau_y_ref > 1e-4 else 0.0
    stagnant_mask = v_zones < p.v_dead_crit
    dead_pct_vel = float(np.sum(w_vol[stagnant_mask]) * 100.0)
    dead_zone_pct = max(dead_pct_cav, dead_pct_vel)

    # Rankine combined vortex depth: H_v = (v_theta^2 / g) * (1 + ln(T / D_mag))
    H_v = ((v_theta**2) / g) * (1.0 + np.log(max(p.T_tank / max(p.D_mag, 1e-3), 1.1)))
    air_entrainment = (
        "HIGH RISK (Vortex reaches bottom impeller)" if H_v >= 0.85 * H_liq
        else ("MODERATE (Surface dipping / micro-bubble risk)" if (H_v >= 0.45 * H_liq or v_surf > 0.65) else "LOW / SAFE")
    )

    def classify_re(Re_v):
        return "Laminar" if Re_v < 10 else ("Transitional" if Re_v < 1e4 else "Turbulent")

    mixing_type = (
        "Tangential Swirl-Dominated (Unbaffled)" if v_theta > 1.5 * max(v_ax_up, v_rad_low)
        else ("Balanced Axial-Radial + High-Shear" if v_ax_up >= 0.7 * v_rad_low else "Radial Lower Loop + High-Shear")
    )

    A_tot_j = float(np.sum(A_jacket))
    U_avg = float(np.sum(alg["U_zones"] * A_jacket) / max(A_tot_j, 1e-6))
    Q_jacket_W = float(np.sum(alg["Q_wall_loss"]))
    h_in_avg = 1.0 / max((1.0 / max(U_avg, 1e-3)) - (p.t_wall / p.k_wall + 1.0 / p.h_jacket + p.R_foul), 1e-5)

    # Emulsion steady-state breakup (handles N_rs = 0 safely!)
    idx_emuls = 0 if N_rs > 0 else m["idx_mag"]
    eps_emuls = max(eps[idx_emuls], 1e-6)
    mu_emuls = max(mu[idx_emuls], 1e-5)
    gamma_emuls = max(gamma_z[idx_emuls], 1e-3)
    d_max_inert = 0.725 * ((p.sigma_int / p.rho) ** 0.6) * (eps_emuls ** -0.4)
    Ca_crit = 0.5 * (1.0 + 0.1 * np.log10(max(p.mu_disp / mu_emuls, 0.1)) ** 2)
    d_max_visc = (2.0 * p.sigma_int * Ca_crit) / max(mu_emuls * gamma_emuls, 1e-6)
    d_max_m = d_max_inert if d_max_inert * 1e6 > eta_min_um else min(d_max_inert, d_max_visc)
    breakup_regime = "Turbulent Inertial (Hinze)" if d_max_inert * 1e6 > eta_min_um else "Viscous Shear (Taylor)"
    d_32_um = 0.55 * d_max_m * 1e6

    nu_bulk = float(np.sum(w_vol[1:] * nu[1:]) / np.sum(w_vol[1:]))
    mu_bulk = nu_bulk * p.rho
    X_wt = 100.0 * p.w_solid_frac / max(1.0 - p.w_solid_frac, 1e-6)
    d_rho = abs(p.rho_solid - p.rho) / p.rho
    if d_rho > 1e-4 and p.w_solid_frac > 0:
        N_js_rpm = 60.0 * p.S_zwietering * (nu_bulk**0.1) * ((g * d_rho) ** 0.45) * (X_wt**0.13) * (p.d_particle**0.2) * (p.D_mag**-0.85)
        N_ratio = p.N_mag_rpm / max(N_js_rpm, 1e-3)
        susp_quality = "SETTLED" if N_ratio < 0.7 else ("PARTIAL" if N_ratio < 1.0 else ("OFF-BOTTOM SUSPENDED" if N_ratio < 1.35 else "UNIFORM SUSPENSION"))
    else:
        N_js_rpm, N_ratio, susp_quality = 0.0, np.inf, "NO SOLIDS"

    v_settling = terminal_settling_velocity(p, mu_bulk)
    Sh_sl = 2.0 + 0.52 * (((eps_avg ** (1 / 3)) * (p.d_particle ** (4 / 3)) / max(nu_bulk, 1e-7)) ** 0.52) * ((nu_bulk / max(p.D_AB, 1e-12)) ** (1 / 3))
    k_sl_mm_s = (Sh_sl * p.D_AB / max(p.d_particle, 1e-9)) * 1000.0

    T_bulk_K = float(np.sum(w_vol * T_end))
    dlvo = compute_dlvo_stability(p, T_bulk_K, gamma_avg, mu_bulk)
    mass_balance_err = float(np.max(np.abs(np.sum(alg["Q"], axis=0) - np.sum(alg["Q"], axis=1))))

    return {
        "H_liq": H_liq, "V_zones": V, "CoV": CoV, "vz_2d": vz_2d, "vr_2d": vr_2d, "v_mag_2d": v_mag_2d,
        "P_mag_W": P_mag, "P_rs_W": P_rs, "P_tot_W": P_tot, "M_mag_Nm": M_mag, "M_rs_Nm": M_rs,
        "P_per_V_kW_m3": (P_tot / 1000.0) / p.V_total, "P_per_m_W_kg": P_tot / (p.rho * p.V_total),
        "v_tip_mag": v_tip_mag, "v_tip_rs": v_tip_rs,
        "Re_mag": alg["Re_mag"], "Re_rs": alg["Re_rs"], "Fr_mag": (N_mag**2) * p.D_mag / g,
        "We_rs": p.rho * (N_rs**2) * (p.D_rs**3) / max(p.sigma_int, 1e-6),
        "v_jet_mag": v_jet_mag, "v_jet_rs": v_jet_rs, "v_ax_up": v_ax_up, "v_ax_down": v_ax_down,
        "v_rad_low": v_rad_low, "v_theta": v_theta, "v_wall": v_wall, "v_surf": v_surf,
        "v_zones": v_zones, "t_circ_bulk_s": p.V_total / max(alg["Q_mag"] + alg["Q_rs"], 1e-9),
        "t_turnover_rs_s": p.V_total / max(alg["Q_rs"], 1e-9) if N_rs > 0 else np.inf,
        "eps_zones": eps, "eps_max": eps_max, "eps_avg": eps_avg, "eps_ratio": eps_max / max(eps_avg, 1e-9),
        "D_t_avg": D_t_avg, "eta_min_um": eta_min_um, "eta_avg_um": eta_avg_um,
        "gamma_zones": gamma_z, "gamma_max": float(np.max(gamma_z)), "gamma_avg": gamma_avg, "gamma_wall": gamma_wall,
        "tau_zones": tau_z, "tau_max": float(np.max(tau_z)), "tau_avg": tau_avg, "tau_wall": tau_wall,
        "mu_zones_cP": mu * 1000.0, "t_95_s": t_95, "t_99_s": t_99,
        "tau_E_gap_ms": alg["tau_E_0_ms"], "tau_E_bulk_ms": tau_E_bulk_ms,
        "dead_zone_pct": dead_zone_pct, "H_c_ratio": alg["cav_ratio"], "alpha_cav": alg["alpha_cav"],
        "H_v_mm": H_v * 1000.0, "air_entrainment": air_entrainment,
        "regime_mag": classify_re(alg["Re_mag"]), "regime_rs": classify_re(alg["Re_rs"]), "mixing_type": mixing_type,
        "U_avg": U_avg, "h_in_avg": h_in_avg, "Nu_avg": h_in_avg * p.T_tank / p.k_therm,
        "Pr_avg": p.cp * float(np.sum(w_vol * mu)) / p.k_therm,
        "Q_jacket_W": Q_jacket_W, "net_heat_W": P_tot - Q_jacket_W,
        "dT_pass_rs_C": alg["dT_pass_rs"], "T_gap_C": float(T_end[0] - 273.15), "T_bulk_C": T_bulk_K - 273.15,
        "cavitation_margin_kPa": alg["cavitation_margin_kPa"], "S_gen_W_K": alg["S_gen_total"],
        "d_max_um": d_max_m * 1e6, "d_32_um": d_32_um,
        "interfacial_area": 6.0 * p.phi_disp / max(d_32_um * 1e-6, 1e-9), "breakup_regime": breakup_regime,
        "N_js_rpm": N_js_rpm, "N_over_Njs": N_ratio, "susp_quality": susp_quality,
        "v_settling_mm_s": v_settling * 1000.0, "Sh_sl": Sh_sl, "k_sl_mm_s": k_sl_mm_s,
        "dlvo": dlvo, "mass_balance_err": mass_balance_err,
        "tracer_mass_err_pct": abs(float(C_mean[-1]) - 1.0) * 100.0,
    }


@st.cache_data(show_spinner=False)
def run_cached_dae(p_dict: dict, t_end_s: float):
    p = VisiMixExtendedParams(**p_dict)
    m = build_compartment_mesh(p)
    N_comp = m["N_comp"]

    T0 = np.full(N_comp, p.T_init)
    C0 = np.zeros(N_comp)
    C0[m["idx_top_wall"]] = p.V_total / m["V"][m["idx_top_wall"]]
    y0 = np.concatenate([T0, [p.T_j_in], C0])
    t_eval = np.linspace(0.0, t_end_s, 120)

    sol = integrate_dae_safe(y0, (0.0, t_end_s), t_eval, p, m, rtol=1e-4, atol=1e-6)
    diag = compute_visimix_diagnostics(sol.t, sol.y, p, m)

    idx_sub = np.linspace(0, len(sol.t) - 1, min(30, len(sol.t)), dtype=int)
    t_sub = sol.t[idx_sub]
    s_gen_sub, cav_sub, mu_gap_sub, mu_bulk_sub = [], [], [], []
    for k in idx_sub:
        ak = solve_algebraic_state(sol.y[0:N_comp, k], sol.y[N_comp, k], p, m)
        s_gen_sub.append(ak["S_gen_total"])
        cav_sub.append(ak["cavitation_margin_kPa"])
        mu_gap_sub.append(ak["mu"][0] * 1000.0)
        mu_bulk_sub.append(float(np.mean(ak["mu"][1:])) * 1000.0)

    return sol.t, sol.y, t_sub, np.array(mu_gap_sub), np.array(mu_bulk_sub), np.array(s_gen_sub), np.array(cav_sub), diag, m


# ==============================================================================
# 4. LIVE 2D PSEUDO-CFD SVG CROSS-SECTION RENDERER (WITH RANKINE VORTEX FUNNEL)
# ==============================================================================
def render_highres_vessel_svg(p: VisiMixExtendedParams, m: dict, field_2d: np.ndarray, z0_val: float,
                              T_j_C: float, diag: dict, t_cur: float, field_name: str, unit: str, cmap_name: str) -> str:
    Nr, Nz = m["Nr"], m["Nz"]
    f_min = float(np.min(field_2d))
    f_max = float(np.max(field_2d))
    f_span = max(f_max - f_min, 1e-6)
    cmap = plt.get_cmap(cmap_name)

    def val_color(v: float) -> str:
        return mcolors.to_hex(cmap(np.clip((v - f_min) / f_span, 0.0, 1.0)))

    cx, W = 250.0, 260.0
    x_l, x_r = cx - W / 2.0, cx + W / 2.0
    y_top_head, y_surf, y_cyl_bot, y_dish_bot = 55.0, 115.0, 395.0, 445.0
    H_px = y_dish_bot - y_surf
    dx_half = (W / 2.0) / Nr
    dy_cell = H_px / Nz

    # Build mirrored 2D mesh cells; top row (j == Nz-1) extends up to y_top_head so
    # raised outer-wall meniscus (+0.25*Hv) is seamlessly filled before headspace masking!
    cell_rects = []
    for i in range(Nr):
        for j in range(Nz):
            col = val_color(float(field_2d[i, j]))
            y_bot_c = y_dish_bot - j * dy_cell
            y_top_c = y_top_head if (j == Nz - 1) else (y_dish_bot - (j + 1) * dy_cell)
            h_c = (y_bot_c - y_top_c) + 0.5
            xr = cx + i * dx_half
            xl = cx - (i + 1) * dx_half
            cell_rects.append(f'<rect x="{xr:.2f}" y="{y_top_c:.2f}" width="{dx_half + 0.5:.2f}" height="{h_c:.2f}" fill="{col}"/>')
            cell_rects.append(f'<rect x="{xl:.2f}" y="{y_top_c:.2f}" width="{dx_half + 0.5:.2f}" height="{h_c:.2f}" fill="{col}"/>')
    cells_svg = "\n".join(cell_rects)

    # Downsampled 2D circulation vectors (v_r, v_z)
    vz_2d, vr_2d = diag["vz_2d"], diag["vr_2d"]
    v_scale = max(float(np.max(np.sqrt(vz_2d**2 + vr_2d**2))), 0.05)
    step_r, step_z = max(1, Nr // 4), max(1, Nz // 6)
    vec_lines = []
    for i in range(0, Nr, step_r):
        for j in range(0, Nz, step_z):
            vz, vr = float(vz_2d[i, j]), float(vr_2d[i, j])
            vmag = np.hypot(vz, vr)
            if vmag < 0.02 * v_scale:
                continue
            L_arr = 8.0 + 16.0 * (vmag / v_scale)
            ux, uy = (vr / vmag) * L_arr, -(vz / vmag) * L_arr
            yc = y_dish_bot - (j + 0.5) * dy_cell
            xr_c, xl_c = cx + (i + 0.5) * dx_half, cx - (i + 0.5) * dx_half
            vec_lines.append(f'<line x1="{xr_c:.1f}" y1="{yc:.1f}" x2="{xr_c + ux:.1f}" y2="{yc + uy:.1f}" stroke="#0f172a" stroke-width="1.4" opacity="0.72" marker-end="url(#arrDark)"/>')
            vec_lines.append(f'<line x1="{xl_c:.1f}" y1="{yc:.1f}" x2="{xl_c - ux:.1f}" y2="{yc + uy:.1f}" stroke="#0f172a" stroke-width="1.4" opacity="0.72" marker-end="url(#arrDark)"/>')
    vecs_svg = "\n".join(vec_lines)

    # --- Volume-Conserving Rankine Vortex Funnel ---
    x_mag = cx - max(p.off_center_ratio, 0.12) * W * 1.1
    x_rs = cx + 0.25 * W
    H_liq_m = max(diag["H_liq"], 0.05)
    vortex_frac = float(np.clip((diag["H_v_mm"] / 1000.0) / H_liq_m, 0.0, 0.94))
    Hv_px = vortex_frac * H_px

    y_wall_rise = max(y_surf - 0.25 * Hv_px, y_top_head + 36.0)
    y_vortex_tip = min(y_surf + 0.75 * Hv_px, y_dish_bot - 14.0)

    xs_v = np.linspace(x_l, x_r, 45)
    r_core_px = max(0.16 * W, 24.0)
    dist_v = np.abs(xs_v - x_mag)
    rankine_shape = 1.0 / (1.0 + (dist_v / r_core_px) ** 2.2)
    r_edge = float(np.min(rankine_shape))
    rankine_norm = (rankine_shape - r_edge) / max(1.0 - r_edge, 1e-6)
    ys_v = y_wall_rise + (y_vortex_tip - y_wall_rise) * rankine_norm

    vortex_curve = "M " + " L ".join(f"{x:.1f} {y:.1f}" for x, y in zip(xs_v, ys_v))
    headspace_poly = (
        f"M {x_l:.1f} {y_top_head + 35:.1f} "
        f"Q {cx:.1f} {y_top_head - 25:.1f}, {x_r:.1f} {y_top_head + 35:.1f} "
        f"L {x_r:.1f} {ys_v[-1]:.1f} "
        + " ".join(f"L {x:.1f} {y:.1f}" for x, y in zip(xs_v[::-1], ys_v[::-1]))
        + " Z"
    )

    vortex_overlay_svg = f"""
      <line x1="{x_l:.1f}" y1="{y_surf:.1f}" x2="{x_r:.1f}" y2="{y_surf:.1f}" stroke="#64748b" stroke-width="1.1" stroke-dasharray="4,4" opacity="0.75"/>
      <line x1="{x_mag:.1f}" y1="{y_wall_rise:.1f}" x2="{x_mag:.1f}" y2="{y_vortex_tip:.1f}" stroke="#0284c7" stroke-width="1.8"/>
      <circle cx="{x_mag:.1f}" cy="{y_vortex_tip:.1f}" r="3.2" fill="#0284c7"/>
    """
    if Hv_px > 10.0:
        for frac_r in (0.35, 0.65):
            y_ring = y_wall_rise + frac_r * (y_vortex_tip - y_wall_rise)
            rx_ring = max(r_core_px * (1.15 - 0.70 * frac_r), 8.0)
            vortex_overlay_svg += (
                f'<ellipse cx="{x_mag:.1f}" cy="{y_ring:.1f}" rx="{rx_ring:.1f}" ry="{max(rx_ring*0.22, 3.0):.1f}" '
                f'fill="none" stroke="#0284c7" stroke-width="1.2" stroke-dasharray="3,3" opacity="0.70"/>'
            )

    cav_frac = float(np.clip(diag["H_c_ratio"], 0.12, 1.05))
    y_cav_top = y_dish_bot - min(cav_frac, 1.0) * H_px
    cavern_svg = ""
    if p.tau_y_ref > 1e-4 or cav_frac < 0.98:
        cav_rx, cav_ry = W * 0.48, max((y_dish_bot - y_cav_top) * 0.92, 24.0)
        cavern_svg = f'<path d="M {cx - cav_rx:.1f} {y_dish_bot - 10:.1f} A {cav_rx:.1f} {cav_ry:.1f} 0 0 1 {cx + cav_rx:.1f} {y_dish_bot - 10:.1f}" fill="none" stroke="#f59e0b" stroke-width="2.5" stroke-dasharray="7,4" clip-path="url(#vesselClip)"/>'

    baffles_svg = ""
    if p.n_baffles > 0:
        bw = max(p.baffle_width_ratio * W, 10.0)
        baffles_svg = (
            f'<rect x="{x_l + 3:.1f}" y="{y_surf + 12:.1f}" width="{bw:.1f}" height="{y_cyl_bot - y_surf - 22:.1f}" fill="#64748b" stroke="#0f172a" opacity="0.88"/>'
            f'<rect x="{x_r - bw - 3:.1f}" y="{y_surf + 12:.1f}" width="{bw:.1f}" height="{y_cyl_bot - y_surf - 22:.1f}" fill="#64748b" stroke="#0f172a" opacity="0.88"/>'
        )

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
    air_col = "#dc2626" if "HIGH" in diag["air_entrainment"] else ("#d97706" if "MODERATE" in diag["air_entrainment"] else "#16a34a")

    return f"""
    <div style="display:flex; justify-content:center; background:#ffffff; border:1px solid #e2e8f0; border-radius:10px; padding:8px;">
    <svg viewBox="0 0 720 515" width="100%" style="max-width:860px; font-family:Inter, system-ui, sans-serif;">
      <defs>
        <clipPath id="vesselClip"><path d="{vessel_inner_path}"/></clipPath>
        <linearGradient id="fieldGrad" x1="0%" y1="0%" x2="0%" y2="100%">{cb_stops}</linearGradient>
        <marker id="arrDark" viewBox="0 0 10 10" refX="7" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path d="M 0 1 L 10 5 L 0 9 z" fill="#0f172a"/></marker>
      </defs>

      <text x="20" y="24" font-size="14" font-weight="700" fill="#0f172a">
        Live {Nr}×{Nz}+1 ({m['N_comp']}-Compartment) Pseudo-CFD Field: {field_name} (t = {t_cur:.1f} s)
      </text>
      <text x="20" y="41" font-size="11" fill="#475569">
        {p.V_total*1000:.0f} L | T = {p.T_tank:.2f} m | H = {H_liq_m:.2f} m | Baffles = {p.n_baffles} | Mag = {p.N_mag_rpm:.0f} RPM | R-S = {p.N_rs_rpm:.0f} RPM
      </text>

      <path d="{jacket_path}" fill="#bae6fd" stroke="#334155" stroke-width="1.8"/>
      <text x="{x_l - j_pad - 6:.1f}" y="315" text-anchor="end" font-size="10" font-weight="600" fill="#334155">Jacket</text>
      <text x="{x_l - j_pad - 6:.1f}" y="328" text-anchor="end" font-size="10" fill="#475569">{T_j_C:.1f} °C</text>

      <g clip-path="url(#vesselClip)">
        {cells_svg}
        {vecs_svg}
        <path d="{headspace_poly}" fill="#e2e8f0" fill-opacity="0.95"/>
        <path d="{vortex_curve}" fill="none" stroke="#0284c7" stroke-width="2.6"/>
        {vortex_overlay_svg}
        {baffles_svg}
      </g>
      {cavern_svg}

      <rect x="{x_mag - 5:.1f}" y="{y_cyl_bot + 26:.1f}" width="10" height="38" fill="#475569" stroke="#0f172a"/>
      <polygon points="{x_mag - 22:.1f},{y_cyl_bot + 16:.1f} {x_mag + 22:.1f},{y_cyl_bot + 16:.1f} {x_mag + 16:.1f},{y_cyl_bot + 24:.1f} {x_mag - 16:.1f},{y_cyl_bot + 24:.1f}" fill="#94a3b8" stroke="#0f172a"/>
      <rect x="{x_mag - 15:.1f}" y="{y_dish_bot + j_pad + 2:.1f}" width="30" height="20" rx="3" fill="#334155"/>
      <text x="{x_mag:.1f}" y="{y_dish_bot + j_pad + 35:.1f}" text-anchor="middle" font-size="10" font-weight="600" fill="#1e293b">Mag Mixer</text>

      <rect x="{x_rs - 5:.1f}" y="{y_cyl_bot + 22:.1f}" width="10" height="44" fill="#475569" stroke="#0f172a"/>
      <rect x="{x_rs - 16:.1f}" y="{y_cyl_bot + 4:.1f}" width="32" height="20" rx="3" fill="#fecaca" stroke="#dc2626" stroke-width="1.8"/>
      <rect x="{x_rs - 18:.1f}" y="{y_dish_bot + j_pad + 2:.1f}" width="36" height="22" rx="3" fill="#991b1b"/>
      <text x="{x_rs:.1f}" y="{y_dish_bot + j_pad + 35:.1f}" text-anchor="middle" font-size="10" font-weight="600" fill="#991b1b">Rotor-Stator (Z0)</text>

      <path d="{vessel_inner_path}" fill="none" stroke="#1e293b" stroke-width="2.5"/>
      <text x="{cx:.1f}" y="{y_top_head + 28:.1f}" text-anchor="middle" font-size="10.5" font-weight="600" fill="#0369a1">
        Vortex Hv = {diag['H_v_mm']:.0f} mm ({vortex_frac*100:.0f}% H) | Cavern Hc/H = {diag['H_c_ratio']:.2f}
      </text>

      <g transform="translate(430, 75)">
        <text x="0" y="0" font-size="11.5" font-weight="700" fill="#0f172a">{field_name} [{unit}]</text>
        <rect x="0" y="10" width="18" height="145" rx="3" fill="url(#fieldGrad)" stroke="#64748b"/>
        <text x="26" y="20" font-size="10.5" font-weight="600" fill="#0f172a">{f_max:.2f} {unit} (Bulk Max)</text>
        <text x="26" y="85" font-size="10" fill="#475569">{0.5*(f_min+f_max):.2f} {unit}</text>
        <text x="26" y="154" font-size="10.5" font-weight="600" fill="#0f172a">{f_min:.2f} {unit} (Bulk Min)</text>

        <rect x="0" y="172" width="265" height="232" rx="8" fill="#f8fafc" stroke="#cbd5e1"/>
        <text x="12" y="192" font-size="11.5" font-weight="700" fill="#0f172a">Live Hydro-Thermal Telemetry</text>
        <line x1="12" y1="200" x2="253" y2="200" stroke="#e2e8f0"/>
        <text x="12" y="218" font-size="10.5" fill="#334155">Active Compartments:</text>
        <text x="253" y="218" text-anchor="end" font-size="10.5" font-weight="700" fill="#0f172a">{m['N_comp']} ({Nr}r × {Nz}z + Z0)</text>
        <text x="12" y="237" font-size="10.5" fill="#334155">Z0 Shear Gap {field_name}:</text>
        <text x="253" y="237" text-anchor="end" font-size="10.5" font-weight="700" fill="#dc2626">{z0_val:.2f} {unit}</text>
        <text x="12" y="256" font-size="10.5" fill="#334155">Shear-Gap Spike (ΔT_pass):</text>
        <text x="253" y="256" text-anchor="end" font-size="10.5" font-weight="600" fill="#dc2626">+{diag['dT_pass_rs_C']:.2f} °C</text>
        <text x="12" y="275" font-size="10.5" fill="#334155">Axial Vel (Wall Up / Core Dn):</text>
        <text x="253" y="275" text-anchor="end" font-size="10.5" font-weight="600" fill="#0f172a">{diag['v_ax_up']:.2f} / {diag['v_ax_down']:.2f} m/s</text>
        <text x="12" y="294" font-size="10.5" fill="#334155">Tangential Swirl (v_θ):</text>
        <text x="253" y="294" text-anchor="end" font-size="10.5" font-weight="600" fill="#0369a1">{diag['v_theta']:.2f} m/s</text>
        <text x="12" y="313" font-size="10.5" fill="#334155">Vortex / Air Entrainment:</text>
        <text x="253" y="313" text-anchor="end" font-size="10" font-weight="700" fill="{air_col}">{diag['air_entrainment'].split(' (')[0]}</text>
        <text x="12" y="332" font-size="10.5" fill="#334155">Dead Zone Volume:</text>
        <text x="253" y="332" text-anchor="end" font-size="10.5" font-weight="700" fill="{'#dc2626' if diag['dead_zone_pct'] >= 5 else '#16a34a'}">{diag['dead_zone_pct']:.1f}%</text>
        <text x="12" y="351" font-size="10.5" fill="#334155">Mass Balance Residual:</text>
        <text x="253" y="351" text-anchor="end" font-size="10" font-weight="700" fill="#16a34a">{diag['mass_balance_err']:.1e} m³/s</text>
        <line x1="12" y1="364" x2="253" y2="364" stroke="#e2e8f0"/>
        <text x="12" y="381" font-size="9.5" fill="#475569">Blue funnel = Rankine vortex; dashed line = static level.</text>
        <text x="12" y="395" font-size="9.5" fill="#475569">Amber arc = cavern Hc; arrows = local (v_r, v_z).</text>
      </g>
    </svg>
    </div>
    """


# ==============================================================================
# 5. FLOWMLLAB-STYLE GP-UQ MULTI-SCALE OPTIMIZER
# ==============================================================================
def get_vessel_scales(base: VisiMixExtendedParams, ref_mag_20: float, ref_rs_20: float, sweep_nr: int, sweep_nz: int) -> dict:
    return {
        "20L": replace(base, n_r=sweep_nr, n_z=sweep_nz, V_total=0.020, T_tank=0.29, D_mag=0.065, blade_width_mag=0.015, D_rs=0.045, delta_gap=0.0005, h_stator=0.020, t_wall=0.003, m_dot_j=0.12, V_jacket=0.004, N_mag_rpm=ref_mag_20, N_rs_rpm=ref_rs_20),
        "200L": replace(base, n_r=sweep_nr, n_z=sweep_nz, V_total=0.200, T_tank=0.62, D_mag=0.140, blade_width_mag=0.028, D_rs=0.085, delta_gap=0.0005, h_stator=0.035, t_wall=0.004, m_dot_j=0.35, V_jacket=0.025),
        "1000L": replace(base, n_r=sweep_nr, n_z=sweep_nz, V_total=1.000, T_tank=1.06, D_mag=0.240, blade_width_mag=0.048, D_rs=0.140, delta_gap=0.0005, h_stator=0.055, t_wall=0.006, m_dot_j=0.90, V_jacket=0.085),
    }


def evaluate_setpoint_fast(p_scale: VisiMixExtendedParams, N_mag_rpm: float, N_rs_rpm: float, t_horizon_s: float = 180.0) -> dict:
    p = replace(p_scale, N_mag_rpm=float(N_mag_rpm), N_rs_rpm=float(N_rs_rpm))
    m = build_compartment_mesh(p)
    N_comp = m["N_comp"]

    T0 = np.full(N_comp, p.T_init)
    C0 = np.zeros(N_comp)
    C0[m["idx_top_wall"]] = p.V_total / m["V"][m["idx_top_wall"]]
    y0 = np.concatenate([T0, [p.T_j_in], C0])
    t_eval = np.unique(np.concatenate([np.linspace(0.0, 30.0, 30), np.linspace(30.0, t_horizon_s, 30)]))

    sol = integrate_dae_safe(y0, (0.0, t_horizon_s), t_eval, p, m, rtol=1e-3, atol=1e-5)
    diag = compute_visimix_diagnostics(sol.t, sol.y, p, m)
    t_95 = diag["t_95_s"] if not np.isnan(diag["t_95_s"]) else t_horizon_s * (1.0 + diag["CoV"][-1] / 0.05)

    w = m["V"] / p.V_total
    dT_bulk = float(np.sum(w * sol.y[0:N_comp, -1]) - p.T_init)
    alg_0 = solve_algebraic_state(sol.y[0:N_comp, 0], sol.y[N_comp, 0], p, m)

    return {
        "N_mag_rpm": float(N_mag_rpm), "N_rs_rpm": float(N_rs_rpm), "t_95": float(t_95),
        "dT_pass": float(diag["dT_pass_rs_C"]), "eta_0": float(diag["eta_min_um"]),
        "d_32_um": float(diag["d_32_um"]), "dead_zone_pct": float(diag["dead_zone_pct"]),
        "H_v_mm": float(diag["H_v_mm"]),
        "cav_margin_kPa": float(min(alg_0["cavitation_margin_kPa"], diag["cavitation_margin_kPa"])),
        "alpha_cav": float(diag["alpha_cav"]), "dT_bulk": dT_bulk,
        "P_total_kW": float(diag["P_tot_W"] / 1000.0), "turnover_s": float(diag["t_turnover_rs_s"]),
        "S_gen": float(diag["S_gen_W_K"]),
    }


def run_flowmllab_gp_scaleup(p_scale, targets, mag_bounds, rs_bounds, weights, constraints, n_lhs=16, progress_cb=None):
    sampler = LatinHypercube(d=2, seed=42)
    u = sampler.random(n=n_lhs)
    X = np.column_stack([mag_bounds[0] + u[:, 0] * (mag_bounds[1] - mag_bounds[0]), rs_bounds[0] + u[:, 1] * (rs_bounds[1] - rs_bounds[0])])

    records = []
    for k, (nm, nr) in enumerate(X):
        res = evaluate_setpoint_fast(p_scale, nm, nr)
        if np.isfinite(res["t_95"]) and res["S_gen"] >= -1e-9:
            records.append(res)
        if progress_cb:
            progress_cb((k + 1) / (n_lhs + 2))

    mag_grid, rs_grid = np.linspace(*mag_bounds, 30), np.linspace(*rs_bounds, 30)
    M, R = np.meshgrid(mag_grid, rs_grid)
    X_dense = np.column_stack([M.ravel(), R.ravel()])
    X_train = np.array([[r["N_mag_rpm"], r["N_rs_rpm"]] for r in records])
    kpis = ["t_95", "dT_pass", "eta_0", "cav_margin_kPa", "alpha_cav", "dT_bulk"]
    maps = {}

    if HAS_SKLEARN and len(records) >= 6:
        scaler = StandardScaler().fit(X_train)
        Xs_tr, Xs_de = scaler.transform(X_train), scaler.transform(X_dense)
        for k in kpis:
            y_tr = np.array([r[k] for r in records])
            gp = GaussianProcessRegressor(
                kernel=ConstantKernel(1.0) * Matern(length_scale=[1.0, 1.0], nu=2.5) + WhiteKernel(1e-5),
                normalize_y=True, n_restarts_optimizer=2, random_state=42,
            )
            gp.fit(Xs_tr, y_tr)
            mean, std = gp.predict(Xs_de, return_std=True)
            maps[k], maps[f"{k}_std"] = mean.reshape(M.shape), std.reshape(M.shape)
    else:
        from scipy.interpolate import griddata
        for k in kpis:
            maps[k] = griddata(X_train, np.array([r[k] for r in records]), (M, R), method="nearest")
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

    masked_loss = np.where(maps["feasible"] > 0.5, maps["loss"], np.inf)
    idx_best = np.unravel_index(np.argmin(maps["loss"] if np.all(np.isinf(masked_loss)) else masked_loss), maps["loss"].shape)

    opt_exact = evaluate_setpoint_fast(p_scale, float(M[idx_best]), float(R[idx_best]))
    opt_exact["gp_pred_t95"] = float(maps["t_95"][idx_best])
    opt_exact["gp_2sigma_t95"] = float(2.0 * maps["t_95_std"][idx_best])
    opt_exact["gp_err_pct"] = abs(opt_exact["gp_pred_t95"] - opt_exact["t_95"]) / max(opt_exact["t_95"], 1e-6) * 100.0
    opt_exact["X_lhs"] = X_train
    if progress_cb:
        progress_cb(1.0)
    return opt_exact, mag_grid, rs_grid, maps


# ==============================================================================
# 6. COARSE-GRAINED PBE (PBEPACK FIXED-PIVOT + PBM_SCHEMES KOREN TVD)
# ==============================================================================
def build_pbe_grid(d_min_um: float = 0.5, d_max_um: float = 200.0, M: int = 22):
    d_um = np.geomspace(d_min_um, d_max_um, M)
    d_m = d_um * 1e-6
    v_m3 = (np.pi / 6.0) * (d_m ** 3)
    ratio = d_um[1] / d_um[0]
    d_edges_um = np.concatenate([[d_um[0] / np.sqrt(ratio)], d_um * np.sqrt(ratio)])

    W_break = np.zeros((M, M))
    for m in range(1, M):
        v_p = v_m3[m]
        for prob, f1, f2 in [(0.60, 0.50, 0.50), (0.40, 0.25, 0.75)]:
            for frac in (f1, f2):
                v_d = frac * v_p
                if v_d <= v_m3[0]:
                    W_break[0, m] += prob * (v_d / v_p)
                else:
                    j = int(np.clip(np.searchsorted(v_m3, v_d) - 1, 0, M - 2))
                    W_break[j, m] += prob * ((v_m3[j + 1] - v_d) / (v_m3[j + 1] - v_m3[j])) * v_m3[j] / v_p
                    W_break[j + 1, m] += prob * ((v_d - v_m3[j]) / (v_m3[j + 1] - v_m3[j])) * v_m3[j + 1] / v_p

    pair_i, pair_j, sym_fac, d_eq_pair, geom_coll, C_cols = [], [], [], [], [], []
    for i in range(M):
        for j in range(i, M):
            v_sum = v_m3[i] + v_m3[j]
            if v_sum > v_m3[-1]:
                continue
            k = int(np.clip(np.searchsorted(v_m3, v_sum) - 1, 0, M - 2))
            col = np.zeros(M)
            col[i] -= v_m3[i]; col[j] -= v_m3[j]
            col[k] += ((v_m3[k + 1] - v_sum) / (v_m3[k + 1] - v_m3[k])) * v_m3[k]
            col[k + 1] += ((v_sum - v_m3[k]) / (v_m3[k + 1] - v_m3[k])) * v_m3[k + 1]
            pair_i.append(i); pair_j.append(j); sym_fac.append(0.5 if i == j else 1.0)
            d_eq_pair.append((d_m[i] * d_m[j]) / (d_m[i] + d_m[j]))
            geom_coll.append(((d_m[i] + d_m[j]) ** 2) * np.sqrt(d_m[i] ** (2 / 3) + d_m[j] ** (2 / 3)))
            C_cols.append(col)

    return {
        "M": M, "d_um": d_um, "d_m": d_m, "v_m3": v_m3, "d_edges_um": d_edges_um,
        "W_break": W_break, "C_inc": np.column_stack(C_cols) if C_cols else np.zeros((M, 0)),
        "pair_i": np.array(pair_i, dtype=int), "pair_j": np.array(pair_j, dtype=int),
        "sym_fac": np.array(sym_fac), "d_eq4": np.array(d_eq_pair) ** 4, "geom_coll": np.array(geom_coll),
    }


def koren_flux_limiter(r: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, np.minimum(2.0 * r, np.minimum((1.0 + 2.0 * r) / 3.0, 2.0)))


def initial_lognormal_psd(d_edges_um: np.ndarray, dv50_init_um: float, gsd: float, phi_total: float) -> np.ndarray:
    cdf = 0.5 * (1.0 + erf((np.log(d_edges_um) - np.log(dv50_init_um)) / (max(np.log(gsd), 0.08) * np.sqrt(2.0))))
    w = np.maximum(np.diff(cdf), 1e-15)
    return phi_total * (w / np.sum(w))


def compute_psd_stats(d_um: np.ndarray, d_edges_um: np.ndarray, phi_bins: np.ndarray) -> dict:
    w = np.maximum(phi_bins, 0.0)
    w_sum = float(np.sum(w))
    if w_sum <= 1e-15:
        return {"Dv10": np.nan, "Dv50": np.nan, "Dv90": np.nan, "Span": np.nan, "d32": np.nan}
    cdf = np.concatenate([[0.0], np.cumsum(w) / w_sum])
    dv10, dv50, dv90 = 10.0 ** np.interp([0.10, 0.50, 0.90], cdf, np.log10(d_edges_um))
    return {"Dv10": float(dv10), "Dv50": float(dv50), "Dv90": float(dv90), "Span": float((dv90 - dv10) / max(dv50, 1e-9)), "d32": float(w_sum / np.sum(w / d_um))}


@st.cache_data(show_spinner=False)
def run_cached_pbe(p_dict: dict, t_dae: np.ndarray, y_dae: np.ndarray, dv50_init_um: float,
                   gsd_init: float, M_bins: int, C_b1: float, C_b2: float, C_c1: float, C_c2: float,
                   scheme: str, use_dlvo_coal: bool):
    """Volume-conservatively coarse-grains the N_r x N_z + 1 DAE into 6 macro-zones for fast PBE."""
    p = VisiMixExtendedParams(**p_dict)
    m = build_compartment_mesh(p)
    N_comp, V, mmap = m["N_comp"], m["V"], m["macro_map"]
    grid = build_pbe_grid(d_min_um=0.5, d_max_um=max(250.0, dv50_init_um * 3.5), M=M_bins)
    M = grid["M"]

    G = np.zeros((6, N_comp))
    for z in range(6):
        G[z, mmap == z] = 1.0
    V_6_raw = G @ V
    active_z = V_6_raw > 0.0
    V_6 = np.where(active_z, V_6_raw, 1.0)
    w_vol_6 = V_6_raw / np.sum(V_6_raw)

    n_knots = min(18, len(t_dae))
    knot_idx = np.linspace(0, len(t_dae) - 1, n_knots, dtype=int)
    t_knots = t_dae[knot_idx]
    Q_knots, eps_knots, mu_knots, gamma_knots = np.zeros((n_knots, 6, 6)), np.zeros((n_knots, 6)), np.zeros((n_knots, 6)), np.zeros((n_knots, 6))

    for idx_k, k in enumerate(knot_idx):
        alg = solve_algebraic_state(y_dae[0:N_comp, k], y_dae[N_comp, k], p, m)
        Q_macro = G @ alg["Q"] @ G.T
        np.fill_diagonal(Q_macro, 0.0)
        Q_knots[idx_k] = Q_macro
        eps_knots[idx_k] = np.where(active_z, (G @ (V * alg["eps"])) / V_6, 0.0)
        mu_knots[idx_k] = np.where(active_z, (G @ (V * alg["mu"])) / V_6, 1e-3)
        gamma_knots[idx_k] = np.where(active_z, (G @ (V * alg["gamma"])) / V_6, 0.0)

    d_m, v_m3, W_break, C_inc = grid["d_m"], grid["v_m3"], grid["W_break"], grid["C_inc"]
    pi, pj, sym_fac, d_eq4, geom_coll = grid["pair_i"], grid["pair_j"], grid["sym_fac"], grid["d_eq4"], grid["geom_coll"]
    tau_surf = 4.0 * p.sigma_int / d_m
    dlvo_fac = compute_dlvo_stability(p, float(np.mean(y_dae[0:N_comp, -1])), float(np.mean(gamma_knots[-1, active_z])), float(np.mean(mu_knots[-1, active_z])))["alpha_agg"] if use_dlvo_coal else 1.0
    is_tvd = "TVD" in scheme
    dln_v = np.log(v_m3[1] / v_m3[0])

    def interp_fields(t):
        if t <= t_knots[0]:
            return Q_knots[0], eps_knots[0], mu_knots[0], gamma_knots[0]
        if t >= t_knots[-1]:
            return Q_knots[-1], eps_knots[-1], mu_knots[-1], gamma_knots[-1]
        hi = int(np.searchsorted(t_knots, t)); lo = hi - 1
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
        dphi_trans = np.where(active_z[:, None], (Q.T @ phi - np.sum(Q, axis=1, keepdims=True) * phi) / V_6[:, None], 0.0)

        eps_col = np.maximum(eps[:, None], 1e-9)
        tau_turb = p.rho * ((eps_col * d_m[None, :]) ** (2.0 / 3.0))
        tau_shear = (mu * gamma)[:, None]
        tau_visc_d = p.mu_disp * np.sqrt(tau_turb / p.rho) / d_m[None, :]
        stress_ratio = (tau_surf[None, :] + 0.25 * tau_visc_d) / np.maximum(tau_turb + tau_shear, 1e-9)
        freq_scale = (eps_col ** (1.0 / 3.0)) / (d_m[None, :] ** (2.0 / 3.0)) + 0.05 * gamma[:, None]
        g_rate = (C_b1 / (1.0 + phi_tot_z)) * freq_scale * np.exp(-np.minimum(C_b2 * stress_ratio, 60.0))
        g_rate[:, 0] = 0.0
        g_rate[~active_z, :] = 0.0

        if is_tvd:
            vel = g_rate * np.log(2.0)
            flux = np.zeros((6, M + 1))
            for j in range(1, M):
                phi_U, phi_D = phi[:, j], phi[:, j - 1]
                phi_UU = phi[:, j + 1] if j + 1 < M else np.zeros(6)
                denom = np.where(np.abs(phi_D - phi_U) > 1e-15, phi_D - phi_U, 1e-15)
                phi_face = phi_U + 0.5 * koren_flux_limiter((phi_U - phi_UU) / denom) * (phi_D - phi_U)
                flux[:, j] = vel[:, j] * np.clip(phi_face, 0.0, 2.0 * phi_U)
            dphi_break = (flux[:, 1:] - flux[:, :-1]) / dln_v
        else:
            death_b = g_rate * phi
            dphi_break = (death_b @ W_break.T) - death_b

        if len(pi) > 0 and C_c1 > 0.0:
            N_num = phi / v_m3[None, :]
            omega = (C_c1 * dlvo_fac * (eps_col ** (1.0 / 3.0)) / (1.0 + phi_tot_z)) * geom_coll[None, :]
            eff_arg = (C_c2 * (mu[:, None] * p.rho * eps_col) / (max(p.sigma_int, 1e-6) ** 2 * ((1.0 + phi_tot_z) ** 3))) * d_eq4[None, :]
            dphi_coal = (sym_fac[None, :] * omega * np.exp(-np.minimum(eff_arg, 60.0)) * N_num[:, pi] * N_num[:, pj]) @ C_inc.T
            dphi_coal[~active_z, :] = 0.0
        else:
            dphi_coal = 0.0

        return (dphi_trans + dphi_break + dphi_coal).ravel()

    phi_init_1d = initial_lognormal_psd(grid["d_edges_um"], dv50_init_um, gsd_init, p.phi_disp)
    y0_mat = np.tile(phi_init_1d, (6, 1))
    y0_mat[~active_z, :] = 0.0
    sol = solve_ivp(pbe_rhs, (0.0, float(t_dae[-1])), y0_mat.ravel(), method="BDF", t_eval=np.linspace(0.0, float(t_dae[-1]), 90), rtol=1e-4, atol=1e-7)

    phi_traj = np.maximum(sol.y.T.reshape((len(sol.t), 6, M)), 0.0)
    phi_bulk = np.tensordot(phi_traj, w_vol_6, axes=([1], [0]))
    dv10_t, dv50_t, dv90_t, d32_t = [np.zeros(len(sol.t)) for _ in range(4)]
    dv50_z = np.zeros((len(sol.t), 6))
    for k in range(len(sol.t)):
        sb = compute_psd_stats(grid["d_um"], grid["d_edges_um"], phi_bulk[k])
        dv10_t[k], dv50_t[k], dv90_t[k], d32_t[k] = sb["Dv10"], sb["Dv50"], sb["Dv90"], sb["d32"]
        for z in range(6):
            dv50_z[k, z] = compute_psd_stats(grid["d_um"], grid["d_edges_um"], phi_traj[k, z])["Dv50"] if active_z[z] else np.nan

    return {
        "t": sol.t, "d_um": grid["d_um"], "phi_bulk": phi_bulk,
        "Dv10": dv10_t, "Dv50": dv50_t, "Dv90": dv90_t, "d32": d32_t, "Dv50_zones": dv50_z,
        "final_stats": compute_psd_stats(grid["d_um"], grid["d_edges_um"], phi_bulk[-1]),
        "vol_err_pct": abs(float(np.sum(phi_bulk[-1])) - p.phi_disp) / max(p.phi_disp, 1e-9) * 100.0,
    }


def run_pbepack_smoluchowski_benchmark() -> dict:
    grid = build_pbe_grid(d_min_um=1.0, d_max_um=500.0, M=24)
    v, C_inc, pi, pj, sym_fac = grid["v_m3"], grid["C_inc"], grid["pair_i"], grid["pair_j"], grid["sym_fac"]
    N0, beta0 = 1e12, 1e-12
    phi0 = np.zeros(grid["M"]); phi0[2] = N0 * v[2]
    sol = solve_ivp(
        lambda t, phi: C_inc @ (sym_fac * beta0 * (np.maximum(phi, 0.0) / v)[pi] * (np.maximum(phi, 0.0) / v)[pj]),
        (0.0, 2.0), phi0, method="BDF", t_eval=np.linspace(0.0, 2.0, 40), rtol=1e-7, atol=1e-14,
    )
    N_num_t = np.sum(sol.y / v[:, None], axis=0)
    N_exact_t = N0 / (1.0 + 0.5 * beta0 * N0 * sol.t)
    return {
        "M1_err_pct": abs(float(np.sum(sol.y[:, -1])) - float(np.sum(phi0))) / float(np.sum(phi0)) * 100.0,
        "N_err_pct": float(np.max(np.abs(N_num_t - N_exact_t) / N_exact_t)) * 100.0,
    }


# ==============================================================================
# 7. 2D AXISYMMETRIC THERMAL FIELD: SPARSE FD + PINNFACTORY/PYTORCH PINN
# ==============================================================================
def solve_2d_axisymmetric_fd(p: VisiMixExtendedParams, diag: dict, nr: int = 24, nz: int = 32):
    R, H = 0.5 * p.T_tank, diag["H_liq"]
    r, z = np.linspace(0.0, R, nr), np.linspace(0.0, H, nz)
    dr, dz = r[1] - r[0], z[1] - z[0]
    k_eff = p.k_therm + p.rho * p.cp * diag["D_t_avg"] * 0.35

    RR, ZZ = np.meshgrid(r, z, indexing="ij")
    sig_r, sig_z = 0.14 * R, 0.10 * H
    g_rs = np.exp(-((RR - 0.48 * R) ** 2) / (2 * sig_r**2) - ((ZZ - 0.08 * H) ** 2) / (2 * sig_z**2))
    g_mag = np.exp(-((RR - 0.25 * R) ** 2) / (2 * sig_r**2) - ((ZZ - 0.08 * H) ** 2) / (2 * sig_z**2))
    dV = 2.0 * np.pi * np.maximum(RR, 0.25 * dr) * dr * dz
    q_visc = diag["P_rs_W"] * g_rs / max(np.sum(g_rs * dV), 1e-9) + diag["P_mag_W"] * g_mag / max(np.sum(g_mag * dV), 1e-9)

    U_w, T_j_C = diag["U_avg"], p.T_j_in - 273.15
    A, b = lil_matrix((nr * nz, nr * nz)), np.zeros(nr * nz)
    idx = lambda i, j: i * nz + j

    for i in range(nr):
        for j in range(nz):
            k = idx(i, j)
            if i == nr - 1:
                A[k, k] = k_eff / dr + U_w; A[k, idx(i - 1, j)] = -k_eff / dr; b[k] = U_w * T_j_C
            elif j == 0:
                A[k, k] = k_eff / dz + U_w; A[k, idx(i, j + 1)] = -k_eff / dz; b[k] = U_w * T_j_C
            elif j == nz - 1:
                A[k, k] = 1.0; A[k, idx(i, j - 1)] = -1.0
            elif i == 0:
                A[k, k] = 1.0; A[k, idx(1, j)] = -1.0
            else:
                ri = r[i]
                crp, crm, cz = k_eff * (ri + 0.5 * dr) / (ri * dr**2), k_eff * (ri - 0.5 * dr) / (ri * dr**2), k_eff / (dz**2)
                A[k, k] = crp + crm + 2 * cz; A[k, idx(i + 1, j)] = -crp; A[k, idx(i - 1, j)] = -crm; A[k, idx(i, j + 1)] = -cz; A[k, idx(i, j - 1)] = -cz
                b[k] = q_visc[i, j]
    return r, z, spsolve(A.tocsr(), b).reshape((nr, nz)), q_visc, k_eff


def train_2d_axisymmetric_pinn(p: VisiMixExtendedParams, diag: dict, r, z, T_fd, q_visc, k_eff, epochs: int = 350):
    if not HAS_TORCH:
        return None, None
    torch.manual_seed(42)
    R, H, T_j_C, U_w = float(r[-1]), float(z[-1]), p.T_j_in - 273.15, diag["U_avg"]
    T_scale = max(float(np.max(T_fd) - T_j_C), 1.0)

    model, backend = None, "PyTorch PINN"
    if HAS_PINNFACTORY:
        try:
            cand = PF_PINN(PF_NeuralNetwork(num_inputs=2, num_outputs=1, num_layers=3, num_neurons=32))
            out_test = cand(torch.zeros((2, 2), dtype=torch.float32))
            if out_test.shape == (2, 1):
                model, backend = cand, "PINNeAPPle / pinnfactory"
        except Exception:
            model = None

    if model is None:
        model = nn.Sequential(
            nn.Linear(2, 32), nn.Tanh(),
            nn.Linear(32, 32), nn.Tanh(),
            nn.Linear(32, 32), nn.Tanh(),
            nn.Linear(32, 1),
        )

    RR, ZZ = np.meshgrid(r / R, z / H, indexing="ij")
    pts_int = torch.tensor(np.column_stack([RR[1:-1, 1:-1].ravel(), ZZ[1:-1, 1:-1].ravel()]), dtype=torch.float32, requires_grad=True)
    q_int = torch.tensor(q_visc[1:-1, 1:-1].ravel(), dtype=torch.float32).unsqueeze(1)
    r_phys = torch.clamp(pts_int[:, 0:1] * R, min=1e-4)
    pts_wall = torch.tensor(np.column_stack([np.ones(len(z)), z / H]), dtype=torch.float32, requires_grad=True)
    pts_bot = torch.tensor(np.column_stack([r / R, np.zeros(len(r))]), dtype=torch.float32, requires_grad=True)
    pts_top = torch.tensor(np.column_stack([r / R, np.ones(len(r))]), dtype=torch.float32, requires_grad=True)
    pts_sym = torch.tensor(np.column_stack([np.zeros(len(z)), z / H]), dtype=torch.float32, requires_grad=True)

    opt = torch.optim.Adam(model.parameters(), lr=8e-3)
    q_norm = max(float(np.max(q_visc)), 1.0)
    bc_norm = max(U_w * T_scale, 1.0)

    for _ in range(epochs):
        opt.zero_grad()
        T = T_j_C + T_scale * model(pts_int)
        g1 = torch.autograd.grad(T, pts_int, torch.ones_like(T), create_graph=True)[0]
        dT_dr, dT_dz = g1[:, 0:1] / R, g1[:, 1:2] / H
        d2r = torch.autograd.grad(dT_dr, pts_int, torch.ones_like(dT_dr), create_graph=True)[0][:, 0:1] / R
        d2z = torch.autograd.grad(dT_dz, pts_int, torch.ones_like(dT_dz), create_graph=True)[0][:, 1:2] / H
        loss_pde = torch.mean(((-k_eff * (d2r + dT_dr / r_phys + d2z) - q_int) / q_norm) ** 2)

        Tw = T_j_C + T_scale * model(pts_wall)
        dTw = torch.autograd.grad(Tw, pts_wall, torch.ones_like(Tw), create_graph=True)[0][:, 0:1] / R
        Tb = T_j_C + T_scale * model(pts_bot)
        dTb = torch.autograd.grad(Tb, pts_bot, torch.ones_like(Tb), create_graph=True)[0][:, 1:2] / H
        dTt = torch.autograd.grad(model(pts_top), pts_top, torch.ones((len(r), 1)), create_graph=True)[0][:, 1:2]
        dTs = torch.autograd.grad(model(pts_sym), pts_sym, torch.ones((len(z), 1)), create_graph=True)[0][:, 0:1]
        loss_bc = (
            torch.mean(((k_eff * dTw + U_w * (Tw - T_j_C)) / bc_norm) ** 2)
            + torch.mean(((-k_eff * dTb + U_w * (Tb - T_j_C)) / bc_norm) ** 2)
            + torch.mean(dTt**2)
            + torch.mean(dTs**2)
        )
        (loss_pde + 5.0 * loss_bc).backward()
        opt.step()

    with torch.no_grad():
        T_pinn = (T_j_C + T_scale * model(torch.tensor(np.column_stack([RR.ravel(), ZZ.ravel()]), dtype=torch.float32))).numpy().reshape(RR.shape)
    return T_pinn, {"backend": backend, "rel_l2_pct": float(np.linalg.norm(T_pinn - T_fd) / max(np.linalg.norm(T_fd), 1e-6)) * 100.0}


def fmt_blend(val: float, t_end: float) -> str:
    return f"{val:.2f} s" if not np.isnan(val) else f"> {t_end:.0f} s"


def format_text_report(p: VisiMixExtendedParams, d: dict, m: dict, t_end: float) -> str:
    dlvo = d["dlvo"]
    return "\n".join([
        "=" * 78,
        "GMP DUAL BOTTOM-MOUNT MIXER - HIGH-RES VISIMIX & SCIML REPORT (v3.1)",
        "=" * 78,
        f"Mesh    : {m['N_comp']} compartments ({m['Nr']}r x {m['Nz']}z + Z0) | fluids={m['used_fluids']}",
        f"Vessel  : {p.V_total*1000:.1f} L | T = {p.T_tank:.2f} m | H = {d['H_liq']:.2f} m | Baffles = {p.n_baffles}",
        f"Speeds  : Magnetic = {p.N_mag_rpm:.0f} RPM | Rotor-Stator = {p.N_rs_rpm:.0f} RPM",
        "",
        "[1] MECHANICAL & DIMENSIONLESS",
        f"  Total Power: {d['P_tot_W']:.1f} W ({d['P_per_V_kW_m3']:.2f} kW/m3 | {d['P_per_m_W_kg']:.2f} W/kg)",
        f"  Mag Mixer  : {d['P_mag_W']:.1f} W | Torque {d['M_mag_Nm']:.2f} N-m | Tip {d['v_tip_mag']:.2f} m/s | Re {d['Re_mag']:.0f} ({d['regime_mag']})",
        f"  Rotor-Stat : {d['P_rs_W']:.1f} W | Torque {d['M_rs_Nm']:.2f} N-m | Tip {d['v_tip_rs']:.2f} m/s | Re {d['Re_rs']:.0f} ({d['regime_rs']})",
        "",
        "[2] VELOCITIES, TURBULENCE, VORTEX & MIXING",
        f"  Mixing Type : {d['mixing_type']}",
        f"  Blend Times : t_95 = {fmt_blend(d['t_95_s'], t_end)} | t_99 = {fmt_blend(d['t_99_s'], t_end)}",
        f"  Jets / Swirl: v_jet_mag = {d['v_jet_mag']:.2f} | v_jet_rs = {d['v_jet_rs']:.2f} | v_theta = {d['v_theta']:.2f} m/s",
        f"  Axial (U/D) : {d['v_ax_up']:.3f} / {d['v_ax_down']:.3f} m/s | Wall Vel = {d['v_wall']:.3f} m/s",
        f"  Dissipation : eps_max = {d['eps_max']:.1f} | eps_avg = {d['eps_avg']:.2f} W/kg | eta_min = {d['eta_min_um']:.2f} um",
        f"  Shear Rate  : Max = {d['gamma_max']:.0f} | Avg = {d['gamma_avg']:.1f} | Wall = {d['gamma_wall']:.1f} s-1",
        f"  Dead Zones  : {d['dead_zone_pct']:.1f}% | Cavern Hc/H = {d['H_c_ratio']:.2f}",
        f"  Rankine Vort: Hv = {d['H_v_mm']:.1f} mm ({d['air_entrainment']})",
        "",
        "[3] HEAT TRANSFER, THERMODYNAMICS & MULTIPHASE",
        f"  U_avg / h_in: {d['U_avg']:.1f} / {d['h_in_avg']:.1f} W/(m2-K) | Jacket Q = {d['Q_jacket_W']:.1f} W",
        f"  Shear Spike : +{d['dT_pass_rs_C']:.2f} C | Cavitation Margin = {d['cavitation_margin_kPa']:.1f} kPa | S_gen = {d['S_gen_W_K']:.4f} W/K",
        f"  Emulsion d32: {d['d_32_um']:.2f} um ({d['breakup_regime']})",
        f"  Solids N_js : {d['N_js_rpm']:.0f} RPM (N/Njs = {d['N_over_Njs']:.2f}x) | v_t = {d['v_settling_mm_s']:.2f} mm/s",
        f"  DLVO Status : {dlvo['status']} (Barrier = {dlvo['barrier_kBT']:.1f} kBT | Debye = {dlvo['debye_nm']:.1f} nm | alpha = {dlvo['alpha_agg']:.3f})",
        f"  Mass Resid. : {d['mass_balance_err']:.2e} m3/s | Tracer Err = {d['tracer_mass_err_pct']:.4f} %",
        "=" * 78,
    ])


# ==============================================================================
# 8. STREAMLIT USER INTERFACE
# ==============================================================================
st.set_page_config(page_title="GMP Dual Mixer: High-Res Pseudo-CFD, VisiMix & PBE", layout="wide")
st.title("GMP Dual Bottom-Mount Mixer: High-Resolution Network-of-Zones (v3.1)")
st.caption("Arbitrary N_r × N_z + 1 Pseudo-CFD Compartment DAE (up to 385 zones) • Rankine Vortex • Stokes Streamfunction • Sparse-Jacobian BDF • VisiMix + DLVO • FlowMLLab GP-UQ • PBE • 2D PINN")

with st.sidebar:
    st.header("Mesh Resolution (Compartments)")
    mesh_preset = st.selectbox(
        "Compartment Grid Preset",
        [
            "Standard High-Res: 8 × 12 + 1 (97 zones)",
            "Ultra-Fine Pseudo-CFD: 12 × 18 + 1 (217 zones)",
            "Maximum Resolution: 16 × 24 + 1 (385 zones)",
            "Fast Coarse: 4 × 6 + 1 (25 zones)",
            "Custom (N_r × N_z)",
        ],
    )
    mesh_map = {
        "Fast Coarse: 4 × 6 + 1 (25 zones)": (4, 6),
        "Standard High-Res: 8 × 12 + 1 (97 zones)": (8, 12),
        "Ultra-Fine Pseudo-CFD: 12 × 18 + 1 (217 zones)": (12, 18),
        "Maximum Resolution: 16 × 24 + 1 (385 zones)": (16, 24),
    }
    if mesh_preset == "Custom (N_r × N_z)":
        n_r = st.slider("Radial Rings (N_r)", 2, 16, 8, step=1)
        n_z = st.slider("Axial Layers (N_z)", 3, 24, 12, step=1)
    else:
        n_r, n_z = mesh_map[mesh_preset]
    st.caption(f"Active ODEs: **{2*(n_r*n_z+1)+1}** coupled states ({n_r*n_z+1} compartments)")

    b1, b2 = st.columns(2)
    b1.markdown(f"{'✅' if HAS_FLUIDS else '⚠️'} `fluids`")
    b2.markdown(f"{'✅' if HAS_SKLEARN else '⚠️'} `GP-UQ`")
    b1.markdown(f"{'✅' if (HAS_PINNFACTORY or HAS_TORCH) else '⚠️'} `PINN`")
    b2.markdown("✅ `PBE/TVD`")
    st.divider()

    preset = st.selectbox("Vessel Scale Preset", ["200 L (Clinical)", "20 L (Lab)", "1000 L (Commercial)"])
    p_def = {
        "20 L (Lab)": (20.0, 0.29, 0.065, 0.045, 0.020, 3.0, 0.12, 500, 4500),
        "200 L (Clinical)": (200.0, 0.62, 0.140, 0.085, 0.035, 4.0, 0.35, 350, 3000),
        "1000 L (Commercial)": (1000.0, 1.06, 0.240, 0.140, 0.055, 6.0, 0.90, 220, 2000),
    }[preset]

    with st.expander("1. Vessel & Dual Mixers", expanded=True):
        V_L = st.slider("Batch Volume [L]", 5.0, 2000.0, p_def[0], step=5.0)
        T_tank = st.slider("Tank Diameter T [m]", 0.20, 1.50, p_def[1], step=0.01)
        n_baffles = st.slider("Wall Baffles [-]", 0, 4, 0, step=1)
        off_center = st.slider("Mag Offset (e/T)", 0.0, 0.25, 0.12, step=0.01)
        N_mag_rpm = st.slider("Magnetic Mixer [RPM]", 0, 1000, p_def[7], step=10)
        D_mag = st.slider("Mag Impeller Dia [m]", 0.04, 0.35, p_def[2], step=0.005)
        N_rs_rpm = st.slider("Rotor-Stator [RPM]", 0, 6000, p_def[8], step=50)
        D_rs = st.slider("Rotor Dia [m]", 0.03, 0.20, p_def[3], step=0.005)
        delta_gap_mm = st.slider("R-S Shear Gap [mm]", 0.20, 1.50, 0.50, step=0.05)
        h_stator = st.slider("Stator Height [m]", 0.015, 0.080, p_def[4], step=0.005)

    with st.expander("2. Fluid, Rheology & Thermal Control"):
        rho = st.number_input("Density [kg/m³]", 700.0, 1800.0, 1020.0, step=10.0)
        cp = st.number_input("Specific Heat cp [J/(kg·K)]", 1500.0, 4500.0, 3950.0, step=50.0)
        tau_y = st.slider("Yield Stress τ_y [Pa]", 0.0, 25.0, 1.5, step=0.25)
        K_ref = st.slider("Consistency K [Pa·sⁿ]", 0.001, 5.0, 0.35, step=0.05)
        n_flow = st.slider("Flow Index n [-]", 0.30, 1.20, 0.72, step=0.02)
        E_a_kJ = st.slider("Activation Energy E_a [kJ/mol]", 0.0, 50.0, 18.0, step=1.0)
        T_init_C = st.slider("Initial Batch Temp [°C]", 5.0, 70.0, 25.0, step=1.0)
        T_j_in_C = st.slider("Jacket Coolant Inlet [°C]", 0.0, 60.0, 15.0, step=1.0)
        m_dot_j = st.slider("Jacket Flow [kg/s]", 0.05, 2.00, p_def[6], step=0.05)
        h_jacket = st.slider("Jacket Film Coeff h_j [W/(m²·K)]", 500.0, 5000.0, 2200.0, step=100.0)
        P_head_bar = st.slider("Headspace Pressure [bar abs]", 0.20, 3.00, 1.01, step=0.05)
        t_end_s = st.slider("Simulation Horizon [s]", 60, 600, 240, step=30)

    with st.expander("3. Multiphase & DLVO"):
        sigma_mN = st.slider("Interfacial Tension σ [mN/m]", 1.0, 60.0, 15.0, step=1.0)
        phi_disp = st.slider("Dispersed Fraction φ [-]", 0.01, 0.40, 0.10, step=0.01)
        mu_disp_cP = st.slider("Dispersed Viscosity [cP]", 1.0, 200.0, 30.0, step=5.0)
        d_part_um = st.slider("Mean Solid Size [μm]", 10.0, 500.0, 100.0, step=10.0)
        w_solid_pct = st.slider("Solid Loading [wt%]", 0.0, 30.0, 5.0, step=1.0)
        zeta_mV = st.slider("Zeta Potential ζ [mV]", -60.0, 60.0, -28.0, step=2.0)

if D_mag >= 0.75 * T_tank or D_rs >= 0.50 * T_tank:
    st.warning("Geometry Check: Impeller or rotor diameter is unusually large relative to tank diameter T.")

params = VisiMixExtendedParams(
    n_r=n_r, n_z=n_z, V_total=V_L / 1000.0, T_tank=T_tank, P_headspace=P_head_bar * 1e5,
    n_baffles=n_baffles, off_center_ratio=off_center, D_mag=D_mag, N_mag_rpm=float(N_mag_rpm),
    D_rs=D_rs, delta_gap=delta_gap_mm / 1000.0, h_stator=h_stator, N_rs_rpm=float(N_rs_rpm),
    rho=rho, cp=cp, tau_y_ref=tau_y, K_ref=K_ref, n_flow=n_flow, E_a=E_a_kJ * 1000.0,
    T_init=T_init_C + 273.15, T_j_in=T_j_in_C + 273.15, m_dot_j=m_dot_j, h_jacket=h_jacket,
    t_wall=p_def[5] / 1000.0, sigma_int=sigma_mN / 1000.0, phi_disp=phi_disp,
    mu_disp=mu_disp_cP / 1000.0, d_particle=d_part_um * 1e-6,
    w_solid_frac=w_solid_pct / 100.0, zeta_mV=zeta_mV,
)

with st.spinner(f"Solving sparse-Jacobian {n_r*n_z+1}-compartment DAE..."):
    t_arr, y_arr, t_sub, mu_g_sub, mu_b_sub, s_gen_sub, cav_sub, diag, mesh = run_cached_dae(dataclasses.asdict(params), float(t_end_s))

c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("Compartments", f"{mesh['N_comp']} ({n_r}×{n_z}+1)")
c2.metric("95% Blend Time (t₉₅)", fmt_blend(diag["t_95_s"], float(t_end_s)))
c3.metric("Rankine Vortex (Hᵥ)", f"{diag['H_v_mm']:.0f} mm", delta=diag["air_entrainment"].split(" (")[0], delta_color="normal" if "LOW" in diag["air_entrainment"] else "inverse")
c4.metric("Shear-Gap Spike (ΔT)", f"+{diag['dT_pass_rs_C']:.2f} °C")
c5.metric("Dead Zone Volume", f"{diag['dead_zone_pct']:.1f}%", delta="Safe" if diag["dead_zone_pct"] < 5 else "Stagnant", delta_color="normal" if diag["dead_zone_pct"] < 5 else "inverse")
c6.metric("Cavitation Margin", f"{diag['cavitation_margin_kPa']:.1f} kPa", delta="Safe" if diag["cavitation_margin_kPa"] > 15 else "Risk", delta_color="normal" if diag["cavitation_margin_kPa"] > 15 else "inverse")

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1. Live 2D Pseudo-CFD Field",
    "2. VisiMix + DLVO Report",
    "3. FlowMLLab GP-UQ Scale-Up",
    "4. PBE (pbepack vs TVD)",
    "5. 2D PINN & V&V Gates",
])

# ==============================================================================
# TAB 1: LIVE 2D PSEUDO-CFD SVG + TRANSIENT TRAJECTORIES
# ==============================================================================
with tab1:
    ctrl1, ctrl2 = st.columns([1, 2])
    with ctrl1:
        field_choice = st.selectbox("2D Cross-Section Field", ["Temperature", "Tracer Concentration", "Fluid Velocity", "Shear Rate", "Energy Dissipation (log10)"])
    with ctrl2:
        t_idx = st.select_slider(
            "Scrub Batch Time [s]",
            options=list(range(len(t_arr))),
            value=len(t_arr) - 1,
            format_func=lambda idx: f"{t_arr[idx]:.1f} s",
        )

    N_comp = mesh["N_comp"]
    t_cur = float(t_arr[t_idx])
    T_cur_C = y_arr[0:N_comp, t_idx] - 273.15
    T_j_cur_C = float(y_arr[N_comp, t_idx] - 273.15)
    C_cur = y_arr[N_comp + 1 :, t_idx]

    # Live instantaneous diagnostics at scrubbed timestamp
    diag_cur = compute_visimix_diagnostics(t_arr[: max(t_idx + 1, 2)], y_arr[:, : max(t_idx + 1, 2)], params, mesh)

    if field_choice == "Temperature":
        f2d, z0_v, unit, cm = T_cur_C[1:].reshape((n_r, n_z)), float(T_cur_C[0]), "°C", "RdYlBu_r"
    elif field_choice == "Tracer Concentration":
        f2d, z0_v, unit, cm = C_cur[1:].reshape((n_r, n_z)), float(C_cur[0]), "C/C_eq", "viridis"
    elif field_choice == "Fluid Velocity":
        f2d, z0_v, unit, cm = diag_cur["v_mag_2d"], float(diag_cur["v_zones"][0]), "m/s", "plasma"
    elif field_choice == "Shear Rate":
        f2d, z0_v, unit, cm = diag_cur["gamma_zones"][1:].reshape((n_r, n_z)), float(diag_cur["gamma_zones"][0]), "1/s", "inferno"
    else:
        f2d, z0_v, unit, cm = np.log10(np.maximum(diag_cur["eps_zones"][1:], 1e-6)).reshape((n_r, n_z)), float(np.log10(max(diag_cur["eps_zones"][0], 1e-6))), "log10 W/kg", "magma"

    components.html(render_highres_vessel_svg(params, mesh, f2d, z0_v, T_j_cur_C, diag_cur, t_cur, field_choice, unit, cm), height=535, scrolling=False)

    fig, axes = plt.subplots(2, 2, figsize=(13, 7.2))
    T_bulk_all = y_arr[1:N_comp, :] - 273.15
    axes[0, 0].plot(t_arr, y_arr[0, :] - 273.15, "-r", lw=2.0, label="Z0: Shear Gap")
    axes[0, 0].plot(t_arr, np.max(T_bulk_all, axis=0), "--", color="#f97316", label="Bulk Max Cell")
    axes[0, 0].plot(t_arr, np.mean(T_bulk_all, axis=0), "-", color="#2563eb", lw=1.8, label="Bulk Mean")
    axes[0, 0].plot(t_arr, np.min(T_bulk_all, axis=0), ":", color="#0284c7", label="Bulk Min Cell")
    axes[0, 0].plot(t_arr, y_arr[N_comp, :] - 273.15, "--k", label="Jacket Out")
    axes[0, 0].axvline(t_cur, color="#64748b", ls=":", lw=1.2)
    axes[0, 0].set_title(f"Thermal Envelope Across {N_comp} Compartments")
    axes[0, 0].set_xlabel("Time [s]"); axes[0, 0].set_ylabel("Temp [°C]"); axes[0, 0].legend(fontsize=8); axes[0, 0].grid(True, alpha=0.3)

    axes[0, 1].semilogy(t_arr, np.maximum(diag["CoV"], 1e-4), "-b", lw=2.0, label="Global Volume CoV")
    axes[0, 1].axhline(0.05, color="r", ls="--", label="95% Mixed (CoV = 0.05)")
    axes[0, 1].axhline(0.01, color="g", ls=":", label="99% Mixed (CoV = 0.01)")
    axes[0, 1].set_title(f"Macro-Mixing Decay (t₉₅ = {fmt_blend(diag['t_95_s'], float(t_end_s))})")
    axes[0, 1].set_xlabel("Time [s]"); axes[0, 1].set_ylabel("CoV [-]"); axes[0, 1].legend(fontsize=8); axes[0, 1].grid(True, which="both", alpha=0.3)

    axes[1, 0].semilogy(t_sub, mu_g_sub, "-r", lw=1.8, label="Z0: Shear Gap")
    axes[1, 0].semilogy(t_sub, mu_b_sub, "-b", lw=1.8, label="Bulk Average")
    axes[1, 0].set_title("Apparent Viscosity Evolution [cP]")
    axes[1, 0].set_xlabel("Time [s]"); axes[1, 0].set_ylabel("Viscosity [cP]"); axes[1, 0].legend(fontsize=8); axes[1, 0].grid(True, alpha=0.3)

    ax4 = axes[1, 1]; ax4_r = ax4.twinx()
    l1 = ax4.plot(t_sub, s_gen_sub, "-r", label="Entropy Gen [W/K]")
    l2 = ax4_r.plot(t_sub, cav_sub, "--b", label="Cavitation Margin [kPa]")
    ax4.set_title("Thermodynamic Feasibility (2nd Law & Cavitation)")
    ax4.set_xlabel("Time [s]"); ax4.set_ylabel("S_gen [W/K]", color="r"); ax4_r.set_ylabel("Cav Margin [kPa]", color="b")
    ax4.legend(l1 + l2, [l.get_label() for l in (l1 + l2)], fontsize=8); ax4.grid(True, alpha=0.3)

    plt.tight_layout()
    st.pyplot(fig); plt.close(fig)

# ==============================================================================
# TAB 2: VISIMIX + DLVO REPORT
# ==============================================================================
with tab2:
    f1, f2, f3, f4 = st.columns(4)
    f1.info(f"**Mixing Type:** {diag['mixing_type']}")
    (f2.error if "HIGH" in diag["air_entrainment"] else f2.warning if "MODERATE" in diag["air_entrainment"] else f2.success)(f"**Vortex:** {diag['air_entrainment']} (Hv={diag['H_v_mm']:.0f} mm)")
    (f3.warning if diag["N_over_Njs"] < 1.0 else f3.success)(f"**Solids:** {diag['susp_quality']} ({diag['N_over_Njs']:.2f}x Njs)")
    (f4.success if "STABLE" in diag["dlvo"]["status"] and "UNSTABLE" not in diag["dlvo"]["status"] else f4.warning)(f"**DLVO:** {diag['dlvo']['status']} (α={diag['dlvo']['alpha_agg']:.3f})")

    cl, cr = st.columns(2)
    show_df(pd.DataFrame([
        ("Mesh Resolution", f"{mesh['N_comp']} compartments ({n_r}r × {n_z}z + Z0)"),
        ("Geometry Engine", "CalebBell/fluids ASME Torispherical" if mesh["used_fluids"] else "Cylindrical/Dish Fallback"),
        ("Total Shaft Power / P/V", f"{diag['P_tot_W']:.1f} W ({diag['P_per_V_kW_m3']:.2f} kW/m³)"),
        ("Magnetic Mixer (P / M / v_tip)", f"{diag['P_mag_W']:.1f} W | {diag['M_mag_Nm']:.2f} N·m | {diag['v_tip_mag']:.2f} m/s"),
        ("Rotor-Stator (P / M / v_tip)", f"{diag['P_rs_W']:.1f} W | {diag['M_rs_Nm']:.2f} N·m | {diag['v_tip_rs']:.2f} m/s"),
        ("Reynolds (Mag / R-S)", f"{diag['Re_mag']:.0f} ({diag['regime_mag']}) / {diag['Re_rs']:.0f} ({diag['regime_rs']})"),
        ("Jets (Mag / R-S) / Swirl v_θ", f"{diag['v_jet_mag']:.2f} / {diag['v_jet_rs']:.2f} / {diag['v_theta']:.2f} m/s"),
        ("Shear Rate (Max / Avg / Wall)", f"{diag['gamma_max']:.0f} / {diag['gamma_avg']:.1f} / {diag['gamma_wall']:.1f} s⁻¹"),
        ("Shear Stress (Max / Avg / Wall)", f"{diag['tau_max']:.1f} / {diag['tau_avg']:.2f} / {diag['tau_wall']:.2f} Pa"),
    ], columns=["Parameter", "Value"]), container=cl)

    show_df(pd.DataFrame([
        ("Blend Times (t₉₅ / t₉₉)", f"{fmt_blend(diag['t_95_s'], float(t_end_s))} / {fmt_blend(diag['t_99_s'], float(t_end_s))}"),
        ("Dissipation ε (Max / Avg)", f"{diag['eps_max']:.1f} / {diag['eps_avg']:.2f} W/kg ({diag['eps_ratio']:.0f}×)"),
        ("Kolmogorov η (Min / Avg)", f"{diag['eta_min_um']:.2f} / {diag['eta_avg_um']:.1f} μm"),
        ("Rankine Vortex / Cavern Hc/H", f"{diag['H_v_mm']:.1f} mm / {diag['H_c_ratio']:.2f}"),
        ("Overall U / Internal h_in", f"{diag['U_avg']:.1f} / {diag['h_in_avg']:.1f} W/(m²·K)"),
        ("Jacket Cooling / Net Heat", f"{diag['Q_jacket_W']:.1f} W / {diag['net_heat_W']:+.1f} W"),
        ("Emulsion d_max / Sauter d₃₂", f"{diag['d_max_um']:.2f} / {diag['d_32_um']:.2f} μm"),
        ("Zwietering N_js / Settling v_t", f"{diag['N_js_rpm']:.0f} RPM / {diag['v_settling_mm_s']:.2f} mm/s"),
        ("DLVO Debye / Barrier / α_agg", f"{diag['dlvo']['debye_nm']:.1f} nm | {diag['dlvo']['barrier_kBT']:.1f} kBT | {diag['dlvo']['alpha_agg']:.3f}"),
    ], columns=["Parameter", "Value"]), container=cr)

    st.download_button(
        label="Download Full VisiMix-Style Engineering Report (.txt)",
        data=format_text_report(params, diag, mesh, float(t_end_s)),
        file_name=f"gmp_mixer_report_{int(V_L)}L_{mesh['N_comp']}zones.txt",
        mime="text/plain",
    )

# ==============================================================================
# TAB 3: FLOWMLLAB GP-UQ MULTI-SCALE OPTIMIZER
# ==============================================================================
with tab3:
    st.subheader("FlowMLLab-Style GP-UQ Multi-Scale Optimizer (20 L → 200 L → 1000 L)")
    sc1, sc2, sc3 = st.columns(3)
    with sc1:
        ref_mag_20 = st.number_input("20 L Ref Mag Speed [RPM]", 100, 1000, 500, step=25)
        ref_rs_20 = st.number_input("20 L Ref R-S Speed [RPM]", 1000, 6000, 4500, step=100)
        n_lhs = st.slider("LHS DAE Samples / Scale", 10, 26, 14, step=2)
    with sc2:
        w_t95 = st.slider("Weight: Match t₉₅", 0.0, 5.0, 1.0, step=0.5)
        w_dT = st.slider("Weight: Match ΔT_pass", 0.0, 5.0, 1.5, step=0.5)
        w_eta = st.slider("Weight: Match η₀", 0.0, 5.0, 2.0, step=0.5)
    with sc3:
        sweep_res = st.selectbox("Sweep Mesh Density", ["Fast 4×6+1 (25 zones)", "Medium 6×9+1 (55 zones)"])
        min_cav = st.number_input("Min Cavitation Margin [kPa]", 0.0, 100.0, 15.0, step=5.0)
        max_dT_b = st.number_input("Max 3-min Bulk ΔT [°C]", 1.0, 20.0, 5.0, step=1.0)

    if st.button("Train GP-UQ Surrogates & Optimize 200 L / 1000 L", type="primary"):
        sw_nr, sw_nz = (4, 6) if "4×6" in sweep_res else (6, 9)
        scales = get_vessel_scales(params, float(ref_mag_20), float(ref_rs_20), sw_nr, sw_nz)
        weights = {"t_95": w_t95, "dT_pass": w_dT, "eta_0": w_eta}
        constraints = {"min_cav_kPa": min_cav, "min_alpha_cav": 0.75, "max_dT_bulk": max_dT_b}

        prog = st.progress(0.0, text="Evaluating 20 L Reference Baseline...")
        ref_20 = evaluate_setpoint_fast(scales["20L"], ref_mag_20, ref_rs_20)
        targets = {"t_95": ref_20["t_95"], "dT_pass": ref_20["dT_pass"], "eta_0": ref_20["eta_0"]}
        results, surr_store = {"20L": ref_20}, {}

        for idx_s, (name, (mb, rb)) in enumerate([("200L", ((150, 550), (1500, 4200))), ("1000L", ((100, 420), (1000, 3000)))]):
            bp = 0.05 + idx_s * 0.47
            opt_res, mg, rg, maps = run_flowmllab_gp_scaleup(
                scales[name], targets, mb, rb, weights, constraints, n_lhs=n_lhs,
                progress_cb=lambda f, b=bp, nm=name: prog.progress(min(b + f * 0.46, 0.99), text=f"Training {nm} GP-UQ ({int(f*100)}%)..."),
            )
            results[name], surr_store[name] = opt_res, (mg, rg, maps)
        prog.progress(1.0, text="Surrogate Training & Exact-DAE Verification Complete!")

        show_df(pd.DataFrame([
            {"Metric": lbl, "20 L (Ref)": fmt.format(results["20L"][k]), "200 L (Opt)": fmt.format(results["200L"][k]), "1000 L (Opt)": fmt.format(results["1000L"][k])}
            for lbl, k, fmt in [
                ("Mag Speed [RPM]", "N_mag_rpm", "{:.0f}"), ("R-S Speed [RPM]", "N_rs_rpm", "{:.0f}"),
                ("Exact DAE t₉₅ [s]", "t_95", "{:.2f}"), ("Shear-Gap ΔT_pass [°C]", "dT_pass", "+{:.2f}"),
                ("Kolmogorov η₀ [μm]", "eta_0", "{:.2f}"), ("Sauter d₃₂ [μm]", "d_32_um", "{:.2f}"),
                ("Rankine Vortex H_v [mm]", "H_v_mm", "{:.1f}"), ("Dead Zone [%]", "dead_zone_pct", "{:.1f}"),
                ("Cavitation [kPa]", "cav_margin_kPa", "{:.1f}"), ("Turnover [s/pass]", "turnover_s", "{:.1f}"),
                ("Shaft Power [kW]", "P_total_kW", "{:.2f}"),
            ]
        ]))

        st.info(
            f"**FlowMLLab Surrogate Gate (Held-Out Exact DAE Check):** "
            f"200 L GP Error = **{results['200L']['gp_err_pct']:.2f}%** (±2σ = {results['200L']['gp_2sigma_t95']:.2f} s) | "
            f"1000 L GP Error = **{results['1000L']['gp_err_pct']:.2f}%** (±2σ = {results['1000L']['gp_2sigma_t95']:.2f} s)"
        )

        fig_s, ax_s = plt.subplots(2, 2, figsize=(13.5, 9.0))
        for col_i, name in enumerate(["200L", "1000L"]):
            mg, rg, maps = surr_store[name]
            M, R = np.meshgrid(mg, rg)
            opt = results[name]

            ax = ax_s[0, col_i]
            cf = ax.contourf(M, R, np.log10(maps["loss"] + 1e-4), levels=16, cmap="viridis_r", alpha=0.85)
            plt.colorbar(cf, ax=ax, label="log10(Loss)")
            if maps["t_95"].min() < targets["t_95"] < maps["t_95"].max():
                ax.contour(M, R, maps["t_95"], levels=[targets["t_95"]], colors="white", linewidths=1.8)
            if maps["dT_pass"].min() < targets["dT_pass"] < maps["dT_pass"].max():
                ax.contour(M, R, maps["dT_pass"], levels=[targets["dT_pass"]], colors="orange", linewidths=1.8, linestyles="--")
            if maps["eta_0"].min() < targets["eta_0"] < maps["eta_0"].max():
                ax.contour(M, R, maps["eta_0"], levels=[targets["eta_0"]], colors="cyan", linewidths=1.8, linestyles=":")
            if np.any(maps["feasible"] < 0.5):
                ax.contourf(M, R, maps["feasible"], levels=[-0.1, 0.5], colors="none", hatches=["///"], alpha=0.0)
            ax.scatter(opt["X_lhs"][:, 0], opt["X_lhs"][:, 1], c="white", s=22, alpha=0.75, label="LHS Samples")
            ax.scatter([opt["N_mag_rpm"]], [opt["N_rs_rpm"]], color="red", edgecolor="white", s=160, marker="*", zorder=10, label="Verified Optimum")
            ax.set_title(f"{name} GP Surrogate Design Space"); ax.set_xlabel("Mag [RPM]"); ax.set_ylabel("R-S [RPM]"); ax.legend(fontsize=8, loc="lower right")

            ax_u = ax_s[1, col_i]
            cfu = ax_u.contourf(M, R, 2.0 * maps["t_95_std"], levels=16, cmap="magma")
            plt.colorbar(cfu, ax=ax_u, label="±2σ Epistemic Uncertainty in t₉₅ [s]")
            ax_u.scatter(opt["X_lhs"][:, 0], opt["X_lhs"][:, 1], c="cyan", s=20, alpha=0.8)
            ax_u.scatter([opt["N_mag_rpm"]], [opt["N_rs_rpm"]], color="lime", edgecolor="black", s=140, marker="*", zorder=10)
            ax_u.set_title(f"{name} GP Uncertainty Map (UQ)"); ax_u.set_xlabel("Mag [RPM]"); ax_u.set_ylabel("R-S [RPM]")

        plt.tight_layout(); st.pyplot(fig_s); plt.close(fig_s)

# ==============================================================================
# TAB 4: PBE (COARSED FROM FULL N_r x N_z + 1 DAE)
# ==============================================================================
with tab4:
    st.subheader(f"Transient Particle / Droplet Size PBE (Driven by {mesh['N_comp']}-Compartment DAE)")
    p1, p2, p3 = st.columns(3)
    with p1:
        pbe_scheme = st.selectbox("Discretization Scheme", ["Fixed-Pivot (Kumar-Ramkrishna / pbepack)", "High-Res Koren TVD (PBM_Schemes)"])
        use_dlvo = st.checkbox("Couple DLVO α_agg into Coalescence", value=True)
    with p2:
        dv50_init = st.slider("Initial Feed Dv50 [μm]", 15.0, 200.0, 80.0, step=5.0)
        gsd_init = st.slider("Initial Spread (GSD)", 1.2, 2.5, 1.6, step=0.1)
    with p3:
        C_b1 = st.number_input("Breakup C_b1", 0.001, 2.0, 0.04, step=0.01, format="%.3f")
        C_b2 = st.number_input("Breakup Barrier C_b2", 0.05, 2.0, 0.35, step=0.05, format="%.2f")
        C_c1 = st.number_input("Coalescence C_c1", 0.0, 1.0, 0.02, step=0.005, format="%.3f")

    with st.spinner("Integrating PBE..."):
        pbe = run_cached_pbe(dataclasses.asdict(params), t_arr, y_arr, dv50_init, gsd_init, 22, C_b1, C_b2, C_c1, 2.0e9, pbe_scheme, use_dlvo)

    fs = pbe["final_stats"]
    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Final Dv10", f"{fs['Dv10']:.2f} μm"); k2.metric("Final Dv50", f"{fs['Dv50']:.2f} μm")
    k3.metric("Final Dv90", f"{fs['Dv90']:.2f} μm"); k4.metric("Span", f"{fs['Span']:.2f}")
    k5.metric("Sauter d₃₂", f"{fs['d32']:.2f} μm"); k6.metric("Volume Drift", f"{pbe['vol_err_pct']:.4f}%")

    fig_p, ax_p = plt.subplots(1, 3, figsize=(14, 4.3))
    ax_p[0].plot(pbe["t"], pbe["Dv90"], "--r", label="Dv90"); ax_p[0].plot(pbe["t"], pbe["Dv50"], "-b", lw=2.2, label="Dv50"); ax_p[0].plot(pbe["t"], pbe["Dv10"], ":g", label="Dv10")
    ax_p[0].fill_between(pbe["t"], pbe["Dv10"], pbe["Dv90"], color="#93c5fd", alpha=0.22)
    ax_p[0].set_yscale("log"); ax_p[0].set_title("Transient Dv10 / Dv50 / Dv90"); ax_p[0].set_xlabel("Time [s]"); ax_p[0].set_ylabel("Diameter [μm]"); ax_p[0].legend(fontsize=8); ax_p[0].grid(True, which="both", alpha=0.25)

    for idx_t, lbl, col, ls in [(0, "t=0 s", "#94a3b8", "--"), (len(pbe["t"]) // 3, "Mid", "#f59e0b", "-."), (-1, "Final", "#2563eb", "-")]:
        ax_p[1].semilogx(pbe["d_um"], (pbe["phi_bulk"][idx_t] / max(np.sum(pbe["phi_bulk"][idx_t]), 1e-12)) * 100.0, ls=ls, color=col, lw=2.0, label=lbl)
    ax_p[1].set_title("Volume PSD"); ax_p[1].set_xlabel("Diameter [μm]"); ax_p[1].set_ylabel("Vol % / bin"); ax_p[1].legend(fontsize=8); ax_p[1].grid(True, which="both", alpha=0.25)

    ax_p[2].plot(pbe["t"], pbe["Dv50_zones"][:, 0], "-r", lw=2.0, label="Z0 Gap")
    if not np.all(np.isnan(pbe["Dv50_zones"][:, 2])):
        ax_p[2].plot(pbe["t"], pbe["Dv50_zones"][:, 2], "-b", label="Lower Core")
    if not np.all(np.isnan(pbe["Dv50_zones"][:, 5])):
        ax_p[2].plot(pbe["t"], pbe["Dv50_zones"][:, 5], "--k", label="Upper Wall")
    ax_p[2].set_yscale("log"); ax_p[2].set_title("Spatial Dv50 Lag"); ax_p[2].set_xlabel("Time [s]"); ax_p[2].set_ylabel("Dv50 [μm]"); ax_p[2].legend(fontsize=8); ax_p[2].grid(True, which="both", alpha=0.25)
    plt.tight_layout(); st.pyplot(fig_p); plt.close(fig_p)

    pbe_df = pd.DataFrame({
        "Time_s": np.round(pbe["t"], 2), "Dv10_um": np.round(pbe["Dv10"], 3),
        "Dv50_um": np.round(pbe["Dv50"], 3), "Dv90_um": np.round(pbe["Dv90"], 3),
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

# ==============================================================================
# TAB 5: 2D PINN FIELD & AUTOMATED V&V GATES
# ==============================================================================
with tab5:
    st.subheader("2D Axisymmetric Continuous Thermal Field (Sparse FD vs. PINNeAPPle/PyTorch PINN)")
    r_fd, z_fd, T_fd, q_visc_fd, k_eff_fd = solve_2d_axisymmetric_fd(params, diag)

    pinn_epochs = st.slider("PINN Training Epochs (CPU)", 150, 800, 350, step=50)
    run_pinn_btn = st.button("Train 2D Axisymmetric PINN & Compare to FD Reference", type="primary", disabled=not HAS_TORCH)
    if not HAS_TORCH:
        st.info("Install `torch` (and optionally `pinnfactory`) to enable live PINN training. The Sparse FD 2D field is active below.")
    T_pinn, pinn_meta = (train_2d_axisymmetric_pinn(params, diag, r_fd, z_fd, T_fd, q_visc_fd, k_eff_fd, epochs=pinn_epochs) if (run_pinn_btn and HAS_TORCH) else (None, None))

    n_cols = 3 if T_pinn is not None else 1
    fig_2d, ax_2d = plt.subplots(1, n_cols, figsize=(5.2 * n_cols, 4.4))
    if n_cols == 1:
        ax_2d = [ax_2d]
    RR, ZZ = np.meshgrid(r_fd * 1000.0, z_fd * 1000.0, indexing="ij")
    plt.colorbar(ax_2d[0].contourf(RR, ZZ, T_fd, levels=22, cmap="RdYlBu_r"), ax=ax_2d[0], label="Temp [°C]")
    ax_2d[0].set_title(f"Sparse FD Reference (k_eff = {k_eff_fd:.2f})"); ax_2d[0].set_xlabel("r [mm]"); ax_2d[0].set_ylabel("z [mm]")

    if T_pinn is not None:
        plt.colorbar(ax_2d[1].contourf(RR, ZZ, T_pinn, levels=22, cmap="RdYlBu_r"), ax=ax_2d[1], label="Temp [°C]")
        ax_2d[1].set_title(f"{pinn_meta['backend']} (L2 Err = {pinn_meta['rel_l2_pct']:.2f}%)"); ax_2d[1].set_xlabel("r [mm]")
        plt.colorbar(ax_2d[2].contourf(RR, ZZ, np.abs(T_pinn - T_fd), levels=18, cmap="inferno"), ax=ax_2d[2], label="|Error| [°C]")
        ax_2d[2].set_title("Absolute Field Error"); ax_2d[2].set_xlabel("r [mm]")
    plt.tight_layout(); st.pyplot(fig_2d); plt.close(fig_2d)

    st.subheader(f"Automated Physical V&V Gates ({mesh['N_comp']}-Compartment Mesh)")
    smol = run_pbepack_smoluchowski_benchmark()
    vv_rows = [
        ("1. Stokes Streamfunction Mass Conservation (max |ΣQ_in - ΣQ_out|)", f"{diag['mass_balance_err']:.2e} m³/s", "PASS" if diag["mass_balance_err"] < 1e-12 else "FAIL"),
        ("2. Global Tracer Mass Conservation Error", f"{diag['tracer_mass_err_pct']:.4f} %", "PASS" if diag["tracer_mass_err_pct"] < 0.1 else "FAIL"),
        ("3. Second Law Thermodynamic Feasibility (S_gen >= 0)", f"{diag['S_gen_W_K']:.4f} W/K", "PASS" if diag["S_gen_W_K"] >= -1e-9 else "FAIL"),
        ("4. pbepack / Kumar-Ramkrishna Analytical Volume Drift", f"{smol['M1_err_pct']:.6f} %", "PASS" if smol["M1_err_pct"] < 1e-3 else "FAIL"),
        ("5. pbepack Analytical Smoluchowski N(t) Error", f"{smol['N_err_pct']:.3f} %", "PASS" if smol["N_err_pct"] < 1.5 else "WARN"),
    ]
    if pinn_meta is not None:
        vv_rows.append(("6. PINNeAPPle 2D Field vs Sparse FD Relative L2 Error", f"{pinn_meta['rel_l2_pct']:.2f} %", "PASS" if pinn_meta["rel_l2_pct"] < 5.0 else "WARN"))
    show_df(pd.DataFrame(vv_rows, columns=["Physical V&V Gate", "Measured Value", "Status"]))
