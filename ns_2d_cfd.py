import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve, splu


def _build_psi_lu(r: np.ndarray, dr: float, dz: float, nx: int, nz: int):
    """Pre-factorizes the axisymmetric streamfunction Poisson operator once in CSC format."""
    ii, jj = np.meshgrid(np.arange(1, nx - 1), np.arange(1, nz - 1), indexing="ij")
    k_int = (ii * nz + jj).ravel()
    ri = r[ii].ravel()
    crp = ri / ((ri + 0.5 * dr) * dr**2)
    crm = ri / ((ri - 0.5 * dr) * dr**2)
    cz = np.full_like(ri, 1.0 / (dz**2))

    is_bnd = np.ones((nx, nz), dtype=bool)
    is_bnd[1:-1, 1:-1] = False
    k_bnd = np.flatnonzero(is_bnd.ravel())

    rows = np.concatenate([k_int, k_int, k_int, k_int, k_int, k_bnd])
    cols = np.concatenate([k_int, k_int + nz, k_int - nz, k_int + 1, k_int - 1, k_bnd])
    vals = np.concatenate([crp + crm + 2.0 * cz, -crp, -crm, -cz, -cz, np.ones(len(k_bnd))])
    return splu(coo_matrix((vals, (rows, cols)), shape=(nx * nz, nx * nz)).tocsc())


def _solve_implicit_cyl_transport(
    phi_old: np.ndarray,
    ur: np.ndarray,
    uz: np.ndarray,
    nu_eff: np.ndarray,
    r: np.ndarray,
    dr: float,
    dz: float,
    dt: float,
    rhs_source: np.ndarray,
    extra_diag: np.ndarray,
    top_neumann: bool,
    bnd_vals: np.ndarray,
) -> np.ndarray:
    """
    Vectorized implicit upwind M-matrix step for cylindrical azimuthal transport:
      (phi - phi_old)/dt + ur*dphi/dr + uz*dphi/dz
        - (1/r)*d/dr(r*nu*dphi/dr) - d/dz(nu*dphi/dz) + (nu/r^2 + extra_diag)*phi = rhs_source
    Strictly diagonally dominant -> unconditionally stable across Laminar & Turbulent Re.
    """
    nx, nz = phi_old.shape
    ii, jj = np.meshgrid(np.arange(1, nx - 1), np.arange(1, nz - 1), indexing="ij")
    k_int = (ii * nz + jj).ravel()

    ri = r[ii].ravel()
    u_r = ur[1:-1, 1:-1].ravel()
    u_z = uz[1:-1, 1:-1].ravel()

    nu_c = nu_eff[1:-1, 1:-1].ravel()
    nu_rp = 0.5 * (nu_eff[1:-1, 1:-1] + nu_eff[2:, 1:-1]).ravel()
    nu_rm = 0.5 * (nu_eff[1:-1, 1:-1] + nu_eff[:-2, 1:-1]).ravel()
    nu_zp = 0.5 * (nu_eff[1:-1, 1:-1] + nu_eff[1:-1, 2:]).ravel()
    nu_zm = 0.5 * (nu_eff[1:-1, 1:-1] + nu_eff[1:-1, :-2]).ravel()

    a_rp = nu_rp * (ri + 0.5 * dr) / (ri * dr**2) + np.maximum(-u_r, 0.0) / dr
    a_rm = nu_rm * (ri - 0.5 * dr) / (ri * dr**2) + np.maximum(u_r, 0.0) / dr
    a_zp = nu_zp / (dz**2) + np.maximum(-u_z, 0.0) / dz
    a_zm = nu_zm / (dz**2) + np.maximum(u_z, 0.0) / dz
    a_p = (
        (1.0 / dt)
        + a_rp
        + a_rm
        + a_zp
        + a_zm
        + nu_c / (ri**2)
        + np.maximum(extra_diag[1:-1, 1:-1].ravel(), 0.0)
    )

    b = np.zeros(nx * nz)
    b[k_int] = phi_old[1:-1, 1:-1].ravel() / dt + rhs_source[1:-1, 1:-1].ravel()

    # Exact disjoint partition of all boundary nodes
    m_bot = np.zeros((nx, nz), dtype=bool)
    m_bot[:, 0] = True
    m_wall = np.zeros((nx, nz), dtype=bool)
    m_wall[-1, 1:] = True
    m_top = np.zeros((nx, nz), dtype=bool)
    m_top[:-1, -1] = True
    m_axis = np.zeros((nx, nz), dtype=bool)
    m_axis[0, 1:-1] = True

    k_dir = np.flatnonzero(
        (m_bot | m_wall | m_axis | (np.zeros_like(m_top) if top_neumann else m_top)).ravel()
    )
    b[k_dir] = bnd_vals.ravel()[k_dir]

    rows = [k_int, k_int, k_int, k_int, k_int, k_dir]
    cols = [k_int, k_int + nz, k_int - nz, k_int + 1, k_int - 1, k_dir]
    vals = [a_p, -a_rp, -a_rm, -a_zp, -a_zm, np.ones(len(k_dir))]

    if top_neumann:
        k_top = np.flatnonzero(m_top.ravel())
        k_top_int = k_top[k_top >= nz]
        k_top_ax = k_top[k_top < nz]
        rows.extend([k_top_int, k_top_int, k_top_ax])
        cols.extend([k_top_int, k_top_int - 1, k_top_ax])
        vals.extend([np.ones(len(k_top_int)), -np.ones(len(k_top_int)), np.ones(len(k_top_ax))])
        b[k_top_int] = 0.0
        b[k_top_ax] = 0.0

    A = coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(nx * nz, nx * nz),
    ).tocsr()
    return spsolve(A, b).reshape((nx, nz))


def _solve_ns_energy_transient(
    ur: np.ndarray,
    uz: np.ndarray,
    k_eff: np.ndarray,
    q_visc: np.ndarray,
    r: np.ndarray,
    dr: float,
    dz: float,
    rho: float,
    cp: float,
    U_w: float,
    T_init_C: float,
    T_j_avg_C: float,
    t_end_s: float,
    n_steps: int = 16,
) -> np.ndarray:
    """
    Transient implicit Backward-Euler 2D axisymmetric energy solver from t = 0 to t = t_end_s
    with Robin jacket cooling on bottom dish & outer wall, adiabatic top & symmetry axis.
    Matches Tab 1's exact finite-time batch horizon.
    """
    nx, nz = ur.shape
    dt_T = max(float(t_end_s) / n_steps, 0.5)
    rcp = rho * cp

    ii, jj = np.meshgrid(np.arange(1, nx - 1), np.arange(1, nz - 1), indexing="ij")
    k_int = (ii * nz + jj).ravel()
    ri = r[ii].ravel()

    k_rp = 0.5 * (k_eff[1:-1, 1:-1] + k_eff[2:, 1:-1]).ravel()
    k_rm = 0.5 * (k_eff[1:-1, 1:-1] + k_eff[:-2, 1:-1]).ravel()
    k_zp = 0.5 * (k_eff[1:-1, 1:-1] + k_eff[1:-1, 2:]).ravel()
    k_zm = 0.5 * (k_eff[1:-1, 1:-1] + k_eff[1:-1, :-2]).ravel()

    u_r = ur[1:-1, 1:-1].ravel()
    u_z = uz[1:-1, 1:-1].ravel()
    a_rp = k_rp * (ri + 0.5 * dr) / (ri * dr**2) + rcp * np.maximum(-u_r, 0.0) / dr
    a_rm = k_rm * (ri - 0.5 * dr) / (ri * dr**2) + rcp * np.maximum(u_r, 0.0) / dr
    a_zp = k_zp / (dz**2) + rcp * np.maximum(-u_z, 0.0) / dz
    a_zm = k_zm / (dz**2) + rcp * np.maximum(u_z, 0.0) / dz
    a_p = (rcp / dt_T) + a_rp + a_rm + a_zp + a_zm

    # Disjoint boundary sets
    k_bot = np.arange(nx) * nz
    k_eff_bot = k_eff[:, 0]
    k_wall = (nx - 1) * nz + np.arange(1, nz)
    k_eff_wall = k_eff[-1, 1:]
    k_top = np.arange(0, nx - 1) * nz + (nz - 1)
    k_axis = np.arange(1, nz - 1)

    rows = [
        k_int, k_int, k_int, k_int, k_int,
        k_bot, k_bot, k_wall, k_wall, k_top, k_top, k_axis, k_axis,
    ]
    cols = [
        k_int, k_int + nz, k_int - nz, k_int + 1, k_int - 1,
        k_bot, k_bot + 1, k_wall, k_wall - nz, k_top, k_top - 1, k_axis, k_axis + nz,
    ]
    vals = [
        a_p, -a_rp, -a_rm, -a_zp, -a_zm,
        k_eff_bot / dz + U_w, -k_eff_bot / dz,
        k_eff_wall / dr + U_w, -k_eff_wall / dr,
        np.ones(len(k_top)), -np.ones(len(k_top)),
        np.ones(len(k_axis)), -np.ones(len(k_axis)),
    ]

    lu_T = splu(
        coo_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
            shape=(nx * nz, nx * nz),
        ).tocsc()
    )
    T_C = np.full((nx, nz), float(T_init_C))
    q_int = q_visc[1:-1, 1:-1].ravel()

    for _ in range(n_steps):
        b = np.zeros(nx * nz)
        b[k_int] = (rcp / dt_T) * T_C[1:-1, 1:-1].ravel() + q_int
        b[k_bot] = U_w * T_j_avg_C
        b[k_wall] = U_w * T_j_avg_C
        T_C = lu_T.solve(b).reshape((nx, nz))

    return T_C


def solve_2d_navier_stokes_cfd(
    p,
    m: dict,
    diag_scalars: dict,
    apparent_viscosity_fn,
    T_init_2d_C: np.ndarray,
    t_end_s: float,
    T_j_avg_C: float,
    flow_mode: str = "Auto (Laminar / Turbulent RANS)",
    n_iter: int = 90,
) -> dict:
    """
    Solves coupled 2D Axisymmetric Swirling Navier-Stokes (psi-omega-v_theta) +
    Herschel-Bulkley non-Newtonian viscosity + Laminar/Turbulent RANS closure +
    Transient 2D Convective-Diffusive Energy on an (N_r + 2) x (N_z + 2) node grid
    whose interior slice [1:-1, 1:-1] maps 1-to-1 onto Tab 1's (N_r x N_z) compartments.
    """
    Nr, Nz = m["Nr"], m["Nz"]
    nx, nz = Nr + 2, Nz + 2
    R, H = float(m["R"]), float(m["H_liq"])
    n_iter = max(int(n_iter), 1)

    r = np.linspace(0.0, R, nx)
    z = np.linspace(0.0, H, nz)
    dr, dz = r[1] - r[0], z[1] - z[0]
    RR, ZZ = np.meshgrid(r, z, indexing="ij")
    r_safe = np.maximum(RR, 0.5 * dr)
    dV_cyl = 2.0 * np.pi * r_safe * dr * dz

    psi_lu = _build_psi_lu(r, dr, dz, nx, nz)

    # --- Physical Impeller Momentum Forcing ---
    z_imp = 0.10 * H
    r_imp_max = max(0.55 * p.D_mag, 0.30 * R)
    sig_r_imp = max(0.18 * R, dr)
    sig_z_imp = max(0.10 * H, dz)

    # 1. Azimuthal torque source S_theta [m/s^2] matching shaft torque
    g_swirl = np.exp(-((ZZ - z_imp) / sig_z_imp) ** 2) * np.exp(-((RR - 0.5 * r_imp_max) / sig_r_imp) ** 2)
    g_swirl[0, :] = 0.0
    g_swirl[-1, :] = 0.0
    g_swirl[:, 0] = 0.0
    M_drive = diag_scalars["M_mag_Nm"] + 0.30 * diag_scalars["M_rs_Nm"]
    S_theta_imp = (
        (M_drive / max(float(np.sum(p.rho * RR * g_swirl * dV_cyl)), 1e-9)) * g_swirl
        if M_drive > 1e-9
        else np.zeros((nx, nz))
    )

    # 2. Monotonic bottom-discharge radial jet f_r(r, z) -> negative df_r/dz in bulk (grid-independent)
    Q_mag_est = diag_scalars["v_jet_mag"] * (np.pi * p.D_mag * p.blade_width_mag)
    Q_rs_est = diag_scalars["v_jet_rs"] * (np.pi * p.D_rs * p.h_stator * p.stator_open_frac)
    F_rad_total = p.rho * (Q_mag_est * diag_scalars["v_jet_mag"] + 0.40 * Q_rs_est * diag_scalars["v_jet_rs"])
    g_rad = np.exp(-((ZZ / max(0.16 * H, 1.2 * dz)) ** 2)) * np.sin(np.pi * np.clip(RR / R, 0.0, 1.0))
    g_rad[0, :] = 0.0
    g_rad[-1, :] = 0.0
    f_r_imp = (
        (F_rad_total / max(float(np.sum(p.rho * g_rad * dV_cyl)), 1e-9)) * g_rad
        if F_rad_total > 1e-9
        else np.zeros((nx, nz))
    )
    S_omega_imp = np.gradient(f_r_imp, dz, axis=1)
    S_omega_imp[:, 0] = 0.0
    S_omega_imp[:, -1] = 0.0

    # Baffle annular drag + off-center swirl damping [1/m]
    W_b = p.baffle_width_ratio * p.T_tank
    C_baff_field = np.where(RR >= (R - max(W_b, dr)), (p.n_baffles * 1.8) / (4.0 * np.pi * r_safe), 0.0)
    C_off_field = (0.008 * (p.off_center_ratio / 0.15) / max(R, 1e-3)) if p.off_center_ratio > 0 else 0.0

    # Van Driest damped Prandtl mixing length l_mix(r, z)
    d_wall = np.minimum(R - RR, ZZ)
    l_mix = np.minimum(0.41 * np.maximum(d_wall, 0.0), 0.085 * p.T_tank)
    C_smag = 0.22

    Re_eff_sys = max(diag_scalars["Re_mag"], 0.35 * diag_scalars["Re_rs"])
    if "Laminar" in flow_mode and "Auto" not in flow_mode:
        f_turb = 0.0
        active_regime = "Forced Laminar (ν_t = 0)"
    elif "Turbulent" in flow_mode and "Auto" not in flow_mode:
        f_turb = 1.0
        active_regime = "Forced Turbulent RANS (Mixing-Length + Van Driest)"
    else:
        f_turb = float((Re_eff_sys**2) / (Re_eff_sys**2 + 200.0**2))
        if Re_eff_sys < 10.0:
            active_regime = f"Auto: Laminar (Re = {Re_eff_sys:.1f}, f_turb = {f_turb:.3f})"
        elif Re_eff_sys < 1e4:
            active_regime = f"Auto: Transitional RANS (Re = {Re_eff_sys:.0f}, f_turb = {f_turb:.2f})"
        else:
            active_regime = f"Auto: Fully Turbulent RANS (Re = {Re_eff_sys:.0f}, f_turb = {f_turb:.2f})"

    # Initialize fields (seed T_K from Tab 1's 2D thermal field for realistic wall-cooling viscosity)
    psi = np.zeros((nx, nz))
    omega = np.zeros((nx, nz))
    v_th = np.zeros((nx, nz))
    ur = np.zeros((nx, nz))
    uz = np.zeros((nx, nz))
    T_K = np.full((nx, nz), diag_scalars["T_bulk_C"] + 273.15)
    if T_init_2d_C is not None and T_init_2d_C.shape == (Nr, Nz):
        T_K[1:-1, 1:-1] = T_init_2d_C + 273.15
        T_K[0, :] = T_K[1, :]
        T_K[-1, :] = T_K[-2, :]
        T_K[:, 0] = T_K[:, 1]
        T_K[:, -1] = T_K[:, -2]

    zeros_bnd = np.zeros((nx, nz))
    res_hist = []
    v_cap = max(0.85 * diag_scalars["v_tip_mag"], 0.30 * diag_scalars["v_tip_rs"], 0.25)

    for it in range(n_iter):
        dur_dr = np.gradient(ur, dr, axis=0)
        dur_dz = np.gradient(ur, dz, axis=1)
        duz_dr = np.gradient(uz, dr, axis=0)
        duz_dz = np.gradient(uz, dz, axis=1)
        dvth_dr = np.gradient(v_th, dr, axis=0)
        dvth_dz = np.gradient(v_th, dz, axis=1)

        gamma_dot = np.sqrt(
            np.maximum(
                2.0
                * (
                    dur_dr**2
                    + duz_dz**2
                    + (ur / r_safe) ** 2
                    + 0.5 * (dur_dz + duz_dr) ** 2
                    + 0.5 * (dvth_dr - v_th / r_safe) ** 2
                    + 0.5 * dvth_dz**2
                ),
                1e-6,
            )
        )

        nu_lam = apparent_viscosity_fn(gamma_dot, T_K, p) / p.rho
        nu_t = f_turb * ((C_smag * l_mix) ** 2) * gamma_dot
        nu_eff = nu_lam + nu_t

        u_max = max(float(np.max(np.hypot(ur, uz))), 0.15)
        dt = float(np.clip(0.35 * min(dr, dz) / u_max, 0.005, 0.08))

        # Swirl momentum step
        extra_vth = np.maximum(ur / r_safe, 0.0) + (C_baff_field + C_off_field) * np.abs(v_th)
        rhs_vth = S_theta_imp + np.maximum(-ur / r_safe, 0.0) * v_th
        v_th_new = np.clip(
            _solve_implicit_cyl_transport(
                v_th, ur, uz, nu_eff, r, dr, dz, dt, rhs_vth, extra_vth, True, zeros_bnd
            ),
            -v_cap,
            v_cap,
        )

        # Azimuthal vorticity step with Thom's no-slip wall BCs
        centrif_src = np.gradient(v_th_new**2, dz, axis=1) / r_safe
        extra_om = np.maximum(-ur / r_safe, 0.0)
        rhs_om = S_omega_imp + centrif_src + np.maximum(ur / r_safe, 0.0) * omega

        om_bnd = np.zeros((nx, nz))
        om_bnd[-1, 1:-1] = -2.0 * psi[-2, 1:-1] / (R * dr**2)
        om_bnd[1:-1, 0] = -2.0 * psi[1:-1, 1] / (r[1:-1] * dz**2)
        om_bnd = 0.5 * omega + 0.5 * om_bnd
        om_bnd[0, :] = 0.0
        om_bnd[:, -1] = 0.0

        om_new = _solve_implicit_cyl_transport(
            omega, ur, uz, nu_eff, r, dr, dz, dt, rhs_om, extra_om, False, om_bnd
        )

        # Streamfunction Poisson solve
        rhs_psi = np.zeros((nx, nz))
        rhs_psi[1:-1, 1:-1] = r[1:-1, None] * om_new[1:-1, 1:-1]
        psi_new = psi_lu.solve(rhs_psi.ravel()).reshape((nx, nz))

        omega = 0.65 * omega + 0.35 * om_new
        psi = 0.65 * psi + 0.35 * psi_new
        v_th = 0.70 * v_th + 0.30 * v_th_new

        # Recover divergence-free velocities with exact axis L'Hopital & free-surface stencils
        ur_new = np.zeros((nx, nz))
        uz_new = np.zeros((nx, nz))
        ur_new[1:-1, 1:-1] = -(psi[1:-1, 2:] - psi[1:-1, :-2]) / (2.0 * dz * r[1:-1, None])
        uz_new[1:-1, 1:-1] = (psi[2:, 1:-1] - psi[:-2, 1:-1]) / (2.0 * dr * r[1:-1, None])
        uz_new[0, 1:-1] = 2.0 * psi[1, 1:-1] / (dr**2)
        ur_new[1:-1, -1] = psi[1:-1, -2] / (dz * r[1:-1])

        denom_u = float(np.linalg.norm(ur_new) + np.linalg.norm(uz_new))
        diff = float(np.linalg.norm(ur_new - ur) + np.linalg.norm(uz_new - uz)) / max(denom_u, 1e-6)
        res_hist.append(diff)
        ur, uz = ur_new, uz_new
        if it >= 15 and (diff < 1e-4 or denom_u < 1e-9):
            break

    # Final local dissipation & Transient 2D Energy Equation (matched to t_end_s)
    P_tot = diag_scalars["P_tot_W"]
    if P_tot > 1e-6:
        q_raw = p.rho * nu_eff * (gamma_dot**2)
        q_visc = q_raw * (P_tot / max(float(np.sum(q_raw * dV_cyl)), 1e-9))
    else:
        q_visc = np.zeros((nx, nz))
    eps_ns = q_visc / p.rho

    k_eff = p.k_therm + p.rho * p.cp * (nu_t / 0.85)
    T_C = _solve_ns_energy_transient(
        ur,
        uz,
        k_eff,
        q_visc,
        r,
        dr,
        dz,
        p.rho,
        p.cp,
        diag_scalars["U_avg"],
        p.T_init - 273.15,
        T_j_avg_C,
        t_end_s,
        n_steps=16,
    )

    # Free-surface vortex profile integrated from NS swirl: dh/dr = v_th^2 / (g*r)
    v_surf_r = v_th[:, -1]
    dh_dr = np.where(r > 1e-9, (v_surf_r**2) / (9.81 * np.maximum(r, 1e-9)), 0.0)
    h_prof = np.zeros(nx)
    for i in range(1, nx):
        h_prof[i] = h_prof[i - 1] + 0.5 * (dh_dr[i] + dh_dr[i - 1]) * dr
    h_prof -= float(np.sum(h_prof * 2.0 * np.pi * r * dr) / max(np.pi * R**2, 1e-9))
    H_v_ns_mm = float((h_prof[-1] - h_prof[0]) * 1000.0)

    # Exact (Nr x Nz) interior slice aligned 1-to-1 with Tab 1 compartments
    ur_c, uz_c, vth_c = ur[1:-1, 1:-1], uz[1:-1, 1:-1], v_th[1:-1, 1:-1]
    vmag_c = np.sqrt(ur_c**2 + uz_c**2 + vth_c**2)

    w_bulk = m["V"][1:].reshape((Nr, Nz))
    w_bulk = w_bulk / np.sum(w_bulk)
    dead_pct_ns = float(np.sum(w_bulk[vmag_c < p.v_dead_crit]) * 100.0)

    # Exact interior continuity check (safe even on minimum 2x3 mesh where nx=4)
    div_full = np.gradient(RR * ur, dr, axis=0) / r_safe + np.gradient(uz, dz, axis=1)
    div_check = div_full[2:-2, 2:-2] if (nx > 4 and nz > 4) else div_full[1:-1, 1:-1]

    return {
        "r_int": r[1:-1],
        "z_int": z[1:-1],
        "r_full": r,
        "z_full": z,
        "ur": ur_c,
        "uz": uz_c,
        "v_theta": vth_c,
        "v_mag": vmag_c,
        "v_merid": np.sqrt(ur_c**2 + uz_c**2),
        "psi": psi[1:-1, 1:-1],
        "omega": omega[1:-1, 1:-1],
        "gamma": gamma_dot[1:-1, 1:-1],
        "nu_ratio": (nu_t / np.maximum(nu_lam, 1e-9))[1:-1, 1:-1],
        "eps": eps_ns[1:-1, 1:-1],
        "T_C": T_C[1:-1, 1:-1],
        "h_vortex_m": h_prof,
        "H_v_ns_mm": H_v_ns_mm,
        "dead_zone_pct": dead_pct_ns,
        "active_regime": active_regime,
        "f_turb": f_turb,
        "res_hist": np.array(res_hist),
        "max_div": float(np.max(np.abs(div_check))),
        "w_bulk": w_bulk,
    }
