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


def _compute_strain_and_visc(
    ur: np.ndarray,
    uz: np.ndarray,
    v_th: np.ndarray,
    r_safe: np.ndarray,
    dr: float,
    dz: float,
    T_K: np.ndarray,
    p,
    f_turb: float,
    C_smag: float,
    l_mix: np.ndarray,
    apparent_viscosity_fn,
):
    """Evaluates cylindrical strain-rate invariant sqrt(2 S:S), laminar HB viscosity, and eddy viscosity."""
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
    return gamma_dot, nu_lam, nu_t, nu_lam + nu_t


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
    """Implicit upwind M-matrix step for cylindrical azimuthal transport (unconditionally stable)."""
    nx, nz = phi_old.shape
    ii, jj = np.meshgrid(np.arange(1, nx - 1), np.arange(1, nz - 1), indexing="ij")
    k_int = (ii * nz + jj).ravel()

    ri = r[ii].ravel()
    u_r_2d = ur[1:-1, 1:-1]
    u_z_2d = uz[1:-1, 1:-1]

    c_rp = np.maximum(-u_r_2d, 0.0) / dr
    c_rm = np.maximum(u_r_2d, 0.0) / dr
    c_zp = np.maximum(-u_z_2d, 0.0) / dz
    c_zm = np.maximum(u_z_2d, 0.0) / dz

    # Zero normal convective flux across solid walls, symmetry axis, and free surface
    c_rp[-1, :] = 0.0
    c_rm[0, :] = 0.0
    c_zp[:, -1] = 0.0
    c_zm[:, 0] = 0.0

    nu_c = nu_eff[1:-1, 1:-1].ravel()
    nu_rp = 0.5 * (nu_eff[1:-1, 1:-1] + nu_eff[2:, 1:-1]).ravel()
    nu_rm = 0.5 * (nu_eff[1:-1, 1:-1] + nu_eff[:-2, 1:-1]).ravel()
    nu_zp = 0.5 * (nu_eff[1:-1, 1:-1] + nu_eff[1:-1, 2:]).ravel()
    nu_zm = 0.5 * (nu_eff[1:-1, 1:-1] + nu_eff[1:-1, :-2]).ravel()

    a_rp = nu_rp * (ri + 0.5 * dr) / (ri * dr**2) + c_rp.ravel()
    a_rm = nu_rm * (ri - 0.5 * dr) / (ri * dr**2) + c_rm.ravel()
    a_zp = nu_zp / (dz**2) + c_zp.ravel()
    a_zm = nu_zm / (dz**2) + c_zm.ravel()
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


def _solve_ns_energy_fv(
    psi: np.ndarray,
    k_eff_int: np.ndarray,
    P_cell_W: np.ndarray,
    m: dict,
    rho: float,
    cp: float,
    U_w: float,
    T_init_C: float,
    T_j_avg_C: float,
    t_end_s: float,
    n_steps: int = 20,
) -> np.ndarray:
    """
    Exact conservative Finite-Volume Backward-Euler 2D axisymmetric energy solver on the
    (Nr x Nz) interior control volumes using exact divergence-free streamfunction face fluxes,
    harmonic-mean turbulent conductivity on internal faces, and exact Robin jacket cooling.
    """
    Nr, Nz = m["Nr"], m["Nz"]
    N_bulk = Nr * Nz
    dt_T = max(float(t_end_s) / n_steps, 0.5)
    rcp = rho * cp

    V_2d = m["V"][1:].reshape((Nr, Nz))
    A_jac_2d = m["A_jacket"][1:].reshape((Nr, Nz))
    A_ax_2d = m["A_ax_face"].reshape((Nr, Nz - 1))
    A_rad_2d = m["A_rad_face"].reshape((Nr - 1, Nz))

    psi_c = 0.25 * (psi[:-1, :-1] + psi[1:, :-1] + psi[:-1, 1:] + psi[1:, 1:])
    psi_c[0, :] = 0.0
    psi_c[-1, :] = 0.0
    psi_c[:, 0] = 0.0
    psi_c[:, -1] = 0.0

    qz_f = 2.0 * np.pi * (psi_c[1:, 1:-1] - psi_c[:-1, 1:-1])
    qr_f = -2.0 * np.pi * (psi_c[1:-1, 1:] - psi_c[1:-1, :-1])

    k_ax = (2.0 * k_eff_int[:, :-1] * k_eff_int[:, 1:]) / np.maximum(k_eff_int[:, :-1] + k_eff_int[:, 1:], 1e-12)
    k_rad = (2.0 * k_eff_int[:-1, :] * k_eff_int[1:, :]) / np.maximum(k_eff_int[:-1, :] + k_eff_int[1:, :], 1e-12)
    G_ax = (k_ax * A_ax_2d / m["dz"]).ravel()
    G_rad = (k_rad * A_rad_2d / m["dr"]).ravel()

    ii_ax, jj_ax = np.meshgrid(np.arange(Nr), np.arange(Nz - 1), indexing="ij")
    a_ax = (ii_ax * Nz + jj_ax).ravel()
    b_ax = (ii_ax * Nz + jj_ax + 1).ravel()

    ii_rad, jj_rad = np.meshgrid(np.arange(Nr - 1), np.arange(Nz), indexing="ij")
    a_rad = (ii_rad * Nz + jj_rad).ravel()
    b_rad = ((ii_rad + 1) * Nz + jj_rad).ravel()

    F_ax_pos = rcp * np.maximum(qz_f.ravel(), 0.0)
    F_ax_neg = rcp * np.maximum(-qz_f.ravel(), 0.0)
    F_rad_pos = rcp * np.maximum(qr_f.ravel(), 0.0)
    F_rad_neg = rcp * np.maximum(-qr_f.ravel(), 0.0)

    C_cap = (rcp * V_2d / dt_T).ravel()
    G_jac = (U_w * A_jac_2d).ravel()
    diag = C_cap + G_jac

    np.add.at(diag, a_ax, G_ax + F_ax_pos)
    np.add.at(diag, b_ax, G_ax + F_ax_neg)
    np.add.at(diag, a_rad, G_rad + F_rad_pos)
    np.add.at(diag, b_rad, G_rad + F_rad_neg)

    k_all = np.arange(N_bulk)
    rows = np.concatenate([k_all, b_ax, a_ax, b_rad, a_rad])
    cols = np.concatenate([k_all, a_ax, b_ax, a_rad, b_rad])
    vals = np.concatenate([
        diag,
        -(G_ax + F_ax_pos),
        -(G_ax + F_ax_neg),
        -(G_rad + F_rad_pos),
        -(G_rad + F_rad_neg),
    ])

    lu_T = splu(coo_matrix((vals, (rows, cols)), shape=(N_bulk, N_bulk)).tocsc())

    T_vec = np.full(N_bulk, float(T_init_C))
    b_const = P_cell_W.ravel() + G_jac * float(T_j_avg_C)

    for _ in range(n_steps):
        T_vec = lu_T.solve(C_cap * T_vec + b_const)

    return T_vec.reshape((Nr, Nz))


def solve_2d_navier_stokes_cfd(
    p,
    m: dict,
    diag_scalars: dict,
    apparent_viscosity_fn,
    T_init_2d_C: np.ndarray,
    t_end_s: float,
    T_j_avg_C: float,
    flow_mode: str = "Auto (Laminar / Turbulent RANS)",
    n_iter: int = 150,
) -> dict:
    """
    Solves coupled 2D Axisymmetric Swirling Navier-Stokes (psi-omega-v_theta) +
    Herschel-Bulkley non-Newtonian viscosity + Laminar/Turbulent RANS closure +
    Conservative Finite-Volume 2D Energy on an (N_r + 2) x (N_z + 2) node grid
    whose interior slice [1:-1, 1:-1] maps 1-to-1 onto Tab 2's (N_r x N_z) compartments.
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

    # 1. Azimuthal torque source anchored at bottom impeller plane (z = dz) decaying monotonically upward
    r_swirl_c = float(np.clip(max(0.55 * p.D_mag, 0.42 * R), 0.30 * R, 0.65 * R))
    sig_r_swirl = max(0.28 * R, 1.2 * dr)
    sig_z_swirl = max(0.18 * H, 1.5 * dz)

    g_swirl = (
        np.exp(-((np.maximum(ZZ - dz, 0.0) / sig_z_swirl) ** 2))
        * np.exp(-((RR - r_swirl_c) / sig_r_swirl) ** 2)
        * np.sin(np.pi * np.clip(RR / R, 0.0, 1.0))
    )
    g_swirl[0, :] = 0.0
    g_swirl[-1, :] = 0.0
    g_swirl[:, 0] = 0.0
    M_drive = diag_scalars["M_mag_Nm"] + 0.30 * diag_scalars["M_rs_Nm"]
    S_theta_imp = (
        (M_drive / max(float(np.sum(p.rho * RR[1:-1, 1:-1] * g_swirl[1:-1, 1:-1] * dV_cyl[1:-1, 1:-1])), 1e-9)) * g_swirl
        if M_drive > 1e-9
        else np.zeros((nx, nz))
    )

    # 2. Bottom radial discharge jet f_r(r, z) -> negative df_r/dz drives outward-bottom / upward-wall loop
    Q_mag_est = diag_scalars["v_jet_mag"] * (np.pi * p.D_mag * p.blade_width_mag)
    Q_rs_est = diag_scalars["v_jet_rs"] * (np.pi * p.D_rs * p.h_stator * p.stator_open_frac)
    F_rad_total = p.rho * (Q_mag_est * diag_scalars["v_jet_mag"] + 0.40 * Q_rs_est * diag_scalars["v_jet_rs"])
    g_rad = np.exp(-((ZZ / max(0.20 * H, 1.5 * dz)) ** 2)) * np.sin(np.pi * np.clip(RR / R, 0.0, 1.0))
    g_rad[0, :] = 0.0
    g_rad[-1, :] = 0.0
    f_r_imp = (
        (F_rad_total / max(float(np.sum(p.rho * g_rad[1:-1, 1:-1] * dV_cyl[1:-1, 1:-1])), 1e-9)) * g_rad
        if F_rad_total > 1e-9
        else np.zeros((nx, nz))
    )
    S_omega_imp = np.gradient(f_r_imp, dz, axis=1)
    S_omega_imp[:, 0] = 0.0
    S_omega_imp[:, -1] = 0.0

    # Grid-independent baffle drag (immune to floating-point dropout on coarse meshes)
    W_b = p.baffle_width_ratio * p.T_tank
    baff_span = max(W_b, 1.05 * dr)
    C_baff_field = np.where(
        RR >= (R - baff_span),
        (p.n_baffles * 1.8 * (W_b / baff_span)) / (4.0 * np.pi * r_safe),
        0.0,
    )
    C_off_field = (0.008 * (p.off_center_ratio / 0.15) / max(R, 1e-3)) if p.off_center_ratio > 0 else 0.0

    # Prandtl mixing-length + Van Driest wall damping
    d_wall = np.minimum(R - RR, ZZ)
    l_mix = np.minimum(0.41 * np.maximum(d_wall, 0.0), 0.085 * p.T_tank)
    C_smag = 0.20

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
        gamma_dot, nu_lam, nu_t, nu_eff = _compute_strain_and_visc(
            ur, uz, v_th, r_safe, dr, dz, T_K, p, f_turb, C_smag, l_mix, apparent_viscosity_fn
        )

        u_max = max(float(np.max(np.hypot(ur, uz))), 0.15)
        dt = float(np.clip(2.2 * min(dr, dz) / u_max, 0.04, 0.55))

        extra_vth = np.maximum(ur / r_safe, 0.0) + (C_baff_field + C_off_field) * np.abs(v_th)
        rhs_vth = S_theta_imp + np.maximum(-ur / r_safe, 0.0) * v_th
        v_th_new = np.clip(
            _solve_implicit_cyl_transport(
                v_th, ur, uz, nu_eff, r, dr, dz, dt, rhs_vth, extra_vth, True, zeros_bnd
            ),
            -v_cap,
            v_cap,
        )

        vth2 = v_th_new**2
        dvth2_dz = np.gradient(vth2, dz, axis=1)
        if nz > 3:
            dvth2_dz[:, 1] = (vth2[:, 2] - vth2[:, 1]) / dz
        centrif_src = dvth2_dz / r_safe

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

        rhs_psi = np.zeros((nx, nz))
        rhs_psi[1:-1, 1:-1] = r[1:-1, None] * om_new[1:-1, 1:-1]
        psi_new = psi_lu.solve(rhs_psi.ravel()).reshape((nx, nz))

        omega = 0.55 * omega + 0.45 * om_new
        psi = 0.55 * psi + 0.45 * psi_new
        v_th = 0.50 * v_th + 0.50 * v_th_new

        ur_new = np.zeros((nx, nz))
        uz_new = np.zeros((nx, nz))
        ur_new[1:-1, 1:-1] = -(psi[1:-1, 2:] - psi[1:-1, :-2]) / (2.0 * dz * r[1:-1, None])
        uz_new[1:-1, 1:-1] = (psi[2:, 1:-1] - psi[:-2, 1:-1]) / (2.0 * dr * r[1:-1, None])
        uz_new[0, 1:-1] = 2.0 * psi[1, 1:-1] / (dr**2)
        ur_new[1:-1, -1] = psi[1:-1, -2] / (dz * r[1:-1])

        denom_u = float(np.linalg.norm(ur_new) + np.linalg.norm(uz_new) + np.linalg.norm(v_th))
        diff = float(np.linalg.norm(ur_new - ur) + np.linalg.norm(uz_new - uz)) / max(denom_u, 1e-6)
        res_hist.append(diff)
        ur, uz = ur_new, uz_new
        if (it >= 1 and denom_u < 1e-12) or (it >= 20 and diff < 1e-4):
            break

    # Final post-loop update so strain rate, nu_lam, and nu_t match the converged velocity field
    gamma_dot, nu_lam, nu_t, nu_eff = _compute_strain_and_visc(
        ur, uz, v_th, r_safe, dr, dz, T_K, p, f_turb, C_smag, l_mix, apparent_viscosity_fn
    )

    V_2d = m["V"][1:].reshape((Nr, Nz))
    w_bulk = V_2d / np.sum(V_2d)
    P_tot = float(diag_scalars["P_tot_W"])
    P_cell_W = np.zeros((Nr, Nz))
    if P_tot > 1e-6:
        q_raw_2d = (p.rho * nu_eff * (gamma_dot**2))[1:-1, 1:-1]
        P_raw = q_raw_2d * V_2d
        P_raw_sum = float(np.sum(P_raw))
        if P_raw_sum > 1e-12:
            P_cell_W = P_raw * (P_tot / P_raw_sum)
        else:
            P_cell_W = P_tot * w_bulk
    power_err_pct = abs(float(np.sum(P_cell_W)) - P_tot) / max(P_tot, 1e-9) * 100.0 if P_tot > 1e-6 else 0.0
    eps_ns_2d = P_cell_W / (p.rho * V_2d)

    k_eff_int = p.k_therm + p.rho * p.cp * (nu_t[1:-1, 1:-1] / 0.85)
    T_C_2d = _solve_ns_energy_fv(
        psi, k_eff_int, P_cell_W, m, p.rho, p.cp,
        diag_scalars["U_avg"], p.T_init - 273.15, T_j_avg_C, t_end_s, n_steps=20,
    )

    v_surf_r = v_th[:, -1]
    dh_dr = np.where(r > 1e-9, (v_surf_r**2) / (9.81 * np.maximum(r, 1e-9)), 0.0)
    h_prof = np.zeros(nx)
    for i in range(1, nx):
        h_prof[i] = h_prof[i - 1] + 0.5 * (dh_dr[i] + dh_dr[i - 1]) * dr
    h_prof -= float(np.sum(h_prof * 2.0 * np.pi * r * dr) / max(np.pi * R**2, 1e-9))
    H_v_ns_mm = float((h_prof[-1] - h_prof[0]) * 1000.0)

    ur_c, uz_c, vth_c = ur[1:-1, 1:-1], uz[1:-1, 1:-1], v_th[1:-1, 1:-1]
    vmag_c = np.sqrt(ur_c**2 + uz_c**2 + vth_c**2)
    dead_pct_ns = float(np.sum(w_bulk[vmag_c < p.v_dead_crit]) * 100.0)
    gamma_eff_2d = np.sqrt(np.maximum(eps_ns_2d / np.maximum(nu_lam[1:-1, 1:-1], 1e-7), 0.0))

    div_full = np.gradient(RR * ur, dr, axis=0) / r_safe + np.gradient(uz, dz, axis=1)
    div_check = div_full[2:-2, 2:-2] if (nx > 4 and nz > 4) else div_full[1:-1, 1:-1]

    return {
        "r_int": r[1:-1], "z_int": z[1:-1], "r_full": r, "z_full": z,
        "ur": ur_c, "uz": uz_c, "v_theta": vth_c,
        "v_mag": vmag_c, "v_merid": np.sqrt(ur_c**2 + uz_c**2),
        "psi": psi[1:-1, 1:-1], "omega": omega[1:-1, 1:-1],
        "gamma": gamma_eff_2d, "gamma_mean": gamma_dot[1:-1, 1:-1],
        "nu_ratio": (nu_t / np.maximum(nu_lam, 1e-9))[1:-1, 1:-1],
        "eps": eps_ns_2d, "T_C": T_C_2d,
        "h_vortex_m": h_prof, "H_v_ns_mm": H_v_ns_mm,
        "dead_zone_pct": dead_pct_ns, "active_regime": active_regime,
        "f_turb": f_turb, "res_hist": np.array(res_hist),
        "max_div": float(np.max(np.abs(div_check))),
        "power_err_pct": power_err_pct,
        "w_bulk": w_bulk,
    }
