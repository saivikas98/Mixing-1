import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve, splu


def shear_from_dissipation(eps_w_kg, temp_k, params, viscosity_fn, iterations=55):
    """Solve mu(gamma,T)*gamma**2 = rho*eps for monotone regularized rheology.

    The result is a dissipation-equivalent *source* shear, not a resolved
    strain-rate or a direct estimate of gap-scale shear.
    """
    eps = np.asarray(eps_w_kg, dtype=float)
    temp = np.broadcast_to(np.asarray(temp_k, dtype=float), eps.shape)
    if np.any(~np.isfinite(eps)) or np.any(eps < 0):
        raise ValueError("Specific dissipation must be finite and nonnegative")
    if np.any(~np.isfinite(temp)) or np.any(temp <= 0):
        raise ValueError("Temperature must be positive and finite")
    lo = np.zeros_like(eps)
    hi = np.ones_like(eps)
    target = params.rho * eps
    for _ in range(70):
        need = viscosity_fn(hi, temp, params) * hi**2 < target
        if not np.any(need):
            break
        hi = np.where(need, hi*2, hi)
    else:
        raise ValueError("Could not bracket dissipation-equivalent shear")
    for _ in range(iterations):
        mid = 0.5*(lo+hi)
        below = viscosity_fn(mid,temp,params)*mid**2 < target
        lo = np.where(below,mid,lo)
        hi = np.where(below,hi,mid)
    return np.where(target > 0, 0.5*(lo+hi), 0.)


def dead_zone_velocity_metrics(ur, uz, vtheta, volumes, cutoff):
    """Same volume-weighted thresholds for NoZ and NS, no cavern blending."""
    ur,uz,vtheta,volumes = [np.asarray(a,dtype=float) for a in (ur,uz,vtheta,volumes)]
    if not (ur.shape == uz.shape == vtheta.shape == volumes.shape):
        raise ValueError("Dead-zone field dimensions differ")
    if np.any(volumes <= 0) or cutoff < 0:
        raise ValueError("Invalid volume or velocity threshold")
    w=volumes/volumes.sum()
    merid=np.hypot(ur,uz)
    total=np.hypot(merid,vtheta)
    return {"low_total_pct": float(100*np.sum(w[total<cutoff])),
            "low_meridional_pct": float(100*np.sum(w[merid<cutoff])),
            "low_total_mask": total<cutoff,
            "low_meridional_mask": merid<cutoff}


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


def _compute_mean_strain(
    ur: np.ndarray,
    uz: np.ndarray,
    v_th: np.ndarray,
    r_safe: np.ndarray,
    dr: float,
    dz: float,
) -> np.ndarray:
    """Cylindrical mean-flow strain-rate invariant sqrt(2 S:S)."""
    dur_dr = np.gradient(ur, dr, axis=0)
    dur_dz = np.gradient(ur, dz, axis=1)
    duz_dr = np.gradient(uz, dr, axis=0)
    duz_dz = np.gradient(uz, dz, axis=1)
    dvth_dr = np.gradient(v_th, dr, axis=0)
    dvth_dz = np.gradient(v_th, dz, axis=1)
    return np.sqrt(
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
            0.0,
        )
    )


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
    """Implicit upwind M-matrix step for cylindrical azimuthal vorticity transport."""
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


def _solve_ns_swirl_fv(
    L_old: np.ndarray,
    psi: np.ndarray,
    mu_eff_int: np.ndarray,
    mu_lam_int: np.ndarray,
    M_imp_2d: np.ndarray,
    m: dict,
    p,
    f_turb: float,
    dt_swirl: float = 1e4,
) -> tuple:
    """
    Exact conservative Finite-Volume solver for specific angular momentum L = <r^2> * Omega [m^2/s]
    on the (Nr x Nz) interior control volumes:
      - Zero internal shear stress in solid-body rotation (Omega = const) even for variable mu_eff(r, z)
      - Strictly conservative column-sum M-matrix: M_drive == M_wall + M_baff + M_off to machine precision
      - Blended laminar/Fanning turbulent wall-function torque on outer wall (r=R) & bottom dish (z=0)
      - Exact zero-torque Neumann BCs on symmetry axis (r=0) and free surface (z=H)
    """
    Nr, Nz = m["Nr"], m["Nz"]
    N_bulk = Nr * Nz
    R = float(m["R"])
    dr, dz = float(m["dr"]), float(m["dz"])

    r_edges = np.linspace(0.0, R, Nr + 1)
    r_mid = m["r_mid"]
    RR_2d = np.broadcast_to(r_mid[:, None], (Nr, Nz))
    V_2d = m["V"][1:].reshape((Nr, Nz))

    A_ring = np.pi * (r_edges[1:] ** 2 - r_edges[:-1] ** 2)
    I_ax_ring = 0.5 * np.pi * (r_edges[1:] ** 4 - r_edges[:-1] ** 4)
    r2_cell = I_ax_ring / np.maximum(A_ring, 1e-12)
    R2_2d = np.broadcast_to(r2_cell[:, None], (Nr, Nz))
    inv_R2 = 1.0 / R2_2d

    # Divergence-free FV face flows from streamfunction corners [m^3/s]
    psi_c = 0.25 * (psi[:-1, :-1] + psi[1:, :-1] + psi[:-1, 1:] + psi[1:, 1:])
    psi_c[0, :] = 0.0
    psi_c[-1, :] = 0.0
    psi_c[:, 0] = 0.0
    psi_c[:, -1] = 0.0
    qz_f = 2.0 * np.pi * (psi_c[1:, 1:-1] - psi_c[:-1, 1:-1])
    qr_f = -2.0 * np.pi * (psi_c[1:-1, 1:] - psi_c[1:-1, :-1])

    mu_ax = (2.0 * mu_eff_int[:, :-1] * mu_eff_int[:, 1:]) / np.maximum(mu_eff_int[:, :-1] + mu_eff_int[:, 1:], 1e-12)
    mu_rad = (2.0 * mu_eff_int[:-1, :] * mu_eff_int[1:, :]) / np.maximum(mu_eff_int[:-1, :] + mu_eff_int[1:, :], 1e-12)

    r_f_rad = r_edges[1:-1][:, None]
    G_rad = (2.0 * np.pi * (r_f_rad ** 3) * mu_rad * dz / dr).ravel()
    G_ax = (mu_ax * I_ax_ring[:, None] / dz).ravel()

    ii_ax, jj_ax = np.meshgrid(np.arange(Nr), np.arange(Nz - 1), indexing="ij")
    a_ax = (ii_ax * Nz + jj_ax).ravel()
    b_ax = (ii_ax * Nz + jj_ax + 1).ravel()

    ii_rad, jj_rad = np.meshgrid(np.arange(Nr - 1), np.arange(Nz), indexing="ij")
    a_rad = (ii_rad * Nz + jj_rad).ravel()
    b_rad = ((ii_rad + 1) * Nz + jj_rad).ravel()

    inv_r2_a_ax = inv_R2[:, :-1].ravel()
    inv_r2_a_rad = inv_R2[:-1, :].ravel()
    inv_r2_b_rad = inv_R2[1:, :].ravel()

    c_ax_ab = G_ax * inv_r2_a_ax + p.rho * np.maximum(qz_f.ravel(), 0.0)
    c_ax_ba = G_ax * inv_r2_a_ax + p.rho * np.maximum(-qz_f.ravel(), 0.0)
    c_rad_ab = G_rad * inv_r2_a_rad + p.rho * np.maximum(qr_f.ravel(), 0.0)
    c_rad_ba = G_rad * inv_r2_b_rad + p.rho * np.maximum(-qr_f.ravel(), 0.0)

    Omega_old = L_old * inv_R2
    v_old_2d = RR_2d * Omega_old

    # 1. Outer wall (r = R) wall-function torque conductance
    A_cyl_cell = 2.0 * np.pi * R * dz
    v_w = np.maximum(np.abs(v_old_2d[-1, :]), 1e-4)
    Re_w = np.maximum(p.rho * v_w * p.T_tank / np.maximum(mu_lam_int[-1, :], 1e-5), 1.0)
    f_w = np.where(Re_w < 2000.0, 16.0 / Re_w, 0.079 * (Re_w ** -0.25))
    tau_over_v_r = (1.0 - f_turb) * (mu_lam_int[-1, :] / (0.5 * dr)) + f_turb * (0.5 * f_w * p.rho * v_w)
    K_wall_r = np.zeros((Nr, Nz))
    K_wall_r[-1, :] = tau_over_v_r * (R ** 2) * A_cyl_cell * inv_R2[-1, :]

    # 2. Bottom dish (z = 0) wall-function torque conductance
    A_dish_ring = 1.15 * A_ring
    v_b = np.maximum(np.abs(v_old_2d[:, 0]), 1e-4)
    Re_b = np.maximum(p.rho * v_b * p.T_tank / np.maximum(mu_lam_int[:, 0], 1e-5), 1.0)
    f_b = np.where(Re_b < 2000.0, 16.0 / Re_b, 0.079 * (Re_b ** -0.25))
    tau_over_v_b = (1.0 - f_turb) * (mu_lam_int[:, 0] / (0.5 * dz)) + f_turb * (0.5 * f_b * p.rho * v_b)
    K_wall_b = np.zeros((Nr, Nz))
    K_wall_b[:, 0] = tau_over_v_b * A_dish_ring

    # 3. Wall baffles torque conductance (mesh-independent)
    K_baff = np.zeros((Nr, Nz))
    if p.n_baffles > 0:
        W_b = p.baffle_width_ratio * p.T_tank
        r_baf = max(R - 0.5 * W_b, 0.5 * R)
        b_mask = r_edges[1:] >= (R - max(W_b, dr * 0.99))
        n_rings_b = max(int(np.sum(b_mask)), 1)
        A_baf_cell = (W_b * dz) / n_rings_b
        K_baff[b_mask, :] = (
            0.5 * p.rho * p.n_baffles * 1.8 * A_baf_cell
            * (r_baf * RR_2d[b_mask, :]) * np.abs(v_old_2d[b_mask, :]) * inv_R2[b_mask, :]
        )

    # 4. Off-center swirl damping
    K_off = np.zeros((Nr, Nz))
    if p.off_center_ratio > 0:
        C_off = 0.008 * (p.off_center_ratio / 0.15)
        K_off[-1, :] += 0.5 * p.rho * C_off * (R ** 2) * A_cyl_cell * np.abs(v_old_2d[-1, :]) * inv_R2[-1, :]
        K_off[:, 0] += 0.5 * p.rho * C_off * A_dish_ring * np.abs(v_old_2d[:, 0])

    C_in = (p.rho * V_2d / dt_swirl).ravel()
    K_sink = K_wall_r + K_wall_b + K_baff + K_off
    diag = C_in + K_sink.ravel()

    np.add.at(diag, a_ax, c_ax_ab)
    np.add.at(diag, b_ax, c_ax_ba)
    np.add.at(diag, a_rad, c_rad_ab)
    np.add.at(diag, b_rad, c_rad_ba)

    k_all = np.arange(N_bulk)
    rows = np.concatenate([k_all, b_ax, a_ax, b_rad, a_rad])
    cols = np.concatenate([k_all, a_ax, b_ax, a_rad, b_rad])
    vals = np.concatenate([diag, -c_ax_ab, -c_ax_ba, -c_rad_ab, -c_rad_ba])

    A = coo_matrix((vals, (rows, cols)), shape=(N_bulk, N_bulk)).tocsr()
    rhs = C_in * L_old.ravel() + M_imp_2d.ravel()
    L_new = spsolve(A, rhs).reshape((Nr, Nz))
    M_drag_tot = float(np.sum(K_sink * L_new))
    return L_new, L_new * inv_R2, M_drag_tot


def _solve_ns_energy_fv(
    psi: np.ndarray,
    k_eff_int: np.ndarray,
    P_therm_W: np.ndarray,
    m: dict,
    rho: float,
    cp: float,
    U_2d: np.ndarray,
    T_init_C: float,
    T_j_avg_C: float,
    t_end_s: float,
    n_steps: int = 20,
) -> np.ndarray:
    """
    Exact conservative Finite-Volume Backward-Euler 2D axisymmetric energy solver on the
    (Nr x Nz) control volumes using exact divergence-free streamfunction face fluxes,
    harmonic-mean turbulent conductivity, and exact Robin jacket cooling.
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
    G_jac = (U_2d * A_jac_2d).ravel()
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
    b_const = P_therm_W.ravel() + G_jac * float(T_j_avg_C)

    for _ in range(n_steps):
        T_vec = lu_T.solve(C_cap * T_vec + b_const)

    return T_vec.reshape((Nr, Nz))


def compute_mixer_source_budget(p, m, diag_scalars):
    """Separate MAG and HSM tank dissipation sources, conserving assigned power.

    The HSM gap is a subgrid source and is not counted as tank bulk shear.
    Returns W/kg arrays and power budget in W. No resolved-flow attribution is implied.
    """
    nr, nz = m["Nr"], m["Nz"]
    volume = np.asarray(m["V"][1:], dtype=float).reshape(nr, nz)
    if np.any(volume <= 0) or p.rho <= 0:
        raise ValueError("Positive cell volumes and density are required")
    mag_weights = np.asarray(m["w_mag_eps"], dtype=float).reshape(nr, nz)
    hsm_weights = np.asarray(m["w_rs_eps"], dtype=float).reshape(nr, nz)
    if np.any(mag_weights < 0) or np.any(hsm_weights < 0):
        raise ValueError("Negative source weights are not physical")
    mag_weights = mag_weights / max(float(mag_weights.sum()), 1e-30)
    hsm_weights = hsm_weights / max(float(hsm_weights.sum()), 1e-30)
    p_mag = max(float(diag_scalars.get("P_mag_W", 0.0)), 0.0)
    p_hsm = max(float(diag_scalars.get("P_rs_W", 0.0)), 0.0)
    gap_fraction = float(p.phi_rs_gap)
    if not 0 <= gap_fraction <= 1:
        raise ValueError("Rotor-stator gap fraction must be between 0 and 1")
    p_gap = gap_fraction * p_hsm
    p_hsm_bulk = p_hsm - p_gap
    eps_mag = p_mag * mag_weights / (p.rho * volume)
    eps_hsm = p_hsm_bulk * hsm_weights / (p.rho * volume)
    return {"eps_mag": eps_mag, "eps_hsm": eps_hsm,
            "eps_combined": eps_mag + eps_hsm, "P_mag_W": p_mag,
            "P_hsm_bulk_W": p_hsm_bulk, "P_hsm_gap_W": p_gap,
            "P_total_W": p_mag + p_hsm}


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
    U_zones_2d: np.ndarray = None,
    eps_noz_2d: np.ndarray = None,
    operating_case: str = "Both mixers",
) -> dict:
    """
    Solves coupled 2D Axisymmetric Swirling Navier-Stokes (psi-omega + Conservative FV Angular Momentum L) +
    Herschel-Bulkley non-Newtonian viscosity + Laminar/Turbulent RANS closure +
    Conservative Finite-Volume 2D Energy on an (N_r + 2) x (N_z + 2) node grid
    whose interior slice [1:-1, 1:-1] maps 1-to-1 onto Tab 2's (N_r x N_z) compartments.
    """
    # Operating cases are applied consistently to all power, torque and jet inputs.
    diag_scalars = dict(diag_scalars)
    if operating_case not in ("Both mixers", "MAG only", "HSM only"):
        raise ValueError("Unknown mixer operating case")
    if operating_case == "MAG only":
        for key in ("M_rs_Nm", "P_rs_W", "v_jet_rs", "v_tip_rs", "Re_rs"):
            diag_scalars[key] = 0.0
    elif operating_case == "HSM only":
        for key in ("M_mag_Nm", "P_mag_W", "v_jet_mag", "v_tip_mag", "Re_mag"):
            diag_scalars[key] = 0.0
    diag_scalars["P_tot_W"] = diag_scalars.get("P_mag_W", 0.0) + diag_scalars.get("P_rs_W", 0.0)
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

    V_2d = m["V"][1:].reshape((Nr, Nz))
    w_bulk = V_2d / np.sum(V_2d)

    r_edges = np.linspace(0.0, R, Nr + 1)
    A_ring = np.pi * (r_edges[1:] ** 2 - r_edges[:-1] ** 2)
    r2_cell = (0.5 * np.pi * (r_edges[1:] ** 4 - r_edges[:-1] ** 4)) / np.maximum(A_ring, 1e-12)
    R2_2d = np.broadcast_to(r2_cell[:, None], (Nr, Nz))
    RR_int, ZZ_int = np.meshgrid(m["r_mid"], m["z_mid"], indexing="ij")

    psi_lu = _build_psi_lu(r, dr, dz, nx, nz)

    # 1. Exact shaft torque distribution M_imp_2d [N*m] across bottom impeller sweep (sum == M_drive)
    effective_d = p.D_rs if operating_case == "HSM only" else p.D_mag
    r_swirl_c = float(np.clip(max(0.55 * effective_d, 0.42 * R), 0.30 * R, 0.65 * R))
    sig_r_swirl = max(0.30 * R, m["dr"])
    sig_z_swirl = max(0.22 * H, m["dz"])
    g_m = (
        np.exp(-((np.maximum(ZZ_int - m["z_mid"][0], 0.0) / sig_z_swirl) ** 2))
        * np.exp(-((RR_int - r_swirl_c) / sig_r_swirl) ** 2)
        * (RR_int / R)
    )
    # The rotor-stator produces substantial internal counter-torque; its net
    # tank-scale swirl transfer is uncertain. Expose this as a calibrated
    # coupling factor, rather than pretending it is resolved by the 2D grid.
    hsm_swirl_coupling = float(np.clip(getattr(p, "hsm_swirl_coupling", 0.30), 0.0, 1.0))
    M_drive = float(diag_scalars["M_mag_Nm"] + hsm_swirl_coupling * diag_scalars["M_rs_Nm"])
    M_imp_2d = (M_drive / max(float(np.sum(g_m)), 1e-12)) * g_m if M_drive > 1e-9 else np.zeros((Nr, Nz))

    # 2. Bottom radial discharge jet f_r(r, z) -> negative df_r/dz drives outward-bottom / upward-wall loop
    Q_mag_est = diag_scalars["v_jet_mag"] * (np.pi * p.D_mag * p.blade_width_mag)
    Q_rs_est = diag_scalars["v_jet_rs"] * (np.pi * p.D_rs * p.h_stator * p.stator_open_frac)
    F_rad_total = p.rho * (Q_mag_est * diag_scalars["v_jet_mag"] + 0.12 * Q_rs_est * diag_scalars["v_jet_rs"])
    g_rad = np.exp(-((ZZ / max(0.22 * H, 1.5 * dz)) ** 2)) * np.sin(np.pi * np.clip(RR / R, 0.0, 1.0))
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

    d_wall = np.minimum(R - RR, ZZ)
    l_mix = np.minimum(0.41 * np.maximum(d_wall, 0.0), 0.085 * p.T_tank)
    C_smag = 0.20
    L_eddy = 0.14 * p.T_tank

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

    # Exact Bulk vs Z0 Mechanical Power Split (avoids double-counting sub-grid Z0 shear gap)
    P_tot = float(diag_scalars["P_tot_W"])
    if "P_rs_W" in diag_scalars:
        P_rs_W = float(diag_scalars["P_rs_W"])
    else:
        P_rs_W = float(diag_scalars["M_rs_Nm"] * 2.0 * np.pi * (p.N_rs_rpm / 60.0))
    P_z0_W = min(p.phi_rs_gap * P_rs_W, P_tot)
    P_bulk_W = max(P_tot - P_z0_W, 0.0)

    # Separate, power-conserving subgrid energy-source budgets.
    # These are SOURCE-ATTRIBUTED shear proxies, not an additive decomposition
    # of the resolved velocity-gradient tensor. The rotor-stator gap is a
    # separate unresolved compartment and is not mapped onto the tank grid.
    source_budget = compute_mixer_source_budget(p, m, diag_scalars)
    eps_mag_2d = source_budget["eps_mag"]
    eps_rs_2d = source_budget["eps_hsm"]
    eps_source_2d = source_budget["eps_combined"]
    P_mag_W = source_budget["P_mag_W"]
    P_rs_bulk_W = source_budget["P_hsm_bulk_W"]
    P_z0_W = source_budget["P_hsm_gap_W"]
    P_bulk_W = P_mag_W + P_rs_bulk_W
    P_tot = source_budget["P_total_W"]
    eps_imp_field = np.pad(eps_source_2d, ((1, 1), (1, 1)), mode="edge")

    psi = np.zeros((nx, nz))
    omega = np.zeros((nx, nz))
    L_2d = np.zeros((Nr, Nz))
    Omega_2d = np.zeros((Nr, Nz))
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

    res_hist = []
    v_cap = max(0.85 * diag_scalars["v_tip_mag"], 0.30 * diag_scalars["v_tip_rs"], 0.25)
    Om_core_cap = max(
        0.85 * 2.0 * np.pi * (p.N_mag_rpm / 60.0),
        v_cap / max(0.45 * R, 0.5 * p.D_mag, 1e-3),
        1.0,
    )
    Om_cap = np.minimum(v_cap / np.maximum(RR_int, 1e-4), Om_core_cap)
    nu_lam = np.full((nx, nz), 1e-3)
    M_drag_tot = 0.0
    alpha_relax = 0.40

    for it in range(n_iter):
        gamma_mean = _compute_mean_strain(ur, uz, v_th, r_safe, dr, dz)

        gamma_sgs = np.sqrt(np.maximum(eps_imp_field / np.maximum(nu_lam, 1e-6), 0.0))
        gamma_rheo = np.sqrt(gamma_mean**2 + (f_turb * gamma_sgs) ** 2)
        nu_lam = 0.5 * nu_lam + 0.5 * (apparent_viscosity_fn(gamma_rheo, T_K, p) / p.rho)

        nu_t_ml = ((C_smag * l_mix) ** 2) * gamma_mean
        nu_t_imp = (
            0.05
            * ((np.maximum(eps_imp_field, 0.0) * (L_eddy ** 4)) ** (1.0 / 3.0))
            * np.minimum(d_wall / max(0.08 * p.T_tank, dr), 1.0)
        )
        nu_t = f_turb * np.maximum(nu_t_ml, nu_t_imp)
        nu_eff = nu_lam + nu_t

        # Adaptive damping suppresses 2-cycle Picard limit cycles on fine or laminar grids
        if it >= 30 and len(res_hist) >= 4 and res_hist[-1] > 0.98 * res_hist[-3]:
            alpha_relax = max(0.18, alpha_relax * 0.85)

        # 1. Exact conservative FV angular-momentum step (M_drive == M_drag)
        L_new, Om_new, M_drag_tot = _solve_ns_swirl_fv(
            L_2d, psi, (p.rho * nu_eff)[1:-1, 1:-1], (p.rho * nu_lam)[1:-1, 1:-1],
            M_imp_2d, m, p, f_turb, dt_swirl=1e4,
        )
        Om_new = np.clip(Om_new, -Om_cap, Om_cap)
        L_new = Om_new * R2_2d

        L_2d = (1.0 - alpha_relax) * L_2d + alpha_relax * L_new
        Omega_2d = L_2d / R2_2d

        v_th_new = np.zeros((nx, nz))
        v_th_new[1:-1, 1:-1] = RR_int * Omega_2d
        v_th_new[1:-1, -1] = v_th_new[1:-1, -2]
        if f_turb > 0.5:
            v_th_new[-1, 1:] = np.clip(v_th_new[-2, 1:] * (R / max(r[-2], 1e-6)), -v_cap, v_cap)
        v_th_new[:, 0] = 0.0
        v_th_new[0, :] = 0.0

        # 2. Azimuthal vorticity & Stokes streamfunction step
        u_max = max(float(np.max(np.hypot(ur, uz))), 0.15)
        dt = float(np.clip(2.0 * min(dr, dz) / u_max, 0.04, 0.45))

        vth2 = v_th_new**2
        dvth2_dz = np.gradient(vth2, dz, axis=1)
        if nz > 3:
            dvth2_dz[:, 1] = (vth2[:, 2] - vth2[:, 1]) / dz
        centrif_src = np.minimum(dvth2_dz, 0.0) / r_safe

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

        omega = (1.0 - alpha_relax) * omega + alpha_relax * om_new
        psi = (1.0 - alpha_relax) * psi + alpha_relax * psi_new

        ur_new = np.zeros((nx, nz))
        uz_new = np.zeros((nx, nz))
        ur_new[1:-1, 1:-1] = -(psi[1:-1, 2:] - psi[1:-1, :-2]) / (2.0 * dz * r[1:-1, None])
        uz_new[1:-1, 1:-1] = (psi[2:, 1:-1] - psi[:-2, 1:-1]) / (2.0 * dr * r[1:-1, None])
        uz_new[0, 1:-1] = 2.0 * psi[1, 1:-1] / (dr**2)
        ur_new[1:-1, -1] = psi[1:-1, -2] / (dz * r[1:-1])

        denom_u = float(np.linalg.norm(ur_new) + np.linalg.norm(uz_new) + np.linalg.norm(v_th_new))
        diff = float(
            np.linalg.norm(ur_new - ur) + np.linalg.norm(uz_new - uz) + np.linalg.norm(v_th_new - v_th)
        ) / max(denom_u, 1e-6)
        res_hist.append(diff)
        ur, uz, v_th = ur_new, uz_new, v_th_new
        if (it >= 1 and denom_u < 1e-12) or (it >= 20 and diff < 1e-4):
            break

    # Final post-loop update so all derived fields match the converged velocity state
    gamma_mean = _compute_mean_strain(ur, uz, v_th, r_safe, dr, dz)
    gamma_sgs = np.sqrt(np.maximum(eps_imp_field / np.maximum(nu_lam, 1e-6), 0.0))
    gamma_rheo = np.sqrt(gamma_mean**2 + (f_turb * gamma_sgs) ** 2)
    nu_lam = apparent_viscosity_fn(gamma_rheo, T_K, p) / p.rho
    nu_t = f_turb * np.maximum(
        ((C_smag * l_mix) ** 2) * gamma_mean,
        0.05
        * ((np.maximum(eps_imp_field, 0.0) * (L_eddy ** 4)) ** (1.0 / 3.0))
        * np.minimum(d_wall / max(0.08 * p.T_tank, dr), 1.0),
    )
    nu_eff = nu_lam + nu_t

    # Exact Bulk Mechanical Dissipation (normalized strictly to P_bulk)
    P_bulk_cell = np.zeros((Nr, Nz))
    if P_bulk_W > 1e-6:
        q_visc_res = (p.rho * nu_eff * (gamma_mean**2))[1:-1, 1:-1]
        q_shaft = M_imp_2d * np.abs(Omega_2d) / np.maximum(V_2d, 1e-12) + (p.rho * np.abs(f_r_imp * ur))[1:-1, 1:-1]
        P_raw = (q_visc_res + q_shaft) * V_2d
        P_raw_sum = float(np.sum(P_raw))
        P_bulk_cell = P_raw * (P_bulk_W / P_raw_sum) if P_raw_sum > 1e-12 else P_bulk_W * w_bulk
    eps_ns_2d = P_bulk_cell / (p.rho * V_2d)

    # Exact 1st-Law Thermal Source: Bulk dissipation + Z0 rotor-stator thermal discharge plume
    P_therm_cell = P_bulk_cell.copy()
    if P_z0_W > 1e-6:
        P_therm_cell += P_z0_W * m["w_rs_eps"].reshape((Nr, Nz))
    power_err_pct = abs(float(np.sum(P_therm_cell)) - P_tot) / max(P_tot, 1e-9) * 100.0 if P_tot > 1e-6 else 0.0

    U_2d = (
        U_zones_2d
        if (U_zones_2d is not None and U_zones_2d.shape == (Nr, Nz))
        else np.full((Nr, Nz), float(diag_scalars["U_avg"]))
    )
    k_eff_int = p.k_therm + p.rho * p.cp * (nu_t[1:-1, 1:-1] / 0.85)
    T_C_2d = _solve_ns_energy_fv(
        psi, k_eff_int, P_therm_cell, m, p.rho, p.cp,
        U_2d, p.T_init - 273.15, T_j_avg_C, t_end_s, n_steps=20,
    )

    # Free-surface vortex integrated on exact ring midpoints: dh/dr = r * Omega^2 / g
    Om_surf = np.concatenate([[Omega_2d[0, -1]], Omega_2d[:, -1], [Omega_2d[-1, -1] if f_turb > 0.5 else 0.0]])
    r_surf = np.concatenate([[0.0], m["r_mid"], [R]])
    dh_dr_s = r_surf * (Om_surf ** 2) / 9.81
    h_surf = np.zeros(len(r_surf))
    for i in range(1, len(r_surf)):
        h_surf[i] = h_surf[i - 1] + 0.5 * (dh_dr_s[i] + dh_dr_s[i - 1]) * (r_surf[i] - r_surf[i - 1])
    h_prof = np.interp(r, r_surf, h_surf)
    h_prof -= float(np.sum(h_prof * 2.0 * np.pi * r * dr) / max(np.pi * R**2, 1e-9))
    H_v_ns_mm = float((h_prof[-1] - h_prof[0]) * 1000.0)

    ur_c, uz_c, vth_c = ur[1:-1, 1:-1], uz[1:-1, 1:-1], v_th[1:-1, 1:-1]
    vmag_c = np.sqrt(ur_c**2 + uz_c**2 + vth_c**2)
    dead_pct_ns = float(np.sum(w_bulk[vmag_c < p.v_dead_crit]) * 100.0)
    # Independent NS dissipation-field shear and common-source comparison shear.
    gamma_eff_2d = shear_from_dissipation(eps_ns_2d, T_K[1:-1,1:-1], p, apparent_viscosity_fn)
    gamma_source_consistent = shear_from_dissipation(eps_source_2d, T_K[1:-1,1:-1], p, apparent_viscosity_fn)
    dead_metrics = dead_zone_velocity_metrics(ur_c, uz_c, vth_c, V_2d, p.v_dead_crit)
    torque_err_pct = abs(M_drag_tot - M_drive) / max(M_drive, 1e-9) * 100.0 if M_drive > 1e-9 else 0.0

    div_full = np.gradient(RR * ur, dr, axis=0) / r_safe + np.gradient(uz, dz, axis=1)
    div_check = div_full[2:-2, 2:-2] if (nx > 4 and nz > 4) else div_full[1:-1, 1:-1]

    return {
        "r_int": r[1:-1], "z_int": z[1:-1], "r_full": r, "z_full": z,
        "ur": ur_c, "uz": uz_c, "v_theta": vth_c,
        "v_mag": vmag_c, "v_merid": np.sqrt(ur_c**2 + uz_c**2),
        "psi": psi[1:-1, 1:-1], "omega": omega[1:-1, 1:-1],
        "gamma": gamma_mean[1:-1, 1:-1], "gamma_mean": gamma_mean[1:-1, 1:-1],
        "gamma_dissipation_equivalent": gamma_eff_2d,
        "gamma_source_consistent": gamma_source_consistent,
        "dead_zone_low_total_pct": dead_metrics["low_total_pct"],
        "dead_zone_low_meridional_pct": dead_metrics["low_meridional_pct"],
        "eps_mag_source": eps_mag_2d, "eps_rs_source": eps_rs_2d,
        "eps_combined_source": eps_source_2d,
        "gamma_mag_source": np.sqrt(np.maximum(eps_mag_2d / np.maximum(nu_lam[1:-1, 1:-1], 1e-12), 0.0)),
        "gamma_rs_source": np.sqrt(np.maximum(eps_rs_2d / np.maximum(nu_lam[1:-1, 1:-1], 1e-12), 0.0)),
        "gamma_combined_source": np.sqrt(np.maximum(eps_source_2d / np.maximum(nu_lam[1:-1, 1:-1], 1e-12), 0.0)),
        "P_mag_source_W": P_mag_W, "P_rs_bulk_source_W": P_rs_bulk_W,
        "P_rs_gap_unresolved_W": P_z0_W,
        "operating_case": operating_case,
        "hsm_swirl_coupling": hsm_swirl_coupling,
        "velocity_components": "axisymmetric r,theta,z",
        "model_fidelity": "2.5D axisymmetric engineering approximation; not resolved 3D CFD",
        "nu_ratio": (nu_t / np.maximum(nu_lam, 1e-9))[1:-1, 1:-1],
        "eps": eps_ns_2d, "T_C": T_C_2d,
        "h_vortex_m": h_prof, "H_v_ns_mm": H_v_ns_mm,
        "dead_zone_pct": dead_metrics["low_total_pct"], "active_regime": active_regime,
        "f_turb": f_turb, "res_hist": np.array(res_hist),
        "max_div": float(np.max(np.abs(div_check))),
        "power_err_pct": power_err_pct,
        "torque_err_pct": torque_err_pct,
        "w_bulk": w_bulk,
    }

