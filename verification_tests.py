import dataclasses
from dataclasses import replace
import time
import numpy as np
import pandas as pd
import streamlit as st

from ns_2d_cfd import solve_2d_navier_stokes_cfd


def run_all_verification_tests(solvers: dict) -> tuple:
    """
    Executes 12 automated physical conservation, numerical stability, and
    edge-case stress tests across the DAE, 2D Navier-Stokes, PBE, and FD engines.
    """
    ParamsCls = solvers["ParamsCls"]
    build_mesh = solvers["build_mesh"]
    solve_alg = solvers["solve_alg"]
    integrate_dae = solvers["integrate_dae"]
    compute_diag = solvers["compute_diag"]
    app_visc = solvers["app_visc"]
    run_pbe = solvers["run_pbe"]
    run_smol = solvers["run_smol"]
    solve_fd = solvers["solve_fd"]

    results = []

    def run_case(name: str, fn):
        t0 = time.perf_counter()
        try:
            ok, detail = fn()
            status = "PASS" if ok else "FAIL"
        except Exception as exc:
            status = "CRASH"
            detail = f"{type(exc).__name__}: {exc}"
        dt_ms = (time.perf_counter() - t0) * 1000.0
        results.append((name, status, detail, f"{dt_ms:.0f} ms"))

    def quick_dae(p, t_end=60.0):
        m = build_mesh(p)
        N = m["N_comp"]
        T0 = np.full(N, p.T_init)
        C0 = np.zeros(N)
        C0[m["idx_top_wall"]] = p.V_total / m["V"][m["idx_top_wall"]]
        y0 = np.concatenate([T0, [p.T_j_in], C0])
        sol = integrate_dae(y0, (0.0, t_end), np.linspace(0.0, t_end, 25), p, m, rtol=1e-3, atol=1e-5)
        d = compute_diag(sol.t, sol.y, p, m)
        return m, sol, d

    def quick_ns(p, m, sol, d, mode="Auto (Laminar / Turbulent RANS)", n_iter=35):
        t1_T = (sol.y[1 : m["N_comp"], -1] - 273.15).reshape((p.n_r, p.n_z))
        Tj_avg = float(np.mean(sol.y[m["N_comp"], :]) - 273.15)
        sc = {k: float(d[k]) for k in ["M_mag_Nm", "M_rs_Nm", "v_jet_mag", "v_jet_rs", "Re_mag", "Re_rs", "v_tip_mag", "v_tip_rs", "P_tot_W", "U_avg", "T_bulk_C"]}
        return solve_2d_navier_stokes_cfd(p, m, sc, app_visc, t1_T, float(sol.t[-1]), Tj_avg, flow_mode=mode, n_iter=n_iter)

    # 1. Mesh Volume Conservation Across Grid Sizes & 5 L Clamp
    def test_mesh_volumes():
        errs = []
        for nr, nz, vol in [(2, 3, 0.005), (4, 6, 0.020), (8, 12, 0.200), (16, 24, 1.000)]:
            p = ParamsCls(n_r=nr, n_z=nz, V_total=vol, T_tank=max(0.22, (vol * 4 / np.pi) ** (1 / 3)))
            m = build_mesh(p)
            errs.append(abs(float(np.sum(m["V"])) - vol) / vol)
            assert m["V"][0] <= 0.15 * vol + 1e-12, "V0 exceeded 15% clamp"
        max_e = max(errs)
        return max_e < 1e-12, f"max rel vol err = {max_e:.2e} across 2×3..16×24 & 5 L"

    # 2. Stokes Streamfunction Machine-Precision Mass Conservation
    def test_stokes_mass():
        p = ParamsCls(n_r=6, n_z=9)
        m, sol, d = quick_dae(p, 40.0)
        ok = d["mass_balance_err"] < 1e-12 and d["tracer_mass_err_pct"] < 0.05
        return ok, f"max|ΣQin-ΣQout| = {d['mass_balance_err']:.2e} m³/s | tracer err = {d['tracer_mass_err_pct']:.4f}%"

    # 3. Zero-RPM Degenerate Case (Both Mixers Off)
    def test_zero_rpm():
        p = ParamsCls(n_r=4, n_z=6, N_mag_rpm=0.0, N_rs_rpm=0.0)
        m, sol, d = quick_dae(p, 40.0)
        ns = quick_ns(p, m, sol, d, n_iter=20)
        ok = np.all(np.isfinite(sol.y)) and np.all(np.isfinite(ns["T_C"])) and d["P_tot_W"] == 0.0 and ns["H_v_ns_mm"] == 0.0
        return ok, f"P_tot={d['P_tot_W']:.1f} W, T_ns={np.mean(ns['T_C']):.2f} °C, zero NaNs"

    # 4. Single-Mixer Edge Cases (Mag Only & R-S Only)
    def test_single_mixers():
        p_mag = ParamsCls(n_r=4, n_z=6, N_mag_rpm=400.0, N_rs_rpm=0.0)
        m1, s1, d1 = quick_dae(p_mag, 40.0)
        ns1 = quick_ns(p_mag, m1, s1, d1, n_iter=25)
        p_rs = ParamsCls(n_r=4, n_z=6, N_mag_rpm=0.0, N_rs_rpm=3000.0)
        m2, s2, d2 = quick_dae(p_rs, 40.0)
        ns2 = quick_ns(p_rs, m2, s2, d2, n_iter=25)
        ok = np.isfinite(d1["d_32_um"]) and np.isfinite(d2["d_32_um"]) and np.all(np.isfinite(ns1["v_mag"])) and np.all(np.isfinite(ns2["v_mag"]))
        return ok, f"Mag-only d32={d1['d_32_um']:.1f} μm | R-S-only d32={d2['d_32_um']:.1f} μm"

    # 5. Extreme Yield-Stress Cavern Stall (tau_y = 25 Pa)
    def test_cavern_stall():
        p = ParamsCls(n_r=4, n_z=6, tau_y_ref=25.0, K_ref=2.5, N_mag_rpm=180.0, N_rs_rpm=1500.0)
        m, sol, d = quick_dae(p, 40.0)
        ok = sol.success and d["H_c_ratio"] < 0.85 and d["dead_zone_pct"] > 5.0
        return ok, f"H_c/H = {d['H_c_ratio']:.2f}, dead zone = {d['dead_zone_pct']:.1f}%"

    # 6. Second Law Positivity in Both Cooling & Heating Modes
    def test_second_law():
        p_cool = ParamsCls(n_r=4, n_z=6, T_init=313.15, T_j_in=283.15)
        _, _, d_c = quick_dae(p_cool, 30.0)
        p_heat = ParamsCls(n_r=4, n_z=6, T_init=283.15, T_j_in=323.15)
        _, _, d_h = quick_dae(p_heat, 30.0)
        ok = d_c["S_gen_W_K"] > 0.0 and d_h["S_gen_W_K"] > 0.0
        return ok, f"Cooling S_gen = {d_c['S_gen_W_K']:.3f} W/K | Heating S_gen = {d_h['S_gen_W_K']:.3f} W/K"

    # 7. Baffle Vortex Suppression Physics (0 vs 4 Baffles in Both Tab 1 & Tab 6)
    def test_baffle_vortex():
        p0 = ParamsCls(n_r=5, n_z=7, n_baffles=0, N_mag_rpm=450.0)
        m0, s0, d0 = quick_dae(p0, 30.0)
        ns0 = quick_ns(p0, m0, s0, d0, n_iter=35)
        p4 = replace(p0, n_baffles=4)
        m4, s4, d4 = quick_dae(p4, 30.0)
        ns4 = quick_ns(p4, m4, s4, d4, n_iter=35)
        ok = (d4["H_v_mm"] < d0["H_v_mm"]) and (ns4["H_v_ns_mm"] < ns0["H_v_ns_mm"])
        return ok, f"Tab 1 Hv: {d0['H_v_mm']:.1f}→{d4['H_v_mm']:.1f} mm | NS Hv: {ns0['H_v_ns_mm']:.1f}→{ns4['H_v_ns_mm']:.1f} mm"

    # 8. 2D NS Minimum Grid (2x3) & Broadcasting Stress Test
    def test_ns_min_grid():
        p = ParamsCls(n_r=2, n_z=3)
        m, sol, d = quick_dae(p, 30.0)
        ns = quick_ns(p, m, sol, d, n_iter=25)
        ok = ns["v_mag"].shape == (2, 3) and ns["T_C"].shape == (2, 3) and np.all(np.isfinite(ns["v_mag"]))
        return ok, f"shape={ns['v_mag'].shape}, residual={ns['res_hist'][-1]:.2e}"

    # 9. 2D NS Laminar vs Turbulent Closure & 1st-Law Power Conservation
    def test_ns_laminar_vs_turb():
        p = ParamsCls(n_r=5, n_z=7, tau_y_ref=0.0, K_ref=0.005, n_flow=1.0)
        m, sol, d = quick_dae(p, 40.0)
        ns_lam = quick_ns(p, m, sol, d, mode="Force Laminar (ν_t = 0)", n_iter=35)
        ns_trb = quick_ns(p, m, sol, d, mode="Force Turbulent (RANS Mixing-Length + Van Driest)", n_iter=35)
        ok = (
            float(np.max(ns_lam["nu_ratio"])) == 0.0
            and float(np.max(ns_trb["nu_ratio"])) > 1.0
            and ns_trb["power_err_pct"] < 1e-6
        )
        return ok, f"Lam max νt/ν={np.max(ns_lam['nu_ratio']):.1f} | Turb max νt/ν={np.max(ns_trb['nu_ratio']):.1f}× | 1st-Law err={ns_trb['power_err_pct']:.2e}%"

    # 10. PBE Mass Conservation & Quantile Monotonicity (Fixed-Pivot & Koren TVD)
    def test_pbe_schemes():
        p = ParamsCls(n_r=4, n_z=6)
        m, sol, _ = quick_dae(p, 60.0)
        p_dict = dataclasses.asdict(p)
        r_fp = run_pbe(p_dict, sol.t, sol.y, 80.0, 1.6, 20, 0.04, 0.35, 0.02, 2.0e9, "Fixed-Pivot (Kumar-Ramkrishna / pbepack)", True)
        r_tv = run_pbe(p_dict, sol.t, sol.y, 80.0, 1.6, 20, 0.04, 0.35, 0.02, 2.0e9, "High-Res Koren TVD (PBM_Schemes)", True)
        fs1, fs2 = r_fp["final_stats"], r_tv["final_stats"]
        mono = (fs1["Dv10"] <= fs1["Dv50"] <= fs1["Dv90"]) and (fs2["Dv10"] <= fs2["Dv50"] <= fs2["Dv90"])
        ok = mono and r_fp["vol_err_pct"] < 0.05 and r_tv["vol_err_pct"] < 0.25
        return ok, f"FP drift={r_fp['vol_err_pct']:.4f}% (Dv50={fs1['Dv50']:.1f}μm) | TVD drift={r_tv['vol_err_pct']:.4f}% (Dv50={fs2['Dv50']:.1f}μm)"

    # 11. Analytical Smoluchowski Aggregation Benchmark (pbepack)
    def test_smoluchowski():
        sm = run_smol()
        ok = sm["M1_err_pct"] < 1e-3 and sm["N_err_pct"] < 1.5
        return ok, f"M1 drift = {sm['M1_err_pct']:.6f}% | N(t) max err = {sm['N_err_pct']:.3f}%"

    # 12. 2D Sparse FD Thermal Equilibrium Bounds (Zero-Power & Active-Power)
    def test_fd_thermal():
        p0 = ParamsCls(n_r=4, n_z=6, N_mag_rpm=0.0, N_rs_rpm=0.0)
        _, _, d0 = quick_dae(p0, 20.0)
        _, _, T0_fd, _, _ = solve_fd(p0, d0, nr=12, nz=16)
        TjC = p0.T_j_in - 273.15
        err0 = float(np.max(np.abs(T0_fd - TjC)))
        p1 = ParamsCls(n_r=4, n_z=6)
        _, _, d1 = quick_dae(p1, 20.0)
        _, _, T1_fd, _, _ = solve_fd(p1, d1, nr=12, nz=16)
        ok = err0 < 1e-6 and float(np.min(T1_fd)) >= TjC - 1e-4 and float(np.max(T1_fd)) > TjC
        return ok, f"0-RPM equil err = {err0:.1e} °C | Active range = [{np.min(T1_fd):.2f}, {np.max(T1_fd):.2f}] °C"

    for label, fn in [
        ("1. Mesh Volume Conservation & 5 L V0 Clamp", test_mesh_volumes),
        ("2. Stokes Streamfunction Mass & Tracer Conservation", test_stokes_mass),
        ("3. Degenerate Zero-RPM Edge Case (Both Mixers Off)", test_zero_rpm),
        ("4. Single-Mixer Edge Cases (Mag-Only & R-S-Only)", test_single_mixers),
        ("5. Extreme Yield-Stress Cavern Stall (τ_y = 25 Pa)", test_cavern_stall),
        ("6. Second Law Positivity (Cooling & Heating Modes)", test_second_law),
        ("7. Baffle Vortex Suppression (0 vs 4 Baffles)", test_baffle_vortex),
        ("8. 2D NS Minimum Grid (2×3) & Array Shapes", test_ns_min_grid),
        ("9. 2D NS Laminar/Turbulent Closure & 1st-Law Power", test_ns_laminar_vs_turb),
        ("10. PBE Conservation & Monotonicity (Fixed-Pivot & TVD)", test_pbe_schemes),
        ("11. Analytical Smoluchowski Aggregation (pbepack)", test_smoluchowski),
        ("12. 2D Sparse FD Thermal Equilibrium & Bounds", test_fd_thermal),
    ]:
        run_case(label, fn)

    n_pass = sum(1 for r in results if r[1] == "PASS")
    return results, n_pass, len(results)


def render_verification_tab(solvers: dict, show_df_fn):
    """Renders Tab 8: One-Click Automated Bug, Edge-Case & Physics Verification Suite."""
    st.subheader("Automated Bug Audit, Edge-Case Stress Tests & Physics Verification (12 Tests)")
    st.caption(
        "Runs live end-to-end tests across DAE hydrodynamics, 2D Navier–Stokes (Laminar & Turbulent), "
        "PBE (Fixed-Pivot & Koren TVD), 2D FD thermal balance, and degenerate edge cases (0 RPM, 2×3 mesh, 25 Pa yield stress)."
    )

    if st.button("Run Full 12-Test Automated Bug & Physics Suite", type="primary"):
        with st.spinner("Executing 12 automated numerical, conservation & edge-case tests..."):
            rows, n_pass, n_tot = run_all_verification_tests(solvers)

        if n_pass == n_tot:
            st.success(f"ALL {n_pass} / {n_tot} TESTS PASSED — Zero bugs or conservation violations detected.")
        else:
            st.error(f"{n_pass} / {n_tot} tests passed — inspect failed or crashed rows below.")

        df = pd.DataFrame(rows, columns=["Test Case", "Status", "Measured Verification Detail", "Runtime"])
        show_df_fn(df)
    else:
        st.info("Click the button above to execute all 12 runtime tests on this environment (~3–6 seconds).")
