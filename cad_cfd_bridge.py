import dataclasses
import io
import zipfile
from typing import Any

from vessel_cad.params import BottomMixerVesselParams
from vessel_cad.presets import (
    IKA_UTE_PRESETS,
    NOVASEPTIC_GMP_PRESETS,
    get_hs_preset,
    get_mag_preset,
)

try:
    from vessel_cad.builder import BuildResult, build_bottom_mixer_assembly
    from vessel_cad.exporter import (
        build_ascii_stl,
        generate_block_mesh_dict,
        generate_mrf_properties,
        generate_snappy_snippet,
        generate_surface_feature_extract_dict,
    )
    HAS_CADQUERY = True
except Exception:
    BuildResult = Any
    build_bottom_mixer_assembly = None
    build_ascii_stl = None
    generate_block_mesh_dict = None
    generate_mrf_properties = None
    generate_snappy_snippet = None
    generate_surface_feature_extract_dict = None
    HAS_CADQUERY = False


def cad_to_cfd_kwargs(cad_p: BottomMixerVesselParams, target_cls: Any = None) -> dict[str, Any]:
    """
    Translates exact NovAseptic + IKA UTE CAD geometry (BottomMixerVesselParams)
    into the physical geometry & impeller fields of VisiMixExtendedParams.
    Automatically includes H_liq_override & bottom_type when target_cls supports them.
    """
    V_m3 = max(cad_p.liquid_volume_m3(), 0.005)
    Np_mag, Nq_mag = (1.25, 0.72) if cad_p.mag_blade_style == "swept_hydrofoil" else (1.65, 0.62)
    t_wall_m = min(max(0.003 + 0.0025 * (V_m3 ** (1.0 / 3.0)), 0.003), 0.008)
    V_jacket_m3 = max(0.11 * V_m3, 0.003)

    kw = {
        "V_total": V_m3,
        "T_tank": cad_p.T,
        "off_center_ratio": (
            min(abs(cad_p.mag_radial_offset) / max(cad_p.T, 1e-3), 0.45)
            if cad_p.enable_mag
            else 0.0
        ),
        "blade_width_mag": max(0.42 * cad_p.mag_h_head, 0.008),
        "stator_open_frac": float(cad_p.hs_slot_ratio),
        "D_mag": cad_p.mag_D,
        "N_mag_rpm": float(cad_p.mag_rpm) if cad_p.enable_mag else 0.0,
        "Np_mag_turb": Np_mag,
        "Nq_mag_turb": Nq_mag,
        "D_rs": cad_p.hs_d_rotor,
        "delta_gap": cad_p.hs_gap,
        "h_stator": cad_p.hs_h_rotor,
        "N_rs_rpm": float(cad_p.hs_rpm) if cad_p.enable_hs else 0.0,
        "t_wall": t_wall_m,
        "V_jacket": V_jacket_m3,
    }

    if target_cls is not None:
        field_names = {f.name for f in dataclasses.fields(target_cls)}
        if "H_liq_override" in field_names:
            kw["H_liq_override"] = float(cad_p.H)
        if "bottom_type" in field_names:
            kw["bottom_type"] = str(cad_p.bottom_type)
    return kw


def generate_transport_properties(cfd_p) -> str:
    """Generates OpenFOAM constant/transportProperties without clipping Newtonian/viscous fluids."""
    k_kin = cfd_p.K_ref / cfd_p.rho
    tau0_kin = cfd_p.tau_y_ref / cfd_p.rho
    low_shear_mu = cfd_p.tau_y_ref * cfd_p.m_reg + cfd_p.K_ref * (0.01 ** (cfd_p.n_flow - 1.0))
    nu0_kin = min(max(low_shear_mu / cfd_p.rho, 10.0 * k_kin, 1e-3), 10.0)
    return f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      transportProperties;
}}

transportModel  HerschelBulkley;

HerschelBulkleyCoeffs
{{
    k           k    [0 2 -1 0 0 0 0] {k_kin:.6e};   // K / rho = {cfd_p.K_ref:.3f} / {cfd_p.rho:.1f}
    n           n    [0 0  0 0 0 0 0] {cfd_p.n_flow:.4f};
    tau0        tau0 [0 2 -2 0 0 0 0] {tau0_kin:.6e}; // tau_y / rho = {cfd_p.tau_y_ref:.2f} / {cfd_p.rho:.1f}
    nu0         nu0  [0 2 -1 0 0 0 0] {nu0_kin:.6e};  // Unyielded cap (non-clipping for tau_y=0)
}}

rho             rho  [1 -3 0 0 0 0 0] {cfd_p.rho:.1f};
"""


def generate_turbulence_properties() -> str:
    """Generates OpenFOAM constant/turbulenceProperties using kOmegaSST."""
    return """FoamFile
{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      turbulenceProperties;
}

simulationType  RAS;

RAS
{
    RASModel        kOmegaSST;
    turbulence      on;
    printCoeffs     on;
}
"""


def generate_control_dict_functions(meta: dict, cfd_p) -> str:
    """Generates OpenFOAM functionObjects for shaft torque, dead zones, and y+ matched to CAD origins."""
    blocks = []
    if meta.get("enable_mag") and "MRFZone_mag" in meta.get("mrf_zones", {}):
        ox, oy, oz = meta["mrf_zones"]["MRFZone_mag"]["origin"]
        om = meta["mrf_zones"]["MRFZone_mag"]["omega"]
        blocks.append(f"""    forces_mag
    {{
        type            forces;
        libs            (forces);
        writeControl    timeStep;
        writeInterval   10;
        patches         (magImpeller);
        rho             rhoInf;
        rhoInf          {cfd_p.rho:.1f};
        CofR            ({ox:.6f} {oy:.6f} {oz:.6f}); // P_mag = |Mz| * {om:.4f} rad/s
    }}""")

    if meta.get("enable_hs") and "MRFZone_hs" in meta.get("mrf_zones", {}):
        ox, oy, oz = meta["mrf_zones"]["MRFZone_hs"]["origin"]
        om = meta["mrf_zones"]["MRFZone_hs"]["omega"]
        blocks.append(f"""    forces_rs
    {{
        type            forces;
        libs            (forces);
        writeControl    timeStep;
        writeInterval   10;
        patches         (hsRotor);
        rho             rhoInf;
        rhoInf          {cfd_p.rho:.1f};
        CofR            ({ox:.6f} {oy:.6f} {oz:.6f}); // P_rs = |Mz| * {om:.4f} rad/s
    }}""")

    blocks.append(f"""    deadZoneMask
    {{
        type            exprField;
        libs            (fieldFunctionObjects);
        writeControl    writeTime;
        field           deadMask;
        expression      "mag(U) < {cfd_p.v_dead_crit:.3f} ? 1.0 : 0.0";
    }}

    deadZoneFraction
    {{
        type            volFieldValue;
        libs            (fieldFunctionObjects);
        writeControl    writeTime;
        writeFields     false;
        regionType      all;
        operation       volAverage;
        fields          (deadMask);
    }}

    yPlusCheck
    {{
        type            yPlus;
        libs            (fieldFunctionObjects);
        writeControl    writeTime;
    }}""")

    return "// Append inside system/controlDict\nfunctions\n{\n" + "\n\n".join(blocks) + "\n}\n"


def build_full_openfoam_cfd_zip(result: BuildResult, cfd_p, include_step: bool = False) -> bytes:
    """Exports a complete coupled CAD + CFD OpenFOAM case bundle."""
    import os
    import tempfile

    meta = result.metadata
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fname, regions in result.stl_parts.items():
            zf.writestr(f"constant/triSurface/{fname}", build_ascii_stl(regions))

        zf.writestr("system/blockMeshDict", generate_block_mesh_dict(meta))
        zf.writestr("system/surfaceFeatureExtractDict", generate_surface_feature_extract_dict(meta))
        zf.writestr("constant/MRFProperties", generate_mrf_properties(meta))
        zf.writestr("constant/transportProperties", generate_transport_properties(cfd_p))
        zf.writestr("constant/turbulenceProperties", generate_turbulence_properties())
        zf.writestr("system/controlDict_functions_snippet.txt", generate_control_dict_functions(meta, cfd_p))
        zf.writestr("snappyHexMesh_snippet.txt", generate_snappy_snippet(meta))

        if include_step:
            import cadquery as cq

            with tempfile.TemporaryDirectory() as tmpdir:
                for name, shape in result.shapes.items():
                    step_path = os.path.join(tmpdir, f"{name}.step")
                    cq.exporters.export(shape, step_path)
                    zf.write(step_path, arcname=f"cad_step/{name}.step")
    return buf.getvalue()

