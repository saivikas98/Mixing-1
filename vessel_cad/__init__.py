from .params import BottomMixerVesselParams
from .presets import (
    IKA_UTE_PRESETS,
    NOVASEPTIC_GMP_PRESETS,
    get_hs_preset,
    get_mag_preset,
)

try:
    from .builder import BuildResult, build_bottom_mixer_assembly
    from .exporter import (
        build_ascii_stl,
        build_openfoam_zip,
        generate_block_mesh_dict,
        generate_mrf_properties,
        generate_snappy_snippet,
        generate_surface_feature_extract_dict,
    )
except ImportError:
    BuildResult = None
    build_bottom_mixer_assembly = None
    build_ascii_stl = None
    build_openfoam_zip = None
    generate_block_mesh_dict = None
    generate_mrf_properties = None
    generate_snappy_snippet = None
    generate_surface_feature_extract_dict = None

__all__ = [
    "NOVASEPTIC_GMP_PRESETS",
    "IKA_UTE_PRESETS",
    "get_mag_preset",
    "get_hs_preset",
    "BottomMixerVesselParams",
    "BuildResult",
    "build_bottom_mixer_assembly",
    "build_ascii_stl",
    "build_openfoam_zip",
    "generate_block_mesh_dict",
    "generate_surface_feature_extract_dict",
    "generate_snappy_snippet",
    "generate_mrf_properties",
]
